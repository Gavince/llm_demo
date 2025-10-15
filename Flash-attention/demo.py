# flash_attn_online_numpy.py
"""
教学版：用 NumPy 还原 FlashAttention 的“在线 softmax + 分块（tiling）”计算。

你能从本文件学到什么？
- 为什么在线 softmax 能与一次性 softmax 完全等价（数值误差可忽略）
- 为什么需要维护运行最大值 m、分母累积 l、分子累积 out
- 为什么要分块（tile）沿 K/V 轴扫描，内存更省且便于并行

快速上手：
- 直接运行本文件会依次执行两个演示：
  1) 手工示例（打印每个 tile 的状态变更）
  2) 随机一致性检查（packed 变长 + 可选 causal）

保持原则：
- 下方代码仅做“注释与文档”的可读性增强；函数签名与行为不变。
"""

import numpy as np

# -----------------------------------------------------------
# 工具函数（数值稳定的 softmax）
# -----------------------------------------------------------
def softmax_stable(x, axis=-1, mask=None):
    """
    数值稳定 softmax：在指定轴上，先减去该轴的最大值再做 exp，避免溢出。

    参数：
    - x: 任意形状的实数数组，形如 [..., n]
    - axis: 在哪个维度上做 softmax，默认最后一维
    - mask: 可选，布尔数组，形状可与 x 广播；True 表示该位置参与 softmax，
            False 表示屏蔽（相当于该位置置为 -inf，使其概率为 0）

    细节：
    - 对被屏蔽的位置置 -inf，exp 后得到 0，不影响归一化
    - 用 e = exp(x - max) 保证稳定；若出现 inf/NaN，则强制置 0
    - 分母最小值钳位为 1e-30，避免除以 0

    返回：在指定 axis 上归一化的概率，形状与 x 相同
    """
    if mask is not None:
        # 屏蔽位置设为 -inf，让其在 softmax 后归零
        x = np.where(mask, x, -np.inf)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    e = np.where(np.isfinite(e), e, 0.0)  # 防 NaN/Inf
    den = np.sum(e, axis=axis, keepdims=True)
    # 避免除 0
    den = np.maximum(den, 1e-30)
    return e / den


# -----------------------------------------------------------
# 参考实现：一次性构造全部 logits，再做 softmax * V
# -----------------------------------------------------------
def attention_full(Q, K, V, causal=False, seq_lens=None, mode="packed"):
    """
    参考实现（一次性）：直接构造完整 logits=QK^T/sqrt(d)，做 softmax，再乘以 V。

    参数：
    - Q: [Nq, d]
    - K: [Nk, d]
    - V: [Nk, dv]
    - causal: 若为 True，则对每行 i 仅保留 j<=i 的位置（自回归因果掩码）
    - seq_lens: 若为 packed 变长模式，提供长度为 B+1 的前缀和边界，例如 [0, L1, L1+L2, ...]
    - mode: "packed" 或 None。None 表示当作单序列（无跨样本）处理。

    返回：
    - O: [Nq, dv]，注意力输出。

    掩码说明：
    - 若 causal=True，屏蔽上三角（未来）
    - 若提供 seq_lens 且 mode=="packed"，则每个 query 仅能看到其所属样本区间内的 key/value
    """
    Nq, d = Q.shape
    Nk, dv = V.shape
    scale = 1.0 / np.sqrt(d)

    # logits: [Nq, Nk]
    logits = Q @ K.T * scale

    # 构造 mask
    mask = np.ones_like(logits, dtype=bool)
    if causal:
        # 屏蔽未来（上三角）
        i_idx = np.arange(Nq)[:, None]
        j_idx = np.arange(Nk)[None, :]
        mask &= (j_idx <= i_idx)

    if seq_lens is not None and mode == "packed":
        # 在 packed 模式中，每个 query 只能 attend 到自己所属序列的 key 范围
        # seq_lens 形如 [0, L1, L1+L2, ...]
        # 需要知道每个 i 属于哪个样本 b
        # 做法：二分查找 i 所属段，构造每行合法 j 范围
        boundaries = seq_lens
        # 每个 i 的 batch id
        b_id = np.searchsorted(boundaries, np.arange(Nq), side="right") - 1
        # 每个 b 的起止
        k_starts = boundaries[b_id]
        k_ends = boundaries[b_id + 1]
        # 合法 j 范围： [k_starts[i], k_ends[i])
        j = np.arange(Nk)[None, :]
        mask &= (j >= k_starts[:, None]) & (j < k_ends[:, None])

    P = softmax_stable(logits, axis=1, mask=mask)  # [Nq, Nk]
    O = P @ V  # [Nq, dv]
    return O


# -----------------------------------------------------------
# 在线 + 分块（tile）实现：真正的 FlashAttention 原理
# -----------------------------------------------------------
def attention_online_tiled(Q, K, V, tile_n=64, causal=False, seq_lens=None, mode="packed", verbose=False):
    """
    在线 + 分块（tile）实现：不一次性构造整张 QK^T，而是沿 K/V 轴以宽度
    为 tile_n 的小块逐段处理。通过维护“运行最大值 m、分母累积 l、分子累积 out”
    来保证与一次性 softmax 完全等价（数值误差极小）。

    参数：
    - Q: [Nq, d]
    - K: [Nk, d]
    - V: [Nk, dv]
    - tile_n: 每次处理的列数（块宽）。越大越接近一次性；越小越省内存
    - causal / seq_lens / mode / verbose: 同参考实现

    关键变量：
    - m: 运行最大值（遇到更大的 tile 最大值时会更新）
    - l: softmax 的分母在“当前基准 m”下的累积
    - out: 分子在“当前基准 m”下的累积，即未归一化的 p^T @ V
    - alpha: 当最大值从 m 提升到 m_new 时，对旧累积进行坐标系切换的缩放因子
             alpha = exp(m - m_new)

    复杂度：
    - 时间：与一次性相当（遍历所有元素），但能更好地利用缓存/并行
    - 空间：从 O(Nq*Nk) 降到 O(Nq + tile_n)

    返回：
    - O: [Nq, dv]
    """
    Nq, d = Q.shape
    Nk, dv = V.shape
    scale = 1.0 / np.sqrt(d)
    O = np.zeros((Nq, dv), dtype=np.float64)

    # 针对 packed 变长：为每个 query 行准备合法的 key 范围
    if seq_lens is not None and mode == "packed":
        boundaries = seq_lens
        b_id = np.searchsorted(boundaries, np.arange(Nq), side="right") - 1
        k_starts = boundaries[b_id]
        k_ends = boundaries[b_id + 1]
    else:
        # 单序列或不启用 packed
        k_starts = np.zeros((Nq,), dtype=np.int64)
        k_ends = np.full((Nq,), Nk, dtype=np.int64)

    for i in range(Nq):
        q = Q[i]  # [d]
        # 在线状态（FP64 提高可读性/稳定性）
        m = -np.inf          # 运行最大值
        l = 0.0              # 分母累积
        out = np.zeros((dv,), dtype=np.float64)  # 分子累积

        j0 = int(k_starts[i])
        j1 = int(k_ends[i])

        # 小工具：对单个 tile 执行“在线 softmax 更新”。
        # 输入：当前运行态 (m, l, out) 与本 tile 的 scores、V_tile
        # 输出：更新后的 (m, l, out) 以及中间量 (tile_max, m_new, alpha, sum_p)
        def _online_update_one_tile(m_cur, l_cur, out_cur, scores_tile, V_tile_arr):
            # 1) 计算当前 tile 的最大值，决定是否抬升全局基准
            tile_max_val = np.max(scores_tile) if np.any(np.isfinite(scores_tile)) else -np.inf
            m_new_val = max(m_cur, tile_max_val)
            # 2) 基准对齐：把旧累积从基准 m 切到新基准 m_new
            alpha_val = np.exp(m_cur - m_new_val) if np.isfinite(m_new_val) else 0.0
            # 3) 以新基准 m_new 计算本 tile 的未归一化概率并累加分母/分子
            p_tile = np.exp(scores_tile - m_new_val)
            p_tile = np.where(np.isfinite(scores_tile), p_tile, 0.0)
            sum_p_val = np.sum(p_tile)
            l_new = alpha_val * l_cur + sum_p_val
            out_new = alpha_val * out_cur + p_tile @ V_tile_arr
            return m_new_val, l_new, out_new, tile_max_val, alpha_val, sum_p_val

        # 沿 K 方向分块扫描（每次只取 K/V 的一小段列，降低峰值内存）
        j = j0
        step = max(1, tile_n)
        tile_id = 0

        while j < j1:
            cols = min(step, j1 - j)
            K_tile = K[j:j+cols]       # [cols, d]
            V_tile = V[j:j+cols]       # [cols, dv]

            # 第一步【取分块并计算分数】
            # 得分：scores[j:(j+cols)) 与 q 的相似度，已带缩放 1/sqrt(d)
            scores = (K_tile @ q) * scale  # [cols]
            # 因果掩码（若启用）：屏蔽 j > i（注意 i 是当前 query 的“时间步”）
            if causal:
                # 对 tile 内的绝对 j 索引
                abs_j = np.arange(j, j+cols)
                scores = np.where(abs_j <= i, scores, -np.inf)

            # 第二步【基准对齐 + 在线累加】（封装为帮助函数，语义更直观）
            m, l, out, tile_max, alpha, sum_p = _online_update_one_tile(m, l, out, scores, V_tile)

            if verbose:
                print(f"[row {i}] tile {tile_id}: j=[{j},{j+cols})")
                print(f"  tile_max={tile_max:.6f}, m_new={m:.6f}, alpha={alpha:.6f}")
                print(f"  sum_p={sum_p:.6f}, l={l:.6f}")
                print(f"  out={out}")
                print("-"*50)

            j += cols
            tile_id += 1

        # 第三步【一次归一化输出】
        # 归一化（一次到位）：O_i = out / l
        O[i] = out / max(l, 1e-30)

    return O


# -----------------------------------------------------------
# 演示 1：我们手算过的“2 个 tile / 4 个 KV / 1 个 Q”的数值过程
# -----------------------------------------------------------
def demo_handcrafted(verbose=True):
    # 与我们讲解一致的数据
    Q = np.array([[1.0, 0.0]], dtype=np.float64)  # [1,2]
    K = np.array([
        [1.0, 0.0],      # K1
        [0.5, 0.5],      # K2
        [0.0, 1.0],      # K3
        [1.0, 1.0],      # K4
    ], dtype=np.float64)  # [4,2]
    V = np.array([
        [1.0, 0.0],      # V1
        [0.0, 1.0],      # V2
        [1.0, 1.0],      # V3
        [2.0, 0.0],      # V4
    ], dtype=np.float64)  # [4,2]

    print("=== 手工示例：1 个 Q，4 个 KV，划分为 2 个 tile（前 2、后 2） ===")
    O_full = attention_full(Q, K, V, causal=False, seq_lens=None)
    O_online = attention_online_tiled(Q, K, V, tile_n=2, causal=False, seq_lens=None, verbose=verbose)

    print("\n[参考] 一次性 softmax 结果：", O_full[0])
    print("[在线] 在线 + 分块 结果   ：", O_online[0])
    print("绝对误差：", np.abs(O_full - O_online))
    print("—— 两者应几乎一致（仅有极微小浮点误差）——")


# -----------------------------------------------------------
# 演示 2：随机小样本（可开启 causal / varlen）
# -----------------------------------------------------------
def demo_random(seed=7, B=2, L=(5, 7), d=16, dv=8, tile_n=4, causal=False):
    """
    B: batch 数
    L: 每个序列长度元组，如 (5,7)
    实现 packed 形式：把不同长度序列拼接起来，并用 seq_lens 描述边界
    """
    np.random.seed(seed)

    assert len(L) == B
    seq_lens = np.zeros(B+1, dtype=np.int64)
    for b in range(B):
        seq_lens[b+1] = seq_lens[b] + L[b]

    N = seq_lens[-1]  # 总长度
    Q = np.random.randn(N, d).astype(np.float64)
    K = np.random.randn(N, d).astype(np.float64)
    V = np.random.randn(N, dv).astype(np.float64)

    # 参考（packed + varlen + 可选 causal）
    O_ref = attention_full(Q, K, V, causal=causal, seq_lens=seq_lens, mode="packed")

    # 在线 + 分块
    O_online = attention_online_tiled(
        Q, K, V,
        tile_n=tile_n,
        causal=causal,
        seq_lens=seq_lens,
        mode="packed",
        verbose=False
    )

    max_abs = np.max(np.abs(O_ref - O_online))
    max_rel = np.max(np.abs((O_ref - O_online) / (np.maximum(np.abs(O_ref), 1e-12))))
    print("\n=== 随机样本一致性检查 ===")
    print(f"packed varlen, causal={causal}, tile_n={tile_n}")
    print("Max abs err:", max_abs)
    print("Max rel err:", max_rel)
    print("（应在 1e-9 ~ 1e-12 数值量级内，取决于随机值与尺寸）")


# -----------------------------------------------------------
# 主入口
# -----------------------------------------------------------
if __name__ == "__main__":
    # 演示 1：手写数值步骤（打印每个 tile 的 m/l/out）
    demo_handcrafted(verbose=True)

    # 演示 2：随机小样本（packed varlen + 可选 causal）
    demo_random(seed=7, B=2, L=(5, 7), d=16, dv=8, tile_n=4, causal=False)
    demo_random(seed=7, B=2, L=(5, 7), d=16, dv=8, tile_n=4, causal=True)
