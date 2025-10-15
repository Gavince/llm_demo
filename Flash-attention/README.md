FlashAttention 教学版（NumPy）
================================

这是一份用 NumPy 还原 FlashAttention 核心思想的教学实现：在线 softmax + 分块（tiling）扫描 K/V。

你能学到什么
----------------

- 在线 softmax 与一次性 softmax 的等价性（通过运行最大值 m 的坐标切换）
- 分母累积 l 与分子累积 out 的在线更新与一次归一化
- 沿 K/V 轴分块（tile）处理，显著降低峰值内存

文件结构
----------

- `demo.py`: 主要实现与两个演示函数
  - `softmax_stable`: 数值稳定 softmax（支持 mask）
  - `attention_full`: 参考实现（一次性 `QK^T/√d` → softmax → `@V`）
  - `attention_online_tiled`: 在线 + 分块实现（核心）
  - `demo_handcrafted` / `demo_random`: 可运行演示

快速开始（Quickstart）
----------------------
要求：Python 3.8+，仅依赖 `numpy`。

```bash
python3 demo.py
```

你会看到：

- 手工示例：打印每个 tile 的 `m/l/out` 变化，在线结果 ≈ 一次性结果
- 随机一致性：报告最大绝对/相对误差，一般在 1e-9 ~ 1e-12

最小使用示例
--------------

```python
import numpy as np
from demo import attention_full, attention_online_tiled

d, dv, N = 16, 8, 12
Q = np.random.randn(N, d).astype(np.float64)
K = np.random.randn(N, d).astype(np.float64)
V = np.random.randn(N, dv).astype(np.float64)

O_ref = attention_full(Q, K, V, causal=False)
O_online = attention_online_tiled(Q, K, V, tile_n=4, causal=False)

print(np.max(np.abs(O_ref - O_online)))  # 期望 ~ 1e-9 量级
```

核心流程（Mermaid）
-------------------
注：在暗黑主题下可读。

```mermaid
flowchart TD
    A[输入 Q, K, V, tile_n, causal, seq_lens] --> B{packed?}
    B -- 是 --> C[计算每行合法区间 k_starts/k_ends]
    B -- 否 --> D[整行区间 [0, Nk))
    C --> E
    D --> E
    subgraph 每行 i
        E[初始化 m=-inf, l=0, out=0] --> F{遍历 tiles: j in [start,end)}
        F -- 取 K_tile,V_tile --> G[计算 scores=(K_tile@q)/sqrt(d)]
        G --> H{causal?}
        H -- 是 --> I[将 j>i 的 scores 设为 -inf]
        H -- 否 --> J[保持 scores]
        I --> K[计算 tile_max, m_new=max(m,tile_max)]
        J --> K
        K --> L[alpha=exp(m-m_new)]
        L --> M[p=exp(scores-m_new), 非法置0]
        M --> N[l = alpha*l + sum(p)]
        M --> O[out = alpha*out + p^T V_tile]
        N --> P[更新 m=m_new]
        O --> P
        P --> F
        F -- 结束 --> Q[O[i] = out / max(l, 1e-30)]
    end
    Q --> R[拼成 O]
```

直观原理小抄
--------------

- 一次性 softmax 以全局最大值 m* 为基准：`exp(s - m*)`
- 在线分块：每遇到更大的 `tile_max`，把旧累积从基准 `m` 改到 `m_new`，
  旧项整体乘 `alpha = exp(m - m_new)`；再把当前 tile 的贡献（以 `m_new` 为基准）加进来
- 最后一次性归一：`O[i] = out / l`

10 条用例与预期（数值允许极小浮点误差）
--------------------------------------

1. 手工例：`demo_handcrafted(verbose=True)` → 在线与一次性输出几乎相等
2. 随机 varlen 非因果：`demo_random(..., causal=False)` → `max abs/rel err` ≈ 1e-9 ~ 1e-12
3. 随机 varlen 因果：`demo_random(..., causal=True)` → 误差同上
4. `tile_n=1` 极致分块 → 结果不变，速度略慢，内存最省
5. `tile_n=N`（相当于一次性） → 与参考实现一致
6. 单序列 packed：`B=1, L=(8,)` → 与非 packed 等价
7. 小维度：`d=4, dv=3` → 形状/乘法符合预期
8. 行区间为空（人为设定） → 该行输出为全 0 向量
9. 因果 + i=0 行 → 仅看第 1 个 key，输出等于第 1 列的加权（权重=1）
10. 因果 + i=last 行 → 可见所有历史 key，与非因果该行等价

常见问题（FAQ）
----------------

- 为什么用 float64？更稳定、演示更直观；实际可换成 float32
- 为什么最后要除以 l？因为在线阶段只累计了未归一化的分子与分母
- `alpha` 有什么意义？是“坐标切换因子”，把旧累积从旧最大值基准 m 切换到新基准 m_new

许可
----
教育用途优先，你可自由修改与二次分发。
