# KV Cache 详解：无缓存 vs 有缓存的流程图解与对比

> 基于 `cs336_basics/casual_multi_head_self_attention.py` 的 causal multi-head self-attention 实现

---

## 目录

- [1. 背景与优化目标](#1-背景与优化目标)
- [2. 维度约定](#2-维度约定)
- [3. 场景设定](#3-场景设定)
- [4. 无 KV Cache：每步重算所有历史](#4-无-kv-cache每步重算所有历史)
- [5. 有 KV Cache：只算新的，历史查表](#5-有-kv-cache只算新的历史查表)
- [6. Shape 对照总表](#6-shape-对照总表)
- [7. 计算量与显存对比](#7-计算量与显存对比)
- [8. 「有效计算」直观对比](#8-有效计算直观对比)
- [9. 对应代码改动](#9-对应代码改动)
- [10. 常见疑问 / FAQ](#10-常见疑问--faq)
- [11. 小结](#11-小结)

---

## 1. 背景与优化目标

在自回归生成（推理）时，每生成一个新 token，都需要一次 forward。观察当前 `forward` 函数的核心几行：

```python
k = x @ self.wk.T          # 每步重算所有历史 token 的 K
v = x @ self.wv.T          # 每步重算所有历史 token 的 V
k = self.rope.forward(k, token_positions)   # 历史 K 的 RoPE 也重算了
attn_scores = (q @ k.transpose(-2, -1)) / ...
```

**冗余点**：过去 token 的 K/V 在每一步都是**固定值**（`wk`、`wv`、RoPE 位置都不变），却被反复重算。**KV Cache** 就是把它们缓存下来，每步只算「新 token」那一份。

> Q 不需要缓存 —— 生成时只需要**当前新 token 的 Q**（1 个位置）去 attend 所有历史 K/V。

---

## 2. 维度约定

```
B          = batch size
T          = 当前 forward 的 seq_len（关键变量！）
T_past     = 缓存中已有的历史长度
T_total    = T_past + T
d          = d_model
H          = num_heads
d_h        = head_dim   （d = H · d_h）
```

代码中权重矩阵形状（`wq/wk/wv` 存的是转置，用时 `x @ w.T`）：

```
wq, wk, wv:  (d, d)
wo:          (d, d)
```

---

## 3. 场景设定

- Prompt：`"The cat"` → 2 个 token，记为 `T₀, T₁`
- 目标生成 3 个 token：`T₂, T₃, T₄`

---

## 4. 无 KV Cache：每步重算所有历史

### 4.1 Step 1 —— 生成 T₂

```
x:  (B, T=2, d)           内容 = [T₀, T₁]
    │
    ├─ x @ wq.T ──► Q: (B, 2, d)
    ├─ x @ wk.T ──► K: (B, 2, d)
    └─ x @ wv.T ──► V: (B, 2, d)
              │
              ▼  _split_heads
    Q, K, V: (B, H, 2, d_h)
              │
              ▼  RoPE(positions=[0, 1])
    Q', K': (B, H, 2, d_h)
              │
              ▼  Q' @ K'.transpose(-2, -1)
    attn_scores: (B, H, 2, 2)
              │
              ▼  masked_fill + softmax + @ V
    context:    (B, H, 2, d_h)
              │
              ▼  _merge_heads → (B, 2, d) → @ wo.T
    out:        (B, 2, d)
                   ↑
              取 out[:, -1, :]  → 送到 lm_head 预测 T₂
```

### 4.2 Step 2 —— 生成 T₃（输入被迫拼接完整历史）

```
x:  (B, T=3, d)           内容 = [T₀, T₁, T₂]  ❌ 前 2 个每步都要重塞回来
    │
    ├─ x @ wq.T ──► Q: (B, 3, d)   ❌ 前 2 行是完全重复的计算
    ├─ x @ wk.T ──► K: (B, 3, d)   ❌
    └─ x @ wv.T ──► V: (B, 3, d)   ❌
              │
              ▼  split_heads
    Q, K, V: (B, H, 3, d_h)
              │
              ▼  RoPE(positions=[0, 1, 2])    ❌ 前 2 个位置的旋转也重算
              │
              ▼  Q' @ K'.transpose(-2, -1)
    attn_scores: (B, H, 3, 3)      ❌ 9 个点积，实际只用最后 1 行
              │
              ▼  causal mask + softmax + @ V
    context:    (B, H, 3, d_h)
              │
              ▼  merge + wo
    out:        (B, 3, d)          ❌ 只取 out[:, -1, :]，前 2 行全丢弃
```

### 4.3 Step 3 —— 生成 T₄

```
x:  (B, T=4, d)         内容 = [T₀, T₁, T₂, T₃]
attn_scores: (B, H, 4, 4)   ❌ 16 个点积，只用第 4 行
```

### 4.4 累计工作量

| Step | attn_scores | Q/K/V 投影量 | 有用的行 |
|---|---|---|---|
| 生成 T₂ | 2×2 | 2 tokens | 最后 1 行 |
| 生成 T₃ | 3×3 | 3 tokens（2 重复） | 最后 1 行 |
| 生成 T₄ | 4×4 | 4 tokens（3 重复） | 最后 1 行 |

总复杂度：**O(T³)** FLOPs，大量重复计算。

---

## 5. 有 KV Cache：只算新的，历史查表

### 5.1 缓存本身的形状

```
cache.k[layer]:  (B, H, T_past, d_h)   ← 已 RoPE 过的 K
cache.v[layer]:  (B, H, T_past, d_h)
```

这里缓存的 `V` 不是投影前的 hidden state `x`，而是已经完成线性投影和多头拆分后的值：

```python
v = x @ wv.T          # (B, T, d)，完成 V 线性投影
v = split_heads(v)    # (B, H, T, d_h)
cache.v = v
```

它仍处于 attention 的输入侧，尚未参与 `attn_probs @ V`，也没有经过输出投影 `wo`。对应地，缓存中的 `K` 是线性投影、拆分多头并应用 RoPE 后的 `K'`；`V` 不应用 RoPE，因此直接缓存拆分多头后的结果。

### 5.2 Prefill 阶段：一次性喂入 prompt `[T₀, T₁]`

```
x:  (B, T=2, d)                       T_past = 0
    │
    ├─ x @ wq.T ──► Q: (B, 2, d)
    ├─ x @ wk.T ──► K: (B, 2, d)
    └─ x @ wv.T ──► V: (B, 2, d)
              │
              ▼  split_heads
    Q, K, V: (B, H, 2, d_h)
              │
              ▼  RoPE(positions=[0, 1])
    Q', K': (B, H, 2, d_h)
              │
              ▼  ★ 写入缓存 ★
              │      cache.k ← K':  (B, H, 2, d_h)
              │      cache.v ← V :  (B, H, 2, d_h)
              │      T_past ← 2
              ▼
    attn_scores: (B, H, 2, 2)
    context:     (B, H, 2, d_h)
    out:         (B, 2, d)  →  取 out[:, -1, :] 预测 T₂
```

### 5.3 Decode Step 1 —— 生成 T₃

```
x:  (B, T=1, d)                       ✅ 只有 1 个 token！ T_past = 2
    │
    ├─ x @ wq.T ──► q_new: (B, 1, d)    只算 1 行
    ├─ x @ wk.T ──► k_new: (B, 1, d)    只算 1 行
    └─ x @ wv.T ──► v_new: (B, 1, d)    只算 1 行
              │
              ▼  split_heads
    q_new, k_new, v_new: (B, H, 1, d_h)
              │
              ▼  RoPE(positions=[T_past]=[2])   只旋转新的 1 个位置
    q_new', k_new'
              │
              ▼  ★ 拼接缓存 ★
              │        K = cat([cache.k, k_new'], dim=-2)
              │        V = cat([cache.v, v_new ], dim=-2)
              │        K: (B, H, T_past + 1, d_h) = (B, H, 3, d_h)
              │        V: (B, H, 3, d_h)
              │
              │        cache.k ← K   cache.v ← V   T_past ← 3
              ▼
    attn_scores = q_new' @ K.transpose(-2, -1)
                : (B, H, 1, 3)                  ✅ 只 1×T_total 而不是 T×T
              │
              ▼  softmax + @ V:(B, H, 3, d_h)
    context:    (B, H, 1, d_h)
              │
              ▼  merge_heads → (B, 1, d) → @ wo.T
    out:        (B, 1, d)                → 直接就是要预测 T₃ 的那个位置
```

### 5.4 Decode Step 2 —— 生成 T₄

```
x:  (B, 1, d)                         T_past = 3
── 投影 → q_new/k_new/v_new: (B, H, 1, d_h)
── RoPE(positions=[3])
── K = cat([cache.k, k_new']) : (B, H, 4, d_h)
── V = cat([cache.v, v_new ]) : (B, H, 4, d_h)
── attn_scores: (B, H, 1, 4)
── out: (B, 1, d)  → 预测 T₄
```

---

## 6. Shape 对照总表

| 张量 | 无 KV Cache（生成第 t 步） | 有 KV Cache（decode 阶段） |
|---|---|---|
| `x` | `(B, T_total, d)` | **`(B, 1, d)`** |
| `q = x @ wq.T` | `(B, T_total, d)` | **`(B, 1, d)`** |
| `k = x @ wk.T` | `(B, T_total, d)` | **`(B, 1, d)`**，之后 concat |
| `v = x @ wv.T` | `(B, T_total, d)` | **`(B, 1, d)`**，之后 concat |
| split_heads 后 Q | `(B, H, T_total, d_h)` | **`(B, H, 1, d_h)`** |
| split_heads 后 K（拼接后） | `(B, H, T_total, d_h)` | `(B, H, T_total, d_h)` |
| RoPE positions | `[0, 1, ..., T_total-1]` | **`[T_past]`** 单点 |
| `attn_scores` | `(B, H, T_total, T_total)` | **`(B, H, 1, T_total)`** |
| `attn_probs` | 同上 | 同上 |
| `context` | `(B, H, T_total, d_h)` | **`(B, H, 1, d_h)`** |
| `out` | `(B, T_total, d)` （只用最后一行） | **`(B, 1, d)`** （整体就是要的那行） |
| 每层新增缓存 | 无 | K/V 各 `(B, H, 1, d_h)` |
| 每层常驻缓存 | 无 | K/V 各 `(B, H, T_past, d_h)` |

---

## 7. 计算量与显存对比

生成 T 个 token 的累计成本：

```
                       无 KV Cache               有 KV Cache
                       ═══════════               ═══════════
每步 Q/K/V 投影         O(B · t · d²)            O(B · 1 · d²)
每步 attention 矩阵     (t, t)                    (1, t)
每步 attention FLOPs    O(B · t² · d)            O(B · t · d)
─────────────────────────────────────────────────────────────
累计 FLOPs             O(B · T³ · d)             O(B · T² · d)
显存                    O(B · T · d) 峰值        + 每层 O(B · T · d) 常驻缓存
                                                 （用显存换算力）
```

**核心权衡**：KV Cache 用**常驻显存**（历史 K/V）换掉**每步的重复算力**。

---

## 8. 「有效计算」直观对比

```
              无 KV Cache（每步 attn_scores 矩阵）      有 KV Cache
              ══════════════════════════════════      ═══════════

  Step 生成 T₂ (T_past=0)
                ┌─┬─┐                                  ┌─┬─┐
     shape=2×2  │▓│░│                        shape=2×2 │▓│░│  (prefill，
                ├─┼─┤                                  ├─┼─┤   两者一样)
                │▓│▓│← 用它                            │▓│▓│
                └─┴─┘                                  └─┴─┘

  Step 生成 T₃ (T_past=2)
                ┌─┬─┬─┐                                    ┌─┬─┬─┐
     shape=3×3  │▓│░│░│ ← 白算                    shape=   │▓│▓│▓│ ← 全部有用
                ├─┼─┼─┤                          1×3       └─┴─┴─┘
                │▓│▓│░│ ← 白算                             ↑
                ├─┼─┼─┤                              只算这 1 行
                │▓│▓│▓│ ← 用它
                └─┴─┴─┘

  Step 生成 T₄ (T_past=3)
                ┌─┬─┬─┬─┐                                    ┌─┬─┬─┬─┐
     shape=4×4  │▓│░│░│░│                          shape=    │▓│▓│▓│▓│
                ├─┼─┼─┼─┤                          1×4       └─┴─┴─┴─┘
                │▓│▓│░│░│
                ├─┼─┼─┼─┤
                │▓│▓│▓│░│
                ├─┼─┼─┼─┤
                │▓│▓│▓│▓│← 用它
                └─┴─┴─┴─┘

  Attention 元素总数：
     无 cache:  2² + 3² + 4² = 29    （其中"有用"的最后一行仅 2+3+4=9）
     有 cache:  2² + 3  + 4  = 11    （0 浪费）
```

---

## 9. 对应代码改动

对照 `casual_multi_head_self_attention.py:89-130`，KV Cache 版本的改动集中在几处：

```python
def forward(self, x, mask=None, token_positions=None,
            past_kv=None):                                # ← 【新增】传入历史 K/V
    *batch_like, seq_len, _ = x.shape                     # decode 时 seq_len=1
    T_past = 0 if past_kv is None else past_kv[0].shape[-2]

    q = x @ self.wq.T                                     # (B, 1, d)  ✅ 缩到 1
    k = x @ self.wk.T                                     # (B, 1, d)
    v = x @ self.wv.T                                     # (B, 1, d)

    q = self._split_heads(q)                              # (B, H, 1, d_h)
    k = self._split_heads(k)
    v = self._split_heads(v)

    if token_positions is None:
        token_positions = torch.arange(
            T_past, T_past + seq_len,                     # ← 【改】从 T_past 起
            device=x.device, dtype=torch.long)

    q = self.rope.forward(q, token_positions)             # 只旋转新 Q
    k = self.rope.forward(k, token_positions)             # 只旋转新 K

    # ─── 【新增】拼接缓存 ─────────────────────────
    if past_kv is not None:
        k = torch.cat([past_kv[0], k], dim=-2)            # (B, H, T_total, d_h)
        v = torch.cat([past_kv[1], v], dim=-2)            # (B, H, T_total, d_h)
    new_kv = (k, v)                                       # 返回给外层写回 cache
    # ──────────────────────────────────────────────

    attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
    #             (B, H, 1, T_total)  ✅ 每层只算 1 行

    # decode 时 q_len=1，天然满足 causal；sliding-window mask 逻辑保持不变，
    # 现有 row_idx = (k_len - q_len) + arange(q_len) 已经是 kv-cache 友好写法 ✅
    ...
    out = self._merge_heads(context)                      # (B, 1, d)
    return out @ self.wo.T, new_kv                        # 把新缓存返回
```

**关键观察**：

1. **`token_positions` 参数已经预留了外部传入位置的接口** —— KV cache 场景下正好利用它传入 `[T_past]`。
2. **sliding window 的 `row_idx = (k_len - q_len) + arange(q_len)` 写法** —— 天生兼容 `q_len ≠ k_len`，KV cache-friendly。
3. **第 111 行的下三角 mask 在 decode（q_len=1）时是全 True** —— 可以跳过构造以省一点点开销。

---

## 10. 常见疑问 / FAQ

### Q：无 KV Cache 那一节，为什么算 `attn_scores` 时不只用最后一个 Q？只算最新那 1 个 Q 不就够了吗？

**短答：** 推理时只用最后 1 个 Q 在数学上确实够了；但代码本身是**为训练设计的**，训练时每个位置的 Q 都要参与 loss。而且即便推理时改成「只算最后一个 Q」而不缓存 K/V，也**救不了主要瓶颈**（K/V 投影仍然要重算整段），同时**还会牺牲 GPU 内核的效率**。KV Cache 才是完整的方案。

下面展开成 3 层：

---

#### 层次 1：训练时**必须**算所有 Q

训练时用的是 **teacher forcing**：一个长度为 `T` 的序列一次 forward，同时得到 T 个位置的下一 token 预测，一次算 T 份 loss。

```
输入序列: [T₀, T₁, T₂, T₃]
              ↓ 一次 forward
预测:      [T̂₁, T̂₂, T̂₃, T̂₄]   ← 每个位置的 Q 都产生一个预测
              ↓
loss = 平均(4 个位置的交叉熵)
```

每个 Q 的具体作用（**因果 mask 保证 `qᵢ` 只能看到 `k₀..kᵢ`**）：

| Q 位置 | 只能看到 | 用于预测 | 训练 loss |
|---|---|---|---|
| `q₀` | `k₀`                       | `T₁` | `CE(T̂₁, T₁)` |
| `q₁` | `k₀, k₁`                   | `T₂` | `CE(T̂₂, T₂)` |
| `q₂` | `k₀, k₁, k₂`               | `T₃` | `CE(T̂₃, T₃)` |
| `q₃` | `k₀, k₁, k₂, k₃`           | `T₄` | `CE(T̂₄, T₄)` |

一次 forward 里，**每个 Q 都是"在自己那个位置上想接下来说什么"** —— 这不是浪费，是训练的核心机制。如果只算最后一个 Q，一次 forward 只能算 1 份 loss，训练效率会掉 T 倍。

因果 mask 存在的意义正是：**允许并行地训练 T 个位置的预测**，同时不让任何 `qᵢ` 偷看未来。所以文档里第 4 节展示的「全量 Q」流程，其实就是**训练用的原生 forward 被复用来做推理**的样子。

---

#### 层次 2：即使推理时改成「只算最后一个 Q」，也救不了主要瓶颈

假设我们做个最小改动：只算 `q_last`，但 **K/V 不缓存**（每步仍从完整 `x` 重算）：

```
x: (B, T, d)          ← 完整历史还得输入（因为要算 K/V）
q_last = x[:, -1:, :] @ wq.T     → (B, 1, d)     ✅ 省了 T× Q 投影
K = x @ wk.T                     → (B, T, d)     ❌ 仍然要全算
V = x @ wv.T                     → (B, T, d)     ❌ 仍然要全算
RoPE(K, positions=[0..T-1])                      ❌ 仍然全算
attn = q_last @ K.T              → (B, 1, T)     ✅ 省了 T× 点积
```

**per-step 复杂度对比**：

| 方案 | Q 投影 | K/V 投影 | Attention | per step 总量 |
|---|---|---|---|---|
| 完全不优化 | `O(T·d²)` | `O(T·d²)` | `O(T²·d)` | `O(T·d² + T²·d)` |
| 只算 last Q（无 cache） | `O(1·d²)` | `O(T·d²)` ❌ | `O(T·d)` | **`O(T·d²)`** ← 瓶颈还在 |
| **KV Cache** | `O(1·d²)` | **`O(1·d²)`** ✅ | `O(T·d)` | `O(d² + T·d)` |

**关键**：per-step 的主要成本是 K/V 投影的 `O(T·d²)`，只有真正**缓存 K/V** 才能把它降到 `O(1·d²)`。「只算最后一个 Q」只完成了优化的**一半** —— 而另一半（历史 K/V 复用）恰恰是 KV Cache 的核心。

所以图里通常只画两个极端：**训练风格的全量计算** vs **完整 KV Cache**。中间态「只算 last Q 但不 cache K/V」两头不讨好：
- 代码要改（要区分 prefill / decode）；
- 但省下来的 FLOPs 只是零头（K/V 投影仍是瓶颈）。

---

#### 层次 3：GEMM 和 FlashAttention 都**偏爱大矩阵**，Q 缩到 1 会连累后续算子

即使不谈 FLOPs 数量，把 Q 从 `T` 缩到 `1` 也会让**每一个后续算子的 GPU 效率变差**。原因是 GPU 上跑的稠密算子（GEMM、FlashAttention 等），性能不是随「元素数」线性变化，而是随**「矩阵形状是不是够大」**变化。

##### (a) GEMM 内核：小矩阵是 memory-bound，大矩阵才是 compute-bound

一个 GEMM `(M, K) @ (K, N)`：

- **算术强度（arithmetic intensity）** ≈ `FLOPs / bytes` ≈ 与 `M·N` 成正比；
- 当 `M` 或 `N` 太小时，从 HBM 搬进 SRAM 的权重和激活**根本用不满 tensor core**，kernel 在等内存 —— 这叫 **memory-bound**；
- 只有 `M·N` 大到一定程度，算术强度超过 GPU 的 "roofline 拐点"（A100 约 200 FLOPs/byte），才能进入 **compute-bound**，把 tensor core 用满。

对应到这里：

| 操作 | 训练/prefill 时的 GEMM 形状 | 只算 last Q 的形状 |
|---|---|---|
| `Q = x @ wq.T` | `(B·T, d) @ (d, d)` | `(B·1, d) @ (d, d)` |
| `attn_scores` | `(B·H, T, d_h) @ (B·H, d_h, T)` | `(B·H, 1, d_h) @ (B·H, d_h, T)` |
| `attn_probs @ V` | `(B·H, T, T) @ (B·H, T, d_h)` | `(B·H, 1, T) @ (B·H, T, d_h)` |
| `out @ wo.T` | `(B·T, d) @ (d, d)` | `(B·1, d) @ (d, d)` |

`T` 从几百缩到 `1`，M 维度掉了 2~3 个数量级。此时 kernel 每一步都在**读权重、写激活**上等内存，tensor core 大量空转 —— **实际用到的算力比理论 FLOPs 差好几倍**。

这就是为什么单纯"减少 FLOPs 数"不等于"变快" —— 计算量降了，但**利用率也降了**，甚至可能得不偿失。

##### (b) FlashAttention：block 化处理，Q 那一维太短就切不动 block

FlashAttention 的思路是**把 attention 沿 Q 维（sequence 维）切成 block**，每个 block 在 SRAM 里做一份局部 softmax，然后用 online-softmax 合并 —— 从而**避免物化整个 `T×T` 的 attention 矩阵**（省显存也省带宽）。

- 训练 / prefill：Q 长度 = `T`，可以切成 `⌈T / Br⌉` 个 block（`Br` 通常 64/128），每个 block 是一个饱满的 GEMM，GPU 吃满；
- 只算 last Q：Q 长度 = `1`，**根本没得切**。整个 attention 只对应**一个非常瘦的 GEMM 形状**（M=1），带宽利用率骤降，也无法从 tiling 上获得任何好处。

推理场景里，这才有了后来的 **FlashDecoding / FlashAttention v2 decoding kernel** 之类专门优化 —— 它们的做法不是"切 Q"，而是**沿 K 维切**：把长长的 K 缓存分成若干段，在多个 SM 上并行计算 `q_last · K_seg`，最后再合并。**没有这些专用 kernel 时，"只算 last Q" 的 attention 在 GPU 上会显著慢于同 FLOPs 的训练 kernel**。

##### (c) 后续算子：softmax、dropout、`@V`、投影 —— 全都变瘦

decode step 里 `attn_scores` 之后的算子链一样会被拖累：

| 算子 | 训练/prefill 时 | 只算 last Q 时 | 影响 |
|---|---|---|---|
| `softmax(attn_scores, dim=-1)` | `(B, H, T, T)` | `(B, H, 1, T)` | 归约维 = `T` 不变，**但外层 `B·H·T` 缩为 `B·H·1`** → 并行度骤减，kernel 变 memory-bound |
| `dropout(attn_probs)` | `(B, H, T, T)` | `(B, H, 1, T)` | 元素级算子，本就是 memory-bound；tensor 太瘦时启动开销占比更大 |
| `attn_probs @ V` | `(B·H, T, T) @ (B·H, T, d_h)` | `(B·H, 1, T) @ (B·H, T, d_h)` | GEMM 的 M 维掉到 1，同 (a)：tensor core 空转 |
| `merge_heads → out @ wo.T` | `(B·T, d) @ (d, d)` | `(B·1, d) @ (d, d)` | 同上 |

> **注意**：训练时才用 dropout，推理时通常关掉；这里列出来是想说明 —— 就算加上，也不会让"只算 last Q"变得更划算，因为它已经是逐元素 memory-bound 算子。

即使 dropout 那种「pointwise、`O(N)` 元素」的算子看似"数量少了就好"，实际它是 **memory-bound** 的：耗时基本正比于「读+写元素数」+ **一次 kernel launch 开销**（几微秒到十几微秒）。tensor 从 `(T, T)` 缩成 `(1, T)` 后，**读写量的确降了，但 launch 开销是固定的**，每一步 decode 都要付一次；对于逐 token 生成而言，这些微秒累加起来是可观的固定开销 —— 这也是推理框架里大量做 **kernel fusion**（把 softmax + mask、dropout + add 等合并成一个 kernel）的原因。

---

#### 小结：为什么 KV Cache 不是「只算 last Q」

真正的完整优化 = **两件事的组合**：

```
①「Q 只算新 token」                  ← 你观察到的这一半
       +
②「K/V 历史部分从缓存里拿，不重算」    ← 另一半，才是主戏
       ‖
    完整 KV Cache
```

- **训练**：需要所有 Q（每个位置一份 loss），必须走全量路径；
- **推理 + 完全不优化**：直接复用训练 forward，简单但慢；
- **推理 + 只算 last Q**：省了 Q 投影一份小头，K/V 投影仍是瓶颈，且 GPU 内核效率被拖累；
- **推理 + KV Cache**：per-step 从 `O(T·d²)` 降到 `O(d² + T·d)`，配合 **FlashDecoding** 等专门内核，`(1, T_total)` 这种瘦 attention 形状也能高效算 —— 这才是生产环境的标准做法。

KV Cache 叫「**KV** cache」而不是「**Q** cache」，正因为 **K/V 才是需要跨步复用的部分**；Q 每步用完即抛，不需要缓存。

---

## 11. 小结

| 维度 | 无 KV Cache | 有 KV Cache |
|---|---|---|
| 每步 forward 输入长度 | 完整历史 `T_total` | 仅新 token `1` |
| Q/K/V 投影量 | `O(T_total · d²)` | `O(1 · d²)` |
| Attention 矩阵形状 | `T_total × T_total` | `1 × T_total` |
| 生成 T token 总 FLOPs | `O(T³)` | `O(T²)` |
| 额外显存 | 无 | 每层 `2 · B · H · T · d_h` |
| 代价 | 算力浪费严重 | 常驻显存换取算力 |

一句话总结：**KV Cache 让「历史部分的 K/V」只算一次并常驻显存，把每步的 attention 计算从 O(T²) 降到 O(T)，代价是显存里长期挂着历史 K/V。**
