# 这个项目的 LLM 与 Attention 图解

先打开 [图解阅读页](index.html)，再按需要查看可缩放、可点击节点的 [LLM 总览](llm-overview.html) 和 [Attention 展开](attention-detail.html)。接近参考图排版的静态版本：[LLM PNG](llm-poster.png) / [SVG](llm-poster.svg)，[Attention PNG](attention-poster.png) / [SVG](attention-poster.svg)。

本文依据 `feature/mywork` 分支、`5fbddfd` 加当前工作区既存的 attention 修改核对。图中的数值来自 `train.py` 的 CLI 默认参数，代表一个可运行示例，未读取训练 checkpoint 来确定模型配置。

## 先建立直觉

模型把每个 token ID 查表变成一条向量，然后通过多层 Block 更新它。Attention 让当前位置从自己及更早位置收集信息；FFN 对每个位置的向量进行同一套门控变换；残差把已有表示与新增信息相加。最后，LM head 把每个位置的表示投影到词表，输出 logits。生成程序再取最后位置的 logits 选择下一个 token。

## 两张图怎样读

LLM 图沿主箭头从 token IDs 读到 logits。外侧的 `×6` 表示六个分别持有参数的 Block；进入单个 Block 后，依次经过「RMSNorm → Attention → 残差相加 → RMSNorm → FFN → 残差相加」。两条残差线分别绕过一个子层。六层之后还有一次 Final RMSNorm，才进入 LM head。

Attention 图把总览中的一个 Attention 节点展开：同一个输入分三路投影得到 Q、K、V，分别拆成多头；Q、K 经过 RoPE，再计算匹配分数；causal mask 屏蔽未来位置，softmax 把分数变为权重，权重乘 V 得到每个头的结果。最后拼接各头并经过输出投影。其中缩放点积、mask、softmax 与乘 V 对应 SDPA 运算；这不表示调用仓库中的独立教学函数。

## 符号与默认配置

`B` 是 batch size，`T` 是本次输入 token 数；`D` 是模型宽度，`H` 是头数，`d=D/H` 是每头宽度，`F` 是 FFN 中间宽度，`V` 是词表大小，`L` 是 Block 数。源码支持若干前导 batch 维，图统一采用一个 `B` 便于阅读。

| 符号或配置 | CLI 默认示例 | 含义 |
|---|---:|---|
| `V` | 256 | Embedding 表的行数，也是 logits 最后一维 |
| `D` | 256 | 每个 token 在 Block 主路上的表示宽度 |
| `H` / `d` | 8 / 32 | Q、K、V 都是 8 个头，属于 MHA |
| `F` | 1024 | FFN 两条升维分支的宽度 |
| `L` | 6 | 六个独立 Block，参数不复用 |
| `context_length` | 256 | 完整 LLM 接受的最大输入长度 |
| `max_seq_len` | 1024 | RoPE 预计算位置表的长度 |
| `theta` | 10000 | RoPE 旋转频率的底数 |
| 参数总数 | 6,425,856 | 约 6.43M；Embedding 与 LM head 不共享权重 |

来源：[train.py](../../cs336_basics/train.py#L128)，第 128–136 行；实际构造传参在第 417–425 行。`B`、`T` 不固定，下面选择 `B=2,T=4`。RoPE 表长 1024 不代表默认完整 LLM 可以接收 1024 个 token。

## 把图对应到源码

[full_llm.py](../../cs336_basics/full_llm.py#L47) 第 47–52、61–70 行建立并运行主链：`Embedding → attention_layers 中的完整 Block → lm_final → lm_head`。其核心子层顺序在第 31–33 行：

```python
def forward(self, x: torch.Tensor):
    # 先归一化供 Attention 使用；残差支路仍保留原始 x。
    h = x + self.casual_attention(self.ln1(x))
    # 第二条残差从 h 分出，FFN 接收归一化后的 h。
    return h + self.ffn(self.ln2(h))
```

这是 Pre-Norm：Norm 位于子层之前。两次相加都保持 `[B,T,D]`。`ln1/ln2` 的实际类为 `RMSNorm`，它沿最后一维计算均方根并乘可学习缩放，不减均值；计算时转 FP32，返回时转回输入 dtype。见 [rms_norm.py](../../cs336_basics/rms_norm.py#L17)，第 17–22 行。

Attention 的关键路径来自 [casual_multi_head_self_attention.py](../../cs336_basics/casual_multi_head_self_attention.py#L108)，第 108–147 行；下列摘录保留关键动作，省略位置和 mask 的构造分支：

```python
q = x @ self.wq.T                 # 三个独立的全宽投影，均为 [B,T,D]
k = x @ self.wk.T
v = x @ self.wv.T
q = self._split_heads(q)          # [B,T,D] → [B,H,T,d]
k = self._split_heads(k)
v = self._split_heads(v)
q = self.rope.forward(q, token_positions)  # 只有 Q、K 旋转
k = self.rope.forward(k, token_positions)
attn_scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
attn_scores = attn_scores.masked_fill(~mask, float("-inf"))
attn_probs = torch.softmax(attn_scores, dim=-1)  # 沿 key 位置归一化
context = attn_probs @ v
out = self._merge_heads(context)  # [B,H,T,d] → [B,T,D]
return out @ self.wo.T            # 学习如何组合各头输出
```

RoPE 的实际类是 `StrictRoPE`：`token_positions` 默认是 `0…T-1`，Q、K 中相邻的偶奇维成对旋转，例如 `(0,1)`、`(2,3)`。位置进入 Q/K 的旋转，不是加到 Embedding 上；V 保持原样。见 attention 第 69、118–124 行，以及 [rope.py](../../cs336_basics/rope.py#L13) 第 13–43 行。

## 一个具体输入怎样流过模型

取两个示例 ID 序列 `[[17,23,9,42],[4,8,15,16]]`，只用它们说明形状，不赋予这些 ID 特定词义。默认配置下：

| 阶段 | 张量形状 | 发生的变化 |
|---|---|---|
| Token IDs → Embedding | `[2,4] → [2,4,256]` | 每个 ID 查出一条向量 |
| RMSNorm → Q/K/V 投影 | 三个 `[2,4,256]` | 同一表示变成三种用途的特征 |
| 分头 → Q/K RoPE | 三个 `[2,8,4,32]` | 重排成 8 个头；旋转不改形状 |
| `QKᵀ/√32` | `[2,8,4,4]` | 每个 query 对四个 key 的分数 |
| mask → softmax | `[2,8,4,4]` | 每个 query 沿最后一维得到权重 |
| 权重乘 V | `[2,8,4,32]` | 每个头收集允许位置的信息 |
| 合头 → 输出投影 → 残差 | `[2,4,256]` | 融合各头，写入这一层的表示 |
| FFN 两路 → 相乘 → 降维 | `[2,4,1024] → [2,4,256]` | 门控后回到残差要求的宽度 |
| 六层 → Final Norm → LM head | `[2,4,256] → [2,4,256]` | 最后一维从模型特征 D 变成词表 V |

最后一行前后恰好都是 256，因为示例中 `D=V=256`；两者的含义完全不同。一般形式是 `[B,T,D] → [B,T,V]`。

默认 causal mask 为下三角矩阵，行是 query 位置，列是 key 位置，`1=True` 表示允许；它广播到每个 batch 和每个头：

```text
            key 0  1  2  3
query 0         1  0  0  0
query 1         1  1  0  0
query 2         1  1  1  0
query 3         1  1  1  1
```

例如序列 `[17,23,9,42]` 中，位置 2 可以读取位置 0、1、2，不能读取位置 3。未来位置的分数被设为负无穷，softmax 后权重为零。四个位置仍可在这一次 forward 中并行计算。下一轮生成追加一个 token 后，当前生成程序会重新运行整个输入窗口，并再次取最后位置的 logits；见 [generation.py](../../cs336_basics/generation.py#L118) 第 118–134 行。

## FFN 的计算过程与原理

### 先看它在 Block 里负责什么

Attention 已经把可见上下文的信息写入 `h`。接下来，FFN 对每个位置的向量做一次**由输入决定门控强度的特征变换**，产生这一层要加回主路的更新量。对 FFN 而言，不同位置分别计算，但所有位置共用同一组 `W1/W3/W2`；并不是每个 token 都有一套参数。

调用入口在 [full_llm.py](../../cs336_basics/full_llm.py#L31) 第 31–33 行：`h + self.ffn(self.ln2(h))`。下文把 FFN 输入记为 `U=ln2(h)`，对应 [ffn.py](../../cs336_basics/ffn.py#L19) 中名为 `x` 的形参。输入和返回值都是 `[B,T,D]`，中间宽度为 `F`；FFN 持有三个可训练的权重矩阵，本次 forward 只读取它们，不更新参数。

```text
U = ln2(h) [B,T,D]
      ├── @ W1 [D,F] ── a ── SiLU(a) ── gate ──┐
      └── @ W3 [D,F] ──────────────────── up ────⊙
                                                 │ [B,T,F]
                                              @ W2 [F,D]
                                                 ↓
                                            Δh [B,T,D]
                                                 ↓ 返回 Block
                                            y = h + Δh
```

图中 `@` 是矩阵乘法，会对输入特征维求和；`⊙` 对应代码里的 `*`，只把同一位置、同一中间通道的两个数相乘。RMSNorm 和最后的残差相加在 Block 中执行，不在 `FFN.forward` 内。

### 逐行走一遍：从 D 维进入 F 维，再回到 D 维

完整计算公式是：`FFN(U) = [SiLU(UW1) ⊙ (UW3)] W2`。当前默认 `D=256,F=1024`，因此不是把原向量复制四份，而是通过学习到的矩阵生成 1024 个特征组合。

```python
# cs336_basics/ffn.py:19–28；这里的 x 就是 U=ln2(h)。
gate_linear = x @ self.w1              # a: [B,T,D] @ [D,F] → [B,T,F]
gate = standard_swish(gate_linear)     # SiLU(a) = a * sigmoid(a)，形状不变
up = x @ self.w3                       # 同一个 x 的另一组投影 → [B,T,F]
intermediate = gate * up               # 逐元素门控 → [B,T,F]
return intermediate @ self.w2          # [B,T,F] @ [F,D] → [B,T,D]
```

1. **`gate_linear = U @ W1`：生成门控分支的特征。** 对一个位置的向量 `u`，第 `j` 个中间通道是 `a_j = Σ_i u_i W1[i,j]`。每个通道都能读取完整的 D 维输入，并非只读取某个 Attention head 的切片。`W1` 决定如何把当前表示投影为门控所需的特征。
2. **`gate = SiLU(a)`：引入平滑的非线性。** [swish.py](../../cs336_basics/swish.py#L5) 第 5–8 行实际计算 `a * torch.sigmoid(a)`，也就是 β=1 的 Swish/SiLU。`sigmoid(a)` 在 0～1 之间，但乘上 `a` 后，真正的 `gate` 不受这个区间限制：`SiLU(-1)≈-0.2689`、`SiLU(0)=0`、`SiLU(2)≈1.7616`。它不是 attention 概率，没有归一化和“加起来等于 1”的要求。
3. **`up = U @ W3`：生成将被门控调制的内容。** `W3` 与 `W1` 是分别创建的参数矩阵；两条分支读取同一个 U，没有前后依赖。因此 `up` 不是 `gate @ W3`。将这一路称为“内容分支”是帮助读图的说法，具体通道表达什么由训练决定。
4. **`intermediate = gate * up`：让两种投影发生相互作用。** 对每个通道，`c_j = SiLU(a_j) × up_j`。gate 为 0 时该通道结果为 0；绝对值小于 1 时缩小 up 的幅度；绝对值大于 1 时放大；gate 为负时还会翻转非零 up 的符号。两条分支都取决于当前 u，因此这是输入相关的调制。这里没有沿 token 维求和，也没有让不同通道互相相乘。
5. **`Δh = intermediate @ W2`：重新组合 F 个通道。** 第 `k` 个输出特征是 `Δh_k = Σ_j c_j W2[j,k]`。它把门控后的中间表示组合为 D 维更新量，返回 Block 后才能与 D 维的 h 相加。相加的是 `h + Δh`，不是 `U + Δh`。

### 为什么要扩维、分两路，又投影回来？

扩维提供更宽的中间特征空间，让不同的投影组合经过非线性和门控，再被组合回主路。**它不会凭空增加输入信息，也不保证 F 越大模型就越好**；这里的设计收益是增加可学习的中间通道，相应代价是更多参数和计算。当前无 bias 的 FFN 有 `DF + DF + FD = 3DF` 个参数；默认每层为 `3×256×1024 = 786,432` 个。

两条分支让“内容怎样投影”和“这些内容怎样被调制”由不同矩阵学习；逐元素乘法把它们联系起来。这是理解公式的方式，不意味着某一通道必然学成可命名的语义开关。`W2` 则负责把门控结果重新组合，并恢复残差主路的宽度：若直接返回 `[B,T,F]`，默认 F=1024 与 D=256 不同，后面的残差相加会发生形状错误。

注意不要把“有两个投影”与“只是一个大线性层”混为一谈。普通的连续线性投影 `U @ A @ B` 可以合并为 `U @ (A @ B)`；这里存在 SiLU 和两路输出相乘，不能这样合并。即使只去掉 SiLU，`(UW1) ⊙ (UW3)` 仍含乘法交互，也不是关于 U 的单个线性变换。

### 手算一个 token：看见每一步到底改了什么

为便于计算，临时取 `D=2,F=3`，只看一个位置的 FFN 输入 `u=[1,-1]`，并人为指定下面的矩阵。**这是手算示例，不是默认模型配置或训练得到的权重。** `B=T=1` 时实际张量形状为 `[1,1,2]`。

```text
         ┌ 1  0  1 ┐           ┌ 2   1  0 ┐           ┌ 1   1 ┐
W1 =     └ 0  1  1 ┘    W3 =   └ 1  -1  1 ┘    W2 =  │ 1  -1 │
                                                      └ 2   1 ┘
```

| 源码动作 | 得到的向量（约值） | 怎样算出来 |
|---|---|---|
| `a = u @ W1` | `[1, -1, 0]` | 第三个通道是 `1×1 + (-1)×1 = 0` |
| `gate = SiLU(a)` | `[0.7311, -0.2689, 0]` | 分别计算 `a_j × sigmoid(a_j)` |
| `up = u @ W3` | `[1, 2, -1]` | 第二个通道是 `1×1 + (-1)×(-1) = 2` |
| `c = gate * up` | `[0.7311, -0.5379, 0]` | 第二个通道变负；第三个通道被压到 0 |
| `Δh = c @ W2` | `[0.1932, 1.2689]` | 两维分别是 `c₀+c₁+2c₂`、`c₀-c₁+c₂` |

最后返回 `[0.1932,1.2689]`，由调用方加到原来的 h 上。不能直接把示例输入 `u=[1,-1]` 当成残差 h，因为这里的 u 对应归一化后的输入。这个数值过程已经用当前 `FFN.forward` 核对。

再放回 `B=2,T=4` 的默认模型：两条分支都从 `[2,4,256]` 变成 `[2,4,1024]`，SiLU 和相乘保持 `[2,4,1024]`，W2 产生 `[2,4,256]`。这些矩阵乘法可以一次批量计算全部位置。保持其他位置的 U 不变、只修改 `U[0,2,:]` 时，FFN 只会改变对应的 `Δh[0,2,:]`。这不代表该位置的向量不含上下文——它在进入 FFN 之前已经过 Attention。

### 与当前实现对应的边界和自测

| 参数 | 当前存储形状 | 当前乘法 |
|---|---|---|
| FFN `w1/w3` | `[D,F]` | `U @ w1`、`U @ w3` |
| FFN `w2` | `[F,D]` | `intermediate @ w2` |
| Attention `wq/wk/wv/wo` | `[D,D]` | `x @ w.T` |
| LM head `weight` | `[V,D]` | `x @ weight.T` |

来源：[ffn.py](../../cs336_basics/ffn.py#L13) 第 13–28 行、[linear.py](../../cs336_basics/linear.py#L9) 第 9–18 行。完整模型实际调用 `FFN` 类；「SwiGLU FFN」描述的是它的公式，并不表示调用 `swi_glu.py` 中的独立类。当前 FFN 没有 bias、dropout、head 划分或 token mask；它们都不是这段计算里的隐藏步骤。本文使用训练入口明确传入的 `d_ff=1024`；`ffn.py:11` 的省略值回退表达式使用 `/`，会产生 float，不能把该分支当作已经验证可用的自动维度选择。

把这段源码压缩成一句话：**W1/SiLU 生成门控，W3 生成内容，逐元素乘法调制每个通道，W2 组合成 D 维更新量，Block 再加回 h。** 上面的逐行说明和手算表分别对应它的形状变化与具体数值变化。

1. gate 为 `-0.2`、up 为 `3` 时，中间结果是什么？能否把 gate 当作概率？
2. 为什么 `up` 从 U 出发，而不是从 gate 出发？`*` 在这里是否对 token 维求和？
3. 为什么默认 FFN 不能直接返回 intermediate？最终残差加回的是 U 还是 h？

<details>
<summary>展开 FFN 自测答案</summary>

1. 结果为 `-0.6`；gate 是 SiLU 输出，可以为负或大于 1，不是概率。
2. 这是两个分别学习的投影分支，源码是 `up = x @ self.w3`。`*` 逐元素相乘，不对任何维度求和。
3. intermediate 的宽度是 F=1024，h 的宽度是 D=256；需 W2 投影回 D 后才能相加。加回的是归一化之前的 h。

</details>

## 理解这张图需要保留的边界

- 这里是 MHA，Q/K/V 头数相同；每层持有自己的参数，没有参考图中的 GQA 或重复使用同组层权重。
- 完整 LLM 在 `T>context_length` 时抛错（`full_llm.py:56–59`）。attention 的局部窗口分支要求 `T>context_length>0`（attention 第 130–140 行），因此默认完整模型路径不会触发它。单独调用 attention 时才可能走该分支。
- 默认完整模型不传自定义 mask；独立调用 attention 并显式传 mask 时，该 mask 会替代默认下三角 mask，不能把任意调用都理解为自动强制 causal。
- [独立 SDPA 函数](../../cs336_basics/scale_dot_production_attention.py#L35) 第 35–61 行允许不同 Q/K 长度，`mask=None` 时不自动生成 causal mask。MHA 在自身 `forward` 中直接完成对应计算，没有调用它。
- 当前生成每轮截取尾部上下文并全量重算，没有 KV cache；默认位置从该窗口的 0 开始。LM 的 `forward` 返回 logits，采样位于生成程序中。

## 回看源码动作、状态与原因

| Source action | Changed state | Why |
|---|---|---|
| `embedding.forward(ids)` | IDs → 每个位置的初始表示 | 后续矩阵运算需要向量输入 |
| `ln1 → Q/K/V → RoPE` | 当前层输入 → 带位置关系的 Q/K 与内容 V | 构造注意力分数与被收集的信息 |
| `masked_fill → softmax → @v` | 分数 → 权重 → context | 阻止未来信息泄露，再按权重收集内容 |
| `_merge_heads → @wo.T → +x` | 各头 context → 更新后的 h | 学习组合各头并保留已有表示 |
| `ln2 → FFN → +h` | h → 下一层输入 | 门控变换后保持残差主路宽度 |
| `lm_final → lm_head` | 最后一层表示 → logits | 转为词表中各 token 的分数 |

这里的「状态」指 forward 的中间张量；这次前向没有更新模型参数，也没有持久保存 K/V。

## 自测

1. 默认配置下为什么 Q、K、V 都是 8 个头？为什么不能把这张图标成 GQA？
2. `B=2,T=4` 时 attention 分数是什么形状？位置 2 能否读取位置 3，屏蔽发生在 softmax 前还是后？
3. RoPE 表长 1024，为什么 300-token 输入仍会失败？将第 7 层画成再次使用第 1 层参数是否符合当前实现？

<details>
<summary>展开答案</summary>

1. 三个 `[D,D]` 投影都按同一个 `num_heads=8` 分头，K/V 没有减少头数，因此是 MHA。
2. `[2,8,4,4]`。位置 2 不能读取位置 3；先把该分数设为负无穷，再 softmax 得到零权重。
3. 完整模型先按 `context_length=256` 检查输入长度。默认只有六个分别创建的 Block，既没有第 7 层，也没有重复复用第 1 层的路径。

</details>

## 验证范围

已用默认配置在 CPU 运行上述 `[2,4]` 输入：输出为 `[2,4,256]` 且全部有限；参数量为 6,425,856；六层的 Wq 与 Embedding/LM head 的独立性也已核实。验证是小规模前向与源码核对，不代表训练质量或性能结果。

执行 `.venv/bin/python -m pytest tests/test_model.py -q` 得到 **12 passed / 1 failed**。LLM、Block、MHA/RoPE、SDPA、FFN/SwiGLU、RMSNorm 等测试通过；唯一失败来自 `tests/adapters.py:492` 的 `run_silu` 尚为 `raise NotImplementedError`，不在模型 FFN 调用 `standard_swish` 的主链上。本文未修改模型或测试。
