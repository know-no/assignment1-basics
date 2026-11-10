# 从自己的 CS336 训练闭环回答面试题

这章用 CS336 当前实现作为讲解训练的具体实例；项目介绍和实验题可以结合你做过的其他训练作答。源码依据为 2026-10-26 当前工作树，不能仅凭 checkpoint 加载兼容就断言它与历史训练代码完全相同。本次文件记录见 [训练记录](00-evidence.md)，通用推导见 [原理与排障](01-principles-and-diagnosis.md)。

## 先把一轮训练放在同一张图里

```mermaid
flowchart LR
    D[只读 token memmap] --> S[train.sample_batch 随机截取 T+1]
    S --> X[x 输入 B×T]
    S --> Y[y 右移一位 B×T]
    X --> E[SimpleTransformer.embedding]
    E --> B[六个 PreNormTransformerBlock]
    B --> H[最终 RMSNorm 与 lm_head]
    H --> L[logits B×T×V]
    L --> C[cross_entropy_loss]
    Y --> C
    C --> G[backward 累加 parameter.grad]
    G --> CL[全局梯度裁剪]
    CL --> O[AdamW 更新参数与 m v step]
    O --> E
    O --> CK[周期保存 model optimizer iteration]
```

块内部是 `x → RMSNorm → causal attention → 与 x 相加 → RMSNorm → SwiGLU → 再次残差相加`。训练主循环每轮先清旧梯度再构图，更新后下一轮读取新参数。评估读取同一模型但不构建反向图。[主循环](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:488)、[块](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/full_llm.py:31)

## C01｜你能用两分钟讲清一次有代表性的训练，并说明从其他训练中学到了什么吗？

**参考答题结构：**先从你实际做过的训练中选最能体现理解和判断的一次，沿“训练目标与数据 → 模型与预算 → 优化方案 → 观察到的现象 → 定位与调整 → 评估结果”讲清闭环。再用另一次训练作对照，说明哪项条件改变了、你如何判断变化原因。项目介绍的重点是设计决策和经验，不需要围绕当前遗留 checkpoint 的步数展开。

**用本项目展开的部分示例：**基于 PyTorch 的 decoder-only 训练链路包含数据采样、RoPE 因果多头注意力、RMSNorm、SwiGLU、交叉熵、AdamW、学习率调度、梯度裁剪和保存恢复。已读取配置的一组实例为 TinyStories、GPT-2 BPE 词表、6 层、隐藏维度 256、8 个头、FFN 维度 1024；它可用于讲解实现。实际的训练现象、调整动作与结果应选用你对应 run 的真实情况，不由这一份文件推定。

这里“GPT 类”指自回归 decoder-only 范式；本项目用 RoPE/RMSNorm/SwiGLU，llm.c 的 GPT-2 用可学习绝对位置/LayerNorm/GELU。面试中可通过这些差异解释各组件解决的问题，而不是只背模型名称。[本项目配置](/Users/magician/karpathy/cs336/assignment1-basics/checkpoints/train_config.json:1)

**追问：两次训练步数相同，训练量和质量就可比吗？**不一定。训练量要累计每个 optimizer step、全部 microbatch 和 rank 的有效监督 token 数；有效 batch、长度、loss mask、重复数据和累积次数都可能不同。比较质量还要固定或说明 tokenizer、评估数据、上下文与评分协议；比较效率要同时看计算量、时间、内存和达到的质量。应按你要回答的问题控制变量，而不是只比较 step 数。

## C02｜从五个 token 到一个训练目标，标签到底怎么来？

取窗口 `[10,23,7,2,19]`，`T=4`，得到 `x=[10,23,7,2]`，`y=[23,7,2,19]`。第 2 个位置输入 7，可看 10、23、7，目标是 2。模型一次产生四个预测分布，但每个位置只访问自己的过去和当前输入；标签是下一位。这里数组从 0 编号。

```python
# train.py 的核心切片；先取 T+1，才能得到 T 个有效监督位置。
windows = np.asarray(data[window_idx], dtype=np.int64)
x = torch.from_numpy(windows[:, :-1]).to(device=device, dtype=torch.long)
y = torch.from_numpy(windows[:, 1:]).to(device=device, dtype=torch.long)
```

**追问：能让 y=x 吗？**直接这么做会允许模型从本位置输入复制本位置标签，学习目标错了。也不能先在数据层右移一次，再在 loss 层右移一次，那会变成预测后两位。当前 loss 仅计算 CE，不再做 shift。[采样](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:287)、[调用 loss](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:502)

## C03｜给定一组训练配置，如何推导张量形状与内存大头？

记录配置下：`x,y=[32,256]`；embedding 和块输出 `[32,256,256]`；每个 Q/K/V 拆头后 `[32,8,256,32]`；attention 分数 `[32,8,256,256]`；FFN 两个升维分支 `[32,256,1024]`；logits `[32,256,50257]`。

一个 FP32 attention 分数矩阵是 64 MiB；一个完整 logits 是 `32×256×50257×4=1,646,821,376` bytes，约 **1.534 GiB**。这是单个张量，不含 CE 的 shifted/exp、中间激活、梯度或多个层。参数只有约 32M，仍可能因大词表输出和激活吃很多内存。`reshape(-1,V)` 本身通常不是这个数量级的新增内存源；是否复制取决于布局。

**追问：T 翻倍会怎样？**本实现的 attention 分数内存约四倍，logits 和 FFN 激活约两倍；参数和 Adam 状态不随 T 变化。不能把总训练内存一概说成四倍。[attention](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/casual_multi_head_self_attention.py:111)、[FFN](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/ffn.py:19)

## C04｜如何不用框架直接算出 32,026,368 参数？

设 `V=50257,d=256,f=1024,L=6`。embedding 与输出头分别有 `Vd`，没有共享；每层 attention 四个无 bias 投影有 `4d²`，SwiGLU 三个矩阵有 `3df`，两组 RMSNorm scale 有 `2d`，最后 RMSNorm 有 d。因此

\[
P=2Vd+L(4d^2+3df+2d)+d=32,026,368.
\]

两个词表矩阵合计 25,731,584 参数，占约 80.35%。词表这么大时，小模型的大头可能是词表相关矩阵，不是 block。

**追问：权重绑定能省多少，有什么代价？**可以省一个 `Vd=12,865,792` 参数及其梯度/优化器状态，但强制输入和输出共用表示，改变模型的参数化与梯度汇合方式，不保证相同质量。当前 `Embedding.weights` 和 `Linear.weight` 是独立参数；注释说“往往共享”不代表本实现已经绑定。[建模](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/full_llm.py:47)

## C05｜RMSNorm 应该归一化哪个轴，为什么不能离线算完？

对每个 token 的 d 个隐藏特征计算 `sqrt(mean(x²)+eps)`，再逐维乘可学习 scale。它不把不同 token 或不同样本混在一起，因此不会借归一化偷看未来。它位于每个子层之前，输入是当前参数与当前上下文共同产生的动态隐藏状态；只有原始词表向量可预查，不能代替每层的归一化。

本实现先将 x 转 FP32 做平方、均值、除法，最后转回输入 dtype，减少低精度统计误差；这不等于整个训练启用了混合精度。当前训练脚本没有 autocast。

**追问：归一化后数值永远不大吗？**不。scale 可学，后续矩阵也可放大。它也不让残差分支或全网络的梯度自动有界。[RMSNorm](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/rms_norm.py:17)

## C06｜RoPE 的位置缓存是什么状态？为什么不跟权重一起保存？

每对相邻通道按位置做二维旋转：`R(m)q`、`R(n)k` 的内积含 `R(n-m)`，使位置差进入 attention score。它改变 Q/K 的方向，不向 V 直接加入位置向量，也不是简单给分数乘一个只依赖距离的标量。

`StrictRoPE` 将可由 `theta,d_k,max_seq_len` 重建的 sin/cos 注册成 `persistent=False` buffer：跟随模块移动设备，但不写入 `state_dict`。这解释了为什么 checkpoint 没存这两张表，却能用配置重建后严格加载。

**追问：缓存预建 1024，训练 context=256，能直接说模型训练过 1024 上下文吗？**不能。`max_seq_len` 是旋转表容量；`context_length` 是 `SimpleTransformer.forward` 检查的输入长度上限，当前训练窗口只有 256。更长上下文还涉及训练分布和泛化；建好缓存不保证学会长距离关系。相邻配对和前后半维配对是不同布局约定，切换需相应调整权重，不能只换函数。[缓存](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/rope.py:13)、[长度检查](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/full_llm.py:55)

## C07｜为什么 attention 后还要 FFN？SwiGLU 门控是不是概率？

attention 根据内容从其他位置聚合信息；FFN 对每个位置的隐藏特征做非线性变换，两者职责不同。这里 `FFN(x)=[SiLU(xW1)⊙(xW3)]W2`，中间形状都是 `[...,f]`，门控分支决定内容分支的哪些特征被增强或削弱。

SiLU 是 `a·sigmoid(a)`，可负、可大于 1，整条 gate 不是概率分布，没有 softmax 的归一化和“各项和为 1”。三个矩阵意味着若想与两矩阵 `4d` FFN 大致等参数，常选 `f≈8d/3`；当前明确传入 1024=4d，参数并非那个等预算选择。

**追问：FFN 能让第 1 个位置直接读取第 2 个位置吗？**不能，它不沿 T 轴混合；它能利用的是先前 attention 已经写入本位置的上下文特征。[FFN](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/ffn.py:13)、[SiLU](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/swish.py:5)

## C08｜多头拼接后为何要 contiguous？能只靠 view 换维度顺序吗？

`transpose` 通常改 stride 而不搬数据。拆头时 `[B,T,H,D]→[B,H,T,D]`，合头先转回来，再用 `.contiguous()` 保证合并 H/D 的内存布局满足 `.view`。`view` 只重解释兼容布局，不会按语义替你交换 T 与 H；形状凑巧合法也可能打乱头和位置的对应。

输出投影 `Wo` 再混合各头的通道，使一个输出通道可以读取多个头的信息。移除它不一定形状报错，但改变了可表达的变换。

**追问：contiguous 总会复制吗？**已经 contiguous 时可直接返回自身，否则创建合适布局的张量。性能结论应看实际 stride、尺寸和 profiler，而非看到函数名就判断昂贵。[拆合头](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/casual_multi_head_self_attention.py:95)

## C09｜为什么 causal mask 包含对角线？全遮蔽一行会怎样？

位置 t 的输入就是已知的 `x_t`，目标是 `x_{t+1}`，所以允许看自己。当前下三角布尔 mask 的 True 表示允许，`masked_fill(~mask,-inf)` 后沿 key 轴做 softmax。

若某一行全部 `-inf`，普通 softmax 会遇到 `-inf-(-inf)`，可能输出 NaN。padding、packing 或外部 mask 合并时必须定义无有效 key 的处理。不能仅把 `-inf` 换成一个大负数就宣称解决：全相同负数经 softmax 可能变成均匀概率，语义仍错。

**追问：本项目主训练路径用了滑动窗口注意力吗？**attention 类里有额外 local-mask 分支，条件是输入长度超过 `context_length`；但顶层模型已拒绝超长输入，配置训练窗口又等于 256，所以普通训练主路径不触发该分支。看到代码分支不等于实际启用。[mask](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/casual_multi_head_self_attention.py:128)

## C10｜交叉熵为什么必须接 logits？当前稳定计算还有什么边界？

令 `m=max z`，`L=-z_y+m+log Σexp(z_j-m)`。例如 z=[1000,999]，y=0，得到 `log(1+e^-1)≈0.3133`，不会直接计算 `exp(1000)`。输入若先 softmax，再被当成 logits 算 CE，就重新改变分布并压缩了分数尺度。

主循环将 `[B,T,V]` 和 `[B,T]` 分别摊成 `[BT,V]`、`[BT]`，当前函数对 BT 个位置取平均。它没有 ignore_index、padding mask 或 label smoothing；扩展到可变长度或 SFT 时必须重新定义有效标签和分母。

**追问：减最大值能治所有 NaN 吗？**不能修复输入已经非有限、全 `-inf`，或低精度其他环节的溢出。应先定位第一个异常张量，而不是在 loss 后面把 NaN 改成 0。[CE](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/cross_entropy_loss.py:19)

## C11｜zero_grad、backward、clip、step 的顺序为什么不能随便改？

`.backward()` 将本轮各路径梯度累加到 leaf parameter 的 `.grad`。本项目每轮一个 batch、一个 optimizer step，先 `zero_grad` 是清掉上轮梯度；再 `backward` 得到本轮梯度；裁剪根据这一轮的全局范数统一缩放；`step` 读取修改后的梯度，更新参数以及持久的 m、v、step。

第一轮产生 `g₀` 并更新 `θ₁`；第二轮若忘清零，Adam 实际读取的是 `g₀+g₁`，不是预期的 `g₁`。若在 backward 后、step 前清零，就失去本轮更新；若 step 后才 clip，本轮参数已经被更新，无法补救。

**追问：裁剪阈值 1 是否意味着每个元素最多 1？**它限制合并后的 L2 范数；方向保持、整体缩放，不是逐元素 clamp。若引入 FP16 loss scaling，应先 unscale 再 clip；梯度累积应先累加完整一步的梯度再裁剪，而非每个 microbatch 各剪一次。[训练顺序](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:499)、[裁剪](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/clip_gradient.py:8)

## C12｜自己的 AdamW 与 PyTorch 能称为逐步完全一样吗？

一、二阶矩是 `m=β₁m+(1−β₁)g`、`v=β₂v+(1−β₂)g²`，用 `1−βᵗ` 做零初始化偏差修正，再用 `u=m̂/(sqrt(v̂)+eps)` 更新。权重衰减独立于这些梯度统计。

当前代码先 `θ'=θ−ηu`，再 `θ_new=(1−ηλ)θ'`。本机 PyTorch 2.6 AdamW 先对旧 θ 衰减再减 `ηu`，得到 `(1−ηλ)θ−ηu`。两式差 `η²λu`；这是更新顺序造成的数学差异，不仅是浮点舍入。当前学习率下通常很小，但不能说严格相同。若要对齐参考，需明确先后顺序、eps 位置、偏差修正、dtype，再比较一步和多步。

**追问：为什么作业 AdamW 测试还能过？**该测试接受参考快照或 PyTorch 容差匹配，不能证明所有超参下逐位一致。当前代码也把全部参数放在同一 decay 组，包含 norm scale；“某些常见训练会排除 norm/bias”不代表此处已排除。[实现](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/adamw.py:35)、[测试说明](/Users/magician/karpathy/cs336/assignment1-basics/tests/test_optimizer.py:29)、[PyTorch 官方算法](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

## C13｜这个 warmup/cosine 调度的 2000 是周期长度吗？

这里 `Tw=200,Tc=2000`，以从 0 开始的迭代 t 为自变量：t<200 线性升温，t=200 达 `3e-4`，t=1100 为 `1.65e-4`，t=2000 达 `3e-5`，之后恒定。Tc 是这段衰减的结束迭代，不是 warmup 之后额外 2000 步，也没有 warm restart。第 4000 步 checkpoint 的 lr=3e-5 与此相符。

**追问：第一轮 lr=0，是否什么都没有发生？**参数没有因该步改变，但 backward 仍发生，Adam 的 m/v 和 step 仍更新。下一轮偏差修正会使用 step=2。记录“优化器步数”和“参数有非零变化次数”不是同一概念。[调度](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/learn_rate_scheduling.py:7)、[优化器调用](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:490)

## C14｜为什么 eval() 和 no_grad() 都出现？val loss 低于 train loss 一定异常吗？

`eval()` 改变依赖训练模式的模块行为；`no_grad()` 关闭反向图记录，它们解决不同问题。本项目块中没有 dropout/BatchNorm，因此不能把这里的差异自动解释为“验证时关闭 dropout”。`eval_loss` 在若干随机窗口上评估，最后切回 train。

日志中 `[train] loss` 来自刚才那个 batch、更新前的参数；`[eval]` 来自更新后的参数和新窗口。因此小幅倒挂可能由样本难度、时点和抽样方差造成。比较泛化时应使用同一 checkpoint、同样处理规则、足够固定验证样本，检查训练/验证域和重复数据。

**追问：均值再取均值是否有错？**当前每个 batch 的 B/T 相同且无忽略位置，等价；变长或有 padding 时，应累计有效 token 的 loss 总和和 token 数。[评估](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:304)

## C15｜只改变评估频率，为什么训练结果可能变了？

`sample_batch` 读取 NumPy 全局随机数状态，训练和评估都调用它。例：训练第 n 轮后原本会取随机窗口 A；插入两次评估后，随机数流往前走了，下一轮训练改取窗口 C。即使 eval 处于 no_grad，也已经改变后续输入。

第一轮：训练消耗 RNG₀→RNG₁；评估再消耗 RNG₁→RNG₂。第二轮：训练从 RNG₂ 开始。没有评估的运行第二轮会从 RNG₁ 开始，所以不再是同一实验序列。

**追问：怎样隔离？**给训练和评估独立的 `np.random.Generator` 并显式传入；或固定验证窗口，必要时评估前后保存/恢复训练 RNG。checkpoint 要保存训练生成器状态。只在程序开头设相同 seed 不能解决中途额外消费 RNG。[随机采样](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:294)、[评估调用](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:517)

## C16｜当前 checkpoint 能恢复什么，不能保证什么？

保存的是模型 state_dict、优化器 state_dict、iteration。加载后恢复参数、Adam m/v/step；主循环从 iteration 继续，学习率由当前命令行参数和迭代重新算。因此相同配置可在调度坐标上接着走，但不是保存了独立 scheduler 对象。

没有保存 NumPy/Torch RNG 状态、数据指纹、代码版本和完整配置到 checkpoint 本体。若用当前程序从这份 checkpoint 恢复，它会重新设 seed 并从新的随机数轨迹采样，因此不保证与原 run 无中断的下一步相同。外置 JSON 能补充描述，但与 checkpoint 之间没有不可分割的绑定。

**追问：生产级恢复还应记录什么？**模型/优化器/调度/step/已处理 token、随机数状态、数据与 tokenizer 版本、sampler 进度、精度与 scaler（如有）、并行拓扑及必要分片元数据；写临时文件完整落盘后原子替换，避免覆盖唯一 checkpoint 过程中断电。跨版本或硬件仍可能有数值差异，不能无限承诺逐位重现。[保存恢复](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/save_and_load.py:10)、[恢复入口](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:436)、[PyTorch 可复现性说明](https://docs.pytorch.org/docs/2.6/notes/randomness.html)

## C17｜组件测试通过，为什么从零训练仍可能出问题？

测试可能把参考权重直接注入模型，只验证固定输入/权重下的函数值。当前 attention 与 FFN 用未按 fan-in 缩放的 `randn`，而 embedding/head 用截断正态。假设归一化输入各分量方差约 1、独立，W 元素方差约 1，线性输出方差约 d；两个 Q/K 的尺度进一步让分数很大，`1/sqrt(d_head)` 不能自动补偿权重尺度。softmax 可能早期接近 one-hot，梯度与信号传播受影响。这是待实验验证的初始化风险，不是已证实的历史失败原因。

**追问：怎么验证而非猜测？**固定 seed 和小 batch，逐层记录激活 RMS、attention 分数范围/熵、梯度范数、update/weight 比；对照合理 fan-in 初始化或参考初始化，只改这一项，先做单 batch 过拟合，再做同 token 预算短跑。前向数值测试、梯度测试、初始化统计、训练闭环应分别覆盖。[初始化](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/casual_multi_head_self_attention.py:71)、[FFN 初始化](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/ffn.py:13)、[测试替换权重](/Users/magician/karpathy/cs336/assignment1-basics/tests/adapters.py:324)

## C18｜训练代码里有自定义函数，就等于训练用了它吗？

要追踪选择条件、实际调用和配置记录。这里 `_import_custom_attr` 捕获导入异常，失败时可能回退到 torch；`*_requested=True` 只表示偏好，`*_active=True` 才表示初始化时成功选中。残留配置记录 CE 和裁剪都 active，但这不是所有自定义模块都被使用的证明。

例如模型 attention 自己调用 `torch.softmax`；独立 `scale_dot_production_attention` 的调试打印不是主模型 forward 的必经路径。当前 SiLU 单测失败在 `tests/adapters.py:492` 的未接线入口，而模型实际调用已实现的 `standard_swish`。不能从这个失败推出“训练 SiLU 根本没实现”，也不能把整个测试套件写成通过。

**追问：大范围 except 为什么不利于排查？**真正的导入错误可能被当成“可选实现不存在”，静默切路径。改善方式是记录选中实现/失败原因，对必需组件 fail fast，并用端到端小测试验证实际调用链。[实现选择](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:64)、[主 attention](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/casual_multi_head_self_attention.py:143)、[未接线测试入口](/Users/magician/karpathy/cs336/assignment1-basics/tests/adapters.py:481)

## C19｜为什么推理每次只用最后一个位置的 logits？这里有 KV cache 吗？

给定前缀 x₁…xₜ，第 t 个位置对应下一 token 的条件分布。生成代码取 `logits[0,-1,:]`，采样后追加 token，再进行下一轮；之前位置的分布不代表当前要续写的位置。

当前 `generation.decode` 每轮重建最近 context_length 个 token 并跑完整 forward，没有缓存各层 K/V。生成越来越慢或长 prompt 成本高，可以由重复算前缀解释。KV cache 是复用不变前缀的投影/隐藏状态，不是在权重更新后继续复用旧训练激活。

**追问：训练为什么不直接照搬跨步 KV cache？**训练并行计算所有有监督位置，且每个 optimizer step 改变权重、batch 也变化，旧 K/V 失效。激活重计算和训练长序列的专门算法是另一回事。[生成循环](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/generation.py:117)

## C20｜怎样为一次训练改动设计从正确性到收敛与性能的验证？

从可定位的最小验证开始：固定代码/配置/tokenizer 与数据哈希；补齐实际执行路径的测试（本项目包括尚未接线的 adapter）；用小批数据验证 loss、梯度和一次更新；单 batch 过拟合；固定验证窗口做短跑，并记录 loss、grad norm、激活统计、step time、有效 tokens/s 和峰值内存；最后做保存恢复前后下一步对齐。每一步给下一步排除一种不确定性。

再围绕测得瓶颈改一项：输出 logits/CE 峰值大可考虑 microbatch、融合/分块 CE；attention 的 T² 占用大可比较高效 attention；恢复不一致补 RNG/数据状态；初始化异常先修数值尺度。不要把能想到的 AMP、FlashAttention、DDP 全一起打开，否则质量或性能变化无法归因。

**追问：怎样报告结果？**把单次检查、完整训练结果和性能实验各自的配置、测量范围与结论讲清。已有训练可以直接作为实例；新实验用于补足尚未回答的问题。本次资料检查只提供部分代码与运行证据，不汇总你所有训练结果。实验设计与判定标准见 [实战与模拟面试](05-practice-and-mock.md)。
