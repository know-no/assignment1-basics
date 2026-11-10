# 从 PyTorch 到 llm.c：把训练原理落实到内存、梯度与执行顺序

本章依据本地 `llm.c` 的 `f1e2ace651495b74ae22d45d1723443fd00ecd3a`，用显式实现深入解释反向传播、数值、存储、同步和训练效率。题目可联系你已有的训练经验作答。本文对 llm.c 的实现结论来自源码核查，本次未执行它的 CPU/GPU 训练测试；这不限定你的个人实践范围。

## L01｜你读的 llm.c 究竟是哪一种训练实现？为什么要先说清楚？

**参考答案。** 本地至少要区分四个文件：`train_gpt2.c` 是 FP32 CPU 教学实现，显式写 forward、backward 和 AdamW；`train_gpt2.py` 用 PyTorch 表达 GPT-2 并提供对照；`train_gpt2_fp32.cu` 是单独的 FP32 CUDA 版本；`train_gpt2.cu` 是包含可配置精度、梯度累积、分布式和重计算的 CUDA 主路径。研究手工反向从 `.c` 开始，讨论现代训练工程再进入 `.cu`，否则会把不同版本的能力拼成一个不存在的实现。

GPT-2 对照模型用可学习绝对位置 embedding、LayerNorm 和 GELU，token embedding 与输出投影共享权重。训练目标同样是自回归 next-token likelihood；这不要求所有 GPT 类模型都采用相同位置编码或 FFN。介绍自己的 CS336 实现时，应按当前源码说明与 GPT-2 的结构差别。

**追问：CPU 入口是不是默认从零训练？** 不是。它显式读取 `gpt2_124M.bin`；该文件中的权重来自哪里，要继续检查生成它的命令和文件，不能仅凭入口名称判断。CUDA 主路径另有从模型描述构建随机初始化模型的函数。

**源码。** [CPU 入口](/Users/magician/dev/clion/llm.c/train_gpt2.c:1077)、[PyTorch 模型](/Users/magician/dev/clion/llm.c/train_gpt2.py:128)、[CUDA 随机初始化入口](/Users/magician/dev/clion/llm.c/train_gpt2.cu:562)、[精度定义](/Users/magician/dev/clion/llm.c/llmc/cuda_common.h:75)。

## L02｜为什么手写 backward 到处是 `+=`？漏掉一次会发生什么？

**参考答案。** 一个变量能沿多条路径影响 loss，链式法则要求把所有路径的贡献相加。以残差 `y=x+f(x)` 为例，`dL/dx = g + J_f(x)^T g`，其中 `g=dL/dy`。如果后到的梯度用赋值覆盖先到的贡献，就不是该网络的真实导数。

共享 embedding 更具体：同一份 `wte` 既用于输入查表，又用于输出词表分类，梯度必须是两部分之和。CPU 反向先由输出 matmul 写入 `grads.wte`，末尾 `encoder_backward` 再累加输入查表的贡献；同一个 token 在 batch 中重复出现，也必须累加到同一行。

```c
// train_gpt2.c 原逻辑节选；注释解释两条残差路径。
dinp1[i] += dout[i];  // 加法的第一条输入路径
dinp2[i] += dout[i];  // 加法的第二条输入路径
```

**追问：那为什么每步还要清零？** `+=` 同时承担“本次图的多条路径求和”和“多个 micro-batch 求和”。新 optimizer step 开始前要清掉旧参数梯度；累积周期内部不能清掉它。激活梯度只属于当前 micro-batch，不能把上一个 micro-batch 的中间梯度带进来。CPU `.c` 的 `gpt2_zero_grad` 同时清参数和激活梯度，直接把它挪进累积循环会清掉所需累积值。

**源码。** [残差反向](/Users/magician/dev/clion/llm.c/train_gpt2.c:442)、[清零与输出投影反向](/Users/magician/dev/clion/llm.c/train_gpt2.c:893)、[embedding 第二份梯度](/Users/magician/dev/clion/llm.c/train_gpt2.c:1004)。

## L03｜不用 autograd，你能推导 Linear 的反向并说明并行写冲突吗？

**参考答案。** 把 batch 与时间合并为 `N=BT`，令 `X∈R^{N×C}`、`W∈R^{O×C}`，前向为 `Y=XWᵀ+b`。给定上游 `G=∂L/∂Y∈R^{N×O}`：

\[
\frac{\partial L}{\partial X}=GW,\qquad
\frac{\partial L}{\partial W}=G^T X,\qquad
\frac{\partial L}{\partial b_o}=\sum_{n=1}^{N}G_{no}.
\]

例如两条样本共同用了 `W[0,0]`，它的梯度是两条样本贡献之和，不是某一条的梯度。CPU 实现计算 `dX` 时按 `(b,t)` 分配工作，因为每个工作单元写自己的输入行；计算 `dW/db` 时按输出通道 `o` 分工，一个线程负责该输出行并遍历全部样本，避免线程对同一权重梯度无保护地写入。

**追问：把所有循环直接加并行指令会更快吗？** 不一定。若把样本维并行后直接 `dW += ...`，会产生数据竞争；可用分块私有累积再归约、原子加，或把归约交给 GEMM。正确性、临时内存、归约开销和并行度需要一起考虑。

**源码。** [Linear 反向与两种并行划分](/Users/magician/dev/clion/llm.c/train_gpt2.c:231)。

## L04｜Attention 反向到底反传什么？为什么 softmax 不必显式构造 Jacobian？

**参考答案。** 对单个 head，令 `S=QKᵀ/√d+M`、`A=softmax(S)`、`O=AV`，给定 `G=∂L/∂O`，则

\[
dV=A^TG,\quad dA=GV^T,
\]
\[
dS_{ij}=A_{ij}\left(dA_{ij}-\sum_k A_{ik}dA_{ik}\right),\quad
dQ=dS K/\sqrt d,\quad dK=dS^T Q/\sqrt d.
\]

每一行 softmax 的导数是 `diag(a)-aaᵀ`，与上游向量相乘以后只剩一次点积和逐元素运算。CPU 教学版把这个 Jacobian-vector product 写成 `t2,t3` 双重循环，便于看公式；优化实现可以按上式做行归约，避免逐项展开 Jacobian。因果掩码禁止的边不参与前向，也不能在反向凭空产生有效贡献。

**追问：只存 softmax 输出够不够反向？** 对 softmax 自身够，因为它的导数能由 `A` 表达；整个 Attention 还需要 Q、K、V 等信息，或者重计算它们。不要把一个算子的保存需求推广成整个模块都不需要前向状态。

**源码。** [CPU Attention 反向四个阶段](/Users/magician/dev/clion/llm.c/train_gpt2.c:347)、[CUDA Attention 数据流](/Users/magician/dev/clion/llm.c/llmc/attention.cuh:195)。

## L05｜LayerNorm 为什么保存均值和 `rstd`？均值、方差也需要参与求导吗？

**参考答案。** 对一个 token 的 `C` 维向量，`μ=mean(x)`、`r=1/√(var(x)+ε)`、`u=(x-μ)r`、`y=γ⊙u+β`。均值、方差是输入的函数，不能在反向把它们都当常数。令 `h=g⊙γ`，其中 `g=∂L/∂y`，则

\[
dx=r\big[h-\operatorname{mean}(h)-u\operatorname{mean}(h\odot u)\big].
\]

`dγ` 是所有 token 的 `g⊙u` 之和，`dβ` 是 `g` 之和；这里 `mean` 沿单个 token 的通道轴，参数梯度的求和沿 batch、时间轴。保存每个 token 的 `μ,rstd` 只需 `O(BT)`，反向用它们和原输入重建 `u`，省掉重新计算统计量。若错误地只写 `dx=gγr`，就漏掉了均值和方差依赖。

**追问：这是否说明 LayerNorm 与 BatchNorm 的 train/eval 行为相同？** 不能。这里每个 token 独立计算通道统计，没有 BatchNorm 式 running mean/variance；因此这个 LayerNorm 的归一化公式不因 train/eval 切换而改变。模型若另有 dropout，模式仍可能影响其他模块。

**源码。** [统计量保存](/Users/magician/dev/clion/llm.c/train_gpt2.c:78)、[两次行归约及反向](/Users/magician/dev/clion/llm.c/train_gpt2.c:120)。

## L06｜为什么把所有参数放在连续内存里？`V=50257` 与 `Vp=50304` 有什么区别？

**参考答案。** 连续参数内存加偏移表让分配、清零、序列化、优化器遍历更直接，每个字段仍指向自己的逻辑 tensor。代价是大小、排列、dtype 必须严格一致；某个偏移错了会读到另一个 tensor，形状表正确并不自动保证运算正确。

`V` 是真实词表大小，`Vp` 是为了对齐等工程目的补齐后的存储维度。补齐槽位不是新 token：softmax 分母和 loss 必须只覆盖前 `V` 项，不能让无效类别分走概率；CPU 实现把 padding 概率置零，反向只写真实词表项。举例只有两个真实 token，却误把两个 padding logits 一并归一化，即使四个 logits 相等，正确标签概率也会从 `1/2` 变成 `1/4`。

**追问：模型 checkpoint 能直接按 Python `state_dict` 字典顺序裸写吗？** 不应依赖隐含顺序。跨实现要规定 tensor 顺序、维度、转置、精度、header/version 和真实/补齐词表大小，再逐项验证。连续布局减少管理成本，也提高了协议不一致时的破坏范围。

**源码。** [尺寸与连续布局](/Users/magician/dev/clion/llm.c/train_gpt2.c:556)、[真实词表归一化](/Users/magician/dev/clion/llm.c/train_gpt2.c:449)、[padding 梯度边界](/Users/magician/dev/clion/llm.c/train_gpt2.c:502)。

## L07｜为什么把 softmax、交叉熵与它们的反向融合？那条 `__syncthreads()` 为什么不能删？

**参考答案。** 训练分类头通常只需要每个 token 的 loss 和 `dlogits=(p-onehot(y))/N`，不必将整个 `BT×V` 概率矩阵写回再读取。llm.c 的 fused classifier 计算归一化统计、目标 token 的 loss，然后把 logits 缓冲区原地改写为 dlogits；下一步输出投影的 backward 正好消费这块内存，减少中间存储和带宽流量。

```c
// llmc/fused_classifier.cuh 原逻辑节选，注释为教学补充。
if (threadIdx.x == 0) {
    float prob = expf((float)logits[idx * P + ix] - sp.Offset) * sp.Scale;
    losses[idx] -= logf(prob); // 仍要读取旧 logits
}
__syncthreads();              // 确保 thread 0 已读完计算 loss 所需的旧 logit，再允许原地写梯度
// 随后 logits 槽位会被 (prob - indicator) * dloss 覆盖。
```

若提前覆盖，算 loss 的线程可能把已经变成梯度的值当原 logits，出现错误甚至 inf。同步保护的是明确的读写依赖。**融合不等于任何数值问题都消失**：当前 loss 仍是先算 `prob` 再 `log(prob)`，极端小概率仍可能下溢；更稳定的代数表达是 `logsumexp(z)-z_y`。

**追问：可以马上复用任意激活内存吗？** 必须确认最后一个读它的消费者已经完成。此处 dlogits 的消费者是分类头 matmul backward；不能在该消费者结束前把相同 buffer 拿给别的算子当 scratch。

**源码。** [融合与同步](/Users/magician/dev/clion/llm.c/llmc/fused_classifier.cuh:65)、[原地结果的下一消费者](/Users/magician/dev/clion/llm.c/train_gpt2.cu:817)。

## L08｜怎么证明自己写的反向正确？loss 能下降够不够？

**参考答案。** 不够。部分梯度写错时也可能靠剩余参数拟合数据。应分层验证：先给定固定小输入比较前向，再比较每个参数与输入梯度，再比较一次 optimizer 更新，最后比较连续数步 loss/参数轨迹。参考可以是独立的 PyTorch 实现；更底层的小算子用双精度中心差分 `g_i≈[L(θ+εe_i)-L(θ-εe_i)]/(2ε)` 检查，不把数值差分当大模型训练方法。

误差要同时看绝对误差、相对误差、最大异常位置。接近零的梯度不适合只看相对误差；FP16/BF16 与不同归约顺序通常需要不同容差。先固定输入、权重、随机状态，关闭不必要的随机性；出现分歧时从最早分歧的算子定位。

**追问：llm.c 已经怎么做了？** `test_gpt2.c` 从 Python 导出的 debug state 读取参考 logits、loss、各参数梯度，比较第一步，然后核对十步训练 loss。那是测试设计，不代表当前机器已经执行通过；本材料只检查了其源码。

**源码。** [参考状态读取](/Users/magician/dev/clion/llm.c/test_gpt2.c:68)、[前向比较](/Users/magician/dev/clion/llm.c/test_gpt2.c:115)、[梯度与十步更新比较](/Users/magician/dev/clion/llm.c/test_gpt2.c:150)。

## L09｜梯度累积为什么除以 micro-batch 数？多卡再平均会不会多除一次？

**参考答案。** 假设每卡每个 micro-batch 都有 `BT` 个有效 token，累积 `A` 次，共 `D` 卡，希望优化 `DBTA` 个 token 的平均 loss。每个 micro-batch 的平均 loss 再除以 `A`，本卡累积后是本卡全部 token 的平均梯度；对 `D` 卡梯度取平均就得到全局平均，不是重复除法。

例如 `B=2,T=4,A=2,D=2`，总共 32 个 token；每卡每个 micro-step 的单 token 系数是 `1/16`，跨两卡平均后是 `1/32`。llm.c CUDA 在 fused classifier 传入 `dloss=1/(B*T*A)`，参数梯度只在 `micro_step==0` 清零，最后一个 micro-step 才发起跨卡归约。

**追问：各 micro-batch 有效 token 数不同怎么办？** 不能简单平均各 batch 的 mean loss，否则短 batch 的每个 token 权重更大。应按有效 token 总数归一化。如果使用默认取平均的 DDP，并希望获得全局 token mean，可让每卡局部 loss-sum 乘 `D/N_global`，并保证所有 rank 对分母的定义一致。不要再机械除以 `A`。

**源码。** [清零、归一化与原地反向入口](/Users/magician/dev/clion/llm.c/train_gpt2.cu:788)、[最后一次 micro-step 才归约](/Users/magician/dev/clion/llm.c/train_gpt2.cu:928)、[跨卡取平均](/Users/magician/dev/clion/llm.c/llmc/zero.cuh:532)。

## L10｜BF16 有 FP32 那样的指数范围，为什么还保留 FP32 master weights？

**参考答案。** 指数范围影响能表示多大、多小的数，尾数精度影响相邻可表示值之间的间隔；两者不是一回事。BF16 对溢出更宽容，但微小权重更新仍可能被舍入吞掉。若权重约为 1，更新量为 `1e-4`，直接把每步结果舍入回 BF16，单步变化可能不可见；FP32 master weights 能累积这些小变化，再生成供前后向使用的低精度副本。

llm.c CUDA 默认保留 FP32 master weights，Adam 一阶/二阶矩也是 FP32；`floatX` 默认 BF16。更新 kernel 先算 FP32 新权重，用 stochastic rounding 写低精度参数，并把 FP32 结果保存到 master。随机舍入在相邻可表示值间按距离随机选择，减少系统性的舍入偏差，但不使某一次更新变成精确 FP32。

**追问：loss scaling 解决同一问题吗？** 它主要把反向梯度放大，降低低精度小梯度下溢的风险；更新前要反缩放。master weights 解决更新累积精度，二者作用不同。当前 llm.c 的精度定义明确标注 FP16 scaler 未实现，且 checkpoint 加载路径拒绝 FP16，不能说“换成 FP16 一样完整支持”。一般 AMP 中先完成全部累积，再 `unscale_`、裁剪、step。[PyTorch AMP 示例](https://docs.pytorch.org/docs/2.14/notes/amp_examples.html)

**源码。** [dtype 边界](/Users/magician/dev/clion/llm.c/llmc/cuda_common.h:81)、[默认 master 权重](/Users/magician/dev/clion/llm.c/train_gpt2.cu:344)、[更新与舍入](/Users/magician/dev/clion/llm.c/llmc/adamw.cuh:18)、[FP16 加载限制](/Users/magician/dev/clion/llm.c/train_gpt2.cu:454)。

## L11｜“模型参数只占几百 MB，为何训练 OOM？”如何先做内存账？

**参考答案。** 参数只是训练常驻状态的一项。就 llm.c 默认 BF16 CUDA 路径且启用 master weights、无分片而言，每个参数包含 BF16 权重 2 字节、BF16 梯度 2 字节、FP32 master 4 字节、FP32 一阶矩 4 字节、FP32 二阶矩 4 字节，共约 `16P` 字节；还没算激活、logits、scratch、库 workspace、数据、分配对齐等。这个数依赖实现，不能套用到所有 PyTorch AMP 训练。

假设 `P=1亿`，仅这些状态约 1.6 GB（十进制）。若 `B=8,T=1024,V≈5万`，单份 BF16 logits 已约 `8×1024×50000×2≈0.82 GB`。朴素 Attention 的矩阵按 `L×B×H×T²` 增长；减半 batch 主要减少激活，不会把参数和 Adam 状态也减半。

**追问：本实现 ZeRO-1 后怎么算？** 它仍分配完整低精度权重和完整梯度 buffer，但 master/m/v 按 rank 分片，因此这部分近似为 `4P+12P/D` 字节，而不是 `16P/D`。真正需要实测峰值，因为临时 buffer、通信和激活可能主导。

**源码。** [完整梯度与分片 optimizer 状态分配](/Users/magician/dev/clion/llm.c/train_gpt2.cu:367)、[激活尺寸](/Users/magician/dev/clion/llm.c/train_gpt2.cu:219)。

## L12｜Activation checkpointing 为什么能省内存？为什么它可能同时让 tokens/s 提升？

**参考答案。** 反向需要若干前向中间值；可以保存它们，也可以在反向用仍保留的输入重算。重算用额外计算换较少的峰值存储。llm.c 的 `recompute=1` 只保留一层规模的 GELU 输出 scratch，反向用保存的 GELU 输入重建；`recompute=2` 进一步重算 LayerNorm 输出。这里是特定激活重计算策略，不等同于把任意完整 Transformer block 全部 checkpoint。

例如原先保存 `L×B×T×4C` 个 GELU 输出，改为 `B×T×4C` 的共享 buffer，节省约 `(L-1)BT4C` 个该 dtype 的元素；但 GELU 输入等其他状态仍然保存。顺序是“重算当前层 → 当前层 backward 消费 → 下一层复用 buffer”，不能在当前消费者结束前覆盖。

**追问：增加计算怎么还可能变快？** 若节省内存使 micro-batch 增大、减少累积轮数，或避免统一内存迁移，整步吞吐可能改善；固定 batch/其他条件下也可能变慢，必须测端到端时间。这个收益是条件性的，不能把“省内存”直接等同于“提速”。

**源码。** [按 recompute 选择保存量](/Users/magician/dev/clion/llm.c/train_gpt2.cu:219)、[重算后立即供反向使用](/Users/magician/dev/clion/llm.c/train_gpt2.cu:894)。

## L13｜FlashAttention 为什么更省显存？它是不是把 Attention 的计算量变成了线性？

**参考答案。** 精确 dense Attention 仍需要处理合法的 query-key 对，长序列下主计算仍是二次量级。FlashAttention 的核心是分块计算、在线维护 softmax 统计与输出，减少把完整 `T×T` 中间矩阵写到 HBM 再读回的流量，而不是把 dense Attention 换成近似线性注意力。反向可利用保存的统计重计算所需概率块。[FlashAttention 原论文](https://arxiv.org/abs/2205.14135)

本地 llm.c 的实际分支很清楚：非 cuDNN 路径保存 `L×B×H×T×T` 的 attention 张量；启用 cuDNN 的路径这里保存 `L×B×H×T` 的 FP32 统计。后者的总训练内存仍包括 QKV、残差、MLP、logits，所以不能说“整个模型显存变为某一个公式”。

**追问：输出必须 bitwise 一样吗？** 数学上是同一个精确注意力目标，浮点运算顺序、计算精度和 kernel 实现可能导致数值差异；应使用合理容差对比 logits/梯度，再验证训练轨迹。精确算法不等于逐位相同。

**源码。** [两种存储分支](/Users/magician/dev/clion/llm.c/train_gpt2.cu:229)、[反向选择 cuDNN 或普通 Attention](/Users/magician/dev/clion/llm.c/train_gpt2.cu:910)。

## L14｜DDP 和 ZeRO 分别解决什么？为什么 llm.c 的 ZeRO-1 也出现 ReduceScatter？

**参考答案。** 数据并行让不同 rank 处理不同样本，并保持模型更新一致；普通方式每卡有完整参数、梯度和 optimizer 状态。ZeRO 消除这些状态的跨卡冗余：阶段 1 分片 optimizer 状态，阶段 2 再分片梯度，阶段 3 再分片参数。[DeepSpeed ZeRO 说明](https://www.deepspeed.ai/tutorials/zero/)

本地 `zero_stage=1` 的实际流程是：反向仍产生完整梯度 → ReduceScatter 将平均后的梯度分片交给各 owner → 每个 owner 用自己的 m/v/master 更新对应参数 → AllGather 更新后的低精度参数，使下一次前向又能访问完整模型。因此看到 ReduceScatter 不能直接判定实现了完整 ZeRO-2：必须看梯度 buffer 的实际分配和生命周期。当前 `set_zero_configs` 明确不支持阶段 2/3。

```text
rank 0：局部样本 → 完整局部梯度 ─┐
                               ├→ ReduceScatter → 各自更新负责的参数片 → AllGather → 完整新参数
rank 1：局部样本 → 完整局部梯度 ─┘
```

**追问：每卡独立算 loss，为什么参数不会越训越不同？** 在初始参数与 optimizer 状态对应一致、每卡应用相同的全局平均梯度及更新规则的前提下，普通 DDP 参数保持同步；分片更新则通过 owner 更新加 AllGather 达成同样目标。仅广播 loss 标量没有这个作用。

**源码。** [AllReduce/ReduceScatter 分支与 stage 边界](/Users/magician/dev/clion/llm.c/llmc/zero.cuh:514)、[分片更新和 AllGather](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1071)。

## L15｜为什么要先把梯度聚合完，再算全局范数和裁剪？

**参考答案。** 训练目标对应的是整个有效 batch 的梯度 `g`；范数裁剪是 `g←g·min(1,c/||g||₂)`，这是非线性操作。先逐个 micro-batch 或逐卡裁剪再平均，通常不等于先平均再裁剪。例如两卡标量梯度为 100 和 -99，正确平均是 0.5，阈值 1 时无需裁剪；分别裁剪成 1 和 -1 后平均变成 0，更新方向信息被改变。

分片情况下，完整平方范数是所有互不重叠分片的平方和之和，再开平方；若每卡已经拥有相同的完整平均梯度，就不应再把各卡完整范数平方相加，否则人为放大 `√D` 倍。本地 CUDA 正是区分这两种情况，最后把 `grad_scale` 传给 AdamW，而不是必须另起一个 kernel 改写整份梯度。

**追问：梯度裁剪能修复 NaN 吗？** 不能可靠修复。`NaN` 与范数归约会传播，inf 乘零也可能得到 NaN；要在更新前检查有限性，记录首个异常位置/样本并定位根因。裁剪约束的是有限但过大的更新信号。

**源码。** [分片与复制梯度的范数](/Users/magician/dev/clion/llm.c/train_gpt2.cu:992)、[最终裁剪系数传入更新](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1840)、[更新消费 grad_scale](/Users/magician/dev/clion/llm.c/llmc/adamw.cuh:26)。

## L16｜恢复权重与恢复训练有什么区别？为何还保存“上一次更新前的 RNG”？

**参考答案。** 推理常只需要模型权重和配置；续训还依赖 optimizer 的 m/v、master weights、step、学习率计划、数据位置、shuffle 排列及 RNG 等。只恢复权重会改变下一步输入或更新量，不能声称无缝续训。llm.c 将模型权重与每个 rank 的状态分别保存，所有 rank 写完再由 rank 0 写 DONE 标记，避免把尚未写完的一组文件当成完整 checkpoint。

这里还有一个精细依赖：低精度参数是 master weights 经随机舍入得到的。如果只恢复 FP32 master，再用新的随机数舍入，会得到不同的低精度权重。代码保存最近一次更新前的 RNG，用它重建同一份低精度参数，再恢复继续训练所需的最终 RNG。

**追问：保存这些就能保证跨硬件完全复现吗？** 不能。当前加载还约束 world size/rank；数据、配置、软件版本、kernel 选择、非确定性操作都可能影响轨迹。代码有 bit-perfect 恢复的设计目标，并不等于我们已经在任意环境验证了这个保证。

**源码。** [保存内容](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1209)、[按旧 RNG 重建低精度权重](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1281)、[数据位置恢复](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1290)、[DONE 写入顺序](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1316)。

## L17｜GPU 利用率高就说明训练高效吗？如何解释 tokens/s 与 MFU？

**参考答案。** 利用率高只能说明设备在忙，可能忙于低效 kernel、频繁的小算子或数据搬运。tokens/s 是单位时间实际处理的 token 数，要说明是单卡还是全局、是否包含验证/保存、是否排除 padding。llm.c 的训练步吞吐计数为 `D×B×T×A / step_time`，计时使用 CUDA event 并等待结束，且统计平均时排除首步初始化影响。

MFU 是“模型有用 FLOPs/秒”与指定精度下设备峰值之比。常见 `6P` 每 token 近似来自主要权重矩阵的前向约 `2P`，反向 dX、dW 再约 `4P`；Attention 随上下文增长的计算需要另计。llm.c 本地估算是 `6P+6LCT` 每 token，属于其计数约定，不能把它当所有模型、所有 kernel 的精确执行 FLOPs。重计算增加了实际执行 FLOPs，但未必增加定义中的模型有用 FLOPs。

**追问：怎么找慢在哪里？** 固定模型、数据、`B/T/A/D`、精度和验收质量，先分解数据准备、forward、backward、通信、optimizer、同步时间，再用 profiler 看最重算子和空隙。测到 GEMM 主导再考虑形状/Tensor Core；通信主导再看累积与重叠；CPU/I/O 空档主导则检查 loader。不能仅凭 GPU 利用率选优化手段。

**源码。** [MFU 的具体公式](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1126)、[整步计时、吞吐和 warmup](/Users/magician/dev/clion/llm.c/train_gpt2.cu:1825)。

## L18｜多卡训练突然 hang，为什么要先查“最后一个一致完成的阶段”，而不是先改 NCCL 参数？

**参考答案。** Collective 要求各 rank 按兼容顺序参与。某个 rank 在数据读取、CUDA 错误、不同控制分支或 OOM 处先失败，其他 rank 可能只表现为等待通信。首先收集所有 rank 的错误与 step/micro-step/阶段标记，找到最早偏离；检查 rank/world size、数据迭代次数、tensor shape/dtype、是否有 rank 提前退出，再判断链路或通信库是否为首因。DDP 的官方设计也要求一致的 collective 顺序。[PyTorch DDP 说明](https://docs.pytorch.org/docs/2.14/notes/ddp.html)

本地 llm.c 为了重叠通信与反向，将 compute stream 的 event 交给 NCCL stream 等待，再提交当前层归约；主线程能继续排后续工作。这说明有重叠机会，不保证实际 trace 必然重叠，也不消除“先写完梯度再通信、通信完成再更新”的依赖。当前 backward 末尾还使用 `cudaDeviceSynchronize()`。

**追问：NaN 与 hang 如何采用同一种排查思想？** 都找“第一处状态失真”，不要只盯最终报错。NaN 追第一个非有限 tensor及其输入，hang 追第一个未完成阶段和不同 rank 的分叉；用小 shape、固定 batch、单卡/少卡复现，再逐项恢复优化。排查建议不是在声称本地已经出现或修好了这些故障。

**源码。** [compute/NCCL stream event 依赖](/Users/magician/dev/clion/llm.c/llmc/zero.cuh:509)、[逐层通信提交与最终同步](/Users/magician/dev/clion/llm.c/train_gpt2.cu:928)。
