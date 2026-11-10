# CS336 Basics: Code How and Why Notes

这个文档用于记录各模块的两类信息：

- How: 代码具体做了什么，张量怎么流动，关键公式是什么。
- Why: 为什么这样实现，和其他实现相比的取舍是什么。

## SwiGLU Gated FFN (`cs336_basics/ffn.py`)

### How
当前 `FFN.forward` 的核心逻辑是：

1. `gate_linear = x @ w1`
2. `gate = swish(gate_linear)`
3. `up = x @ w3`
4. `intermediate = gate * up`
5. `out = intermediate @ w2`

对应公式：

`FFN(x) = (swish(xW1) \odot (xW3)) W2`

这里 `\odot` 是逐元素乘法。和经典两层 FFN（`activation(xW1)W2`）相比，这里多了一条并行分支 `xW3`，再通过门控融合。

另外，代码中 `dff` 默认是 `8/3 * d_model`（见 `__init__`），这是常见的 SwiGLU 配置，用于在引入门控分支后保持参数量和计算量在合理范围。

### Why
选择 SwiGLU 风格 Gated FFN 的主要原因：

1. 更强表达能力：门控让模型可以按输入动态调节信息通道，不再只有单一路径非线性变换。
2. 更好的经验效果：在 LLM/Transformer 实践中，SwiGLU 通常比 ReLU/GELU 的经典 FFN 有更好的 loss/perplexity 表现。
3. 训练更平滑：`swish` 是平滑激活函数，梯度性质通常更友好，配合门控常带来更稳定的优化过程。
4. 工程上已被验证：LLaMA 系列等现代模型广泛采用这一配方，属于高性价比默认选择。

### Quick Contrast (vs. classic FFN)

- Classic FFN: `activation(xW1)W2`
- SwiGLU FFN: `(swish(xW1) * (xW3))W2`
- Difference: SwiGLU 多了门控分支和逐元素门控融合，表示能力更强，通常效果更好。

## Gradient Clipping (`cs336_basics/clip_gradient.py`)

### How
当前 `clip_gradient(parameters, max_l2_norm)` 做的是全局 L2 norm 裁剪：

1. 收集所有有梯度的参数：`grads = [p.grad.data for p in parameters if p.grad is not None]`
2. 计算全局梯度范数：`total_norm = sqrt(sum_i ||g_i||^2)`
3. 仅当 `total_norm > max_l2_norm` 时进行缩放：
   `scale = max_l2_norm / total_norm`
4. 原地缩放每个梯度：`g.mul_(scale)`

这等价于把“整体梯度向量”长度限制到 `max_l2_norm`，但保持方向不变。

在训练流程中的顺序是：

1. `loss.backward()`
2. `clip_gradient(...)`
3. `optimizer.step()`

### Why
这样做的核心目的：

1. 防止梯度爆炸：当某一步梯度异常大时，避免参数更新过猛。
2. 稳定训练：减少 loss 突然震荡或发散的概率。
3. 保护优化器：特别是在大模型训练中，梯度极值会对 AdamW 等优化器状态产生长期负面影响。

### Quick Contrast (vs. no clipping / per-element clipping)

- No clipping: 梯度可能偶发极大，更新步长失控，训练不稳定。
- Per-element clipping: 直接截断每个元素，会明显改变梯度方向。
- Global norm clipping (当前实现): 按比例统一缩放，方向基本保持，通常是更常见的做法。

## RMSNorm (`cs336_basics/rms_norm.py`)

### How
当前 `RMSNorm.forward` 的流程：

1. 记录输入精度：`in_dtype = x.dtype`
2. 先把输入转到 `float32`：`x = x.to(torch.float32)`
3. 计算最后一维的均方根：
   `rms = sqrt(mean(x^2, dim=-1, keepdim=True) + eps)`
4. 归一化并施加可学习缩放参数：
   `y = (x / rms) * weight`
5. 把输出转回原始精度：`y.to(in_dtype)`

对应公式：

`RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * gamma`

其中 `gamma` 就是代码里的 `self.weight`。

### Why
选择 RMSNorm（而不是 LayerNorm）的主要考虑：

1. 更简洁：RMSNorm 不做去均值（不减 `mean(x)`），只按幅值归一化，计算更轻。
2. 工程实践有效：在 LLM 中，RMSNorm 是常见配置，通常能提供稳定训练和良好性能。
3. 数值稳定性更好：实现里先转 `float32` 再算平方和开方，能减少 `bf16/fp16` 下的舍入误差和溢出风险。
4. `eps` 防止除零：当某些 token 表示幅值很小时，`eps` 保证分母不会变成 0。

### Quick Contrast (vs. LayerNorm)

- LayerNorm: 对 `x` 先去均值再按标准差归一化。
- RMSNorm: 不去均值，只按 RMS 缩放。
- Difference: RMSNorm 更省计算、实现更简洁；在很多 Transformer/LLM 里是高性价比选择。

## RoPE (`cs336_basics/rope.py`)

### How
在当前代码路径里，注意力模块使用的是 `StrictRoPE`（见 `casual_multi_head_self_attention.py`）。其实现流程是：

1. 预计算频率：
   `inv_freq = 1 / theta^(arange(0, d_k, 2) / d_k)`
2. 用位置索引 `t` 与 `inv_freq` 做外积，得到每个位置和每个频率的相位。
3. 通过 `repeat_interleave(..., 2)` 让每个相邻维度对 `(2i, 2i+1)` 共享同一相位。
4. 缓存 `cos_cached` / `sin_cached`，前向时按 `token_positions` 直接索引。
5. 对每对相邻特征做旋转：`(x_even, x_odd) -> (-x_odd, x_even)`。
6. 套用 RoPE 公式：
   `x_rot = x * cos + rotate(x) * sin`。

### Why
使用 RoPE 的核心原因：

1. 把位置信息注入到 `q/k` 中：无需额外可学习位置向量，直接在向量空间做旋转。
2. 更适合相对位置信息：attention 点积天然编码相对位移关系，这也是 RoPE 在 LLM 中广泛使用的原因。
3. 可缓存高效：`cos/sin` 预计算后反复复用，推理阶段增量解码也方便。
4. 与测试约定对齐：当前 `StrictRoPE` 使用“相邻偶奇位成对旋转”，和作业测试快照一致。

### Quick Contrast (vs. absolute position embedding)

- Absolute embedding: 直接把位置向量加到 token embedding 上。
- RoPE: 对 `q/k` 进行位置相关的旋转变换。
- Difference: RoPE 更偏向建模相对位置信息，通常对长上下文泛化更友好。

### Implementation Note

`rope.py` 里还有 `OptimizedRoPE` 和 `OptimizedRoPEFixed`：

- `OptimizedRoPE` 使用“前半/后半维度配对旋转”，与你当前测试约定不一致。
- `OptimizedRoPEFixed` 修正为“相邻偶奇位成对旋转”，行为与 `StrictRoPE` 对齐。

## Training Pipeline (`cs336_basics/train.py`)

### How
`train.py` 是一个完整训练入口，逻辑可以按 8 步看：

1. 参数解析与输入校验（`parse_args`）
- 支持两种数据入口：
  - 直接给 token 文件：`--train-data/--val-data`
  - 给原始文本：`--train-text/--val-text`
- 支持 `byte` 和 `bpe` 两种 tokenizer 模式。

2. 数据集构建（`make_datasets`）
- 若输入已是 token 文件，直接 `memmap` 打开。
- 若输入是文本：
  - `byte` 模式把原始字节写成 `uint8` memmap。
  - `bpe` 模式先用 tokenizer 编码，再写成 `uint32` token bin。

3. 采样 batch（`sample_batch`）
- 在 1D token 流上随机选起点，取长度 `context_length + 1` 的窗口。
- 切成：
  - `x = tokens[:, :-1]`
  - `y = tokens[:, 1:]`
- 即标准 next-token prediction。

4. 模型与优化器初始化
- `SimpleTransformer(...).to(device)`
- `AdamWOptimizer(...)`
- 可选从 checkpoint 恢复（`--resume`）。

5. 每步学习率调度
- 每次迭代用 `schedule_learning_rate(...)` 计算 lr。
- 再通过 `set_learning_rate(...)` 写回 optimizer。

6. 训练 step
- `optimizer.zero_grad()`
- `logits = model(x)`
- `loss = cross_entropy(logits, y)`（可切换自定义实现）
- `loss.backward()`
- 可选 `clip_gradient`（可切换自定义实现）
- `optimizer.step()`

7. 评估与日志
- 每 `log_every` 打印训练 loss/lr。
- 每 `eval_every` 在 train/val 上做 `eval_iters` 次采样求均值 loss。
- 可选接入 wandb。

8. 保存
- 每 `save_every` 保存 checkpoint（模型、优化器、迭代步）。
- 启动时把完整配置写到 `config_out`，方便复现。

### Why
这个训练脚本的设计取舍主要是：

1. 统一入口，便于实验
- 文本输入和 token 输入共用一套训练代码，减少重复逻辑。

2. 大数据友好
- 使用 `np.memmap` 按需读取，不必把全量 token 一次性载入内存。

3. 复现友好
- 固定随机种子 + 保存配置 + checkpoint 恢复，使实验可追踪、可续跑。

4. 可插拔教学结构
- 交叉熵与梯度裁剪支持“自定义实现优先，torch 回退”，方便作业逐模块替换与对照。

5. 稳定训练优先
- 学习率 warmup/cosine 调度 + AdamW + 梯度裁剪，是 Transformer 训练的常见稳定组合。

### Quick Contrast (vs. minimal toy trainer)

- Toy trainer: 常把数据一次性读入内存、固定学习率、无恢复机制。
- Current `train.py`: 支持流式数据、调度、评估、日志和 checkpoint，更接近可长期运行的训练脚本。

## Autoregressive Decoding (`cs336_basics/generation.py`)

### How
`generation.py` 负责“给定模型 logits，如何采样并逐 token 生成”。核心由三层组成：

1. `_sample_from_logits(logits, temperature, top_p)`
- 输入是 1D `logits`（单步、单位置）。
- `temperature == 0` 时走贪心：`argmax`。
- 否则先做温度缩放：`scaled_logits = logits / temperature`。
- 再 softmax 得概率（可切换自定义 stable softmax）。
- 若 `top_p < 1`，执行 nucleus sampling：按概率从大到小累计，只保留累计质量到 `top_p` 的最小集合，再重归一化。
- 最后 `torch.multinomial` 采样下一个 token。

2. `decode(model, prompt_token_ids, max_new_tokens, ...)`
- 维护 `output_ids = prompt + generated`。
- 每一步都把当前上下文喂给模型，取最后一个位置的 logits 作为“下一 token”分布。
- 若模型有 `context_length`，只截取最后 `context_length` 个 token（滑动窗口）。
- 采样出 `next_token_id` 后追加到 `output_ids`。
- 若命中 `eos_token_id` 则提前停止。

3. `decode_text(...)`
- 用 tokenizer 把 `prompt` 编码成 token id。
- 查 `eos_token` 对应 id。
- 调用 `decode(...)` 拿到 token 序列后再解码回文本。

### Why
这份实现的主要设计点：

1. 采样策略可控
- `temperature` 控制随机性强弱；`top_p` 控制候选集合大小，通常比纯 top-k 更自适应。

2. 兼顾质量和多样性
- `temperature=0` 可复现、稳定；`temperature>0` + `top_p<1` 可提升文本多样性。

3. 适配固定上下文模型
- 使用滑动窗口截断输入，确保不会超过模型最大上下文长度。

4. 工程上稳妥
- `@torch.no_grad()` + `model.eval()` 防止无谓梯度开销；结束后恢复训练态，避免影响外部训练代码。

### Quick Contrast (vs. greedy-only decoding)

- Greedy-only: 每步只取最大概率 token，稳定但容易重复、模式单一。
- Current decoding: 支持贪心和随机采样两种路径，可按任务在稳定性与多样性间调节。

## Generation CLI (`cs336_basics/generate.py`)

### How
`generate.py` 是推理脚本入口，主要做“装配”：

1. 解析命令行参数
- checkpoint/config 路径、prompt 或 interactive 模式、采样参数（`max_new_tokens/temperature/top_p`）、tokenizer 配置等。

2. 加载训练配置（可选）
- 读取 `train_config.json`，作为模型结构和 tokenizer 信息的默认来源。

3. 构建模型并加载权重（`build_model`）
- 优先用 CLI 覆盖参数，否则回退到 config。
- 初始化 `SimpleTransformer` 后从 checkpoint 读取 `model_state_dict` 并 `eval()`。

4. 构建 tokenizer（`build_tokenizer`）
- `auto` 模式会根据 config 的 `tokenizer_mode` 自动选择。
- `byte` 模式使用 `ByteTokenizer`。
- `bpe` 模式从 vocab/merges 构建 `Tokenizer`。

5. 调用 `decode_text(...)`
- one-shot: 对单个 `--prompt` 生成并打印。
- interactive: 循环读入用户 prompt，持续生成直到 `exit/quit`。

### Why
`generate.py` 的价值在于把“训练产物”无缝变成“可用推理接口”：

1. 训练/推理解耦
- 采样算法放在 `generation.py`，CLI 脚本只做加载与参数编排，职责清晰。

2. 复现实验方便
- 默认读取训练时导出的 config，减少手动同步模型超参数的错误。

3. 交互与批量都支持
- 既能一次性生成，也能命令行交互调参，适合调试采样行为。

4. tokenizer 自动对齐
- `tokenizer=auto` 降低“训练用 BPE、推理误用 byte”的配置错配风险。

### Quick Contrast (vs. hard-coded inference script)

- Hard-coded script: 模型尺寸、tokenizer、路径常写死，迁移 checkpoint 容易出错。
- Current `generate.py`: 通过 config + CLI override 组合，通用性和可维护性更好。
