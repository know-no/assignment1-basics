# 本次读取的训练残留与源码记录

核验日期：2026-10-26，Asia/Shanghai。本文只记录这次读取到的文件和执行的检查。你已明确还做过其他训练；这里的第 4000 步 checkpoint 是一个实例，不是全部训练历史，也不能用来推断你只训练到过 4000 步。面试题的覆盖与难度按训练原理和工程问题设置，不受这份残留限制。

## 1. 已读取的实物

| 实物 | 本次读到的内容 | 合理结论 |
|---|---|---|
| `checkpoints/train_config.json` | TinyStories 路径、GPT-2 BPE fixtures、CPU、B=32、T=256、计划 5000 步 | 描述某次训练的配置；本身不证明完成全部计划 |
| `checkpoints/latest.pt` | iteration=4000；57 个模型参数张量，32,026,368 个 FP32 参数；57 组优化器状态的 step 都是 4000，m 均非全零 | 是训练执行过并保存状态的实质性证据，明显强于只有空目录或命令 |
| checkpoint 中的 Adam 配置 | lr=3e-5、betas=(0.9,0.95)、eps=1e-8、weight_decay=0.1 | 与外置调度配置在 4000 步的值相符 |
| 验证 token bin | 5,535,291 个 uint32 ID，范围 0…50256，文件 22,141,164 bytes | 保留了可用于有限前向检查的验证数据 |
| 配置所指训练 token bin | 当前路径不存在 | 不能直接复原完整历史数据顺序或不补数据就重跑 |
| 当前模型源码 | RMSNorm、RoPE、SwiGLU、未绑定 embedding/head、全词表 logits | 可以具体解释自己的训练链路和设计选择 |
| CS336 tokenizer 源码 | Python BPE 训练、编码、解码 | 本次 LM 训练配置使用 GPT-2 fixtures，由 Python 管道处理 |
| `karpathy/bpe-tokenizer` 源码 | C++17 原始字节级 BPE 的单文本训练、编码、解码主链 | 支撑 C++ BPE 核心算法实现经历；不等于正则、特殊 token、序列化等扩展接口都已完成 |

按配置且每步有效 token 都为 `32×256` 推算，4000 步对应 **32,768,000 个训练目标位置的累计呈现量**；随机抽样可以重复，因此不是“3277 万个不同 token”，也不是完整遍历语料的证明。第一轮学习率是零，但仍计算梯度和更新 Adam 状态。

这个 checkpoint 不含对应 run 的 train/val loss 序列、最佳指标、耗时、GPU 吞吐或训练源码版本；外置配置也没有跟它做哈希绑定。这限制的是从这些文件能还原的信息，不表示你没有相应经验或其他训练结果。

## 2. 本次新增的验证

通过只读脚本 [inspect_checkpoint.py](evidence/inspect_checkpoint.py) 用 `weights_only=True` 加载 checkpoint、核对参数与优化器元数据；所有模型参数有限，当前模型 `strict=True` 加载成功。脚本没有执行 backward 或 optimizer step。

随后用现存验证文件的四个固定窗口，每次 B=1、T=64，合计 **256 个目标 token** 做当前 CPU 前向检查。logits 均有限，平均 CE 为 **3.976067**。这只是当前代码可运行、加载与基本数值正常的 smoke check；它不是全量验证 loss，不是历史最佳指标，长度也不同于原配置 T=256。窗口位置、四个 loss、文件哈希、torch 版本均保存在 [JSON 收据](evidence/checkpoint-inspection.json)。

本次现有测试结果：

- 模型、nn utilities、optimizer、data、serialization 五个测试文件：**19 passed，1 failed**。失败为 `tests/adapters.py:492` 的 `run_silu` 仍抛 `NotImplementedError`，不是根据测试输出推断训练模型缺少 SiLU。[原始输出](evidence/core-tests.log)
- tokenizer/BPE 轻量选择：**25 passed，3 deselected**。跳过了 5 MB 特殊词训练与两项内存测试，不能称为 tokenizer 全套通过。[命令与行为探针](evidence/tokenizer-inspection.md)
- 本次准备资料没有新跑完整训练、CUDA 或分布式训练；llm.c 相关实现结论来自源码分析。这是本次检查范围，不是对你其他训练经历的判断。
- 补充 C++ 仓库：临时目录的 **Debug 构建成功**；唯一 CTest 聚合目标先通过 round-trip，随后在 `vocab_size()` 返回 0 的断言处失败，第三个空串测试未执行。另用小探针验证原始字节闭环；用 `-DNDEBUG` 编译相同测试源会打印全部通过，但断言已被移除，不能当作正确性证明。[C++ 核验记录](evidence/cpp-bpe-inspection.md)

## 3. 当前源码身份

| 仓库 | HEAD | 额外状态 |
|---|---|---|
| CS336 assignment1-basics | `5fbddfdc646c2336de4e3831f01e57685657db1d` | 开始工作时已有 attention、FFN、full_llm 修改和学习文档；本次未改模型、训练或测试源码 |
| llm.c | `f1e2ace651495b74ae22d45d1723443fd00ecd3a` | 开始工作时已有 `.gitignore` 修改及 CMake 文件；本次只读 |
| bpe-tokenizer | `1e1108c3b74b364538889ac8235d64c5676b3117` | 用户补充路径后核验；工作树干净，临时构建未改其源码 |

行号链接指向当前本机文件，适合边读边跳源码。此文档集新增于 `docs/training-interview/`；将来源码变更后行号可能漂移，可用 [源码指纹](evidence/source-manifest.json) 判断是否还是本次版本。当前源码兼容 checkpoint 不证明训练时源码与现在逐字相同。

## 4. 如何把这个实例放入完整经历

简历与项目介绍应概括你的实际训练经历，不必用 checkpoint 步数定义自己。可以先沿用 **“具备 C++ BPE 分词器实现与基于 PyTorch 的小规模 GPT 类语言模型训练复现经验”**，再选择最有代表性的训练讲清目标、数据与模型、优化方案、遇到的现象、排查和结果。

本文这组约 32M 参数的配置与 checkpoint 可用于演示形状、内存和恢复状态；你做过的其他训练可用于说明超参对照、收敛过程与排障经验。未在本次对话展开的 run，其具体数字留给对应经历填写，不能由这个 checkpoint 代替。

原简历的 C++ BPE 部分，现已在 `/Users/magician/karpathy/bpe-tokenizer` 找到对应实现。更准确的口述是：**“用 C++17 实现原始字节级 BPE 的频次统计、迭代合并、按合并规则编码和解码核心流程。”** 当前每轮重新计数、重新构造 token 序列，没有已实现的增量堆、多线程或性能基准证据；GPT-4 风格正则仅作为常量/配置保存，特殊 token、序列化等接口仍未完成。这些内容已变成 B06 与 B15–B20 的真实源码追问。

这份 C++ 核心实现和 CS336 的 PyTorch 训练是两项可分别介绍的实践。CS336 残留配置仍指向 GPT-2 fixtures 和 Python 预处理，没有证据表明 C++ 生成的词表接入了该次 LM 训练；不要把两者自动说成一条已联调流水线。

llm.c 用来回答“如果把 PyTorch 自动完成的工作显式写出来，前向、反向、存储和同步分别发生什么”。“读懂并能解释”和“亲自实现/训练/优化过”在口述时分清即可。
