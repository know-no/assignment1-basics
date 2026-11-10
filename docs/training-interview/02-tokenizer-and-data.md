# BPE、数据管道与训练样本：20 道面试题

本章把两件事分开：**实现分词器**决定如何把文本变成离散符号，**训练语言模型**决定给定前文时如何给下一个符号分配概率。当前已核实 CS336 的 Python BPE 与独立 `bpe-tokenizer` 的 C++17 原始字节级 BPE 核心。B06、B15–B20 对应你的 C++ 当前源码；其余涉及具体 Python 行为时以 CS336 引用为准。残留 LM 训练配置使用 GPT-2 的现成词表和 merges，尚未发现它与 C++ 词表的接入证据。

下图是 CS336 的 Python 数据路径；C++ 当前不执行其中的正则预分词与特殊符号处理。

```mermaid
flowchart LR
  A[原始文本] --> B[特殊符号切分与正则预分词]
  B --> C[UTF-8 字节与 BPE merge rank]
  C --> D[固定词表的 token ID]
  D --> E[uint32 二进制与只读 memmap]
  E --> F[抽取 T+1 的窗口]
  F --> G[x 为前 T 个，y 为后 T 个]
  G --> H[因果 Transformer 与逐 token 交叉熵]
```

## B01｜BPE 的“训练”和语言模型的“训练”，分别学到什么？

**参考回答。** BPE 训练统计语料中相邻符号对的频率，按确定的规则反复合并，得到词表和有顺序的 merge 表；通常没有可微参数，也不通过语言模型 loss 反向传播。语言模型训练固定 token ID 的语义，用梯度更新 embedding、attention、FFN 等参数，拟合条件概率。BPE 词表一旦换了，即使词表大小一样，ID 对应的字节也可能不同，旧 embedding 与输出分类器就失去原有含义。

CS336 项目的 `train_bpe` 可以训练词表；`train.py` 的 BPE 文本模式则调用 `load_bpe_tokenizer` 读取已有 vocab/merges，再编码语料，**没有在这条训练入口中调用 `train_bpe`**。[BPE 训练入口][t01]；[训练入口加载词表][t02]

**追问：你能说这次 GPT 训练使用了自己训练出的 BPE 吗？** 根据残留配置不能。配置引用 `tests/fixtures/gpt2_vocab.json` 和 `gpt2_merges.txt`，支持“实现了 BPE，并使用 GPT-2 词表训练语言模型”的表述；要说使用了自训词表，需要那套词表、merges 与训练配置的对应证据。

## B02｜为什么用 byte-level BPE？中文、emoji 和乱码分别怎么处理？

**参考回答。** UTF-8 把文本编码成字节，基础词表包含 0–255 全部字节，因此合法 UTF-8 文本总能回退到字节表示，不需要为每个 Unicode 字符单独建词条。一个汉字可以跨多个 token，一个 token 也可以覆盖多个字符，所以 token、字符、字节不是一回事。

若要恢复为 Unicode 字符串，应先拼接所有 token 的字节，再统一执行 UTF-8 decode。例如“é”的字节是 `C3 A9`：若它被拆成两个 token，分别解码可能各自产生替换字符，但拼接后可还原“é”。CS336 Python 代码正是 `b"".join(...).decode("utf-8", errors="replace")`。任意模型输出的 token 序列未必构成合法 UTF-8，所以“普通文本 encode→decode 可逆”不等于“任意 token 序列都能无损转成字符串”。[编码与解码][t03]

**追问：GPT-2 vocab JSON 里的奇怪字符是自然语言字符吗？** 不全是。GPT-2 用一套可逆的 byte↔Unicode 映射把字节串写进文本格式；加载时应先还原字节，不能直接把 JSON 里的表面字符串当原始 UTF-8 token。当前 `gpt2_bytes_to_unicode` 和 `load_bpe_tokenizer` 完成这一步。[映射加载][t02]

## B03｜手算一轮 BPE：为什么要按词频加权？并列和重叠如何处理？

**参考回答。** 假设预分词后 `abab` 出现 2 次，`ab` 出现 1 次。初始每个字节一个符号，`(a,b)` 在 `abab` 内出现 2 次，因此总计 `2×2+1=5`；`(b,a)` 计 `1×2=2`。选择 `(a,b)` 后，两个词形分别变成 `[ab,ab]` 和 `[ab]`；下一轮 `(ab,ab)` 的计数为 2，合并结果是 `abab`。词形去重只节省计算，频次权重不能丢，否则实际统计目标变了。

当前 CS336 Python 实现每轮重新计数，以 `(频率, pair)` 取最大值，即并列时选择字节 pair 字典序较大的项。对 `aaa` 合并 `(a,a)` 时，计数中有两个相邻位置，但替换从左到右非重叠，结果为 `[aa,a]`，不能把共享的中间字符消费两次。[计数、决策与替换][t04]

```python
# 摘自 tokenizer.py:67-77，增加解释性注释
for word, freq in word_freqs.items():
    for j in range(len(word) - 1):
        pair_counts[(word[j], word[j + 1])] += freq  # 保留真实出现次数
best_pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
# 确定 tie-break，避免字典遍历顺序让词表不可复现。
```

**追问：vocab_size=1000 就一定能产生 1000 个词条吗？** 不一定。当前代码最多执行 `1000−256−special_count` 次合并；若已经没有相邻 pair，会提前结束。请求规模是上限，实际词表大小要检查。[停止条件][t04]

## B04｜编码时为什么按 merge rank，而不是频率最大或最长匹配？

**参考回答。** 训练阶段已把频率统计固化成有序的合并规则；编码新文本时不再重新统计语料频率，而是对当前仍相邻的候选 pair 选择 rank 最小者。词表只告诉我们有哪些符号，merge rank 决定如何从字节走到这些符号，二者缺一不可。

例如规则顺序是 `(b,c)→bc`、`(a,b)→ab`、`(ab,c)→abc`。对 `abc`，先执行 rank 更早的 `(b,c)`，得到 `[a,bc]`；之后若没有 `(a,bc)` 就停止。虽然词表中存在 `abc`，也不能直接最长匹配成 `[abc]`。CS336 的 `_encode_chunk` 反复扫描相邻 pair 并选最小 rank，然后非重叠合并。[rank 表与编码循环][t03]

**追问：重新排序 merges 而不改词表，会怎样？** 可能改变输出 ID 序列、文本 token 数和模型看到的上下文；旧 checkpoint 并不会自动适配，所以 merges 也是模型兼容性的一部分。

## B05｜为什么先预分词，并把特殊 token 单独处理？

**参考回答。** 预分词先用规则把文本切成局部单元，BPE 只在这些单元内部合并，控制统计规模和允许的合并边界。它是 tokenizer 定义的一部分；换正则即使不换 merges，也可能改变结果。CS336 使用 GPT-2 风格 Unicode 正则区分字母、数字、标点与空白。[预分词][t01]

特殊 token 表达协议含义，如文档结束，不能让其字节作为普通语料参与 BPE 学习。训练 BPE 时先按特殊 token 切开并剔除它们的普通统计；编码时则保留并直接映射到完整特殊 ID。多个特殊 token 有前缀重叠时，要优先较长者，且构造正则时要 escape。CS336 的两个阶段均有对应处理。[训练特殊符号切分][t01]；[编码特殊符号切分][t03]

**追问：用户文本里字面出现 `<|endoftext|>` 怎么办？** 这是接口策略问题，应明确允许作为特殊符号、转义成普通文字，还是拒绝。CS336 实现把配置中的匹配串直接当特殊 token，没有 tiktoken 式的显式 allowed/disallowed 参数；不能默认它已经完成产品级输入策略。

## B06｜你的 C++ BPE 实际实现了什么？用对象状态讲清一次训练和编码。

**参考口述。** 我在独立 C++17 项目中实现了 raw byte-level BPE 的核心：单文本训练、按合并顺序编码，以及按词表拼接字节解码。`Tokenizer` 的 `vocab_` 保存 ID→字节串，`merges_` 保存按学习顺序排列的 `(TokenPair,new_id)`；训练先建立 0–255 的字节词表，把输入转成 byte ID 序列，反复统计相邻 pair、选最高频 pair、从左到右非重叠合并，同时写入新词条和规则。编码读取 `merges_`，解码读取 `vocab_`，因此它们是训练产物的下一消费者。

```cpp
// tokenizer.cpp:94–98，教学注释说明三个必须一致的状态更新。
size_t newId = size_t(vocab_.size());
ts = merge(ts, pair, newId);                        // 语料序列中的两个 ID 换成新 ID
vocab_[newId] = vocab_[pair.first] + vocab_[pair.second]; // 新 ID 对应的真实字节串
merges_.emplace_back(std::move(pair), newId);         // 保存顺序，后续 encode 重放
pair_counts = count_pairs(std::vector<std::vector<uint32_t>>{ts});
```

例如输入 `ababab`，第一轮 `(a,b)` 出现 3 次，生成 ID 256=`ab`，序列变 `[256,256,256]`；第二轮 `(256,256)` 的相邻计数为 2，但非重叠替换只发生 1 次，生成 257=`abab`，序列变 `[257,256]`。解码这两个 ID 会恢复 `ababab`。这是核心算法例子，不是历史 benchmark。

**追问：这是否已经是完整 GPT-4/tiktoken 兼容 tokenizer？** 不是。当前 `pattern_` 只保存和返回，训练/编码尚未执行正则预分词；special-token 注册与编码、批量/文件训练、序列化和词表导出等接口仍有占位实现。可以准确讲“实现 byte-level BPE 的训练、编码、解码核心”，不能把头文件里规划的功能全部当成已实现。CS336 残留训练使用 GPT-2 fixtures，尚无证据说明该模型使用了这里训练出的词表。

**源码。** [持久状态](/Users/magician/karpathy/bpe-tokenizer/include/bpe/tokenizer.h:131)、[单文本训练](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:75)、[编码与解码](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:136)、[demo 的实际调用](/Users/magician/karpathy/bpe-tokenizer/src/app/main.cpp:14)。

## B07｜怎样证明 tokenizer 正确？round-trip 测试够不够？

**参考回答。** 不够。即使一个 tokenizer 永远输出单字节 token，也可能通过 `decode(encode(text)) == text`，但与指定 GPT-2 分词不兼容。至少需要四类检查：文本还原；相同词表与规则下逐 ID 对齐参考实现；训练所得 merge 顺序与规定 tie-break 对齐；边界样例覆盖空串、Unicode、连续空白、特殊 token 重叠和流式边界。性能测试应固定语料、词表大小、机器、线程数和计时范围，把训练词表耗时与编码吞吐分开。

此前对 CS336 实际运行轻量测试，25 项通过，3 项未选中；覆盖 BPE 小语料训练、若干 tiktoken ID 对齐和流式 TinyStories 样例。未选中的是 5 MB 特殊词训练测试与两项 memory 测试，不能称全套测试已通过。[BPE 测试][t05]；[tokenizer 对齐与流式测试][t06]

**追问：C++ 比 Python 快 10 倍，怎么避免不公平比较？** 对相同输入逐 ID 验证等价，固定输出是否落盘、预热与缓存状态、并发数；分别报单线程编码 tokens/s、bytes/s、峰值内存和端到端耗时。若 C++ 省略 Unicode 正则或特殊符号处理，速度不能直接归因于实现优化。

## B08｜流式编码一定等于一次性编码吗？当前实现有什么边界？

**参考回答。** 不一定。CS336 的 `encode_iterable` 独立编码每个传入字符串，没有保留跨块未完成的预分词单元和特殊 token。它限制了每次处理的输入规模，却不保证任意切块后的 ID 序列等于整串编码。本次用项目 GPT-2 词表实际得到：

```text
encode("hello")                       → [31373]
list(encode_iterable(["he", "llo"]))  → [258, 18798]
encode("<|endoftext|>")                → [50256]
分成 ["<|endo", "ftext|>"] 后编码       → 多个普通 token
```

两种 `hello` 编码都能还原原文，但模型输入不同。对文件逐行迭代是否满足需求，要根据预分词规则与跨行空白等边界验证；现有 TinyStories 测试通过只证明这些样本，不是任意边界的定理。可靠方案是在完整文档/已证明安全的预分词边界处理，或维护未完成后缀；对于任意长度单元，不能无证明地用固定几个字符的后缀保证正确。[流式实现][t07]；[文本转 bin 的调用方][t08]

**追问：逐行读取就保证峰值内存恒定吗？** 不是。单行可能非常长，`encode(line)` 返回整行 ID 列表；写出端还积累最多约一百万个 Python 整数。内存上界与最长行、预分词状态和输出缓冲有关，不能只看 `yield`。

## B09｜词表大小怎样影响训练成本、上下文和 loss？

**参考回答。** 大词表往往让同一文本更短，减少序列长度相关计算，但增加 embedding 和输出分类器规模。词表 V、隐藏维 D 时，每个独立的 embedding/输出矩阵有 VD 个参数；logits 张量含 BTV 个元素，完整输出投影通常有 O(BTDV) 量级计算。两端是否共享权重决定是否各保存一份矩阵。

例如 V=50,257、D=256，一个矩阵约 1,286.6 万参数；B=32、T=256 时 logits 有 411,705,344 个元素，单份 FP32 约 1.53 GiB，尚未包括梯度和其他激活。这解释了为什么小隐藏维模型也可能在词表投影与 loss 上消耗很多内存。另一方面，更小词表可能让同一段文字 token 数增加，固定 256 token 的窗口能看到的原文变短。

**追问：不同 tokenizer 的 PPL 能直接比吗？** 不能简单直接比。PPL 的基本单位是 token，不同分词使平均负对数似然的分母改变。需要相同 tokenizer/评测协议，或在明确 EOS 等处理方式后比较按原文 byte/字符归一化的编码代价；训练语料与文本范围也必须相同。

## B10｜memmap 解决什么问题？是否意味着训练全过程零拷贝？

**参考回答。** memmap 允许把磁盘 token 文件映射成数组，按需访问，避免先把整份语料读入 Python 内存。但随机访问会触发页面读取，访问局部性影响吞吐，内存映射不让磁盘和设备传输成本消失。

当前主训练入口先打开只读 memmap，再用二维 `window_idx` 对数组做高级索引，得到一个批次，转换为 int64，构造 PyTorch 张量并搬到 device。因此它是“按批读取整个数据集的局部”，并非端到端零拷贝。`non_blocking=True` 只是请求合适条件下异步传输；普通 NumPy 产生的 host 数据没有因此自动变成 pinned memory。[打开与采样实现][t09]

**追问：`data_loader.load_data` 与 `train.sample_batch` 有区别吗？** 有。前者一开始 `torch.as_tensor(x, dtype=torch.long, device=device)`，可能把整个输入数据转换到目标设备；主训练循环用后者只抽取小窗口。不能读到一个“数据加载器”就认为它一定是本次训练实际入口。[测试辅助数据加载器][t10]；[主入口采样][t09]

## B11｜为什么每个训练样本要取 T+1 个 token，却只前向 T 个？

**参考回答。** 因果语言模型学习 `p(x[t+1] | x[0:t])`。一个长度 T+1 的窗口同时提供 T 个输入位置和 T 个下一 token 标签。例如窗口 `[10,20,30,40,50]`：`x=[10,20,30,40]`，`y=[20,30,40,50]`。模型输出形状 `[B,T,V]`，每个位置预测自己的下一个 token，而不是只在最后位置预测一次。

```python
# 摘自 train.py:298-300，数据先完成一次 shift。
windows = np.asarray(data[window_idx], dtype=np.int64)
x = torch.from_numpy(windows[:, :-1]).to(device=device, dtype=torch.long, non_blocking=True)
y = torch.from_numpy(windows[:, 1:]).to(device=device, dtype=torch.long, non_blocking=True)
# 后续把 logits 与 y 展平计算 CE，不应再 shift 一次。
```

输入使用真实历史 token，也就是 teacher forcing；由于有因果 mask，整段可并行前向而不泄漏右侧答案。若误用 `y=x`，残差路径可以帮助模型拷贝当前位置，loss 很好看却没学会正确的下一 token 任务；若多 shift 一次，模型就被要求预测后面第二个 token。[样本构造与 loss 对齐][t09]

**追问：随机起点抽样等于完整扫一遍训练集吗？** 不等于。这里有放回抽窗口，会重叠和遗漏；`steps×B×T` 是处理的监督 token 位置数，不是不同 token 数，更不是自动得到的 epoch 数。

## B12｜把多个文档拼起来训练，EOS、attention mask 和 loss mask 分别做什么？

**参考回答。** EOS 是模型可以学习的离散符号；attention mask 决定当前位置能读取哪些位置；loss mask 决定哪些预测位置参与目标函数。这三个职责不同。仅插入 EOS，不会自动阻止后一篇文档关注前一篇；只屏蔽 padding 的 loss，也不自动避免模型 attention 读 padding。

例如流为 `[文档A, EOS, 文档B]`，普通全序列因果 mask 允许 B 访问 A。把文档视为带 EOS 的连续流是一种训练协议；若要求文档彼此独立，需要按文档边界构造相应 attention mask，并考虑位置编号与被监督边界。当前 `sample_batch` 只切连续窗口，`convert_text_to_token_bin` 只编码已有文本，**不会自行插入缺失的 EOS，也不返回文档 segment 元数据**。[预处理与窗口构造][t08]；[采样返回字段][t09]

**追问：SFT 中只训练回答，是否可以把 prompt 从输入里删掉？** 不行。回答需要条件化于 prompt。通常保留 prompt 供 attention 使用，把不希望监督的 prompt 预测位置在 loss 中屏蔽；目标有效 token 数不同的批次还应按有效 token 正确归一化。这是扩展设计，不是本项目已实现的 SFT 流程。

## B13｜数据泄漏和数据质量如何让验证 loss “骗过你”？

**参考回答。** 如果先把一个 token 流随机抽窗口，再把窗口随机分为 train/val，相邻重叠窗口可能共享大量文本，验证 loss 会过于乐观。应先按文档、来源或需要模拟的时间边界划分，再各自 tokenize，并对训练与验证做重复/近重复检查。固定 tokenizer 仅是必要条件；文本清洗、重复率、语言比例、截断、特殊 token 和空样本也要记录。

排查顺序是：核对 train/val 文件与 hash；抽样解码；检查 ID 范围、token 数和文档边界；查重复与来源重合；确认验证确实读取独立数据；固定一份评估窗口集合区分抽样噪声与真实退化。当前 train/val 分开读文件，但每次 `eval_loss` 仍随机抽样，所以单次验证值有采样波动。[数据集分支][t11]；[验证随机采样][t12]

**追问：验证集可以参与 tokenizer 训练吗？** 严格评估应在训练数据上拟合会从数据中学习的预处理，再冻结到验证集。利用验证语料构建词表不等于直接训练 LM 权重，但也让评估数据影响了处理规则，应避免或明确披露。使用已存在的 GPT-2 词表则是另一种预训练处理资源，不能混称本实验从零学习的 tokenizer。

## B14｜训练残留中的 `.bin`、配置和 checkpoint，怎样才能相互核对？

**参考回答。** 裸 `.bin` 不自带 dtype、词表版本、端序和文档结构。错误地把 uint32 文件按 uint16 读可能仍成功打开，却制造大量错误 ID；只检查 `max_id<V` 也未必能发现所有这种错误。应保存 manifest：原始数据与 token 文件 hash、token 数、dtype/端序、tokenizer vocab/merges hash、预处理版本、split 规则及特殊 token 配置，再与 checkpoint 的模型形状和训练配置匹配，抽样解码验证语义。

现存配置采用 uint32；50,257 个词条的最大 ID 50,256 其实可以装入 uint16，uint32 是当前管道选择，并非这份词表的容量要求。uint32 文件大小应能被 4 整除，字节数除以 4 才是 token 数。`make_datasets` 按文件是否存在决定是否复用已有 token bin，未在这里校验 tokenizer hash；更换词表却沿用同名 bin 是需要主动防范的陈旧缓存问题。[二进制写出与读取][t08]；[按文件名复用数据][t11]

**追问：有 config 和 latest.pt 就能证明完全复现当年的训练吗？** 能支持“曾保存过什么训练状态”的判断，但不能自动证明数据版本、每一步曲线和当前代码完全相同。当前训练 bin 已缺失，验证 bin 仍在；因此恢复训练还要补齐对应训练数据。这只说明该份残留可还原的信息；你其他训练的曲线、耗时和硬件表现应归到各自 run，不能从这里的缺失反推不存在。

## B15｜C++ 编码把所有 merge 规则按顺序执行一遍，为什么不必每轮重新找最小 rank？

**参考回答。** 当前 `bpe::encode` 从基础 byte ID 开始，按 `merges_` 的学习顺序，对每条规则把当前序列中的匹配 pair 全部做非重叠合并。对当前训练过程产生的合法规则，这可以实现按 rank 优先的 BPE：每条新规则只引用已经存在的旧 ID，并产生此前不存在的新 ID；后面的合并不能生成前面规则引用的旧 ID，也不会删掉中间 token 让两个旧 ID 跨过去直接相邻。因此一条旧规则处理完后，不会被后来的规则重新启用。

```cpp
// tokenizer.cpp:139–143：这里的 vector 顺序就是 merge rank。
std::vector<uint32_t> tokens = word;
for (const auto &[pair, new_id] : merges) {
    tokens = merge(tokens, pair, new_id);
}
return tokens;
```

例如 `(a,b)→256`、`(256,256)→257`，编码 `ababab` 依次得到 `[256,256,256]→[257,256]`。两条规则的先后不能交换。顺序重放正确的前提是遵循这套新 ID/规则依赖约束，并使用一致的非重叠替换规则；不能把任意外部乱序规则表直接套进来。

**追问：既然正确，性能问题在哪里？** 设规则数 M、输入字节数 n，这个实现即使某条规则完全不出现，也扫描并重建当前序列，粗略最坏上界 O(Mn)，输出序列缩短会降低后续实际工作量。改为维护当前相邻候选 pair 与 rank，可以跳过无关规则；链表/邻接索引与堆需要处理旧候选失效、相邻关系更新和同 rank 的位置顺序。优化方案应先与这个简单实现逐 ID 对照，再测吞吐，而不是只证明 round-trip。

**源码。** [顺序重放](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:136)、[非重叠替换](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:57)、[新 ID 与有序规则写入](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:94)。

## B16｜两组 pair 频次相同时，当前 C++ 实现选谁？为什么同 seed 也未必保证跨平台相同词表？

**参考回答。** 当前 `max_element` 比较器只比较 `a.second < b.second`，没有规定频次相同的 pair 谁优先。它取遇到的首个最大值，而输入来自 `unordered_map`；遍历顺序不是稳定的跨实现序列。程序没有用随机采样，也不意味着输出词表已具备跨编译器、标准库和容器布局的确定性。同一构建下重复运行可能一致，不能据此推广。

若需要固定规则，可明确在频次相等时按 pair ID 或对应字节串比较，且说明选择哪一种；两种排序不天然等价。CS336 的 Python 版本比较的是 `(frequency, byte-pair)`，当前 C++ pair 存的是 ID，所以“加一个数字 ID tie-break”不自动等于与 Python 训练结果对齐。预分词边界也必须相同。

**追问：哈希碰撞是否会把两个 pair 的计数混在一起？** 正常 `unordered_map` 还会用 key equality 区分碰撞的不同 key，碰撞主要影响查找性能；这里的可复现性问题是并列规则缺少明确的次级顺序，不是哈希碰撞导致错误计数。若把计数类型从 `uint32_t` 扩展到更大语料，还需检查出现次数是否可能超过其范围；这是规模边界，不是当前小语料已发生溢出的证据。

**源码。** [计数表](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:45)、[只比较频次的选择器](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:88)、[Python 的不同 tie-break](/Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/tokenizer.py:77)。

## B17｜为什么把两个 uint32_t 打包为 uint64_t？`std::move(pair)` 真的移动了 map 的 key 吗？

**参考回答。** `TokenPair` 是两个 32 位 ID。先把左项提升到 uint64 再左移 32 位，然后按位或右项，将两个 ID 的位段放在互不重叠的位置：`u=(uint64_t(a)<<32)|b`。在两个输入都为 uint32_t 的范围内，这个打包是一一对应的；后续 `std::hash<uint64_t>` 或 bucket 索引仍可能碰撞，所以不能说整个 unordered_map 绝不碰撞。先提升再移位也避免在 32 位值上直接移 32 位的问题。

`maxCntPair->first` 是 unordered_map 的 **const key**，因此 `auto &pair` 实际是 const 引用。`std::move(pair)` 只做值类别转换，得到 const 右值引用，并没有把 key 从 map 删除；常见移动构造要求非 const 右值，这里向 `merges_` 构造的是 pair 值副本。两个整数的复制本来就很小，不能把这个 `move` 宣称为主要加速来源。

**追问：后面重建 pair_counts，会不会让引用悬空？** 会使旧表元素的引用失效，但当前代码在重建之前已完成 `merge`、拼接 vocab 字节串和 `merges_` 值拷贝，之后不再读旧引用，因此这一条当前执行路径没有越过生命周期。若把 `merges_` 改成保存 key 引用，或重建表后再访问 `pair`，就会引入错误。`std::string_view text` 也是非拥有视图，但当前 train/encode 在调用期间同步读取，并不将该视图存为成员。

**源码。** [TokenPair 定义](/Users/magician/karpathy/bpe-tokenizer/include/bpe/tokenizer.h:14)、[打包哈希](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:16)、[引用消费与失效边界](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:92)。

## B18｜UTF-8 中文、内嵌零字节和无效 token ID，在这份 C++ 实现里分别怎样处理？

**参考回答。** 训练和编码通过 `for (unsigned char ch : text)` 把每个输入字节映射到 0–255，避免把高位字节按带符号 char 当作负 ID。汉字和 emoji 会先拆成多个 UTF-8 字节，随后按学到的规则合并。`string_view`/`std::string` 记录显式长度，因此包含 `\0` 的输入本身可处理，前提是调用方构造视图时保留正确长度，而非依赖以 NUL 结尾的 C 字符串长度。

解码按 ID 查词表并 append 字节串，返回 `std::string`；它没有验证 UTF-8，也不像 Python 版本那样在这里执行 `errors="replace"`。合法原文的 round-trip 与任意 ID 序列是否组成合法 Unicode 是两回事。当前无效 ID 找不到普通/特殊词表时会静默跳过，这可能把输入损坏伪装成一段更短的正常输出；更严格接口可返回错误或抛异常，但那是待实现选择。

**追问：默认构造后、不 train，是否仍保证 decode(encode(text))==text？** 当前不保证。默认构造没有填充 `vocab_`；encode 在没有 merges 时仍会返回 byte ID，但 decode 查不到这些 ID 并跳过，非空文本可能变成空串。需要定义对象“可用”的不变量：构造时就建立基础词表，或明确要求 train/load 完成并检查状态。当前 load 也是占位函数，不能作为已经可用的替代入口。

**源码。** [默认构造与状态成员](/Users/magician/karpathy/bpe-tokenizer/include/bpe/tokenizer.h:51)、[初始化 byte 词表](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:75)、[unsigned char 输入](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:146)、[解码和无效 ID](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:157)。

## B19｜头文件说支持 GPT-4 pattern、special tokens、save/load，怎样判断哪些能力真的可用？

**参考回答。** 逐个检查入口是否消费输入、修改目标状态，以及下一消费者是否读到结果。当前带 pattern 构造函数仅保存 `pattern_`，`get_pattern` 仅返回它，train/encode 不读取 pattern；所以即使传 `GPT4_PATTERN`，实际仍按整段原始字节训练/编码，允许跨空白等边界形成 token，不能宣称已按 GPT-4 正则切分。

special 注册函数没有写入两个 special map，带 allowed 参数的 encode 直接返回空数组；文件训练和 vector 训练不做工作；batch_encode/mergeable-ranks 导出返回空；`vocab_size` 固定返回 0；`token_to_str` 固定返回 nullopt；save 不写出，load 返回默认对象。这些是已核实的占位行为。相反，decode 虽保留 TODO 注释，函数体已有普通词表查找拼接逻辑，所以也不能只数 TODO 就判定未实现。

**追问：未来怎样实现可靠保存恢复？** 至少保存格式版本、pattern、特殊 token 映射、merge 顺序及 ID 规则；加载时验证输入完整性和引用合法性，再按规则重建 vocab。用同一文本比较保存前后逐 ID 编码和解码，并校验文件损坏、未知版本与特殊 ID 冲突；不能只检查文件存在。对模型训练，tokenizer 版本应与 token bin 和 checkpoint 绑定，ID 相同但字节含义变化会破坏 embedding/输出头语义。

**源码。** [pattern 只保存](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:14)、[训练重载占位](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:109)、[special 与查询占位](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:199)、[save/load 占位](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:254)。

## B20｜为什么测试打印 “All tests passed” 也可能没证明功能正确？你会怎样补验证？

**参考回答。** 当前 C++ 测试依赖 `assert`。若构建定义了 `NDEBUG`，assert 表达式会被移除，程序仍会打印 PASS；而 `vocab_size()` 当前固定返回 0，本该由 `assert(tok.vocab_size()>=256)` 捕获。成功退出、打印成功与关键断言真正执行是不同层次的证据。构建类型只是线索，应核对实际编译参数是否定义 NDEBUG。

现有测试可检验一个小英文样例的 round-trip、词表大小下界和空输入，但 round-trip 不能证明 merge 顺序或兼容指定 tokenizer；单字节原样返回也能通过很多 round-trip 检查。并且测试程序按顺序调用函数，中途断言失败后，后面的测试不会自动继续执行，不能把“源码里有三个函数”当作三个独立通过项。

**本次实测。** 临时目录 Debug 构建成功；CTest 的一个聚合目标先通过 round-trip，再在 vocab_size 断言失败，空输入函数未执行。另以 `-DNDEBUG` 编译相同测试源并链接同一 core library，退出 0 且打印全部通过，证实这种假通过路径。独立 API 探针验证了基础字节闭环和占位接口的实际行为；这些观察不等于扩展功能已经通过验收。[命令、日志与探针](evidence/cpp-bpe-inspection.md)

**追问：最值得补哪几类测试？** 固定一个无并列歧义的语料，手算两轮训练与 encode ID；检查重叠 pair 的非重叠替换；明确并列选择策略后验证稳定 merge 顺序；覆盖中文/emoji/内嵌零字节、空训练语料、未训练对象和无效 ID；针对每个声明的 API 检查真实输出和状态；最后对保存恢复与目标参考实现逐 ID 对照。性能测试放在语义一致之后，固定输入、构建优化级别、计时边界和内存统计。对于仍是 stub 的功能，先报告未实现，不拿空结果作为通过标准。

**源码。** [当前测试及调用顺序](/Users/magician/karpathy/bpe-tokenizer/tests/test_tokenizer.cpp:7)、[会暴露占位返回值的断言](/Users/magician/karpathy/bpe-tokenizer/tests/test_tokenizer.cpp:26)、[CTest 注册为单个测试程序](/Users/magician/karpathy/bpe-tokenizer/tests/CMakeLists.txt:5)。

[t01]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/tokenizer.py:11
[t02]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:197
[t03]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/tokenizer.py:106
[t04]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/tokenizer.py:61
[t05]: /Users/magician/karpathy/cs336/assignment1-basics/tests/test_train_bpe.py:8
[t06]: /Users/magician/karpathy/cs336/assignment1-basics/tests/test_tokenizer.py:193
[t07]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/tokenizer.py:182
[t08]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:252
[t09]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:274
[t10]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/data_loader.py:4
[t11]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:324
[t12]: /Users/magician/karpathy/cs336/assignment1-basics/cs336_basics/train.py:304
