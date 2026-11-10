# CS336 Python Tokenizer 与数据研究证据

日期：2026-10-26。工作区 `/Users/magician/karpathy/cs336/assignment1-basics`，当前 HEAD `5fbddfdc646c2336de4e3831f01e57685657db1d`；本 lane 未改动仓库已有文件。

- `rg --files -uu -g '*.cpp' -g '*.cc' -g '*.cxx' -g '*.hpp' -g '*.h'` 排除 `.venv/.git/site-packages` 后，在当前 CS336 仓库没有发现 C/C++ 源文件。只说明此搜索范围未找到，不能据此否定用户在其他目录的 C++ BPE 实现。
- `cs336_basics/tokenizer.py:11-103` 是 Python BPE 训练；`106-193` 是 Python 编码/解码。
- `train.py:197-229` 加载 GPT-2 vocab/merges，转换 byte↔Unicode 表示；`360-382` BPE 文本分支使用此 Tokenizer 预处理。主入口不调用 `train_bpe`。
- 残留 `checkpoints/train_config.json` 指向 `tests/fixtures/gpt2_vocab.json` 与 `gpt2_merges.txt`，tokenizer_mode=bpe，vocab_size=50257，dtype=uint32。预定义词表使用与自训练 BPE 词表应分开陈述。
- `train.py:262-270` 逐行 `encode_iterable` 后最多缓冲 1,000,000 个 Python int 再落 bin。`tokenizer.py:182-186` 每块独立 encode，没有跨块状态。
- `train.py:274-301` memmap → 高级索引 gather → int64 批次 → tensor → device；不支持端到端零拷贝的说法。`data_loader.py:14` 的全量 tensor 转换并非主训练入口采样实现。
- `make_datasets` 使用 `exists()` 复用同名 bin，未在此校验数据/tokenizer hash。
- `train_bpe` 读取 chunks 的循环是串行；`num_chunks=os.cpu_count()` 不证明有多进程预分词。

## 本次验证

命令：

```sh
.venv/bin/python -m pytest tests/test_train_bpe.py tests/test_tokenizer.py -q -k 'not memory and not train_bpe_special_tokens'
```

结果：`25 passed, 3 deselected in 8.03s`。未运行 5 MB 特殊词训练与两项内存测试，因此不是完整 tokenizer suite 通过声明。

实际小探针使用 `train.load_bpe_tokenizer` 和 repo GPT-2 fixtures：

```text
vocab_size = 50257; max_id = 50256
encode('hello') = [31373]
list(encode_iterable(['he', 'llo'])) = [258, 18798]
encode('<|endoftext|>') = [50256]
list(encode_iterable(['<|endo', 'ftext|>'])) = [27, 91, 31110, 69, 5239, 91, 29]
```

这些结果说明“对任意分块语义等价”不成立；不代表现有 TinyStories 逐行样例失败，后者本次已通过。

## 补充 C++ 路径

用户随后提供 `/Users/magician/karpathy/bpe-tokenizer`，现已核实 raw-byte BPE 核心实现；此前搜索范围仅限 CS336。C++ 的源码、构建与测试边界见 [补充核验](cpp-bpe-inspection.md)。

## 交付

`../02-tokenizer-and-data.md`：首版 14 道问答，后补 C++ 源码追问扩展为 20 道，含 reference-style 本机源码行链接、BPE 两轮手算、训练 shift 样例、C++ 设计边界、数据内存与兼容性问题。未把未核实的 C++ 优化写成已做经历。
