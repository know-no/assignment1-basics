# C++ BPE 当前实现与验证证据

日期：2026-10-26。用户补充目录 `/Users/magician/karpathy/bpe-tokenizer`；HEAD `1e1108c3b74b364538889ac8235d64c5676b3117`，检查前工作树干净。源码保持不变，构建和探针放在临时目录。

## 已实现的状态闭环

`Tokenizer::train(string_view)` 清空 vocab/merges，初始化 256 个单字节 token，把输入逐字节转成 uint32 ID；每轮统计相邻 pair、选最大频次、从左到右非重叠替换为新 ID，将新 token 的字节串写进 vocab，将规则追加到 merges。`encode` 对字节序列依次重放规则，`decode` 查表拼字节。它是原始字节级 BPE；不调用 GPT-4 正则，不等同于 GPT-4 tokenizer。[训练](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:75)、[编码](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:136)、[解码](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:157)

| 接口/能力 | 当前实际状态 |
|---|---|
| 单文本 raw-byte train、encode、decode | 有主体实现；本次检查小样例可编码压缩并还原 |
| 构造 pattern/get_pattern | 保存并返回字符串；训练/编码未消费正则 |
| train(vector)、train_from_file | 空实现 |
| batch_encode、带 allowed 的 encode | 返回空结果 |
| register_special_tokens | 无状态写入；decode 虽有 special 反向查询，公共注册入口未填表 |
| vocab_size、token_to_str、get_mergeable_ranks | 分别返回 0、nullopt、空 vector |
| save/load（路径与流） | 无保存动作/返回默认空对象 |
| 重复计数、增量堆、多线程 | 当前每轮全量计数和重建，未实现增量堆/并行 |

这里“decode 上仍有 TODO 注释”不代表它完全未实现，判断依据是函数体和实际行为。反过来，头文件的能力说明也不证明功能已完成。[扩展接口](/Users/magician/karpathy/bpe-tokenizer/src/bpe/tokenizer.cpp:186)

## 本次构建与现有测试

使用 CMake 4.0.3 与 AppleClang 17，CMake 选择 `/usr/bin/c++`；独立探针也使用该编译器以避免混用 C++ 标准库工具链。可复现命令：

```sh
cpp_bpe_build=$(mktemp -d /tmp/bpe-interview-XXXXXX)
cmake -S /Users/magician/karpathy/bpe-tokenizer -B "$cpp_bpe_build" -DCMAKE_BUILD_TYPE=Debug
cmake --build "$cpp_bpe_build" -j 2
ctest --test-dir "$cpp_bpe_build" --output-on-failure
```

配置、构建成功，有 signedness、未使用变量和 size_t→uint32 的编译警告。CTest 只有一个 `bpe_tests` 聚合目标：先打印 `test_round_trip` 通过，再在 `test_vocab_size` 的 `tok.vocab_size() >= 256` 断言处退出；后面的 `test_empty_input` 没有执行。因此报告为 **1 个 CTest 目标失败**，不是“3 个独立测试里 1 个失败、另外两个通过”。[构建输出](cpp-bpe-build.log)、[CTest 输出](cpp-bpe-ctest.log)、[测试入口](/Users/magician/karpathy/bpe-tokenizer/tests/test_tokenizer.cpp:49)

另外以 `-DNDEBUG` 编译相同 `tests/test_tokenizer.cpp`，链接相同 Debug core library，程序退出 0 并打印三个 PASS 和 `All tests passed!`。这是**关闭 assert 后的假通过演示**，不作为正确性通过计数。原测试的 PASS 打印在断言之后，没有另设失败检查。[NDEBUG 输出](cpp-bpe-ndebug.log)

```sh
/usr/bin/c++ -std=c++17 -DNDEBUG \
  -I /Users/magician/karpathy/bpe-tokenizer/include \
  /Users/magician/karpathy/bpe-tokenizer/tests/test_tokenizer.cpp \
  "$cpp_bpe_build/src/bpe/libbpe_core.a" -o "$cpp_bpe_build/ndebug_probe"
"$cpp_bpe_build/ndebug_probe"
```

## 定向行为探针

探针仅调用公开 API，记录观察结果，不修改实现。[探针源](cpp-bpe-probe.cpp)、[完整 JSON](cpp-bpe-probe.json)

- raw 单文本训练后可压缩 `abababab`，并还原 `ababa`；初始化全部单字节词表后，0…255 共 256 个字节可还原。
- 内含 NUL、UTF-8 `é` 和非法 UTF-8 字节 FF 的字符串可逐字节还原；这是字节保存，不是 UTF-8 合法性验证。
- `decode([65,UINT32_MAX,66])` 得到 `AB`，未知 ID 被静默丢弃。
- 默认新对象未 train：`encode("hello")` 有字节 ID，但 decode 结果为空，因为词表尚未初始化。
- GPT4_PATTERN 构造与 raw 构造在探针样例上得到相同 ID；“pattern 未被使用”的一般结论由源码读取支持，不仅靠这一样例。
- 特殊编码/batch 编码返回空，vector train 未改变原有编码，流 save 写出 0 bytes。
- 请求 vocab_size=1 未报错，仍可还原全部 256 字节；头文件的 >=256 前置条件尚未由实现验证。

```sh
/usr/bin/c++ -std=c++17 \
  -I /Users/magician/karpathy/bpe-tokenizer/include \
  /Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/evidence/cpp-bpe-probe.cpp \
  "$cpp_bpe_build/src/bpe/libbpe_core.a" -o "$cpp_bpe_build/api_probe"
"$cpp_bpe_build/api_probe"
```

这些是当前核心实现与接口边界的小检查，没有速度基准、GPT-2/GPT-4 逐 ID 兼容性验证，也没有证明该 C++ 词表用于历史 CS336 LM 训练。数学/状态推导及新增面试题由独立 reviewer 复核，见 [补充审核](cpp-bpe-review.md)。
