# C++ BPE 补充资料独立审核

日期：2026-10-26。审核角色：作者之外的 reviewer/verifier。只读检查 `/Users/magician/karpathy/bpe-tokenizer` 的核心头文件、实现与现有测试；未改源码、未执行构建/测试。运行证据由根 agent 采集，本审核检查其输出与源码是否一致。

## 核实的源事实

- `src/bpe/tokenizer.cpp:75-99` 实现单文本 raw-byte 训练：重建 256 字节词表，全串计数，最大频次 pair，左到右非重叠替换，追加 merge 并重新计数。
- `:136-154` 顺序回放 merges 编码；对当前训练产生的规则合法：每条规则输出全新 ID，其输入是当时已有 ID，后面的合并不会重新产生已处理的旧 pair。结论不能扩展到任意外部或乱序规则。
- `:157-183` 普通解码拼接原始字节，未知 ID 被忽略。字符串不验证 UTF-8；不能把任意 token 解码都描述为合法 Unicode 文本。
- `pattern_` 仅构造存入与 getter 返回，没有参与训练/编码。因此声明 GPT4_PATTERN 不等于实现 GPT-4 tokenizer 或正则预分词。
- vector/file 训练、batch encode、special 注册/编码、词表查询/export、save/load 多数仍是占位实现。`vocab_size()` 返回 0 不能反推内部训练词表不存在，内部 `vocab_` 已被 train 填充。
- pair 的 64-bit 打包保持两个 uint32 ID 的全部信息；标准 hash 和 unordered_map 桶仍可碰撞。并列 max 比较只看 count，未定义稳定 tie-break；缺乏跨容器/标准库的可复现保证，不意味着同一进程每次必定不同。
- `auto &pair = maxCntPair->first` 实际是 const key 引用，`std::move(pair)` 得到 const TokenPair&&，不会搬走哈希表 key。pair 被复制存入 merges 后才重建 pair_counts，当前没有悬垂引用的后续读取。
- 输入字节先经 unsigned char 再提升到 uint32，避免高位字节符号扩展。std::string 支持内嵌 NUL，需要保留显式长度。
- 现有 tests 全依赖 assert；定义 NDEBUG 会去掉检查表达式，PASS 文本不构成断言执行的证明。

## 运行证据复核

已读取根 agent 的 `/tmp/bpe-interview-ctest.log` 与公开 API probe 的源码/JSON。Debug CTest 是一个聚合 target：先打印 round-trip PASS，再在 vocab_size>=256 断言处失败；后面的 empty-input 测试没有由该 target 执行。独立 probe 验证了 all-256-byte/NUL/UTF8 与非法UTF8字节的 round-trip、未知ID丢弃、未训练对象行为和多个 stub；其有限样例结论与源码一致。

## 最终文档审核

已完整阅读新增 B06、B15–B20 参考答案和追问，以及最终 `02-tokenizer-and-data.md` 的整合边界、`00-evidence.md`、`README.md`、`evidence/cpp-bpe-inspection.md`，核对了 B20 的 Debug/NDEBUG 实测叙述及其日志。另检查 24 处新增绝对源码路径行引用，均存在且未越界，代码围栏成对。

- B06 的 `ababab` 两轮例子正确：相邻 pair 计数 3→2，第二轮非重叠替换一次，结果 `[257,256]` 解码回原字节。
- B15 的顺序重放证明限定于当前训练构建的合法新 ID 依赖顺序，没有把结论泛化到任意外部规则。
- B16/B17 正确区分哈希碰撞与并列选择顺序、位打包无信息丢失与 map 无碰撞、std::move 值类别转换与实际移动、引用读取与失效时间。
- B18/B19 正确区分原始字节可逆、UTF-8 合法性、构造/训练状态、声明接口和实际实现；没有把 TODO 注释当成唯一证据。
- B20 与原始运行证据一致：只有一个聚合 CTest 目标，断言失败后未继续第三个函数；NDEBUG 成功打印不作为功能验收通过。
- 总题目数从 76 增至 82，道数加上 6 个推演为 88；README 与学习路线相应更新。历史 CS336 训练与 C++ 核心实现仍分别陈述，没有造出两者已接通的经历。

资料没有未解决的实质性技术阻断项，可作为面试补充材料。给根 agent 的两个非阻断编辑建议是压缩 B20 对实测的重复叙述、把 B02 的 Python decode 归属再写明。最终索引/指纹/整包机械检查由根 agent 完成。

此结论仅针对资料与证据解释；不把构建成功、原始字节 round-trip 或临时 probe 扩大成所有 API 已实现、GPT-2/GPT-4 兼容、性能优化或历史训练接入的证明。
