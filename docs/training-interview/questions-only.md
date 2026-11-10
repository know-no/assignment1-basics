# 只看题目：82 道问答与 6 个实战推演

先独立回答，再点答案校对。自评分：0 只会名词，1 有直觉，2 能算例/公式，3 能追源码，4 能设计验证实验。

## 训练原理、现象与排障：24 组面试问答

| 题号 | 问题 | 校对 |
|---|---|---|
| T01 | 从第一性原理说，语言模型训练到底在优化什么？为什么预测下一个 token 可以训练模型？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:7) |
| T02 | 为什么训练可以一次预测整段，而生成必须逐 token？teacher forcing 会不会偷看答案？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:27) |
| T03 | 交叉熵为什么要直接接 logits？请推导它对 logits 的梯度。 | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:45) |
| T04 | 初始 loss 应该是多少？困惑度如何解释，什么时候不能比较？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:60) |
| T05 | Q、K、V 分别解决什么问题？为什么除以 \(\sqrt{d_h}\)？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:72) |
| T06 | 残差、归一化、FFN 各自做什么？没有 FFN 的 attention 模型少了什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:86) |
| T07 | 一次 backward 到底改变了什么？为什么需要清梯度，embedding 为什么也能训练？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:96) |
| T08 | AdamW 为什么要维护两份状态？它和“给 loss 加 L2”有什么区别？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:104) |
| T09 | warmup 与学习率衰减为什么有用？batch 变大就一定应线性放大学习率吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:123) |
| T10 | 梯度裁剪究竟限制什么？为什么要在累积和 unscale 之后裁剪？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:131) |
| T11 | 梯度累积何时等价于大 batch？为什么变长样本不能简单平均每个 microbatch 的 loss？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:145) |
| T12 | loss 完全不下降，你按什么顺序排查？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:161) |
| T13 | 某一步 loss 突然升高，甚至 NaN，你会怎样定位并恢复？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:169) |
| T14 | 训练 loss 降、验证 loss 升；或者验证 loss 比训练还低，分别说明什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:177) |
| T15 | loss 看起来不错，生成却重复、乱码、很快 EOS 或答非所问，怎么解释？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:185) |
| T16 | 长上下文 loss 更差、训练越久反而忘记已有能力，分别应该查什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:193) |
| T17 | 你说某个改动让训练变好，怎样设计一个可信的对照实验？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:201) |
| T18 | FP16、BF16、FP32 有什么差别？混合精度为什么需要 loss scaling？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:211) |
| T19 | 模型参数不多却 OOM，如何按内存构成定位？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:219) |
| T20 | GPU 利用率低一定是数据 loader 慢吗？FlashAttention、重计算分别省什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:229) |
| T21 | 怎样估算模型参数量、训练 FLOPs 和训练 token 预算？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:237) |
| T22 | 单卡扩成多卡，DDP、状态分片、张量并行、流水线并行分别解决什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:245) |
| T23 | 预训练、SFT、LoRA 是什么关系？为什么 SFT 常把 prompt 的 label 设成忽略？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:253) |
| T24 | DPO 与普通 SFT 有什么不同？你如何判断后训练真的改进了模型？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/01-principles-and-diagnosis.md:261) |

## BPE、数据管道与训练样本：20 道面试题

| 题号 | 问题 | 校对 |
|---|---|---|
| B01 | BPE 的“训练”和语言模型的“训练”，分别学到什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:18) |
| B02 | 为什么用 byte-level BPE？中文、emoji 和乱码分别怎么处理？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:26) |
| B03 | 手算一轮 BPE：为什么要按词频加权？并列和重叠如何处理？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:34) |
| B04 | 编码时为什么按 merge rank，而不是频率最大或最长匹配？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:51) |
| B05 | 为什么先预分词，并把特殊 token 单独处理？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:59) |
| B06 | 你的 C++ BPE 实际实现了什么？用对象状态讲清一次训练和编码。 | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:67) |
| B07 | 怎样证明 tokenizer 正确？round-trip 测试够不够？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:86) |
| B08 | 流式编码一定等于一次性编码吗？当前实现有什么边界？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:94) |
| B09 | 词表大小怎样影响训练成本、上下文和 loss？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:109) |
| B10 | memmap 解决什么问题？是否意味着训练全过程零拷贝？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:117) |
| B11 | 为什么每个训练样本要取 T+1 个 token，却只前向 T 个？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:125) |
| B12 | 把多个文档拼起来训练，EOS、attention mask 和 loss mask 分别做什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:141) |
| B13 | 数据泄漏和数据质量如何让验证 loss “骗过你”？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:149) |
| B14 | 训练残留中的 `.bin`、配置和 checkpoint，怎样才能相互核对？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:157) |
| B15 | C++ 编码把所有 merge 规则按顺序执行一遍，为什么不必每轮重新找最小 rank？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:165) |
| B16 | 两组 pair 频次相同时，当前 C++ 实现选谁？为什么同 seed 也未必保证跨平台相同词表？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:184) |
| B17 | 为什么把两个 uint32_t 打包为 uint64_t？`std::move(pair)` 真的移动了 map 的 key 吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:194) |
| B18 | UTF-8 中文、内嵌零字节和无效 token ID，在这份 C++ 实现里分别怎样处理？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:204) |
| B19 | 头文件说支持 GPT-4 pattern、special tokens、save/load，怎样判断哪些能力真的可用？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:214) |
| B20 | 为什么测试打印 “All tests passed” 也可能没证明功能正确？你会怎样补验证？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/02-tokenizer-and-data.md:224) |

## 从自己的 CS336 训练闭环回答面试题

| 题号 | 问题 | 校对 |
|---|---|---|
| C01 | 你能用两分钟讲清一次有代表性的训练，并说明从其他训练中学到了什么吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:27) |
| C02 | 从五个 token 到一个训练目标，标签到底怎么来？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:37) |
| C03 | 给定一组训练配置，如何推导张量形状与内存大头？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:50) |
| C04 | 如何不用框架直接算出 32,026,368 参数？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:58) |
| C05 | RMSNorm 应该归一化哪个轴，为什么不能离线算完？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:70) |
| C06 | RoPE 的位置缓存是什么状态？为什么不跟权重一起保存？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:78) |
| C07 | 为什么 attention 后还要 FFN？SwiGLU 门控是不是概率？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:86) |
| C08 | 多头拼接后为何要 contiguous？能只靠 view 换维度顺序吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:94) |
| C09 | 为什么 causal mask 包含对角线？全遮蔽一行会怎样？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:102) |
| C10 | 交叉熵为什么必须接 logits？当前稳定计算还有什么边界？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:110) |
| C11 | zero_grad、backward、clip、step 的顺序为什么不能随便改？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:118) |
| C12 | 自己的 AdamW 与 PyTorch 能称为逐步完全一样吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:126) |
| C13 | 这个 warmup/cosine 调度的 2000 是周期长度吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:134) |
| C14 | 为什么 eval() 和 no_grad() 都出现？val loss 低于 train loss 一定异常吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:140) |
| C15 | 只改变评估频率，为什么训练结果可能变了？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:148) |
| C16 | 当前 checkpoint 能恢复什么，不能保证什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:156) |
| C17 | 组件测试通过，为什么从零训练仍可能出问题？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:164) |
| C18 | 训练代码里有自定义函数，就等于训练用了它吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:170) |
| C19 | 为什么推理每次只用最后一个位置的 logits？这里有 KV cache 吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:178) |
| C20 | 怎样为一次训练改动设计从正确性到收敛与性能的验证？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/03-cs336-source.md:186) |

## 从 PyTorch 到 llm.c：把训练原理落实到内存、梯度与执行顺序

| 题号 | 问题 | 校对 |
|---|---|---|
| L01 | 你读的 llm.c 究竟是哪一种训练实现？为什么要先说清楚？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:5) |
| L02 | 为什么手写 backward 到处是 `+=`？漏掉一次会发生什么？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:15) |
| L03 | 不用 autograd，你能推导 Linear 的反向并说明并行写冲突吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:31) |
| L04 | Attention 反向到底反传什么？为什么 softmax 不必显式构造 Jacobian？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:47) |
| L05 | LayerNorm 为什么保存均值和 `rstd`？均值、方差也需要参与求导吗？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:65) |
| L06 | 为什么把所有参数放在连续内存里？`V=50257` 与 `Vp=50304` 有什么区别？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:79) |
| L07 | 为什么把 softmax、交叉熵与它们的反向融合？那条 `__syncthreads()` 为什么不能删？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:89) |
| L08 | 怎么证明自己写的反向正确？loss 能下降够不够？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:109) |
| L09 | 梯度累积为什么除以 micro-batch 数？多卡再平均会不会多除一次？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:119) |
| L10 | BF16 有 FP32 那样的指数范围，为什么还保留 FP32 master weights？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:129) |
| L11 | “模型参数只占几百 MB，为何训练 OOM？”如何先做内存账？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:139) |
| L12 | Activation checkpointing 为什么能省内存？为什么它可能同时让 tokens/s 提升？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:149) |
| L13 | FlashAttention 为什么更省显存？它是不是把 Attention 的计算量变成了线性？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:159) |
| L14 | DDP 和 ZeRO 分别解决什么？为什么 llm.c 的 ZeRO-1 也出现 ReduceScatter？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:169) |
| L15 | 为什么要先把梯度聚合完，再算全局范数和裁剪？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:185) |
| L16 | 恢复权重与恢复训练有什么区别？为何还保存“上一次更新前的 RNG”？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:195) |
| L17 | GPU 利用率高就说明训练高效吗？如何解释 tokens/s 与 MFU？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:205) |
| L18 | 多卡训练突然 hang，为什么要先查“最后一个一致完成的阶段”，而不是先改 NCCL 参数？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/04-llmc.md:215) |

## 实战推演与模拟面试

| 题号 | 问题 | 校对 |
|---|---|---|
| P01 | 白板题：不用背模块名，讲清从五个 token 到两次参数更新 | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/05-practice-and-mock.md:5) |
| P02 | 手算题：从 CE 到共享权重的反向 | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/05-practice-and-mock.md:13) |
| P03 | 实验题：loss 不降，如何用最少实验划分问题？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/05-practice-and-mock.md:21) |
| P04 | 恢复题：A 连续跑 20 步，B 在 10 步保存重启，怎样判断是否“接上了”？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/05-practice-and-mock.md:33) |
| P05 | 系统题：小模型为什么 OOM，如何确定真正瓶颈？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/05-practice-and-mock.md:41) |
| P06 | 进阶题：从单机小模型扩展，怎么选择数据、模型和并行方式？ | [查看答案](/Users/magician/karpathy/cs336/assignment1-basics/docs/training-interview/05-practice-and-mock.md:51) |
