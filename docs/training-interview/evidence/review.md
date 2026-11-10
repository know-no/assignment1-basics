# 面试资料首版独立审核记录

审核日期：2026-10-26。角色：独立 reviewer/verifier；作者之外的单独 lane。未修改用户模型、训练代码或 checkpoint，未执行 llm.c/GPU 训练。

本记录针对首版 76 道问答和 6 个推演。用户随后补充 C++ BPE 目录，最终章节扩展到 82 道问答；新增与修订内容另见 [C++ 独立复核](cpp-bpe-review.md)。

## 已审范围

- `02-tokenizer-and-data.md`：14 题全篇阅读，核对 tokenizer 训练/编码/流式边界和训练实际数据入口。
- `03-cs336-source.md`：20 题全篇阅读，重点核查数学、形状、优化器状态、mask、评估 RNG、恢复、初始化与测试边界。
- `01-principles-and-diagnosis.md`：24 题全篇阅读，检查核心推导及通用事实，未将其扩展机制视为用户历史经历。
- `04-llmc.md`：18 题全篇阅读，重点核查 fused classifier、累积、混合精度、ZeRO、范数、checkpoint 和计时源码。

## 核实的关键事实

1. 参数量 `2Vd + L(4d²+3df+2d)+d = 32,026,368`；两个词表矩阵占 80.345%。单个训练 logits 为 1,646,821,376 bytes = 1.53372 GiB；单层 FP32 attention 分数为 64 MiB。独立算式检查通过。
2. 当前自写 AdamW 先梯度更新再衰减；本机 PyTorch 2.6 实现先衰减旧参数。文中差 `η²λu` 为真实更新顺序差，描述正确。
3. `train.sample_batch` 使用 NumPy 全局 RNG；train/eval 共用该函数。改变 eval 消费次数能改变后续训练窗口。当前 checkpoint 只保存模型、optimizer、iteration，不保存 RNG。
4. 顶层 `SimpleTransformer.forward` 拒绝超 context 输入，故普通训练主路径不进入 attention 类的额外 local-mask 分支。
5. attention/FFN 的标准 `randn` 初始权重与测试注入参考权重确实不同；资料正确写成待实验验证的风险，没有倒推为历史事故。
6. llm.c 的 CPU/Python/FP32-CUDA/主 CUDA 版本区分明确；未声称用户已运行多卡训练。
7. llm.c 主 CUDA 的参数/梯度完整分配，ZeRO-1 的 master/m/v 分片，近似状态内存 `4P+12P/D` 成立。梯度累积、`ncclAvg`、分片范数、ReduceScatter/AllGather 和阶段支持边界都与源码一致。
8. llm.c checkpoint 的旧更新 RNG、最终 RNG、数据 shuffle/位置恢复、各 rank 状态文件与 DONE barrier 顺序均得到源码支持。
9. 02/03/llm.c 章节共 92 条本机绝对路径行引用检查，无不存在路径或越界行号。
10. 理论部分的 CE 梯度、变长 token 加权/DDP `R*S_r/N`、PPL 基线、LoRA 参数计算、DPO 对数比率均无实质错误。

## 需要校正的教学注释

llm.c fused classifier 示例中的 `__syncthreads(); // 全 block 读旧值结束，才能原地写梯度` 应更精确地改为：确保 thread 0 已读取 loss 所需的旧目标 logit，再允许其他线程原地写梯度。barrier 之后其他线程仍会读取自己负责的旧 logits 来算概率，所以不能说所有旧值读取均已结束。正文的依赖解释正确。

## 验证边界

- 原仓库现有测试有已知 SiLU adapter 未接线失败；此审核不将其改写为全部通过。
- checkpoint CPU smoke 是当前代码下四个固定窗口的有限推理检查，不能代表历史验证 loss、完整收敛或 GPU 性能。
- 首版仅检索两个指定项目，当时未定位 C++ BPE；后续已在用户补充目录核实，相关设计题、证据卡已更新，见上述补充复核。

## 最终附加审核

已通读最终目录内的 `README.md`、`00-evidence.md`、`05-practice-and-mock.md`。76 道问答加 6 个实战推演共 82 项；题号分配 T/B/C/L/P 不冲突。学习路线、模拟面试与正文覆盖对应，实战练习明确是待做实验，没有把方案当作执行结果。P05 的 FP32 底座 `16×32,026,368 / 2²⁰ = 488.68359375 MiB` 已独立复算。

确认最终 `04-llmc.md` L07 同步注释已改为“确保 thread 0 已读完计算 loss 所需的旧 logit，再允许原地写梯度”，该问题已关闭。

README 的 CPU backward 跳转已修正为 `train_gpt2.c:898`，再次确认与实际函数入口一致，该定位问题已关闭。

审核结论：已审正文与证据陈述无未解决的实质性技术阻断项，可作为面试准备材料交付。最终题目索引、源码指纹与整包文件链接的生成/机械检查由根 agent 完成；本结论不扩展为原仓库测试全部通过或 GPU/分布式运行已验证。
