# llm.c 当前源码证据与边界

- 核查位置：`/Users/magician/dev/clion/llm.c`；本次 HEAD `f1e2ace651495b74ae22d45d1723443fd00ecd3a`；核查日期 2026-10-26。未改源码、未启动训练、未执行 CPU/GPU 测试。仓库存在用户的 `.gitignore` 修改及未跟踪 CMake 文件，不动它们。
- `train_gpt2.c`：FP32 CPU 教学实现，手工反向；入口 `1077` 及 `1081` 读 `gpt2_124M.bin`，不能称入口默认从零训练；`1164–1168` 是 data → forward → zero_grad → backward → update。
- `train_gpt2.py`：PyTorch GPT-2 参考，`128–180` learned positional embeddings + LayerNorm + weight tying，`88–114` GELU MLP、Pre-LN residual，`149–160` 初始化/残差投影缩放，`241–269` weight decay 参数分组与可选 ZeroRedundancyOptimizer，`791–829` 累积及最后 micro-step DDP 同步。
- `train_gpt2_fp32.cu`：独立 FP32 CUDA 教学路径。只核对到文件头与基础 kernel 类型，未拿主 CUDA 所有能力套用其上。
- `train_gpt2.cu`：主 CUDA 路径默认 `use_master_weights=1,recompute=1`（`344–349`）；`llmc/cuda_common.h:81–91` 定义 FP32/FP16/BF16，默认 BF16；`Makefile:233` 默认 PRECISION=BF16。FP16 scaler 未实现见 `cuda_common.h:85`，checkpoint FP16 拒绝路径见 `train_gpt2.cu:454–466`。
- 参数和梯度 `floatX`；master/m/v 为 float；完整 gradient buffer `train_gpt2.cu:367–370`，m/v/master 按 `shard_num_parameters` 分配见 `395–408`。故 BF16 + master + ZeRO1 的这些状态理论量为 `4P+12P/D` 字节，忽略 padding/allocator/workspace 等。
- `train_gpt2.cu:219–250` 实际 `recompute>=2` 才重算 LayerNorm；邻近注释出现 `>=1` 不应跟随误读。recompute1 重算 GELU，recompute2 另重算 LN；反向消费 `894–926`。
- CUDA 反向先在首 micro-step 清参数梯度，`819` 按 `BT*accum` 归一化；`928–947` 最后 micro-step 逐层发通信；`967` 设备同步。日志平均 loss 与模型梯度通信不同，不能说平均 loss 实现了数据并行训练。
- `llmc/zero.cuh:514–551` stage0 ncclAllReduce/ncclAvg，stage1 ncclReduceScatter/ncclAvg；`558–577` 明确 stage2/3 未支持；`train_gpt2.cu:1108–1118` owner 更新后 AllGather 参数。即便 stage1 用了 ReduceScatter，也仍有完整梯度 buffer，不可写成通用 ZeRO2 已实现。
- `llmc/fused_classifier.cuh:65–132` 覆写 logits 为 dlogits；`83–92` loss 旧值读取与覆写间有 block 同步；`train_gpt2.cu:839` 下一消费者是输出 matmul backward。其当前 loss 仍 `-log(prob)`，不能把融合说成必然 logsumexp 稳定实现。
- `train_gpt2.cu:1209–1245` 保存 optimizer/master/RNG/data 位置及 shuffle；`1281–1287` 按上一更新前 RNG 重建低精度权重；`1316–1333` rank0 模型、各 rank 状态、barrier、DONE。保存完状态的设计不等于已验证任意环境逐位续训。
- `test_gpt2.c:68–82` 读 Python 参考 logits/loss/gradients；`115–166` 比较 logits/loss/参数梯度；`172–185` 比较十步 loss。只读到了测试设计，未执行，不报告 PASS。
- `train_gpt2.cu:1126–1152` MFU 的本地公式为 `6N+6LCT` 每 token，是估计；`1825–1874` CUDA event 计时、global tokens/s、排除首步影响。
- `llmc/dataloader.h:194–218` 从 uint16 token 流读 `BT+1`，构造 `input[i]=buffer[i]` 与 `target[i]=buffer[i+1]`。不能拿这个 dtype 反推 CS336 当前训练的 uint32 数据文件格式兼容。
- 本地源码与 README 的示例训练日志不是用户训练 llm.c 的直接证明；本次未审计大二进制权重来源，也未发现足以归属用户实跑的训练日志，因此交付不包含 llm.c 实跑指标。

## 已核实的外部原始资料

- https://docs.pytorch.org/docs/2.14/notes/amp_examples.html ：unscale 在 clipping 前、有效 batch 内 scale 保持不变。
- https://docs.pytorch.org/docs/2.14/notes/ddp.html ：梯度桶异步平均及 collective 顺序一致要求。
- https://arxiv.org/abs/2205.14135 ：FlashAttention 的 IO-aware exact attention 定义。
- https://www.deepspeed.ai/tutorials/zero/ ：ZeRO 各 stage 的状态分片边界。

以上文档用于一般原理，源码事实仍以本地 checkout 为准。
