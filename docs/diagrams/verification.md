# 图解交付与验证记录

主入口：[图解阅读页](index.html)。2026-09-10 按当前工作区源码核实。

## Archify 架构图

### llm-overview

```text
diagram_type: architecture
output: /Users/magician/karpathy/cs336/assignment1-basics/docs/diagrams/llm-overview.html
specification_sha256: 3e1a30597380ee5a8ac017b959dea4ba782aa7f3208640b4b5ab21fe7a9b3ec8
artifact_sha256: 009d3ac517b0cd6bf4a1bba3650cd108b61d6e5ee1ed68e2c4e86389e3fd832c
validation: 9/9 showcase, 0 errors, 0 warnings
browser_evidence: passed
visual_review: passed
correction_rounds: 1
```

### attention-detail

```text
diagram_type: architecture
output: /Users/magician/karpathy/cs336/assignment1-basics/docs/diagrams/attention-detail.html
specification_sha256: 584f11d1c4c642d4edba1e1534a06757ec68b8e597a98a63816b2a56efe55ddd
artifact_sha256: 9db1a65c514e98524224df32fd80e7aaaf6460f3fd3fc98e2deac1ef460b844a
validation: 9/9 showcase, 0 errors, 0 warnings
browser_evidence: passed
visual_review: passed
correction_rounds: 1
```

浏览器自动检查覆盖 1440×900、1600×1000、1920×1080、2048×1320；两个端点尺寸均留有浅色/深色截图。实际图像审阅已完成，独立 reviewer 也查看了两份大尺寸浅色截图。自动记录中的 visualReview 保持 pending，它本身不代表人工视觉审阅。

## 高清 SVG / PNG 与阅读页

两张海报均实际查看；独立 reviewer 确认核心语义与布局可接受。两处类名叠线和 FFN 形状注释已修正。补充图是用 Python 生成的代码原生 SVG，PNG 由 Chrome 以 2× 分辨率渲染。它们不冒用 Archify 的 9/9 检查结果。

- [llm-poster.png](llm-poster.png)：3000×3220；SHA-256 `236d728e92b4d236a42e26adf2a155758abceabfe169fd33cd501afd78617c0d`。
- [attention-poster.png](attention-poster.png)：3000×3340；SHA-256 `89069772b570772f7140b9218635828c1794998cfa104ff5c4a1454943d1d996`。

阅读页在桌面 1440px 与手机 390px 宽度检查两种图页：无水平溢出，切换后始终仅一个图页可见。SVG 文字均未越出画布。配套说明为纵向阅读文档，允许正常纵向滚动。入口和说明链接已逐一确认目标存在。

## 源码与模型验证

依据 feature/mywork / HEAD 5fbddfd + 当前既存 attention 本地修改。各源文件校验值：

- `cs336_basics/full_llm.py`：`250fa20465d563ee56e962747dfe8b5869619be851ec9c6340fb4665216b9d74`
- `cs336_basics/casual_multi_head_self_attention.py`：`05df780c4dd263d7f1af0479445f5e2922673eb597c05987cd81ae0fdf67ae18`
- `cs336_basics/ffn.py`：`3c229218633ed331652aa916ca058ee4d04c59863234e48413b12851bea43bc8`
- `cs336_basics/rope.py`：`8f1b4672ed3e2510d9f928f4f3b2612e85565386161e4f2dc0469ac22f61f192`
- `cs336_basics/rms_norm.py`：`130e6a5fb04f9a43fe9d8cdf9edad96d813e604ae22bc65f4468ee661e864f0a`
- `cs336_basics/train.py`：`e9b11d552e1d4782d33cfbfe2e7e12e974c5cb3270a49f4a4e1e3942eb047953`

默认 CPU 小实例验证 `[2,4] → [2,4,256]`，输出有限、参数总数 6,425,856，并核实各层与 Embedding/LM head 参数独立。

`tests/test_model.py`：12 passed / 1 failed。唯一失败为 `tests/adapters.py:492` 的 `run_silu` 尚未实现；LLM/Block/MHA/RoPE/FFN 主线相关测试通过。没有修改模型或测试。

源码与图稿的独立审阅角色：diagram_verifier；最终结论为“没有剩余必须修复的问题”。


## FFN 原理说明增补验证

本次扩展 README 的 FFN 章节，并同步到图解阅读页 `index.html#ffn` 及其生成脚本。原有两份 Archify HTML 的哈希保持不变。

- 用真实 `FFN(2,3).forward` 核对人为指定矩阵的示例：`gate_linear=[1,-1,0]`，`up=[1,2,-1]`，`intermediate≈[0.731059,-0.537883,0]`，返回 `Δh≈[0.193176,1.268941]`。与手算值在 `atol=1e-6` 内一致。
- 同组权重下给输入添加另一个 token，原 token 的 FFN 输出保持不变，验证位置独立性。
- 独立 reviewer 核对了两路输入、SiLU 门控、矩阵方向、参数量、残差来源和数值示例，结论为无必须修正项。
- 阅读页在 1440px、390px 宽度均无水平页面溢出；FFN 自测答案可展开。已查看桌面和手机截图。代码与宽表在各自容器中可横向滚动。
- 本轮未修改模型源码或重跑整套模型测试；上面的 12 passed / 1 failed 是初版图解的验证记录。
