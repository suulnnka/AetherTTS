# AetherTTS

面向 **嵌入式 Linux（中低端手机 SoC 水平、纯 CPU）** 的高自然度中英双语（支持中英混读）**双向流式**语音合成系统，目标听感对标 Siri / 小爱同学。

> **当前阶段：Phase 1 `a11.1` 下一代模型架构升级与端侧 W8A32 闭环** — 主力 `E3_chunk_attn_C4_L8`（`a11.1` 架构 / `v5` 特征缓存）
>
> - `a8` 解决对齐坍缩；`a9` 实机 2 线程 INT8 流式达成 `TTFA ≈ 27.8 ms` / `RTF ≈ 0.149`；`a10` 完成 `v5` 真清浊音特征、2D Mel 判别器与 48 阶啁啾谐波源升级。
> - `a11` 首轮 `BZNSYP full_quality` 实测验证了声学侧收益（`UTMOS_PreVocos` `3.239` vs `a10` `3.170`、`Formant_Sharp` `0.777` vs `0.726`、`Mod_93Hz` `0.0024` vs `0.0036`、CPU 2 线程加速 `22%`），同时定位了初版 `physics_a11` 噪声库瑞利幅度抖动、固定 `r^h` 高频谐波衰减过陡、FFN 压缩与 8 判别器失衡及 GTA 过早介入导致的自训声码器音质回退；**`a11.1`** 坚持「**① 音质首位 > ② 流式 RTF > ③ 参数体积**」完成针对性修复：
>   - **声学（`5.15M`）**：保留 `num_sinks=2` NoPE Attention Sinks + Exclusive Self-Attention (`XSA`) + `prosody_delta_std_loss`，上调 `loss_uv` 权重至 `0.35` 平衡共享 `f0_uv_predictor` 梯度，并修正评测表 `infer_params_m` 剔除训练期 `align_aux_head`；
>   - **声码器（`6.36M`，全容量 `dim=320, mult=3.0`）**：`CausalHarmonicSource` 升级为**音高无关频域衰减 `α ∈ [0.06, 0.60] Np/kHz` (`r = exp(-α·f0/1000)`) + 无抵消误差分母 `(1-r)² + 4r·sin²(θ/2)`** 的 `O(1)` 闭式全奈奎斯特（`10.8 kHz`）谐波源；`StreamingISTFTHead` 默认采用 `free_a11`（全容量 `4×513` 自由复频头恢复塞音/塞擦音瞬态独立相位 + 结构性 DC/Nyquist 置零，消除噪声库与 `noise_pos` 状态）；
>   - **训练与导出**：保留 OLA 边缘 `512` 采样点裁剪与去 DC 匹配，修正判别器护栏为单判别器均值（`< 0.25` 暂缓更新），恢复 Stage 2 末 `25%`（`75%` 处切入）`p=0.25` 温和 GTA 微调与 `0.2` Log-RMS 锚定；ONNX 导出支持 SHA-256 常量去重与 `float64` 相位缓冲保真（三段流式 W8A32 总计 **`11.71 MB`** 与 `a10` 持平，其中 `vocoder_step.int8` `6.40 MB`，2 线程纯 CPU 声码器较 `a10` 提速 **`26.6%`**，QAD 烘焙对齐 `vocoder_SNR = 94.1 dB`），100% 复用 `v5` 特征缓存并兼容历史 `a9/a10/physics_a11` 权重。
>
> 升级明细、BZNSYP 实测取证与 `a11.1` 修复见 [`docs/08_phase1_a11_architecture_upgrade.md`](docs/08_phase1_a11_architecture_upgrade.md)（历史 `a9/a10` 取证见 [`docs/07_phase1_a9_forensics_and_a10_upgrade.md`](docs/07_phase1_a9_forensics_and_a10_upgrade.md)）。

---

## 核心设计目标与约束

| 维度 | 目标指标 / 选型决策 |
| :--- | :--- |
| **运行硬件** | 嵌入式 Linux（ARMv8 Cortex-A55/A76 级 SoC），**纯 CPU**（≤ 2 大核，RAM < 150 MB） |
| **音质与音色** | **单音色特化**（对标 Siri / 小爱同学）：零幻觉、零吞字、准确多音字与韵律、24 kHz |
| **语种能力** | 中文 + 英文 + 偶尔中英混读（Code-Switching） |
| **生成范式** | **单步直出 + 音高无关闭式全奈奎斯特啁啾谐波源-滤波器（`a11.1`）**：`NoPE Sinks + XSA` 分块前瞻主干 + 显式 Duration + 多尺度空洞 `F0/UV`/Energy 预测 + 6 层空洞帧解码器 + `O(1)` 音高无关闭式全奈奎斯特谐波源 & `free_a11` 去直流自由复频头 `CausalVocosLite`；推理端到端 `11.51M`（声学 `5.15M` + 声码器 `6.36M`，三段 W8A32 共 `11.71 MB`），Aligner / 深监督头 / 训练期 2D Mel 判别器全部剥离 |
| **流式能力** | **流式输入（对接 LLM）+ 流式输出**：前端消歧滑窗与声学右前瞻共享 `L=8` 音素预算（英文默认 `L=12`，Chunk 0 渐进首块前瞻 `L0=6`）；未旋转 K 局部相对 RoPE + 2 NoPE Sinks 支持数小时不重置状态；首包 `7` 帧（75 ms）在首个文本块内出声，稳态切回 `16` 帧 |
| **延迟与速度** | 目标纯 CPU `RTF < 0.10`、`TTFA < 150 ms`（同口径 2 线程实测 `a11.1` 声码器较 `a10` 提速 **`26.6%`**，`RTF 0.0208` vs `0.0284`） |
| **内存占用** | C++ 流式引擎峰值 RSS：W8A32 中文 `≈ 99 MB` / 英文 `≈ 101 MB`，W8A8（int8 GEMM，输出需盲听验收）`≈ 71 / 73 MB`（x86 桌面、glibc、2 线程、流式且回调即丢弃实测；ARM 开发板待实测） |
| **数据与训练控时** | **严格控量（12–25 小时黄金单音色语料）**：商用友好优先 + Apache 2.0 大模型离线蒸馏造数，单卡数小时内收敛 |

---

## 快速开始

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/suulnnka/AetherTTS/blob/main/notebooks/AetherTTS_Colab_Phase1_Experiment.ipynb) — 在 Google Colab 打开（自动云盘高频断点备份）；自建 RTX 4090 / Linux 服务器可用同一 Notebook，或用 [`aethertts_phase1.py`](scripts/aethertts_phase1.py) 后台运行（全部文件纯本地保存）。

```bash
# 0) 门禁自检（几秒）
python scripts/aethertts_phase1.py --selftest --skip-pip

# 1) 中文单语模型（默认 C=4, L=8, W=48）-> QAD & 导出 ./onnx_export
python scripts/aethertts_phase1.py --profile full_quality --dataset bznsyp --batch-size 64 --root ./aethertts_exp --skip-pip
python scripts/quantize_qad.py --root ./aethertts_exp --dataset bznsyp --profile full_quality --out-dir ./onnx_export

# 2) 英文单语模型（ljspeech 自动启用 C=4, L=12, L0=6, W=72）-> QAD & 导出 ./onnx_export_en
python scripts/aethertts_phase1.py --profile full_quality --dataset ljspeech --batch-size 64 --root ./aethertts_exp --skip-pip
python scripts/quantize_qad.py --root ./aethertts_exp --dataset ljspeech --profile full_quality --out-dir ./onnx_export_en

# 3) 编译 C++17 流式引擎（需 ONNX Runtime C/C++ SDK；GitHub 不可达时用 fetch_ort_sdk.py 从官方 NuGet 包获取）
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=/path/to/onnxruntime-sdk
cmake --build cpp/build -j
python scripts/test_frontend.py --native          # Python 前端单测 + 与 C++ 前端逐 token 一致性

# 4) 网页演示：默认走 Python 绑定 -> libaethertts_c_api（INT8 QAD、逐字符推入纯流式），网页端可选 自动 / 中文 / English，精度可选 W8A32-QAD / W8A8 / FP32
python scripts/aethertts_server_onnx.py           # http://127.0.0.1:8001
```

> `*.onnx` 不随仓库同步（已 gitignore），克隆后需先运行上述 QAD 命令生成模型；不做量化蒸馏时可用 `scripts/export_onnx.py` 直接导出。所有推理入口（`infer_onnx.py` / HTTP 服务 / C++ / 各语言绑定）均从 `./onnx_export`（英文 `./onnx_export_en`）加载。

---

## 仓库目录与文档导航

```text
AetherTTS/
├── README.md                                     # 项目总览与路线图（本文件）
├── notebooks/
│   └── AetherTTS_Colab_Phase1_Experiment.ipynb   # 单一真相源 Notebook（训练 / 模型 / 评测代码均以此为准）
├── scripts/
│   ├── aethertts_phase1.py                       # 独立训练与评测 CLI（含 --selftest / --profile-steps），由 sync 脚本生成
│   ├── aethertts_lib.py                          # 无副作用纯模型与音系前端库，由 sync 脚本生成，供诊断 / 推理 import
│   ├── sync_phase1_script.py                     # Notebook -> aethertts_lib.py + aethertts_phase1.py 同步与校验
│   ├── run_phase1_local.py                       # Notebook 顺序执行包装器
│   ├── diagnose_phase1.py                        # 8 链路逐级隔离诊断、对齐取证与 ChunkAttn 校验
│   ├── export_onnx.py                            # 离线两段式 + 三段式流式 ONNX 导出（默认 W8A32 INT8 + 数值一致性校验）
│   ├── quantize_qad.py                           # 两阶段 INT8 W8A32 量化感知蒸馏（QAD）+ 自动导出 ONNX
│   ├── w8a32_quant.py                            # W8A32（Weight-Only 对称逐通道 INT8 + FP32 算术）STE 与 ONNX 图量化库
│   ├── aethertts_infer.py                        # PyTorch 推理入口（文本 -> 24 kHz 波形，离线 / 流式）
│   ├── infer_onnx.py                             # 零 PyTorch 依赖的 ONNX Runtime 推理脚本（W8A32 / INT8 / FP32）
│   ├── aethertts_server.py                       # PyTorch 后端 HTTP 演示服务
│   ├── aethertts_server_onnx.py                  # 网页演示服务：默认 Python 绑定 -> C++ 流式引擎（INT8 QAD 纯流式，中英文可选），可回退纯 Python onnxruntime
│   ├── tts_http.py                               # HTTP 服务共用的 HTTP 层与 Engine 协议（backend / precision / lang 选择）
│   ├── build_lexicon.py                          # 离线静态词典编译（仅构词典时依赖 pypinyin / jieba / cmudict）
│   ├── lexicon_frontend.py                       # 纯标准库静态词典前端 + 中英 TN（数字/时间/日期/序数…）+ 英文缩写/缩略词处理 + 0 字延迟推测式流式前端
│   ├── test_frontend.py                          # 前端单测：TN 读法、流式分块一致性、Python <-> C++ 逐 token 一致性（--native）
│   ├── fetch_ort_sdk.py                          # 从官方 NuGet 包获取 ONNX Runtime C/C++ SDK（GitHub release 不可达时的编译依赖来源）
│   └── text_frontend.py                          # 无 PyTorch 依赖的中英音系前端（与 aethertts_lib.py 词表 / 映射 100% 一致）
├── cpp/                                          # sherpa-onnx 风格 C++17 流式引擎 + 稳定 C ABI (libaethertts_c_api) + CLI / 单测
├── bindings/                                     # 多语言绑定（C / Python / Go / Rust / C# / Node.js）与跨平台编译指南
├── web/index.html                                # 网页演示端
├── lexicon/                                      # 入库的静态词典源文件（zh_chars / zh_words / en_words，含人工维护的 en_extra.tsv），导出时复制到模型目录
├── onnx_export/                                  # 中文模型目录（本地导出产物，不入库）：*.onnx / onnx_meta.json / lexicon/ 运行时副本
├── data/
│   ├── datasets.yaml                             # 训练 / 前端 / 评测 / 蒸馏教师资源清单（含已核实链接与协议）
│   └── README.md                                 # 单音色数据策略与商用许可分级
└── docs/
    ├── 01_architecture_overview.md               # 整体架构、参数预算与首包延迟预算
    ├── 02_streaming_lookahead_survey.md          # 流式输入与有限右前瞻调研、主干对比矩阵与定型结论
    ├── 03_teacher_distillation_pipeline.md       # 商用友好教师离线造数与蒸馏方案
    ├── 04_evaluation_protocol.md                 # 四维客观评测 + 50 句人工盲听体系
    ├── 05_phase1_a4_experiment_report.md         # Phase 1 首轮实验报告与 a5 审计纪要
    ├── 06_phase1_a8_forensics_and_a9_upgrade.md  # a8 实机取证与 a9 全链路升级
    ├── 07_phase1_a9_forensics_and_a10_upgrade.md # a9 INT8 流式取证与 a10 升级
    └── 08_phase1_a11_architecture_upgrade.md     # a11 物理锚定声码器与 Sinks/XSA 声学架构升级
```

C++ 引擎的编译与各语言调用示例见 [`bindings/README.md`](bindings/README.md)。

---

## 项目路线图（Roadmap）

- [x] **Phase 0：技术调研与数据清单**
  - 锁定「单步 NAR + 有限右前瞻流式 + 轻量因果 iSTFT 声码器」总体方向
  - 整理并核实商用友好与学术对照的中英双语 / 混读数据集（[`data/datasets.yaml`](data/datasets.yaml)）
- [ ] **Phase 1：流式输入核心架构定型与 `a11` 音质精进闭环（当前收官阶段）**
  - 已完成：6 槽对比实验锁定 `E3_chunk_attn_C4_L8`；`a6–a10` 完备音系前端、`v5` 真清浊音特征、`blank=-1.0` 防坍缩对齐、2D Mel 对抗锐化、W8A32 QAD 端到端链路；`a11` 物理锚定闭式声码器 + NoPE Sinks / XSA / 韵律动态损失升级（见上方阶段说明）
  - 待完成：在 `BZNSYP` / `LJSpeech` 全量上跑完 `a11` `full_quality` 闭环训练，并执行 W8A32 QAD 与 ONNX 验收
- [ ] **Phase 2：真·流式前端闭环与双语精品音色**
  - 增量流式双语前端（已完成：0 字延迟推测式流式前端 + 中英 TN 数字/时间/日期/区间/序数/电话/货币 + 英文缩写/缩略词/驼峰词；Python 与 C++ 逐 token 一致），向 `ChunkLookaheadBackbone.forward_committed_with_lookahead` 输出 `(committed_ids, tentative_lookahead_ids)`
  - 15–25h 单音色精品双语语料 + Apache 2.0 教师离线补齐中英混读短板
  - 「多句连续流式输入不重置状态」的跨句韵律与零接缝爆音验收
- [ ] **Phase 3：量化验证与三段式流式图导出**
  - 已完成离线两段式与三段式流式 ONNX（`text_step` → `frame_step` → `vocoder_step`）导出与 INT8 保护；待在 `a10` 实机权重上完成 FP32 ↔ INT8 盲听无损验收
- [ ] **Phase 4：嵌入式 Linux C++17 纯 CPU 流式推理引擎**
  - C++17 流式引擎与多语言绑定已实现（`cpp/`、`bindings/`）；待补齐 ALSA/PCM 低延迟环形缓冲，并在双核 ARM64 开发板实测 `RTF < 0.10`、`TTFA < 150 ms`
