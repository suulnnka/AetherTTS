# Phase 1（a4）首轮实验报告与 `a5` 收敛纪要

> 日期：2026-11-24 ｜ 环境：自建 RTX 4090 (24GB) / 16 核 / 62GB RAM ｜ 数据：BZNSYP 8.5h（standard 档）
> 结论速览：**E3_chunk_attn_C4_L8 夺冠，主干定型方向确认；但 standard 档（15k/18k 步）严重欠训，声学与声码器双双不足，输出不可懂。后续只训 E3 + 声码器并切 full_quality 档。**

---

## 1. 实验执行情况

| 项目 | 状态 | 备注 |
| --- | --- | --- |
| a4 门禁自检 | ✅ 全过 | 6 模型流式等价 ~2e-06、零前瞻泄漏 (Leak=0.0)、GDN 梯度有限、声码器 OLA 等价 |
| 数据预处理 | ✅ 复用 | 旧 `cache/bznsyp_v2_max8.0h`（8.5h / train 8075 / val 80）秒级命中 |
| CausalVocosLite a4（含 2 帧前瞻） | ✅ 18k 步 | 12k 谱 + 6k GAN，30 分钟，mel L1 0.214 |
| 6 模型声学训练 | ✅ 各 15k 步 | **4 路并行**（`--models` 分组），GPU 打满 97%，聚合 ~34 it/s，共 ~90 分钟 |
| 合成 + 评测 | ✅（MER 缺失） | UTMOS/SQUIM/SIM/RTF 齐全；ASR(MER) 因 ctranslate2 缺 libcublas.so.12 全 NaN（见 §4） |
| 人工试听 | ❌ 不可懂 | E3 明显好于其他，但仅个别音可辨、电音明显（与客观指标一致） |

## 2. 结果

### 2.1 训练收敛（val mel L1，越低越好）

| 模型 | Val Mel L1 | 步数 |
| --- | --- | --- |
| **E3_chunk_attn_C4_L8** | **0.5281** | 15000 |
| E1_conv_unigru_L8 | 0.5460 | 15000 |
| E2_swa_L8 | 0.5769 | 15000 |
| E0_offline_bitransformer（上界参考） | 0.5851 | 15000 |
| E4_gated_deltanet_L8 | 0.6038 | 15000 |
| E1_conv_unigru_L0（零前瞻下界） | 0.6185 | 15000 |

- 流式模型全面超越离线双向 Transformer 上界（E0），“深分块前瞻”路线成立。
- L8 vs L0（同主干消融）：右前瞻净收益 Δ≈0.07 val mel。

### 2.2 综合评测排行榜（MER 列缺失，综合分中可懂度项按保底计）

| 排名 | 模型 | UTMOS↑ | SIM↑ | RTF(2线程)↓ | TTFA↓ | Seam_Click↓ | 综合分 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | **E3_chunk_attn_C4_L8** | **1.405** | **0.796** | 0.072 | 37.6ms | 0 | 47.68 |
| 2 | E2_swa_L8 | 1.350 | 0.733 | 0.063 | 18.5ms | 0 | 46.12 |
| 3 | E1_conv_unigru_L8 | 1.300 | 0.713 | **0.049** | **13.3ms** | 0 | 45.86 |
| 4 | E0_offline | 1.323 | 0.701 | 0.010* | 60.2ms | 0 | 45.28 |
| 5 | E4_gated_deltanet_L8 | 1.303 | 0.663 | 0.091 | 22.7ms | 0 | 43.18 |
| 6 | E1_conv_unigru_L0 | 1.271 | 0.625 | 0.083 | 19.8ms | 0 | 42.11 |

（GT 真声锚点 UTMOS = 3.787；*E0 为离线整段合成，RTF 无流式意义）

- 延迟指标全部达标：TTFA 13–38ms（目标 <150ms），RTF 0.049–0.091（目标 <0.10），流式拼接零爆音。
- **UTMOS ~1.3 的绝对值客观上接近噪音**，与人工试听一致；本排行榜只反映**相对**优劣。

## 3. 质量问题定位

对 E3 best.pt 与声码器逐环节隔离测试（3 条 val 句，UTMOS）：

| 链路 | UTMOS | 损失 | 结论 |
| --- | --- | --- | --- |
| 真声 GT | 3.86–4.23 | — | 参考 |
| GT mel → 预训练 Vocos | 3.16–3.79 | ~0.4 | mel 提取损失小，正常 |
| GT mel → 自训 CausalVocosLite | 1.90–2.21 | **~1.3** | ⚠️ **声码器欠训 = “电音”来源**（18k 步 / GAN 段仅 6k） |
| 推理 mel → 预训练 Vocos | 1.32–2.02 | **~1.9** | ⚠️ **声学推理欠训 = “听不清”来源** |

佐证：F0 预测器完全正常（均值 249 vs GT 237Hz）；时长比 0.81–0.97，合理；真实推理路径 mel L1 = 1.30–1.66，而 teacher-forced 验证只有 0.53——差距来自“预测时长 + 非强制对齐”的推理路径，是 NAR-TTS 的典型欠训表现（通常需要 10 倍步数量级才出可懂语音）。

**判定：不是代码 bug，是 standard 档训练预算不足。** a4 的修正（Beta-Binomial 先验、STE 硬对齐、帧级前瞻）方向都有效（a4 全线优于 a3），只是还没训到位。

## 4. 环境与工程备忘

1. **向量化对齐热路径**（已合入，`b1181c2`）：Viterbi 批向量化 30→15ms、Beta-Binomial 先验 13.2→0.5ms，单进程提速 +52%；4 路并行后 GPU 打满，CPU 不再是瓶颈。
2. **4 路并行训练**：`--models` 按 `{E0,E2} {E1L0,E1L8} {E3} {E4}` 分组各起一进程，产物目录/断点天然隔离；训完后跑一次全量（无 `--models`）合并评测。各 worker 训完会各自跑子集评测（冗余但无害）。
3. **ASR 评测在 GPU 上失败**：ctranslate2 4.9.1 需要 CUDA12 的 `libcublas.so.12`，本机 torch 为 cu13。补装 `nvidia-cublas-cu12 + nvidia-cudnn-cu12` 或改用 CPU int8 whisper；当时未修复，故 MER 列为 NaN。
4. **下载断点续传**：代理下 `hf_hub_download` 会假死，改用 `curl -C -` 重试循环手动放置到 `datasets/raw/BZNSYP.tar.bz2` 可命中 notebook 缓存路径。

## 5. E3 训练速度与提速路线

| 指标 | 数值 |
| --- | --- |
| 单独训练速度 | **3.07 it/s**（326ms/步：前向 148ms + 反向 177ms，batch 32） |
| 4 路并行时 | 2.76 it/s（15000 步 / 90.7 min）— 争用仅损失 11%，自身 chunk 串行是主瓶颈 |
| 模型参数 | 总 5.28M；推理 4.99M（aligner 0.29M 仅训练用）；+ 声码器 3.67M ≈ 系统共 8.7M |

慢的根因是**设计选择**：训练 forward 逐 chunk 模拟流式推理（T/4 个 chunk × 5 层的小 kernel 串行发射），换取训练↔流式推理 100% 数学等价（Stream Diff ~1.7e-06）。当时评估的提速选项：

| 方案 | 是否破坏训练↔流式等价 | 说明 |
| --- | --- | --- |
| 训练改全序列稠密双向 attention（E0 式），推理仍分块 | ❌ 破坏 | 训练目标函数与部署计算图是两个不同函数 |
| **两段式课程：粗/稠密预训练 → 精确分块路径精调** | ✅ 不破坏 | 最终部署的是被充分训练的分块图；预训练只改变初始化 |
| **层主序窗口批量化** | ✅ 不破坏 | 逐元素数学等价的纯实现优化 |
| 单独跑 / KV cache 环形缓冲 / `torch.compile` / batch 32→64 | 不破坏 | 分别约 +11% / 10–20% / 1.5–2×（数值非逐位等价，需过 1e-4 门禁）/ 30–50% |

**层主序窗口批量化**（推荐，预计 2.5–4×，E3 从 3.07 → 7–10 it/s）的依赖结构分析：

- 每层注意力的输入 = 上一层输出 + KV cache，而 KV cache 存的是**层输入的线性投影**，与同层注意力结果无关 → 同层全部 chunk 窗口可叠入 batch 维，做**一次**块对角 mask 的批量 attention（`[C+L]=12` 查询 × `[W=48 + 12]` 键）；
- 唯一的跨窗口依赖是 conv state，但它存的是注意力后、FFN **前**的 `h` → 先批量算完整层 h，再对窗口序列跑轻量 conv+FFN 扫描，数值逐元素等价。**该方案已在 `a5` 落地**为 `unfold + SDPA` 层主序零循环并行（见 [`02_streaming_lookahead_survey.md`](02_streaming_lookahead_survey.md) §6）。

## 6. 产物位置

```
aethertts_exp/
├── runs/*_a4_fL2/                 # 6 模型 checkpoint（best/latest/milestone/INT8，全部 .done）
│   └── E3_chunk_attn_C4_L8_*/previews/   # E3 训练全程试听（step_1500→15000）
├── vocoder/causal_vocos_lite_bznsyp_standard_phase1_a4_L2/
├── eval_samples/bznsyp_standard_phase1_a4_fL2_vL2/   # 每模型 offline/streaming/pretrained_vocos + GT
├── reports/bznsyp_standard_phase1_a4_fL2_vL2/        # leaderboard.csv/json、per_sample、图表、盲听表
├── cache/bznsyp_v2_max8.0h/        # 特征缓存（a5 起升级为 v3 共享特征池 bznsyp_v3_pool）
└── datasets/raw/BZNSYP.tar.bz2    # 原始压缩包（2.35GB，已验证完整）
```

---

## 7. 全代码深度审计与 `a5` 路线收敛（2026-11-24 已落地）

启动 `full_quality` 长跑前对 `a4` 全链路做了系统性审计，确认除步数预算外还有 **5 项结构性瓶颈与 Bug**，已全部在 `a5` 修复并**锁定唯一默认路线 `E3_chunk_attn_C4_L8`**（`E0/E1/E2/E4` 对照类归档保留）：

1. **声码器电音的物理根因（`SpecDisc` 轴向颠倒 + 稳态元音相位漂移 + 原始 Mel 补零爆炸）**
   - 旧 `SpecDisc` 对 `torch.stft` 输出 `(B, F, T)` 未转置就送入 `Conv2d((3, 9), stride=(1, 2))`，频率轴感受野仅 **11 个 bin（129 Hz）**，连标贝女声（`F0=237 Hz`）的相邻谐波都无法同时看到；现转置为 `(B, 1, T, F)` 幂律压缩谱（73-bin 谐波感受野），并补齐 `PeriodDisc(11)`。
   - 新增帧率包裹相位谐波振荡器 `CausalHarmonicSource`（`float64` $\phi_0 \bmod 1$ 积分 + 12 阶谐波正余弦注入）与内置 `mel_mean/mel_std` 归一化，根治稳态元音 STFT 相位漂移电音与首尾补 `0.0` 能量脉冲（流式↔离线误差 `3.4e-6`）。
2. **打通「声学 → GTA 预测谱 → 声码器」闭环**：先训 `E3` 声学，自动导出与真声逐样本对齐的 GTA Mel，声码器 Stage 2 按 50% 混合真声 Mel 与 GTA Mel 对抗精调，消除开环拼接失配。
3. **完备中英音系与韵律前端（`v3`）**：区分 `i / ii / iii`、补齐 `yan->ian / iou / uei / uen / ve` 省写还原（20,901 个 CJK 汉字 `0 <unk>`）、显式建模 `zh_er_coda`、“一/不/叠字”与双音节韵律步三声变调；逐字符解析标贝儿化句保留句中逗号停顿与 `#1–#3` 韵律边界，用 `boundary_ids` 替代抢占连读辅音帧的词间 `<sp>`。
4. **声学 `F0+UV` 浊音感知建模 + 2D 共振峰结构损失 + 时长梯度隔离**：联合预测 `(f0, uv_logit)`，仅在浊音帧计算 `loss_f0` 并将清音帧基频嵌入置零；新增频率轴共振峰差分 + 时间轴瞬态差分损失；对 `dur_predictor` 输入施加 `0.1x` Stop-Gradient 并平滑软硬对齐退火。
5. **真 $O(1)$ 超长流式局部相对 RoPE + 首包 6 帧低延迟调度**：`ChunkLookaheadLayer` 缓存未旋转 K 并在 `[0 .. W+M)` 局部窗口施加相对 RoPE（`T=605` 连续流式下表容量恒定 128、误差 `1.19e-6`）；流式声码器首包 6 帧（64 ms）出声、稳态 16 帧；修复综合评分截断失真与剥离 `aligner` 后的端到端 INT8 体积/误差校验。

`a5` 之后的训练、诊断与导出命令统一见根目录 [README](../README.md#快速开始)。
