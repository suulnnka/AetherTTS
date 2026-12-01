# AetherTTS 整体架构蓝图（10M–15M 单步流式路线）

## 1. 设计原则与核心取舍

面向 **嵌入式 Linux（中低端手机 SoC 级别、纯 CPU）** 的 Siri / 小爱同学级语音助手，本架构围绕四条原则展开：

1. **单步直出（1-NFE）**：放弃扩散 / 多步 Flow Matching，沿用 **Kokoro / StyleTTS2 精简推理范式**，一次前向直接输出波形，消灭多步迭代乘数。
2. **显式韵律解耦（Duration + F0 + Energy）**：保证不吞字、不乱读、零幻觉，端侧可实时调节语速与停顿。
3. **重训练、极轻推理、单音色特化**：大语音模型判别器（WavLM SLM）、多尺度频谱判别器（MSD/MRD）与教师监督全部留在训练期；推理期彻底移除 Speaker Embedding、风格编码器与 AdaIN 多说话人分支（同 Paradee 单音色特化思路），模型容量 100% 服务于 1 个声音。
4. **全程因果 / 有限右前瞻（Finite Right Lookahead）**：从文本前端、韵律预测到声码器，所有层严格约束右前瞻窗口与左状态缓存，做到**流式输入（对接 LLM）+ 流式输出（帧级吐出 PCM）**数学等价、零拼接爆音。

---

## 2. 端到端数据流与参数/算力预算

借鉴 Kokoro-82M 与 Paradee-8M（2026）的算力剖析——**原版 Kokoro-82M 有 2/3 参数和 92% 的计算量耗在 53M 的 ISTFTNet 解码器上**——单音色特化下总参数可压到 **8M–12M**，且单卡 1 天内收敛：

```text
LLM Token 流 ("帮我查一下明天的 Weather 怎么样？")
   │
   ▼
1. 流式文本前端           词典 + 多音字消歧 / 韵律边界预测；统一中英音素表 + LangID + Boundary ID
   │  音素流 + 韵律/语种标记（右前瞻 L_txt 音素）
   ▼
2. 文本编码与韵律预测      ChunkLookaheadBackbone（5 层分块深双向前瞻，未旋转 K 缓存 + 局部相对 RoPE）
   │                      → Duration → 帧相位扩展 → frame_pre（2 帧前瞻）→ F0/UV + Energy → 6 层空洞帧解码器
   │  Mel 谱（按块流出）
   ▼
3. 因果谐波源-滤波器声码器  CausalVocosLite：Lookahead 嵌入（4 帧）→ float64 连续相位 + 48 阶线性啁啾 STFT 载波
                          → 8 层空洞因果 ConvNeXt → 谐波 + 噪声双分支复频头 → iSTFT OLA
   │  24 kHz 16-bit PCM 流
   ▼
嵌入式 Linux ALSA / 音频播放缓冲
```

### 参数量与嵌入式 CPU 算力预算表（单音色特化，24 kHz，Hop = 240 / 300 采样点）

| 模块 | 参数预算 | INT8 / 混合精度体积 | FLOPs 占比（估算） | 精度策略 |
| :--- | :--- | :--- | :--- | :--- |
| 流式多音字 + 韵律前端 | ~1.5M | ~1.6 MB | < 2% | INT8 |
| 文本编码 + 韵律/时长/F0 预测 | ~4.0M – 5.0M | ~4.5 – 5.5 MB | ~15% | INT8 / FP16 |
| 因果 iSTFTNet / Vocos-Lite 解码器 | ~3.0M – 4.5M | ~4.5 – 6.5 MB | ~83% | 主体 INT8/FP16，**输出层与 iSTFT 保持 FP16/FP32** |
| **端到端总计（单音色）** | **~8.5M – 11.0M** | **~10.5 – 13.5 MB** | **100%** | 嵌入式 RAM 峰值 < 50–80 MB |

实测（`a10`）：声学 `5.15M` + 声码器 `6.35M` = **`11.50M`**。

> **关键经验（来自 Paradee-8M 消融结论）**
> - 解码器通道数从 Kokoro 的 `1024 / 512` 裁到 `256 / 128`（~3.9M 参数）后，每秒音频计算量可压到 **~3.4 GFLOPs/s**（较原版 Kokoro 降 15×），双核 Cortex-A76 可跑到 **RTF 0.04–0.08**。
> - ~10M 小模型几乎没有冗余通道，**权重 INT8 基本无损**，但不可强压到 INT4（底噪与机械感显著恶化）。

### 定型实现（`a5→a10`）

| 模块 | 定型实现 |
| :--- | :--- |
| **文本主干** | `ChunkLookaheadBackbone`（`C=4, L=8, W=48`；英文 `L=14, W=72`）：全部 5 层在 `[C+L]` 内深双向交互，每层只提交前 `C` 步、丢弃前瞻 KV，杜绝跨层前瞻膨胀；KV Cache 存**未旋转 K** 并在固定 `[0 .. W+M)` 局部窗口施加相对 RoPE；训练期 `unfold + SDPA` 层主序全并行，全链路 `dropout=0.1`。详见 [`02_streaming_lookahead_survey.md`](02_streaming_lookahead_survey.md)。 |
| **韵律预测与帧解码** | 2 帧 `frame_pre` 前移至 `f0_uv` / `energy` 预测头之前；预测头为多尺度空洞因果深度可分离残差块（RF 33 帧 + 2 帧前瞻）；`frame_decoder` 为 6 层空洞因果 ConvNeXt（`d=(1,2,4,1,2,4)`，RF 60 帧）+ 中层深监督 + 1–12 kHz 频带加权曲率结构损失；`a10` 新增仅训练期挂载的双尺度 2D `MelPatchDiscriminator`（+ Feature Matching）与后程 Dropout 退火，推理端仍为 `5.15M`、零额外延迟。 |
| **声码器** | `CausalVocosLite`（`6.35M`）：`dim=320`、`lookahead=4` 帧（覆盖完整 1024 点 iSTFT 右半窗）、8 层多尺度空洞因果 ConvNeXt（RF 102 帧）；2 层空洞基频头 + `float64` 梯形相位积分 + **因果线性啁啾二次相位 + 48 阶 500 Hz 奈奎斯特滚降切比雪夫载波**（覆盖至 `10.8 kHz`，四声陡降 OLA 一致性 `0.67 → 0.999`）+ 滤波相位 `p_h` 平滑与浊音 `0–1.5 kHz` 噪声入侵抑制正则；配套 `v5` 真清浊音特征缓存。 |
| **流式调度与 INT8** | 首包 `8` 帧（85 ms）在首个文本块内出声，稳态切回 `16` 帧（171 ms）；ONNX 导出默认 W8A32（Weight-Only 对称逐通道 INT8 + FP32 算术，可经 QAD 蒸馏），敏感微层与声码器高离群 Post-GELU `pw2` 保持 FP32。详见 [`07_phase1_a9_forensics_and_a10_upgrade.md`](07_phase1_a9_forensics_and_a10_upgrade.md)。 |

---

## 3. 中英双语与混读统一音系设计（`v3` 音系完备版）

为了避免“中文切英文时口音割裂、儿化句丢停顿或词间 `<sp>` 抢占辅音帧”，中英文进入**同一套共享 Embedding 空间**，附加 **Language ID Embedding**（`PUNC/SPEC=0, ZH=1, EN=2`）与 **Boundary ID Embedding**（`0`: 音节/词内，`1`: 词内音节首，`2`: 词/韵律词 `#1-#3`/语种切换首）：

1. **中文音素集合**
   - 严格区分齐齿呼 `i`、舌尖前元音 `ii`（`zi/ci/si`）与舌尖后元音 `iii`（`zhi/chi/shi/ri`），完整还原 `y/w` 零声母与 `ian/iou/uei/uen/ve` 省写韵母，覆盖全部 **20,901 个 CJK 汉字零 `<unk>`**。
   - 显式建模儿化韵尾 `zh_er_coda`、“一 / 不 / 叠字”变调与双音节韵律步三声变调；逐字符对齐标贝儿化句标点与 `#1–#3` 韵律边界。
2. **英文音素集合**
   - **CMUdict ARPAbet（带 0/1/2 重音标记，共 69 音素）**，未登录词由 `g2p_en` + 字母级回退兜底。
   - **中英连读零伪停顿**：移除强制占帧（`dur >= 1`）的词间 `<sp>` 静音符，改由首音素 `boundary_id = 2` 表征词界与语种切换，避免连读短辅音被吞帧。
3. **总词表**：**293 个 Token**，收敛极快。

---

## 4. 解码器路线对比：Causal iSTFTNet vs Causal Vocos-Lite

两者共同点是**以 iSTFT 替代昂贵的高倍率时域转置卷积**：

| 对比维度 | 瘦身 Causal Source-Filter iSTFTNet（Kokoro/Paradee 系） | Causal Vocos-Lite（ConvNeXt + iSTFT） |
| :--- | :--- | :--- |
| **物理先验** | 显式正弦谐波激励（Hn-NSF）+ 轻度上采样（5×/6×）+ iSTFT | 无显式谐波源，全程帧率因果 ConvNeXt 直接预测复数谱 + iSTFT |
| **F0 跟随度** | **极高**，中文四声和轻重音曲线贴合预测 F0，小参数不易发虚 | 依赖网络隐式合成谐波，极小参数下偶有相位模糊 |
| **ARM CPU 速度** | 很快（需把上采样后通道压到 64–128） | **极快**（全程低帧率 1D 深度可分离卷积，最适配 NEON） |
| **小模型隐患** | 纯频谱训练易在 2–8 kHz 出现“嗡嗡声”（需调高对抗权重 + 相位锁定） | 高频气声需靠多尺度 STFT + MPD/MRD 对抗拉起 |

定型方案取两者之长：Vocos-Lite 骨架 + 显式连续相位谐波源（见 §2）。

---

## 5. 训练策略与损失函数（单卡 1 天内收敛）

采用**单音色 20–25 小时直接训练 + 分阶段引入对抗损失**（不做数百小时多说话人预训练，避免训练时长失控与容量稀释）：

1. **Stage 1：声学对齐与频谱重建热身（~50k–80k steps，约 3–6 小时）**
   - 用 MFA 强制对齐时长 + RMVPE/Harvest 基频 + 对数能量，以 L1/Huber + 多分辨率 STFT 损失稳定收敛文本编码器、Duration/F0/Energy 预测器与解码器。
2. **Stage 2：对抗精调（~50k–100k steps，约 6–12 小时）**
   - 引入 **MPD + MRD + 冻结的 WavLM-Base SLM 对抗判别器**（借鉴 StyleTTS2）。
   - **关键超参**：梅尔/频谱 L1 权重从 `45` 降至 `3–10`，避免频谱损失压死对抗梯度导致电子味/嗡嗡声。
3. **可选加速**：若有限右前瞻下韵律弱于全句模型，可先训 ~30M 非流式全双向教师再做白盒蒸馏（见 [`03_teacher_distillation_pipeline.md`](03_teacher_distillation_pipeline.md)）；质量验收门禁见 [`04_evaluation_protocol.md`](04_evaluation_protocol.md)。

---

## 6. 端到端首包延迟预算（嵌入式 Linux 纯 CPU 目标）

假设 LLM 首包吐出速度约 20–30 token/s，TTS 配置为 `右前瞻 L = 3 字`、`音频输出块 C = 160 ms`：

| 阶段 | 估算耗时 | 说明 |
| :--- | :--- | :--- |
| 流式前端（TN + 多音字 + 韵律） | `< 5 ms` | 轻量词典 + INT8 小模型 |
| 流式文本编码 + Duration/F0 首块 | `15 – 35 ms` | 仅计算增量新音素，复用左状态 |
| 因果声码器首块（160 ms 音频） | `20 – 45 ms` | 双核 Cortex-A76，约 3.5 GFLOPs/s |
| ALSA 低延迟环形缓冲写入 | `20 – 40 ms` | 2–3 个 period 缓冲 |
| **TTS 自身首包延迟（TTFA）** | **`60 – 125 ms`** | 不含 LLM 吐出前 `C_init + L` 字的等待 |
