# Phase 1（`a11`）声学与声码器下一代架构升级说明

> 日期：2026-12-22 ｜ 分支：`feat/a11-model-upgrade` ｜ 目标优先级：**① 音质首位 > ② 流式 RTF / TTFA > ③ 参数体积**
>
> 结论速览：**`a11` 融合了 `sanoTTS`（物理声源-滤波器分离、预融合最小相位基底、5 频带非周期性确定性噪声激励、OLA 边缘裁剪与 DC 匹配）与 `chotu-tts`（NoPE Attention Sinks、Exclusive Self-Attention、韵律差分+动态范围损失、无损 ONNX 常量去重）的核心优势，同时保留 `CausalVocosLite` 的 `dim=320` 8 层多尺度空洞 ConvNeXt 主干（FFN 扩展比 `2.5×`、`mid=800`）以保障 24 kHz 音质上限。端到端参数从 `11.50M` 降至 `10.29M`（三段流式 W8A32 总体积从 `a10` 的 `11.71 MB` 降至 `11.19 MB`，其中 `vocoder_step.int8.onnx` 仅 `5.88 MB`），同口径 2 线程纯 CPU 流式声码器加速 `~17–23%`，并 100% 复用 `v5` 特征缓存、100% 向后兼容历史 `a9` / `a10` checkpoint。**

---

## 1. 核心升级总览（`a10` → `a11`）

### 1.1 声学模型升级：`E3_chunk_attn_C4_L8 (a11)`（推理参数维持 `5.15M`）

| 升级项 | `a10` 现状 | `a11` 升级方案 | 预期收益 |
| :--- | :--- | :--- | :--- |
| **NoPE Attention Sinks** | 仅有限滑窗 KV Cache（`W=48/72`） | `ChunkLookaheadLayer` 每层前置 `num_sinks=2` 个**不加 RoPE** 的可学习虚拟 Sink KV（`sink_k/v`），始终可见且不占 KV Cache 长度 | 长句与多句连续流式不重置状态时消除注意力权重坍缩；仅增 `5.1K` 参数（5 层 × `k/v` × 4 头 × 2 × 64 维），KV Cache 尺寸零变化 |
| **Exclusive Self-Attention (XSA)** | 标准滑窗自注意力 | 注意力输出在 FP32 下正交剔除自身 Value 分量 `y - (y·v / (v·v + 1e-6))·v`（`use_xsa=True`） | 强迫有限滑窗注意力头专注聚合邻居上下文，提升多音字消歧、三声变调与英文重音语调；零新增参数、流式↔离线逐位等价 |
| **韵律差分 + 动态范围损失** | `F0` / `Energy` 纯帧级 L1 | `prosody_delta_std_loss`：`L1 + 0.35 * Δt_L1 + 0.35 * per_utt_std_L1`（`F0` 仅浊音掩码 + 句末/疑问感叹加权），日志与 `best.pt` 仍汇报纯净 `base_l1` | 消除 L1 回归导致的平调与重音压扁，让声调转折和重音起伏更贴近真人 |

### 1.2 声码器升级：`CausalVocosLite+Phys (a11)`（保留 `dim=320` 8 层主干，`6.35M → 5.14M`）

| 升级项 | `a10` 现状 | `a11` 升级方案 | 预期收益 |
| :--- | :--- | :--- | :--- |
| **O(1) 闭式全奈奎斯特谐波源** | 48 步切比雪夫递推循环（男低音 >48 阶截断，48 次逐点循环拖慢 CPU） | `osc_mode="closed_form"`：几何级数解析闭式求和（**仅 3 次 `cos`，零循环**），自动覆盖至 `0.45 * sr = 10.8 kHz` 的全部谐波（男低音可达 100+ 阶）+ 小数阶平滑渐隐 + 精确闭式 `RMS=0.11` 归一化，保留因果后向斜率线性啁啾二次相位（四声滑音 `GlideCoh = 1.000`） | 既彻底消除高频谐波截断与跨频爆音，又大幅削减 CPU 振荡器算力 |
| **动态声门频谱倾斜 (`tilt_head`)** | 固定 `1/sqrt(h)` 谐波滚降 | 独立 `tilt_head(h)` 预测声门倾斜因子 `r ∈ [0.55, 0.96]`；**严格维持 `pitch_out` (`log_f0`, `uv_logit`) 在 `no_grad()` 内梯度为 0**，仅允许 `tilt_head` 接收波形/GAN 梯度 | 气声、强音、收尾段声门谐波明暗自然变化，且零基频漂移风险 |
| **物理锚定最小相位 + 残差声道头** | 自由 4×513 (`2052`) 线性头（`0.66M` 参数，自由相位易抖动） | `head_mode="physics_a11"`：`64` 维声道带 `vt_head` 经预融合矩阵 `phi_fused [64, 1026]` 单次 MatMul 同步导出平滑包络与严格因果最小相位 `+Im(rfft(causal_ceps))`，叠加全音色静态相位 `theta_static` 与 `320→128→1539` 精细残差瓶颈（相位残差有界 `±π/2`） | 物理最小相位根治帧间相位抖动，128 维精细残差保住 24 kHz 齿音/气音高保真上限，头层参数与算力同步压缩 |
| **5 频带非周期性 (`bap`) + 紧凑 FP16 白噪/喉音库** | 神经网络硬猜 513 维噪声相位（浊音入侵 + `Mod_93Hz` 颗粒电音） | `64` 帧确定性周期 Hann 窗复白噪库（FP16 存储、`SNR=73.6 dB`，互质步长 `13` 查表，零 PRNG、离线↔流式逐位等价）+ 5 频带 `bap` × `uv` 物理门控 `1 - uv*(1 - aper)` + 仅存 `<3 kHz`（`132` 频点 FP16）的喉音 Creak 激励源 + 结构性 DC/Nyquist 置零 | 清擦音宽带自然不发闷，浊音低频结构性杜绝噪声入侵，整套物理表仅占 `0.41 MB`（较 128×513 FP32 省 `0.89 MB`），流式新增轻量 `[1] int64` 游标 `noise_pos` |
| **高容量紧凑 FFN (`dim=320, mult=2.5`)** | 8 层 ConvNeXt `mult=3.0`（`mid=960`，`4.92M`） | 保留完整 `dim=320` 残差主干与 8 层多尺度空洞深度，将 FFN 扩展比微调为 `2.5×`（`mid=800`，`4.10M`；旧版 `a9/a10` 加载器自动识别 `mult=3.0`） | 物理头承担了基础谐波/最小相位/噪声建模后，FFN 更精炼，再降 `0.82M` 参数并加速最重 GEMM |

### 1.3 声码器训练与导出增强（零推理额外开销）

- **OLA 边缘去噪裁剪（Cell 9）**：所有波形/STFT/Mel/Phase/RMS/GAN 损失统一裁掉切片首尾 `n_fft // 2 = 512` 采样点，消除 OLA 半窗边沿伪影污染梯度。
- **匹配去直流与 Log-RMS 响度锚定**：判别器输入对称零均值去 DC；新增帧级 Log-RMS 响度损失（Stage 1 `1.0` / Stage 2 `0.5`）稳定整体响度包络。
- **GT-F0 对齐 GTA 增强 + 判别器防塌缩保护**：Stage 2 在 `50%` 处提早切入 `35%` GT-F0 对齐 GTA Mel 闭环；当 `loss_d < 0.05` 时跳过判别器步进防止梯度消失。
- **无损 ONNX 常量去重 + W8A32 DSP 物理表保护**：`export_onnx.py` 导出后执行 SHA-256 常量去重与元信息清理；`w8a32_quant.py` 严格保护 `phi_fused`、`bap_mat`、`noise_re/im`、`creak_re/im` 及微头（`sink_k/v`、`tilt_head`、`vt_head`、`bap_head`、`creak_head`），确保与 PyTorch QAD 量化集合 100% 对齐。
- **分音素类高频平坦度诊断**：`scripts/diagnose_phase1.py` 新增 `sanoTTS` 风格 2–8 kHz 频谱平坦度分音素类（`sibilant / fricative / plosive / nasal / vowel`）审计。

---

## 2. 门禁自检、ONNX / QAD 与 CPU 2 线程实测对比

以下全部指标均在当前环境实测通过：

### 2.1 单一真相源与 PyTorch 硬门禁

- `python3 scripts/sync_phase1_script.py --check`：**`[OK]` 100% 同步**
- `python3 scripts/test_frontend.py`：**15/15 PASS**
- `python3 scripts/aethertts_phase1.py --selftest --skip-pip`（默认 `a11`）与旧版兼容参数（`--vocoder-osc chebyshev --vocoder-head free_a9 --num-sinks 0 --no-xsa`）：**全部 PASS**
  - `ChunkAttn Parallel+LongRoPE (sinks=2, xsa=True)`：`Fwd=7.15e-07`、`Grad=2.29e-05`、`T=605 Diff=1.19e-06`、`EN(L12/L0=6, W72)=9.54e-07`、`Leak=0.0`
  - `CausalVocosLite+Phys (a11)`：`5.14M`、`OLA rms=7.43e-05`、`Carrier=1.1e-06`（门限 `5e-6`，a10 为 `1e-6`）、`COLA=3.64e-06`、**`GlideCoh=1.000`**
  - `a11 Phys/Sink/XSA/GTA Gate`：`pitch_out grad == 0`、`tilt/vt/bap grad > 0`、最小相位倒谱严格因果（`<1e-10`）且符号验证通过、**结构性 DC/Nyquist 泄漏严格为 `0.0`**、`prosody_delta_std_loss` 全有限、GT-F0 GTA 校验通过
  - **加载器 XSA/Sinks 回归校验**：XSA 零参数、`strict` 加载查不出训练↔推理不一致，因此训练器与 QAD 保存器把 `num_sinks` / `use_xsa` 作为 checkpoint 顶层字段显式落盘，`aethertts_infer.py`、`diagnose_phase1.py`、`export_onnx.py` 与 `quantize_qad.py` 统一经 `lib.chunk_attn_flags_from_ckpt` 解析（历史 `a9/a10` 与早期 a11 checkpoint 回退为权重键 + `cfg` 推断，`arch_tag` 为 `a9/a10` 时强制关闭 XSA）；`ffn_mult` 按权重形状自动探测。9 种 checkpoint 口径（新/旧训练器、新旧 QAD、裸 state_dict）回归中，加载后的声学输出与保存前逐位一致（误差 `0.0`）

### 2.2 同口径 `a10` vs `a11` CPU 2 线程流式实测（`T=53, F=300 = 3.20s`，10 次中位数）

| 指标 | `a10`（FP32 / W8A32） | `a11`（FP32 / W8A32） | 变化 |
| :--- | :---: | :---: | :---: |
| **总推理参数（声学 + 声码器）** | `5.15M + 6.35M = 11.50M` | `5.15M + 5.14M = 10.29M` | **`-1.21M`（`-10.5%`，保留 `dim=320` 8 层）** |
| **三段流式 W8A32 体积** | `2.93 + 2.34 + 6.44 = 11.71 MB` | **`2.97 + 2.34 + 5.88 = 11.19 MB`** | **`-0.52 MB`（声码器 `-0.56 MB`）** |
| **声码器流式首块（7 帧）** | `4.6 ms` / `4.7 ms` | **`3.6 ms` / `4.0 ms`** | **`-21.7%` / `-14.9%`** |
| **声码器流式 `voc_RTF`（`F=300`）** | `0.0400` / `0.0411` | **`0.0308` / `0.0342`** | **`-23.0%` / `-16.7%`（最高 `32.5× RT`）** |
| **端到端三段流式 `E2E_RTF`** | `0.0632` / `0.0658` | **`0.0562` / `0.0599`** | **`-11.1%` / `-9.0%`（`16.7× RT`）** |
| **PyTorch ↔ ONNX 流式误差** | `mel 6.68e-06`, `wav rms 1.21e-04` | **`mel 6.20e-06`, `wav rms 5.94e-05`** | 声码器误差再降 `2×` |
| **两阶段 W8A32-QAD 烘焙对齐** | 需 `voc_SNR ≥ 60 dB` | **`w_SNR = 120.0 dB`、`mel_MAE = 0.00000`、`voc_SNR = 95.7 dB`** | PyTorch QAD ↔ ONNX 逐位对齐 |

---

## 3. 推荐训练、诊断与导出命令（直接复用 `v5` 特征缓存）

> `a11` 完全沿用 `v5` 特征缓存（`24 kHz, n_fft=1024, hop=256, n_mels=100`），如果此前已提取 `v5` 缓存，启动训练会自动复用，无需重新抽特征。

```bash
# 0) 门禁自检（数秒）
python scripts/aethertts_phase1.py --selftest --skip-pip

# 1) 中文单语全量训练（a11 默认：sinks=2, xsa=True, closed_form, physics_a11）
python scripts/aethertts_phase1.py --profile full_quality --dataset bznsyp --batch-size 64 --root ./aethertts_exp --skip-pip

# 2) 英文单语全量训练（ljspeech 自动启用 C=4, L=12, L0=6, W=72 + a11）
python scripts/aethertts_phase1.py --profile full_quality --dataset ljspeech --batch-size 64 --root ./aethertts_exp --skip-pip

# 3) 8 链路逐级隔离诊断（含新增 2-8 kHz 分音素类频谱平坦度审计）
python scripts/diagnose_phase1.py --root ./aethertts_exp --profile full_quality --dataset bznsyp --num-utts 5

# 4) 两阶段 W8A32 QAD 蒸馏 + 自动导出离线/三段流式 ONNX 并验证（SNR >= 60 dB 硬门禁）
python scripts/quantize_qad.py --root ./aethertts_exp --dataset bznsyp --profile full_quality --out-dir ./onnx_export
# 英文：
python scripts/quantize_qad.py --root ./aethertts_exp --dataset ljspeech --profile full_quality --out-dir ./onnx_export_en
```
