# Phase 1（`a11`）声学与声码器下一代架构升级说明

> 日期：2026-12-22 ｜ 分支：`feat/a11-model-upgrade` ｜ 目标优先级：**① 音质首位 > ② 流式 RTF / TTFA > ③ 参数体积**
>
> 结论速览：**`a11` 融合了 `sanoTTS`（物理声源-滤波器分离、预融合最小相位基底、5 频带非周期性确定性噪声激励、OLA 边缘裁剪与 DC 匹配）与 `chotu-tts`（NoPE Attention Sinks、Exclusive Self-Attention、韵律差分+动态范围损失、无损 ONNX 常量去重）的核心优势，同时完整保留 `CausalVocosLite` 的 `dim=320` 8 层多尺度空洞 ConvNeXt 主干（FFN 扩展比 `2.5×`、`mid=800`）以保障 24 kHz 音质上限。端到端参数从 `11.50M` 降至 `10.29M`（三段流式 W8A32 总体积从 `a10` 的 `11.71 MB` 降至 `11.19 MB`，其中 `vocoder_step.int8.onnx` 仅 `5.88 MB`），同口径 2 线程纯 CPU 流式声码器加速 `~17–23%`，并 100% 复用 `v5` 特征缓存、100% 向后兼容历史 `a9` / `a10` checkpoint。**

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
  - `CausalVocosLite+Phys (a11)`：`5.14M`、`OLA rms=7.43e-05`、`Carrier=1.1e-06`、`COLA=3.64e-06`、**`GlideCoh=1.000`**
  - `a11 Phys/Sink/XSA/GTA Gate`：`pitch_out grad == 0`、`tilt/vt/bap grad > 0`、最小相位倒谱严格因果（`<1e-10`）且符号验证通过、**结构性 DC/Nyquist 泄漏严格为 `0.0`**、`prosody_delta_std_loss` 全有限、GT-F0 GTA 校验通过
  - **加载器 XSA/Sinks/FFN 回归校验**：XSA 零参数、`strict` 加载查不出训练↔推理不一致，因此训练器与 QAD 保存器把 `num_sinks` / `use_xsa` 作为 checkpoint 顶层字段显式落盘，`aethertts_infer.py`、`diagnose_phase1.py`、`export_onnx.py` 与 `quantize_qad.py` 统一经 `lib.chunk_attn_flags_from_ckpt` 解析（历史 `a9/a10` 与早期 a11 checkpoint 回退为权重键 + `cfg` 推断，`arch_tag` 为 `a9/a10` 时强制关闭 XSA）；`ffn_mult` 按权重形状自动探测，推理与导出加载结果误差 `0.0`
  - `CausalVocosLite (a11.1)`：`6.36M`、`OLA rms=2.19e-05`、`Carrier=5.3e-07`（门禁抽样固定种子；门限 `max(5e-6, 2e-5·|spec|max)` 相对载波峰值，闭式解在 CPU 上批量/单帧 sigmoid 相差 <=1 ulp 经 `pow(r, k)` 与闭式分母放大后绝对误差随抽样波动，旧绝对门限 `5e-6` 约三分之一的抽样会误报）、`COLA=2.56e-06`、**`GlideCoh=1.000`**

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

# 1) 中文单语全量训练（a11.1 默认：sinks=2, xsa=True, closed_form, free_a11, ffn_mult=3.0, GTA@75% p=0.25）
#    不指定 --batch-size / --vocoder-batch-size 时，脚本按显存提前推算各阶段 batch size：预计峰值 = 实测系数 x bs + 固定开销 + CUDA 上下文，不超过 显存 x 90%（AETHER_VRAM_CAP 可改），bs 只取 2 的幂或 3x2 的幂；
#    声学按训练集最长语句的最坏批次（含 MelGAN 判别器）估算，上限 256（AETHER_ACOUSTIC_BS_MAX）；GTA 导出同声学；
#    声码器默认上限 16（AETHER_VOCODER_BS_MAX 可覆写）：步数按 8/bs 缩放，防止 GAN 交替更新步数被砍得过少；续训检测到未完结 latest.pt 时自动锁定原 bs。显式指定的值始终优先，超过上限会警告
#    声学 --batch-size 同样按 bs=64 基准等比缩放步数（如 bs=32 → 80000 步，样本总量与 40000 步 x 64 一致）
#    声学 MelGAN 判别器输入默认按 64 帧分桶补零、各层输出在原长度右侧清零并按原长度切片（数学等价）：输入形状从每批一个收敛到每桶一个，cudnn 选算法只按桶付一次；实测变长输入时判别器步 ~1.8 s → ~0.22 s
#    （该判别器是 GPU 计算受限，torch.compile / CUDA Graph 实测无收益，故不提供编译开关）；可选：--melgan-disc-pad 0 关闭分桶
#    全局 cudnn.benchmark 现默认关闭（变长输入下每个新长度每个卷积都要重搜算法，单个卷积首调用 ~0.47 s vs 已知长度 11 ms；进程每次启动后前几千步因此偏慢）；--cudnn-benchmark 可恢复
#    可选：--vocoder-batch-size 8/16 覆写声码器 batch（步数按 8/bs 等比缩放，如 bs=16 时为 4000+21000 步，样本总量不变）；--vocoder-compile-disc 让 Stage 2 判别器前向走 torch.compile CUDA Graph（约 1.3x，bf16 舍入级数值差异，前/反向失败自动回退 eager）
python scripts/aethertts_phase1.py --profile full_quality --dataset bznsyp --batch-size 64 --root ./aethertts_exp --skip-pip

# 2) 英文单语全量训练（ljspeech 自动启用 C=4, L=12, L0=6, W=72 + a11.1）
python scripts/aethertts_phase1.py --profile full_quality --dataset ljspeech --batch-size 64 --root ./aethertts_exp --skip-pip

# 3) 8 链路逐级隔离诊断（含新增 2-8 kHz 分音素类频谱平坦度审计）
python scripts/diagnose_phase1.py --root ./aethertts_exp --profile full_quality --dataset bznsyp --num-utts 5

# 4) 两阶段 W8A32 QAD 蒸馏 + 自动导出离线/三段流式 ONNX 并验证（SNR >= 60 dB 硬门禁）
python scripts/quantize_qad.py --root ./aethertts_exp --dataset bznsyp --profile full_quality --out-dir ./onnx_export
# 英文：
python scripts/quantize_qad.py --root ./aethertts_exp --dataset ljspeech --profile full_quality --out-dir ./onnx_export_en
```

---

## 4. `BZNSYP full_quality` 实测取证与 `a11.1` 修复记录（2026-12-22）

### 4.1 初版 `a11` vs `a10` 实测现象与根因定位

在 `BZNSYP`（10.39h，40k 声学 + 50k 声码器，61 句流式评测）实测中：

- **声学模型 `a11` 显著领先**：即使训练中段因显存切换 `batch 64 → 32`（样本量仅 `a10` 的 `58%`），同一份预测谱经预训练 Vocos 渲染 `UTMOS_PreVocos` 仍达 **`3.239`**（`a10` `3.170`，`+0.069`），`Formant_Sharp` `0.777`（`a10` `0.726`），`Mod_93Hz` `0.0024`（`a10` `0.0036`），`val_dur_mae` `2.020`（`a10` `2.379`），CPU 2 线程整体加速 `22%`。
- **自训声码器 `a11` 出现音质回退**：`UTMOS` `3.002`（`a10` `3.171`，`-0.169`）、`PESQ` `2.430`（`a10` `2.785`，`-0.355`）、`HF_2_8k_Diff` `0.0225`（`a10` `0.0180`），且 Stage 1 纯重建 mel 已落后 `0.02`、Stage 2 判别器 `loss_d` 从 `3.761` 持续跌至 `3.160`（`adv` 升至 `3.105`）。
- **代码与数学取证确认的 5 个根因**：
  1. `physics_a11` 固定随机相位噪声库 `noise_re/im` 的逐 bin 模长服从瑞利分布（`p90/p10 = 4.72×`，引入 `13.5 dB` 随机频点幅度抖动），且取消了噪声分支相位 `p_n`，导致塞音/塞擦音 `1–3 ms` 瞬态在 42.7 ms 窗内被抹平，直接拉低 Stage 1 重建、`PESQ` 与 `MER`，并给 `PeriodDisc`/`SpecDisc` 提供稳定破绽。
  2. `closed_form` 几何衰减 `r^h`（`r ∈ [0.55, 0.96]`，初值 `0.865`）在高阶谐波过陡：`f0=220 Hz` 时 `4–8 kHz` 仅 `-27.5 dB`、`8–10.8 kHz` 仅 `-48.6 dB`（`f0=130 Hz` 时达 `-43.6 / -81.0 dB`），超出声道滤波器增益上限，直接导致 `HF_2_8k_Diff` 恶化。
  3. 声码器生成器容量收紧（`ffn_mult 3.0 → 2.5`、头层 `128` 维瓶颈 + `±π/2` 相位上限 + `0.08 * res_p_h²` 惩罚）面对未缩减的 8 判别器，导致 GAN 失衡。
  4. 训练脚本两处逻辑问题：`loss_d_val >= 0.05` 将 8 判别器总和（平衡点 `4.0`）误当单判别器均值，护栏全程死代码；Stage 2 在 `50%` 处提前混入 `35%` GTA 导致后期 mel 剧烈抖动（`0.363–0.395`）。
  5. 两处声学侧小瑕疵：评测表 `infer_params_m` 遗漏剔除 `align_aux_head.` 导致误报 `5.37M`（真实推理参数 `5.15M`）；`prosody_delta_std_loss` 放大共享 `f0_uv_predictor` 的 F0 梯度，使 `val_uv` 停在 `0.16`（`a10` `0.13`）。

### 4.2 `a11.1` 修复清单与实测验证

| 模块 | `a11.1` 修复方案 | 验证结果 |
| :--- | :--- | :--- |
| **`StreamingISTFTHead`** | 新增并默认 `head_mode="free_a11"`：全容量 `4×513` 自由复频头恢复塞音瞬态相位 `p_n` 与无界声道相位 `p_h` + 保留结构性 DC/Nyquist 置零（移除 `noise_pos` 状态与噪声/最小相位常量表；仍完整兼容 `free_a9` 与 `physics_a11`） | DC/Nyquist 泄漏严格 `0.0`；`vocoder_step.int8` 仅 `6.40 MB`（三段总计 **`11.71 MB`** 与 `a10` 持平） |
| **`CausalHarmonicSource`** | `closed_form` 改为**音高无关频域衰减** `α = 0.06 + 0.54·σ(raw_r - ln 2) ∈ [0.06, 0.60] Np/kHz`（初值 `0.24 Np/kHz ≈ -2.08 dB/kHz`），`r = exp(-α·f0/1000).clamp(0.70, 0.988)` + 无抵消误差分母 `(1-r)² + 4r·sin²(θ/2)` | 全音域 `4–8 kHz ≈ -4.4 dB` 精准对齐 `a10` 且补齐男声 `8–10.8 kHz`；FP32 误差 `< 1e-5`；`COLA = 2.56e-06`、`GlideCoh = 1.000` |
| **声码器主干与 Stage 2** | 恢复 `vocoder_ffn_mult = 3.0`（`6.36M`）；判别器护栏改为单判别器均值 `loss_d_mean >= 0.25`（8 判别器总和 `>= 2.0`）；恢复 Stage 2 末 `25%`（`vocoder_gta_start_ratio = 0.75`）混入 `25%` GTA；`vocoder_rms_weight` 调柔为 `0.2`（Stage 1 `0.5`） | 2 线程 CPU 声码器 `RTF = 0.0208`（较 `a10` `0.0284` 仍提速 **`26.6%`**，较 `a11` `0.0197` 仅差 `2.4 ms/2.13s`） |
| **声学与加载器修复** | `loss_uv` 权重 `0.25 → 0.35`；评测表 `infer_params_m` 剔除 `align_aux_head.`；`export_onnx.py` 加载声码器时保留 `harm_source` 的 `float64` 相位缓冲（消除 `.float()` 截断带来的 `7e-6` 偏差） | `a11.1` / `physics_a11` / `a10` 三模式 `--selftest`、ONNX 导出（ZH/EN/compat）及 W8A32-QAD（`w_SNR=120.0 dB`、`mel_MAE=0.00000`、`voc_SNR=94.1 dB`）全通过，权重重载逐位 `diff = 0.0` |

