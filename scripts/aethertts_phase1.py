#!/usr/bin/env python3
"""
AetherTTS Phase 1 (a11.2) — 独立 Python 训练、门禁自检与评测 CLI（单一真相源）。

核心模型、DSP 与音系前端统一从 scripts/aethertts_lib.py 导入，零重复定义；
Colab 薄启动入口见 notebooks/AetherTTS_Colab_Phase1_Experiment.ipynb。

默认聚焦唯一主力路线 ChunkLookaheadBackbone（中文默认 C=4, L=8, W=48；英文 ljspeech 默认 C=4, L=12, L0=6, W=72 +
局部窗口相对 RoPE + 2 NoPE Attention Sinks + Exclusive Self-Attention (XSA) + delta_std 韵律动态损失 +
对称解耦防右漂单调对齐 + v5 真清浊音特征 + 训练期 2D MelPatchDiscriminator 锐化 +
音高无关闭式全奈奎斯特啁啾谐波源 & 全容量自由复频去直流头 CausalVocosLite + GT-F0 对齐 GTA 末段微调），
同时保留 E0/E1/E2/E4 代码供归档对照（可通过 --models 显式指定）。

用法：
    python scripts/aethertts_phase1.py --profile full_quality --dataset bznsyp --root ./aethertts_exp
    python scripts/aethertts_phase1.py --profile full_quality --dataset ljspeech --root ./aethertts_exp
    python scripts/aethertts_phase1.py --selftest          # 验证前端/v5清浊音 + 防坍缩对齐 + Sinks/XSA长流式 + 闭式谐波COLA + DC/Nyquist门禁 + autocast 门禁
    python scripts/aethertts_phase1.py --profile-steps 20  # 打印单步训练耗时分解后退出
"""
import argparse

_AP = argparse.ArgumentParser(description="AetherTTS Phase 1 (a11.1) standalone runner (synced from notebook).")
_AP.add_argument("--root", default="./aethertts_exp", help="Local directory for datasets, checkpoints, samples, reports.")
_AP.add_argument("--profile", default="standard_phase1", choices=["quick_smoke", "standard_phase1", "full_quality"])
_AP.add_argument("--dataset", default="bznsyp", choices=["bznsyp", "ljspeech", "custom_bilingual"])
_AP.add_argument("--vocoder", default="both", choices=["both", "pretrained_vocos", "causal_vocos_lite"])
_AP.add_argument("--models", default="", help="Optional comma-separated model override (default: active E3_chunk_attn route).")
_AP.add_argument("--lookahead", "--text-lookahead", dest="lookahead", type=int, default=None, help="文本/声学主干右前瞻音素数 L（中文 bznsyp 默认 8，英文 ljspeech 默认 12）.")
_AP.add_argument("--first-lookahead", type=int, default=None, help="Chunk 0 渐进首块右前瞻音素数 L0（英文 L>=10 时默认 6，首字等待砍半；其余默认等于 L）.")
_AP.add_argument("--swa-window", type=int, default=None, help="文本主干左历史 KV 窗口 W（中文 bznsyp 默认 48，英文 ljspeech 默认 72）.")
_AP.add_argument("--chunk-size", type=int, default=None, help="分块提交音素数 C（默认 4）.")
_AP.add_argument("--num-sinks", type=int, default=None, help="a11 ChunkLookaheadLayer NoPE Attention Sinks 数量（默认 2；0 关闭）.")
_AP.add_argument("--no-xsa", action="store_true", help="关闭 a11 Exclusive Self-Attention (XSA) 正交投影.")
_AP.add_argument("--frame-lookahead", type=int, default=None, help="声学 frame_pre 共享帧级右前瞻帧数（默认 2 帧；0 表示关闭）.")
_AP.add_argument("--vocoder-lookahead", type=int, default=None, help="CausalVocosLite 集中式右前瞻帧数（默认 4 帧，覆盖完整 1024 点 iSTFT 右半窗）.")
_AP.add_argument("--vocoder-dim", type=int, default=None, help="CausalVocosLite 通道宽度（默认 320）.")
_AP.add_argument("--vocoder-ffn-mult", type=float, default=None, help="CausalVocosLite ConvNeXt FFN 扩展比（a11.1 默认 3.0；可选 2.5 进一步压缩体积）.")
_AP.add_argument("--vocoder-harmonics", type=int, default=None, help="仅 legacy chebyshev 模式使用的谐波阶数（a11 closed_form 自动覆盖至 0.45*sr）.")
_AP.add_argument("--vocoder-osc", default=None, choices=["closed_form", "chebyshev"], help="CausalHarmonicSource 振荡模式（a11.1 默认 closed_form）.")
_AP.add_argument("--vocoder-head", default=None, choices=["free_a11", "free_a9", "physics_a11"], help="StreamingISTFTHead 模式（a11.1 默认 free_a11）.")
_AP.add_argument("--vocoder-rms-weight", type=float, default=None, help="a11.1 声码器 Stage 2 Log-RMS 响度锚定权重（默认 0.2）.")
_AP.add_argument("--vocoder-batch-size", type=int, default=None, help="可选覆写声码器训练 batch_size（不指定时按显存推算：预计峰值不超过显存 90%%，默认上限 16 以保证 GAN 更新步数）；训练步数按 8/bs 等比缩放，样本总量与 bs=8 基准一致.")
_AP.add_argument("--vocoder-s1-batch-size", type=int, default=None, help="可选覆写声码器 Stage 1（纯重建无判别器）batch_size（默认 0 自动：显存 >=6GB 时取 32，否则跟随 voc_bs）。步数按 8/s1_bs 等比缩放，零 GAN 更新损失、吞吐最高约 3.5x.")
_AP.add_argument("--vocoder-compile-disc", action="store_true", help="（兼容保留，现已默认开启）声码器 Stage 2 判别器前向启用 torch.compile(reduce-overhead / CUDA Graph)，编译/调用失败自动回退 eager.")
_AP.add_argument("--melgan-disc-pad", type=int, default=None, help="MelGAN 判别器输入时间轴补零到的帧数倍数（默认 64；0 关闭）。各层输出在原长度右侧清零后按原长度切片，数学上等价；作用是把输入形状从每批一个收敛到每桶一个，cudnn 选算法只按桶付一次.")
_AP.add_argument("--melgan-disc-ch", default=None, help="MelGAN 判别器 4 层卷积通道数（逗号分隔，默认 16,32,64,64；旧版为 32,64,128,128）。推理零开销，缩小宽度可把判别器耗时砍半.")
_AP.add_argument("--melgan-g-every", type=int, default=None, help="MelGAN 生成器侧对抗+FM 损失每隔多少步执行一次（默认 0 跟随 --disc-update-every / AETHER_DISC_UPDATE_EVERY，通常为 2；设为 1 恢复每步执行）。按步距等比缩放损失权重以保持期望梯度一致.")
_AP.add_argument("--cudnn-benchmark", action="store_true", help="开启 cudnn.benchmark 自动选算法（默认关闭）。声学训练输入长度逐批变化，开启后每个新长度、每个卷积都要重搜一次（实测单个卷积首调用约为已知长度的 40 倍，进程每次启动后前几千步因此明显偏慢）；MelGAN 判别器因输入已分桶补零，始终单独开启.")
_AP.add_argument("--dropout", type=float, default=None, help="声学模型 Dropout 比例（默认 0.1，后程对 frame_decoder 退火至 0）.")
_AP.add_argument("--mel-gan-adv", type=float, default=None, help="声学训练期 2D MelPatchDiscriminator LSGAN 权重（a10/a11 默认 0.05；0 关闭）.")
_AP.add_argument("--mel-gan-fm", type=float, default=None, help="声学训练期 2D MelPatchDiscriminator Feature Matching 权重（a10/a11 默认 0.50）.")
_AP.add_argument("--batch-size", type=int, default=None, help="可选覆写声学训练 batch_size（如 RTX 4090 覆写为 64；不指定时按显存推算，预计峰值含 MelGAN 阶段不超过显存 90%%，上限 256；bs 只取 2 的幂或 3x2 的幂）；训练步数按 steps_ref_batch/bs 等比缩放（full_quality 基准 bs=64），样本总量不变.")
_AP.add_argument("--gta-prob", type=float, default=None, help="声码器 Stage 2 末段混入 GT-F0 对齐 GTA 预测 Mel 的概率（a11.1 默认 0.25；0 表示关闭）.")
_AP.add_argument("--gta-start-ratio", type=float, default=None, help="声码器 Stage 2 开始混入 GTA 的进度比例（a11.1 默认 0.75，即末 25%% 低 LR 精调）.")
_AP.add_argument("--init-from", default="", help="声学模型热启/微调权重路径（无 latest.pt 时生效，strict=False 载入，适合迭代微调避免从头训练）.")
_AP.add_argument("--vocoder-init-from", default="", help="声码器热启/微调权重路径（无 latest.pt 时生效，默认自动跳过 Stage 1 并使用低 LR 5e-5 微调）.")
_AP.add_argument("--skip-align-warmup", action="store_true", help="配合 --init-from 跳过前 30%% 软对齐热身，直接进入硬对齐加速微调收敛.")
_AP.add_argument("--acoustic-steps", type=int, default=None, help="覆写声学基准训练步数（对应 steps_ref_batch，例如 28000 或热启微调 12000）.")
_AP.add_argument("--vocoder-stage1-steps", type=int, default=None, help="覆写声码器 Stage 1 基准步数（对应 bs=8；0 表示跳过 Stage 1）.")
_AP.add_argument("--vocoder-stage2-steps", type=int, default=None, help="覆写声码器 Stage 2 基准步数（对应 bs=8；热启微调可设为 6000-10000）.")
_AP.add_argument("--acoustic-lr", type=float, default=None, help="覆写声学学习率（默认 4e-4；热启微调建议 1e-4-2e-4）.")
_AP.add_argument("--vocoder-lr", type=float, default=None, help="覆写声码器学习率（默认 2e-4；--vocoder-init-from 未指定时自动降为 5e-5）.")
_AP.add_argument("--no-dynamic-batch", action="store_true", help="关闭声学动态帧数预算组批（回退为固定 batch_size，续训旧固定 batch 断点时自动关闭）.")
_AP.add_argument("--no-acoustic-compile", action="store_true", help="关闭声学 frame_decoder 的 torch.compile(dynamic=True) 加速.")
_AP.add_argument("--backup-steps", type=int, default=1000)
_AP.add_argument("--backup-minutes", type=float, default=8.0)
_AP.add_argument("--skip-pip", action="store_true")
_AP.add_argument("--selftest", action="store_true", help="Run frontend/v5-uv/aligner/sinks-xsa/closed-form-vocoder/dc-nyquist/mel-disc gates, then exit.")
_AP.add_argument("--profile-steps", type=int, default=0, help="If >0, time N training steps component-wise, print breakdown, then exit.")
_ARGS = _AP.parse_args()

import os as _os
from pathlib import Path as _Path
_os.environ["AETHER_ENV_MODE"] = "local"
_os.environ["AETHER_ROOT"] = str(_Path(_ARGS.root).expanduser().resolve())
_os.environ["AETHER_PROFILE"] = _ARGS.profile
_os.environ["AETHER_DATASET"] = _ARGS.dataset
_os.environ["AETHER_VOCODER"] = _ARGS.vocoder
_os.environ["AETHER_BACKUP_STEPS"] = str(_ARGS.backup_steps)
_os.environ["AETHER_BACKUP_MINUTES"] = str(_ARGS.backup_minutes)
if _ARGS.models:
    _os.environ["AETHER_MODELS"] = _ARGS.models
if _ARGS.lookahead is not None:
    _os.environ["AETHER_LOOKAHEAD"] = str(_ARGS.lookahead)
if _ARGS.first_lookahead is not None:
    _os.environ["AETHER_FIRST_LOOKAHEAD"] = str(_ARGS.first_lookahead)
if _ARGS.swa_window is not None:
    _os.environ["AETHER_SWA_WINDOW"] = str(_ARGS.swa_window)
if _ARGS.chunk_size is not None:
    _os.environ["AETHER_CHUNK_SIZE"] = str(_ARGS.chunk_size)
if _ARGS.num_sinks is not None:
    _os.environ["AETHER_NUM_SINKS"] = str(_ARGS.num_sinks)
if _ARGS.no_xsa:
    _os.environ["AETHER_USE_XSA"] = "0"
if _ARGS.frame_lookahead is not None:
    _os.environ["AETHER_FRAME_LOOKAHEAD"] = str(_ARGS.frame_lookahead)
if _ARGS.vocoder_lookahead is not None:
    _os.environ["AETHER_VOCODER_LOOKAHEAD"] = str(_ARGS.vocoder_lookahead)
if _ARGS.vocoder_dim is not None:
    _os.environ["AETHER_VOCODER_DIM"] = str(_ARGS.vocoder_dim)
if _ARGS.vocoder_ffn_mult is not None:
    _os.environ["AETHER_VOCODER_FFN_MULT"] = str(_ARGS.vocoder_ffn_mult)
if _ARGS.vocoder_harmonics is not None:
    _os.environ["AETHER_VOCODER_HARMONICS"] = str(_ARGS.vocoder_harmonics)
if _ARGS.vocoder_osc is not None:
    _os.environ["AETHER_VOCODER_OSC"] = str(_ARGS.vocoder_osc)
if _ARGS.vocoder_head is not None:
    _os.environ["AETHER_VOCODER_HEAD"] = str(_ARGS.vocoder_head)
if _ARGS.vocoder_rms_weight is not None:
    _os.environ["AETHER_VOCODER_RMS_W"] = str(_ARGS.vocoder_rms_weight)
if _ARGS.vocoder_batch_size is not None:
    _os.environ["AETHER_VOCODER_BATCH"] = str(_ARGS.vocoder_batch_size)
if _ARGS.vocoder_s1_batch_size is not None:
    _os.environ["AETHER_VOCODER_S1_BS"] = str(_ARGS.vocoder_s1_batch_size)
if _ARGS.vocoder_compile_disc:
    _os.environ["AETHER_VOCODER_COMPILE_DISC"] = "1"
if _ARGS.melgan_disc_pad is not None:
    _os.environ["AETHER_MELGAN_DISC_PAD"] = str(_ARGS.melgan_disc_pad)
if _ARGS.melgan_disc_ch is not None:
    _os.environ["AETHER_MELGAN_DISC_CH"] = str(_ARGS.melgan_disc_ch)
if _ARGS.melgan_g_every is not None:
    _os.environ["AETHER_MELGAN_G_EVERY"] = str(_ARGS.melgan_g_every)
if _ARGS.cudnn_benchmark:
    _os.environ["AETHER_CUDNN_BENCHMARK"] = "1"
if _ARGS.dropout is not None:
    _os.environ["AETHER_DROPOUT"] = str(_ARGS.dropout)
if _ARGS.mel_gan_adv is not None:
    _os.environ["AETHER_MEL_GAN_ADV"] = str(_ARGS.mel_gan_adv)
if _ARGS.mel_gan_fm is not None:
    _os.environ["AETHER_MEL_GAN_FM"] = str(_ARGS.mel_gan_fm)
if _ARGS.batch_size is not None:
    _os.environ["AETHER_BATCH_SIZE"] = str(_ARGS.batch_size)
if _ARGS.gta_prob is not None:
    _os.environ["AETHER_GTA_PROB"] = str(_ARGS.gta_prob)
if _ARGS.gta_start_ratio is not None:
    _os.environ["AETHER_GTA_START_RATIO"] = str(_ARGS.gta_start_ratio)
if _ARGS.init_from:
    _os.environ["AETHER_INIT_FROM"] = str(_Path(_ARGS.init_from).expanduser().resolve())
if _ARGS.vocoder_init_from:
    _os.environ["AETHER_VOCODER_INIT_FROM"] = str(_Path(_ARGS.vocoder_init_from).expanduser().resolve())
if _ARGS.skip_align_warmup:
    _os.environ["AETHER_SKIP_ALIGN_WARMUP"] = "1"
if _ARGS.acoustic_steps is not None:
    _os.environ["AETHER_ACOUSTIC_STEPS"] = str(_ARGS.acoustic_steps)
if _ARGS.vocoder_stage1_steps is not None:
    _os.environ["AETHER_VOCODER_S1_STEPS"] = str(_ARGS.vocoder_stage1_steps)
if _ARGS.vocoder_stage2_steps is not None:
    _os.environ["AETHER_VOCODER_S2_STEPS"] = str(_ARGS.vocoder_stage2_steps)
if _ARGS.acoustic_lr is not None:
    _os.environ["AETHER_LR_ACOUSTIC"] = str(_ARGS.acoustic_lr)
if _ARGS.vocoder_lr is not None:
    _os.environ["AETHER_LR_VOCODER"] = str(_ARGS.vocoder_lr)
if _ARGS.no_dynamic_batch:
    _os.environ["AETHER_DYNAMIC_BATCH"] = "0"
if _ARGS.no_acoustic_compile:
    _os.environ["AETHER_ACOUSTIC_COMPILE"] = "0"
if _ARGS.skip_pip:
    _os.environ["AETHER_SKIP_PIP"] = "1"
SELFTEST = _ARGS.selftest
PROFILE_STEPS = _ARGS.profile_steps

# #############################################################################
# Cell 1: 环境识别与全局配置
# #############################################################################
import os
import sys
import json
import math
import time
import signal
import shutil
import random
import tarfile
import warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import torch

# ==============================================================================
# 1) 环境自动检测（支持环境变量覆盖，方便自建 4090 CLI 脚本调用）
# ==============================================================================
ENV_MODE = os.environ.get("AETHER_ENV_MODE", "auto").lower()  # "auto" | "colab" | "local" | "kaggle"
if ENV_MODE == "auto":
    if "google.colab" in sys.modules:
        ENV_MODE = "colab"
    elif Path("/kaggle/working").exists():
        ENV_MODE = "kaggle"
    else:
        ENV_MODE = "local"

IS_COLAB = (ENV_MODE == "colab")
IS_LOCAL = (ENV_MODE == "local")
IS_KAGGLE = (ENV_MODE == "kaggle")

if IS_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    STORAGE_ROOT = Path(os.environ.get("AETHER_ROOT", "/content/drive/MyDrive/AetherTTS_Exp"))
    LOCAL_WORK = Path("/content/aethertts_work")
elif IS_KAGGLE:
    STORAGE_ROOT = Path(os.environ.get("AETHER_ROOT", "/kaggle/working/AetherTTS_Exp"))
    LOCAL_WORK = Path("/kaggle/temp/aethertts_work")
else:
    # 自建 4090 / 本地 Linux：所有文件统一留在本地，不做任何云盘挂载或重复拷贝！
    STORAGE_ROOT = Path(os.environ.get("AETHER_ROOT", "./aethertts_exp")).expanduser().resolve()
    LOCAL_WORK = STORAGE_ROOT

DRIVE_ROOT = STORAGE_ROOT

for p in [
    STORAGE_ROOT / "datasets" / "raw",
    STORAGE_ROOT / "vocoder",
    STORAGE_ROOT / "runs",
    STORAGE_ROOT / "eval_samples",
    STORAGE_ROOT / "reports",
    LOCAL_WORK / "data",
    LOCAL_WORK / "cache",
    LOCAL_WORK / "vocoder",
    LOCAL_WORK / "runs",
    LOCAL_WORK / "eval_samples",
    LOCAL_WORK / "reports",
]:
    p.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = os.environ.get("AETHER_CUDNN_BENCHMARK", "0") == "1"  # 默认关闭：变长输入下每个新长度、每个卷积都要重搜算法（实测单个卷积首调用 ~0.47 s，已知长度 11 ms）；--cudnn-benchmark 开启

# ==============================================================================
# 2) 用户核心配置区（单语独立训练：中文 C=4/L=8/W=48；英文 ljspeech 自动切换 C=4/L=14/W=72）
# ==============================================================================
EXPERIMENT_PROFILE = os.environ.get("AETHER_PROFILE", "standard_phase1")
DATASET_SOURCE = os.environ.get("AETHER_DATASET", "bznsyp")
VOCODER_MODE = os.environ.get("AETHER_VOCODER", "both")

# 按数据集自动匹配最优流式参数：中文默认 (C=4, L=8, W=48)；英文 (ljspeech) 自动放大至 (C=4, L=14, W=72)
# 以完整覆盖多音节长单词（如 Internationalization ≈ 14 音素），支持通过 AETHER_CHUNK_SIZE / AETHER_LOOKAHEAD / AETHER_SWA_WINDOW 覆写
_IS_EN_DS = (DATASET_SOURCE == "ljspeech")
CHUNK_SIZE = int(os.environ.get("AETHER_CHUNK_SIZE", "4"))
TEXT_LOOKAHEAD = int(os.environ.get("AETHER_LOOKAHEAD", "12" if _IS_EN_DS else "8"))
TEXT_FIRST_LOOKAHEAD = int(os.environ.get("AETHER_FIRST_LOOKAHEAD", str(min(6, TEXT_LOOKAHEAD)) if TEXT_LOOKAHEAD >= 10 else str(TEXT_LOOKAHEAD)))
SWA_WINDOW = int(os.environ.get("AETHER_SWA_WINDOW", "72" if _IS_EN_DS else "48"))
PRIMARY_EXP_NAME = (
    f"E3_chunk_attn_C{CHUNK_SIZE}_L{TEXT_LOOKAHEAD}"
    if (CHUNK_SIZE == 4 and TEXT_LOOKAHEAD == 8 and SWA_WINDOW == 48)
    else f"E3_chunk_attn_C{CHUNK_SIZE}_L{TEXT_LOOKAHEAD}_W{SWA_WINDOW}"
)

# 当前唯一主力架构注册表：5 层深双向分块前瞻 E3_chunk_attn (C, L, W)
ALL_EXPERIMENTS = [
    (PRIMARY_EXP_NAME,           "chunk_attn",          TEXT_LOOKAHEAD),  # ★ 唯一主力：5 层深双向分块前瞻 (C, L, W)
]
DEFAULT_EXPERIMENTS = [
    (PRIMARY_EXP_NAME, "chunk_attn", TEXT_LOOKAHEAD),
]

_filter_models = os.environ.get("AETHER_MODELS", "").strip()
if _filter_models.lower() == "all":
    EXPERIMENTS = list(ALL_EXPERIMENTS)
elif _filter_models:
    _wanted = {m.strip() for m in _filter_models.split(",") if m.strip()}
    EXPERIMENTS = [e for e in ALL_EXPERIMENTS if e[0] in _wanted]
    assert EXPERIMENTS, f"AETHER_MODELS={_filter_models!r} 未匹配任何已知模型: {[x[0] for x in ALL_EXPERIMENTS]}"
else:
    EXPERIMENTS = list(DEFAULT_EXPERIMENTS)

# 架构版本号 a9（复用 v4 特征缓存，零重抽）：针对 a8 全量 61 句实机听测与波形取证暴露的 5 类核心问题一次性根治——
# 1) 声码器去电音与去 OLA 塌陷：extract_gta_mel 改用 GT F0/UV/Energy 消除基频错配投毒（且仅在 Stage 2 末 25% 低 LR 温和微调）；
#    CausalVocosLite 升级为 dim=320 + lookahead=4f + 8 层多尺度空洞因果 ConvNeXt + 24 阶切比雪夫连续相位 STFT 谐波源-滤波器双分支头；
#    新增多分辨率幅度加权瞬时频率 (Δt φ) + 群延迟 (Δf φ) 相位一致性损失与 3 通道复数差分 SpecDisc；
# 2) 声学模型提自然度与抗过拟合：frame_pre 前瞻移至 F0/UV/Energy 预测头前 + 多尺度空洞预测头 (RF 33f) + 6 层空洞帧解码器 (RF 60f) + 中层深监督 +
#    全链路 dropout=0.1 + 边界退化/推理长句 #2 韵律短语 + 词界三声变调 + 带状 DTW & 硬对齐门控 best.pt 选模；
# 3) 流式一致性与伪影评测：统一 SDPA + 评测合成期关 TF32 根治 0.27 相位分叉；评测表新增 Mod_93Hz 与 Energy_Holes 指标。
# a10 升级（v5 特征缓存）：修复 v4 清辅音 99.7% 错标 uv=1 Bug；声学训练期加入推理零开销 2D Mel Patch 判别器 + 频带加权结构损失 + 解码器末段 Dropout 退火消除发闷；
# 声码器升级 48 阶平滑奈奎斯特 + 因果线性啁啾谐波源 + 滤波相位平滑/浊音低频噪声抑制正则消除断层电音；INT8 导出升级 per-channel + 离群层保护。
# a11 升级（复用 v5 特征缓存，效果优先 + RTF 显著提速）：
# 1) 声学模型：ChunkLookaheadLayer 引入 2 个 NoPE Attention Sinks（稳住超长连续流式滑窗）+ Exclusive Self-Attention (XSA) 增强上下文聚合；
#    F0/Energy 升级为 L1 + 时域一阶差分 + 句内标准差匹配 (delta_std_loss)，消除回归平调/压扁韵律；
# 2) 因果声码器：CausalHarmonicSource 升级为闭式几何级数全奈奎斯特谐波源（零循环 O(1)、3 次 cos 替代 48 步切比雪夫递推）+
#    因果线性啁啾 + 动态声门倾斜 r；StreamingISTFTHead 升级为 64 带 Mel 倒谱最小相位基底 + 静态相位 + 128 维精细残差复频头 +
#    5 带非周期性 (bap) 物理控噪 + 128 帧确定性复白噪/喉音 Creak 库 + 结构化 DC/Nyquist 阻断；
# 3) 训练策略：声码器训练引入 OLA 边缘裁剪 (512 采样)、Log-RMS 响度锚定、Stage 2 后半程 35% GT-F0 对齐 GTA 混合与判别器坍缩护栏。
ARCH_TAG = "a11"
DATASET_CACHE_VER = "v5"  # a10 升级 v5：FFT-YIN CMNDF + NACF + 频谱高低频比真清浊音特征缓存（本地复用已下载原始音频 ~1 分钟重建）
EN_G2P_VER = "clause_v1"  # 英文子句级 g2p_en + 连字符切词缓存标识（仅作用于走 g2p_en 的数据集，不影响 bznsyp_v5_pool）
FIXED_VAL_UTTS = 100

SKIP_IF_DONE = True
BACKUP_EVERY_STEPS = int(os.environ.get("AETHER_BACKUP_STEPS", "1000"))
VOCODER_BACKUP_EVERY_STEPS = int(os.environ.get("AETHER_VOC_BACKUP_STEPS", "1500"))
BACKUP_EVERY_MINUTES = float(os.environ.get("AETHER_BACKUP_MINUTES", "8.0"))
SAVE_MILESTONE_EVERY = 5000
SYNC_FEATURES_TAR_TO_DRIVE = IS_COLAB
CACHE_RAW_TO_DRIVE = (os.environ.get("AETHER_CACHE_RAW_DRIVE", "0") == "1") if not IS_LOCAL else True
AUTO_UNASSIGN_COLAB = False

GPU_MEM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
CPU_CORES = os.cpu_count() or 2
NUM_WORKERS = min(6, max(2, CPU_CORES // 2)) if IS_LOCAL else 2

PROFILE_PRESETS = {
    "quick_smoke": {
        "max_train_hours": 2.0,
        "val_utts": 40,
        "vocoder_stage1_steps": 1000,
        "vocoder_stage2_steps": 2000,
        "acoustic_steps": 3000,
        "steps_ref_batch": 16,  # 声学步数对应的基准 batch：步数按 steps_ref_batch / batch_size 等比缩放，样本总量恒定
        "batch_size": 16,
        "eval_max_utts": 12,
    },
    "standard_phase1": {
        "max_train_hours": 8.0,
        "val_utts": 80,
        "vocoder_stage1_steps": 5000,
        "vocoder_stage2_steps": 20000,
        "acoustic_steps": 20000,
        "steps_ref_batch": 16,  # 声学步数对应的基准 batch：步数按 steps_ref_batch / batch_size 等比缩放，样本总量恒定
        "batch_size": 32 if GPU_MEM_GB >= 14 else 16,  # T4 (15.6GB) 开启原生 FP16 可稳定跑 bs=32，单步吞吐翻倍且避免小 batch 对齐震荡
        "eval_max_utts": 25,
    },
    "full_quality": {
        "max_train_hours": 20.0,
        "val_utts": 100,
        "vocoder_stage1_steps": 8000,
        "vocoder_stage2_steps": 42000,
        "acoustic_steps": 40000,
        "steps_ref_batch": 64,  # 声学步数对应的基准 batch：步数按 steps_ref_batch / batch_size 等比缩放，样本总量恒定（README 标准命令与 a10 / a11 首轮配方：40000 步 × 64）
        "batch_size": 48 if GPU_MEM_GB >= 22 else 16,
        "eval_max_utts": 50,
    },
}

CFG = {
    "seed": 42,
    "sample_rate": 24000,
    "n_fft": 1024,
    "hop_length": 256,
    "win_length": 1024,
    "n_mels": 100,
    "min_audio_sec": 0.35,          # 保留 Hello. / OK. 等短句回复，避免短句 OOD 拖长
    "max_audio_sec": 12.0,
    "d_model": 256,
    "k_left": 3,
    "swa_window": SWA_WINDOW,
    "chunk_attn_size": CHUNK_SIZE,  # E3 分块深前瞻注意力每次提交的音素数 C（中文≈2汉字）
    "stream_text_chunk": CHUNK_SIZE,# 流式评测/测速每次喂入 C 音素（与 chunk_attn_size 对齐）
    "text_lookahead": TEXT_LOOKAHEAD,  # 默认文本主干右前瞻音素数 L（中文 8 / 英文 12）
    "text_first_lookahead": TEXT_FIRST_LOOKAHEAD,  # Chunk 0 渐进首块前瞻 L0（英文 L=12 时默认 6，首字等待砍半；中文等于 L）
    "effective_fmax": float(os.environ.get("AETHER_EFFECTIVE_FMAX", "10500.0" if _IS_EN_DS else "12000.0")),  # LJSpeech 22.05kHz 有效带宽上限，防 11kHz 人工悬崖失真
    "stream_mel_chunk": 16,         # 稳态声码器块长 16 帧 (~171ms)，兼顾高吞吐与零接缝爆音
    "chunk_num_sinks": int(os.environ.get("AETHER_NUM_SINKS", "2")),       # a11: 每层 2 个 NoPE Attention Sinks，稳定长滑窗连续流式
    "chunk_use_xsa": os.environ.get("AETHER_USE_XSA", "1") != "0",         # a11: Exclusive Self-Attention，强迫头聚合邻居上下文
    "vocoder_gta_prob": float(os.environ.get("AETHER_GTA_PROB", "0.25")),  # a11.1: Stage 2 末 25% 低 LR 温和混入 GT-F0 对齐 GTA 预测 Mel 的比例
    "vocoder_gta_start_ratio": float(os.environ.get("AETHER_GTA_START_RATIO", "0.75")),  # a11.1: Stage 2 前 75% 纯真声锁死谐波与相位，末 25% 温和 GTA 精调
    "dropout_acoustic": float(os.environ.get("AETHER_DROPOUT", "0.1")),    # a9 全链路抗过拟合 Dropout（终结 250-epoch 过拟合）
    "vocoder_dim": int(os.environ.get("AETHER_VOCODER_DIM", "320")),       # a9/a10/a11 高容量声码器主干宽度（效果首位，保留 320 残差主干）
    "vocoder_ffn_mult": float(os.environ.get("AETHER_VOCODER_FFN_MULT", "3.0")),  # a11.1: 恢复 ConvNeXt FFN 扩展比 3.0 (mid=960) 全容量，与 8 判别器保持 GAN 平衡
    "vocoder_n_harmonics": int(os.environ.get("AETHER_VOCODER_HARMONICS", "48")),  # 仅 legacy chebyshev 模式使用；a11 闭式自动覆盖至 0.45*sr
    "vocoder_chirp": True,                                                         # a10/a11: 因果后向斜率线性啁啾二次相位（零前瞻，消除四声陡降 OLA 自相消）
    "vocoder_osc_mode": os.environ.get("AETHER_VOCODER_OSC", "closed_form"),       # a11.1: 音高无关频域衰减 α (Np/kHz) 闭式全奈奎斯特谐波源（零抵消误差）
    "vocoder_head_mode": os.environ.get("AETHER_VOCODER_HEAD", "free_a11"),        # a11.1: 全容量 4x513 自由复频头（保留爆破音瞬态独立相位）+ 结构性 DC/Nyquist 置零
    "vocoder_rms_weight": float(os.environ.get("AETHER_VOCODER_RMS_W", "0.2")),    # a11.1: Stage 2 温和 Log-RMS 响度锚定，防削波同时不压抑局部瞬态动态
    "vocoder_batch_size": int(os.environ.get("AETHER_VOCODER_BATCH", "0")),  # 可选：声码器训练 batch_size 覆写（0 = 按显存自动：>=22GB 24 / >=14GB 16 / 其余 8）
    "vocoder_s1_batch_size": int(os.environ.get("AETHER_VOCODER_S1_BS", "0")),  # 可选：声码器 Stage 1（纯重建无判别器）batch_size（0 = 显存>=6GB自动取32，否则跟随 voc_bs）
    "vocoder_compile_disc": os.environ.get("AETHER_VOCODER_COMPILE_DISC", "1") != "0",  # 默认开启：Stage 2 判别器前向 torch.compile(reduce-overhead / CUDA Graph)，失败自动回退 eager
    "vocoder_compile_backbone": os.environ.get("AETHER_VOCODER_COMPILE_BACKBONE", "1") != "0",  # 默认开启：声码器纯实数 ConvNeXt 主干 torch.compile(default / Triton 融合)，避免与判别器 CUDA Graph 冲突，失败自动回退 eager
    "disc_update_every": max(1, int(os.environ.get("AETHER_DISC_UPDATE_EVERY", "2"))),  # 默认每 2 步更新一次判别器（声学 MelGAN + 声码器 Stage 2 通用 Lazy D-update）
    "ram_cache": os.environ.get("AETHER_RAM_CACHE", "1") != "0",  # 默认开启：中小数据集（<=15000 条）特征/音频常驻内存，消除磁盘随机 IO
    "vocoder_ema_decay": float(os.environ.get("AETHER_VOCODER_EMA_DECAY", "0.999")),  # 声码器 Stage 2 生成器 EMA 衰减系数（消除末段 GTA 单步波动）
    "vram_cap_ratio": float(os.environ.get("AETHER_VRAM_CAP", "0.90")),  # 显存上限比例：各阶段 batch size 按预计峰值不超过 显存 x 该比例 推算（默认 90%）
    "mel_gan_disc_pad_multiple": int(os.environ.get("AETHER_MELGAN_DISC_PAD", "64")),  # MelGAN 判别器输入时间轴补零到的帧数倍数（0 关闭）：形状从每批一个收敛到每桶一个，cudnn 选算法只按桶付一次
    "mel_gan_disc_channels": tuple(int(x.strip()) for x in os.environ.get("AETHER_MELGAN_DISC_CH", "16,32,64,64").split(",") if x.strip()),  # 默认紧凑宽度 (16,32,64,64)，较旧版 (32,64,128,128) D 步提速约 2x，推理零开销
    "mel_gan_g_every": max(0, int(os.environ.get("AETHER_MELGAN_G_EVERY", "0"))),  # MelGAN G 侧对抗+FM 步距（0=跟随 disc_update_every=2；按步距缩放损失保持期望梯度一致）
    "vocoder_wss_weight": float(os.environ.get("AETHER_VOCODER_WSS_W", "0.0")),    # 可选冻结 WeSpeaker 声纹余弦损失（Phase 2 双语推荐 1.0）
    "vocoder_wss_every": int(os.environ.get("AETHER_VOCODER_WSS_EVERY", "4")),     # 间隔步执行 WSS 降低显存与耗时
    "mel_gan_start_ratio": 0.50,                                                   # a10: 硬对齐锁定后平滑介入训练期 2D Mel Patch 判别器
    "mel_gan_adv_weight": float(os.environ.get("AETHER_MEL_GAN_ADV", "0.05")),     # a10: 声学 Mel LSGAN 权重（0 表示关闭）
    "mel_gan_fm_weight": float(os.environ.get("AETHER_MEL_GAN_FM", "0.50")),       # a10: 声学 Mel 特征匹配权重（高稳锐化共振峰峰谷）
    "lr_mel_disc": 2e-4,
    # 流式首包 TTFA 评测口径：t=0 记为 LLM 第一个 token 到达，文本按 tok_rate × chars_per_tok 的节奏逐字到达
    "llm_tok_rate": float(os.environ.get("AETHER_LLM_TOK_RATE", "25.0")),          # LLM 解码吞吐 (token/s)
    "llm_chars_per_tok": float(os.environ.get("AETHER_LLM_CHARS_PER_TOK", "4.0" if _IS_EN_DS else "1.5")), # 中文≈1.5汉字/tok，英文≈4字符/tok
    "lr_acoustic": float(os.environ.get("AETHER_LR_ACOUSTIC", "4e-4")),
    "lr_vocoder": float(os.environ.get("AETHER_LR_VOCODER", "2e-4")),
    "init_from": os.environ.get("AETHER_INIT_FROM", "").strip(),
    "vocoder_init_from": os.environ.get("AETHER_VOCODER_INIT_FROM", "").strip(),
    "skip_align_warmup": os.environ.get("AETHER_SKIP_ALIGN_WARMUP", "0") == "1",
    "dynamic_batch": os.environ.get("AETHER_DYNAMIC_BATCH", "1") != "0",
    "acoustic_compile": os.environ.get("AETHER_ACOUSTIC_COMPILE", "1") != "0",
    "env_mode": ENV_MODE,
    "profile": EXPERIMENT_PROFILE,
    "dataset_source": DATASET_SOURCE,
    "vocoder_mode": VOCODER_MODE,
    "num_workers": NUM_WORKERS,
    "frame_lookahead": int(os.environ.get("AETHER_FRAME_LOOKAHEAD", "2")),
    "vocoder_lookahead": int(os.environ.get("AETHER_VOCODER_LOOKAHEAD", "4")),
    **PROFILE_PRESETS[EXPERIMENT_PROFILE],
}
# ★ 动态低延迟首包：需 >= vocoder_lookahead + 3（确保 embed 吐出 >=3 帧=768 采样 > 512 左裁剪，首包立即出声且再降 1 帧等待）
CFG["stream_mel_first_chunk"] = max(6, CFG["vocoder_lookahead"] + 3)
if os.environ.get("AETHER_ACOUSTIC_STEPS", "").strip():
    CFG["acoustic_steps"] = max(1, int(os.environ["AETHER_ACOUSTIC_STEPS"]))
if os.environ.get("AETHER_VOCODER_S1_STEPS", "").strip():
    CFG["vocoder_stage1_steps"] = max(0, int(os.environ["AETHER_VOCODER_S1_STEPS"]))
if os.environ.get("AETHER_VOCODER_S2_STEPS", "").strip():
    CFG["vocoder_stage2_steps"] = max(0, int(os.environ["AETHER_VOCODER_S2_STEPS"]))
_bs_override = os.environ.get("AETHER_BATCH_SIZE", "").strip()
if _bs_override:
    CFG["batch_size"] = int(_bs_override)
# 样本预算恒定：声学训练步数与 batch 成反比（基准 = profile 的 steps_ref_batch 对应的 acoustic_steps）。
# --batch-size 32 即得 2 倍步数，与基准配方保持同一样本口径；学习率日程、MelGAN 介入比例与验证节奏均由缩放后的步数推导。
def _apply_acoustic_batch(bs):
    """声学 batch size 确定后调用（显式指定或按显存推算）：同步有效步数，样本预算恒定。"""
    CFG["batch_size"] = int(bs)
    CFG["acoustic_steps_eff"] = max(1, round(CFG["acoustic_steps"] * float(CFG["steps_ref_batch"]) / float(max(1, int(bs)))))
_apply_acoustic_batch(CFG["batch_size"])

CFG["run_suffix"] = f"{CFG['dataset_source']}_{CFG['profile']}_{ARCH_TAG}"
CFG["acoustic_suffix"] = f"{CFG['run_suffix']}_fL{CFG['frame_lookahead']}"
_arch_la_suffix = "" if (CHUNK_SIZE == 4 and TEXT_LOOKAHEAD == 8 and SWA_WINDOW == 48) else f"_C{CHUNK_SIZE}_L{TEXT_LOOKAHEAD}_W{SWA_WINDOW}"
CFG["eval_suffix"] = f"{CFG['acoustic_suffix']}_vL{CFG['vocoder_lookahead']}{_arch_la_suffix}"

def _supports_native_bf16() -> bool:
    """仅在 Ampere+ (sm_80+) 且原生硬件支持 BF16 时返回 True；T4/V100 (sm_75/70) 强制走原生 FP16 Tensor Core，避免软件模拟 BF16。"""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if _supports_native_bf16() else torch.float16

print("=" * 72)
print(f"Environment   : {ENV_MODE.upper()} ({'纯本地模式，无云盘拷贝' if IS_LOCAL else '云盘同步备份模式'})")
print(f"Device        : {DEVICE}" + (f" | {torch.cuda.get_device_name(0)} ({GPU_MEM_GB:.1f} GB, amp={str(AMP_DTYPE).split('.')[-1]})" if torch.cuda.is_available() else ""))
print(f"CPU Cores     : {CPU_CORES} (DataLoader workers={NUM_WORKERS})")
print(f"Storage Root  : {STORAGE_ROOT}")
print(f"Local Work    : {LOCAL_WORK}")
if os.environ.get("HF_ENDPOINT"):
    print(f"HF Endpoint   : {os.environ['HF_ENDPOINT']}")
_bs_hdr = CFG['batch_size'] if (_bs_override or not torch.cuda.is_available()) else 'auto'
_st_hdr = CFG['acoustic_steps_eff'] if (_bs_override or not torch.cuda.is_available()) else 'auto'
print(f"Profile       : {EXPERIMENT_PROFILE} | max_train_hours={CFG['max_train_hours']}h | batch={_bs_hdr} | steps={_st_hdr}（基准 bs={CFG['steps_ref_batch']} x {CFG['acoustic_steps']} 步，按 batch 等比缩放；未显式指定时按显存推算，见 [Batch Plan]）")
print(f"Backup Cadence: every {BACKUP_EVERY_STEPS} steps or {BACKUP_EVERY_MINUTES:.1f} min (+ milestone every {SAVE_MILESTONE_EVERY} steps + SIGTERM/Ctrl+C emergency save)")
print(f"Arch / LA     : {ARCH_TAG} ({DATASET_CACHE_VER}) | chunk_C={CFG['chunk_attn_size']}, L={CFG['text_lookahead']} (L0={CFG['text_first_lookahead']}), W={CFG['swa_window']}, sinks={CFG['chunk_num_sinks']}, xsa={CFG['chunk_use_xsa']} | frame_LA={CFG['frame_lookahead']}f | voc_LA={CFG['vocoder_lookahead']}f (dim={CFG['vocoder_dim']}, mult={CFG['vocoder_ffn_mult']}, osc={CFG['vocoder_osc_mode']}, head={CFG['vocoder_head_mode']}, first={CFG['stream_mel_first_chunk']}f) | fmax={CFG['effective_fmax']:.0f}Hz | drop={CFG['dropout_acoustic']} | MelGAN={CFG['mel_gan_adv_weight']}/{CFG['mel_gan_fm_weight']}(ch={','.join(str(x) for x in CFG['mel_gan_disc_channels'])},g={CFG['mel_gan_g_every'] or CFG['disc_update_every']}) | GTA={CFG['vocoder_gta_prob']:.0%}")
print(f"Active Route  : {[x[0] for x in EXPERIMENTS]}")
print("=" * 72)

# #############################################################################
# Cell 2: 依赖安装
# #############################################################################
import importlib.metadata
import importlib.util
import subprocess

AUTO_INSTALL_DEPS = os.environ.get("AETHER_SKIP_PIP", "0") != "1"

# 保护 Colab / 4090 环境中已预装的基础包版本，避免 pip 升级破坏 CUDA PyTorch / pandas / huggingface-hub
PROTECTED_BASE_PKGS = [
    "torch", "torchaudio", "torchvision", "numpy", "pandas",
    "scipy", "matplotlib", "huggingface-hub", "decorator",
]

CORE_PKGS = [
    ("pypinyin", "pypinyin"),
    ("jieba", "jieba"),  # 推理期韵律词边界近似（缺失时退化为每 2 音节一个边界并告警）
    ("g2p_en", "g2p-en"),
    ("soundfile", "soundfile"),
    ("librosa", "librosa"),
    ("scipy", "scipy"),
    ("einops", "einops"),
    ("tqdm", "tqdm"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("huggingface_hub", "huggingface-hub"),
    ("jiwer", "jiwer"),
]

OPTIONAL_EVAL_PKGS = [
    ("vocos", "vocos"),
    ("faster_whisper", "faster-whisper"),
]


def _pip_install(pkgs, constraints_file: Path, required: bool = True):
    cmd = [sys.executable, "-m", "pip", "install", "-q", "-c", str(constraints_file), *pkgs]
    ret = subprocess.call(cmd)
    if ret != 0:
        # 若约束过严导致解析失败，回退为普通安装（保持 --upgrade-strategy only-if-needed）
        fallback_cmd = [sys.executable, "-m", "pip", "install", "-q", "--upgrade-strategy", "only-if-needed", *pkgs]
        if required:
            subprocess.check_call(fallback_cmd)
        else:
            ret2 = subprocess.call(fallback_cmd)
            if ret2 != 0:
                print(f"[Pip Warn] 可选包安装失败（不影响主训练，评测时自动降级跳过）: {pkgs}")


if AUTO_INSTALL_DEPS:
    constraints_lines = []
    for pkg in PROTECTED_BASE_PKGS:
        try:
            ver = importlib.metadata.version(pkg)
            constraints_lines.append(f"{pkg}=={ver}")
        except importlib.metadata.PackageNotFoundError:
            pass
    constraints_file = LOCAL_WORK / "pip_constraints.txt"
    constraints_file.write_text("\n".join(constraints_lines) + "\n", encoding="utf-8")

    missing_core = [pip_name for mod_name, pip_name in CORE_PKGS if importlib.util.find_spec(mod_name) is None]
    if missing_core:
        print(f"[Pip] 正在安装缺失核心依赖: {missing_core}")
        _pip_install(missing_core, constraints_file, required=True)
    else:
        print("[Pip] 核心训练依赖均已就绪，跳过安装。")

    missing_opt = [pip_name for mod_name, pip_name in OPTIONAL_EVAL_PKGS if importlib.util.find_spec(mod_name) is None]
    if missing_opt:
        print(f"[Pip] 正在安装可选评测/对比依赖: {missing_opt}")
        _pip_install(missing_opt, constraints_file, required=False)

    # resemblyzer 依赖老版 webrtcvad（Python 3.12 源码编译慢/易报错），改用预编译 webrtcvad-wheels + --no-deps 秒装
    if importlib.util.find_spec("resemblyzer") is None:
        print("[Pip] 正在安装声纹评测依赖: webrtcvad-wheels + resemblyzer（免源码编译）...")
        r1 = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "webrtcvad-wheels"])
        r2 = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "resemblyzer"])
        if r1 != 0 or r2 != 0:
            print("[Pip Warn] resemblyzer 安装未成功，Cell 11 将自动跳过 SIM 声纹指标，不影响训练与其余评测。")

    print("[Pip] 依赖检查与安装已完成！（提示：Colab 下若上方出现 cudf/moviepy/google-colab 等镜像自带的红色冲突提示，属于正常现象，可直接运行后续 Cell。）")
else:
    print("[Pip] 已设置 AETHER_SKIP_PIP=1，跳过自动安装。")

# #############################################################################
# 导入核心模型、DSP 与中英音系前端（单一真相源：scripts/aethertts_lib.py）
# #############################################################################
import gc
import re
import copy
import ctypes
import subprocess
import socket
import unicodedata
import numpy as np
import soundfile as sf
import librosa
from scipy import signal as scipy_signal
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import aethertts_lib as _lib  # noqa: E402

# 将 CLI / 环境解析后的全局配置同步回 aethertts_lib，确保跨模块共享同一份配置
_lib.ENV_MODE = ENV_MODE
_lib.IS_COLAB = IS_COLAB
_lib.IS_LOCAL = IS_LOCAL
_lib.IS_KAGGLE = IS_KAGGLE
_lib.STORAGE_ROOT = STORAGE_ROOT
_lib.LOCAL_WORK = LOCAL_WORK
_lib.DRIVE_ROOT = DRIVE_ROOT
_lib.CFG.update(CFG)
CFG = _lib.CFG

from scripts.aethertts_lib import *  # noqa: E402,F401,F403
from scripts.aethertts_lib import (  # noqa: E402
    _get_zh_word_segmenter,
    _is_subpath,
    _make_adamw,
    _same_path,
)


def save_progress_status(stage: str, detail: dict):
    """在 STORAGE_ROOT/progress.json 实时记录运行进度，云盘/本地随时可一眼查看"""
    prog_local = LOCAL_WORK / "progress.json"
    prog_storage = STORAGE_ROOT / "progress.json"
    try:
        cur = json.loads(prog_storage.read_text(encoding="utf-8")) if prog_storage.exists() else {}
    except Exception:
        cur = {}
    cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    cur["env_mode"] = ENV_MODE
    cur["profile"] = CFG["profile"]
    cur["dataset"] = CFG["dataset_source"]
    cur.setdefault("stages", {})[stage] = detail
    txt = json.dumps(cur, ensure_ascii=False, indent=2)
    atomic_write_text(txt, prog_local)
    sync_file_to_storage(prog_local, prog_storage)


_STOP_REQUESTED = False


def _handle_sigterm(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print("\n[Signal] 收到 SIGTERM 停止信号，当前 step 完成后将立即执行紧急断点备份并安全退出！", flush=True)


try:
    signal.signal(signal.SIGTERM, _handle_sigterm)
except Exception:
    pass


FRONTEND = BilingualPhonemeFrontend()
print(f"Unified Bilingual Vocab Size (a5): {FRONTEND.vocab_size}")
for demo in ["你好，请问今天北京的天气怎么样？", "Hello world, how is your API latency today?", "帮我把 Wi-Fi 切换到 5G，一会儿见！"]:
    pids, lids, bids = FRONTEND.text_to_ids(demo)
    print(f"  {demo} -> {len(pids)} phonemes (unks={sum(1 for x in pids if x == FRONTEND.unk_id)})")

# ==============================================================================
# 6b. 向量化热路径 vs 参考实现 逐位等价自检（--selftest）
# ==============================================================================
def run_aligner_equivalence_selftest():
    print("=" * 72)
    print("向量化对齐热路径 vs 参考实现 —— 逐位等价自检 (torch.equal)")
    print("=" * 72)
    for seed in range(8):
        g = torch.Generator().manual_seed(seed)
        B = 6
        F_max = int(torch.randint(24, 90, (1,), generator=g))
        T_max = int(torch.randint(6, 30, (1,), generator=g))
        mel_lens = torch.randint(max(2, F_max // 2), F_max + 1, (B,), generator=g)
        text_lens = torch.randint(2, T_max + 1, (B,), generator=g)
        text_lens[0] = 1  # 单 token 边界用例
        lp = torch.randn(B, F_max, T_max, generator=g) * 3.0
        tmask = torch.arange(T_max)[None, :] < text_lens[:, None]
        lp = lp.masked_fill(~tmask[:, None, :], -1e4)
        h_ref, d_ref = viterbi_monotonic_alignment_ref(lp, text_lens, mel_lens)
        h_fast, d_fast = viterbi_monotonic_alignment(lp, text_lens, mel_lens)
        assert torch.equal(h_ref, h_fast), f"viterbi attn_hard mismatch seed={seed}"
        assert torch.equal(d_ref, d_fast), f"viterbi durations mismatch seed={seed}"
        p_ref = build_beta_binomial_log_prior_ref(text_lens, mel_lens, T_max, F_max)
        p_fast = build_beta_binomial_log_prior(text_lens, mel_lens, T_max, F_max)
        assert torch.equal(p_ref, p_fast), f"beta-binomial prior mismatch seed={seed}"
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            lp_d, tl_d, ml_d = lp.to(dev), text_lens.to(dev), mel_lens.to(dev)
            assert torch.equal(viterbi_monotonic_alignment_ref(lp_d, tl_d, ml_d)[0].cpu(), h_ref)
            assert torch.equal(viterbi_monotonic_alignment_ref(lp_d, tl_d, ml_d)[1].cpu(), d_ref)
            p_ref_d = build_beta_binomial_log_prior_ref(tl_d, ml_d, T_max, F_max)
            p_fast_d = build_beta_binomial_log_prior(tl_d, ml_d, T_max, F_max)
            assert torch.equal(p_ref_d.cpu(), p_fast_d.cpu()), f"prior cuda mismatch seed={seed}"
            assert torch.allclose(p_ref_d.cpu(), p_ref, rtol=1e-5, atol=1e-4), f"prior cross-device drift seed={seed}"
        print(f"  [PASS] seed={seed}  shape=({B},{F_max},{T_max}) CPU+CUDA 逐位一致")
    print("[SelfTest] 全部通过：向量化实现与参考实现完全等价。")
    print("=" * 72)


if SELFTEST:
    run_aligner_equivalence_selftest()

# #############################################################################
# Cell 6: 训练前硬门禁（前端音系 + 长流式局部 RoPE + 零前瞻膨胀 + 声码器流式等价 + autocast 精度）
# #############################################################################
def run_frontend_phonology_tests():
    """验证 a6 前端：20,901 个 CJK 基本汉字零 <unk>、舌尖元音区分、yan->ian 还原、儿化/一不变调、标贝韵律分级边界、
    推理期分词边界、纯英文数字转写与 g2p_en 回退不丢词。"""
    all_cjk = "".join(chr(c) for c in range(0x4E00, 0x9FA5))
    unk_cnt = 0
    for p in pinyin(all_cjk, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore"):
        for tok in FRONTEND._split_zh_syllable(p[0]):
            if tok not in FRONTEND.tok2id:
                unk_cnt += 1
    assert unk_cnt == 0, f"CJK syllable table produced {unk_cnt} <unk> tokens!"

    assert FRONTEND._split_zh_syllable("zhi1") == ["zh_zh", "zh_iii1"]
    assert FRONTEND._split_zh_syllable("zi1") == ["zh_z", "zh_ii1"]
    assert FRONTEND._split_zh_syllable("yi1") == ["zh_y", "zh_i1"]
    assert FRONTEND._split_zh_syllable("yan2") == ["zh_y", "zh_ian2"]
    assert FRONTEND._split_zh_syllable("yuan2") == ["zh_y", "zh_van2"]
    assert FRONTEND._split_zh_syllable("dianr3") == ["zh_d", "zh_ian3", "zh_er_coda"]
    assert FRONTEND._split_zh_syllable("zher4") == ["zh_zh", "zh_e4", "zh_er_coda"]

    # 验证标贝儿化句逐字符解析不丢句中逗号，且 #1/#2/#3 按等级映射（压成同一个值会丢掉停顿等级信息）
    bz = FRONTEND.parse_bznsyp_prosody("这儿#1有一点儿#2水#3，你喝吧#4。", "zher4 you3 yi2 dianr3 shui3 ni3 he1 ba5")
    pids_bz, _, bids_bz = FRONTEND.text_to_ids("这儿有一点儿水，你喝吧。", bznsyp_prosody_items=bz)
    toks_bz = [FRONTEND.id2tok[x] for x in pids_bz]
    assert "," in toks_bz and "." in toks_bz and toks_bz.count("zh_er_coda") == 2, f"BZNSYP erhua punc lost: {toks_bz}"
    # 逐音节比对完整解析序列：句首 4、#1 后 2（韵律词首）、词内 1、#2 后 3（韵律短语首）、#3 / 逗号后 4（语调短语首）
    assert [(s, b) for s, is_p, b in bz] == [
        ("zher4", 4), ("you3", 2), ("yi2", 1), ("dianr3", 1), ("shui3", 3), (",", 0), ("ni3", 4), ("he1", 1), ("ba5", 1), (".", 0)
    ], bz
    # 标点必须留在原位（逗号夹在「水」与「你」之间），且不得产生伪音节。
    # 回归防护：旧解析器把 #1 的数字归一化成汉字「一」，伪音节偷占拼音后边界全丢、句中逗号被挤到句尾
    _i_comma = toks_bz.index(",")
    assert toks_bz[_i_comma - 1] == "zh_uei3" and toks_bz[_i_comma + 1] == "zh_n", toks_bz
    assert toks_bz[-2] == "." and toks_bz.count("zh_er_coda") == 2, toks_bz
    bz2 = FRONTEND.parse_bznsyp_prosody("卡#1门#2跪#3#4求#2", "ka3 men2 gui3 qiu2")
    assert [(s, b) for s, is_p, b in bz2 if not is_p] == [("ka3", 4), ("men2", 2), ("gui3", 3), ("qiu2", 4)], bz2
    # 直接传入带 #1/#2/#3/#4 的文本走 text_to_ids 同样不得把数字转成「一」，并保留分级边界
    pids_mk, _, bids_mk = FRONTEND.text_to_ids("卡#1门#2跪#3#4求")
    toks_mk = [FRONTEND.id2tok[x] for x in pids_mk]
    assert "zh_i1" not in toks_mk and [bids_mk[toks_mk.index(t)] for t in ("zh_k", "zh_m", "zh_g", "zh_q")] == [4, 2, 3, 4], list(zip(toks_mk, bids_mk))

    # 验证推理期口语儿化与「一/不/叠字」变调
    pids_inf, _, _ = FRONTEND.text_to_ids("一会儿见，看一看，不要紧。")
    toks_inf = [FRONTEND.id2tok[x] for x in pids_inf]
    assert "zh_i2" in toks_inf and "zh_er_coda" in toks_inf and "zh_i5" in toks_inf and "zh_u2" in toks_inf, f"Sandhi/erhua failed: {toks_inf}"

    # 推理期（无标注）边界必须与训练期同一套语义：句首 / 标点后首音节=4，词首=2，词内=1（jieba 可用时按分词词首）
    pids_b, _, bids_b = FRONTEND.text_to_ids("你好，请问今天北京的天气怎么样？")
    toks_b = [FRONTEND.id2tok[x] for x in pids_b]
    _first_b = lambda t: bids_b[toks_b.index(t)]  # noqa: E731
    assert _first_b("zh_n") == 4 and _first_b("zh_h") == 1, list(zip(toks_b, bids_b))  # 「你好」：句首 4，词内 1
    assert _first_b("zh_q") == 4, list(zip(toks_b, bids_b))                           # 「请问」在逗号后 -> 4
    assert _first_b("zh_j") == 2 and _first_b("zh_b") == 2, list(zip(toks_b, bids_b))  # 「今天」「北京」词首 -> 2
    assert set(bids_b) <= {0, 1, 2, 3, 4} and 3 in bids_b and max(bids_b) == 4, list(zip(toks_b, bids_b))  # a9 长分句自动补 #2(3)
    has_jieba = _get_zh_word_segmenter() is not None
    if has_jieba:
        # 机械规则会把 13 音节串的第 12 个音节「样」标成词首；分词知道「怎么样」是一个词，且长三声串「展览馆」按词内 223 变调
        assert _first_b("zh_m") == 1 and _first_b("zh_y") == 1, list(zip(toks_b, bids_b))
        pids_sd, _, _ = FRONTEND.text_to_ids("展览馆买把好雨伞")
        toks_sd = [FRONTEND.id2tok[x] for x in pids_sd]
        assert toks_sd[1:7] == ["zh_zh", "zh_an2", "zh_l", "zh_an2", "zh_g", "zh_uan3"], f"Word-aware sandhi failed: {toks_sd}" 

    # 纯英文数字转写：此前数字既不转写也不被分词正则捕获，整段被丢弃
    assert FRONTEND.normalize_text("In 1861, page 39, the 4th of May.") == "In eighteen sixty one, page thirty nine, the fourth of May."
    assert FRONTEND.normalize_text("1,234.5 units; the 3d of June; 20th, 21st, 2nd") == "one thousand two hundred thirty four point five units; the third of June; twentieth, twenty first, second"
    assert FRONTEND.normalize_text("3D and B2B stay 1:1") == "3D and B2B stay one:one"
    assert FRONTEND.normalize_text("1st 2nd 3rd 4th 11th 12th 13th 20th 21st 23rd 30th 100th 121st 1000th") == (
        "first second third fourth eleventh twelfth thirteenth twentieth twenty first twenty third thirtieth one hundredth one hundred twenty first one thousandth"
    )
    assert FRONTEND.normalize_text("2d 3d 23d vs 5d 10d 12d 13d 30d; 50% in the 1960s and 2000s") == (
        "second third twenty third vs 5d 10d 12d 13d 30d; fifty percent in the nineteen sixties and two thousands"
    )
    assert FRONTEND.normalize_text("from 1809 to 1811; between 1900 and 2005; 2,500 men in 1812") == (
        "from eighteen oh nine to eighteen eleven; between nineteen hundred and two thousand five; two thousand five hundred men in eighteen twelve"
    )
    _n_room, _n_room12 = len(FRONTEND.text_to_ids("Room")[0]), len(FRONTEND.text_to_ids("Room 12")[0])
    assert _n_room12 > _n_room, "English digits still dropped from the phoneme sequence"

    # g2p_en 不可用时的字母级回退不能丢词：强制走回退路径，英文词必须产出音素
    _saved = (_lib._EN_G2P, _lib._EN_G2P_INIT_TRIED)
    try:
        _lib._EN_G2P, _lib._EN_G2P_INIT_TRIED = None, True
        ids_fb, _, _ = FRONTEND.text_to_ids("Hello world")
        assert sum(1 for x in ids_fb if x not in (FRONTEND.bos_id, FRONTEND.eos_id)) >= 8, ids_fb
    finally:
        _lib._EN_G2P, _lib._EN_G2P_INIT_TRIED = _saved
    # a10 / v5 硬门禁：清擦音 (4-9 kHz 高能噪声) 必须判为 uv=0，浊音元音必须判为 uv=1 且 F0 精确
    _sr_t = CFG["sample_rate"]
    _t_s = np.arange(int(0.4 * _sr_t), dtype=np.float64) / _sr_t
    _w_vowel = (0.15 * (np.sin(2 * np.pi * 220.0 * _t_s) + 0.5 * np.sin(2 * np.pi * 440.0 * _t_s) + 0.25 * np.sin(2 * np.pi * 660.0 * _t_s))).astype(np.float32)
    _lf0_v, _, _uv_v = extract_f0_and_energy(_w_vowel, sr=_sr_t, hop_length=CFG["hop_length"])
    assert _uv_v[3:-3].mean() > 0.95 and abs(float(np.median(np.exp(_lf0_v[3:-3]))) - 220.0) < 3.0, f"v5 voiced vowel gate failed: uv={_uv_v.mean():.2f}"
    _rng_f = np.random.default_rng(7)
    _wn = _rng_f.standard_normal(int(0.4 * _sr_t)).astype(np.float32)
    _sos_hp = scipy_signal.butter(4, [4000.0, 9000.0], btype="bandpass", fs=_sr_t, output="sos")
    _w_fric = scipy_signal.sosfilt(_sos_hp, _wn).astype(np.float32)
    _w_fric = _w_fric * (0.08 / max(float(np.sqrt(np.mean(_w_fric ** 2))), 1e-6))
    _, _, _uv_fr = extract_f0_and_energy(_w_fric, sr=_sr_t, hop_length=CFG["hop_length"])
    assert _uv_fr.mean() < 0.05, f"BUG: v5 extract_f0_and_energy false-voiced unvoiced fricative: uv={_uv_fr.mean():.2%}"
    _, _, _uv_sil = extract_f0_and_energy(np.zeros(int(0.2 * _sr_t), dtype=np.float32), sr=_sr_t, hop_length=CFG["hop_length"])
    assert _uv_sil.sum() == 0.0, "v5 silence must have uv=0"
    print(f"  [PASS] {'Frontend & v5 F0/UV (a10)':26s} | 20,901 CJK 0-UNK | FricUV={_uv_fr.mean():.1%} VowelUV={_uv_v[3:-3].mean():.1%} | 推理边界={'jieba' if has_jieba else '机械规则'}")

def run_chunk_attn_parallel_and_long_stream_tests():
    """验证主力 ChunkLookaheadBackbone 零循环并行前反向等价 + 超长多句连续流式 (T=605 > 512) O(1) 局部 RoPE 无漂移。"""
    torch.manual_seed(7)
    bb = ChunkLookaheadBackbone(d_model=64, chunk_size=4, lookahead=8, n_layers=5, n_heads=4, window_size=16)
    T_lens = [35, 19, 3]
    B, T, D = len(T_lens), max(T_lens), 64
    mask = torch.arange(T)[None, :] < torch.tensor(T_lens)[:, None]
    x_base = torch.randn(B, T, D) * mask[:, :, None].float()

    x_par = x_base.clone().requires_grad_(True)
    y_par = bb.forward(x_par, mask=mask)
    (y_par.pow(2) * mask[:, :, None].float()).sum().backward()
    grads_par = {n: p.grad.clone() for n, p in bb.named_parameters()}
    xgrad_par = x_par.grad.clone()

    bb.zero_grad(set_to_none=True)
    x_seq = x_base.clone().requires_grad_(True)
    y_seq = bb._forward_sequential(x_seq, mask=mask)
    (y_seq.pow(2) * mask[:, :, None].float()).sum().backward()

    fwd_diff = ((y_par.detach() - y_seq.detach()) * mask[:, :, None].float()).abs().max().item()
    xgrad_diff = ((xgrad_par - x_seq.grad) * mask[:, :, None].float()).abs().max().item()
    pgrad_diff = max((grads_par[n] - p.grad).abs().max().item() for n, p in bb.named_parameters())
    assert fwd_diff < 1e-5 and xgrad_diff < 1e-4 and pgrad_diff < 1e-4

    # 超长连续流式测试 (T=605 > 512)：验证局部相对 RoPE 表容量恒定为 128、KV 状态严格锁在 W=16 且与离线完全一致
    with torch.no_grad():
        x_long = torch.randn(1, 605, D)
        y_long_off = bb.forward(x_long)
        st_l = bb.init_state(1, x_long.device, x_long.dtype)
        outs_l = []
        for s in range(0, 605, 4):
            o_l, st_l = bb.forward_step(x_long[:, s : s + 4], st_l, is_final=(s + 4 >= 605))
            if o_l.shape[1] > 0:
                outs_l.append(o_l)
        long_diff = (y_long_off - torch.cat(outs_l, dim=1)).abs().max().item()
        assert long_diff < 1e-5, f"Long stream T=605 mismatch: {long_diff}"
        assert bb.layers[0]._rope_cos.shape[0] == 128 and st_l["layers"][0]["k"].shape[2] == 16
        # 英文配置 (C=4, L=12, L0=6, W=72) 渐进首块前瞻：并行 == 顺序 == 流式 (含短句 T=11 与长句 T=210)
        bb_en = ChunkLookaheadBackbone(d_model=64, chunk_size=4, lookahead=12, first_lookahead=6, n_layers=5, n_heads=4, window_size=72).eval()
        en_diff = 0.0
        for T_en in (11, 210):
            x_en = torch.randn(1, T_en, D)
            y_en_off = bb_en.forward(x_en)
            y_en_seq = bb_en._forward_sequential(x_en)
            en_diff = max(en_diff, (y_en_off - y_en_seq).abs().max().item())
            st_en = bb_en.init_state(1, x_en.device, x_en.dtype)
            outs_en = []
            for s in range(0, T_en, 4):
                o_en, st_en = bb_en.forward_step(x_en[:, s : s + 4], st_en, is_final=(s + 4 >= T_en))
                if o_en.shape[1] > 0:
                    outs_en.append(o_en)
            en_diff = max(en_diff, (y_en_off - torch.cat(outs_en, dim=1)).abs().max().item())
            if T_en > 12:
                x_p0 = x_en.clone()
                x_p0[:, 4 + 6 :] = torch.randn_like(x_p0[:, 4 + 6 :])
                leak0 = (y_en_off[:, :4] - bb_en.forward(x_p0)[:, :4]).abs().max().item()
                assert leak0 == 0.0, f"Chunk-0 first_lookahead leak detected: {leak0}"
        assert en_diff < 1e-5, f"English (C=4, L=12, L0=6, W=72) stream mismatch: {en_diff}"
        assert bb_en.layers[0]._rope_cos.shape[0] == 128 and st_en["layers"][0]["k"].shape[2] == 72
    print(f"  [PASS] {'ChunkAttn Parallel+LongRoPE':26s} | Fwd: {fwd_diff:.2e} | Grad: {pgrad_diff:.2e} | T=605 Diff: {long_diff:.2e} | EN(L12/L0=6,W72): {en_diff:.2e}")

def run_autocast_precision_tests():
    """训练实际数值配置（Ampere+ BF16 / T4 原生 FP16 autocast）门禁：对齐器 / GDN 分块扫描 / 谐波源基频头 / iSTFT 头不得被 autocast 降精度。
    CPU fp32 门禁覆盖不到这条路径——训练时这些敏感段正是跑在 autocast 里的。"""
    if not torch.cuda.is_available():
        print(f"  [SKIP] {'Autocast Precision':26s} | 无 CUDA（训练不走 autocast，CPU fp32 门禁已覆盖）")
        return
    dev = torch.device("cuda")
    amp_dt = torch.bfloat16 if _supports_native_bf16() else torch.float16
    amp_name = "bf16" if amp_dt == torch.bfloat16 else "fp16"
    tf32_mm, tf32_cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False  # 门禁期间关 TF32，隔离出纯 autocast 影响
    try:
        torch.manual_seed(0)

        def _ac():
            return torch.autocast("cuda", dtype=amp_dt)

        with torch.no_grad():
            with _ac():
                probe = torch.bmm(torch.randn(4, 4, 4, device=dev), torch.randn(4, 4, 4, device=dev))
            assert probe.dtype == amp_dt, f"autocast ({amp_name}) 未生效，门禁无意义"

            # 1) 对齐器：autocast 开 / 关必须得到同一份 logits（它们直接决定 Viterbi 硬时长）
            enc = AlignmentEncoder(n_mels=100, d_text=256, d_attn=80).to(dev).eval()
            mel = torch.randn(4, 100, 160, device=dev)
            emb = torch.randn(4, 50, 256, device=dev)
            tl = torch.tensor([50, 40, 30, 20], device=dev)
            ml = torch.tensor([160, 120, 90, 60], device=dev)
            tmask = torch.arange(50, device=dev)[None, :] < tl[:, None]
            mmask = torch.arange(160, device=dev)[None, :] < ml[:, None]
            prior = build_beta_binomial_log_prior(tl, ml, 50, 160)
            lp_ref, _ = enc(mel, emb, tmask, attn_log_prior=prior, mel_mask=mmask)
            with _ac():
                lp_amp, _ = enc(mel, emb, tmask, attn_log_prior=prior, mel_mask=mmask)
            al_diff = (lp_ref - lp_amp).abs().max().item()
            assert torch.isfinite(lp_amp).all() and al_diff < 1e-5, f"Aligner logits drift under autocast: {al_diff:.2e}"

            # 3) 谐波源 + iSTFT 头：外层 autocast 下 log_f0 与重建波形必须仍是 FP32（bf16 的 log_f0 一步 ≈ 54 音分）
            voc = CausalVocosLite(
                n_mels=100, dim=CFG["vocoder_dim"], lookahead=CFG["vocoder_lookahead"],
                osc_mode=CFG["vocoder_osc_mode"], head_mode=CFG["vocoder_head_mode"], ffn_mult=CFG["vocoder_ffn_mult"],
            ).to(dev).eval()
            voc.set_mel_stats(torch.linspace(-7.0, -3.0, 100), torch.linspace(1.5, 2.5, 100))
            with _ac():
                wav_amp, f0_amp, _ = voc.forward_with_aux(torch.randn(2, 100, 50, device=dev) * 2.0 - 5.0)
            on_amp_grid = (f0_amp.to(amp_dt).float() == f0_amp).float().mean().item()
            assert f0_amp.dtype == torch.float32 and wav_amp.dtype == torch.float32, f"vocoder sensitive heads downcast: f0={f0_amp.dtype} wav={wav_amp.dtype}"
            assert torch.isfinite(wav_amp).all() and on_amp_grid < 0.05, f"log_f0 quantized to {amp_name} grid: {on_amp_grid:.1%}"

        # 4) 主力 E3：autocast 下并行训练路径 vs 逐块串行 / 流式路径只应相差 bf16 舍入量级，且无 NaN / Inf
        torch.manual_seed(7)
        _t_ac = max(96, CFG["swa_window"] + CFG["chunk_attn_size"] + 24)
        bb = ChunkLookaheadBackbone(
            d_model=256, chunk_size=CFG["chunk_attn_size"], lookahead=CFG["text_lookahead"],
            n_layers=5, n_heads=4, window_size=CFG["swa_window"],
        ).to(dev)
        mask = torch.arange(_t_ac, device=dev)[None, :] < torch.tensor([_t_ac, 43, 19, 3], device=dev)[:, None]
        xb = torch.randn(4, _t_ac, 256, device=dev) * mask[:, :, None].float()
        with torch.no_grad():
            with _ac():
                y_par, y_seq = bb.forward(xb, mask=mask), bb._forward_sequential(xb, mask=mask)
            valid = mask[:, :, None].expand_as(y_par)
            assert torch.isfinite(y_par[valid]).all(), "E3 non-finite output under autocast"
            e3_rel = (y_par.float() - y_seq.float()).abs().max().item() / (y_par.float()[valid].abs().max().item() + 1e-6)
            assert e3_rel < 0.1, f"E3 parallel/sequential drift under autocast too large: {e3_rel:.3f}"
        print(f"  [PASS] {'Autocast Precision':26s} | dtype={amp_name} | Aligner Δ={al_diff:.1e} | log_f0 on {amp_name}={on_amp_grid:.1%} | E3 par/seq rel={e3_rel:.3f}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_mm
        torch.backends.cudnn.allow_tf32 = tf32_cudnn


def run_architecture_and_streaming_tests():
    print("=" * 72)
    print("前端音系 & 主力 E3 长流式局部 RoPE & 零前瞻膨胀 & 谐波源因果声码器 & autocast 精度硬门禁")
    print("=" * 72)
    run_frontend_phonology_tests()
    run_chunk_attn_parallel_and_long_stream_tests()
    run_autocast_precision_tests()

    # 门禁检查：默认训练只跑 EXPERIMENTS ([E3])，但门禁对保留代码也做快速验证防止归档代码腐化
    gate_models = ALL_EXPERIMENTS if globals().get("SELFTEST", False) else EXPERIMENTS

    with torch.no_grad():
        T = max(96, CFG["swa_window"] + CFG["chunk_attn_size"] + 24)
        pids = torch.randint(4, FRONTEND.vocab_size, (1, T), dtype=torch.long)
        lids = torch.randint(0, 3, (1, T), dtype=torch.long)
        bids = torch.randint(0, 5, (1, T), dtype=torch.long)

        for exp_name, bb_type, lookahead in gate_models:
            la_first = CFG.get("text_first_lookahead", lookahead) if bb_type == "chunk_attn" else None
            m = AetherAcousticModel(
                vocab_size=FRONTEND.vocab_size, backbone_type=bb_type, d_model=CFG["d_model"],
                n_mels=CFG["n_mels"], k_left=CFG["k_left"], lookahead=lookahead,
                swa_window=CFG["swa_window"], chunk_size=CFG["chunk_attn_size"],
                frame_lookahead=CFG["frame_lookahead"], dropout=CFG["dropout_acoustic"],
                first_lookahead=la_first, effective_fmax=CFG.get("effective_fmax"),
            ).eval()
            infer_params = sum(p.numel() for n, p in m.named_parameters() if not n.startswith(("aligner.", "mel_coarse_out.", "align_aux_head."))) / 1e6
            mel_off, _, _, _ = m.infer_offline(pids, lids, boundary_ids=bids)
            if m.is_streaming:
                def _run_stream(step: int, empty_final: bool = False):
                    st = m.init_stream_state(1, device=pids.device, dtype=torch.float32)
                    chunks = []
                    for i in range(0, T, step):
                        mc, st = m.infer_stream_step(
                            pids[:, i:i+step], lids[:, i:i+step], st,
                            is_final=(i + step >= T and not empty_final),
                            boundary_chunk=bids[:, i:i+step],
                        )
                        if mc.shape[-1] > 0:
                            chunks.append(mc)
                    if empty_final:
                        mc, st = m.infer_stream_step(pids[:, :0], lids[:, :0], st, is_final=True, boundary_chunk=bids[:, :0])
                        if mc.shape[-1] > 0:
                            chunks.append(mc)
                    return torch.cat(chunks, dim=-1)

                mel_str = _run_stream(CFG["stream_text_chunk"], False)
                diff = (mel_off - mel_str).abs().max().item()
                assert mel_str.shape == mel_off.shape and diff < 1e-4, f"{exp_name} streaming mismatch: {diff}"
                if bb_type == "chunk_attn":
                    mel_s1 = _run_stream(1, True)
                    diff = max(diff, (mel_off - mel_s1).abs().max().item())
                    assert mel_s1.shape == mel_off.shape and diff < 1e-4, f"{exp_name} step=1 streaming mismatch: {diff}"

                c_probe = 12
                cutoff = c_probe + lookahead
                pids_pert = pids.clone()
                pids_pert[:, cutoff:] = torch.randint(4, FRONTEND.vocab_size, (1, T - cutoff), dtype=torch.long)
                h_ref = m.encode_text(pids, lids, boundary_ids=bids)
                h_pert = m.encode_text(pids_pert, lids, boundary_ids=bids)
                leak = (h_ref[:, :c_probe] - h_pert[:, :c_probe]).abs().max().item()
                assert leak == 0.0, f"{exp_name} LOOKAHEAD EXPLOSION detected! leak={leak}"

                T_short = 31
                pids_b = torch.zeros(2, T, dtype=torch.long)
                lids_b = torch.zeros(2, T, dtype=torch.long)
                bids_b = torch.zeros(2, T, dtype=torch.long)
                pids_b[0], lids_b[0], bids_b[0] = pids[0], lids[0], bids[0]
                pids_b[1, :T_short], lids_b[1, :T_short], bids_b[1, :T_short] = pids[0, :T_short], lids[0, :T_short], bids[0, :T_short]
                tmask_b = torch.arange(T)[None, :] < torch.tensor([T, T_short])[:, None]
                h_batched = m.encode_text(pids_b, lids_b, text_mask=tmask_b, boundary_ids=bids_b)
                h_single = m.encode_text(pids[:, :T_short], lids[:, :T_short], boundary_ids=bids[:, :T_short])
                pad_diff = (h_batched[1, :T_short] - h_single[0]).abs().max().item()
                assert pad_diff < 1e-4, f"{exp_name} batched padding mismatch: {pad_diff}"

                if bb_type == "chunk_attn":
                    x_all = m.embed_text(pids, lids, boundary_ids=bids)
                    st_c = m.backbone.init_state(1, x_all.device, x_all.dtype)
                    out_c = []
                    C_sz = CFG["chunk_attn_size"]
                    for s in range(0, T, C_sz):
                        cur_la = m.backbone.first_lookahead if s == 0 else lookahead
                        xc = x_all[:, s : min(T, s + C_sz)]
                        xl = x_all[:, min(T, s + C_sz) : min(T, s + C_sz + cur_la)]
                        hc, st_c = m.backbone.forward_committed_with_lookahead(xc, xl, st_c)
                        out_c.append(hc)
                    api_diff = (h_ref - torch.cat(out_c, dim=1)).abs().max().item()
                    assert api_diff < 1e-5, f"{exp_name} forward_committed_with_lookahead mismatch: {api_diff}"

                tag_role = "★ ACTIVE" if any(exp_name == x[0] for x in EXPERIMENTS) else "archived"
                print(f"  [PASS] {exp_name:26s} | {tag_role:8s} | {infer_params:.2f}M | Stream: {diff:.2e} | Leak: 0.0")
            else:
                print(f"  [PASS] {exp_name:26s} | archived | {infer_params:.2f}M | (Offline Reference)")

        # 验证连续相位谐波源-滤波器因果声码器 CausalVocosLite (a10)：空洞 ConvNeXt + 48 阶因果啁啾 STFT 谐波载波 + 首包/稳态动态切块等价性
        # 固定门禁抽样种子：令 selftest / 训练 / 诊断各入口评估同一组 (声码器权重, Mel) 抽样，门禁数值可复现（此前随入口的 RNG 消耗量而异）
        torch.manual_seed(42)
        voc = CausalVocosLite(
            n_mels=CFG["n_mels"], dim=CFG["vocoder_dim"], n_fft=CFG["n_fft"], hop_length=CFG["hop_length"],
            lookahead=CFG["vocoder_lookahead"], sample_rate=CFG["sample_rate"],
            n_harmonics=CFG["vocoder_n_harmonics"], use_chirp=CFG["vocoder_chirp"],
            osc_mode=CFG["vocoder_osc_mode"], head_mode=CFG["vocoder_head_mode"],
            ffn_mult=CFG["vocoder_ffn_mult"],
        ).eval()
        voc.set_mel_stats(torch.linspace(-7.0, -3.0, CFG["n_mels"]), torch.linspace(1.5, 2.5, CFG["n_mels"]))
        mel_dummy = torch.randn(1, CFG["n_mels"], 67) * 2.0 - 5.0
        wav_off = voc(mel_dummy)

        def _stream_voc_diff(chunk_plan, empty_final: bool):
            vst = voc.init_state(1, device=mel_dummy.device, dtype=torch.float32)
            w_chunks = []
            pos, ci = 0, 0
            while pos < 67:
                step = chunk_plan[min(ci, len(chunk_plan) - 1)]
                ci += 1
                wc, vst = voc.forward_step(mel_dummy[:, :, pos : pos + step], vst, is_final=(pos + step >= 67 and not empty_final))
                if wc.shape[-1] > 0:
                    w_chunks.append(wc)
                pos += step
            if empty_final:
                wc, vst = voc.forward_step(mel_dummy[:, :, :0], vst, is_final=True)
                if wc.shape[-1] > 0:
                    w_chunks.append(wc)
            wav_str = torch.cat(w_chunks, dim=-1)
            assert wav_str.shape == wav_off.shape
            diff = (wav_off - wav_str).abs()
            return diff.max().item(), diff.pow(2).mean().sqrt().item()

        d1_max, d1_rms = _stream_voc_diff([CFG["stream_mel_first_chunk"], CFG["stream_mel_chunk"]], False)
        d2_max, d2_rms = _stream_voc_diff([1], True)
        vdiff, vrms = max(d1_max, d2_max), max(d1_rms, d2_rms)
        # 1) 固定同 f0 校验谐波载波与梯形相位积分逐位零误差（排除 fp32 Conv1d 1e-6 舍入经 24 阶谐波积分放大后的微小相移）
        _x0 = voc._norm_input(mel_dummy)
        _h0 = voc.norm_in(voc.embed(_x0).transpose(1, 2))
        _, _hs_off, _f0_0, _uv_0 = voc.harm_source(_h0)
        _phi_s = torch.zeros(1, 1, dtype=torch.float64)
        _pf0_s = torch.full((1, 1), -1.0, dtype=torch.float64)
        _raw_r_0 = voc.harm_source.tilt_head(_h0.float()) if voc.harm_source.osc_mode == "closed_form" else None
        _hs_list = []
        for _ti in range(_f0_0.shape[1]):
            _rr_i = _raw_r_0[:, _ti:_ti+1] if _raw_r_0 is not None else None
            _, _hs_c, _phi_s, _pf0_s = voc.harm_source._oscillate(_f0_0[:, _ti:_ti+1], _uv_0[:, _ti:_ti+1], torch.float32, phi_init=_phi_s, prev_f0=_pf0_s, raw_r=_rr_i)
            _hs_list.append(_hs_c)
        # a11 closed_form：CPU 上 sigmoid 批量(向量化)与单帧(标量)路径相差 <=1 ulp，经 pow(r, k_int) 与闭式分母 |1 - r e^{iθ}|^2 放大后，
        # 载波谱绝对误差随 f0/倾斜抽样在 0 ~ 1.2e-4 间波动（相位积分本身 fp32 逐位一致），故按载波峰值相对误差判定：
        # 全工作区间 600 组随机抽样最坏相对误差 3.8e-6，门限 2e-5 (~-94 dB) 留 5x 余量；旧绝对门限 5e-6 对任意抽样约 1/3 概率误报。
        hs_exact_diff = (_hs_off - torch.cat(_hs_list, dim=1)).abs().max().item()
        _hs_absmax = _hs_off.abs().max().item()
        assert hs_exact_diff < max(5e-6, 2e-5 * _hs_absmax), f"Harmonic STFT carrier streaming mismatch (same f0): {hs_exact_diff:.2e} vs |spec|max {_hs_absmax:.2f}"
        # 2) 端到端声码器流式等价：固定同 f0 的载波相对误差 < 2e-5 已锁定零流式 Bug；
        #    端到端路径允许 FP32 Conv1d 1e-6 舍入经 50-80 阶全奈奎斯特谐波积分放大的微量相移 (RMS < 3e-4, max < 5e-3, SNR > 50 dB)
        assert vrms < 3e-4 and vdiff < 5e-3, f"Vocoder Harmonic+OLA mismatch: max={vdiff:.2e}, rms={vrms:.2e} (d1={d1_max:.2e}/{d1_rms:.2e}, d2={d2_max:.2e}/{d2_rms:.2e})"

        # a9/a11 硬门禁：验证谐波 STFT 载波在单位滤波器下满足精确 Hann² COLA（零 93.75 Hz 帧率纹波）
        hs_test = voc.harm_source
        f0_const = torch.full((1, 48), math.log(237.0), dtype=torch.float32)
        uv_const = torch.full((1, 48), 20.0, dtype=torch.float32)
        _, hspec_c, _, _ = hs_test._oscillate(f0_const, uv_const, torch.float32)
        fr_c = torch.fft.irfft(hspec_c, n=CFG["n_fft"], dim=-1) * voc.head.window[None, None, :]
        pad_c = CFG["n_fft"] - CFG["hop_length"]
        tl_c = 48 * CFG["hop_length"] + pad_c
        o_c = F.fold(fr_c.transpose(1, 2), (1, tl_c), (1, CFG["n_fft"]), stride=(1, CFG["hop_length"])).reshape(tl_c)
        e_c = F.fold((voc.head.window ** 2).view(1, CFG["n_fft"], 1).expand(1, CFG["n_fft"], 48), (1, tl_c), (1, CFG["n_fft"]), stride=(1, CFG["hop_length"])).reshape(tl_c)
        w_cola = o_c[CFG["n_fft"] // 2 : CFG["n_fft"] // 2 + 48 * CFG["hop_length"]] / e_c[CFG["n_fft"] // 2 : CFG["n_fft"] // 2 + 48 * CFG["hop_length"]].clamp(min=1e-6)
        f0_real = float(torch.exp(f0_const[0, 0]).double().item())
        phi0_c = float((f0_real * CFG["hop_length"] / CFG["sample_rate"]) % 1.0)
        t_ref = torch.arange(48 * CFG["hop_length"], dtype=torch.float64) / float(CFG["sample_rate"])
        w_exact = torch.zeros_like(w_cola)
        nyq_lim_c = 0.45 * float(CFG["sample_rate"])
        if hs_test.osc_mode == "closed_form":
            alpha_ref = 0.24
            r_ref = min(0.968, max(0.70, math.exp(-alpha_ref * (f0_real / 1000.0))))
            k_real_c = max(1.0, nyq_lim_c / f0_real)
            k_int_c = int(math.floor(k_real_c))
            k_frac_c = k_real_c - k_int_c
            p2_c = 0.0
            for h_ord in range(1, k_int_c + 1):
                a_h = r_ref ** h_ord
                w_exact = w_exact + a_h * torch.cos(2.0 * math.pi * h_ord * (phi0_c + f0_real * t_ref)).float()
                p2_c += 0.5 * (a_h ** 2)
            a_top = k_frac_c * (r_ref ** (k_int_c + 1))
            w_exact = w_exact + a_top * torch.cos(2.0 * math.pi * (k_int_c + 1) * (phi0_c + f0_real * t_ref)).float()
            p2_c += 0.5 * (a_top ** 2)
            w_exact = w_exact / math.sqrt(p2_c + 1e-8) * 0.11
        else:
            for h_ord in range(1, hs_test.n_harmonics + 1):
                nyq_w = max(0.0, min(1.0, (nyq_lim_c - f0_real * h_ord) / 500.0)) if hs_test.use_chirp else (1.0 if f0_real * h_ord < nyq_lim_c else 0.0)
                w_exact = w_exact + (hs_test.harm_amps[h_ord - 1] * nyq_w) * torch.cos(2.0 * math.pi * h_ord * (phi0_c + f0_real * t_ref)).float()
        cola_err = (w_cola[1024:-1024] - w_exact[1024:-1024]).abs().max().item()
        assert cola_err < 1e-4, f"Harmonic STFT COLA error too large: {cola_err:.2e}"

        # a10 硬门禁：验证汉语四声陡降 (350->170 Hz / 25 帧) 下 48 阶因果啁啾载波的 OLA 相位一致性 > 0.90（a9 常频曾跌至 0.67）
        f0_glide = torch.log(torch.linspace(350.0, 170.0, 28, dtype=torch.float32)).unsqueeze(0)
        uv_glide = torch.full((1, 28), 20.0, dtype=torch.float32)
        _, hspec_gl, _, _ = hs_test._oscillate(f0_glide, uv_glide, torch.float32)
        x_gl_raw = torch.fft.irfft(hspec_gl, n=CFG["n_fft"], dim=-1)
        fr_gl = x_gl_raw * voc.head.window[None, None, :]
        tl_gl = 28 * CFG["hop_length"] + pad_c
        o_gl = F.fold(fr_gl.transpose(1, 2), (1, tl_gl), (1, CFG["n_fft"]), stride=(1, CFG["hop_length"])).reshape(tl_gl)
        e_gl = F.fold((voc.head.window ** 2).view(1, CFG["n_fft"], 1).expand(1, CFG["n_fft"], 28), (1, tl_gl), (1, CFG["n_fft"]), stride=(1, CFG["hop_length"])).reshape(tl_gl)
        i_gl = F.fold((x_gl_raw ** 2).transpose(1, 2), (1, tl_gl), (1, CFG["n_fft"]), stride=(1, CFG["hop_length"])).reshape(tl_gl)
        sl_gl = slice(CFG["n_fft"] // 2 + 4 * CFG["hop_length"], CFG["n_fft"] // 2 + 24 * CFG["hop_length"])
        glide_ola_coh = float(((o_gl[sl_gl] ** 2) / e_gl[sl_gl].clamp(min=1e-6)).sum() / i_gl[sl_gl].sum().clamp(min=1e-6))
        assert glide_ola_coh > 0.90, f"BUG: Chirp harmonic glide OLA coherence too low: {glide_ola_coh:.4f}"

        # 验证 3 通道复数差分 SpecDisc 与 PeriodDisc 输出全有限
        disc = LiteVocoderDiscriminator().eval()
        ro, fo, _, _ = disc(wav_off, wav_off)
        assert len(ro) == 8 and all(torch.isfinite(r).all() for r in ro)

        # a8 硬门禁 1a：Forward-Sum 能量地形检验（在 T=39, F=387 上，稀疏锚点捷径的 CTC loss 必须严格远高于均匀对角线！）
        enc_gate = AlignmentEncoder()
        assert not hasattr(enc_gate, "_sinusoidal_pos"), "AlignmentEncoder must not inject absolute pos_pe"
        tl_g, ml_g = torch.tensor([39]), torch.tensor([387])
        p_gate = build_beta_binomial_log_prior(tl_g, ml_g, 39, 387, scaling=1.0)
        s_unif = torch.zeros(1, 387, 39)
        s_anch = torch.full((1, 387, 39), -enc_gate.scale)
        s_anch[:, :, [0, 1, 9, 19, 27, 35, 38]] = enc_gate.scale
        lp_unif = F.log_softmax(s_unif, dim=-1) + enc_gate.prior_weight * p_gate
        lp_anch = F.log_softmax(s_anch, dim=-1) + enc_gate.prior_weight * p_gate
        ctc_unif = forward_sum_loss(lp_unif, tl_g, ml_g).item()
        ctc_anch = forward_sum_loss(lp_anch, tl_g, ml_g).item()
        assert ctc_anch > ctc_unif + 2.0, f"BUG: sparse-anchor shortcut ({ctc_anch:.2f}) not penalized over uniform ({ctc_unif:.2f})!"

        # a11/a11.1 额外硬门禁：结构性 DC/Nyquist 零泄漏（free_a11 与 physics_a11）+ physics_a11 最小相位基底严格因果性
        if voc.head.head_mode in ("free_a11", "physics_a11"):
            if voc.head.head_mode == "physics_a11":
                _pm_b = voc.head.phi_fused[:, : voc.head.n_bins].numpy()
                _pp_b = voc.head.phi_fused[:, voc.head.n_bins :].numpy()
                _ceps_chk = np.fft.irfft(_pm_b[12] + 1j * _pp_b[12], n=CFG["n_fft"])
                assert float(np.sum(_ceps_chk[CFG["n_fft"] // 2 + 1 :] ** 2)) < 1e-10, "BUG: phi_min cepstrum is not causal!"
                _w_vt = np.cos(np.linspace(0.0, 3.0 * np.pi, _pm_b.shape[0]))
                _lm_vt, _ph_vt = _w_vt @ _pm_b, _w_vt @ _pp_b
                _ir_p = np.fft.irfft(np.exp(_lm_vt + 1j * _ph_vt), n=CFG["n_fft"])
                _ir_m = np.fft.irfft(np.exp(_lm_vt - 1j * _ph_vt), n=CFG["n_fft"])
                _anti_p = float(np.sum(_ir_p[CFG["n_fft"] // 2 + 1 :] ** 2))
                _anti_m = float(np.sum(_ir_m[CFG["n_fft"] // 2 + 1 :] ** 2))
                assert _anti_p < 1e-6 and _anti_p < 0.01 * _anti_m, f"BUG: phi_min sign/causality failed! anti+={_anti_p:.2e} anti-={_anti_m:.2e}"
            _h_dc = torch.complex(torch.randn(1, 8, voc.head.n_bins), torch.randn(1, 8, voc.head.n_bins))
            _fr_dc, _aux_dc = voc.head._frames_to_time(
                torch.randn(1, 8, CFG["vocoder_dim"]), harm_spec=_h_dc, return_aux=True, uv_prob=torch.full((1, 8), 0.7)
            )
            assert torch.isfinite(_fr_dc).all(), f"BUG: non-finite {voc.head.head_mode} output frame!"
            assert float(_aux_dc["dc_nyq_max"].item()) == 0.0, f"BUG: DC/Nyquist non-zero leak = {_aux_dc['dc_nyq_max'].item():.2e}!"
            assert float(voc.head.dc_nyq_mask[..., 0].item()) == 0.0 and float(voc.head.dc_nyq_mask[..., -1].item()) == 0.0
        print(f"  [PASS] {'CausalVocosLite (a11.1)':26s} | ★ ACTIVE | {count_params_m(voc):.2f}M | OLA rms={vrms:.2e} | Carrier={hs_exact_diff:.1e} | COLA={cola_err:.2e} | GlideCoh={glide_ola_coh:.3f}")

    # a8 硬门禁 1b：零声学信息梯度自愈检验（纯随机偏置在 forward_sum_loss 梯度下降 60 步后必须自愈回对角线，绝不坍缩成稀疏锚点！）
    torch.manual_seed(42)
    tl_h, ml_h = torch.tensor([25]), torch.tensor([240])
    p_heal = build_beta_binomial_log_prior(tl_h, ml_h, 25, 240, scaling=1.0)
    tok_bias = nn.Parameter(torch.randn(1, 1, 25) * 0.5)
    with torch.no_grad():
        lp0 = F.log_softmax(tok_bias.expand(1, 240, 25), dim=-1) + p_heal
        _, d0 = viterbi_monotonic_alignment(F.log_softmax(lp0, dim=-1), tl_h, ml_h)
        d1_init = (d0 == 1).float().mean().item()
    opt_h = torch.optim.Adam([tok_bias], lr=0.08)
    for _ in range(60):
        opt_h.zero_grad()
        lph = F.log_softmax(tok_bias.expand(1, 240, 25), dim=-1) + p_heal
        forward_sum_loss(lph, tl_h, ml_h).backward()
        opt_h.step()
    with torch.no_grad():
        lp1 = F.log_softmax(tok_bias.expand(1, 240, 25), dim=-1) + p_heal
        _, d1_fin_t = viterbi_monotonic_alignment(F.log_softmax(lp1, dim=-1), tl_h, ml_h)
        d1_fin = (d1_fin_t == 1).float().mean().item()
    assert d1_fin < 0.15 and d1_fin <= d1_init, f"BUG: Forward-Sum amplified random bias into anchor collapse! dur1: {d1_init:.1%} -> {d1_fin:.1%}"
    print(f"  [PASS] {'Aligner Anti-Collapse (a8)':26s} | ctc(anch={ctc_anch:.2f} > unif={ctc_unif:.2f}) | bias_heal dur1: {d1_init:.0%}->{d1_fin:.0%} | blank=-1.0")

    # a11 硬门禁 2：CausalHarmonicSource 梯度隔离 (pitch_out=0, tilt_head>0) + 物理头/正则/3通道 SpecDisc/2D MelPatchDisc 全零静音无 NaN + GT-F0 GTA
    voc_g = CausalVocosLite(
        n_mels=CFG["n_mels"], dim=CFG["vocoder_dim"], n_fft=CFG["n_fft"], hop_length=CFG["hop_length"],
        lookahead=CFG["vocoder_lookahead"], sample_rate=CFG["sample_rate"],
        n_harmonics=CFG["vocoder_n_harmonics"], use_chirp=CFG["vocoder_chirp"],
        osc_mode=CFG["vocoder_osc_mode"], head_mode=CFG["vocoder_head_mode"],
        ffn_mult=CFG["vocoder_ffn_mult"],
    ).train()
    voc_g.set_mel_stats(torch.linspace(-7.0, -3.0, CFG["n_mels"]), torch.linspace(1.5, 2.5, CFG["n_mels"]))
    mel_g = torch.randn(2, CFG["n_mels"], 32) * 2.0 - 5.0
    wav_g, vf0_g, _, haux_g = voc_g.forward_with_aux(mel_g, return_head_aux=True)
    l_phs_g, l_nreg_g = vocoder_head_reg_loss(haux_g, torch.ones(2, 32), n_fft=CFG["n_fft"], sample_rate=CFG["sample_rate"])
    (wav_g.pow(2).mean() + l_phs_g + l_nreg_g).backward()
    assert voc_g.harm_source.pitch_out.weight.grad is None, "BUG: waveform/GAN gradient leaked into pitch_out through _oscillate!"
    assert voc_g.harm_source.in_proj.weight.grad is not None and voc_g.harm_source.in_proj.weight.grad.abs().sum().item() > 0.0
    if voc_g.harm_source.osc_mode == "closed_form":
        assert voc_g.harm_source.tilt_head.weight.grad is not None and voc_g.harm_source.tilt_head.weight.grad.abs().sum().item() > 0.0
    if voc_g.head.head_mode == "physics_a11":
        assert voc_g.head.vt_head.weight.grad is not None and voc_g.head.vt_head.weight.grad.abs().sum().item() > 0.0
        assert voc_g.head.res_out.weight.grad is not None and voc_g.head.res_out.weight.grad.abs().sum().item() > 0.0
        assert voc_g.head.bap_head.weight.grad is not None and voc_g.head.bap_head.weight.grad.abs().sum().item() > 0.0
    else:
        assert voc_g.head.out.weight.grad is not None and voc_g.head.out.weight.grad.abs().sum().item() > 0.0
    voc_g.zero_grad()
    _, vf0_g2, _ = voc_g.forward_with_aux(mel_g)
    F.l1_loss(vf0_g2, torch.full_like(vf0_g2, 5.48)).backward()
    assert voc_g.harm_source.pitch_out.weight.grad is not None and voc_g.harm_source.pitch_out.weight.grad.abs().sum().item() > 0.0

    # 验证 multi_res_phase_loss / multi_res_stft_loss / 3 通道 SpecDisc 在全零静音与正常波形上梯度 100% 有限无 NaN
    y_zero = torch.zeros(2, 4096, requires_grad=True)
    y_tgt = torch.randn(2, 4096) * 0.1
    disc_g = LiteVocoderDiscriminator().train()
    _, fo_z, _, _ = disc_g(y_tgt, y_zero)
    l_chk = multi_res_stft_loss(y_zero, y_tgt) + multi_res_phase_loss(y_zero, y_tgt) + sum(f.pow(2).mean() for f in fo_z)
    l_chk.backward()
    assert torch.isfinite(l_chk) and torch.isfinite(y_zero.grad).all(), "NaN grad on all-zero silence in STFT/Phase/SpecDisc!"

    # 验证声学模型训练态 (dropout=0.1) + 深监督前反向有限 & GT-F0 对齐 GTA 导出
    m_tr = AetherAcousticModel(
        vocab_size=FRONTEND.vocab_size, backbone_type="chunk_attn", d_model=CFG["d_model"],
        n_mels=CFG["n_mels"], lookahead=8, swa_window=CFG["swa_window"],
        chunk_size=CFG["chunk_attn_size"], frame_lookahead=CFG["frame_lookahead"], dropout=CFG["dropout_acoustic"],
    ).train()
    _p = torch.randint(4, FRONTEND.vocab_size, (2, 16))
    _l = torch.ones(2, 16, dtype=torch.long)
    _b = torch.randint(0, 5, (2, 16))
    _tl = torch.tensor([16, 12])
    _ml = torch.tensor([96, 72])
    _mel = torch.randn(2, CFG["n_mels"], 96)
    _f0 = torch.randn(2, 96)
    _en = torch.randn(2, 96)
    _uv = (torch.rand(2, 96) > 0.3).float()
    _out = m_tr.forward_train(_p, _l, _tl, _mel, _f0, _en, _ml, step_ratio=0.7, boundary_ids=_b, uv_gt=_uv)
    _out["loss"].backward()
    assert torch.isfinite(_out["loss"]) and all(torch.isfinite(p.grad).all() for p in m_tr.parameters() if p.grad is not None)
    m_tr.eval()
    gta1 = m_tr.extract_gta_mel(_p, _l, _tl, _mel, _ml, boundary_ids=_b, f0_gt=_f0, uv_gt=_uv, energy_gt=_en)
    gta2 = m_tr.extract_gta_mel(_p, _l, _tl, _mel, _ml, boundary_ids=_b, f0_gt=_f0 + 1.5, uv_gt=_uv, energy_gt=_en)
    assert gta1.shape == _mel.shape and (gta1 - gta2).abs().max().item() > 1e-3, "extract_gta_mel ignored f0_gt!"
    # 验证 a10 2D MelPatchDiscriminator 前反向有限性、padding 严格掩码不变性与零静音无 NaN
    md_g = MelPatchDiscriminator().train()
    _mm_g = torch.arange(96)[None, :] < _ml[:, None]
    _m_real_a = _mel.clone(); _m_real_b = _mel.clone(); _m_real_b[1, :, 72:] = 999.0
    _m_fake = torch.zeros(2, CFG["n_mels"], 96, requires_grad=True)
    _ro_a, _fo_a, _rf_a, _ff_a = md_g(_m_real_a, _m_fake, mel_mask=_mm_g)
    _ro_b, _, _, _ = md_g(_m_real_b, _m_fake.detach(), mel_mask=_mm_g)
    assert all(torch.equal(a, b) for a, b in zip(_ro_a, _ro_b)), "BUG: MelPatchDiscriminator leaked padded frames!"
    # 分桶补零（默认 64 帧）与不补零的前向逐元素等价（容差内）：验证输出按原时间长度切片正确
    _md_np = MelPatchDiscriminator(pad_multiple=0).train(); _md_np.load_state_dict(md_g.state_dict())
    _ro_n, _fo_n, _rf_n, _ff_n = _md_np(_m_real_a, _m_fake.detach(), mel_mask=_mm_g)
    _flat = lambda ro, fo, rf, ff: ro + fo + [f for _l in rf for f in _l] + [f for _l in ff for f in _l]
    for _a, _b in zip(_flat(_ro_a, _fo_a, _rf_a, _ff_a), _flat(_ro_n, _fo_n, _rf_n, _ff_n)):
        assert _a.shape == _b.shape and torch.allclose(_a.float(), _b.float(), atol=1e-4, rtol=2e-2), "BUG: bucket-padded MelPatchDiscriminator differs from unpadded!"
    _l_md = sum(f.pow(2).mean() for f in _fo_a)
    _l_md.backward()
    assert torch.isfinite(_l_md) and torch.isfinite(_m_fake.grad).all(), "NaN grad on zero mel in MelPatchDiscriminator!"
    # 验证 vocoder_head_reg_loss 全零静音与全清音均无 NaN
    _z_aux = {"p_h": torch.zeros(2, 16, 513, requires_grad=True), "amp_n": torch.zeros(2, 16, 513, requires_grad=True), "harm_mag": torch.zeros(2, 16, 513)}
    _zp, _zn = vocoder_head_reg_loss(_z_aux, torch.zeros(2, 16))
    (_zp + _zn).backward()
    assert torch.isfinite(_zp) and torch.isfinite(_zn) and torch.isfinite(_z_aux["p_h"].grad).all() and torch.isfinite(_z_aux["amp_n"].grad).all()
    # 验证 a11 prosody_delta_std_loss 在全零掩码与正常轨迹上均有限无 NaN
    _pr_z = torch.zeros(2, 16, requires_grad=True)
    _pl_z, _ = prosody_delta_std_loss(_pr_z, torch.zeros(2, 16), torch.zeros(2, 16, dtype=torch.bool))
    _pl_z.backward()
    assert torch.isfinite(_pl_z) and torch.isfinite(_pr_z.grad).all(), "NaN grad in prosody_delta_std_loss on empty mask!"
    _grad_tag = "tilt/vt/bap" if voc_g.head.head_mode == "physics_a11" else ("tilt/head" if voc_g.harm_source.osc_mode == "closed_form" else "head")
    print(f"  [PASS] {'a11 Phys/Sink/XSA/GTA Gate':26s} | pitch grad=0 | {_grad_tag} grad>0 | MelDisc exact/bucket | delta_std finite | GTA OK")
    print("=" * 72)


run_architecture_and_streaming_tests()
if SELFTEST:
    print("[SelfTest] 前端音系、长流式局部 RoPE、零前瞻膨胀、谐波源因果声码器、autocast 精度及保留主干门禁全部通过，退出 --selftest 模式。")
    import sys as _sys
    _sys.exit(0)

# #############################################################################
# Cell 4: 数据下载与 v4 预处理
# #############################################################################
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download


def safe_extract_tar(archive_path: Path, dest_dir: Path, desc: str = "Extract"):
    """安全高速解压 tar / tar.bz2 / tar.gz：优先走本地 GNU tar（带断点进度、低内存），回退流式 tarfile(..., filter='data')"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_l = archive_path.name.lower()
    is_bz2 = name_l.endswith((".tar.bz2", ".tbz2", ".bz2"))
    is_gz = name_l.endswith((".tar.gz", ".tgz", ".gz"))

    use_gnu_tar = False
    if sys.platform != "win32" and shutil.which("tar"):
        try:
            ver_out = subprocess.check_output(["tar", "--version"], text=True, stderr=subprocess.STDOUT)
            use_gnu_tar = ("GNU tar" in ver_out)
        except Exception:
            use_gnu_tar = False

    if use_gnu_tar:
        cmd = ["tar", "--no-same-owner"]
        if is_bz2:
            bzip_prog = shutil.which("lbzip2") or shutil.which("pbzip2")
            cmd.append(f"--use-compress-program={bzip_prog}" if bzip_prog else "-j")
        elif is_gz:
            cmd.append("-z")
        cmd.extend([
            "--checkpoint=2500",
            "--checkpoint-action=echo=tar_checkpoint:%u",
            "-xf", str(archive_path),
            "-C", str(dest_dir),
        ])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last_err_lines = []
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if "tar_checkpoint:" in line:
                cnt = line.rsplit(":", 1)[-1]
                print(f"  [{desc}] 已解压 {cnt} 个归档块...", flush=True)
            elif line:
                last_err_lines.append(line)
                if len(last_err_lines) > 10:
                    last_err_lines.pop(0)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"tar 解压失败 (exit={rc}): {' | '.join(last_err_lines)}")
        return

    rmode = "r|bz2" if is_bz2 else ("r|gz" if is_gz else ("r|" if name_l.endswith(".tar") else "r|*"))
    extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
    with tarfile.open(archive_path, rmode) as tf:
        tf.extractall(dest_dir, **extract_kwargs)


def _extract_possibly_drive_archive(storage_archive: Path, local_tmp_dir: Path, dest_dir: Path, desc: str):
    if IS_LOCAL or not _is_subpath(storage_archive, STORAGE_ROOT):
        safe_extract_tar(storage_archive, dest_dir, desc=desc)
        return
    staged = local_tmp_dir / storage_archive.name
    try:
        print(f"[Stage] 将云盘归档分块复制到本地 SSD 再解压: {storage_archive.name}", flush=True)
        copy_from_storage_to_local(storage_archive, staged)
        safe_extract_tar(staged, dest_dir, desc=desc)
    finally:
        staged.unlink(missing_ok=True)


def _extract_single_item(args):
    it, pids, lids, bids, feat_file_str, cfg_sub = args
    feat_file = Path(feat_file_str)
    if feat_file.exists():
        try:
            d = torch.load(feat_file, map_location="cpu", weights_only=False)
            if "boundary_ids" in d and "uv" in d:
                wav_t = decode_wav_tensor(d["wav"])
                dur_sec = float(wav_t.shape[0]) / cfg_sub["sample_rate"]
                return (
                    it, feat_file_str, dur_sec,
                    d["mel"].float().numpy(),
                    d["log_f0"].float().numpy(),
                    d["log_energy"].float().numpy(),
                    d["uv"].float().numpy(),
                    len(d["phoneme_ids"]), int(d["mel"].shape[-1]),
                )
        except Exception:
            pass
        feat_file.unlink(missing_ok=True)
    fb_dir = cfg_sub.get("audio_fallback_dir")
    if fb_dir and pids:
        fb_file = Path(fb_dir) / feat_file.name
        if fb_file.exists():
            try:
                old = torch.load(fb_file, map_location="cpu", weights_only=False)
                if "mel" in old and "uv" in old and "wav" in old and 4 <= len(pids) <= 240:
                    n_frames = int(old["mel"].shape[-1])
                    if n_frames >= len(pids) * 2:
                        wav_t = decode_wav_tensor(old["wav"])
                        dur_sec = float(wav_t.shape[0]) / cfg_sub["sample_rate"]
                        if cfg_sub["min_audio_sec"] <= dur_sec <= cfg_sub["max_audio_sec"]:
                            d = {
                                "utt_id": it["utt_id"],
                                "text": it["text"],
                                "phoneme_ids": torch.tensor(pids, dtype=torch.long),
                                "lang_ids": torch.tensor(lids, dtype=torch.long),
                                "boundary_ids": torch.tensor(bids, dtype=torch.long),
                                "mel": old["mel"],
                                "log_f0": old["log_f0"],
                                "log_energy": old["log_energy"],
                                "uv": old["uv"],
                                "wav": old["wav"],
                            }
                            atomic_torch_save(d, feat_file)
                            return (
                                it, feat_file_str, dur_sec,
                                d["mel"].float().numpy(),
                                d["log_f0"].float().numpy(),
                                d["log_energy"].float().numpy(),
                                d["uv"].float().numpy(),
                                len(pids), n_frames,
                            )
            except Exception:
                pass
    try:
        wav = load_and_normalize_wav(Path(it["wav_path"]), cfg_sub["sample_rate"])
    except Exception:
        return None
    dur_sec = len(wav) / cfg_sub["sample_rate"]
    if dur_sec < cfg_sub["min_audio_sec"] or dur_sec > cfg_sub["max_audio_sec"]:
        return None
    if len(pids) < 4 or len(pids) > 240:
        return None
    wav_t = torch.from_numpy(wav)
    with torch.no_grad():
        mel_t = MEL_EXTRACTOR(wav_t)
    n_frames = mel_t.shape[-1]
    if n_frames < len(pids) * 2:
        return None
    f0_np, e_np, uv_np = extract_f0_and_energy(wav, cfg_sub["sample_rate"], cfg_sub["hop_length"], n_frames)
    wav_i16 = torch.clamp(torch.round(wav_t * 32767.0), -32768, 32767).to(torch.int16)
    d = {
        "utt_id": it["utt_id"],
        "text": it["text"],
        "phoneme_ids": torch.tensor(pids, dtype=torch.long),
        "lang_ids": torch.tensor(lids, dtype=torch.long),
        "boundary_ids": torch.tensor(bids, dtype=torch.long),
        "mel": mel_t.to(torch.float16),
        "log_f0": torch.from_numpy(f0_np),
        "log_energy": torch.from_numpy(e_np),
        "uv": torch.from_numpy(uv_np),
        "wav": wav_i16,
    }
    atomic_torch_save(d, feat_file)
    return (it, feat_file_str, dur_sec, mel_t.to(torch.float32).numpy(), f0_np, e_np, uv_np, len(pids), int(n_frames))


def download_and_prepare_dataset(cfg):
    src = cfg["dataset_source"]
    _cache_ver = f"{DATASET_CACHE_VER}_{EN_G2P_VER}" if src in ("ljspeech", "custom_bilingual") else DATASET_CACHE_VER
    tag = f"{src}_{_cache_ver}_max{cfg['max_train_hours']}h"
    storage_raw_dir = STORAGE_ROOT / "datasets" / "raw"
    local_raw_dir = LOCAL_WORK / "data" / src
    # 所有档位共享同一个单样本特征池目录，避免 8h -> 20h 重复提取已有句子的特征！
    shared_feat_dir = LOCAL_WORK / "cache" / f"{src}_{_cache_ver}_pool"
    audio_fallback_dir = (LOCAL_WORK / "cache" / f"{src}_{DATASET_CACHE_VER}_pool") if _cache_ver != DATASET_CACHE_VER else None
    local_feat_dir = LOCAL_WORK / "cache" / tag
    local_manifest = local_feat_dir / "manifest.json"
    storage_shards_dir = STORAGE_ROOT / "datasets" / f"{tag}_shards"
    storage_shards_meta = storage_shards_dir / "shards_meta.json"

    local_raw_dir.mkdir(parents=True, exist_ok=True)
    shared_feat_dir.mkdir(parents=True, exist_ok=True)
    local_feat_dir.mkdir(parents=True, exist_ok=True)

    if local_manifest.exists():
        meta = json.loads(local_manifest.read_text(encoding="utf-8"))
        if meta.get("train") and Path(meta["train"][0]["feat_path"]).exists():
            print(f"[Cache Hit] 直接加载本地 {DATASET_CACHE_VER} 预处理特征集: {local_manifest} ({meta['total_hours']}h, train={meta['train_count']}, val={meta['val_count']})")
            save_progress_status("dataset", {"status": "cached_local", "hours": meta["total_hours"], "train": meta["train_count"], "val": meta["val_count"]})
            return meta

    if SYNC_FEATURES_TAR_TO_DRIVE and storage_shards_meta.exists():
        print(f"[Drive Feature Cache Hit] 发现云盘分片特征缓存，正在快速解压恢复: {storage_shards_dir}", flush=True)
        try:
            smeta = json.loads(storage_shards_meta.read_text(encoding="utf-8"))
            for s_info in tqdm(smeta.get("shards", []), desc="Restore Drive Shards", mininterval=1.0):
                shard_src = storage_shards_dir / s_info["name"]
                assert shard_src.exists(), f"Missing shard: {shard_src}"
                _extract_possibly_drive_archive(shard_src, LOCAL_WORK / "tmp_dl", shared_feat_dir.parent, desc=s_info["name"])
            if (STORAGE_ROOT / "datasets" / f"{tag}_manifest.json").exists():
                sync_file_to_storage(STORAGE_ROOT / "datasets" / f"{tag}_manifest.json", local_manifest)
            if local_manifest.exists():
                meta = json.loads(local_manifest.read_text(encoding="utf-8"))
                for split in ("train", "val"):
                    for e in meta[split]:
                        e["feat_path"] = str(shared_feat_dir / Path(e["feat_path"]).name)
                if meta.get("train") and Path(meta["train"][0]["feat_path"]).exists():
                    atomic_write_text(json.dumps(meta, ensure_ascii=False, indent=2), local_manifest)
                    print(f"[Restored] 秒恢复 {meta['total_hours']}h 预处理特征 (train={meta['train_count']}, val={meta['val_count']})")
                    return meta
        except Exception as e:
            print(f"[Warn] 云盘分片缓存恢复失败 ({e})，将改用原始数据集重新预处理。", flush=True)

    items = []
    if src == "bznsyp":
        archive_path = storage_raw_dir / "BZNSYP.tar.bz2"
        marker = local_raw_dir / ".extracted"
        if marker.exists():
            has_txt = bool(list(local_raw_dir.rglob("*000001-010000.txt")))
            has_wav = any(p.is_dir() for p in local_raw_dir.rglob("Wave"))
            if not (has_txt and has_wav):
                marker.unlink(missing_ok=True)

        if not marker.exists():
            dl_dir = storage_raw_dir if IS_LOCAL else (LOCAL_WORK / "tmp_dl")
            dl_dir.mkdir(parents=True, exist_ok=True)
            extracted_ok = False
            if archive_path.exists() and archive_path.stat().st_size > 100_000_000:
                print(f"[Cache Hit] 复用原始压缩包: {archive_path}", flush=True)
                try:
                    _extract_possibly_drive_archive(archive_path, dl_dir, local_raw_dir, desc="BZNSYP")
                    extracted_ok = True
                except Exception as e:
                    print(f"[Warn] 已有压缩包解压失败 ({e})，将重新下载...", flush=True)
                    shutil.rmtree(local_raw_dir, ignore_errors=True)
                    local_raw_dir.mkdir(parents=True, exist_ok=True)
            if not extracted_ok:
                print(f"[Download] 从 HuggingFace 下载标贝 BZNSYP (12h) 到本地目录 {dl_dir} ...", flush=True)
                dl_path = Path(hf_hub_download(
                    repo_id="openspeech/BZNSYP", filename="BZNSYP.tar.bz2",
                    repo_type="model", local_dir=str(dl_dir),
                ))
                print(f"[Extract] 解压 BZNSYP 到 {local_raw_dir} ...", flush=True)
                safe_extract_tar(dl_path, local_raw_dir, desc="BZNSYP")
                if CACHE_RAW_TO_DRIVE and not _same_path(dl_path, archive_path):
                    sync_file_to_storage(dl_path, archive_path)
                if not IS_LOCAL:
                    shutil.rmtree(dl_dir, ignore_errors=True)
            marker.touch()

        label_file = list(local_raw_dir.rglob("*000001-010000.txt"))[0]
        wav_dir = [p for p in local_raw_dir.rglob("Wave") if p.is_dir()][0]
        raw_bytes = label_file.read_bytes()
        try:
            lines = raw_bytes.decode("utf-8").splitlines()
        except UnicodeDecodeError:
            lines = raw_bytes.decode("gb18030", errors="ignore").splitlines()

        for i in range(0, len(lines) - 1, 2):
            line_txt, line_py = lines[i].strip(), lines[i + 1].strip()
            if not line_txt or "\t" not in line_txt:
                continue
            utt_id, text_with_prosody = line_txt.split("\t", 1)
            wav_path = wav_dir / f"{utt_id.strip()}.wav"
            if wav_path.exists():
                clean_text = re.sub(r"#[1-4]", "", text_with_prosody).strip()
                items.append({
                    "utt_id": utt_id.strip(),
                    "wav_path": str(wav_path),
                    "text": clean_text,
                    "text_with_prosody": text_with_prosody.strip(),
                    "line_py": line_py,
                })

    elif src == "ljspeech":
        archive_path = storage_raw_dir / "LJSpeech-1.1.tar.bz2"
        marker = local_raw_dir / ".extracted"
        if marker.exists() and not (local_raw_dir / "LJSpeech-1.1" / "metadata.csv").exists():
            marker.unlink(missing_ok=True)
        if not marker.exists():
            dl_dir = storage_raw_dir if IS_LOCAL else (LOCAL_WORK / "tmp_dl")
            dl_dir.mkdir(parents=True, exist_ok=True)
            extracted_ok = False
            if archive_path.exists() and archive_path.stat().st_size > 100_000_000:
                try:
                    _extract_possibly_drive_archive(archive_path, dl_dir, local_raw_dir, desc="LJSpeech")
                    extracted_ok = True
                except Exception:
                    shutil.rmtree(local_raw_dir, ignore_errors=True)
                    local_raw_dir.mkdir(parents=True, exist_ok=True)
            if not extracted_ok:
                dl_path = dl_dir / "LJSpeech-1.1.tar.bz2"
                tmp_part = dl_path.with_suffix(".bz2.part")
                url = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
                if shutil.which("wget"):
                    ret = subprocess.call(["wget", "-q", "--show-progress", "-O", str(tmp_part), url])
                    assert ret == 0 and tmp_part.exists(), "LJSpeech 下载失败"
                else:
                    import urllib.request
                    urllib.request.urlretrieve(url, str(tmp_part))
                os.replace(tmp_part, dl_path)
                safe_extract_tar(dl_path, local_raw_dir, desc="LJSpeech")
                if CACHE_RAW_TO_DRIVE and not _same_path(dl_path, archive_path):
                    sync_file_to_storage(dl_path, archive_path)
                if not IS_LOCAL:
                    shutil.rmtree(dl_dir, ignore_errors=True)
            marker.touch()

        lj_root = local_raw_dir / "LJSpeech-1.1"
        for line in (lj_root / "metadata.csv").read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            utt_id = parts[0]
            text = parts[2] if len(parts) >= 3 else parts[1]
            wav_path = lj_root / "wavs" / f"{utt_id}.wav"
            if wav_path.exists():
                items.append({"utt_id": utt_id, "wav_path": str(wav_path), "text": text, "text_with_prosody": None, "line_py": None})

    elif src == "custom_bilingual":
        custom_dir = STORAGE_ROOT / "datasets" / "custom_bilingual"
        meta_path = custom_dir / "metadata.csv"
        assert meta_path.exists(), f"请先将单音色双语数据放到 {custom_dir} (包含 metadata.csv 与 wavs/)"
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("|")
            if len(parts) < 2:
                continue
            utt_id, text = parts[0].strip(), parts[1].strip()
            wav_path = custom_dir / "wavs" / f"{utt_id}.wav"
            if wav_path.exists():
                items.append({"utt_id": utt_id, "wav_path": str(wav_path), "text": text, "text_with_prosody": None, "line_py": None})
    else:
        raise ValueError(f"Unsupported DATASET_SOURCE: {src}")

    # 仅对真正会走文本 G2P 的语料（无拼音标注 line_py）强校验 g2p_en：BZNSYP 走拼音标注不调用 g2p_en，不应被少量英文缩写误杀
    n_en_utts = sum(1 for it in items if it.get("line_py") is None and re.search(r"[A-Za-z]{2,}", it["text"]))
    if n_en_utts > 0:
        if FRONTEND.en_g2p() is None:
            if os.environ.get("AETHER_ALLOW_EN_FALLBACK", "0") == "1":
                print(f"[Warn] 已设置 AETHER_ALLOW_EN_FALLBACK=1：{n_en_utts} 句含英文文本将按字母拼读（发音不正确）。", flush=True)
            else:
                raise RuntimeError(
                    f"{n_en_utts}/{len(items)} 句训练文本含英文，但 g2p_en 不可用（原因见上方 [Warn]）。"
                    "逐字母回退会让英文数据失真，已中止预处理。请安装 g2p-en 与 nltk 数据"
                    "（cmudict / averaged_perceptron_tagger / averaged_perceptron_tagger_eng）；"
                    "确需接受字母级拼读时设置 AETHER_ALLOW_EN_FALLBACK=1。"
                )
        else:
            print(f"[Frontend] 英文 G2P 就绪（g2p_en），含英文文本 {n_en_utts} 句。", flush=True)

    # ★ 全档位固定独立验证集池：大数据集固定划出前 130 条候选池（跨 standard->full 零训练/验证泄漏），极小自定义集最多占 20%
    rng = random.Random(cfg["seed"])
    rng.shuffle(items)
    val_pool_sz = min(FIXED_VAL_UTTS + 30, max(1, len(items) // 5))
    val_cands = items[:val_pool_sz]
    train_pool = items[val_pool_sz:]

    max_train_sec = cfg["max_train_hours"] * 3600.0
    est_train_needed = min(len(train_pool), int(max_train_sec / 2.5) + 400)
    cand_items = val_cands + train_pool[:est_train_needed]

    cfg_sub = {k: cfg[k] for k in ("sample_rate", "hop_length", "min_audio_sec", "max_audio_sec")}
    if audio_fallback_dir is not None and audio_fallback_dir.exists():
        cfg_sub["audio_fallback_dir"] = str(audio_fallback_dir)
    tasks = []
    for is_val_cand, it in [(True, x) for x in val_cands] + [(False, x) for x in train_pool[:est_train_needed]]:
        feat_file_str = str(shared_feat_dir / f"{it['utt_id']}.pt")
        it_tagged = {**it, "_is_val_cand": is_val_cand}
        if it.get("text_with_prosody") is not None and it.get("line_py") is not None:
            # 韵律边界标注同时留在条目里：验证集句子评测时用与训练一致的标注边界（见 Cell 10）
            it_tagged["_bz_items"] = FRONTEND.parse_bznsyp_prosody(it["text_with_prosody"], it["line_py"])
        if Path(feat_file_str).exists():
            tasks.append((it_tagged, [], [], [], feat_file_str, cfg_sub))
        else:
            pids, lids, bids = FRONTEND.text_to_ids(it["text"], bznsyp_prosody_items=it_tagged.get("_bz_items"))
            tasks.append((it_tagged, pids, lids, bids, feat_file_str, cfg_sub))

    print(f"[Preprocess] 提取 24 kHz Mel+F0+UV+Energy（{DATASET_CACHE_VER}，候选 {len(tasks)} 条，训练目标上限 {cfg['max_train_hours']}h）...", flush=True)
    val_list, train_list = [], []
    train_sec = 0.0
    mel_sum = np.zeros(cfg["n_mels"], dtype=np.float64)
    mel_sq = np.zeros(cfg["n_mels"], dtype=np.float64)
    mel_cnt = 0
    f0_vals, e_vals = [], []
    target_val_cnt = min(cfg["val_utts"], FIXED_VAL_UTTS)

    def _consume(res):
        nonlocal train_sec, mel_cnt
        if res is None:
            return
        it, fpath, dur_sec, mel_np, f0_np, e_np, uv_np, n_ph, n_fr = res
        rec = {
            "utt_id": it["utt_id"], "text": it["text"], "feat_path": fpath,
            "dur_sec": dur_sec, "n_phonemes": int(n_ph), "n_frames": int(n_fr),
        }
        if it.get("_is_val_cand"):
            if len(val_list) < target_val_cnt:
                if it.get("_bz_items") is not None:
                    rec["bznsyp_prosody_items"] = [list(x) for x in it["_bz_items"]]
                val_list.append(rec)
            return
        if train_sec >= max_train_sec:
            return
        train_sec += dur_sec
        # 仅在训练集上统计归一化均值方差（零验证集统计泄漏）
        mel_f64 = np.asarray(mel_np, dtype=np.float64)
        mel_sum[:] += mel_f64.sum(axis=-1)
        mel_sq[:] += (mel_f64 ** 2).sum(axis=-1)
        mel_cnt += mel_f64.shape[-1]
        if uv_np.sum() > 0:
            f0_vals.append(f0_np[uv_np > 0.5])
        e_vals.append(e_np)
        train_list.append(rec)

    _dummy_wav = np.zeros(int(0.2 * cfg["sample_rate"]), dtype=np.float32)
    with torch.no_grad():
        _ = MEL_EXTRACTOR(torch.from_numpy(_dummy_wav))
    _ = extract_f0_and_energy(_dummy_wav, cfg["sample_rate"], cfg["hop_length"], 10)
    del _dummy_wav

    prev_threads = torch.get_num_threads()
    prep_workers = min(4 if IS_COLAB else 8, max(2, CPU_CORES // 2 if CPU_CORES >= 4 else CPU_CORES))
    try:
        torch.set_num_threads(1)
        pbar = tqdm(total=len(tasks), desc=f"Parallel Extract ({prep_workers}t)", mininterval=2.0)
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=prep_workers) as ex:
            batch_sz = 200
            for st in range(0, len(tasks), batch_sz):
                if len(val_list) >= target_val_cnt and train_sec >= max_train_sec:
                    break
                sub = tasks[st : st + batch_sz]
                for res in ex.map(_extract_single_item, sub):
                    _consume(res)
                    pbar.update(1)
                    done_cnt += 1
                if done_cnt % 600 == 0:
                    pbar.set_postfix(train_h=f"{train_sec/3600:.2f}/{cfg['max_train_hours']:.1f}", val=len(val_list))
                    trim_process_memory()
        pbar.close()
    finally:
        torch.set_num_threads(prev_threads)

    del tasks, cand_items, items
    trim_process_memory()

    mel_mean = (mel_sum / max(mel_cnt, 1)).astype(np.float32)
    mel_std = np.sqrt(np.maximum(mel_sq / max(mel_cnt, 1) - mel_mean ** 2, 1e-4)).astype(np.float32)
    all_f0 = np.concatenate(f0_vals) if f0_vals else np.array([5.3], dtype=np.float32)
    all_e = np.concatenate(e_vals) if e_vals else np.array([-3.0], dtype=np.float32)

    stats = {
        "mel_mean": mel_mean.tolist(),
        "mel_std": mel_std.tolist(),
        "f0_mean": float(np.mean(all_f0)),
        "f0_std": float(max(np.std(all_f0), 1e-3)),
        "e_mean": float(np.mean(all_e)),
        "e_std": float(max(np.std(all_e), 1e-3)),
    }

    total_hours = round((train_sec + sum(x["dur_sec"] for x in val_list)) / 3600.0, 3)
    meta = {
        "source": src,
        "cache_version": _cache_ver,
        "total_hours": total_hours,
        "train_hours": round(train_sec / 3600.0, 3),
        "train_count": len(train_list),
        "val_count": len(val_list),
        "stats": stats,
        "train": train_list,
        "val": val_list,
    }
    atomic_write_text(json.dumps(meta, ensure_ascii=False, indent=2), local_manifest)
    if not IS_LOCAL:
        sync_file_to_storage(local_manifest, STORAGE_ROOT / "datasets" / f"{tag}_manifest.json")
        if not _is_subpath(local_raw_dir, STORAGE_ROOT):
            shutil.rmtree(local_raw_dir, ignore_errors=True)

    if SYNC_FEATURES_TAR_TO_DRIVE and not storage_shards_meta.exists():
        print(f"[Backup] 将 {DATASET_CACHE_VER} 特征分片 (~250MB/片) 备份至 Google Drive ({storage_shards_dir})...", flush=True)
        try:
            storage_shards_dir.mkdir(parents=True, exist_ok=True)
            used_files = [Path(e["feat_path"]) for e in (val_list + train_list) if Path(e["feat_path"]).exists()]
            max_shard_bytes = 250 * 1024 * 1024
            shards, cur_group, cur_bytes = [], [], 0
            for fp in used_files:
                fsz = fp.stat().st_size
                if cur_group and cur_bytes + fsz > max_shard_bytes:
                    shards.append(cur_group); cur_group, cur_bytes = [], 0
                cur_group.append(fp); cur_bytes += fsz
            if cur_group:
                shards.append(cur_group)
            shard_records = []
            for idx, grp in enumerate(tqdm(shards, desc="Backup Shards to Drive", mininterval=1.0)):
                sname = f"part_{idx:03d}.tar"
                dst_shard = storage_shards_dir / sname
                if not (dst_shard.exists() and dst_shard.stat().st_size > 0):
                    tmp_shard = LOCAL_WORK / f"{tag}_{sname}"
                    with tarfile.open(tmp_shard, "w") as tf:
                        for fp in grp:
                            tf.add(fp, arcname=f"{shared_feat_dir.name}/{fp.name}")
                    sync_file_to_storage(tmp_shard, dst_shard)
                    tmp_shard.unlink(missing_ok=True)
                shard_records.append({"name": sname, "files": len(grp), "bytes": dst_shard.stat().st_size})
            meta_local = LOCAL_WORK / f"{tag}_shards_meta.json"
            atomic_write_text(json.dumps({"shards": shard_records, "total_files": len(used_files)}, indent=2), meta_local)
            sync_file_to_storage(meta_local, storage_shards_meta)
            meta_local.unlink(missing_ok=True)
        except Exception as e:
            print(f"[Backup Warn] 云盘特征分片备份未完成 ({e})，不影响当前训练。", flush=True)

    save_progress_status("dataset", {"status": "ready", "hours": meta["total_hours"], "train": len(train_list), "val": len(val_list)})
    print(f"[Ready] 有效训练语料 {train_sec/3600:.2f}h ({len(train_list)} 句) | 独立固定验证集 {len(val_list)} 句")
    return meta


DATASET_META = download_and_prepare_dataset(CFG)

# #############################################################################
# Cell 7: DataLoader
# #############################################################################
from torch.utils.data import Dataset, DataLoader

STATS = DATASET_META["stats"]
MEL_MEAN = torch.tensor(STATS["mel_mean"], dtype=torch.float32)[:, None]
MEL_STD = torch.tensor(STATS["mel_std"], dtype=torch.float32)[:, None]


def norm_mel(m): return (m - MEL_MEAN.to(m.device)) / MEL_STD.to(m.device)
def denorm_mel(m): return m * MEL_STD.to(m.device) + MEL_MEAN.to(m.device)


class AcousticDataset(Dataset):
    def __init__(self, entries, ram_cache: bool = None):
        self.entries = entries
        if ram_cache is None:
            ram_cache = bool(CFG.get("ram_cache", True)) and (len(entries) <= 15000) and (os.name != "nt" or CFG["num_workers"] == 0)
        self._cache = None
        if ram_cache and len(entries) > 0:
            cache = []
            for e in entries:
                d = torch.load(e["feat_path"], map_location="cpu", weights_only=False)
                pids = d["phoneme_ids"]
                bids = d["boundary_ids"] if "boundary_ids" in d else torch.zeros_like(pids)
                uv = d["uv"] if "uv" in d else torch.ones_like(d["log_f0"])
                cache.append((
                    pids, d["lang_ids"], bids,
                    ((d["mel"].float() - MEL_MEAN) / MEL_STD).half(),
                    ((d["log_f0"].float() - STATS["f0_mean"]) / STATS["f0_std"]).half(),
                    ((d["log_energy"].float() - STATS["e_mean"]) / STATS["e_std"]).half(),
                    uv.half(),
                ))
            self._cache = cache
            print(f"[RAM Cache] AcousticDataset 已预加载 {len(cache)} 条特征至内存 (FP16)", flush=True)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        if self._cache is not None:
            pids, lids, bids, mel_h, f0_h, e_h, uv_h = self._cache[idx]
            return {
                "phoneme_ids": pids, "lang_ids": lids, "boundary_ids": bids,
                "mel": mel_h.float(), "f0": f0_h.float(), "energy": e_h.float(), "uv": uv_h.float(),
            }
        d = torch.load(self.entries[idx]["feat_path"], map_location="cpu", weights_only=False)
        pids = d["phoneme_ids"]
        bids = d["boundary_ids"] if "boundary_ids" in d else torch.zeros_like(pids)
        uv = d["uv"].float() if "uv" in d else torch.ones_like(d["log_f0"].float())
        return {
            "phoneme_ids": pids,
            "lang_ids": d["lang_ids"],
            "boundary_ids": bids,
            "mel": (d["mel"].float() - MEL_MEAN) / MEL_STD,
            "f0": (d["log_f0"].float() - STATS["f0_mean"]) / STATS["f0_std"],
            "energy": (d["log_energy"].float() - STATS["e_mean"]) / STATS["e_std"],
            "uv": uv,
        }


def acoustic_collate(batch):
    B = len(batch)
    T_max = max(b["phoneme_ids"].shape[0] for b in batch)
    F_max = max(b["mel"].shape[-1] for b in batch)
    pids = torch.zeros(B, T_max, dtype=torch.long)
    lids = torch.zeros(B, T_max, dtype=torch.long)
    bids = torch.zeros(B, T_max, dtype=torch.long)
    t_lens = torch.zeros(B, dtype=torch.long)
    mels = torch.zeros(B, CFG["n_mels"], F_max, dtype=torch.float32)
    f0s = torch.zeros(B, F_max, dtype=torch.float32)
    es = torch.zeros(B, F_max, dtype=torch.float32)
    uvs = torch.zeros(B, F_max, dtype=torch.float32)
    m_lens = torch.zeros(B, dtype=torch.long)
    for i, b in enumerate(batch):
        t, f = b["phoneme_ids"].shape[0], b["mel"].shape[-1]
        pids[i, :t] = b["phoneme_ids"]; lids[i, :t] = b["lang_ids"]; bids[i, :t] = b["boundary_ids"]; t_lens[i] = t
        mels[i, :, :f] = b["mel"]; f0s[i, :f] = b["f0"]; es[i, :f] = b["energy"]; uvs[i, :f] = b["uv"]; m_lens[i] = f
    return pids, lids, bids, t_lens, mels, f0s, es, uvs, m_lens


def preload_vocoder_ram_cache(entries):
    """将声码器 (wav, mel, log_f0, uv) 压缩常驻内存，供 Stage 1/2 共享，消除磁盘随机 IO。"""
    cache = []
    for e in entries:
        d = torch.load(e["feat_path"], map_location="cpu", weights_only=False)
        uv = d["uv"] if "uv" in d else torch.ones_like(d["log_f0"])
        cache.append((d["wav"], d["mel"].half(), d["log_f0"].half(), uv.half()))
    print(f"[RAM Cache] VocoderDataset 已预加载 {len(cache)} 条音频与特征至内存 (共享 Stage1/2)", flush=True)
    return cache


class VocoderDataset(Dataset):
    """零 CPU-STFT 开销、逐样本对齐的声码器数据集：
    直接从缓存切片严格中心对齐的 (mel_seg, f0_seg, uv_seg, wav_seg)，并在 Stage 2 按 gta_prob 混入声学模型预测的 GTA Mel！"""

    def __init__(self, entries, seg_frames: int = 64, gta_dir: Path = None, gta_prob: float = 0.0, shared_cache=None):
        self.entries = entries
        self.seg_frames = seg_frames
        self.hop = CFG["hop_length"]
        self.seg_samples = seg_frames * self.hop
        self.gta_dir = gta_dir
        self.gta_prob = gta_prob
        self._cache = shared_cache
        self._gta_cache = None
        if shared_cache is not None and gta_dir is not None and gta_prob > 0.0:
            gc_list = []
            for e in entries:
                gp = gta_dir / f"{e['utt_id']}.pt"
                gc_list.append(torch.load(gp, map_location="cpu", weights_only=True).half() if gp.exists() else None)
            self._gta_cache = gc_list
            print(f"[RAM Cache] VocoderDataset 已预加载 {sum(x is not None for x in gc_list)} 条 GTA Mel 至内存", flush=True)

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, idx):
        entry = self.entries[idx]
        if self._cache is not None:
            wav_raw, mel_h, f0_h, uv_h = self._cache[idx]
            wav = decode_wav_tensor(wav_raw)
            mel_src = mel_h.float()
            if self._gta_cache is not None and self.gta_prob > 0.0 and random.random() < self.gta_prob:
                mg = self._gta_cache[idx]
                if mg is not None and mg.shape == mel_src.shape:
                    mel_src = mg.float()
            f0_full = f0_h.float()
            uv_full = uv_h.float()
        else:
            d = torch.load(entry["feat_path"], map_location="cpu", weights_only=False)
            wav = decode_wav_tensor(d["wav"])
            mel_src = d["mel"].float()
            if self.gta_dir is not None and self.gta_prob > 0.0 and random.random() < self.gta_prob:
                gta_path = self.gta_dir / f"{entry['utt_id']}.pt"
                if gta_path.exists():
                    mel_gta = torch.load(gta_path, map_location="cpu", weights_only=True).float()
                    if mel_gta.shape == mel_src.shape:
                        mel_src = mel_gta
            f0_full = d["log_f0"].float()
            uv_full = d["uv"].float() if "uv" in d else torch.ones_like(f0_full)
        n_f = min(mel_src.shape[-1], f0_full.shape[0], uv_full.shape[0])
        need_wav = n_f * self.hop
        if wav.shape[0] < need_wav:
            wav = F.pad(wav, (0, need_wav - wav.shape[0]))

        if n_f <= self.seg_frames:
            pad_f = self.seg_frames - n_f
            mel_seg = F.pad(mel_src[:, :n_f], (0, pad_f), mode="replicate") if n_f > 0 else torch.zeros(CFG["n_mels"], self.seg_frames)
            f0_seg = F.pad(f0_full[:n_f], (0, pad_f), value=float(STATS["f0_mean"]))
            uv_seg = F.pad(uv_full[:n_f], (0, pad_f), value=0.0)
            wav_seg = F.pad(wav[: n_f * self.hop], (0, pad_f * self.hop))
        else:
            st_f = random.randint(0, n_f - self.seg_frames)
            mel_seg = mel_src[:, st_f : st_f + self.seg_frames]
            f0_seg = f0_full[st_f : st_f + self.seg_frames]
            uv_seg = uv_full[st_f : st_f + self.seg_frames]
            wav_seg = wav[st_f * self.hop : (st_f + self.seg_frames) * self.hop]
        return mel_seg, f0_seg, uv_seg, wav_seg


class BucketBatchSampler:
    """按 Mel 帧长近似分桶（带 ±15% 随机扰动，每 epoch 重排）再随机打乱批次顺序。
    支持可选动态帧数预算 max_frames_budget：短中句自动放大每批样本数（不超过 max_batch_size），
    在严守最坏显存上限的同时把 8GB 显存上的平均吞吐提升 1.4x-1.7x。"""

    def __init__(self, entries, batch_size: int, drop_last: bool = True, seed: int = 42, jitter: float = 0.15,
                 max_frames_budget: int = 0, max_batch_size: int = 0):
        self.lengths = [int(e.get("n_frames", 1)) for e in entries]
        self.batch_size = max(1, int(batch_size))
        self.drop_last = drop_last
        self.seed = seed
        self.jitter = jitter
        self.max_frames_budget = max(0, int(max_frames_budget))
        self.max_batch_size = max(self.batch_size, int(max_batch_size)) if max_batch_size > 0 else self.batch_size
        self.epoch = 0
        self._est_batches = self._build_batches(random.Random(self.seed))

    def _build_batches(self, rng):
        noisy = [(l * (1.0 + rng.uniform(-self.jitter, self.jitter)), i) for i, l in enumerate(self.lengths)]
        noisy.sort(key=lambda x: x[0])
        order = [i for _, i in noisy]
        if self.max_frames_budget <= 0:
            batches = [order[k : k + self.batch_size] for k in range(0, len(order), self.batch_size)]
            if self.drop_last and len(batches) > 1 and len(batches[-1]) < self.batch_size:
                batches.pop()
            return batches
        batches, cur, cur_max = [], [], 0
        for idx in order:
            l = self.lengths[idx]
            nxt_max = l if l > cur_max else cur_max
            if cur and (len(cur) >= self.max_batch_size or nxt_max * (len(cur) + 1) > self.max_frames_budget):
                batches.append(cur)
                cur, cur_max = [idx], l
            else:
                cur.append(idx)
                cur_max = nxt_max
        if cur and (not self.drop_last or len(batches) == 0 or len(cur) >= max(2, self.batch_size // 2)):
            batches.append(cur)
        return batches

    @property
    def avg_batch_size(self) -> float:
        n_b = max(1, len(self._est_batches))
        n_s = sum(len(b) for b in self._est_batches)
        return float(n_s) / float(n_b)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        batches = self._build_batches(rng)
        rng.shuffle(batches)
        yield from batches

    def __len__(self):
        if self.max_frames_budget > 0:
            return max(1, len(self._est_batches))
        if self.drop_last and len(self.lengths) >= self.batch_size:
            return len(self.lengths) // self.batch_size
        return max(1, (len(self.lengths) + self.batch_size - 1) // self.batch_size)


# ==============================================================================
# 显存预算：按显存提前推算各阶段 batch size（预计峰值不超过 显存 x vram_cap_ratio，默认 90%）
# 系数为本机实测（RTX 5060 Laptop 8GB、bf16 autocast、PyTorch 分配器峰值预留量，单位 GiB）：
#   声学训练（含 MelGAN 判别器，按最长语句的最坏批次）：0.12 + bs * 2.1e-3 * 最长语句音素数
#     （实测每样本占用随语句长度线性增长；按音素数归一后 L12/W72 与 L8/W48 两个配置的系数相差 <5%，取较大者）
#   声学 GTA 导出（纯推理）：0.12 + bs * 0.023
#   声码器训练（分段定长，含编译判别器）：bs * 0.154
# 另加 PyTorch 分配器之外的占用（CUDA 上下文、cuDNN/cuBLAS 句柄、其他进程）：取实测值与 0.6 GiB 的较大者。
# 显式指定的 --batch-size / --vocoder-batch-size 始终优先，预计峰值超过上限时给出警告。
# ==============================================================================
VRAM_TOTAL_GIB = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0
VRAM_CAP_GIB = VRAM_TOTAL_GIB * float(CFG.get("vram_cap_ratio", 0.90))
# 各阶段 bs 上限（可用 AETHER_ACOUSTIC_BS_MAX / AETHER_VOCODER_BS_MAX 覆写）。步数按基准 bs 等比缩放，bs 越大更新次数越少：
# 声码器是 GAN 训练，过大的 bs 会把交替对抗步数砍得过少（bs=32/48 时 Stage 2 仅剩 10.5k/7k 步），默认上限锁定 16（保持 >=21k GAN 步）。
ACOUSTIC_BS_MAX = int(os.environ.get("AETHER_ACOUSTIC_BS_MAX", "256"))
VOCODER_BS_MAX = int(os.environ.get("AETHER_VOCODER_BS_MAX", "16"))
GTA_BS_MAX = ACOUSTIC_BS_MAX


def vram_overhead_gib():
    """PyTorch 分配器之外的显存占用：CUDA 上下文、cuDNN/cuBLAS 句柄，以及驱动能报告的其他进程占用。"""
    if not torch.cuda.is_available():
        return 0.0
    _free_b, _total_b = torch.cuda.mem_get_info()
    return max(0.6, (_total_b - _free_b) / 2**30 - torch.cuda.memory_reserved() / 2**30)


def fit_batch_size(per_sample: float, fixed: float, bs_max: int, name: str, bs_override: int = 0):
    """返回预计峰值不超过显存上限的最大 batch size（只取 2 的幂或 3x2 的幂：1,2,3,4,6,8,12,16,24,32,48,64...），并打印预计峰值。"""
    if not torch.cuda.is_available():
        return int(bs_override)
    _avail = VRAM_CAP_GIB - vram_overhead_gib() - fixed
    _raw = int(_avail / max(per_sample, 1e-6))
    _cands = [c for _k in range(0, 9) for c in (2 ** _k, 3 * 2 ** _k)]  # 2 的幂与 3x2 的幂
    _bs = int(max([c for c in _cands if c <= _raw and c <= bs_max] or [1]))
    if bs_override:
        _bs = int(bs_override)
    _est = fixed + _bs * per_sample + vram_overhead_gib()
    _warn = "" if _est <= VRAM_CAP_GIB + 1e-9 else f"  [WARN: 超过显存上限 {VRAM_CAP_GIB:.2f} GiB，可能 OOM]"
    print(f"[Batch Plan] {name}: bs={_bs}{'（显式指定）' if bs_override else ''} | 预计峰值 {_est:.2f} GiB / 上限 {VRAM_CAP_GIB:.2f} GiB（显存 {VRAM_TOTAL_GIB:.1f} GiB 的 {CFG.get('vram_cap_ratio', 0.90):.0%}）{_warn}", flush=True)
    return _bs


# 声学训练：若存在未完结断点且未显式指定 --batch-size，优先锁定断点记录的 batch_size 防显存波动漂移步数与 LR 日程；
# 否则以训练集中最长语句的帧数/音素数取保守上界推算最坏批次峰值（含 MelGAN 阶段）。
_ac_resume_bs = 0
if (not _bs_override) and EXPERIMENTS:
    _p_run_dir = STORAGE_ROOT / "runs" / f"{EXPERIMENTS[0][0]}_{CFG['acoustic_suffix']}"
    _p_latest, _p_best, _p_done = _p_run_dir / "latest.pt", _p_run_dir / "best.pt", _p_run_dir / ".done"
    if _p_latest.exists() and not (SKIP_IF_DONE and _p_done.exists() and _p_best.exists()):
        try:
            _p_ck = torch.load(_p_latest, map_location="cpu", weights_only=False)
            _ac_resume_bs = int((_p_ck.get("cfg") or {}).get("batch_size", 0) or 0)
            if _ac_resume_bs > 0:
                print(f"[Batch Plan] 检测到未完结声学断点 {_p_latest.name}，锁定断点 batch_size={_ac_resume_bs} 以保持总步数与学习率日程一致", flush=True)
        except Exception:
            _ac_resume_bs = 0
if torch.cuda.is_available():
    _longest = max(DATASET_META["train"], key=lambda _e: int(_e.get("n_frames", 1)))
    _long_frames = int(_longest.get("n_frames", 200))
    try:
        _long_phones = int(torch.load(_longest["feat_path"], map_location="cpu", weights_only=False)["phoneme_ids"].numel())
    except Exception:
        _long_phones = max(8, _long_frames // 9)
    _eff_long_phones = max(_long_phones, _long_frames // 9, 8)
    _ac_bs_req = int(_bs_override) if _bs_override else _ac_resume_bs
    _ac_bs = fit_batch_size(2.1e-3 * _eff_long_phones, 0.12, ACOUSTIC_BS_MAX, f"声学训练（含 MelGAN；最长语句 {_long_frames} 帧 / {_long_phones} 音素）", _ac_bs_req)
    _apply_acoustic_batch(max(1, min(_ac_bs, len(DATASET_META["train"]))))
    print(f"[Batch Plan] 声学训练步数: {CFG['acoustic_steps_eff']}（基准 bs={CFG['steps_ref_batch']} x {CFG['acoustic_steps']} 步，按 batch 等比缩放）", flush=True)
elif _ac_resume_bs > 0:
    _apply_acoustic_batch(max(1, min(_ac_resume_bs, len(DATASET_META["train"]))))


_ac_nw = CFG["num_workers"]
_val_nw = min(2, CFG["num_workers"])
_use_dyn_bs = bool(CFG.get("dynamic_batch", True)) and (_ac_resume_bs == 0) and (len(DATASET_META["train"]) >= CFG["batch_size"] * 2)
_dyn_budget = 0
_dyn_max_bs = CFG["batch_size"]
if _use_dyn_bs:
    _max_f_ds = max(int(_e.get("n_frames", 200)) for _e in DATASET_META["train"])
    _dyn_budget = int(CFG["batch_size"]) * _max_f_ds
    _dyn_max_bs = min(int(CFG["batch_size"]) * 3, ACOUSTIC_BS_MAX)
_train_sampler = BucketBatchSampler(
    DATASET_META["train"], batch_size=CFG["batch_size"], drop_last=True, seed=CFG["seed"],
    max_frames_budget=_dyn_budget, max_batch_size=_dyn_max_bs,
)
if _use_dyn_bs and _train_sampler.avg_batch_size > CFG["batch_size"] * 1.05:
    _avg_bs = _train_sampler.avg_batch_size
    CFG["acoustic_steps_eff"] = max(1, round(CFG["acoustic_steps"] * float(CFG["steps_ref_batch"]) / _avg_bs))
    print(f"[Dynamic Batch] 帧预算={_dyn_budget} (长句 bs={CFG['batch_size']}, 短句上限 {_dyn_max_bs}) -> 平均 bs={_avg_bs:.1f} | 有效步数={CFG['acoustic_steps_eff']}（样本总量恒定）", flush=True)
train_loader = DataLoader(
    AcousticDataset(DATASET_META["train"]),
    batch_sampler=_train_sampler,
    num_workers=_ac_nw, pin_memory=torch.cuda.is_available(),
    persistent_workers=(_ac_nw > 0), **({"prefetch_factor": 4} if _ac_nw > 0 else {}),
    collate_fn=acoustic_collate,
)
val_loader = DataLoader(
    AcousticDataset(DATASET_META["val"]),
    batch_size=min(16, max(1, len(DATASET_META["val"]))), shuffle=False,
    num_workers=_val_nw, persistent_workers=(_val_nw > 0), **({"prefetch_factor": 4} if _val_nw > 0 else {}),
    collate_fn=acoustic_collate,
)
print(f"Train batches/epoch: {len(train_loader)} | Val batches: {len(val_loader)}")
# ==============================================================================
# 7b. 单步耗时分解（--profile-steps N）：定位数据/前向/对齐/反向各占多少
# ==============================================================================
def _acc_store(acc, k, dt):
    acc[k] = acc.get(k, 0.0) + dt


def _run_step_profile():
    if PROFILE_STEPS <= 0:
        return
    exp_name, bb_type, la = EXPERIMENTS[0]
    model = AetherAcousticModel(
        vocab_size=FRONTEND.vocab_size, backbone_type=bb_type, d_model=CFG["d_model"],
        n_mels=CFG["n_mels"], k_left=CFG["k_left"], lookahead=la,
        swa_window=CFG["swa_window"], chunk_size=CFG["chunk_attn_size"],
        frame_lookahead=CFG["frame_lookahead"],
        first_lookahead=(CFG.get("text_first_lookahead", la) if bb_type == "chunk_attn" else None),
        effective_fmax=CFG.get("effective_fmax"),
        num_sinks=int(CFG.get("chunk_num_sinks", 2)),
        use_xsa=bool(CFG.get("chunk_use_xsa", True)),
    ).to(DEVICE).train()
    opt = _make_adamw(model.parameters(), lr=CFG["lr_acoustic"])
    pids_all, lids_all, bids_all, tl_all, mels_all, f0_all, e_all, uv_all, ml_all = next(iter(train_loader))
    acc, n_warm = {}, 2
    for it in range(PROFILE_STEPS + n_warm):
        if it == n_warm:
            acc = {}
        t0 = time.perf_counter()
        pids, lids, bids, t_lens = pids_all.to(DEVICE), lids_all.to(DEVICE), bids_all.to(DEVICE), tl_all.to(DEVICE)
        mels, f0s, es, uvs, m_lens = mels_all.to(DEVICE), f0_all.to(DEVICE), e_all.to(DEVICE), uv_all.to(DEVICE), ml_all.to(DEVICE)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        _acc_store(acc, "h2d", time.perf_counter() - t0)
        opt.zero_grad(set_to_none=True)
        tf0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            out = model.forward_train(pids, lids, t_lens, mels, f0s, es, m_lens, step_ratio=0.5, boundary_ids=bids, uv_gt=uvs)
            loss = out["loss"]
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        _acc_store(acc, "fwd(含对齐)", time.perf_counter() - tf0)
        tb0 = time.perf_counter()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        _acc_store(acc, "bwd+opt", time.perf_counter() - tb0)
        _acc_store(acc, "e2e", time.perf_counter() - t0)
    n = max(1, PROFILE_STEPS)
    print(f"[Profile] model={exp_name} batch={pids.shape[0]} T={pids.shape[1]} F={mels.shape[-1]} | 每步平均耗时 ({n / max(acc['e2e'], 1e-6):.2f} it/s):")
    for k in ("h2d", "fwd(含对齐)", "bwd+opt", "e2e"):
        print(f"  {k:12s}: {acc[k] / n * 1000:8.1f} ms")
    if bb_type == "chunk_attn":
        text_mask = torch.arange(pids.shape[1], device=pids.device)[None, :] < t_lens[:, None]
        x_in = model.embed_text(pids, lids, text_mask, boundary_ids=bids).detach()
        def _bench_bb(fn, runs=5):
            for _ in range(2):
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                    fn(x_in, mask=text_mask).sum().backward()
            model.backbone.zero_grad(set_to_none=True)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_b = time.perf_counter()
            for _ in range(runs):
                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                    fn(x_in, mask=text_mask).sum().backward()
                model.backbone.zero_grad(set_to_none=True)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            return (time.perf_counter() - t_b) / runs * 1000.0
        ms_par = _bench_bb(model.backbone.forward)
        ms_seq = _bench_bb(model.backbone._forward_sequential)
        print(f"  {'bb(parallel)':14s}: {ms_par:8.1f} ms  (fwd+bwd)")
        print(f"  {'bb(seq_ref)':14s}: {ms_seq:8.1f} ms  (fwd+bwd) -> backbone 提速 {ms_seq / max(ms_par, 1e-6):.2f}x")
    with torch.no_grad():
        text_mask = torch.arange(pids.shape[1], device=pids.device)[None, :] < t_lens[:, None]
        mel_mask = torch.arange(mels.shape[-1], device=pids.device)[None, :] < m_lens[:, None]
        x_emb = model.embed_text(pids, lids, text_mask, boundary_ids=bids)
        prior = build_beta_binomial_log_prior(t_lens, m_lens, pids.shape[1], mels.shape[-1])
        attn_logprob, _ = model.aligner(mels, x_emb, text_mask, attn_log_prior=prior, mel_mask=mel_mask)
        for tag, fn in (("viterbi(fast)", viterbi_monotonic_alignment), ("viterbi(ref)", viterbi_monotonic_alignment_ref),
                        ("prior(fast)", lambda a, b, c, d: build_beta_binomial_log_prior(a, b, c, d)),
                        ("prior(ref)", lambda a, b, c, d: build_beta_binomial_log_prior_ref(a, b, c, d))):
            t_p = time.perf_counter()
            for _ in range(5):
                fn(attn_logprob, t_lens, m_lens) if "viterbi" in tag else fn(t_lens, m_lens, pids.shape[1], mels.shape[-1])
            print(f"  {tag:14s}: {(time.perf_counter() - t_p) / 5 * 1000:8.1f} ms")
    print("[Profile] 完成（--profile-steps 模式仅测量，不写任何 checkpoint）。")
    sys.exit(0)


_run_step_profile()

# #############################################################################
# Cell 8: 声学主干训练（默认唯一主力 E3_chunk_attn_C4_L8）
# #############################################################################
PRETRAINED_VOCOS = None
if CFG["vocoder_mode"] in ("both", "pretrained_vocos"):
    try:
        from vocos import Vocos
        print("[Load] 加载预训练 charactr/vocos-mel-24khz 作为声学训练实时试听与高质量声码器对照锚点...")
        PRETRAINED_VOCOS = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(DEVICE).eval()
    except Exception as e:
        print(f"[Warn] 预训练 Vocos 加载失败 ({e})，训练完后将使用自研闭环 CausalVocosLite 合成。")

TRAIN_HISTORIES = {}


def train_one_model(exp_name: str, backbone_type: str, lookahead: int):
    tag = f"{exp_name}_{CFG['acoustic_suffix']}"
    run_local = LOCAL_WORK / "runs" / tag
    run_storage = STORAGE_ROOT / "runs" / tag
    run_local.mkdir(parents=True, exist_ok=True)
    run_storage.mkdir(parents=True, exist_ok=True)
    (run_local / "previews").mkdir(parents=True, exist_ok=True)

    storage_best = run_storage / "best.pt"
    storage_latest = run_storage / "latest.pt"
    storage_hist = run_storage / "history.json"
    storage_done = run_storage / ".done"

    local_best = run_local / "best.pt"
    local_latest = run_local / "latest.pt"
    local_hist = run_local / "history.json"
    local_done = run_local / ".done"

    _init_dur_bias = 6.5 if CFG["dataset_source"] == "ljspeech" else 9.0
    _first_la = CFG.get("text_first_lookahead", lookahead) if backbone_type == "chunk_attn" else None
    model = AetherAcousticModel(
        vocab_size=FRONTEND.vocab_size, backbone_type=backbone_type, d_model=CFG["d_model"],
        n_mels=CFG["n_mels"], k_left=CFG["k_left"], lookahead=lookahead,
        swa_window=CFG["swa_window"], chunk_size=CFG["chunk_attn_size"],
        frame_lookahead=CFG["frame_lookahead"], dropout=CFG["dropout_acoustic"],
        first_lookahead=_first_la, effective_fmax=CFG.get("effective_fmax"),
        init_dur_bias=_init_dur_bias,
        num_sinks=int(CFG.get("chunk_num_sinks", 2)),
        use_xsa=bool(CFG.get("chunk_use_xsa", True)),
    ).to(DEVICE)
    n_mels_valid_disc = get_valid_mel_bins(CFG["n_mels"], CFG["sample_rate"], CFG.get("effective_fmax"))

    if SKIP_IF_DONE and storage_done.exists() and (storage_best.exists() or storage_latest.exists()):
        src_ckpt = storage_best if storage_best.exists() else storage_latest
        print(f"\n[Resume Done] {exp_name} 已存在完结标记 .done，直接加载最优权重: {src_ckpt}")
        ckpt = torch.load(src_ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model"])
        TRAIN_HISTORIES[exp_name] = json.loads(storage_hist.read_text(encoding="utf-8")) if storage_hist.exists() else {"steps": [], "val_mel": []}
        save_progress_status(exp_name, {"status": "done_cached", "best_val_mel": ckpt.get("best_val_mel")})
        return model.eval()

    optimizer = _make_adamw(model.parameters(), lr=CFG["lr_acoustic"], betas=(0.9, 0.98), weight_decay=1e-2)
    total_steps = CFG["acoustic_steps_eff"]
    warmup = max(200, int(total_steps * 0.05))

    def lr_lambda(s):
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda" and AMP_DTYPE == torch.float16))

    # a10: 训练期双尺度 2D Mel Patch 判别器（硬对齐锁定后 step_ratio >= 0.50 介入，推理/ONNX 零参数零开销）
    use_mel_gan = (CFG.get("mel_gan_adv_weight", 0.0) > 0.0) or (CFG.get("mel_gan_fm_weight", 0.0) > 0.0)
    mel_gan_start = float(CFG.get("mel_gan_start_ratio", 0.50))
    _md_chs = tuple(CFG.get("mel_gan_disc_channels", (16, 32, 64, 64)))
    mel_disc = MelPatchDiscriminator(pad_multiple=int(CFG.get("mel_gan_disc_pad_multiple", 64)), channels=_md_chs).to(DEVICE) if use_mel_gan else None
    opt_md = _make_adamw(mel_disc.parameters(), lr=CFG.get("lr_mel_disc", 2e-4), betas=(0.8, 0.99)) if use_mel_gan else None
    md_every = max(1, int(CFG.get("disc_update_every", 2)))
    md_g_every = max(1, int(CFG.get("mel_gan_g_every", 0) or md_every))
    md_total_steps = max(1, int(math.ceil(total_steps * (1.0 - mel_gan_start) / float(md_every))))
    sched_md = (
        torch.optim.lr_scheduler.LambdaLR(opt_md, lambda s: 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, float(s) / float(md_total_steps)))))
        if use_mel_gan else None
    )
    scaler_md = torch.amp.GradScaler("cuda", enabled=(use_mel_gan and DEVICE.type == "cuda" and AMP_DTYPE == torch.float16))

    history = {"steps": [], "train_loss": [], "train_align": [], "val_mel": [], "val_struct": [], "val_sharp": [], "val_dur": [], "val_f0": [], "val_uv": [],
               "val_align": [], "val_bin": [],
               "val_infer_mel": [], "val_infer_score": [], "val_dur_mae": [], "val_dur_rel": [], "val_len_ratio": [],
               "val_dur1_pct": [], "val_dur_max": [], "elapsed_min": 0.0}
    best_val_mel = float("inf")
    # best.pt 选模分（推理路径 mel L1 + 相对时长误差）及其分量；teacher-forced 的 best_val_mel 仅作记录
    best_val_infer, best_val_infer_mel, best_val_dur_rel = float("inf"), float("inf"), float("inf")
    best_hard_unlocked = False  # a9: 强制硬对齐完全生效后 (step_ratio >= 0.55) 重置选模基准，杜绝早期糊谱锁死 best.pt
    last_val = {"mel": float("inf"), "infer_mel": float("inf"), "dur_rel": float("inf"), "infer_score": float("inf")}
    step = 0
    prior_elapsed_min = 0.0
    md_reset_step = -1
    skip_align_warmup = bool(CFG.get("skip_align_warmup", False))

    if storage_latest.exists():
        print(f"\n[Mid-Run Resume] 发现 {exp_name} 未完结断点，正在从 {storage_latest} 精确续训...")
        ckpt = torch.load(storage_latest, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if use_mel_gan and "mel_disc" in ckpt:
            try:
                mel_disc.load_state_dict(ckpt["mel_disc"])
                if "opt_md" in ckpt:
                    opt_md.load_state_dict(ckpt["opt_md"])
                if "sched_md" in ckpt:
                    sched_md.load_state_dict(ckpt["sched_md"])
                if "scaler_md" in ckpt:
                    scaler_md.load_state_dict(ckpt["scaler_md"])
            except RuntimeError as _e_md:
                md_reset_step = int(ckpt["step"])
                print(f"  [Warn] 断点 mel_disc 形状与当前通道 {_md_chs} 不匹配，仅重置判别器并启用 400 步 D 热身 + 1600 步 G 渐进恢复: {str(_e_md).splitlines()[0]}", flush=True)
        step = int(ckpt["step"])
        best_val_mel = float(ckpt.get("best_val_mel", float("inf")))
        # 旧断点没有推理路径选模分：置 inf，则续训后的首次验证即重新落盘 best.pt
        best_val_infer = float(ckpt.get("best_val_infer", float("inf")))
        best_val_infer_mel = float(ckpt.get("best_val_infer_mel", float("inf")))
        best_val_dur_rel = float(ckpt.get("val_dur_rel", float("inf")))
        best_hard_unlocked = bool(ckpt.get("best_hard_unlocked", step >= int(total_steps * 0.55)))
        history = ckpt.get("history", history)
        prior_elapsed_min = float(history.get("elapsed_min", 0.0))
        _ck_bs = int((ckpt.get("cfg") or {}).get("batch_size", 0) or 0)
        if _ck_bs > 0 and _ck_bs != int(CFG["batch_size"]):
            print(f"  [Warn] 当前 batch_size={CFG['batch_size']} 与断点记录 batch_size={_ck_bs} 不一致，总步数 ({total_steps}) 与学习率/MelGAN 日程已变化！", flush=True)
        if storage_best.exists() and not _same_path(local_best, storage_best):
            shutil.copy2(storage_best, local_best)
        print(f"  -> 已恢复至 step={step}/{total_steps}, best_val_mel={best_val_mel:.4f}")
    else:
        _init_src = CFG.get("init_from", "")
        if _init_src and Path(_init_src).exists():
            _ick = torch.load(_init_src, map_location=DEVICE, weights_only=False)
            _isd = _ick["model"] if isinstance(_ick, dict) and "model" in _ick else _ick
            _msd = model.state_dict()
            _compat = {k: v for k, v in _isd.items() if k in _msd and tuple(v.shape) == tuple(_msd[k].shape)}
            _miss, _unexp = model.load_state_dict(_compat, strict=False)
            if any(k.startswith("aligner.") for k in _compat) and not skip_align_warmup:
                skip_align_warmup = True
            print(f"[Warm-Start] 声学模型已从 {_init_src} 热启载入 {len(_compat)}/{len(_msd)} 组权重 (跳过/新增 {len(_miss)} 组, skip_align_warmup={skip_align_warmup})", flush=True)
        infer_p = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("aligner.", "mel_coarse_out.", "align_aux_head."))) / 1e6
        print(f"\n{'='*72}")
        print(f"开始训练主力声学模型: {exp_name} (backbone={backbone_type}, L={lookahead}, infer_params={infer_p:.2f}M)")
        print(f"{'='*72}")

    class _AcousticDecView(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = layers
            self.mid_idx = len(layers) // 2 - 1
        def forward(self, h):
            h_mid = None
            for idx, blk in enumerate(self.layers):
                h = blk(h)
                if idx == self.mid_idx:
                    h_mid = h
            return h, h_mid

    _ac_dec_view = _AcousticDecView(model.frame_decoder)
    _ac_dec_call = None
    if bool(CFG.get("acoustic_compile", True)) and DEVICE.type == "cuda":
        try:
            _ac_dec_call = torch.compile(_ac_dec_view, mode="default", dynamic=True)
            print("[Acoustic] frame_decoder 已启用 torch.compile(default, dynamic=True)", flush=True)
        except Exception as _e_ac:
            print(f"[Warn] 声学 frame_decoder torch.compile 不可用，回退 eager: {_e_ac}", flush=True)
            _ac_dec_call = None

    t0 = time.time()
    last_backup_t = time.time()
    eval_every = max(300, total_steps // 10)
    preview_text = "你好，请问今天北京的天气怎么样？" if CFG["dataset_source"] != "ljspeech" else "Hello, how is the weather today?"
    pbar = tqdm(total=total_steps, initial=step)
    _last_md_t = None

    def _save_resumable_latest(cur_step: int):
        nonlocal last_backup_t
        history["elapsed_min"] = round(prior_elapsed_min + (time.time() - t0) / 60.0, 2)
        ckpt_obj = {
            "exp_name": exp_name, "backbone_type": backbone_type, "lookahead": lookahead, "first_lookahead": model.first_lookahead, "num_sinks": model.num_sinks, "use_xsa": model.use_xsa,
            "arch_tag": ARCH_TAG, "step": cur_step, "best_val_mel": best_val_mel, "history": history,
            "best_val_infer": best_val_infer, "best_val_infer_mel": best_val_infer_mel, "val_dur_rel": best_val_dur_rel,
            "best_hard_unlocked": best_hard_unlocked,
            "cfg": CFG, "stats": STATS, "vocab": FRONTEND.vocab,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            **({"mel_disc": mel_disc.state_dict(), "opt_md": opt_md.state_dict(), "sched_md": sched_md.state_dict(), "scaler_md": scaler_md.state_dict()} if use_mel_gan else {}),
        }
        atomic_torch_save(ckpt_obj, local_latest)
        sync_file_to_storage(local_latest, storage_latest)
        atomic_write_text(json.dumps(history, indent=2), local_hist)
        sync_file_to_storage(local_hist, storage_hist)
        save_progress_status(exp_name, {
            "status": "running", "step": cur_step, "total_steps": total_steps,
            "best_val_mel": None if math.isinf(best_val_mel) else round(best_val_mel, 4),
            "best_val_infer": None if math.isinf(best_val_infer) else round(best_val_infer, 4),
            "elapsed_min": history["elapsed_min"],
        })
        last_backup_t = time.time()

    def _save_preview_wav(cur_step: int):
        if PRETRAINED_VOCOS is None:
            return
        try:
            pids_p, lids_p, bids_p = FRONTEND.text_to_ids(preview_text)
            with torch.no_grad():
                mel_n, _, _, _ = model.infer_offline(
                    torch.tensor([pids_p], dtype=torch.long, device=DEVICE),
                    torch.tensor([lids_p], dtype=torch.long, device=DEVICE),
                    boundary_ids=torch.tensor([bids_p], dtype=torch.long, device=DEVICE),
                )
                mel_raw = denorm_mel(mel_n)
                w = PRETRAINED_VOCOS.decode(mel_raw)
                wav_np = np.clip(w.squeeze(0).cpu().float().numpy(), -1.0, 1.0)
            p_loc = run_local / "previews" / f"step_{cur_step:06d}.wav"
            sf.write(p_loc, wav_np, CFG["sample_rate"])
            sync_file_to_storage(p_loc, run_storage / "previews" / p_loc.name)
        except Exception:
            pass

    _dtw_numba_fn = None
    try:
        from numba import njit as _dtw_njit
        @_dtw_njit(cache=True)
        def _dtw_dp_numba(cost, bw):
            F1, F2 = cost.shape[0], cost.shape[1]
            dp = np.full((F1, F2), np.inf, dtype=np.float64)
            dp[0, 0] = cost[0, 0]
            slope = float(F2) / float(max(F1, 1))
            for i in range(F1):
                center = int(round(i * slope))
                j_lo = 0 if center - bw < 0 else center - bw
                j_hi = F2 if center + bw + 1 > F2 else center + bw + 1
                for j in range(j_lo, j_hi):
                    if i == 0 and j == 0:
                        continue
                    best = np.inf
                    if i > 0 and dp[i - 1, j] < best:
                        best = dp[i - 1, j]
                    if j > 0 and dp[i, j - 1] < best:
                        best = dp[i, j - 1]
                    if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                        best = dp[i - 1, j - 1]
                    dp[i, j] = cost[i, j] + best
            return dp[F1 - 1, F2 - 1]
        _dtw_numba_fn = _dtw_dp_numba
    except Exception:
        _dtw_numba_fn = None

    def _fast_banded_dtw_l1(pred_np: np.ndarray, gt_np: np.ndarray, band: int = 48) -> float:
        """Sakoe-Chiba 带状动态时间规整 (DTW) Mel L1（a9，支持 Numba JIT 加速）。"""
        F1, F2 = pred_np.shape[-1], gt_np.shape[-1]
        cost = np.abs(pred_np.T[:, None, :] - gt_np.T[None, :, :]).mean(axis=-1).astype(np.float64, copy=False)
        bw = max(band, abs(F1 - F2) + 8)
        if _dtw_numba_fn is not None:
            d_end = float(_dtw_numba_fn(cost, bw))
        else:
            dp = np.full((F1, F2), np.inf, dtype=np.float64)
            dp[0, 0] = cost[0, 0]
            slope = float(F2) / float(max(F1, 1))
            for i in range(F1):
                center = int(round(i * slope))
                j_lo = max(0, center - bw)
                j_hi = min(F2, center + bw + 1)
                for j in range(j_lo, j_hi):
                    if i == 0 and j == 0:
                        continue
                    best = np.inf
                    if i > 0 and dp[i - 1, j] < best:
                        best = dp[i - 1, j]
                    if j > 0 and dp[i, j - 1] < best:
                        best = dp[i, j - 1]
                    if i > 0 and j > 0 and dp[i - 1, j - 1] < best:
                        best = dp[i - 1, j - 1]
                    dp[i, j] = cost[i, j] + best
            d_end = float(dp[F1 - 1, F2 - 1])
        return float(d_end / max(F1 + F2 - 1, 1) * 1.5)  # 近似步长归一，与全矩阵 DTW 同尺度

    @torch.no_grad()
    def _infer_mel_l1(vp, vl, vb, vtl, vm, vml):
        """真实推理路径带状 DTW Mel L1（a9）：逐句走 infer_offline，在带状 DTW 对齐下客观度量推理谱清晰度。"""
        losses = []
        for b in range(vp.shape[0]):
            T_b, F_b = int(vtl[b].item()), int(vml[b].item())
            mel_inf = model.infer_offline(vp[b:b+1, :T_b], vl[b:b+1, :T_b], boundary_ids=vb[b:b+1, :T_b])[0]
            L_b = mel_inf.shape[-1]
            if L_b >= 2 and F_b >= 2:
                p_np = mel_inf[0, :, :L_b].float().cpu().numpy()
                g_np = vm[b, :, :F_b].float().cpu().numpy()
                losses.append(_fast_banded_dtw_l1(p_np, g_np, band=48))
        return vm.new_tensor(float(np.mean(losses)) if losses else 0.0)

    try:
        while step < total_steps:
            model.train()
            for pids, lids, bids, t_lens, mels, f0s, es, uvs, m_lens in train_loader:
                if step >= total_steps:
                    break
                pids = pids.to(DEVICE, non_blocking=True)
                lids = lids.to(DEVICE, non_blocking=True)
                bids = bids.to(DEVICE, non_blocking=True)
                t_lens = t_lens.to(DEVICE, non_blocking=True)
                mels = mels.to(DEVICE, non_blocking=True)
                f0s = f0s.to(DEVICE, non_blocking=True)
                es = es.to(DEVICE, non_blocking=True)
                uvs = uvs.to(DEVICE, non_blocking=True)
                m_lens = m_lens.to(DEVICE, non_blocking=True)

                cur_ratio = step / max(total_steps, 1)
                # a10/a11.2: 训练后程 (0.60 -> 0.85) 退火 frame_decoder Dropout 至 0，保留主干泛化同时消除 Mel 过平滑发闷；
                # 启用 torch.compile 时按 2 档阶梯离散化（1.0/0.5/0.0），避免叠加初期 shape 帧后触及 Dynamo recompile_limit=8 退回 eager
                if CFG["dropout_acoustic"] > 0.0:
                    _keep_drop = 1.0 - min(1.0, max(0.0, (cur_ratio - 0.60) / 0.25))
                    if _ac_dec_call is not None:
                        _keep_drop = round(_keep_drop * 2.0) / 2.0
                    dec_drop = CFG["dropout_acoustic"] * _keep_drop
                    model.set_decoder_dropout(dec_drop)

                eff_ratio = (0.50 + 0.50 * cur_ratio) if skip_align_warmup else cur_ratio
                optimizer.zero_grad(set_to_none=True)
                try:
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                        out = model.forward_train(
                            pids, lids, t_lens, mels, f0s, es, m_lens,
                            step_ratio=eff_ratio,
                            boundary_ids=bids, uv_gt=uvs,
                            decoder_fn=_ac_dec_call,
                        )
                        loss = out["loss"]
                except Exception as _e_ac_run:
                    if _ac_dec_call is None:
                        raise
                    print(f"[Warn] 编译版 frame_decoder 调用失败，回退 eager: {type(_e_ac_run).__name__}: {_e_ac_run}", flush=True)
                    _ac_dec_call = None
                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                        out = model.forward_train(
                            pids, lids, t_lens, mels, f0s, es, m_lens,
                            step_ratio=eff_ratio,
                            boundary_ids=bids, uv_gt=uvs,
                        )
                        loss = out["loss"]

                loss_md_t = None
                if use_mel_gan and eff_ratio >= mel_gan_start:
                    do_md_d = (step % md_every) == 0
                    do_md_g = (step % md_g_every) == 0
                    gan_scale = min(1.0, (eff_ratio - mel_gan_start) / 0.15)
                    if md_reset_step >= 0:
                        _since_rst = step - md_reset_step
                        if _since_rst < 400:
                            do_md_g = False
                        else:
                            gan_scale *= min(1.0, float(_since_rst - 400) / 1600.0)
                    if do_md_d or do_md_g:
                        mel_mask_b = torch.arange(mels.shape[-1], device=DEVICE)[None, :] < m_lens[:, None]
                        # 判别器输入已按固定帧桶补零：仅在固定 batch_size（形状有限）时局部开启 cudnn 自动选算法；
                        # 动态组批模式下 B 在 [bs, 3*bs] 逐批变化，开启 cudnn.benchmark 会导致数百种 (B, T_bucket) 反复搜索反拖慢训练。
                        # 外层 try/finally 保证第 1 步异常时也必恢复全局设置，避免泄漏到后续变长生成器卷积。
                        _cudnn_bench_prev = torch.backends.cudnn.benchmark
                        if getattr(train_loader.batch_sampler, "max_frames_budget", 0) <= 0:
                            torch.backends.cudnn.benchmark = True
                        try:
                            # 1) Mel 判别器更新步（默认每 disc_update_every=2 步更新一次，减少算力并防止 D 过强；推迟 .item() 至日志步避免每步排空 GPU 流水线）
                            if do_md_d:
                                opt_md.zero_grad(set_to_none=True)
                                with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                                    ro_m, fo_m, _, _ = mel_disc(mels, out["mel_pred"].detach(), mel_mask=mel_mask_b, n_mels_valid=n_mels_valid_disc)
                                    loss_md = sum(torch.mean((r.float() - 1.0) ** 2) + torch.mean(f.float() ** 2) for r, f in zip(ro_m, fo_m))
                                loss_md_t = loss_md.detach()
                                scaler_md.scale(loss_md).backward()
                                scaler_md.unscale_(opt_md)
                                torch.nn.utils.clip_grad_norm_(mel_disc.parameters(), 1.0)
                                scaler_md.step(opt_md)
                                scaler_md.update()
                                sched_md.step()

                            # 2) 生成器对抗锐化 + 特征匹配步（Lazy G：默认每 md_g_every=2 步执行一次并按步距缩放权重，保持期望梯度一致且减半 G 侧 2D Conv 开销）
                            if do_md_g:
                                for _p in mel_disc.parameters():
                                    _p.requires_grad_(False)
                                try:
                                    with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                                        _, fo_g, rf_g, ff_g = mel_disc(mels, out["mel_pred"], mel_mask=mel_mask_b, no_grad_real=True, n_mels_valid=n_mels_valid_disc)
                                        loss_m_adv = sum(torch.mean((f.float() - 1.0) ** 2) for f in fo_g)
                                        loss_m_fm = sum(
                                            F.l1_loss(ff.float(), rf.float())
                                            for rf_l, ff_l in zip(rf_g, ff_g)
                                            for rf, ff in zip(rf_l[:-1], ff_l[:-1])
                                        )
                                    loss = loss + (gan_scale * float(md_g_every)) * (CFG["mel_gan_adv_weight"] * loss_m_adv + CFG["mel_gan_fm_weight"] * loss_m_fm)
                                finally:
                                    for _p in mel_disc.parameters():
                                        _p.requires_grad_(True)
                        finally:
                            torch.backends.cudnn.benchmark = _cudnn_bench_prev

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                step += 1
                pbar.update(1)
                if loss_md_t is not None:
                    _last_md_t = loss_md_t
                if step % 100 == 0:
                    m_d_val = float(_last_md_t.item()) if _last_md_t is not None else 0.0
                    pbar.set_postfix(
                        loss=f"{loss.item():.3f}", mel=f"{out['mel'].item():.3f}",
                        shp=f"{out['sharp_ratio'].item():.2f}", aln=f"{out['align'].item():.3f}",
                        dur=f"{out['dur'].item():.3f}", f0=f"{out['f0'].item():.3f}",
                        md=f"{m_d_val:.2f}", d1=f"{out['dur1_ratio'].item():.0%}",
                    )

                if _STOP_REQUESTED:
                    _save_resumable_latest(step)
                    print(f"\n[Emergency Backup Saved] {exp_name} 已安全保存至 step={step} -> {storage_latest}")
                    raise SystemExit(0)

                if step % eval_every == 0 or step == total_steps:
                    model.eval()
                    v_mel, v_strc, v_sharp, v_dur, v_f0, v_uv, v_bos, v_align, v_bin, v_cnt = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
                    v_infer_mel, v_dur_mae, v_dur_rel, v_len_ratio = 0.0, 0.0, 0.0, 0.0
                    v_dur1, v_dur_max = 0.0, 0.0
                    with torch.no_grad():
                        for vp, vl, vb, vtl, vm, vf0, ve, vuv, vml in val_loader:
                            vp, vl, vb, vtl = vp.to(DEVICE), vl.to(DEVICE), vb.to(DEVICE), vtl.to(DEVICE)
                            vm, vf0, ve, vuv, vml = vm.to(DEVICE), vf0.to(DEVICE), ve.to(DEVICE), vuv.to(DEVICE), vml.to(DEVICE)
                            vo = model.forward_train(
                                vp, vl, vtl, vm, vf0, ve, vml,
                                step_ratio=1.0, boundary_ids=vb, uv_gt=vuv,
                            )
                            v_mel += vo["mel"].item(); v_strc += vo["struct"].item(); v_sharp += vo["sharp_ratio"].item()
                            v_dur += vo["dur"].item(); v_f0 += vo["f0"].item(); v_uv += vo["uv"].item()
                            v_bos += vo["bos_ratio"].item()
                            v_align += vo["align"].item(); v_bin += vo["bin"].item()
                            v_dur_mae += vo["dur_mae"].item(); v_dur_rel += vo["dur_rel"].item(); v_len_ratio += vo["len_ratio"].item()
                            v_dur1 += vo["dur1_ratio"].item(); v_dur_max = max(v_dur_max, vo["dur_max"].item())
                            # 真实推理路径（预测时长 + 预测 F0/UV/Energy 全走 infer_offline）的 mel L1
                            v_infer_mel += _infer_mel_l1(vp, vl, vb, vtl, vm, vml).item(); v_cnt += 1
                    d_cnt = max(v_cnt, 1)
                    v_mel /= d_cnt; v_strc /= d_cnt; v_sharp /= d_cnt; v_dur /= d_cnt; v_f0 /= d_cnt; v_uv /= d_cnt; v_bos /= d_cnt
                    v_align /= d_cnt; v_bin /= d_cnt
                    v_infer_mel /= d_cnt; v_dur_mae /= d_cnt; v_dur_rel /= d_cnt; v_len_ratio /= d_cnt; v_dur1 /= d_cnt
                    # a10 best.pt 选模分 = 推理路径 DTW mel L1 + 0.35*val_struct + 0.5*dur_rel + 0.25*val_f0 + 防坍缩惩罚；
                    # 当首次进入硬对齐 + MelGAN 充分介入期 (0.65) 时重置 best_val_infer，避免早期纯 L1 糊谱锁定 best.pt！
                    collapse_pen = 2.0 * max(0.0, v_dur1 - 0.30)
                    v_infer_score = v_infer_mel + 0.35 * v_strc + 0.5 * v_dur_rel + 0.25 * v_f0 + collapse_pen
                    unlock_ratio = 0.65 if use_mel_gan else 0.55
                    if (not best_hard_unlocked) and (step / max(total_steps, 1) >= unlock_ratio):
                        best_hard_unlocked = True
                        best_val_infer = float("inf")
                    history["steps"].append(step)
                    history["train_loss"].append(round(loss.item(), 4))
                    history.setdefault("train_align", []).append(round(out["align"].item(), 4))
                    history["val_mel"].append(round(v_mel, 4))
                    history.setdefault("val_struct", []).append(round(v_strc, 4))
                    history.setdefault("val_sharp", []).append(round(v_sharp, 3))
                    history["val_dur"].append(round(v_dur, 4))
                    history.setdefault("val_f0", []).append(round(v_f0, 4))
                    history.setdefault("val_uv", []).append(round(v_uv, 4))
                    history.setdefault("val_align", []).append(round(v_align, 4))
                    history.setdefault("val_bin", []).append(round(v_bin, 4))
                    history.setdefault("val_bos_ratio", []).append(round(v_bos, 3))
                    history.setdefault("val_infer_mel", []).append(round(v_infer_mel, 4))
                    history.setdefault("val_infer_score", []).append(round(v_infer_score, 4))
                    history.setdefault("val_dur_mae", []).append(round(v_dur_mae, 3))
                    history.setdefault("val_dur_rel", []).append(round(v_dur_rel, 4))
                    history.setdefault("val_len_ratio", []).append(round(v_len_ratio, 4))
                    history.setdefault("val_dur1_pct", []).append(round(v_dur1, 4))
                    history.setdefault("val_dur_max", []).append(round(v_dur_max, 1))
                    _warn_c = "  [WARN: ALIGNER COLLAPSE!]" if v_dur1 > 0.35 else ""
                    print(
                        f"\n  [Val step={step:5d}] mel={v_mel:.4f} | infer_mel={v_infer_mel:.4f} | strc={v_strc:.4f} | sharp={v_sharp:.2f} | "
                        f"align={v_align:.3f} | dur_rel={v_dur_rel:.3f} | f0={v_f0:.3f} | dur1={v_dur1:.1%}{_warn_c}",
                        flush=True,
                    )
                    last_val = {"mel": v_mel, "infer_mel": v_infer_mel, "dur_rel": v_dur_rel, "infer_score": v_infer_score}

                    if not math.isnan(v_infer_score) and v_infer_score < best_val_infer:
                        best_val_infer, best_val_mel = v_infer_score, v_mel
                        best_val_infer_mel, best_val_dur_rel = v_infer_mel, v_dur_rel
                        best_payload = {
                            "exp_name": exp_name, "backbone_type": backbone_type, "lookahead": lookahead, "first_lookahead": model.first_lookahead, "num_sinks": model.num_sinks, "use_xsa": model.use_xsa,
                            "arch_tag": ARCH_TAG, "step": step, "best_val_mel": best_val_mel,
                            "best_val_infer": best_val_infer, "best_val_infer_mel": best_val_infer_mel, "val_dur_rel": best_val_dur_rel,
                            "select_metric": "val_infer_dtw_mel + 0.5*val_dur_rel + 0.25*val_f0 (hard_align_gated)",
                            "cfg": CFG, "stats": STATS, "vocab": FRONTEND.vocab, "model": model.state_dict(),
                        }
                        atomic_torch_save(best_payload, local_best)
                        sync_file_to_storage(local_best, storage_best)
                    _save_preview_wav(step)
                    _save_resumable_latest(step)
                    model.train()

                elif (step % BACKUP_EVERY_STEPS == 0) or ((time.time() - last_backup_t) >= BACKUP_EVERY_MINUTES * 60.0):
                    _save_resumable_latest(step)

                if SAVE_MILESTONE_EVERY > 0 and (step % SAVE_MILESTONE_EVERY == 0) and step < total_steps:
                    ms_local = run_local / f"milestone_step_{step:06d}.pt"
                    atomic_torch_save({"step": step, "model": model.state_dict()}, ms_local)
                    sync_file_to_storage(ms_local, run_storage / ms_local.name)
    except KeyboardInterrupt:
        _save_resumable_latest(step)
        print(f"\n[KeyboardInterrupt Backup] {exp_name} 已紧急备份至 step={step} -> {storage_latest}")
        raise
    finally:
        pbar.close()

    best_src = next((p for p in (local_best, storage_best, local_latest, storage_latest) if p.exists()), None)
    if best_src is not None:
        ckpt = torch.load(best_src, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if not storage_best.exists():
            best_payload = {
                "exp_name": exp_name, "backbone_type": backbone_type, "lookahead": lookahead, "first_lookahead": model.first_lookahead, "num_sinks": model.num_sinks, "use_xsa": model.use_xsa,
                "arch_tag": ARCH_TAG, "step": step, "best_val_mel": last_val["mel"],
                "best_val_infer": last_val["infer_score"], "best_val_infer_mel": last_val["infer_mel"], "val_dur_rel": last_val["dur_rel"],
                "select_metric": "val_infer_dtw_mel + 0.5*val_dur_rel + 0.25*val_f0 (hard_align_gated)",
                "cfg": CFG, "stats": STATS, "vocab": FRONTEND.vocab, "model": model.state_dict(),
            }
            atomic_torch_save(best_payload, local_best)
            sync_file_to_storage(local_best, storage_best)

    # 剥离训练期 aligner 后再导出动态 INT8，保证推理权重体积统计 100% 真实无冗余
    try:
        m_inf = model.export_inference_copy()
        q_model = torch.ao.quantization.quantize_dynamic(m_inf, {nn.Linear, nn.GRU}, dtype=torch.qint8)
        local_int8 = run_local / "model_int8.pt"
        atomic_torch_save(q_model.state_dict(), local_int8)
        sync_file_to_storage(local_int8, run_storage / "model_int8.pt")
    except Exception as e:
        print(f"[Warn] INT8 dynamic export skipped for {exp_name}: {e}")

    atomic_write_text(f"completed_step={step}\nbest_val_mel={best_val_mel:.4f}\nbest_val_infer={best_val_infer:.4f}\n", local_done)
    sync_file_to_storage(local_done, storage_done)
    save_progress_status(exp_name, {
        "status": "done", "step": step, "total_steps": total_steps,
        "best_val_mel": None if math.isinf(best_val_mel) else round(best_val_mel, 4),
        "best_val_infer": None if math.isinf(best_val_infer) else round(best_val_infer, 4),
        "elapsed_min": history["elapsed_min"],
    })
    model = model.to(DEVICE).eval()
    TRAIN_HISTORIES[exp_name] = history
    print(
        f"[Done] {exp_name} | Best Val Infer: {best_val_infer:.4f} = mel {best_val_infer_mel:.4f} + dur_rel {best_val_dur_rel:.4f} "
        f"(选模依据; TF Val Mel L1: {best_val_mel:.4f}) | Total Time: {history['elapsed_min']} min | 保存位置: {run_storage}"
    )
    return model


TRAINED_MODELS = {}
for exp_name, bb_type, la in EXPERIMENTS:
    TRAINED_MODELS[exp_name] = train_one_model(exp_name, bb_type, la)

# #############################################################################
# Cell 9: GTA 预测谱导出与谐波源因果声码器闭环训练
# #############################################################################
VOC_TAG = f"causal_vocos_lite_{CFG['run_suffix']}_L{CFG['vocoder_lookahead']}"
VOC_STORAGE_DIR = STORAGE_ROOT / "vocoder" / VOC_TAG
VOC_LOCAL_DIR = LOCAL_WORK / "vocoder" / VOC_TAG
VOC_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
VOC_LOCAL_DIR.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def build_gta_mel_cache(acoustic_model: AetherAcousticModel, entries: list, gta_dir: Path) -> Path:
    """用已训好的主力声学模型批量导出与真声波形逐样本对齐的 GTA 预测 Mel（4090 上 1 万句仅需 ~5 秒）。"""
    gta_dir.mkdir(parents=True, exist_ok=True)
    done_flag = gta_dir / ".done"
    if done_flag.exists():
        print(f"[GTA Cache Hit] 复用已导出的声学 GTA 预测谱缓存: {gta_dir}")
        return gta_dir

    print(f"[GTA Export] 正在用主力声学模型导出 {len(entries)} 条帧对齐 GTA 预测谱供声码器 Stage 2 闭环精调...", flush=True)
    acoustic_model.eval()
    gta_bs = fit_batch_size(0.023, 0.12, GTA_BS_MAX, "GTA 导出（纯推理）") if torch.cuda.is_available() else max(1, min(16, CFG["batch_size"]))
    gta_loader = DataLoader(
        AcousticDataset(entries),
        batch_size=gta_bs, shuffle=False,
        num_workers=min(4, CFG["num_workers"]), collate_fn=acoustic_collate,
    )
    idx_cursor = 0
    for pids, lids, bids, t_lens, mels, f0s, es, uvs, m_lens in tqdm(gta_loader, desc="Export GTA Mels (GT-F0 Aligned)", mininterval=1.5):
        B_cur = pids.shape[0]
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            # ★ a9 关键修复：传入真声 f0_gt/uv_gt/energy_gt 生成与 wav_gt 100% 同基频对齐的 GTA 预测谱，彻底消除电音投毒
            mel_gta_norm = acoustic_model.extract_gta_mel(
                pids.to(DEVICE), lids.to(DEVICE), t_lens.to(DEVICE),
                mels.to(DEVICE), m_lens.to(DEVICE), boundary_ids=bids.to(DEVICE),
                f0_gt=f0s.to(DEVICE), uv_gt=uvs.to(DEVICE), energy_gt=es.to(DEVICE),
            )
            mel_gta_raw = denorm_mel(mel_gta_norm.float()).to(torch.float16).cpu()
        for b in range(B_cur):
            ent = entries[idx_cursor + b]
            f_len = int(m_lens[b].item())
            atomic_torch_save(mel_gta_raw[b, :, :f_len].contiguous(), gta_dir / f"{ent['utt_id']}.pt")
        idx_cursor += B_cur

    atomic_write_text(f"count={idx_cursor}\n", done_flag)
    print(f"[GTA Ready] 已完成 {idx_cursor} 条 GTA Mel 缓存 -> {gta_dir}")
    return gta_dir


def train_or_load_causal_vocoder(primary_acoustic_model: AetherAcousticModel = None):
    voc = CausalVocosLite(
        n_mels=CFG["n_mels"], dim=CFG["vocoder_dim"], n_fft=CFG["n_fft"], hop_length=CFG["hop_length"],
        lookahead=CFG["vocoder_lookahead"], sample_rate=CFG["sample_rate"],
        n_harmonics=CFG["vocoder_n_harmonics"], use_chirp=CFG["vocoder_chirp"],
        osc_mode=CFG.get("vocoder_osc_mode", "closed_form"),
        head_mode=CFG.get("vocoder_head_mode", "free_a11"),
        ffn_mult=CFG.get("vocoder_ffn_mult", 3.0),
    ).to(DEVICE)
    voc.set_mel_stats(STATS["mel_mean"], STATS["mel_std"])

    _voc_init_src = CFG.get("vocoder_init_from", "")
    _voc_warm_started = False
    if _voc_init_src and Path(_voc_init_src).exists() and not (VOC_STORAGE_DIR / "latest.pt").exists():
        _vraw = torch.load(_voc_init_src, map_location=DEVICE, weights_only=False)
        _vsd = _vraw["voc"] if isinstance(_vraw, dict) and "voc" in _vraw else _vraw
        # 保留当前新模型的 a11.2 tilt_bounds（微调目的是适配新边界），仅载入匹配形状的其余权重
        _cur_sd = voc.state_dict()
        _vcompat = {k: v for k, v in _vsd.items() if k in _cur_sd and k != "harm_source.tilt_bounds" and tuple(v.shape) == tuple(_cur_sd[k].shape)}
        _vmiss, _ = voc.load_state_dict(_vcompat, strict=False)
        voc.set_mel_stats(STATS["mel_mean"], STATS["mel_std"])
        _voc_warm_started = True
        print(f"[Warm-Start] 声码器已从 {_voc_init_src} 热启载入 {len(_vcompat)}/{len(_cur_sd)} 组权重 (保留新 tilt_bounds, 跳过 {len(_vmiss)} 组)", flush=True)

    _voc_lr_eff = float(CFG["lr_vocoder"])
    if _voc_warm_started and not os.environ.get("AETHER_LR_VOCODER", "").strip():
        _voc_lr_eff = 5e-5
        print(f"[Warm-Start] 未显式指定 --vocoder-lr，自动降为微调学习率 {_voc_lr_eff:g}", flush=True)
    disc = LiteVocoderDiscriminator().to(DEVICE)
    opt_g = _make_adamw(voc.parameters(), lr=_voc_lr_eff, betas=(0.8, 0.99))
    opt_d = _make_adamw(disc.parameters(), lr=_voc_lr_eff, betas=(0.8, 0.99))

    final_storage = VOC_STORAGE_DIR / "final.pt"
    latest_storage = VOC_STORAGE_DIR / "latest.pt"
    done_storage = VOC_STORAGE_DIR / ".done"
    latest_local = VOC_LOCAL_DIR / "latest.pt"
    final_local = VOC_LOCAL_DIR / "final.pt"
    done_local = VOC_LOCAL_DIR / ".done"

    if SKIP_IF_DONE and done_storage.exists() and final_storage.exists():
        print(f"[Resume Done] 直接加载已完结谐波源因果声码器: {final_storage}")
        voc.load_state_dict(torch.load(final_storage, map_location=DEVICE, weights_only=True))
        _done_steps = CFG["vocoder_stage1_steps"] + CFG["vocoder_stage2_steps"]
        save_progress_status("vocoder", {"status": "done_cached", "step": _done_steps, "total_steps": _done_steps})
        return voc.eval()

    # 若存在未完结断点，先读取一次并在未显式指定 --vocoder-batch-size 时锁定断点原 voc_bs，防止显存波动改变总步数与 LR/GTA 日程
    _voc_resume_ckpt = None
    _voc_resume_bs = 0
    _voc_resume_s1_bs = 0
    if latest_storage.exists():
        print(f"[Mid-Run Resume] 检测到未完结声码器断点，正在恢复: {latest_storage}")
        _voc_resume_ckpt = torch.load(latest_storage, map_location=DEVICE, weights_only=False)
        _voc_resume_bs = int(_voc_resume_ckpt.get("voc_bs", 0) or 0)
        _voc_resume_s1_bs = int(_voc_resume_ckpt.get("voc_s1_bs", 0) or 0) or _voc_resume_bs

    # 声码器 batch：--vocoder-batch-size 覆写 > 断点锁定 voc_bs > 按显存自动（计入多模型模式下已驻留显存）
    _voc_bs_override = int(CFG.get("vocoder_batch_size", 0) or 0)
    if _voc_bs_override and _voc_resume_bs and _voc_bs_override != _voc_resume_bs:
        print(f"  [Warn] 显式指定 voc_bs={_voc_bs_override} 与断点记录 voc_bs={_voc_resume_bs} 不一致，总步数与 LR/GTA 日程将发生变化！", flush=True)
    elif (not _voc_bs_override) and _voc_resume_bs > 0:
        print(f"[Batch Plan] 锁定未完结声码器断点 voc_bs={_voc_resume_bs} 以保持总步数与 LR/GTA 日程一致", flush=True)
    _voc_bs_req = _voc_bs_override or _voc_resume_bs
    _voc_live_extra_gib = max(0.0, torch.cuda.memory_allocated() / 2**30 - 0.15) if torch.cuda.is_available() else 0.0
    voc_bs = fit_batch_size(0.154, _voc_live_extra_gib, VOCODER_BS_MAX, "声码器训练（分段定长）", _voc_bs_req) if torch.cuda.is_available() else (_voc_bs_req or 8)
    # 样本预算恒定：步数与 batch 成反比（基准为 bs=8 时 profile 设定的 Stage1/Stage2 步数）。
    # 大 batch 不放大训练样本量与墙钟时间，并与 bs=8 训出的历史结果（a10 / a11 首轮）保持同一样本口径；
    # 学习率日程与 GTA 切入点均由缩放后的步数推导。
    _voc_s1_override = int(CFG.get("vocoder_s1_batch_size", 0) or 0)
    if _voc_s1_override > 0:
        voc_s1_bs = _voc_s1_override
    elif _voc_resume_s1_bs > 0:
        voc_s1_bs = _voc_resume_s1_bs
    else:
        voc_s1_bs = max(voc_bs, 32) if (torch.cuda.is_available() and GPU_MEM_GB >= 6.0) else voc_bs
    voc_s1_bs = min(voc_s1_bs, max(voc_bs, len(DATASET_META["train"])))
    _s1_cfg_steps = 0 if (_voc_warm_started and not os.environ.get("AETHER_VOCODER_S1_STEPS", "").strip()) else int(CFG["vocoder_stage1_steps"])
    s1_steps = 0 if _s1_cfg_steps <= 0 else max(1, round(_s1_cfg_steps * (8.0 / float(voc_s1_bs))))
    s2_steps = 0 if int(CFG["vocoder_stage2_steps"]) <= 0 else max(1, round(CFG["vocoder_stage2_steps"] * (8.0 / float(voc_bs))))
    total_steps = max(1, s1_steps + s2_steps)

    # 按 Stage 1 步数等比缩放 warmup（约占 Stage 1 的 6.25%，bs=8 时仍为 500 步，大 bs 下不挤压 Stage 1）
    voc_warmup = min(500, max(50, s1_steps // 16))
    def _voc_lr_lambda(s):
        if s < voc_warmup:
            return float(s + 1) / float(voc_warmup)
        prog = float(s - voc_warmup) / float(max(1, total_steps - voc_warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    voc_disc_every = max(1, int(CFG.get("disc_update_every", 2)))
    s2_d_steps = max(1, (s2_steps + voc_disc_every - 1) // voc_disc_every)
    def _disc_lr_lambda(s):
        prog = float(s) / float(s2_d_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched_g = torch.optim.lr_scheduler.LambdaLR(opt_g, _voc_lr_lambda)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, _disc_lr_lambda)

    # Ampere+/4090 用原生 BF16，T4/V100 (sm_75/70) 强制走原生 FP16 Tensor Core + 独立双 GradScaler（规避 PyTorch 2.5+ 慢速软件模拟 BF16）
    voc_amp_enabled = (DEVICE.type == "cuda")
    voc_amp_dtype = torch.bfloat16 if _supports_native_bf16() else torch.float16
    use_voc_fp16 = (voc_amp_enabled and voc_amp_dtype == torch.float16)
    scaler_g = torch.amp.GradScaler("cuda", enabled=use_voc_fp16)
    scaler_d = torch.amp.GradScaler("cuda", enabled=use_voc_fp16)

    step = 0
    voc_ema_decay = float(CFG.get("vocoder_ema_decay", 0.999))
    # 按 batch_size 折算等效 EMA 衰减系数，确保恒定样本预算下不同 voc_bs 拥有相同的平滑窗口，且仅追踪可训练参数（绝不截断 float64/FP16 缓冲）
    voc_ema_decay_eff = (voc_ema_decay ** (float(voc_bs) / 8.0)) if voc_ema_decay > 0.0 else 0.0
    _voc_param_items = [(k, p) for k, p in voc.named_parameters()]
    _voc_param_names = [k for k, _ in _voc_param_items]
    _voc_param_tensors = [p for _, p in _voc_param_items]
    voc_ema = None
    if _voc_resume_ckpt is not None:
        ckpt = _voc_resume_ckpt
        voc.load_state_dict(ckpt["voc"])
        if "voc_ema" in ckpt and ckpt["voc_ema"] is not None:
            _raw_ema = ckpt["voc_ema"]
            if all(k in _raw_ema for k in _voc_param_names):
                voc_ema = {k: _raw_ema[k].to(DEVICE, dtype=torch.float32) for k in _voc_param_names}
                _voc_ema_list = [voc_ema[k] for k in _voc_param_names]
        opt_g.load_state_dict(ckpt["opt_g"])
        step = int(ckpt["step"])
        if "sched_g" in ckpt:
            sched_g.load_state_dict(ckpt["sched_g"])
        if "scaler_g" in ckpt:
            scaler_g.load_state_dict(ckpt["scaler_g"])
        try:
            disc.load_state_dict(ckpt["disc"])
            opt_d.load_state_dict(ckpt["opt_d"])
            if "sched_d" in ckpt:
                sched_d.load_state_dict(ckpt["sched_d"])
            if "scaler_d" in ckpt:
                scaler_d.load_state_dict(ckpt["scaler_d"])
        except RuntimeError as _e_disc:
            print(f"  [Warn] 判别器结构已升级为轻量化 Vocos MRD，跳过旧 disc 权重并重新初始化判别器（生成器与步数完整保留）: {_e_disc}")
        _voc_resume_ckpt = None
        print(f"  -> 从 step={step}/{total_steps} 无缝继续训练！")

    gta_dir = None
    gta_prob = float(CFG.get("vocoder_gta_prob", 0.25))
    # 声学对齐健康门控：若主力声学模型发生 dur==1 > 35% 坍缩，自动禁用 GTA 混合以防糊谱污染声码器
    _primary_name = EXPERIMENTS[0][0] if EXPERIMENTS else "E3_chunk_attn_C4_L8"
    _primary_hist = TRAIN_HISTORIES.get(_primary_name) or TRAIN_HISTORIES.get("E3_chunk_attn_C4_L8") or (next(iter(TRAIN_HISTORIES.values())) if TRAIN_HISTORIES else {})
    _d1_list = _primary_hist.get("val_dur1_pct") or []
    if _d1_list and min(_d1_list) > 0.35:
        print(f"[GTA Gate Warn] 检测到声学模型最小 dur==1 比例为 {min(_d1_list):.1%} (>35%)，自动禁用 GTA 混合以保护声码器音质！", flush=True)
        gta_prob = 0.0
    if primary_acoustic_model is not None and gta_prob > 0.0 and s2_steps > 0:
        _gta_tag = "gta_mels" if _primary_name == "E3_chunk_attn_C4_L8" else f"gta_mels_{_primary_name}"
        gta_dir = build_gta_mel_cache(primary_acoustic_model, DATASET_META["train"], VOC_LOCAL_DIR / _gta_tag)
    # a11.1: Stage 2 前 75% 用 100% 纯真声 Mel 锁死自然谐波与连续相位，仅在末 25% 低 LR 温和混入 GT-F0 对齐 GTA 适应预测谱纹理
    gta_start_ratio = float(CFG.get("vocoder_gta_start_ratio", 0.75))
    gta_start_step = s1_steps + int(s2_steps * gta_start_ratio) if gta_dir is not None else total_steps + 1

    voc_seg_frames = 64  # 16,384 采样点 (~0.68s)，与官方 Vocos 24kHz 一致，兼顾低频覆盖与 T4/4090 训练吞吐
    drop_l = len(DATASET_META["train"]) >= voc_bs
    drop_l_s1 = len(DATASET_META["train"]) >= voc_s1_bs
    _voc_nw = CFG["num_workers"]
    _use_voc_ram = bool(CFG.get("ram_cache", True)) and (len(DATASET_META["train"]) <= 15000) and (os.name != "nt" or _voc_nw == 0)
    _voc_shared_cache = preload_vocoder_ram_cache(DATASET_META["train"]) if _use_voc_ram else None
    voc_loader_s1 = DataLoader(
        VocoderDataset(DATASET_META["train"], seg_frames=voc_seg_frames, gta_dir=None, gta_prob=0.0, shared_cache=_voc_shared_cache),
        batch_size=voc_s1_bs, shuffle=True, num_workers=_voc_nw,
        pin_memory=torch.cuda.is_available(), drop_last=drop_l_s1,
        persistent_workers=(_voc_nw > 0), **({"prefetch_factor": 4} if _voc_nw > 0 else {}),
    )
    voc_loader_s2_nogta = voc_loader_s1 if voc_s1_bs == voc_bs else DataLoader(
        VocoderDataset(DATASET_META["train"], seg_frames=voc_seg_frames, gta_dir=None, gta_prob=0.0, shared_cache=_voc_shared_cache),
        batch_size=voc_bs, shuffle=True, num_workers=_voc_nw,
        pin_memory=torch.cuda.is_available(), drop_last=drop_l,
        persistent_workers=(_voc_nw > 0), **({"prefetch_factor": 4} if _voc_nw > 0 else {}),
    )
    voc_loader_s2 = DataLoader(
        VocoderDataset(DATASET_META["train"], seg_frames=voc_seg_frames, gta_dir=gta_dir, gta_prob=gta_prob, shared_cache=_voc_shared_cache),
        batch_size=voc_bs, shuffle=True, num_workers=_voc_nw,
        pin_memory=torch.cuda.is_available(), drop_last=drop_l,
        persistent_workers=(_voc_nw > 0), **({"prefetch_factor": 4} if _voc_nw > 0 else {}),
    )
    mel_gpu = VocosCompatibleMel(CFG["sample_rate"], CFG["n_fft"], CFG["hop_length"], CFG["n_mels"]).to(DEVICE)
    amp_tag = ("bf16" if voc_amp_dtype == torch.bfloat16 else "fp16+GradScaler") if voc_amp_enabled else "fp32"
    print(f"[Vocoder Config] s1_bs={voc_s1_bs}, bs={voc_bs} | seg_frames={voc_seg_frames} ({voc_seg_frames * CFG['hop_length']} samples) | amp={amp_tag} | Stage1={s1_steps}, Stage2={s2_steps} (GTA@{gta_start_step}, p={gta_prob:.2f}) | disc_every={voc_disc_every} | ema={voc_ema_decay}", flush=True)

    # 默认开启：声码器纯实数 ConvNeXt 主干 (blocks + norm_out) 走 torch.compile(default / Triton 算子融合)，避开 rfft/irfft 复数算子
    # 且不使用 CUDA Graph，避免与 Stage 2 判别器 CUDA Graph 静态输出池冲突；不改动 voc.state_dict() 键名，失败自动回退 eager。
    class _VocBackboneView(nn.Module):
        def __init__(self, blocks, norm_out):
            super().__init__()
            self.blocks = blocks
            self.norm_out = norm_out
        def forward(self, h):
            for blk in self.blocks:
                h = blk(h)
            return self.norm_out(h)

    _bb_view = _VocBackboneView(voc.blocks, voc.norm_out)
    _bb_call = None
    if bool(CFG.get("vocoder_compile_backbone", True)) and DEVICE.type == "cuda":
        try:
            _bb_call = torch.compile(_bb_view, mode="default")
            print("[Vocoder] ConvNeXt 纯实数主干已默认启用 torch.compile(default / Triton 融合)", flush=True)
        except Exception as _e_bb:
            print(f"[Warn] 声码器主干 torch.compile 不可用，回退 eager: {_e_bb}", flush=True)
            _bb_call = None

    # 默认开启：Stage 2 判别器前向走 torch.compile(reduce-overhead / CUDA Graph)。判别器输入形状静态（bs x seg_frames 固定），
    # CUDA Graph 把成串 2D 小卷积合并为一次重放，消除逐算子 CPU 发射开销；编译或调用失败自动回退 eager。
    _disc_call = disc
    if bool(CFG.get("vocoder_compile_disc", True)) and DEVICE.type == "cuda":
        try:
            _disc_call = torch.compile(disc, mode="reduce-overhead")
            print("[Vocoder] 判别器前向已启用 torch.compile(reduce-overhead / CUDA Graph)，首个 GAN 步将触发编译（约 1 分钟）", flush=True)
        except Exception as _e_comp:
            print(f"[Warn] 判别器 torch.compile 不可用，回退 eager: {_e_comp}", flush=True)
            _disc_call = disc

    _cg_mark_step = getattr(getattr(torch, "compiler", None), "cudagraph_mark_step_begin", None)

    def _disc_forward(*args, **kwargs):
        nonlocal _disc_call
        if _disc_call is not disc:
            try:
                if _cg_mark_step is not None:
                    _cg_mark_step()
                return _disc_call(*args, **kwargs)
            except Exception as _e_cgraph:
                print(f"[Warn] 编译版判别器调用失败，回退 eager: {type(_e_cgraph).__name__}: {_e_cgraph}", flush=True)
                _disc_call = disc
        return disc(*args, **kwargs)

    voc_hist_storage = VOC_STORAGE_DIR / "history.json"
    voc_hist_local = VOC_LOCAL_DIR / "history.json"
    voc_history = json.loads(voc_hist_storage.read_text(encoding="utf-8")) if (step > 0 and voc_hist_storage.exists()) else {
        "steps": [], "stft": [], "mel": [], "phase": [], "vf0": [], "vuv": [], "adv": [], "loss_d": []
    }
    t0 = time.time()
    last_backup_t = time.time()
    pbar = tqdm(total=total_steps, initial=step, desc="Train CausalVocosLite+Harm (Stage1->GAN->GAN+GTA)")

    def _backup_voc(cur_step: int, is_final: bool = False):
        nonlocal last_backup_t
        payload = {
            "step": cur_step, "arch_tag": ARCH_TAG,
            "voc_bs": voc_bs, "voc_s1_bs": voc_s1_bs, "s1_steps": s1_steps, "s2_steps": s2_steps,
            "voc": voc.state_dict(), "disc": disc.state_dict(),
            "voc_ema": ({k: v.cpu() for k, v in voc_ema.items()} if voc_ema is not None else None),
            "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
            "sched_g": sched_g.state_dict(), "sched_d": sched_d.state_dict(),
            "scaler_g": scaler_g.state_dict(), "scaler_d": scaler_d.state_dict(),
        }
        atomic_torch_save(payload, latest_local)
        sync_file_to_storage(latest_local, latest_storage)
        atomic_write_text(json.dumps(voc_history, indent=2), voc_hist_local)
        sync_file_to_storage(voc_hist_local, voc_hist_storage)
        if is_final:
            if voc_ema is not None:
                with torch.no_grad():
                    for k, p in _voc_param_items:
                        if k in voc_ema:
                            p.copy_(voc_ema[k].to(dtype=p.dtype))
                print(f"[Vocoder EMA] 已加载 Stage 2 EMA 平滑参数权重 (eff_decay={voc_ema_decay_eff:.5f}) 作为最终推理与导出权重（所有缓冲原样保留）", flush=True)
            atomic_torch_save(voc.state_dict(), final_local)
            sync_file_to_storage(final_local, final_storage)
            try:
                v_inf = copy.deepcopy(voc).to("cpu").eval()
                qv = torch.ao.quantization.quantize_dynamic(v_inf, {nn.Linear}, dtype=torch.qint8)
                v_int8_loc = VOC_LOCAL_DIR / "vocoder_int8.pt"
                atomic_torch_save(qv.state_dict(), v_int8_loc)
                sync_file_to_storage(v_int8_loc, VOC_STORAGE_DIR / "vocoder_int8.pt")
            except Exception as e:
                print(f"[Warn] Vocoder INT8 export skipped: {e}")
            atomic_write_text(f"completed_step={cur_step}\n", done_local)
            sync_file_to_storage(done_local, done_storage)
        save_progress_status("vocoder", {"status": "done" if is_final else "running", "step": cur_step, "total_steps": total_steps})
        last_backup_t = time.time()

    last_loss_d_val = 0.0
    try:
        while step < total_steps:
            use_gta_now = (gta_dir is not None) and (step >= gta_start_step)
            cur_loader = voc_loader_s1 if step < s1_steps else (voc_loader_s2 if use_gta_now else voc_loader_s2_nogta)
            for mel_seg, f0_seg, uv_seg, wav_gt in cur_loader:
                if step >= total_steps:
                    break
                # 跨越 Stage 1 -> Stage 2 或非 GTA -> GTA 边界时立即跳出切换对应 batch/数据集 loader
                if (cur_loader is voc_loader_s1) and (step >= s1_steps) and (voc_s1_bs != voc_bs):
                    break
                if (cur_loader is not voc_loader_s2) and (gta_dir is not None) and (step >= gta_start_step):
                    break

                mel_seg = mel_seg.to(DEVICE, non_blocking=True)
                f0_seg = f0_seg.to(DEVICE, non_blocking=True)
                uv_seg = uv_seg.to(DEVICE, non_blocking=True)
                wav_gt = wav_gt.to(DEVICE, non_blocking=True)
                in_gan = step >= s1_steps

                # 谐波振荡器 F0 Scheduled Sampling：Stage 1 50% 用真声 F0 帮助 in_proj/head_proj 对齐真谐波，
                # Stage 2 前半段线性衰减 40% -> 0%，后半段 100% 用预测 F0 做到训推零落差
                if not in_gan:
                    p_gt_f0 = 0.50
                else:
                    s2_prog = float(step - s1_steps) / float(max(1, s2_steps))
                    p_gt_f0 = max(0.0, 0.40 * (1.0 - s2_prog / 0.50))
                use_gt_f0 = (p_gt_f0 > 0.0 and random.random() < p_gt_f0)

                def _voc_fwd():
                    nonlocal _bb_call
                    if _bb_call is not None:
                        try:
                            return voc.forward_with_aux(
                                mel_seg,
                                f0_override=(f0_seg if use_gt_f0 else None),
                                uv_override=(uv_seg if use_gt_f0 else None),
                                return_head_aux=True,
                                blocks_fn=_bb_call,
                            )
                        except Exception as _e_bb_run:
                            print(f"[Warn] 编译版声码器主干调用失败，回退 eager: {type(_e_bb_run).__name__}: {_e_bb_run}", flush=True)
                            _bb_call = None
                    return voc.forward_with_aux(
                        mel_seg,
                        f0_override=(f0_seg if use_gt_f0 else None),
                        uv_override=(uv_seg if use_gt_f0 else None),
                        return_head_aux=True,
                    )
                with torch.amp.autocast("cuda", dtype=voc_amp_dtype, enabled=voc_amp_enabled):
                    wav_pred, vf0_pred, vuv_logit, head_aux = _voc_fwd()
                L_min = min(wav_pred.shape[-1], wav_gt.shape[-1])
                wav_pred, wav_gt = wav_pred[:, :L_min], wav_gt[:, :L_min]
                # a11: 裁去切片两端各 n_fft//2 (512 采样) 缺 OLA 上下文的边缘帧，并对双方做对称去直流防判别器极低频作弊
                _edge_trim = CFG["n_fft"] // 2
                if L_min > 2 * _edge_trim + 2048:
                    wav_pred_c = wav_pred[:, _edge_trim : L_min - _edge_trim]
                    wav_gt_c = wav_gt[:, _edge_trim : L_min - _edge_trim]
                else:
                    wav_pred_c, wav_gt_c = wav_pred, wav_gt
                wav_pred_dc = wav_pred_c - wav_pred_c.mean(dim=-1, keepdim=True)
                wav_gt_dc = wav_gt_c - wav_gt_c.mean(dim=-1, keepdim=True)

                loss_d_val = last_loss_d_val if in_gan else 0.0
                if in_gan and ((step - s1_steps) % voc_disc_every == 0):
                    opt_d.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=voc_amp_dtype, enabled=voc_amp_enabled):
                        ro, fo, _, _ = _disc_forward(wav_gt_dc, wav_pred_dc.detach())
                        loss_d = sum(torch.mean((r.float() - 1.0) ** 2) + torch.mean(f.float() ** 2) for r, f in zip(ro, fo))
                    loss_d_val = float(loss_d.item())
                    last_loss_d_val = loss_d_val
                    loss_d_mean = loss_d_val / float(max(1, len(ro)))
                    # a11.1 判别器坍缩护栏：按单判别器均值 (LSGAN 平衡点=0.50，健康区 0.40–0.48) 判断，
                    # 仅当单判别器均值 < 0.25（8 判别器总和 < 2.0，过度压制生成器）时暂缓本次 D 更新
                    if loss_d_mean >= 0.25:
                        try:
                            scaler_d.scale(loss_d).backward()
                        except RuntimeError as _e_dbw:
                            if _disc_call is disc:
                                raise
                            print(f"[Warn] 编译版判别器 D-backward 失败，回退 eager 重算本步: {_e_dbw}", flush=True)
                            _disc_call = disc
                            opt_d.zero_grad(set_to_none=True)
                            with torch.amp.autocast("cuda", dtype=voc_amp_dtype, enabled=voc_amp_enabled):
                                ro, fo, _, _ = disc(wav_gt_dc, wav_pred_dc.detach())
                                loss_d = sum(torch.mean((r.float() - 1.0) ** 2) + torch.mean(f.float() ** 2) for r, f in zip(ro, fo))
                            scaler_d.scale(loss_d).backward()
                        scaler_d.unscale_(opt_d)
                        torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                        scaler_d.step(opt_d)
                        scaler_d.update()
                    else:
                        # 跳过 D-backward 时立即释放计算图引用，避免 CUDA Graph 静态输出池跨步滞留
                        del ro, fo, loss_d
                    sched_d.step()

                opt_g.zero_grad(set_to_none=True)
                loss_stft = multi_res_stft_loss(wav_pred_c, wav_gt_c)
                loss_phase = multi_res_phase_loss(wav_pred_c, wav_gt_c)
                loss_mel = F.l1_loss(mel_gpu(wav_pred_c), mel_gpu(wav_gt_c))
                # a11 Log-RMS 响度锚定：抑制 GAN 过驱动削波，保持与真声一致的动态响度
                _rms_p = torch.sqrt(wav_pred_dc.float().square().mean(dim=-1) + 1e-6)
                _rms_g = torch.sqrt(wav_gt_dc.float().square().mean(dim=-1) + 1e-6)
                loss_rms = F.l1_loss(torch.log(_rms_p), torch.log(_rms_g))
                # 独立监督谐波源的基频与清浊音头（_oscillate 已截断反向梯度，pitch_out 纯由本项精准锁频）
                v_mask = uv_seg > 0.5
                loss_vf0 = (F.l1_loss(vf0_pred.float(), f0_seg.float(), reduction="none") * v_mask).sum() / v_mask.sum().clamp(min=1)
                loss_vuv = F.binary_cross_entropy_with_logits(vuv_logit.float(), uv_seg.float())
                loss_pitch_osc = 3.0 * loss_vf0 + 1.0 * loss_vuv
                # a11 声码器头物理正则：约束声道滤波相位 p_h 慢变 + 残差相位锚定 + 浊音低频噪声保护
                loss_ph_smooth, loss_noise_prior = vocoder_head_reg_loss(
                    head_aux, uv_seg, n_fft=CFG["n_fft"], sample_rate=CFG["sample_rate"]
                )

                loss_adv_val, loss_adv_t = 0.0, None
                if in_gan:
                    # G-step 临时冻结判别器参数 + real 分支关梯度，跳过无用的判别器权重梯度 dw 与 real 激活图分配（数学 100% 等价）
                    for _p in disc.parameters():
                        _p.requires_grad_(False)
                    try:
                        with torch.amp.autocast("cuda", dtype=voc_amp_dtype, enabled=voc_amp_enabled):
                            _, fo, rfmaps, ffmaps = _disc_forward(wav_gt_dc, wav_pred_dc, no_grad_real=True)
                            loss_adv = sum(torch.mean((f.float() - 1.0) ** 2) for f in fo)
                            loss_fm = sum(
                                F.l1_loss(ff.float(), rf.float())
                                for rf_l, ff_l in zip(rfmaps, ffmaps)
                                for rf, ff in zip(rf_l[:-1], ff_l[:-1])
                            )
                        loss_adv_t = loss_adv  # 仅日志用：.item() 同步推迟到每 1000 步记录点，避免每步排空 GPU 流水线
                        # a11 Stage 2: Mel L1 (35.0) + 多分辨率相位 (3.0) + Log-RMS 响度锚定 + 双分支物理正则 + 3 通道 MRD/MPD
                        loss_g = (
                            1.0 * loss_stft + 35.0 * loss_mel + 3.0 * loss_phase
                            + float(CFG.get("vocoder_rms_weight", 0.2)) * loss_rms
                            + 0.15 * loss_ph_smooth + 0.05 * loss_noise_prior
                            + loss_adv + 2.0 * loss_fm + 1.0 * loss_pitch_osc
                        )
                        try:
                            scaler_g.scale(loss_g).backward()
                        except RuntimeError as _e_gbw:
                            if _disc_call is disc:
                                raise
                            print(f"[Warn] 编译版判别器 G-backward 失败，回退 eager 重算本步: {_e_gbw}", flush=True)
                            _disc_call = disc
                            opt_g.zero_grad(set_to_none=True)
                            # 重新构建生成器计算图后走 eager 判别器反向，避免原计算图已被部分释放触发二次 backward 异常
                            with torch.amp.autocast("cuda", dtype=voc_amp_dtype, enabled=voc_amp_enabled):
                                wav_pred, vf0_pred, vuv_logit, head_aux = voc.forward_with_aux(
                                    mel_seg,
                                    f0_override=(f0_seg if use_gt_f0 else None),
                                    uv_override=(uv_seg if use_gt_f0 else None),
                                    return_head_aux=True,
                                )
                            wav_pred = wav_pred[:, :L_min]
                            wav_pred_c = wav_pred[:, _edge_trim : L_min - _edge_trim] if L_min > 2 * _edge_trim + 2048 else wav_pred
                            wav_pred_dc = wav_pred_c - wav_pred_c.mean(dim=-1, keepdim=True)
                            loss_stft = multi_res_stft_loss(wav_pred_c, wav_gt_c)
                            loss_phase = multi_res_phase_loss(wav_pred_c, wav_gt_c)
                            loss_mel = F.l1_loss(mel_gpu(wav_pred_c), mel_gpu(wav_gt_c))
                            _rms_p = torch.sqrt(wav_pred_dc.float().square().mean(dim=-1) + 1e-6)
                            loss_rms = F.l1_loss(torch.log(_rms_p), torch.log(_rms_g))
                            loss_vf0 = (F.l1_loss(vf0_pred.float(), f0_seg.float(), reduction="none") * v_mask).sum() / v_mask.sum().clamp(min=1)
                            loss_vuv = F.binary_cross_entropy_with_logits(vuv_logit.float(), uv_seg.float())
                            loss_pitch_osc = 3.0 * loss_vf0 + 1.0 * loss_vuv
                            loss_ph_smooth, loss_noise_prior = vocoder_head_reg_loss(
                                head_aux, uv_seg, n_fft=CFG["n_fft"], sample_rate=CFG["sample_rate"]
                            )
                            with torch.amp.autocast("cuda", dtype=voc_amp_dtype, enabled=voc_amp_enabled):
                                _, fo, rfmaps, ffmaps = disc(wav_gt_dc, wav_pred_dc, no_grad_real=True)
                                loss_adv = sum(torch.mean((f.float() - 1.0) ** 2) for f in fo)
                                loss_fm = sum(
                                    F.l1_loss(ff.float(), rf.float())
                                    for rf_l, ff_l in zip(rfmaps, ffmaps)
                                    for rf, ff in zip(rf_l[:-1], ff_l[:-1])
                                )
                            loss_adv_t = loss_adv
                            loss_g = (
                                1.0 * loss_stft + 35.0 * loss_mel + 3.0 * loss_phase
                                + float(CFG.get("vocoder_rms_weight", 0.2)) * loss_rms
                                + 0.15 * loss_ph_smooth + 0.05 * loss_noise_prior
                                + loss_adv + 2.0 * loss_fm + 1.0 * loss_pitch_osc
                            )
                            scaler_g.scale(loss_g).backward()
                    finally:
                        for _p in disc.parameters():
                            _p.requires_grad_(True)
                else:
                    # a11.1 Stage 1: 热身期同步锁定跨帧相干相位、干净谐波/噪声分工与温和响度标尺
                    loss_g = (
                        15.0 * (loss_stft + loss_mel) + 5.0 * loss_phase
                        + 0.5 * loss_rms
                        + 0.25 * loss_ph_smooth + 0.10 * loss_noise_prior
                        + 2.0 * loss_pitch_osc
                    )
                    scaler_g.scale(loss_g).backward()

                scaler_g.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(voc.parameters(), 1.0)
                scaler_g.step(opt_g)
                scaler_g.update()
                sched_g.step()

                if in_gan and voc_ema_decay_eff > 0.0:
                    with torch.no_grad():
                        if voc_ema is None:
                            voc_ema = {k: p.detach().float().clone() for k, p in _voc_param_items}
                            _voc_ema_list = [voc_ema[k] for k in _voc_param_names]
                        else:
                            _one_m = 1.0 - voc_ema_decay_eff
                            if hasattr(torch, "_foreach_lerp_"):
                                torch._foreach_lerp_(_voc_ema_list, [p.detach().float() for p in _voc_param_tensors], _one_m)
                            else:
                                for e_t, p_t in zip(_voc_ema_list, _voc_param_tensors):
                                    e_t.mul_(voc_ema_decay_eff).add_(p_t.detach().float(), alpha=_one_m)

                step += 1
                pbar.update(1)
                if step % 200 == 0 or step == total_steps:
                    st_name = "GAN+GTA" if (in_gan and gta_dir is not None and step >= gta_start_step) else ("GAN" if in_gan else "SPEC")
                    pbar.set_postfix(
                        stage=st_name,
                        stft=f"{loss_stft.item():.3f}", mel=f"{loss_mel.item():.3f}",
                        phs=f"{loss_phase.item():.3f}", vf0=f"{loss_vf0.item():.3f}", d=f"{loss_d_val:.2f}",
                    )
                if step % 1000 == 0 or step == total_steps:
                    if loss_adv_t is not None:
                        loss_adv_val = float(loss_adv_t.item())
                    voc_history["steps"].append(step)
                    voc_history["stft"].append(round(loss_stft.item(), 4))
                    voc_history["mel"].append(round(loss_mel.item(), 4))
                    voc_history.setdefault("phase", []).append(round(loss_phase.item(), 4))
                    voc_history["vf0"].append(round(loss_vf0.item(), 4))
                    voc_history["vuv"].append(round(loss_vuv.item(), 4))
                    voc_history["adv"].append(round(loss_adv_val, 4))
                    voc_history["loss_d"].append(round(loss_d_val, 4))
                    voc_history.setdefault("ph_smooth", []).append(round(loss_ph_smooth.item(), 4))
                    voc_history.setdefault("noise_reg", []).append(round(loss_noise_prior.item(), 4))
                    print(
                        f"\n  [Voc step={step:5d}] stage={st_name} | stft={loss_stft.item():.3f} | mel={loss_mel.item():.3f} | "
                        f"phs={loss_phase.item():.3f} | ph_s={loss_ph_smooth.item():.3f} | nreg={loss_noise_prior.item():.3f} | "
                        f"vf0={loss_vf0.item():.3f} | vuv={loss_vuv.item():.3f} | adv={loss_adv_val:.3f} | d={loss_d_val:.3f}",
                        flush=True,
                    )

                if _STOP_REQUESTED:
                    _backup_voc(step, is_final=False)
                    print(f"\n[Emergency Backup Saved] CausalVocosLite 已安全保存至 step={step} -> {latest_storage}")
                    raise SystemExit(0)

                need_backup = (step % VOCODER_BACKUP_EVERY_STEPS == 0) or ((time.time() - last_backup_t) >= BACKUP_EVERY_MINUTES * 60.0)
                if need_backup and step < total_steps:
                    _backup_voc(step, is_final=False)
    except KeyboardInterrupt:
        _backup_voc(step, is_final=False)
        print(f"\n[KeyboardInterrupt Backup] CausalVocosLite 已紧急备份至 step={step} -> {latest_storage}")
        raise
    finally:
        pbar.close()

    _backup_voc(step, is_final=True)
    print(f"[Done] CausalVocosLite+Harm 闭环训练完成（耗时 {(time.time()-t0)/60:.1f} min），已保存至: {VOC_STORAGE_DIR}")
    return voc.eval()


CAUSAL_VOCODER = None
if CFG["vocoder_mode"] in ("both", "causal_vocos_lite"):
    _primary_k = EXPERIMENTS[0][0] if EXPERIMENTS else "E3_chunk_attn_C4_L8"
    _primary_m = TRAINED_MODELS.get(_primary_k) or TRAINED_MODELS.get("E3_chunk_attn_C4_L8") or (next(iter(TRAINED_MODELS.values())) if TRAINED_MODELS else None)
    CAUSAL_VOCODER = train_or_load_causal_vocoder(primary_acoustic_model=_primary_m)

# #############################################################################
# Cell 10: 评测音频合成（含动态低延迟首包流式调度）
# #############################################################################
GOLDEN_ZH = [
    ("zh_qa_01", "你好，请问今天北京的天气怎么样？"),
    ("zh_qa_02", "好的，已经帮你把明早七点的闹钟设置好了。"),
    ("zh_poly_01", "中国人民银行行长今天上午发表了重要讲话。"),
    ("zh_poly_02", "这件事情非常重，我们不要重复同样的错误。"),
    ("zh_sandhi_01", "你好，我想去展览馆买把好雨伞。"),
    ("zh_erhua_01", "这儿有一点儿水，咱们过一会儿再看一看吧。"),
    ("zh_tn_01", "今年是2026年，同比增长了18.5%。"),
    ("zh_short_01", "好的，没问题。"),
    ("zh_short_02", "收到，马上处理。"),
    ("zh_long_01", "在嵌入式设备上实现端侧语音合成时，需要在自然度、首包延迟和纯中央处理器算力占用之间找到一个非常精准的平衡点。"),
    ("zh_cs_01", "帮我把 Wi-Fi 切换到 5G，顺便查一下今天的 API latency。"),
]
GOLDEN_EN = [
    ("en_qa_01", "Hello, how is the weather in San Francisco today?"),
    ("en_qa_02", "Sure, I have set your alarm for seven thirty tomorrow morning."),
    ("en_short_01", "Got it, no problem."),
    ("en_short_02", "Sure thing."),
    ("en_tech_01", "Streaming text to speech requires low latency and consistent speaker identity."),
    ("en_long_01", "Running neural speech synthesis directly on an embedded Linux processor eliminates cloud round trips while protecting user privacy."),
]


def build_eval_suite():
    suite = []
    for e in DATASET_META["val"][: CFG["eval_max_utts"]]:
        suite.append({"utt_id": f"val_{e['utt_id']}", "text": e["text"], "feat_path": e["feat_path"], "is_val": True,
                      "bznsyp_prosody_items": e.get("bznsyp_prosody_items")})
    extras = GOLDEN_ZH if CFG["dataset_source"] == "bznsyp" else (GOLDEN_EN if CFG["dataset_source"] == "ljspeech" else GOLDEN_ZH + GOLDEN_EN)
    for uid, txt in extras:
        suite.append({"utt_id": uid, "text": txt, "feat_path": None, "is_val": False})
    return suite


EVAL_SUITE = build_eval_suite()
print(f"评测集构建完成：共 {len(EVAL_SUITE)} 句（含真声参考 Val: {sum(x['is_val'] for x in EVAL_SUITE)} 句）")


def _eval_text_ids(text: str, bz_items=None):
    """评测句音系化：验证集句子带标贝 #1-#3 标注边界（与训练同分布）；无标注的黄金句走推理期分词近似边界。"""
    if bz_items:
        return FRONTEND.text_to_ids(text, bznsyp_prosody_items=[tuple(x) for x in bz_items])
    return FRONTEND.text_to_ids(text)


@torch.no_grad()
def synthesize_offline(model: AetherAcousticModel, text: str, vocoder, use_pretrained_vocos: bool = False, bz_items=None):
    pids, lids, bids = _eval_text_ids(text, bz_items)
    mel_norm, _, _, _ = model.infer_offline(
        torch.tensor([pids], dtype=torch.long, device=DEVICE),
        torch.tensor([lids], dtype=torch.long, device=DEVICE),
        boundary_ids=torch.tensor([bids], dtype=torch.long, device=DEVICE),
    )
    mel = denorm_mel(mel_norm)
    wav = PRETRAINED_VOCOS.decode(mel) if (use_pretrained_vocos and PRETRAINED_VOCOS is not None) else vocoder(mel)
    return wav.squeeze(0).cpu().float().numpy(), mel.squeeze(0).cpu().float().numpy()


@torch.no_grad()
def synthesize_streaming(model: AetherAcousticModel, text: str, vocoder: CausalVocosLite, bz_items=None):
    """动态双档低延迟流式合成：首包仅需攒够 stream_mel_first_chunk (6帧≈64ms) 即刻出声，后续稳态走 16 帧块高吞吐。"""
    pids, lids, bids = _eval_text_ids(text, bz_items)
    pt = torch.tensor([pids], dtype=torch.long, device=DEVICE)
    lt = torch.tensor([lids], dtype=torch.long, device=DEVICE)
    bt = torch.tensor([bids], dtype=torch.long, device=DEVICE)
    T = pt.shape[1]
    ast_state = model.init_stream_state(1, device=DEVICE, dtype=torch.float32)
    voc_state = vocoder.init_state(1, device=DEVICE, dtype=torch.float32)
    mel_buf = torch.zeros(1, CFG["n_mels"], 0, device=DEVICE, dtype=torch.float32)
    wav_chunks, mel_chunks, seam_positions = [], [], []
    cur_samples = 0
    first_emitted = False
    t_step = CFG["stream_text_chunk"]

    for i in range(0, T, t_step):
        is_last = (i + t_step >= T)
        mc, ast_state = model.infer_stream_step(
            pt[:, i:i+t_step], lt[:, i:i+t_step], ast_state,
            is_final=is_last, boundary_chunk=bt[:, i:i+t_step],
        )
        if mc.shape[-1] > 0:
            mc_d = denorm_mel(mc)
            mel_chunks.append(mc_d)
            mel_buf = torch.cat([mel_buf, mc_d], dim=-1)
        while True:
            m_step = CFG["stream_mel_first_chunk"] if not first_emitted else CFG["stream_mel_chunk"]
            if mel_buf.shape[-1] < m_step:
                break
            wc, voc_state = vocoder.forward_step(mel_buf[:, :, :m_step], voc_state, is_final=False)
            mel_buf = mel_buf[:, :, m_step:]
            if wc.shape[-1] > 0:
                first_emitted = True
                if cur_samples > 0:
                    seam_positions.append(cur_samples)
                wav_chunks.append(wc.squeeze(0).cpu().float().numpy())
                cur_samples += wc.shape[-1]
        if is_last:
            wc, voc_state = vocoder.forward_step(mel_buf, voc_state, is_final=True)
            if wc.shape[-1] > 0:
                if cur_samples > 0:
                    seam_positions.append(cur_samples)
                wav_chunks.append(wc.squeeze(0).cpu().float().numpy())
                cur_samples += wc.shape[-1]

    wav = np.concatenate(wav_chunks) if wav_chunks else np.zeros(2400, dtype=np.float32)
    mel_all = torch.cat(mel_chunks, dim=-1).squeeze(0).cpu().float().numpy() if mel_chunks else np.zeros((CFG["n_mels"], 1))
    return wav, mel_all, seam_positions


EVAL_LOCAL_DIR = LOCAL_WORK / "eval_samples" / f"{CFG['eval_suffix']}"
EVAL_STORAGE_DIR = STORAGE_ROOT / "eval_samples" / f"{CFG['eval_suffix']}"
EVAL_LOCAL_DIR.mkdir(parents=True, exist_ok=True)

gt_dir = EVAL_LOCAL_DIR / "00_ground_truth"
gt_dir.mkdir(parents=True, exist_ok=True)
for item in EVAL_SUITE:
    if item["feat_path"] is not None:
        d = torch.load(item["feat_path"], map_location="cpu", weights_only=False)
        sf.write(gt_dir / f"{item['utt_id']}.wav", decode_wav_tensor(d["wav"]).numpy(), CFG["sample_rate"])
sync_dir_to_storage(gt_dir, EVAL_STORAGE_DIR / "00_ground_truth")

GENERATED_RECORDS = {}
use_pre_for_offline = (CAUSAL_VOCODER is None)

# a9: 评测合成阶段临时关闭 CUDA TF32，消除离线整句卷积与流式分块卷积的数值截断漂移（a8 曾放大至 Stream_MaxDiff=0.27）
_prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
_prev_tf32_cudnn = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else False
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
try:
    for exp_name, model in TRAINED_MODELS.items():
        exp_out_off = EVAL_LOCAL_DIR / exp_name / "offline"
        exp_out_str = EVAL_LOCAL_DIR / exp_name / "streaming"
        exp_out_pre = EVAL_LOCAL_DIR / exp_name / "pretrained_vocos"
        exp_out_off.mkdir(parents=True, exist_ok=True)
        if model.is_streaming and CAUSAL_VOCODER is not None:
            exp_out_str.mkdir(parents=True, exist_ok=True)
        if PRETRAINED_VOCOS is not None:
            exp_out_pre.mkdir(parents=True, exist_ok=True)

        recs = []
        for item in tqdm(EVAL_SUITE, desc=f"Synthesize {exp_name}"):
            wav_off, _ = synthesize_offline(
                model, item["text"],
                vocoder=CAUSAL_VOCODER if not use_pre_for_offline else PRETRAINED_VOCOS,
                use_pretrained_vocos=use_pre_for_offline,
                bz_items=item.get("bznsyp_prosody_items"),
            )
            p_off = exp_out_off / f"{item['utt_id']}.wav"
            sf.write(p_off, soft_limit_wav(wav_off), CFG["sample_rate"])

            p_pre = None
            if PRETRAINED_VOCOS is not None and not use_pre_for_offline:
                wav_pre, _ = synthesize_offline(model, item["text"], vocoder=None, use_pretrained_vocos=True, bz_items=item.get("bznsyp_prosody_items"))
                p_pre = exp_out_pre / f"{item['utt_id']}.wav"
                sf.write(p_pre, soft_limit_wav(wav_pre), CFG["sample_rate"])

            p_str, seams, stream_diff = None, [], 0.0
            if model.is_streaming and CAUSAL_VOCODER is not None:
                wav_str, _, seams = synthesize_streaming(model, item["text"], CAUSAL_VOCODER, bz_items=item.get("bznsyp_prosody_items"))
                p_str = exp_out_str / f"{item['utt_id']}.wav"
                sf.write(p_str, soft_limit_wav(wav_str), CFG["sample_rate"])
                L_min = min(len(wav_off), len(wav_str))
                stream_diff = float(np.max(np.abs(wav_off[:L_min] - wav_str[:L_min]))) if L_min > 0 else 0.0

            recs.append({
                "utt_id": item["utt_id"], "text": item["text"], "is_val": item["is_val"],
                "gt_wav": str(gt_dir / f"{item['utt_id']}.wav") if item["is_val"] else None,
                "off_wav": str(p_off), "str_wav": str(p_str) if p_str else None,
                "pre_wav": str(p_pre) if p_pre else None,
                "seams": seams, "stream_wav_max_diff": stream_diff,
                "boundary_src": "label" if item.get("bznsyp_prosody_items") else "heuristic",
            })
        GENERATED_RECORDS[exp_name] = recs
        sync_dir_to_storage(EVAL_LOCAL_DIR / exp_name, EVAL_STORAGE_DIR / exp_name)
finally:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = _prev_tf32_mm
        torch.backends.cudnn.allow_tf32 = _prev_tf32_cudnn

save_progress_status("synthesis", {"status": "done", "models": list(GENERATED_RECORDS.keys()), "utts_per_model": len(EVAL_SUITE)})
print(f"[Saved] 全部生成音频已归档至: {EVAL_STORAGE_DIR}")

# #############################################################################
# Cell 11: 自动打分、全链路 INT8 校验与 CPU 基准
# #############################################################################
import pandas as pd
from jiwer import wer as calc_wer

UTMOS_MODEL = None
try:
    print("[Eval] 加载 UTMOS (utmos22_strong)...")
    UTMOS_MODEL = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(DEVICE).eval()
except Exception as e:
    print(f"[Warn] UTMOS unavailable: {e}")

SQUIM_MODEL = None
try:
    print("[Eval] 加载 TorchAudio SQUIM_OBJECTIVE...")
    SQUIM_MODEL = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(DEVICE).eval()
except Exception as e:
    print(f"[Warn] SQUIM unavailable: {e}")

SPK_ENCODER = None
try:
    from resemblyzer import VoiceEncoder, preprocess_wav
    print("[Eval] 加载 Resemblyzer 声纹编码器...")
    SPK_ENCODER = VoiceEncoder(device=str(DEVICE))
except Exception as e:
    print(f"[Warn] Resemblyzer unavailable: {e}")

WHISPER_MODEL = None
WHISPER_MODEL_NAME = "small" if CFG["profile"] == "quick_smoke" else "large-v3-turbo"
WHISPER_ON_CUDA = False
try:
    from faster_whisper import WhisperModel
    if torch.cuda.is_available():
        try:
            print(f"[Eval] 加载 Faster-Whisper ({WHISPER_MODEL_NAME}, CUDA float16)...")
            _wm = WhisperModel(WHISPER_MODEL_NAME, device="cuda", compute_type="float16")
            list(_wm.transcribe(np.zeros(3200, dtype=np.float32), language="zh", beam_size=1)[0])
            WHISPER_MODEL = _wm
            WHISPER_ON_CUDA = True
        except Exception as e_cuda:
            print(f"[Warn] Faster-Whisper CUDA 不可用 ({e_cuda})，自动回退 CPU int8...")
            WHISPER_MODEL = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
            WHISPER_ON_CUDA = False
    else:
        print(f"[Eval] 加载 Faster-Whisper ({WHISPER_MODEL_NAME}, CPU int8)...")
        WHISPER_MODEL = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
except Exception as e:
    print(f"[Warn] Faster-Whisper unavailable: {e}")


def compute_mixed_error_rate(ref: str, hyp: str) -> float:
    def tokenize(s):
        s = FRONTEND.normalize_text(s).lower()
        return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", s)
    r_toks, h_toks = tokenize(ref), tokenize(hyp)
    return 0.0 if not r_toks else float(calc_wer(" ".join(r_toks), " ".join(h_toks)))


@torch.no_grad()
def score_utmos(wav_np: np.ndarray, sr: int = 24000) -> float:
    if UTMOS_MODEL is None:
        return float("nan")
    w16 = librosa.resample(wav_np, orig_sr=sr, target_sr=16000)
    return float(UTMOS_MODEL(torch.from_numpy(w16).unsqueeze(0).to(DEVICE), 16000).item())


@torch.no_grad()
def score_squim(wav_np: np.ndarray, sr: int = 24000):
    if SQUIM_MODEL is None:
        return float("nan"), float("nan"), float("nan")
    w16 = librosa.resample(wav_np, orig_sr=sr, target_sr=16000)
    stoi, pesq, sisdr = SQUIM_MODEL(torch.from_numpy(w16).unsqueeze(0).to(DEVICE))
    return float(pesq.item()), float(sisdr.item()), float(stoi.item())


def hf_2_8k_ratio(wav_np: np.ndarray, sr: int = 24000) -> float:
    spec = np.abs(np.fft.rfft(wav_np)) ** 2
    freqs = np.fft.rfftfreq(len(wav_np), 1.0 / sr)
    band = (freqs >= 2000.0) & (freqs <= 8000.0)
    return float(spec[band].sum() / (spec.sum() + 1e-8))


def detect_seam_click(wav_np: np.ndarray, seams: list, sr: int = 24000) -> float:
    if not seams:
        return 0.0
    diff = np.abs(np.diff(wav_np))
    win = int(0.005 * sr)
    global_rms = float(np.sqrt(np.mean(diff ** 2) + 1e-10))
    clicks = 0
    for pos in seams:
        lo, hi = max(0, pos - win), min(len(diff), pos + win)
        if hi <= lo:
            continue
        local_max = float(np.max(diff[lo:hi]))
        ref_lo, ref_hi = max(0, pos - 4 * win), min(len(diff), pos + 4 * win)
        local_rms = float(np.sqrt(np.mean(diff[ref_lo:ref_hi] ** 2) + 1e-10))
        if local_max > max(8.0 * local_rms, 10.0 * global_rms):
            clicks += 1
    return float(clicks) / len(seams)


def frame_rate_mod_ratio(wav_np: np.ndarray, sr: int = 24000, hop_length: int = 256) -> float:
    """检测帧率 (sr/hop = 93.75 Hz) 周期性包络调制比（|DFT(93.75Hz)| / DC）：
    实测健康声码器约 0.002-0.003，出现 iSTFT 相位电音时会飙升至 >= 0.008。"""
    env = np.abs(np.asarray(wav_np, dtype=np.float64))
    dc = float(env.sum())
    if dc < 1e-8 or env.size < hop_length * 4:
        return 0.0
    t = np.arange(env.size, dtype=np.float64)
    ang = (-2.0 * math.pi * (float(sr) / float(hop_length)) / float(sr)) * t
    re = float(np.dot(env, np.cos(ang)))
    im = float(np.dot(env, np.sin(ang)))
    return float(math.hypot(re, im) / dc)


def mel_formant_sharpness(wav_np: np.ndarray) -> float:
    """a10 新增：计算有声活动帧 100-bin Log-Mel 频率轴二阶曲率 |Δ²f|（直接量化声音是否发闷，GT 真声约 0.77，a9 曾仅 0.60）。"""
    w = np.asarray(wav_np, dtype=np.float32).reshape(-1)
    if w.size < CFG["n_fft"]:
        return float("nan")
    with torch.no_grad():
        m = MEL_EXTRACTOR(torch.from_numpy(w)).cpu().numpy()
    fe = m.mean(axis=0)
    act = fe > (float(np.percentile(fe, 90)) - 2.5)
    ma = m[:, act] if act.sum() >= 4 else m
    return float(np.abs(np.diff(ma, n=2, axis=0)).mean())


def count_energy_holes(wav_np: np.ndarray, hop_length: int = 256) -> int:
    """统计有声段内突发的 >12 dB (RMS < 0.35x 邻帧) OLA 相消能量空洞帧数（直接反映人耳断层感）。"""
    w = np.asarray(wav_np, dtype=np.float64)
    nf = w.size // hop_length
    if nf < 5:
        return 0
    frames = w[: nf * hop_length].reshape(nf, hop_length)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    holes = 0
    for f in range(2, nf - 2):
        nb = min(max(rms[f - 2], rms[f - 1]), max(rms[f + 1], rms[f + 2]))
        if nb > 0.05 and rms[f] < 0.35 * nb:
            holes += 1
    return int(holes)


def compute_asr_error(wav_or_path, ref_text: str, sr: int = 24000) -> float:
    global WHISPER_MODEL, WHISPER_ON_CUDA
    if WHISPER_MODEL is None:
        return float("nan")
    try:
        if isinstance(wav_or_path, (str, Path)):
            wav_np, sr = sf.read(str(wav_or_path), dtype="float32")
        else:
            wav_np = np.asarray(wav_or_path, dtype=np.float32)
        if wav_np.ndim > 1:
            wav_np = wav_np.mean(axis=-1)
        if len(wav_np) == 0:
            return 1.0
        w16 = librosa.resample(wav_np, orig_sr=sr, target_sr=16000) if sr != 16000 else wav_np
        w16 = np.ascontiguousarray(w16, dtype=np.float32)
        lang = "zh" if re.search(r"[\u4e00-\u9fff]", ref_text) else "en"
        try:
            segs, _ = WHISPER_MODEL.transcribe(w16, language=lang, beam_size=1)
            hyp = "".join(s.text for s in segs)
        except Exception as e_run:
            if WHISPER_ON_CUDA:
                from faster_whisper import WhisperModel
                WHISPER_MODEL = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8")
                WHISPER_ON_CUDA = False
                segs, _ = WHISPER_MODEL.transcribe(w16, language=lang, beam_size=1)
                hyp = "".join(s.text for s in segs)
            else:
                raise
        return compute_mixed_error_rate(ref_text, hyp)
    except Exception as e:
        print(f"[Warn] ASR scoring failed ({e}), returning NaN.")
        return float("nan")


def _safe_nanmean(vals) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    return float(valid.mean()) if valid.size > 0 else float("nan")


GT_REF_EMBS, GT_HF_RATIOS, GT_UTMOS_LIST, GT_SHARP_LIST = [], [], [], []
for item in EVAL_SUITE:
    if item["is_val"]:
        p = EVAL_LOCAL_DIR / "00_ground_truth" / f"{item['utt_id']}.wav"
        w, _ = sf.read(str(p), dtype="float32")
        GT_HF_RATIOS.append(hf_2_8k_ratio(w))
        GT_UTMOS_LIST.append(score_utmos(w))
        GT_SHARP_LIST.append(mel_formant_sharpness(w))
        if SPK_ENCODER is not None:
            GT_REF_EMBS.append(SPK_ENCODER.embed_utterance(preprocess_wav(w, source_sr=CFG["sample_rate"])))

GT_SPK_CENTROID = np.mean(GT_REF_EMBS, axis=0) if GT_REF_EMBS else None
if GT_SPK_CENTROID is not None:
    GT_SPK_CENTROID /= (np.linalg.norm(GT_SPK_CENTROID) + 1e-8)
GT_HF_MEAN = float(np.mean(GT_HF_RATIOS)) if GT_HF_RATIOS else 0.15
GT_UTMOS_MEAN = _safe_nanmean(GT_UTMOS_LIST)
GT_SHARP_MEAN = _safe_nanmean(GT_SHARP_LIST) if GT_SHARP_LIST else 0.77
print(f"[Gold Anchor] Ground-Truth UTMOS: {GT_UTMOS_MEAN:.3f} | 2-8kHz Ratio: {GT_HF_MEAN:.4f} | Formant |Δ²f|: {GT_SHARP_MEAN:.3f}")


@torch.no_grad()
def benchmark_cpu_2thread_and_int8(model: AetherAcousticModel, vocoder: CausalVocosLite, sample_text: str):
    """测量 2 线程纯 CPU 流式 RTF、两种口径的首包 TTFA，并验证剥离 Aligner 后的 INT8 量化精度漂移。
    - compute TTFA：整句文本在 t=0 已就绪，只计 TTS 自身计算耗时（与历史结果同口径）；
    - stream TTFA：t=0 记为 LLM 第一个 token 到达，文本按 CFG["llm_tok_rate"] × CFG["llm_chars_per_tok"] 逐字到达，
      每个文本块要等「其末音素所需的字符」到齐才能计算——包含 E3 提交首块前必须等满 C+L 音素的算法等待；
      不含 LLM 自身生成首 token 的延迟。两者都只代表本机桌面 CPU，不代表目标 ARM 板。"""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    m_cpu = model.to("cpu").eval()
    v_cpu = vocoder.to("cpu").eval() if vocoder is not None else None
    pids, lids, bids = FRONTEND.text_to_ids(sample_text)
    pt = torch.tensor([pids], dtype=torch.long)
    lt = torch.tensor([lids], dtype=torch.long)
    bt = torch.tensor([bids], dtype=torch.long)
    T = pt.shape[1]
    t_step = CFG["stream_text_chunk"]
    tok_rate = max(float(CFG["llm_tok_rate"]), 1e-6)
    chars_per_tok = max(float(CFG["llm_chars_per_tok"]), 1e-6)
    # 逐前缀音系化，求每个文本块（到其末音素为止）所需的最少字符数；第 n 个字符到达时刻 = (n-1)/chars_per_tok/tok_rate
    norm_txt = FRONTEND.normalize_text(sample_text)
    need_chars, n_chars = [], 0
    for i in range(0, T, t_step):
        need_ph = min(i + t_step, T - 1) - 1  # 不含 <bos>/<eos>
        while n_chars < len(norm_txt) and len(FRONTEND.text_to_ids(norm_txt[:n_chars])[0]) - 2 < need_ph:
            n_chars += 1
        need_chars.append(n_chars)
    arrival_s = [max(n - 1, 0) / chars_per_tok / tok_rate for n in need_chars]

    def _run_once(paced: bool):
        if m_cpu.is_streaming and v_cpu is not None:
            clock, ttfa_ms, total_samples = 0.0, None, 0
            ast_st = m_cpu.init_stream_state(1, device=torch.device("cpu"), dtype=torch.float32)
            voc_st = v_cpu.init_state(1, device=torch.device("cpu"), dtype=torch.float32)
            mel_buf = torch.zeros(1, CFG["n_mels"], 0)
            first_emitted, first_need = False, (len(norm_txt), T - 2)
            for ci, i in enumerate(range(0, T, t_step)):
                # paced：文本块到达后才能算，此前的计算与等待重叠；非 paced：整句已在手，纯累加计算耗时
                chunk_start_clock = max(clock, arrival_s[ci]) if paced else clock
                t0 = time.perf_counter()
                is_last = (i + t_step >= T)
                mc, ast_st = m_cpu.infer_stream_step(
                    pt[:, i:i+t_step], lt[:, i:i+t_step], ast_st,
                    is_final=is_last, boundary_chunk=bt[:, i:i+t_step],
                )
                if mc.shape[-1] > 0:
                    mel_buf = torch.cat([mel_buf, denorm_mel(mc)], dim=-1)
                while True:
                    m_step = CFG["stream_mel_first_chunk"] if not first_emitted else CFG["stream_mel_chunk"]
                    if mel_buf.shape[-1] < m_step:
                        break
                    wc, voc_st = v_cpu.forward_step(mel_buf[:, :, :m_step], voc_st, is_final=False)
                    mel_buf = mel_buf[:, :, m_step:]
                    total_samples += wc.shape[-1]
                    if wc.shape[-1] > 0:
                        first_emitted = True
                        if ttfa_ms is None:
                            # 首包一产出立刻记时，避免把同一文本块内后续 16 帧稳态块耗时算进 TTFA
                            ttfa_ms = (chunk_start_clock + (time.perf_counter() - t0)) * 1000.0
                            first_need = (need_chars[ci], min(i + t_step, T - 1) - 1)
                clock = chunk_start_clock + (time.perf_counter() - t0)
                if is_last:
                    t0 = time.perf_counter()
                    wc, voc_st = v_cpu.forward_step(mel_buf, voc_st, is_final=True)
                    total_samples += wc.shape[-1]
                    clock += time.perf_counter() - t0
                    if ttfa_ms is None and wc.shape[-1] > 0:
                        ttfa_ms = clock * 1000.0
            return clock / max(total_samples / CFG["sample_rate"], 1e-3), (ttfa_ms or 0.0), first_need
        t_start = time.perf_counter()
        mel = denorm_mel(m_cpu.infer_offline(pt, lt, boundary_ids=bt)[0])
        audio_sec = max((v_cpu(mel).shape[-1] if v_cpu is not None else mel.shape[-1] * CFG["hop_length"]) / CFG["sample_rate"], 1e-3)
        elapsed = time.perf_counter() - t_start
        wait_s = arrival_s[-1] if (paced and arrival_s) else 0.0
        return elapsed / audio_sec, (wait_s + elapsed) * 1000.0, (len(norm_txt), T - 2)

    _run_once(False); _run_once(True)
    runs = [_run_once(False) for _ in range(3)]
    rtf = float(np.median([x[0] for x in runs]))
    ttfa_ms = float(np.median([x[1] for x in runs]))
    paced = [_run_once(True) for _ in range(3)]
    ttfa_stream_ms = float(np.median([x[1] for x in paced]))
    first_chars, first_ph = paced[0][2]

    # 校验动态 INT8 量化对声学输出 Mel 的真实数值漂移
    int8_mel_l1 = float("nan")
    try:
        m_inf = m_cpu.export_inference_copy()
        q_m = torch.ao.quantization.quantize_dynamic(m_inf, {nn.Linear, nn.GRU}, dtype=torch.qint8)
        mel_fp32, dur_fp32, _, _ = m_cpu.infer_offline(pt, lt, boundary_ids=bt)
        h_q = q_m.encode_text(pt, lt, boundary_ids=bt)
        hf_q, _ = q_m.expand_frames(h_q, dur_fp32)
        mel_int8, _, _, _ = q_m.decode_from_frames(hf_q)
        int8_mel_l1 = float(F.l1_loss(mel_fp32, mel_int8).item())
    except Exception:
        pass

    model.to(DEVICE)
    if vocoder is not None:
        vocoder.to(DEVICE)
    torch.set_num_threads(prev_threads)
    return round(rtf, 4), round(ttfa_ms, 1), round(ttfa_stream_ms, 1), int(first_chars), int(first_ph), (round(int8_mel_l1, 4) if not math.isnan(int8_mel_l1) else None)

def compute_fair_composite_score(mean_utmos: float, mean_mer: float, mean_sim: float, rtf_2t: float, ttfa_ms: float, mean_click: float) -> float:
    """无截断失真、缺项按可用权重自动归一的综合评分（彻底修复旧版 UTMOS<1.5 归零与 MER=NaN 反奖 20 分的失真）。"""
    parts, weights = [], []
    if not np.isnan(mean_utmos):
        parts.append(np.clip((mean_utmos - 1.0) / 3.2, 0.0, 1.0) * 35.0); weights.append(35.0)
    if not np.isnan(mean_mer):
        parts.append(np.clip(1.0 - mean_mer, 0.0, 1.0) * 30.0); weights.append(30.0)
    if not np.isnan(mean_sim):
        parts.append(np.clip((mean_sim - 0.45) / 0.45, 0.0, 1.0) * 15.0); weights.append(15.0)
    s_lat = np.clip(1.0 - ttfa_ms / 250.0, 0.0, 1.0) * 10.0 + np.clip(1.0 - rtf_2t / 0.25, 0.0, 1.0) * 10.0
    parts.append(float(s_lat)); weights.append(20.0)
    raw_sum = float(sum(parts))
    w_sum = float(sum(weights))
    scaled = (raw_sum / max(w_sum, 1e-6)) * 100.0
    return round(max(0.0, scaled - 25.0 * mean_click), 2)


all_sample_rows, summary_rows = [], []
bench_text = GOLDEN_ZH[-2][1] if CFG["dataset_source"] != "ljspeech" else GOLDEN_EN[-1][1]
voc_params_m = count_params_m(CAUSAL_VOCODER) if CAUSAL_VOCODER is not None else 0.0
voc_int8_path = VOC_STORAGE_DIR / "vocoder_int8.pt"
voc_size_mb = (voc_int8_path.stat().st_size / 1e6) if voc_int8_path.exists() else (voc_params_m * 4.0)

for exp_name, model in TRAINED_MODELS.items():
    recs = GENERATED_RECORDS[exp_name]
    utmos_s, pesq_s, sisdr_s, stoi_s, mer_s, mer_zh_s, sim_s, hf_diff_s, sharp_s, click_s, mod93_s, hole_s, sdiff_s, utmos_pre_s = [], [], [], [], [], [], [], [], [], [], [], [], [], []
    for r in tqdm(recs, desc=f"Scoring {exp_name}"):
        eval_wav_path = r["str_wav"] if r["str_wav"] else r["off_wav"]
        wav, wav_sr = sf.read(eval_wav_path, dtype="float32")
        u = score_utmos(wav, sr=wav_sr)
        pesq, sisdr, stoi = score_squim(wav, sr=wav_sr)
        mer = compute_asr_error(wav, r["text"], sr=wav_sr)
        hfd = abs(hf_2_8k_ratio(wav, sr=wav_sr) - GT_HF_MEAN)
        clk = detect_seam_click(wav, r["seams"], sr=wav_sr) if r["str_wav"] else 0.0
        m93 = frame_rate_mod_ratio(wav, sr=wav_sr, hop_length=CFG["hop_length"])
        eholes = count_energy_holes(wav, hop_length=CFG["hop_length"])
        fsharp = mel_formant_sharpness(wav)
        sim = float("nan")
        if SPK_ENCODER is not None and GT_SPK_CENTROID is not None:
            emb = SPK_ENCODER.embed_utterance(preprocess_wav(wav, source_sr=wav_sr))
            sim = float(np.dot(emb / (np.linalg.norm(emb) + 1e-8), GT_SPK_CENTROID))
        u_pre = float("nan")
        if r["pre_wav"]:
            w_pre, w_pre_sr = sf.read(r["pre_wav"], dtype="float32")
            u_pre = score_utmos(w_pre, sr=w_pre_sr)
            utmos_pre_s.append(u_pre)
        utmos_s.append(u); pesq_s.append(pesq); sisdr_s.append(sisdr); stoi_s.append(stoi)
        mer_s.append(mer); sim_s.append(sim); hf_diff_s.append(hfd); sharp_s.append(fsharp); click_s.append(clk); mod93_s.append(m93); hole_s.append(eholes); sdiff_s.append(r["stream_wav_max_diff"])
        if not re.search(r"[A-Za-z]{2,}", r["text"]):
            mer_zh_s.append(mer)
        all_sample_rows.append({"model": exp_name, "utt_id": r["utt_id"], "text": r["text"], "UTMOS": u, "UTMOS_PreVocos": u_pre, "PESQ": pesq, "SI_SDR": sisdr, "MER": mer, "SIM": sim, "HF_2_8k_Diff": hfd, "Formant_Sharp": fsharp, "Seam_Click": clk, "Mod_93Hz": m93, "Energy_Holes": eholes, "Boundary_Src": r["boundary_src"]})

    rtf_2t, ttfa_ms, ttfa_stream_ms, first_chars, first_ph, int8_mel_diff = benchmark_cpu_2thread_and_int8(model, CAUSAL_VOCODER, bench_text)
    print(
        f"[Latency] {exp_name}: 首声前需 {first_ph} 个音素（≈{first_chars} 字）| compute TTFA={ttfa_ms:.1f} ms（整句在 t=0 已就绪）| "
        f"stream TTFA={ttfa_stream_ms:.1f} ms（t=0 为 LLM 首 token，按 {CFG['llm_tok_rate']:.0f} token/s × {CFG['llm_chars_per_tok']} 字/token 吐字，"
        f"不含 LLM 首生成延迟）\n          RTF / TTFA 均为本机桌面 CPU 2 线程实测，不代表目标 ARM 板。"
    )
    infer_params_m = sum(p.numel() for n, p in model.named_parameters() if not n.startswith(("aligner.", "mel_coarse_out.", "align_aux_head."))) / 1e6
    int8_path = STORAGE_ROOT / "runs" / f"{exp_name}_{CFG['acoustic_suffix']}" / "model_int8.pt"
    ac_size_mb = (int8_path.stat().st_size / 1e6) if int8_path.exists() else (infer_params_m * 4.0)
    e2e_params_m = round(infer_params_m + voc_params_m, 2)
    e2e_size_mb = round(ac_size_mb + voc_size_mb, 2)

    mean_utmos = _safe_nanmean(utmos_s)
    mean_utmos_pre = _safe_nanmean(utmos_pre_s)
    mean_mer, mean_mer_zh = _safe_nanmean(mer_s), _safe_nanmean(mer_zh_s)
    mean_sim, mean_pesq, mean_click = _safe_nanmean(sim_s), _safe_nanmean(pesq_s), float(np.mean(click_s))
    mean_mod93, total_holes = float(np.mean(mod93_s)), int(np.sum(hole_s))
    composite = compute_fair_composite_score(mean_utmos, mean_mer_zh if (CFG["dataset_source"] == "bznsyp" and not np.isnan(mean_mer_zh)) else mean_mer, mean_sim, rtf_2t, ttfa_ms, mean_click)

    summary_rows.append({
        "Model": exp_name, "Streaming": model.is_streaming, "Lookahead": model.lookahead,
        "Ac_Params_M": round(infer_params_m, 2), "E2E_Params_M": e2e_params_m, "E2E_INT8_MB": e2e_size_mb,
        "INT8_MelDiff": int8_mel_diff,
        "UTMOS↑": round(mean_utmos, 3), "UTMOS_PreVocos↑": round(mean_utmos_pre, 3) if not np.isnan(mean_utmos_pre) else None,
        "MER/CER↓": round(mean_mer, 4) if not np.isnan(mean_mer) else None,
        "MER_ZH↓": round(mean_mer_zh, 4) if not np.isnan(mean_mer_zh) else None,
        "SIM↑": round(mean_sim, 3) if not np.isnan(mean_sim) else None,
        "SQUIM_PESQ↑": round(mean_pesq, 3) if not np.isnan(mean_pesq) else None,
        "HF_2_8k_Diff↓": round(float(np.mean(hf_diff_s)), 4), "Formant_Sharp↑": round(_safe_nanmean(sharp_s), 3), "Seam_Click↓": round(mean_click, 4),
        "Mod_93Hz↓": round(mean_mod93, 4), "Energy_Holes↓": total_holes,
        "Stream_MaxDiff": f"{max(sdiff_s):.1e}", "CPU2T_RTF↓": rtf_2t,
        "CPU2T_TTFA_ms↓": ttfa_ms, "Stream_TTFA_ms↓": ttfa_stream_ms,
        "FirstAudio_TextChars": first_chars, "FirstAudio_Phonemes": first_ph,
        "Composite_Score↑": composite,
    })

LEADERBOARD = pd.DataFrame(summary_rows).sort_values("Composite_Score↑", ascending=False).reset_index(drop=True)
PER_SAMPLE_DF = pd.DataFrame(all_sample_rows)

report_local = LOCAL_WORK / "reports" / f"{CFG['eval_suffix']}"
report_storage = STORAGE_ROOT / "reports" / f"{CFG['eval_suffix']}"
report_local.mkdir(parents=True, exist_ok=True)
report_storage.mkdir(parents=True, exist_ok=True)

LEADERBOARD.to_csv(report_local / "leaderboard.csv", index=False)
LEADERBOARD.to_json(report_local / "leaderboard.json", orient="records", force_ascii=False, indent=2)
PER_SAMPLE_DF.to_csv(report_local / "per_sample_scores.csv", index=False)
sync_dir_to_storage(report_local, report_storage)

print(f"\n================ AetherTTS Phase 1 ({ARCH_TAG}) 评测报告 ================")
_in_nb = False
try:
    from IPython import get_ipython
    from IPython.display import display
    if get_ipython() is not None:
        display(LEADERBOARD)
        _in_nb = True
except Exception:
    pass
if not _in_nb:
    print(LEADERBOARD.to_string(index=False))
save_progress_status("evaluation", {"status": "done", "top_model": str(LEADERBOARD.iloc[0]["Model"]) if len(LEADERBOARD) else None})
print(f"\n[Saved] 评测报告已保存至: {report_storage}")

# #############################################################################
# Cell 12: 可视化与试听打分表
# #############################################################################
interactive_nb = False
try:
    from IPython import get_ipython
    from IPython.display import Audio, display, HTML
    interactive_nb = get_ipython() is not None
except Exception:
    pass

import matplotlib
if not interactive_nb:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

ax = axes[0]
for exp_name, hist in TRAIN_HISTORIES.items():
    if hist.get("steps"):
        ax.plot(hist["steps"], hist["val_mel"], marker="o", label=f"{exp_name} (mel)")
        if hist.get("val_f0"):
            ax.plot(hist["steps"], hist["val_f0"], linestyle="--", alpha=0.7, label=f"{exp_name} (voiced f0)")
        if hist.get("val_infer_mel"):
            # 真实推理路径 mel L1：best.pt 的选模分量（另有 dur_rel 相加）
            ax.plot(hist["steps"], hist["val_infer_mel"], marker="^", markersize=3, label=f"{exp_name} (infer mel, best.pt)")
ax.set_title("Validation Mel & Voiced F0 L1 Convergence")
ax.set_xlabel("Steps"); ax.set_ylabel("Validation L1"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)

ax = axes[1]
x = np.arange(len(LEADERBOARD))
ax.bar(x - 0.18, LEADERBOARD["UTMOS↑"].fillna(0), width=0.36, label="UTMOS (CausalVocosLite+Harm+GTA)")
if LEADERBOARD["UTMOS_PreVocos↑"].notna().any():
    ax.bar(x + 0.18, LEADERBOARD["UTMOS_PreVocos↑"].fillna(0), width=0.36, label="UTMOS (Pretrained Vocos)")
if not np.isnan(GT_UTMOS_MEAN):
    ax.axhline(GT_UTMOS_MEAN, color="red", linestyle="--", label=f"Gold GT ({GT_UTMOS_MEAN:.2f})")
ax.set_xticks(x); ax.set_xticklabels(LEADERBOARD["Model"], rotation=15, ha="right", fontsize=8)
ax.set_title("Naturalness (UTMOS)"); ax.set_ylim(0, 5.0); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

ax = axes[2]
_w = 0.38
ax.bar(x - _w / 2, LEADERBOARD["CPU2T_TTFA_ms↓"], width=_w, color="#4C78A8", alpha=0.85, label="Compute TTFA (text ready at t=0)")
ax.bar(x + _w / 2, LEADERBOARD["Stream_TTFA_ms↓"], width=_w, color="#E45756", alpha=0.85, label=f"Stream TTFA (LLM {CFG['llm_tok_rate']:.0f} tok/s)")
ax.axhline(150.0, color="green", linestyle="--", label="Target TTFA (150ms)")
ax.set_xticks(x); ax.set_xticklabels(LEADERBOARD["Model"], rotation=15, ha="right", fontsize=8)
ax.set_title("CPU 2-Thread First-Audio Latency (ms; desktop x86)"); ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=8)

plt.tight_layout()
chart_local = report_local / "comparison_charts.png"
plt.savefig(chart_local, dpi=150)
sync_file_to_storage(chart_local, report_storage / "comparison_charts.png")
if interactive_nb:
    plt.show()
else:
    plt.close(fig)

blind_rows = []
rng_b = random.Random(CFG["seed"] + 99)
model_names = list(TRAINED_MODELS.keys())
preview_utts = [u for u in EVAL_SUITE if not u["is_val"]][:6] or EVAL_SUITE[:6]

for u in preview_utts:
    if interactive_nb:
        display(HTML(f"<h4>[{u['utt_id']}] {u['text']}</h4>"))
    shuffled = list(model_names)
    rng_b.shuffle(shuffled)
    for label_idx, m_name in enumerate(shuffled):
        rec = next(r for r in GENERATED_RECORDS[m_name] if r["utt_id"] == u["utt_id"])
        wav_p = rec["str_wav"] if rec["str_wav"] else rec["off_wav"]
        tag = f"Candidate_{chr(65 + label_idx)}"
        blind_rows.append({"utt_id": u["utt_id"], "text": u["text"], "blind_tag": tag, "true_model": m_name, "wav_path": wav_p, "MOS_or_CMOS": "", "defect_tags": ""})
        if interactive_nb:
            print(f"  {tag}:")
            display(Audio(filename=wav_p, rate=CFG["sample_rate"]))

blind_df = pd.DataFrame(blind_rows)
blind_local = report_local / "blind_ab_listening_sheet.csv"
blind_df.to_csv(blind_local, index=False)
sync_file_to_storage(blind_local, report_storage / "blind_ab_listening_sheet.csv")
save_progress_status("all_complete", {"status": "done", "report_dir": str(report_storage)})
print(f"[Saved] 图表与试听质检表已保存至: {report_storage}")

if IS_COLAB and AUTO_UNASSIGN_COLAB:
    print("[Colab] 全部任务已完成并同步至 Google Drive，10 秒后自动释放 GPU 运行时...")
    time.sleep(10)
    from google.colab import runtime
    runtime.unassign()

# #############################################################################
# Cell 13: 可选教师造数（默认跳过）
# #############################################################################
RUN_TEACHER_SYNTH = os.environ.get("AETHER_TEACHER_SYNTH", "0") == "1"

if RUN_TEACHER_SYNTH:
    OUT_CUSTOM_DIR = STORAGE_ROOT / "datasets" / "custom_bilingual"
    (OUT_CUSTOM_DIR / "wavs").mkdir(parents=True, exist_ok=True)
    print(f"教师造数输出目录已就绪: {OUT_CUSTOM_DIR}")
    print("参考 docs/03_teacher_distillation_pipeline.md：放入合规干声 ref.wav -> 用 Qwen3-TTS / CosyVoice 批量合成 20-25h -> ASR+SIM+UTMOS 四重清洗 -> 设置 DATASET_SOURCE='custom_bilingual' 开训。")
else:
    print("当前跳过教师离线造数。")

print("[All Done] 独立 Python 实验全部执行完毕！", flush=True)
