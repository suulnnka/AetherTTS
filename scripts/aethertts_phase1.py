#!/usr/bin/env python3
"""
AetherTTS Phase 1 (a11.1) — 独立 Python 运行器（无需 Notebook / 无 exec-cell）。

由 scripts/sync_phase1_script.py 从 notebooks/AetherTTS_Colab_Phase1_Experiment.ipynb
确定性 1:1 生成（请勿手改本文件，修改 Notebook 后运行 sync_phase1_script.py 即可同步）。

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

# 全部已实现的架构注册表（保留 E0/E1/E2/E4 代码供归档对照或 --models 显式指定）
ALL_EXPERIMENTS = [
    ("E0_offline_bitransformer", "offline_transformer", 0),               # [归档保留] 离线全双向 Transformer
    ("E1_conv_unigru_L0",        "conv_gru",            0),               # [归档保留] 0 前瞻严格因果基线
    ("E1_conv_unigru_L8",        "conv_gru",            TEXT_LOOKAHEAD),  # [归档保留] 浅前瞻 + ConvNeXt + Uni-GRU
    ("E2_swa_L8",                "swa",                 TEXT_LOOKAHEAD),  # [归档保留] 浅前瞻 + 滑窗 SWA
    (PRIMARY_EXP_NAME,           "chunk_attn",          TEXT_LOOKAHEAD),  # ★ 唯一默认主力：5 层深双向分块前瞻 (C, L, W)
    ("E4_gated_deltanet_L8",     "gdn",                 TEXT_LOOKAHEAD),  # [归档保留] 浅前瞻 + 标准门控 DeltaNet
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
# Cell 3: 基础设施（Mel/F0+UV/中英音系与韵律前端）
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
from pypinyin import pinyin, Style

_EN_G2P = None
_EN_G2P_INIT_TRIED = False
_ZH_WORD_SEG = None
_ZH_WORD_SEG_TRIED = False
# 结构助词 / 体标记 / 复数标记永远附着在前一个词上，不自成韵律词
_ENCLITIC_PARTICLES = {"的", "地", "得", "了", "着", "过", "们"}
# 标贝韵律符 -> 控制字符占位符：解析前先替换，保护 #1 的数字不被 normalize_text 转成汉字
_BZ_MARK = {"#1": "\x01", "#2": "\x02", "#3": "\x03", "#4": "\x04"}
_BZ_MARK_CHARS = "".join(_BZ_MARK.values())


def _get_en_g2p():
    global _EN_G2P, _EN_G2P_INIT_TRIED
    if _EN_G2P_INIT_TRIED:
        return _EN_G2P
    _EN_G2P_INIT_TRIED = True
    # g2p_en 的 import 与 nltk.download 都没有超时参数：临时设 socket 超时，防代理 / 受限网络下无限挂起
    _prev_to = socket.getdefaulttimeout()
    socket.setdefaulttimeout(30.0)
    try:
        from g2p_en import G2p
        import nltk
        def _has_nltk(path):
            try:
                nltk.data.find(path)
                return True
            except LookupError:
                return False

        _tried_dl = set()

        def _dl_nltk(name):
            if name in _tried_dl:
                return False
            _tried_dl.add(name)
            try:
                ok = nltk.download(name, quiet=True)
            except Exception as _e_dl:
                print(f"[Warn] nltk.download({name}) 异常: {_e_dl}")
                return False
            if not ok:
                print(f"[Warn] nltk.download({name}) 失败")
            return bool(ok)

        if not _has_nltk("corpora/cmudict") and not _dl_nltk("cmudict"):
            raise RuntimeError("nltk 数据缺失 cmudict，请手动 nltk.download('cmudict') 或设置 NLTK_DATA")
        _taggers = [
            ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
            ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ]
        # 不同 NLTK 版本只需对应版本的 tagger（<3.8.2 用 legacy，>=3.8.2 用 _eng）：已有其一时先不触发网络下载，避免离线环境误杀或空等超时
        if not any(_has_nltk(p) for p, _ in _taggers):
            for _p, _n in _taggers:
                _dl_nltk(_n)
        _g2p = G2p()
        try:
            _g2p("test")
        except LookupError:
            # 仅安装了旧/新其中一版 tagger 与当前 NLTK 版本不匹配时，补下缺失的一版再试一次
            for _p, _n in _taggers:
                if not _has_nltk(_p):
                    _dl_nltk(_n)
            _g2p("test")
        _EN_G2P = _g2p
    except Exception as e:
        print(f"[Warn] g2p_en unavailable ({e})：英文词将退化为逐字母拼读，仅适合没有英文训练数据的场景。")
        _EN_G2P = None
    finally:
        socket.setdefaulttimeout(_prev_to)
    return _EN_G2P


def _get_zh_word_segmenter():
    """推理期韵律词边界的近似来源：jieba 词典分词取词首（标贝 #1 韵律词边界主要就是词边界）。
    无 jieba 时退化为「每 2 个音节一个边界」的机械规则并显式告警。"""
    global _ZH_WORD_SEG, _ZH_WORD_SEG_TRIED
    if _ZH_WORD_SEG_TRIED:
        return _ZH_WORD_SEG
    _ZH_WORD_SEG_TRIED = True
    try:
        import logging
        import jieba
        jieba.setLogLevel(logging.WARNING)
        jieba.lcut("预热")  # 在主线程完成词典加载，避免首次调用落在多线程里
        _ZH_WORD_SEG = jieba.lcut
    except Exception as e:
        print(f"[Warn] jieba unavailable ({e})：推理期韵律词边界退化为每 2 个音节一个（建议 pip install jieba）。")
        _ZH_WORD_SEG = None
    return _ZH_WORD_SEG


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(CFG["seed"])


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except Exception:
        return str(a) == str(b)


def _is_subpath(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def trim_process_memory():
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def decode_wav_tensor(w: torch.Tensor) -> torch.Tensor:
    return (w.float() / 32767.0) if w.dtype == torch.int16 else w.float()


def atomic_torch_save(obj, path: Path):
    """原子写盘，防止断电/断连写坏 checkpoint"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sync_file_to_storage(local_path: Path, storage_path: Path):
    """Colab 下原子同步到云盘；自建 4090 本地模式下若源与目标相同则零开销直接跳过"""
    if _same_path(local_path, storage_path):
        return
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = storage_path.with_suffix(storage_path.suffix + ".tmp")
    shutil.copy2(local_path, tmp_path)
    os.replace(tmp_path, storage_path)


def copy_from_storage_to_local(storage_path: Path, local_path: Path, chunk_mb: int = 8) -> Path:
    """将云盘大文件按 8MB 顺序分块复制到本地 SSD，避免在 DriveFS FUSE 上直接小块流式读取导致断连"""
    if _same_path(storage_path, local_path):
        return local_path
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    total = storage_path.stat().st_size
    copied = 0
    last_log = 0
    buf_sz = chunk_mb * 1024 * 1024
    with open(storage_path, "rb") as fsrc, open(tmp_path, "wb") as fdst:
        while True:
            buf = fsrc.read(buf_sz)
            if not buf:
                break
            fdst.write(buf)
            copied += len(buf)
            if total >= 200 * 1024 * 1024 and (copied - last_log) >= 256 * 1024 * 1024:
                last_log = copied
                print(f"  [Stage] {storage_path.name}: {copied / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    os.replace(tmp_path, local_path)
    return local_path


def sync_dir_to_storage(local_dir: Path, storage_dir: Path):
    if _same_path(local_dir, storage_dir):
        return
    storage_dir.mkdir(parents=True, exist_ok=True)
    for src in local_dir.rglob("*"):
        if src.is_file():
            rel = src.relative_to(local_dir)
            sync_file_to_storage(src, storage_dir / rel)


def atomic_write_text(text: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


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


# ------------------------------------------------------------------------------
# 24 kHz 100-bin Log-Mel 提取器（与 charactr/vocos-mel-24khz 100% 参数对齐）
# ------------------------------------------------------------------------------
class VocosCompatibleMel(nn.Module):
    def __init__(self, sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            center=True,
            power=1,
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        squeeze = False
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
            squeeze = True
        mel = self.mel_spec(wav)
        log_mel = torch.log(torch.clamp(mel, min=1e-7))
        return log_mel.squeeze(0) if squeeze else log_mel


MEL_EXTRACTOR = VocosCompatibleMel(
    sample_rate=CFG["sample_rate"],
    n_fft=CFG["n_fft"],
    hop_length=CFG["hop_length"],
    n_mels=CFG["n_mels"],
)


def load_and_normalize_wav(path: Path, target_sr: int = 24000) -> np.ndarray:
    """24kHz 重采样 + 首尾静音裁剪 + 有声段门控 RMS 响度归一化（消除句中长逗号停顿拉低均值造成的音量跳变）。"""
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr != target_sr:
        if sr > target_sr and sr % target_sr == 0:
            wav = scipy_signal.resample_poly(wav, 1, sr // target_sr).astype(np.float32, copy=False)
        elif target_sr > sr and target_sr % sr == 0:
            wav = scipy_signal.resample_poly(wav, target_sr // sr, 1).astype(np.float32, copy=False)
        else:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    _, idx = librosa.effects.trim(wav, top_db=35, frame_length=1024, hop_length=256)
    pad = int(0.04 * target_sr)
    start = max(0, idx[0] - pad)
    end = min(len(wav), idx[1] + pad)
    wav = wav[start:end]
    # 仅统计有声活动帧的 RMS，避免句中长停顿导致有声段被额外放大 +3~6 dB
    frame_rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=256, center=True)[0]
    thr = max(float(np.percentile(frame_rms, 95)) * 0.15, 1e-3) if frame_rms.size > 0 else 1e-3
    active = frame_rms > thr
    speech_rms = float(np.sqrt(np.mean(frame_rms[active] ** 2) + 1e-8)) if np.any(active) else float(np.sqrt(np.mean(wav ** 2) + 1e-8))
    wav = wav * (0.11 / max(speech_rms, 1e-4))
    peak = float(np.max(np.abs(wav))) + 1e-8
    if peak > 0.92:
        wav = wav * (0.92 / peak)
    return wav.astype(np.float32)


def extract_f0_and_energy(wav: np.ndarray, sr: int = 24000, hop_length: int = 256, n_frames: int = None):
    """a10 / v5：向量化 FFT-YIN (CMNDF 非周期性门控) + 归一化自相关 (NACF) + 频谱高低频比联合清浊音检测。
    彻底修复 v4 用纯 rms_gate 把 99.7% 高能清擦/塞擦音 (s/sh/x/ch/q/t/k/p/h/f) 误标为 uv=1 并灌入 70-150 Hz 伪 F0 的缺陷，
    同时通过 NACF 振幅不变性完整保留快速起振双元音与汉语三声嘎裂浊音，且仅在有效浊音帧上做中值/倍频修复避免清音假值污染边界。"""
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    frame_len = 1024
    pad = frame_len // 2
    if w.size == 0:
        nf = int(n_frames or 0)
        return np.zeros(nf, dtype=np.float32), np.full(nf, math.log(1e-5), dtype=np.float32), np.zeros(nf, dtype=np.float32)

    wp = np.pad(w, (pad, pad), mode="reflect" if w.size > pad else "constant")
    nf_raw = 1 + max(0, (wp.size - frame_len) // hop_length)
    frames = np.lib.stride_tricks.as_strided(
        wp, shape=(nf_raw, frame_len), strides=(wp.strides[0] * hop_length, wp.strides[0])
    )
    f_f64 = frames.astype(np.float64)
    rms = np.sqrt(np.mean(f_f64 ** 2, axis=1) + 1e-12).astype(np.float32)

    # 1) 向量化 FFT-YIN CMNDF + 能量归一化自相关 NACF（对元音起振/滑音幅值爬坡不变）
    fmin, fmax = 65.0, 600.0
    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_len // 2, int(math.ceil(sr / fmin)))
    W = frame_len - tau_max
    fft_n = 2048
    sq_cs = np.concatenate([np.zeros((nf_raw, 1), dtype=np.float64), np.cumsum(f_f64 ** 2, axis=1)], axis=1)
    e0 = sq_cs[:, W : W + 1]
    et = sq_cs[:, W : W + tau_max + 1] - sq_cs[:, : tau_max + 1]
    F1 = np.fft.rfft(f_f64[:, :W], n=fft_n, axis=1)
    F2 = np.fft.rfft(f_f64, n=fft_n, axis=1)
    r = np.fft.irfft(np.conj(F1) * F2, n=fft_n, axis=1)[:, : tau_max + 1]
    d = np.maximum(e0 + et - 2.0 * r, 0.0)
    cmndf = np.ones_like(d)
    run_sum = np.cumsum(d[:, 1:], axis=1)
    cmndf[:, 1:] = np.where(
        run_sum > 1e-12,
        d[:, 1:] * np.arange(1, tau_max + 1, dtype=np.float64)[None, :] / np.maximum(run_sum, 1e-12),
        1.0,
    )
    nacf = r / np.sqrt(np.maximum(e0 * et, 1e-18))

    sub = cmndf[:, tau_min : tau_max + 1]
    K = sub.shape[1]
    is_below = sub < 0.15
    is_local_min = np.zeros_like(sub, dtype=bool)
    if K >= 3:
        is_local_min[:, 1:-1] = (sub[:, 1:-1] <= sub[:, :-2]) & (sub[:, 1:-1] < sub[:, 2:])
    is_local_min[:, 0] = (sub[:, 0] < sub[:, 1]) if K > 1 else True
    is_local_min[:, -1] = (sub[:, -1] <= sub[:, -2]) if K > 1 else True
    cand = is_below & is_local_min
    k_best = np.where(cand.any(axis=1), np.argmax(cand, axis=1), np.argmin(sub, axis=1))
    row_idx = np.arange(nf_raw)
    ap = sub[row_idx, k_best].astype(np.float32)
    tau_int = tau_min + k_best
    nacf_peak = np.maximum(nacf[row_idx, tau_int], nacf[:, tau_min : tau_max + 1].max(axis=1)).astype(np.float32)

    tau_f = tau_int.astype(np.float64)
    inner = (tau_int > 0) & (tau_int < tau_max)
    if inner.any():
        ii, ti = row_idx[inner], tau_int[inner]
        y0, y1, y2 = cmndf[ii, ti - 1], cmndf[ii, ti], cmndf[ii, ti + 1]
        den = y0 - 2.0 * y1 + y2
        shift = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
        tau_f[inner] = ti + np.clip(shift, -0.5, 0.5)
    f0 = (float(sr) / np.maximum(tau_f, 1.0)).astype(np.float32)

    # 2) 频谱高低频能量比 (>=3 kHz 清擦音区 vs 80-1500 Hz 浊音共振峰区)
    hann = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame_len, dtype=np.float64) / float(frame_len)))).astype(np.float32)
    P = np.abs(np.fft.rfft(frames * hann[None, :], axis=1)) ** 2
    freqs = np.linspace(0.0, sr / 2.0, frame_len // 2 + 1)
    e_hi = P[:, freqs >= 3000.0].sum(axis=1)
    e_lo = P[:, (freqs >= 80.0) & (freqs < 1500.0)].sum(axis=1)
    hi_ratio = (e_hi / (e_lo + e_hi + 1e-12)).astype(np.float32)

    if n_frames is not None:
        def _fit(arr):
            return np.pad(arr, (0, n_frames - len(arr)), mode="edge") if len(arr) < n_frames else arr[:n_frames]
        f0, rms, ap, nacf_peak, hi_ratio = (_fit(x) for x in (f0, rms, ap, nacf_peak, hi_ratio))

    # 3) 双门控清浊音判定：
    #    - 门控 A (强周期): ap < 0.32 & hi_ratio < 0.55（覆盖清晰元音与浊擦音 r）
    #    - 门控 B (低频共振峰主导 + NACF 周期性): hi_ratio < 0.28 & nacf_peak > 0.38（保住双元音快起振与三声嘎裂音）
    #    - 门控 C (高频主导但极端强周期): hi_ratio >= 0.55 & ap < 0.14 & nacf_peak > 0.75（100% 剔除清擦/塞擦/送气辅音）
    rms_gate = max(0.006, float(np.percentile(rms, 90)) * 0.06) if len(rms) > 0 else 0.006
    is_periodic = (
        ((ap < 0.32) & (hi_ratio < 0.55))
        | ((hi_ratio < 0.28) & (nacf_peak > 0.38))
        | ((hi_ratio >= 0.55) & (ap < 0.14) & (nacf_peak > 0.75))
    )
    uv = (rms > rms_gate) & (f0 > 68.0) & (f0 < 580.0) & is_periodic

    # 形态学去噪：剔除孤立 1 帧伪浊音毛刺，同时修补元音内部孤立 1 帧瞬态凹陷
    if len(uv) >= 3:
        isolated_v = uv[1:-1] & (~uv[:-2]) & (~uv[2:])
        uv[1:-1] = uv[1:-1] & (~isolated_v)
        isolated_u = (~uv[1:-1]) & uv[:-2] & uv[2:] & (rms[1:-1] > rms_gate) & (hi_ratio[1:-1] < 0.40) & (nacf_peak[1:-1] > 0.35)
        uv[1:-1] = uv[1:-1] | isolated_u

    # 仅在有效浊音帧上做 3 点中值滤波与倍频跳变修复（避免清音帧假 F0 跨边界污染浊音起点）
    log_f0 = np.zeros_like(f0, dtype=np.float32)
    if uv.any():
        voiced_idx = np.where(uv)[0]
        f0_v = f0[voiced_idx].copy()
        if len(f0_v) >= 3:
            f0_v = scipy_signal.medfilt(f0_v, kernel_size=3).astype(np.float32)
            nb_mean = 0.5 * (f0_v[:-2] + f0_v[2:])
            ratio = f0_v[1:-1] / np.maximum(nb_mean, 1e-4)
            bad_oct = (ratio > 1.75) | (ratio < 0.57)
            if np.any(bad_oct):
                f0_mid = f0_v[1:-1].copy()
                f0_mid[bad_oct] = nb_mean[bad_oct]
                f0_v[1:-1] = f0_mid
        voiced_vals = np.log(np.clip(f0_v, 65.0, 600.0))
        log_f0 = np.interp(np.arange(len(f0)), voiced_idx, voiced_vals).astype(np.float32)
    log_energy = np.log(np.clip(rms, 1e-5, None)).astype(np.float32)
    return log_f0, log_energy, uv.astype(np.float32)


# ------------------------------------------------------------------------------
# 完备中英双语与混读音素前端 (a5 / v3)
#   - 区分齐齿呼 i 与舌尖前/后元音 ii (zi/ci/si) / iii (zhi/chi/shi/ri)
#   - 还原 y/w 零声母与 iu->iou / ui->uei / un->uen / ue->ve 省写，覆盖全部 20,901 个 CJK 汉字零 <unk>
#   - 显式儿化韵尾 zh_er_coda + 完整「一 / 不 / A-一-A / 双音节韵律步三声」变调
#   - 用音素级韵律边界标记 boundary_ids 替代抢占连读辅音帧的 <sp>：
#       0 = 音节内非首音素（韵母 / 儿化尾），1 = 韵律词内音节首，2 = 韵律词首（标贝 #1 / 分词词首），
#       3 = 韵律短语首（#2），4 = 语调短语首（#3 / 标点之后 / 句首）；训练用标注，推理用分词近似
# ------------------------------------------------------------------------------
ZH_INITIALS = [
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s", "y", "w",
]
ZH_FINALS_BASE = [
    "a", "o", "e", "i", "ii", "iii", "u", "v", "er",
    "ai", "ei", "ao", "ou", "ia", "ie", "ua", "uo", "ve",
    "iao", "iou", "uai", "uei",
    "an", "en", "in", "vn", "ang", "eng", "ing", "ong",
    "ian", "uan", "van", "uen", "iang", "uang", "ueng", "iong",
]
EN_ARPABET = [
    "AA0", "AA1", "AA2", "AE0", "AE1", "AE2", "AH0", "AH1", "AH2", "AO0", "AO1", "AO2",
    "AW0", "AW1", "AW2", "AY0", "AY1", "AY2", "B", "CH", "D", "DH",
    "EH0", "EH1", "EH2", "ER0", "ER1", "ER2", "EY0", "EY1", "EY2", "F", "G", "HH",
    "IH0", "IH1", "IH2", "IY0", "IY1", "IY2", "JH", "K", "L", "M", "N", "NG",
    "OW0", "OW1", "OW2", "OY0", "OY1", "OY2", "P", "R", "S", "SH", "T", "TH",
    "UH0", "UH1", "UH2", "UW0", "UW1", "UW2", "V", "W", "Y", "Z", "ZH",
]
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", ",", ".", "?", "!", ";", ":"]

_Y_RESTORE = {
    "u": "v", "ue": "ve", "uan": "van", "un": "vn",
    "a": "ia", "e": "ie", "ao": "iao", "ou": "iou",
    "an": "ian", "ang": "iang", "ong": "iong",
}
_W_RESTORE = {
    "a": "ua", "o": "uo", "ai": "uai", "ei": "uei",
    "an": "uan", "en": "uen", "ang": "uang", "eng": "ueng",
}
_ABBREV_RESTORE = {"iu": "iou", "ui": "uei", "un": "uen"}
_NASAL_SYL_MAP = {"hm": ("h", "en"), "hng": ("h", "eng"), "m": ("m", "u"), "n": ("n", "en"), "ng": ("n", "eng")}
_EN_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_EN_ORD_SMALL = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth"}
# 英文长句流式韵律短语界 (boundary_id=3) 触发虚词（与 lexicon_frontend.py / C++ 严格同源）
_EN_PHRASE_BREAK_WORDS = {
    "and", "but", "or", "because", "although", "though", "while", "when", "where",
    "which", "who", "whose", "with", "from", "into", "about", "after", "before",
    "until", "since", "through", "without", "during", "between", "against", "under",
    "however", "therefore", "whether",
}

# 非儿化词汇表（防止把实义「儿 / 尔」误合并为前一字的儿化尾音）
NON_ERHUA_WORDS = {
    "儿童", "儿子", "儿女", "儿科", "儿歌", "儿媳", "儿孙", "儿戏", "儿时", "儿茶",
    "而且", "而后", "而是", "而今", "而已", "耳朵", "耳垂", "耳机", "耳光", "耳目",
    "女儿", "孤儿", "婴儿", "幼儿", "少儿", "新生儿", "胎儿", "产儿", "健儿", "宠儿",
    "男儿", "小儿", "育儿", "托儿", "哈尔滨", "首尔", "尼泊尔", "华尔街", "诺贝尔",
    "高尔夫", "马尔代夫", "阿尔法", "爱尔兰", "威尔士", "墨尔本", "荷尔蒙", "达尔文",
}


class BilingualPhonemeFrontend:
    def __init__(self):
        vocab = list(SPECIAL_TOKENS)
        vocab += [f"zh_{ini}" for ini in ZH_INITIALS]
        for fin in ZH_FINALS_BASE:
            for tone in ("1", "2", "3", "4", "5"):
                vocab.append(f"zh_{fin}{tone}")
        vocab.append("zh_er_coda")
        vocab += [f"en_{ph}" for ph in EN_ARPABET]
        self.vocab = vocab
        self.tok2id = {t: i for i, t in enumerate(vocab)}
        self.id2tok = {i: t for i, t in enumerate(vocab)}
        self.pad_id = self.tok2id["<pad>"]
        self.bos_id = self.tok2id["<bos>"]
        self.eos_id = self.tok2id["<eos>"]
        self.unk_id = self.tok2id["<unk>"]

    @staticmethod
    def en_g2p():
        """真实英文 G2P（g2p_en）；返回 None 表示只能逐字母拼读回退。"""
        return _get_en_g2p()

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def _num_to_zh(num_str: str) -> str:
        digits = "零一二三四五六七八九"
        if "." in num_str:
            int_p, dec_p = num_str.split(".", 1)
            return BilingualPhonemeFrontend._num_to_zh(int_p) + "点" + "".join(digits[int(c)] for c in dec_p if c.isdigit())
        n = int(num_str)
        if len(num_str) == 4 and 1900 <= n <= 2099:
            return "".join(digits[int(c)] for c in num_str)
        if n == 0:
            return "零"
        if n < 10:
            return digits[n]
        if n < 20:
            return "十" + ("" if n == 10 else digits[n % 10])
        if n < 100:
            return digits[n // 10] + "十" + ("" if n % 10 == 0 else digits[n % 10])
        if n < 1000:
            rem = n % 100
            if rem == 0:
                return digits[n // 100] + "百"
            if rem < 10:
                return digits[n // 100] + "百零" + digits[rem]
            return digits[n // 100] + "百" + digits[rem // 10] + "十" + ("" if rem % 10 == 0 else digits[rem % 10])
        return "".join(digits[int(c)] for c in num_str)

    # ---- 纯英文数字转写（LJSpeech 等无汉字文本）。此前数字既不转写、也不被分词正则捕获，会被整段丢弃 ----
    @staticmethod
    def _int_to_en(n: int) -> str:
        if n == 0:
            return "zero"
        if n >= 10 ** 12:
            return " ".join(_EN_ONES[int(c)] for c in str(n))

        def _three(v):
            if v < 20:
                return _EN_ONES[v]
            if v < 100:
                return _EN_TENS[v // 10] + ("" if v % 10 == 0 else " " + _EN_ONES[v % 10])
            return _EN_ONES[v // 100] + " hundred" + ("" if v % 100 == 0 else " " + _three(v % 100))

        parts = []
        for i, scale in enumerate(("", " thousand", " million", " billion")):
            v = (n // (1000 ** i)) % 1000
            if v:
                parts.append(_three(v) + scale)
        return " ".join(reversed(parts))

    @classmethod
    def _en_ordinal(cls, n: int) -> str:
        """英文序数：first/second/third/fifth/eighth/ninth/twelfth 不规则，整十 y->ieth（twentieth），
        13-19 与带个位的复合数只变最后一个词（twenty first, one hundred thirteenth），其余为 cardinal + th。"""
        r, o = n % 100, n % 10

        def _with_head(head_num, last):
            head = cls._int_to_en(head_num) + " " if head_num > 0 else ""
            return head + last

        if 0 < r < 13:
            return _with_head(n - r, _EN_ORD_SMALL.get(r, _EN_ONES[r] + "th"))
        if 13 <= r <= 19:
            return _with_head(n - r, _EN_ONES[r] + "th")
        if r % 10 == 0:
            if 20 <= r <= 90:
                return _with_head(n - r, _EN_TENS[r // 10][:-1] + "ieth")  # twenty -> twentieth, fifty -> fiftieth
            words = cls._int_to_en(n).split()  # one hundredth / one thousandth
            words[-1] += "th"
            return " ".join(words)
        return _with_head(n - o, _EN_ORD_SMALL.get(o, _EN_ONES[o] + "th"))

    @classmethod
    def _en_year(cls, n: int) -> str:
        """年份读法：1861 -> eighteen sixty one，1805 -> eighteen oh five，1900 -> nineteen hundred，2026 -> twenty twenty six。"""
        hi, lo = n // 100, n % 100
        if 2010 <= n <= 2099:
            return f"{cls._int_to_en(hi)} {cls._int_to_en(lo)}"
        if 2000 <= n <= 2009:
            return "two thousand" + ("" if lo == 0 else " " + cls._int_to_en(lo))
        if n >= 2100 or n == 1000:
            return cls._int_to_en(n)
        if lo == 0:
            return f"{cls._int_to_en(hi)} hundred"
        if lo < 10:
            return f"{cls._int_to_en(hi)} oh {cls._int_to_en(lo)}"
        return f"{cls._int_to_en(hi)} {cls._int_to_en(lo)}"

    @classmethod
    def _num_to_en(cls, num_str: str) -> str:
        if "." in num_str:
            int_p, dec_p = num_str.split(".", 1)
            return cls._int_to_en(int(int_p)) + " point " + " ".join(_EN_ONES[int(c)] for c in dec_p)
        return cls._int_to_en(int(num_str))

    @classmethod
    def _en_decade(cls, n: int) -> str:
        """年代读法：1960s -> nineteen sixties，1900s -> nineteen hundreds，2000s -> two thousands，2010s -> twenty tens。"""
        hi, lo = n // 100, n % 100
        if lo == 0:
            return "two thousands" if n == 2000 else f"{cls._int_to_en(hi)} hundreds"
        if lo == 10:
            return f"{cls._int_to_en(hi)} tens"
        return f"{cls._int_to_en(hi)} {_EN_TENS[lo // 10][:-1]}ies"

    @classmethod
    def _normalize_en_numbers(cls, text: str) -> str:
        """千分位逗号、百分比、年代（1960s）、序数词（1st/2nd/3rd/…th 与旧式 2d/3d）、年份语境、基数词与小数；与字母粘连的编号（3D / B2B）不转写。"""
        text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
        text = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)%", lambda m: cls._num_to_en(m.group(1)) + " percent", text)
        text = re.sub(r"\b(1[1-9]\d0|20\d0)s\b", lambda m: cls._en_decade(int(m.group(1))), text)
        text = re.sub(r"\b(\d{1,6})(?:st|nd|rd|th)\b", lambda m: cls._en_ordinal(int(m.group(1))), text, flags=re.I)
        # 旧式 d 序数仅存在于个位为 2/3 且非 12/13 的数（2d/3d/22d/23d…），避免误伤 5d / 10d / 30d
        text = re.sub(r"\b((?:[1-9]\d*)?[02-9][23]|[23])d\b", lambda m: cls._en_ordinal(int(m.group(1))), text)
        text = re.sub(
            r"\b(in|by|since|until|from|to|before|after|between|and|year)\s+(1[1-9]\d{2}|20\d{2})\b",
            lambda m: f"{m.group(1)} {cls._en_year(int(m.group(2)))}", text, flags=re.I,
        )
        return re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)(?!\w)", lambda m: cls._num_to_en(m.group(1)), text)

    def normalize_text(self, text: str) -> str:
        text = unicodedata.normalize("NFKC", text).strip()
        punc_map = {"，": ",", "。": ".", "？": "?", "！": "!", "；": ";", "：": ":", "、": ",", "—": ",", "…": "."}
        for k, v in punc_map.items():
            text = text.replace(k, v)
        has_zh = bool(re.search(r"[\u4e00-\u9fff]", text))
        if has_zh:
            text = re.sub(r"(\d+(?:\.\d+)?)%", lambda m: "百分之" + self._num_to_zh(m.group(1)), text)
            text = re.sub(r"\d+(?:\.\d+)?", lambda m: self._num_to_zh(m.group(0)), text)
        else:
            text = self._normalize_en_numbers(text)  # 无汉字：数字转英文词，否则整段丢弃
        return text

    @staticmethod
    def is_erhua_pinyin(syl: str) -> bool:
        s = syl.strip().lower().replace("ü", "v").replace("u:", "v")
        body = s[:-1] if s and s[-1] in "12345" else s
        return len(body) > 1 and body.endswith("r") and body != "er"

    @staticmethod
    def _split_zh_syllable(syl: str):
        syl = syl.strip().lower().replace("ü", "v").replace("u:", "v").replace("ê", "e")
        if not syl:
            return []
        tone = syl[-1] if syl[-1] in "12345" else "5"
        body = syl[:-1] if syl[-1] in "12345" else syl
        if not body:
            return []
        if body in _NASAL_SYL_MAP:
            ini_n, fin_n = _NASAL_SYL_MAP[body]
            return [f"zh_{ini_n}", f"zh_{fin_n}{tone}"]

        has_erhua = False
        if len(body) > 1 and body.endswith("r") and body != "er":
            has_erhua = True
            body = body[:-1]

        if body == "er":
            return [f"zh_er{tone}"]

        ini = ""
        for cand in sorted(ZH_INITIALS, key=len, reverse=True):
            if body.startswith(cand) and len(body) > len(cand):
                ini = cand
                body = body[len(cand):]
                break

        if body == "i":
            if ini in ("z", "c", "s"):
                body = "ii"
            elif ini in ("zh", "ch", "sh", "r"):
                body = "iii"
        elif ini == "y" and body in _Y_RESTORE:
            body = _Y_RESTORE[body]
        elif ini == "w" and body in _W_RESTORE:
            body = _W_RESTORE[body]
        elif ini in ("j", "q", "x") and body in ("u", "ue", "uan", "un"):
            body = {"u": "v", "ue": "ve", "uan": "van", "un": "vn"}[body]
        elif ini in ("n", "l") and body == "ue":
            body = "ve"
        elif body in _ABBREV_RESTORE:
            body = _ABBREV_RESTORE[body]

        toks = []
        if ini:
            toks.append(f"zh_{ini}")
        toks.append(f"zh_{body}{tone}")
        if has_erhua:
            toks.append("zh_er_coda")
        return toks

    @staticmethod
    def _is_lexical_non_erhua(span: str, idx: int) -> bool:
        if idx <= 0 or span[idx] != "儿":
            return True
        for wlen in (3, 2):
            for st in range(max(0, idx - wlen + 1), min(len(span) - wlen + 1, idx + 1)):
                if span[st : st + wlen] in NON_ERHUA_WORDS:
                    return True
        return False

    @classmethod
    def _apply_zh_sandhi_and_erhua(cls, span: str, raw_pys: list):
        """在 (汉字串, pypinyin 音节列表) 上执行儿化合并 + 「一 / 不 / 叠字 / 双音节韵律步三声」变调。"""
        n = min(len(span), len(raw_pys))
        chars, pys = list(span[:n]), list(raw_pys[:n])

        # 1) 合并口语儿化尾音（如「这儿 / 一点儿 / 花儿 / 一会儿」-> zher4 / dianr3 / huar1 / huir4）
        m_chars, m_pys = [], []
        i = 0
        while i < len(chars):
            ch, py = chars[i], pys[i]
            if (
                i + 1 < len(chars)
                and chars[i + 1] == "儿"
                and pys[i + 1] in ("er2", "er5")
                and not py.startswith("er")
                and not cls._is_lexical_non_erhua(span, i + 1)
            ):
                tone = py[-1] if py and py[-1] in "12345" else "5"
                base = py[:-1] if py and py[-1] in "12345" else py
                m_chars.append(ch + "儿")
                m_pys.append(f"{base}r{tone}")
                i += 2
            else:
                m_chars.append(ch)
                m_pys.append(py)
                i += 1

        # 2) 「A 一 A」与「A 不 A」夹心轻声（如「看一看 / 好不好」）
        for k in range(1, len(m_chars) - 1):
            if m_chars[k] in ("一", "不") and m_chars[k - 1] == m_chars[k + 1]:
                m_pys[k] = m_pys[k][:-1] + "5"

        # 3) 「一 / 不」声调变调（对齐标贝真声发音习惯）
        digits_zh = set("零一二三四五六七八九十百千万亿")
        for k in range(len(m_chars)):
            ch = m_chars[k]
            if ch == "不" and m_pys[k].startswith("bu") and k + 1 < len(m_pys):
                nxt_t = m_pys[k + 1][-1] if m_pys[k + 1] else ""
                if nxt_t == "4" and m_pys[k][-1] != "5":
                    m_pys[k] = "bu2"
            elif ch == "一" and m_pys[k].startswith("yi") and m_pys[k][-1] != "5":
                prev_c = m_chars[k - 1][-1] if k > 0 else ""
                next_c = m_chars[k + 1][0] if k + 1 < len(m_chars) else ""
                if (
                    k + 1 >= len(m_pys)
                    or prev_c in ("第", "唯", "统", "初", "十", "零")
                    or next_c in ("月", "号", "楼", "班", "路", "年")
                    or (next_c in digits_zh and next_c not in ("一", "般", "起", "直", "定", "下", "样", "切", "致", "共", "点", "会"))
                ):
                    m_pys[k] = "yi1"
                else:
                    nxt_t = m_pys[k + 1][-1] if m_pys[k + 1] else ""
                    m_pys[k] = "yi2" if nxt_t == "4" else ("yi4" if nxt_t in ("1", "2", "3") else m_pys[k])

        # 4) 词界感知连续三声变调（a9 升级：先在分词词内做 2字->23 / 3字->223 变调，再处理残余相邻三声，避免把「展览馆」错切成「展2览3|馆2」）
        syl_of_char = [idx_s for idx_s, ch_s in enumerate(m_chars) for _ in ch_s]
        word_spans = []
        seg_fn = _get_zh_word_segmenter()
        if seg_fn is not None and syl_of_char:
            c_cur = 0
            for w in seg_fn(span):
                if c_cur < len(syl_of_char):
                    s0 = syl_of_char[c_cur]
                    s1 = syl_of_char[min(c_cur + len(w) - 1, len(syl_of_char) - 1)] + 1
                    if not word_spans or s0 >= word_spans[-1][1]:
                        word_spans.append((s0, s1))
                    else:
                        word_spans[-1] = (word_spans[-1][0], max(word_spans[-1][1], s1))
                c_cur += len(w)

        def _sandhi_run(lo: int, hi: int):
            run_len = hi - lo
            if run_len == 2:
                m_pys[lo] = m_pys[lo][:-1] + "2"
            elif run_len == 3:
                m_pys[lo] = m_pys[lo][:-1] + "2"
                m_pys[lo + 1] = m_pys[lo + 1][:-1] + "2"
            elif run_len >= 4:
                pos = lo
                while hi - pos > 3:
                    m_pys[pos] = m_pys[pos][:-1] + "2"
                    pos += 2
                if hi - pos == 3:
                    m_pys[pos] = m_pys[pos][:-1] + "2"
                    m_pys[pos + 1] = m_pys[pos + 1][:-1] + "2"
                elif hi - pos == 2:
                    m_pys[pos] = m_pys[pos][:-1] + "2"

        # 第一轮：多字词内部先行变调（如「展览馆」-> 223、「雨伞」-> 23），已完成变调的多字词音节加锁避免被跨词破坏词尾三声
        locked = [False] * len(m_pys)
        for s0, s1 in word_spans:
            if s1 - s0 >= 2:
                k = s0
                while k < s1:
                    if not m_pys[k].endswith("3"):
                        k += 1
                        continue
                    r_end = k + 1
                    while r_end < s1 and m_pys[r_end].endswith("3"):
                        r_end += 1
                    if r_end - k >= 2:
                        _sandhi_run(k, r_end)
                        for li in range(k, r_end):
                            locked[li] = True
                    k = r_end

        # 第二轮：对未加锁的单字词三声串（如「我3 想3」「买3 把3 好3」）做韵律步变调；
        # 若孤立单字三声紧邻后续多字词首三声（如「很3 + 好3玩2」），也变二声。
        k = 0
        while k < len(m_pys):
            if locked[k] or not m_pys[k].endswith("3"):
                k += 1
                continue
            r_end = k + 1
            while r_end < len(m_pys) and (not locked[r_end]) and m_pys[r_end].endswith("3"):
                r_end += 1
            if r_end - k >= 2:
                _sandhi_run(k, r_end)
            elif r_end < len(m_pys) and m_pys[r_end].endswith("3"):
                m_pys[k] = m_pys[k][:-1] + "2"
            k = r_end

        return m_pys, m_chars

    def _zh_span_to_phonemes_and_bounds(self, span: str, first_bound: int = 4):
        raw_pys = [p[0] for p in pinyin(span, style=Style.TONE3, neutral_tone_with_five=True, errors="ignore") if p]
        m_pys, m_chars = self._apply_zh_sandhi_and_erhua(span, raw_pys)
        # 推理期没有标注：用分词词首近似标贝 #1 韵律词边界 (2)，附着助词（的/了…）不另起词；
        # 标点后的首音节取 first_bound（短语级 4），其余音节为词内续接 (1)——与训练期 boundary_ids 是同一套语义
        syl_of_char = [k for k, ch in enumerate(m_chars) for _ in ch]
        word_start_syls, c0 = set(), 0
        seg_fn = _get_zh_word_segmenter()
        if seg_fn is not None:
            for w in seg_fn(span):
                if c0 < len(syl_of_char) and w not in _ENCLITIC_PARTICLES:
                    # 若分词把儿化尾「儿」单独切出，它属于前一字合并后的同一音节，不应误标为词首
                    if c0 == 0 or syl_of_char[c0] != syl_of_char[c0 - 1]:
                        word_start_syls.add(syl_of_char[c0])
                c0 += len(w)
        else:
            word_start_syls = set(range(0, len(m_pys), 2))
        # a9 韵律短语 (#2 -> boundary_id=3) 推理期启发式补齐：
        # 训练期标贝含完整 {0,1,2,3,4}，旧版推理永不输出 3 导致长句无气口断句（UTMOS_PreVocos 比带标注验证集低 0.185）。
        # 对 >=9 音节的长分句，每隔 >=5 音节且距分句尾 >=3 音节的分词词首升格为 3（#2 韵律短语首），短分句保持纯词界 2。
        phrase_start_syls = set()
        n_syls = len(m_pys)
        if n_syls >= 9:
            last_phr = 0
            for ws in sorted(word_start_syls):
                if ws > 0 and (ws - last_phr) >= 5 and (n_syls - ws) >= 3:
                    phrase_start_syls.add(ws)
                    last_phr = ws

        toks, bounds = [], []
        for idx, s in enumerate(m_pys):
            phs = self._split_zh_syllable(s)
            if not phs:
                continue
            if idx == 0:
                b0 = first_bound
            elif idx in phrase_start_syls:
                b0 = 3
            elif idx in word_start_syls:
                b0 = 2
            else:
                b0 = 1
            for pi, ph in enumerate(phs):
                toks.append(ph)
                bounds.append(b0 if pi == 0 else 0)
        return toks, bounds

    def _en_word_to_phonemes_and_bounds(self, word: str, first_bound: int = 4):
        phs = []
        en_g2p = _get_en_g2p()
        parts = [p for p in re.split(r"-+", word) if p.strip("'")] or [word]
        if en_g2p is not None:
            for part in parts:
                for p in en_g2p(part):
                    if f"en_{p}" in self.tok2id:
                        phs.append(f"en_{p}")
        if not phs:
            # 极简字母级回退（无 g2p_en 环境保底不崩）
            fallback_map = {"a": "AE1", "e": "EH1", "i": "IH1", "o": "AA1", "u": "AH1"}
            for ch in word.lower():
                ap = fallback_map.get(ch, ch.upper())
                if f"en_{ap}" in self.tok2id:
                    phs.append(f"en_{ap}")
        bounds = [(first_bound if i == 0 else 0) for i in range(len(phs))]
        return phs, bounds

    def _en_clause_to_phonemes_and_bounds(self, words: list, first_bounds: list):
        """按英文子句一次性调用 g2p_en 以保留整句 POS 词性消歧，并在送入前拆开连字符复合词
        （避免 g2p_en 剥离连字符后误拼如 sixty-three -> SIXTRITHE、follow-up -> FOLLOWSP）。
        若词组切分数量与输入不一致，则仅对该子句安全回退逐词路径，确保 boundary_ids 永不错位。"""
        en_g2p = _get_en_g2p()
        if en_g2p is not None and words:
            expanded = []
            part_meta = []  # (orig_word_idx, is_word_start)
            for wi, w in enumerate(words):
                parts = [p for p in re.split(r"-+", w) if p.strip("'")]
                if not parts:
                    parts = [w]
                for pi, part in enumerate(parts):
                    expanded.append(part)
                    part_meta.append((wi, pi == 0))
            groups = []
            cur = []
            for p in en_g2p(" ".join(expanded)):
                if p == " ":
                    if cur:
                        groups.append(cur)
                        cur = []
                elif f"en_{p}" in self.tok2id:
                    cur.append(f"en_{p}")
            if cur:
                groups.append(cur)
            if len(groups) == len(expanded):
                phs, bds = [], []
                word_has_ph = [False] * len(words)
                for grp, (wi, _is_start) in zip(groups, part_meta):
                    for tok in grp:
                        phs.append(tok)
                        if not word_has_ph[wi]:
                            bds.append(first_bounds[wi])
                            word_has_ph[wi] = True
                        else:
                            bds.append(0)
                if all(word_has_ph):
                    return phs, bds
        phs, bds = [], []
        for w, fb in zip(words, first_bounds):
            w_phs, w_bds = self._en_word_to_phonemes_and_bounds(w, first_bound=fb)
            phs.extend(w_phs)
            bds.extend(w_bds)
        return phs, bds

    def parse_bznsyp_prosody(self, text_with_prosody: str, line_py: str):
        """逐字符儿化感知解析标贝标注：100% 保留句中逗号/分号停顿，并把 #1/#2/#3 韵律边界按等级无损映射为 boundary_ids
        （#1 韵律词=2、#2 韵律短语=3、#3 语调短语=4；标点之后与句首取 4，#4 为句末符不占位）。
        韵律符必须先换成控制字符占位符再做文本归一化：否则数字规则会把 #1 转成汉字「一」，变成一个偷占拼音条目的
        伪音节——边界全部丢失，且句中标点被整体后移到句尾。"""
        raw = text_with_prosody
        for _mk, _ph in _BZ_MARK.items():
            raw = raw.replace(_mk, _ph)
        norm_t = self.normalize_text(raw)
        pys = line_py.strip().split()
        items = []  # list of (syl_or_punc, is_punc, bound)
        i, pi = 0, 0
        pending_bound = 4
        while i < len(norm_t):
            ch = norm_t[i]
            if ch in _BZ_MARK_CHARS:
                if ch != _BZ_MARK["#4"]:
                    pending_bound = max(pending_bound, 2 + _BZ_MARK_CHARS.index(ch))  # #1 韵律词=2 / #2 韵律短语=3 / #3 语调短语=4
                i += 1
                continue
            if ch in (",", ".", "?", "!", ";", ":"):
                items.append((ch, True, 0))
                pending_bound = 4
                i += 1
                continue
            if re.match(r"[\u4e00-\u9fff]", ch) and pi < len(pys):
                py = pys[pi]
                pi += 1
                i += 1
                # 若当前拼音带儿化 r，跳过紧随其后的「儿」字（中间允许隔韵律符）
                if self.is_erhua_pinyin(py):
                    j = i
                    while j < len(norm_t) and norm_t[j] in _BZ_MARK_CHARS:
                        j += 1
                    if j < len(norm_t) and norm_t[j] == "儿":
                        i = j + 1
                items.append((py, False, pending_bound))
                pending_bound = 1
                continue
            i += 1
        while pi < len(pys):
            items.append((pys[pi], False, pending_bound))
            pending_bound = 1
            pi += 1
        return items

    def text_to_ids(self, text: str, prosody_pinyin: list = None, bznsyp_prosody_items: list = None):
        """返回 (phoneme_ids, lang_ids, boundary_ids) 三元组（等长列表）。"""
        tokens = ["<bos>"]
        langs = [0]
        bounds = [0]

        if bznsyp_prosody_items is not None:
            for token_str, is_punc, b_flag in bznsyp_prosody_items:
                if is_punc:
                    if token_str in self.tok2id:
                        tokens.append(token_str); langs.append(0); bounds.append(0)
                else:
                    phs = self._split_zh_syllable(token_str)
                    for idx_p, ph in enumerate(phs):
                        tokens.append(ph if ph in self.tok2id else "<unk>")
                        langs.append(1)
                        bounds.append(b_flag if idx_p == 0 else 0)
        elif prosody_pinyin is not None:
            pending_b = 4
            for item in prosody_pinyin:
                if item in ("#1", "#2", "#3", "#4"):
                    if item != "#4":
                        pending_b = 1 + int(item[1])
                elif item in self.tok2id:
                    tokens.append(item); langs.append(0); bounds.append(0)
                    pending_b = 4
                else:
                    phs = self._split_zh_syllable(item)
                    for idx_p, ph in enumerate(phs):
                        tokens.append(ph if ph in self.tok2id else "<unk>")
                        langs.append(1)
                        bounds.append(pending_b if idx_p == 0 else 0)
                    pending_b = 1
        else:
            raw = text
            for _mk, _ph in _BZ_MARK.items():
                raw = raw.replace(_mk, _ph)
            norm = self.normalize_text(raw)
            pattern = re.compile(rf"([\u4e00-\u9fff]+|[A-Za-z][A-Za-z'\-]*|[{re.escape(_BZ_MARK_CHARS)}]|[,\.\?!;:])")
            pending_b = 4  # 句首视为语调短语首
            en_clause_words = 0
            en_buf_words, en_buf_bounds = [], []

            def _flush_en():
                if not en_buf_words:
                    return
                phs, bds = self._en_clause_to_phonemes_and_bounds(en_buf_words, en_buf_bounds)
                for ph, bd in zip(phs, bds):
                    tokens.append(ph if ph in self.tok2id else "<unk>")
                    langs.append(2)
                    bounds.append(bd)
                en_buf_words.clear()
                en_buf_bounds.clear()

            for m in pattern.finditer(norm):
                seg = m.group(0)
                if seg in _BZ_MARK_CHARS:
                    _flush_en()
                    if seg != _BZ_MARK["#4"]:
                        pending_b = max(pending_b, 2 + _BZ_MARK_CHARS.index(seg))
                elif re.match(r"^[\u4e00-\u9fff]+$", seg):
                    _flush_en()
                    phs, bds = self._zh_span_to_phonemes_and_bounds(seg, first_bound=pending_b)
                    for ph, bd in zip(phs, bds):
                        tokens.append(ph if ph in self.tok2id else "<unk>")
                        langs.append(1)
                        bounds.append(bd)
                    pending_b = 2  # 紧随其后的英文词 / 汉字串至少是词首
                    en_clause_words = 0
                elif re.match(r"^[A-Za-z]", seg):
                    core = seg.strip("'-").lower()
                    promoted = (pending_b == 2 and en_clause_words >= 4 and core in _EN_PHRASE_BREAK_WORDS)
                    first_b = 3 if promoted else pending_b
                    en_buf_words.append(seg)
                    en_buf_bounds.append(first_b)
                    en_clause_words = 1 if promoted else (en_clause_words + 1)
                    pending_b = 2
                else:
                    _flush_en()
                    if seg in self.tok2id:
                        tokens.append(seg); langs.append(0); bounds.append(0)
                    pending_b = 4  # 标点之后视为语调短语首
                    en_clause_words = 0
            _flush_en()

        tokens.append("<eos>")
        langs.append(0)
        bounds.append(0)
        return [self.tok2id.get(t, self.unk_id) for t in tokens], langs, bounds


FRONTEND = BilingualPhonemeFrontend()
if True:  # FRONTEND_DEMO_PRINT
    print(f"Unified Bilingual Vocab Size (a5): {FRONTEND.vocab_size}")
    for demo in ["你好，请问今天北京的天气怎么样？", "Hello world, how is your API latency today?", "帮我把 Wi-Fi 切换到 5G，一会儿见！"]:
        pids, lids, bids = FRONTEND.text_to_ids(demo)
        print(f"  {demo} -> {len(pids)} phonemes (unks={sum(1 for x in pids if x == FRONTEND.unk_id)})")

# #############################################################################
# Cell 5: 核心模型（ChunkLookaheadBackbone 主力 + 保留主干 + 浊音感知声学模型 + 谐波源因果声码器）
# #############################################################################
# ==============================================================================
# 5.1 集中式有限右前瞻层 & 严格因果 ConvNeXt 块（100% 数值等价流式缓存）
# ==============================================================================
class CentralizedLookaheadBlock(nn.Module):
    def __init__(self, d_model: int, k_left: int = 3, lookahead: int = 4, mult: int = 2, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.k_left = k_left
        self.lookahead = lookahead
        self.kernel_size = k_left + 1 + lookahead
        self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=self.kernel_size, groups=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, d_model * mult)
        self.pw2 = nn.Linear(d_model * mult, d_model)
        self.drop = nn.Dropout(dropout)

    def _apply_body(self, conv_out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        h = self.norm(conv_out.transpose(1, 2))
        h = self.pw2(F.gelu(self.pw1(h)))
        return residual + self.drop(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x.transpose(1, 2), (self.k_left, self.lookahead))
        return self._apply_body(self.dwconv(x_pad), x)

    def init_state(self, batch_size: int, device, dtype):
        return torch.zeros(batch_size, self.k_left, self.d_model, device=device, dtype=dtype)

    def forward_step(self, x_new: torch.Tensor, state: torch.Tensor, is_final: bool = False):
        buf = torch.cat([state, x_new], dim=1) if x_new.shape[1] > 0 else state
        if is_final and self.lookahead > 0:
            zeros_r = torch.zeros(buf.shape[0], self.lookahead, self.d_model, device=buf.device, dtype=buf.dtype)
            buf = torch.cat([buf, zeros_r], dim=1)
        if buf.shape[1] < self.kernel_size:
            return torch.zeros(buf.shape[0], 0, self.d_model, device=buf.device, dtype=buf.dtype), buf
        n_emit = buf.shape[1] - self.kernel_size + 1
        conv_out = self.dwconv(buf.transpose(1, 2))
        residual = buf[:, self.k_left : self.k_left + n_emit, :]
        return self._apply_body(conv_out, residual), buf[:, n_emit:, :]


class CausalConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, groups: int = 1, dilation: int = 1):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad_left = (kernel_size - 1) * dilation
        self.in_ch = in_ch
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, groups=groups, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad_left, 0)))

    def init_state(self, batch_size: int, device, dtype):
        return torch.zeros(batch_size, self.in_ch, self.pad_left, device=device, dtype=dtype)

    def forward_step(self, x: torch.Tensor, state: torch.Tensor):
        if x.shape[-1] == 0:
            return torch.zeros(x.shape[0], self.conv.out_channels, 0, device=x.device, dtype=x.dtype), state
        buf = torch.cat([state, x], dim=-1)
        out = self.conv(buf)
        new_state = buf[:, :, -self.pad_left:] if self.pad_left > 0 else state
        return out, new_state


class LookaheadConv1d(nn.Module):
    """k_left 步左上下文 + lookahead 步有限右前瞻的 Conv1d（集中式前瞻：只允许这一层看右边）。"""

    def __init__(self, in_ch: int, out_ch: int, k_left: int, lookahead: int, groups: int = 1):
        super().__init__()
        self.k_left = k_left
        self.lookahead = lookahead
        self.kernel_size = k_left + 1 + lookahead
        self.in_ch = in_ch
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=self.kernel_size, groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.k_left, self.lookahead)))

    def init_state(self, batch_size: int, device, dtype):
        return torch.zeros(batch_size, self.in_ch, self.k_left, device=device, dtype=dtype)

    def forward_step(self, x: torch.Tensor, state: torch.Tensor, is_final: bool = False):
        buf = torch.cat([state, x], dim=-1) if x.shape[-1] > 0 else state
        if is_final and self.lookahead > 0:
            buf = F.pad(buf, (0, self.lookahead))
        n_emit = buf.shape[-1] - self.kernel_size + 1
        if n_emit <= 0:
            return torch.zeros(buf.shape[0], self.conv.out_channels, 0, device=buf.device, dtype=buf.dtype), buf
        keep_len = self.k_left + self.lookahead
        new_state = buf[:, :, -keep_len:] if keep_len > 0 else buf[:, :, :0]
        return self.conv(buf), new_state


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 5, mult: float = 3.0, dilation: int = 1, dropout: float = 0.0):
        super().__init__()
        mid_dim = int(round(d_model * float(mult)))
        self.dwconv = CausalConv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model, dilation=dilation)
        self.norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Linear(d_model, mid_dim)
        self.pw2 = nn.Linear(mid_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + self.drop(h)

    def init_state(self, batch_size: int, device, dtype):
        return self.dwconv.init_state(batch_size, device, dtype)

    def forward_step(self, x: torch.Tensor, state: torch.Tensor):
        if x.shape[1] == 0:
            return x, state
        h, new_state = self.dwconv.forward_step(x.transpose(1, 2), state)
        h = self.pw2(F.gelu(self.pw1(self.norm(h.transpose(1, 2)))))
        return x + self.drop(h), new_state


# ==============================================================================
# 5.1b [归档保留] 门控 DeltaNet（E4）训练期 log 空间分块并行
# ==============================================================================
SCAN_CHUNK = 32


def pad_to_chunk(x: torch.Tensor, chunk: int = SCAN_CHUNK, value: float = 0.0) -> torch.Tensor:
    pad = (-x.shape[1]) % chunk
    return F.pad(x, (0, 0) * (x.dim() - 2) + (0, pad), value=value) if pad else x


def unit_lower_tri_inverse(N: torch.Tensor) -> torch.Tensor:
    L = N.shape[-1]
    P, A = N, torch.eye(L, device=N.device, dtype=N.dtype).expand_as(N)
    for _ in range(max(1, math.ceil(math.log2(L)))):
        A = A + P @ A
        P = P @ P
    return A

def _fp32_zone(fn):
    """装饰器：在关闭 autocast 的上下文里执行被装饰函数（bf16 训练下仍保持 FP32 数值；入参首项须为 Tensor）。"""
    import functools

    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        with torch.autocast(args[0].device.type, enabled=False):
            return fn(*args, **kwargs)
    return _wrapped


@_fp32_zone  # 分块 WY 扫描全程 FP32：autocast 会把 einsum / @ 降到 bf16，破坏与推理期递推的数值等价
def gated_delta_rule_chunkwise(q, k, v, beta, log_alpha, S_init, chunk: int = SCAN_CHUNK):
    T = q.shape[1]
    q, k, v, beta, log_alpha = (pad_to_chunk(t, chunk) for t in (q, k, v, beta, log_alpha))
    S, ys = S_init, []
    for s0 in range(0, q.shape[1], chunk):
        qc, kc, vc = (t[:, s0:s0 + chunk].transpose(1, 2) for t in (q, k, v))
        bc, la = beta[:, s0:s0 + chunk].transpose(1, 2), log_alpha[:, s0:s0 + chunk].transpose(1, 2)
        L = qc.shape[2]
        tri = torch.ones(L, L, device=q.device, dtype=torch.bool)
        strict_mask = torch.tril(tri, diagonal=-1)
        causal_mask = torch.tril(tri)
        log_G = torch.cumsum(la, dim=-1)
        G = log_G.exp()
        log_ratio = log_G[..., :, None] - log_G[..., None, :]
        ratio_strict = torch.where(strict_mask, log_ratio, torch.zeros_like(log_ratio)).exp() * strict_mask
        ratio_causal = torch.where(causal_mask, log_ratio, torch.zeros_like(log_ratio)).exp() * causal_mask
        tail_ratio = (log_G[..., -1:] - log_G).exp()
        T_mat = bc[..., None] * torch.einsum("bhik,bhjk->bhij", kc, kc) * ratio_strict
        R = bc[..., None] * (vc - G[..., None] * torch.einsum("bhik,bhkv->bhiv", kc, S))
        W = unit_lower_tri_inverse(-T_mat) @ R
        y = G[..., None] * torch.einsum("bhik,bhkv->bhiv", qc, S) \
            + (torch.einsum("bhik,bhjk->bhij", qc, kc) * ratio_causal) @ W
        S = G[..., -1][..., None, None] * S + torch.einsum("bhik,bhi,bhiv->bhkv", kc, tail_ratio, W)
        ys.append(y)
    return torch.cat(ys, dim=2).transpose(1, 2)[:, :T], S


def gated_delta_rule_recurrent(q, k, v, beta, log_alpha, S):
    ys = []
    for t in range(q.shape[1]):
        a, b = torch.exp(log_alpha[:, t])[..., None, None], beta[:, t][..., None, None]
        S_dec = a * S
        S = S_dec + b * torch.einsum("bhk,bhv->bhkv", k[:, t], v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S_dec))
        ys.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t]))
    return torch.stack(ys, dim=1), S


# ==============================================================================
# 5.2 序列主干：主力 E3 ChunkLookaheadBackbone（局部窗口相对 RoPE，永久 O(1) 状态）+ 归档保留主干
# ==============================================================================
def apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    dh = x.shape[-1]
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    freqs = torch.outer(pos.to(torch.float32), inv_freq)
    cos = freqs.cos()[None, None, :, :].to(x.dtype)
    sin = freqs.sin()[None, None, :, :].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


def _apply_rope_with_cache(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class OfflineBiTransformerBackbone(nn.Module):
    """[归档保留] E0 非流式全双向 Transformer"""

    def __init__(self, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, d_ff: int = 896):
        super().__init__()
        self.is_streaming = False
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.pos_emb = nn.Embedding(512, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        T = x.shape[1]
        pos = torch.arange(T, device=x.device).clamp(max=511)
        h = x + self.pos_emb(pos)[None, :, :]
        pad_mask = (~mask) if mask is not None else None
        return self.encoder(h, src_key_padding_mask=pad_mask)


class ConvUniGRUBackbone(nn.Module):
    """[归档保留] E1 Causal ConvNeXt + Uni-GRU"""

    def __init__(self, d_model: int = 256, k_left: int = 3, lookahead: int = 4, n_conv: int = 4):
        super().__init__()
        self.is_streaming = True
        self.lookahead_layer = CentralizedLookaheadBlock(d_model, k_left=k_left, lookahead=lookahead, mult=2)
        self.convs = nn.ModuleList([CausalConvNeXtBlock(d_model, kernel_size=5, mult=3) for _ in range(n_conv)])
        self.gru_norm = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True, bidirectional=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_ffn = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Linear(d_model * 3, d_model))

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        h = self.lookahead_layer(x)
        for blk in self.convs:
            h = blk(h)
        gru_out, _ = self.gru(self.gru_norm(h))
        h = h + gru_out
        return h + self.out_ffn(self.out_norm(h))

    def init_state(self, batch_size: int, device, dtype):
        return {
            "la": self.lookahead_layer.init_state(batch_size, device, dtype),
            "convs": [blk.init_state(batch_size, device, dtype) for blk in self.convs],
            "gru": torch.zeros(2, batch_size, self.gru.hidden_size, device=device, dtype=dtype),
        }

    def forward_step(self, x_new: torch.Tensor, state: dict, is_final: bool = False):
        h, la_st = self.lookahead_layer.forward_step(x_new, state["la"], is_final=is_final)
        if h.shape[1] == 0:
            return h, {"la": la_st, "convs": state["convs"], "gru": state["gru"]}
        new_convs = []
        for blk, cst in zip(self.convs, state["convs"]):
            h, nc = blk.forward_step(h, cst)
            new_convs.append(nc)
        gru_out, new_gru = self.gru(self.gru_norm(h), state["gru"])
        h = h + gru_out
        h = h + self.out_ffn(self.out_norm(h))
        return h, {"la": la_st, "convs": new_convs, "gru": new_gru}


class SWAConvLayer(nn.Module):
    """[归档保留] E2 滑窗自注意力（同步升级为未旋转 K 缓存 + 局部窗口相对 RoPE，无位置溢出）"""

    def __init__(self, d_model: int = 256, n_heads: int = 4, window_size: int = 48):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.conv_ffn = CausalConvNeXtBlock(d_model, kernel_size=5, mult=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        pos = torch.arange(T, device=x.device)
        q, k = apply_rope(q, pos), apply_rope(k, pos)
        diff = pos[:, None] - pos[None, :]
        allow = (diff >= 0) & (diff < self.window_size)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allow[None, None, :, :], torch.finfo(scores.dtype).min)
        out = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(1, 2).contiguous().view(B, T, D)
        return self.conv_ffn(x + self.proj(out))

    def init_state(self, batch_size: int, device, dtype):
        return {
            "k": torch.zeros(batch_size, self.n_heads, 0, self.head_dim, device=device, dtype=dtype),
            "v": torch.zeros(batch_size, self.n_heads, 0, self.head_dim, device=device, dtype=dtype),
            "conv": self.conv_ffn.init_state(batch_size, device, dtype),
        }

    def forward_step(self, x: torch.Tensor, state: dict):
        B, C, D = x.shape
        if C == 0:
            return x, state
        qkv = self.qkv(self.norm1(x)).view(B, C, 3, self.n_heads, self.head_dim)
        q_raw, k_raw, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        k_cat_raw = torch.cat([state["k"], k_raw], dim=2)
        v_all = torch.cat([state["v"], v], dim=2)
        k_len = k_cat_raw.shape[2]
        pos_k = torch.arange(k_len, device=x.device)
        pos_q = torch.arange(k_len - C, k_len, device=x.device)
        q = apply_rope(q_raw, pos_q)
        k_all = apply_rope(k_cat_raw, pos_k)
        diff = pos_q[:, None] - pos_k[None, :]
        allow = (diff >= 0) & (diff < self.window_size)
        scores = torch.matmul(q, k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allow[None, None, :, :], torch.finfo(scores.dtype).min)
        out = torch.matmul(torch.softmax(scores, dim=-1), v_all).transpose(1, 2).contiguous().view(B, C, D)
        x, new_conv = self.conv_ffn.forward_step(x + self.proj(out), state["conv"])
        keep = self.window_size - 1
        return x, {
            "k": k_cat_raw[:, :, -keep:, :] if keep > 0 else k_cat_raw[:, :, :0, :],
            "v": v_all[:, :, -keep:, :] if keep > 0 else v_all[:, :, :0, :],
            "conv": new_conv,
        }


class SWABackbone(nn.Module):
    """[归档保留] E2 浅前瞻 + SWA"""

    def __init__(self, d_model: int = 256, k_left: int = 3, lookahead: int = 4, n_layers: int = 5, n_heads: int = 4, window_size: int = 48):
        super().__init__()
        self.is_streaming = True
        self.lookahead_layer = CentralizedLookaheadBlock(d_model, k_left=k_left, lookahead=lookahead, mult=2)
        self.layers = nn.ModuleList([SWAConvLayer(d_model, n_heads=n_heads, window_size=window_size) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        h = self.lookahead_layer(x)
        for l in self.layers:
            h = l(h)
        return h

    def init_state(self, batch_size: int, device, dtype):
        return {"la": self.lookahead_layer.init_state(batch_size, device, dtype), "layers": [l.init_state(batch_size, device, dtype) for l in self.layers]}

    def forward_step(self, x_new: torch.Tensor, state: dict, is_final: bool = False):
        h, la_st = self.lookahead_layer.forward_step(x_new, state["la"], is_final=is_final)
        if h.shape[1] == 0:
            return h, {"la": la_st, "layers": state["layers"]}
        new_layers = []
        for l, st in zip(self.layers, state["layers"]):
            h, nst = l.forward_step(h, st)
            new_layers.append(nst)
        return h, {"la": la_st, "layers": new_layers}


def _exclusive_self_attention_proj(y: torch.Tensor, v_q: torch.Tensor) -> torch.Tensor:
    """a11 Exclusive Self-Attention (XSA)：以 FP32 从注意力输出中正交剔除自身 Value 分量，
    强迫有限滑窗注意力头专注聚合邻居上下文而非退化为自环（零新增参数、流式/离线严格等价）。"""
    yf, vf = y.float(), v_q.float()
    v_norm_sq = (vf * vf).sum(dim=-1, keepdim=True) + 1e-6
    return (yf - ((yf * vf).sum(dim=-1, keepdim=True) / v_norm_sq) * vf).to(y.dtype)


class ChunkLookaheadLayer(nn.Module):
    """★ 主力单层分块深前瞻注意力 + 因果 ConvNeXt（a11 局部相对 RoPE + NoPE Attention Sinks + XSA 升级版）：
    - 在当前 [commit_chunk C + lookahead L] 窗口内做完整双向自注意力，同时因果读取长度 <= W 的历史 KV Cache；
    - KV Cache 存储【未旋转 K】，每次将当前窗口锚定在局部坐标 W、历史锚定在 [W-past_len, W)，固定 RoPE 表长仅需 <= 128，
      并前置 num_sinks 个不加 RoPE 的可学习虚拟 Sink KV，多句连续流式数小时不重置状态亦严格 O(1)、零注意力坍缩；
    - 可选启用 Exclusive Self-Attention (XSA) 剔除自环分量，提升多音字消歧与三声变调上下文利用率；
    - 算完仅提交前 commit_len 个 token 的 KV 与卷积缓存，彻底丢弃 lookahead 状态，多层堆叠零前瞻膨胀；
    - 训练期 forward_windows 层主序零 chunk 循环全并行，与流式 forward_chunk 逐元素数学等价。"""

    def __init__(self, d_model: int = 256, n_heads: int = 4, window_size: int = 48, dropout: float = 0.0, num_sinks: int = 2, use_xsa: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.dropout = dropout
        self.num_sinks = int(num_sinks)
        self.use_xsa = bool(use_xsa)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        if self.num_sinks > 0:
            self.sink_k = nn.Parameter(torch.randn(1, n_heads, self.num_sinks, self.head_dim) * 0.02)
            self.sink_v = nn.Parameter(torch.randn(1, n_heads, self.num_sinks, self.head_dim) * 0.02)
        self.conv = CausalConvNeXtBlock(d_model, kernel_size=5, mult=2, dropout=dropout)
        _pos = torch.arange(128, dtype=torch.float32)
        _inv = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        _freqs = torch.outer(_pos, _inv)
        self.register_buffer("_rope_cos", _freqs.cos(), persistent=False)
        self.register_buffer("_rope_sin", _freqs.sin(), persistent=False)

    def _get_local_rope(self, needed_len: int, device: torch.device, dtype: torch.dtype):
        if self._rope_cos.shape[0] < needed_len or self._rope_cos.device != device:
            cap = max(needed_len, 128)
            with torch.inference_mode(False), torch.no_grad():
                pos = torch.arange(cap, device=device, dtype=torch.float32)
                inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
                freqs = torch.outer(pos, inv_freq)
                self._rope_cos = freqs.cos()
                self._rope_sin = freqs.sin()
        return self._rope_cos[:needed_len].to(dtype), self._rope_sin[:needed_len].to(dtype)

    def init_state(self, batch_size: int, device, dtype):
        return {
            "k": torch.zeros(batch_size, self.n_heads, 0, self.head_dim, device=device, dtype=dtype),
            "v": torch.zeros(batch_size, self.n_heads, 0, self.head_dim, device=device, dtype=dtype),
            "conv": self.conv.init_state(batch_size, device, dtype),
        }

    def forward_chunk(self, x_win: torch.Tensor, state: dict, commit_len: int, win_mask: torch.Tensor = None, output_commit_only: bool = False):
        B, M, D = x_win.shape
        W = self.window_size
        xn = self.norm1(x_win)
        if output_commit_only and commit_len < M and type(self.qkv) is nn.Linear:
            w_q, w_kv = self.qkv.weight.split([D, 2 * D], dim=0)
            q = F.linear(xn[:, :commit_len, :], w_q).reshape(B, commit_len, self.n_heads, self.head_dim).transpose(1, 2)
            kv = F.linear(xn, w_kv).reshape(B, M, 2, self.n_heads, self.head_dim)
            k_raw, v = kv.permute(2, 0, 3, 1, 4)
        else:
            qkv = self.qkv(xn).reshape(B, M, 3, self.n_heads, self.head_dim)
            q, k_raw, v = qkv.permute(2, 0, 3, 1, 4)
            if output_commit_only and commit_len < M:
                q = q[:, :, :commit_len, :]
        q_len = q.shape[2]
        past_len = state["k"].shape[2]
        k_cat_raw = torch.cat([state["k"], k_raw], dim=2)
        v_all = torch.cat([state["v"], v], dim=2)

        cos, sin = self._get_local_rope(W + M, x_win.device, q.dtype)
        off = W - past_len
        q_rot = _apply_rope_with_cache(q, cos[W : W + q_len][None, None, :, :], sin[W : W + q_len][None, None, :, :])
        k_all = _apply_rope_with_cache(k_cat_raw, cos[off : off + past_len + M][None, None, :, :], sin[off : off + past_len + M][None, None, :, :])

        attn_mask = None
        if win_mask is not None:
            key_valid = torch.cat([torch.ones(B, past_len, device=x_win.device, dtype=torch.bool), win_mask], dim=1)
            attn_mask = key_valid[:, None, None, :]
        if self.num_sinks > 0:
            sk = self.sink_k.to(dtype=k_all.dtype).expand(B, -1, -1, -1)
            sv = self.sink_v.to(dtype=v_all.dtype).expand(B, -1, -1, -1)
            k_attn = torch.cat([sk, k_all], dim=2)
            v_attn = torch.cat([sv, v_all], dim=2)
            if attn_mask is not None:
                sink_valid = torch.ones(B, 1, 1, self.num_sinks, device=x_win.device, dtype=torch.bool)
                attn_mask = torch.cat([sink_valid, attn_mask], dim=-1)
        else:
            k_attn, v_attn = k_all, v_all

        # a9/a11: 统一使用 F.scaled_dot_product_attention，与离线 forward_windows 走同一注意力内核消除 CUDA 数值漂移
        out = F.scaled_dot_product_attention(
            q_rot, k_attn, v_attn, attn_mask=attn_mask,
            dropout_p=(self.dropout if self.training else 0.0),
        )
        if self.use_xsa:
            out = _exclusive_self_attention_proj(out, v[:, :, :q_len, :])
        out = out.transpose(1, 2).reshape(B, q_len, D)
        h = x_win[:, :q_len, :] + self.attn_drop(self.out_proj(out))

        pad_left = self.conv.dwconv.pad_left
        buf = torch.cat([state["conv"], h.transpose(1, 2)], dim=-1)
        conv_out = self.conv.dwconv.conv(buf).transpose(1, 2)
        h_out = h + self.conv.drop(self.conv.pw2(F.gelu(self.conv.pw1(self.conv.norm(conv_out)))))
        new_conv = buf[:, :, commit_len : commit_len + pad_left] if pad_left > 0 else state["conv"]

        new_k = k_cat_raw[:, :, :past_len + commit_len, :][:, :, -W:, :] if W > 0 else k_cat_raw[:, :, :0, :]
        new_v = v_all[:, :, :past_len + commit_len, :][:, :, -W:, :] if W > 0 else v_all[:, :, :0, :]
        return h_out, {"k": new_k, "v": new_v, "conv": new_conv}

    def forward_windows(
        self,
        x_win: torch.Tensor,
        win_mask: torch.Tensor,
        past_valid: torch.Tensor,
        chunk_size: int,
        output_commit_only: bool = False,
    ) -> torch.Tensor:
        """层主序全窗口零循环并行前向（局部窗口相对 RoPE + NoPE Sinks + XSA + ConvNeXt 同步向量化）。"""
        B, N, M, D = x_win.shape
        C, W = chunk_size, self.window_size
        H, dh = self.n_heads, self.head_dim
        q_len = C if (output_commit_only and C < M) else M

        xn = self.norm1(x_win)
        if output_commit_only and C < M and type(self.qkv) is nn.Linear:
            w_q, w_kv = self.qkv.weight.split([D, 2 * D], dim=0)
            q = F.linear(xn[:, :, :C, :], w_q).reshape(B, N, C, H, dh).permute(0, 1, 3, 2, 4)
            kv = F.linear(xn, w_kv).reshape(B, N, M, 2, H, dh)
            k_raw = kv[:, :, :, 0].permute(0, 1, 3, 2, 4)
            v = kv[:, :, :, 1].permute(0, 1, 3, 2, 4)
        else:
            qkv = self.qkv(xn).reshape(B, N, M, 3, H, dh)
            q = qkv[:, :, :q_len, 0].permute(0, 1, 3, 2, 4)
            k_raw = qkv[:, :, :, 1].permute(0, 1, 3, 2, 4)
            v = qkv[:, :, :, 2].permute(0, 1, 3, 2, 4)

        if W > 0:
            k_commit = k_raw[:, :, :, :C, :].permute(0, 2, 1, 3, 4).reshape(B, H, N * C, dh)
            v_commit = v[:, :, :, :C, :].permute(0, 2, 1, 3, 4).reshape(B, H, N * C, dh)
            end_p = W + (N - 1) * C
            k_past = F.pad(k_commit, (0, 0, W, 0))[:, :, :end_p, :].unfold(2, W, C).permute(0, 2, 1, 4, 3)
            v_past = F.pad(v_commit, (0, 0, W, 0))[:, :, :end_p, :].unfold(2, W, C).permute(0, 2, 1, 4, 3)
            k_cat_raw = torch.cat([k_past, k_raw], dim=3)
            v_all = torch.cat([v_past, v], dim=3)
            key_valid = torch.cat([past_valid[None, :, :].expand(B, -1, -1), win_mask], dim=2)
        else:
            k_cat_raw, v_all, key_valid = k_raw, v, win_mask

        cos, sin = self._get_local_rope(W + M, x_win.device, q.dtype)
        q_rot = _apply_rope_with_cache(q, cos[W : W + q_len][None, None, None, :, :], sin[W : W + q_len][None, None, None, :, :])
        k_all = _apply_rope_with_cache(k_cat_raw, cos[: W + M][None, None, None, :, :], sin[: W + M][None, None, None, :, :])

        if self.num_sinks > 0:
            sk = self.sink_k.to(dtype=k_all.dtype).unsqueeze(1).expand(B, N, -1, -1, -1)
            sv = self.sink_v.to(dtype=v_all.dtype).unsqueeze(1).expand(B, N, -1, -1, -1)
            k_attn = torch.cat([sk, k_all], dim=3)
            v_attn = torch.cat([sv, v_all], dim=3)
            sink_valid = torch.ones(B, N, self.num_sinks, device=x_win.device, dtype=torch.bool)
            key_valid_attn = torch.cat([sink_valid, key_valid], dim=2)
            total_k = self.num_sinks + W + M
        else:
            k_attn, v_attn, key_valid_attn, total_k = k_all, v_all, key_valid, W + M

        out = F.scaled_dot_product_attention(
            q_rot.reshape(B * N, H, q_len, dh),
            k_attn.reshape(B * N, H, total_k, dh),
            v_attn.reshape(B * N, H, total_k, dh),
            attn_mask=key_valid_attn.reshape(B * N, 1, 1, total_k),
            dropout_p=(self.dropout if self.training else 0.0),
        )
        if self.use_xsa:
            v_q = v[:, :, :, :q_len, :].reshape(B * N, H, q_len, dh)
            out = _exclusive_self_attention_proj(out, v_q)
        out = out.transpose(1, 2).reshape(B, N, q_len, D)
        h = x_win[:, :, :q_len, :] + self.attn_drop(self.out_proj(out))

        pad_left = self.conv.dwconv.pad_left
        if pad_left > 0:
            h_commit = h[:, :, :C, :].reshape(B, N * C, D)
            end_c = pad_left + (N - 1) * C
            conv_state = F.pad(h_commit, (0, 0, pad_left, 0))[:, :end_c, :].unfold(1, pad_left, C)
            buf = torch.cat([conv_state, h.transpose(2, 3)], dim=3).reshape(B * N, D, pad_left + q_len)
        else:
            buf = h.transpose(2, 3).reshape(B * N, D, q_len)
        conv_out = self.conv.dwconv.conv(buf).transpose(1, 2).reshape(B, N, q_len, D)
        return h + self.conv.drop(self.conv.pw2(F.gelu(self.conv.pw1(self.conv.norm(conv_out)))))


class ChunkLookaheadBackbone(nn.Module):
    """★ AetherTTS 唯一主力流式输入主干：5 层深双向分块前瞻注意力（中文 C=4, L=8, W=48；英文 C=4, L=12, L0=6, W=72；a11 含 2 NoPE Sinks + XSA）。"""

    def __init__(self, d_model: int = 256, chunk_size: int = 4, lookahead: int = 8, n_layers: int = 5, n_heads: int = 4, window_size: int = 48, dropout: float = 0.0, first_lookahead: int = None, num_sinks: int = 2, use_xsa: bool = True):
        super().__init__()
        self.is_streaming = True
        self.d_model = d_model
        self.chunk_size = chunk_size
        self.lookahead = lookahead
        self.first_lookahead = lookahead if first_lookahead is None else max(1, min(int(first_lookahead), lookahead))
        self.num_sinks = int(num_sinks)
        self.use_xsa = bool(use_xsa)
        self.layers = nn.ModuleList([ChunkLookaheadLayer(d_model, n_heads=n_heads, window_size=window_size, dropout=dropout, num_sinks=self.num_sinks, use_xsa=self.use_xsa) for _ in range(n_layers)])

    def _run_window(self, win: torch.Tensor, layer_states: list, commit_len: int, win_mask: torch.Tensor = None):
        h = win
        new_layers = []
        last_idx = len(self.layers) - 1
        for idx, (l, st) in enumerate(zip(self.layers, layer_states)):
            h, nst = l.forward_chunk(h, st, commit_len=commit_len, win_mask=win_mask, output_commit_only=(idx == last_idx))
            new_layers.append(nst)
        return h[:, :commit_len, :], new_layers

    def _forward_sequential(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T, _ = x.shape
        layer_states = [l.init_state(B, x.device, x.dtype) for l in self.layers]
        emits = []
        for s in range(0, T, self.chunk_size):
            c_len = min(self.chunk_size, T - s)
            cur_la = self.first_lookahead if s == 0 else self.lookahead
            e = min(T, s + self.chunk_size + cur_la)
            win_mask = mask[:, s:e] if mask is not None else None
            h_commit, layer_states = self._run_window(x[:, s:e, :], layer_states, commit_len=c_len, win_mask=win_mask)
            emits.append(h_commit)
        return torch.cat(emits, dim=1) if emits else x[:, :0, :]

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        B, T, D = x.shape
        if T == 0:
            return x[:, :0, :]
        C, L = self.chunk_size, self.lookahead
        M = C + L
        N = (T + C - 1) // C
        T_pad = (N - 1) * C + M
        pad_r = T_pad - T
        x_pad = F.pad(x, (0, 0, 0, pad_r)) if pad_r > 0 else x
        if mask is None:
            mask_pad = (torch.arange(T_pad, device=x.device)[None, :] < T).expand(B, -1)
        else:
            mask_pad = F.pad(mask, (0, pad_r), value=False) if pad_r > 0 else mask

        x_win = x_pad.unfold(1, M, C).transpose(2, 3).contiguous()
        win_mask = mask_pad.unfold(1, M, C).contiguous()
        # 渐进首块前瞻：Chunk 0 屏蔽 C + first_lookahead 之后的右前瞻位，因卷积严格因果故与长度 C + L0 的前向完全逐位等价
        if self.first_lookahead < L and N > 0:
            win_mask = win_mask.clone()
            win_mask[:, 0, C + self.first_lookahead :] = False

        W = self.layers[0].window_size
        if W > 0:
            chunk_starts = torch.arange(N, device=x.device)[:, None] * C
            past_valid = (chunk_starts - W + torch.arange(W, device=x.device)[None, :]) >= 0
        else:
            past_valid = torch.zeros(N, 0, device=x.device, dtype=torch.bool)

        h = x_win
        last_idx = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            h = layer.forward_windows(
                h, win_mask, past_valid,
                chunk_size=C, output_commit_only=(idx == last_idx),
            )
        return h[:, :, :C, :].reshape(B, N * C, D)[:, :T, :]

    def init_state(self, batch_size: int, device, dtype):
        return {
            "buf": torch.zeros(batch_size, 0, self.d_model, device=device, dtype=dtype),
            "layers": [l.init_state(batch_size, device, dtype) for l in self.layers],
            "started": False,
        }

    def forward_committed_with_lookahead(self, x_commit: torch.Tensor, x_lookahead: torch.Tensor, state: dict):
        """Phase 2 流式前端原生接口：显式区分已确认提交音素与暂定前瞻音素（前瞻永不写入缓存，下一拍可被前端无损修正）。"""
        c_len = x_commit.shape[1]
        if c_len == 0:
            return x_commit, state
        win = torch.cat([x_commit, x_lookahead], dim=1) if x_lookahead.shape[1] > 0 else x_commit
        h_commit, new_layers = self._run_window(win, state["layers"], commit_len=c_len)
        return h_commit, {"buf": state["buf"], "layers": new_layers, "started": True}

    def forward_step(self, x_new: torch.Tensor, state: dict, is_final: bool = False):
        buf = torch.cat([state["buf"], x_new], dim=1) if x_new.shape[1] > 0 else state["buf"]
        layer_states = state["layers"]
        started = bool(state.get("started", False))
        emits = []
        while True:
            cur_la = self.lookahead if started else self.first_lookahead
            if buf.shape[1] < self.chunk_size + cur_la:
                break
            win = buf[:, :self.chunk_size + cur_la, :]
            h_commit, layer_states = self._run_window(win, layer_states, commit_len=self.chunk_size)
            emits.append(h_commit)
            buf = buf[:, self.chunk_size:, :]
            started = True
        if is_final:
            while buf.shape[1] > 0:
                cur_la = self.lookahead if started else self.first_lookahead
                c_len = min(self.chunk_size, buf.shape[1])
                win = buf[:, :c_len + cur_la, :]
                h_commit, layer_states = self._run_window(win, layer_states, commit_len=c_len)
                emits.append(h_commit)
                buf = buf[:, c_len:, :]
                started = True
        out = torch.cat(emits, dim=1) if emits else torch.zeros(buf.shape[0], 0, self.d_model, device=buf.device, dtype=buf.dtype)
        return out, {"buf": buf, "layers": layer_states, "started": started}


class GatedDeltaNetBlock(nn.Module):
    """[归档保留] 标准门控 DeltaNet"""

    def __init__(self, d_model: int = 256, n_heads: int = 4, ffn_hidden: int = 384, d_conv: int = 4):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.qkv_conv = CausalConv1d(d_model * 3, d_model * 3, kernel_size=d_conv, groups=d_model * 3)
        self.ba_proj = nn.Linear(d_model, n_heads * 2, bias=True)
        with torch.no_grad():
            self.ba_proj.bias[:n_heads].zero_()
            self.ba_proj.bias[n_heads:].fill_(2.0)
        self.z = nn.Linear(d_model, d_model, bias=False)
        self.o_norm = nn.GroupNorm(n_heads, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn_gate = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ffn_up = nn.Linear(d_model, ffn_hidden, bias=False)
        self.ffn_down = nn.Linear(ffn_hidden, d_model, bias=False)

    def _run(self, x: torch.Tensor, attn, conv_state, S_init):
        B, T, D = x.shape
        xn = self.norm1(x)
        qkv_in = self.qkv(xn).transpose(1, 2)
        if conv_state is None:
            qkv_c, new_conv = F.silu(self.qkv_conv(qkv_in).transpose(1, 2)), None
        else:
            qkv_raw, new_conv = self.qkv_conv.forward_step(qkv_in, conv_state)
            qkv_c = F.silu(qkv_raw.transpose(1, 2))
        q, k, v = qkv_c.reshape(B, T, 3, self.n_heads, self.head_dim).float().unbind(2)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        b_logit, a_logit = self.ba_proj(xn).float().reshape(B, T, 2, self.n_heads).unbind(2)
        beta, log_alpha = torch.sigmoid(b_logit), F.logsigmoid(a_logit)
        if S_init is None:
            S_init = torch.zeros(B, self.n_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        o, S = attn(q, k, v, beta, log_alpha, S_init)
        y = self.o_norm(o.reshape(B * T, D).to(x.dtype)).reshape(B, T, D) * F.silu(self.z(xn))
        h = x + self.out_proj(y)
        xc = self.norm2(h)
        return h + self.ffn_down(F.silu(self.ffn_gate(xc)) * self.ffn_up(xc)), new_conv, S

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._run(x, gated_delta_rule_chunkwise, None, None)[0]

    def init_state(self, batch_size: int, device, dtype):
        return {
            "conv": self.qkv_conv.init_state(batch_size, device, dtype),
            "S": torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, device=device, dtype=torch.float32),
        }

    def forward_step(self, x: torch.Tensor, state: dict):
        if x.shape[1] == 0:
            return x, state
        out, new_conv, S = self._run(x, gated_delta_rule_recurrent, state["conv"], state["S"])
        return out, {"conv": new_conv, "S": S}


class GatedDeltaNetBackbone(nn.Module):
    """[归档保留] E4 浅前瞻 + 标准门控 DeltaNet"""

    def __init__(self, d_model: int = 256, k_left: int = 3, lookahead: int = 4, n_layers: int = 5, n_heads: int = 4):
        super().__init__()
        self.is_streaming = True
        self.lookahead_layer = CentralizedLookaheadBlock(d_model, k_left=k_left, lookahead=lookahead, mult=2)
        self.layers = nn.ModuleList([GatedDeltaNetBlock(d_model, n_heads=n_heads, ffn_hidden=384, d_conv=4) for _ in range(n_layers)])

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        h = self.lookahead_layer(x)
        for l in self.layers:
            h = l(h)
        return h

    def init_state(self, batch_size: int, device, dtype):
        return {"la": self.lookahead_layer.init_state(batch_size, device, dtype), "layers": [l.init_state(batch_size, device, dtype) for l in self.layers]}

    def forward_step(self, x_new: torch.Tensor, state: dict, is_final: bool = False):
        h, la_st = self.lookahead_layer.forward_step(x_new, state["la"], is_final=is_final)
        if h.shape[1] == 0:
            return h, {"la": la_st, "layers": state["layers"]}
        new_layers = []
        for l, st in zip(self.layers, state["layers"]):
            h, nst = l.forward_step(h, st)
            new_layers.append(nst)
        return h, {"la": la_st, "layers": new_layers}


# ==============================================================================
# 5.3 单调对齐器（掩码防填充泄漏 + 位置消歧）& 浊音感知声学模型 AetherAcousticModel (a5)
# ==============================================================================
@torch.no_grad()
def build_beta_binomial_log_prior_ref(text_lens: torch.Tensor, mel_lens: torch.Tensor, max_t: int, max_f: int, scaling: float = 1.0) -> torch.Tensor:
    B = text_lens.shape[0]
    device = text_lens.device
    log_prior = torch.full((B, max_f, max_t), -1e4, device=device, dtype=torch.float32)
    for b in range(B):
        F_b = int(mel_lens[b].item())
        T_b = int(text_lens[b].item())
        if T_b <= 1:
            log_prior[b, :F_b, :T_b] = 0.0
            continue
        n = float(T_b - 1)
        f = torch.arange(F_b, device=device, dtype=torch.float32)[:, None]
        t = torch.arange(T_b, device=device, dtype=torch.float32)[None, :]
        alpha = scaling * (f + 1.0)
        beta = scaling * (float(F_b) - f)
        log_comb = torch.lgamma(torch.tensor(n + 1.0, device=device)) - torch.lgamma(t + 1.0) - torch.lgamma(n - t + 1.0)
        log_beta_num = torch.lgamma(t + alpha) + torch.lgamma(n - t + beta) - torch.lgamma(n + alpha + beta)
        log_beta_den = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
        log_prior[b, :F_b, :T_b] = (log_comb + log_beta_num - log_beta_den).clamp(min=-50.0)
    return log_prior


@torch.no_grad()
def build_beta_binomial_log_prior(text_lens: torch.Tensor, mel_lens: torch.Tensor, max_t: int, max_f: int, scaling: float = 1.0) -> torch.Tensor:
    B = text_lens.shape[0]
    device = text_lens.device
    f_col = torch.arange(max_f, device=device, dtype=torch.float32).view(1, max_f, 1)
    t_row = torch.arange(max_t, device=device, dtype=torch.float32).view(1, 1, max_t)
    n = (text_lens.to(torch.float32) - 1.0).view(B, 1, 1)
    f_b = mel_lens.to(torch.float32).view(B, 1, 1)
    alpha = scaling * (f_col + 1.0)
    beta = scaling * (f_b - f_col)
    log_comb = torch.lgamma(n + 1.0) - torch.lgamma(t_row + 1.0) - torch.lgamma(n - t_row + 1.0)
    log_beta_num = torch.lgamma(t_row + alpha) + torch.lgamma(n - t_row + beta) - torch.lgamma(n + alpha + beta)
    log_beta_den = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
    dense = (log_comb + log_beta_num - log_beta_den).clamp_(min=-50.0)
    valid = (f_col < f_b) & (t_row < text_lens.to(torch.float32).view(B, 1, 1))
    single_tok = (text_lens <= 1).view(B, 1, 1)
    out = torch.full((B, max_f, max_t), -1e4, device=device, dtype=torch.float32)
    out = torch.where(valid & ~single_tok, dense, out)
    out = torch.where(valid & single_tok, torch.zeros_like(out), out)
    return out


class AlignmentEncoder(nn.Module):
    """RAD-TTS / FastPitch / NeMo 规范单调对齐编码器（a8 根治稀疏锚点坍缩版）：
    - 去除绝对 pos_pe，升级为 3 层 query_proj + 2 层宽通道 key_proj 增强局部音素/频谱分辨力；
    - 先在有效 text_mask 上仅对内容相似度（单位球余弦 × scale=10.0，对 AdamW weight_decay=1e-2 尺度不变）做 F.log_softmax，
      再在 log_softmax 外部叠加 Beta-Binomial 对数先验：attn_logprob = log_softmax(content) + prior_weight * attn_log_prior；
    - 配合 forward_sum_loss 中 blank_logprob=-1.0 + 二次 log_softmax，保证所有音素分数 <= log_prior < blank，
      从能量地形上彻底消除“少数锚点吞帧 + 其余音素 1 帧”的 CTC 捷径吸引子。"""

    def __init__(self, n_mels: int = 100, d_text: int = 256, d_attn: int = 80, scale: float = 10.0, prior_weight: float = 1.0):
        super().__init__()
        self.d_text = d_text
        self.key_proj = nn.Sequential(
            nn.Conv1d(d_text, d_text * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(d_text * 2, d_attn, 1),
        )
        self.query_proj = nn.Sequential(
            nn.Conv1d(n_mels, n_mels * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(n_mels * 2, n_mels, 1),
            nn.ReLU(),
            nn.Conv1d(n_mels, d_attn, 1),
        )
        self.scale = scale
        self.prior_weight = prior_weight

    def forward(self, mel: torch.Tensor, text_emb: torch.Tensor, text_mask: torch.Tensor, attn_log_prior: torch.Tensor = None, mel_mask: torch.Tensor = None):
        # 对齐 logits 直接决定 Viterbi 硬时长，整段强制 FP32：autocast 下 .float() 挡不住 bmm / conv 被降精度
        with torch.autocast(mel.device.type, enabled=False):
            t_in = text_emb.float() * text_mask[:, :, None].to(torch.float32)
            m_in = mel.float() * mel_mask[:, None, :].to(torch.float32) if mel_mask is not None else mel.float()
            keys = F.normalize(self.key_proj(t_in.transpose(1, 2)), dim=1)
            queries = F.normalize(self.query_proj(m_in), dim=1)
            content_logits = torch.bmm(queries.transpose(1, 2), keys) * self.scale
            content_logits = content_logits.masked_fill(~text_mask[:, None, :], -1e4)
            # 1) 仅对内容相似度在有效 token 上做 log_softmax
            attn_logprob = F.log_softmax(content_logits, dim=-1)
            # 2) 在 log_softmax 外部叠加 Beta-Binomial 对数先验（避免先验惩罚在 softmax 分母中被锚点自消）
            if attn_log_prior is not None:
                attn_logprob = attn_logprob + self.prior_weight * attn_log_prior.float()
            attn_logprob = attn_logprob.masked_fill(~text_mask[:, None, :], -1e4)
            return attn_logprob, torch.softmax(attn_logprob, dim=-1)


def forward_sum_loss(attn_logprob: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor, blank_logprob: float = -1.0) -> torch.Tensor:
    """RAD-TTS / FastPitch / NeMo 规范 Forward-Sum (CTC) 对齐损失：
    在 attn_logprob (= log_softmax(content) + log_prior) 左侧拼接 blank_logprob=-1.0，
    屏蔽超出 text_lens 的填充列后再做二次 log_softmax，彻底消除禁用 blank (-1e4) 时的稀疏锚点坍缩捷径。"""
    B, F_max, T_max = attn_logprob.shape
    device = attn_logprob.device
    blank = torch.full((B, F_max, 1), float(blank_logprob), device=device, dtype=torch.float32)
    lp = torch.cat([blank, attn_logprob.float()], dim=-1)
    key_inds = torch.arange(T_max + 1, device=device, dtype=torch.long)
    lp = lp.masked_fill(key_inds.view(1, 1, -1) > text_lens.view(B, 1, 1), -1e9)
    log_probs = F.log_softmax(lp, dim=-1).transpose(0, 1)
    # 单次 GPU->CPU 同步取回全部文本长度：逐句 tl.item() 每步触发 B 次同步并反复排空 GPU 流水线（CPU 侧热点）
    targets = torch.cat([torch.arange(1, int(tl) + 1, device=device, dtype=torch.long) for tl in text_lens.tolist()])
    return F.ctc_loss(log_probs, targets, mel_lens, text_lens, blank=0, zero_infinity=True)


@torch.no_grad()
def viterbi_monotonic_alignment_ref(attn_logprob: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor):
    B, F_max, T_max = attn_logprob.shape
    lp_np = attn_logprob.detach().cpu().float().numpy()
    durations = np.zeros((B, T_max), dtype=np.int64)
    attn_hard = np.zeros((B, F_max, T_max), dtype=np.float32)
    for b in range(B):
        F_b, T_b = int(mel_lens[b].item()), int(text_lens[b].item())
        val = lp_np[b, :F_b, :T_b]
        dp = np.full((F_b, T_b), -1e9, dtype=np.float32)
        dp[0, 0] = val[0, 0]
        for f in range(1, F_b):
            dp[f, 0] = dp[f - 1, 0] + val[f, 0]
            t_max = min(f + 1, T_b)
            dp[f, 1:t_max] = np.maximum(dp[f - 1, 1:t_max], dp[f - 1, 0:t_max - 1]) + val[f, 1:t_max]
        t = T_b - 1
        for f in range(F_b - 1, -1, -1):
            durations[b, t] += 1
            attn_hard[b, f, t] = 1.0
            if f > 0 and t > 0 and (dp[f - 1, t - 1] > dp[f - 1, t] or f <= t):
                t -= 1
    return torch.from_numpy(attn_hard).to(attn_logprob.device), torch.from_numpy(durations).to(attn_logprob.device)


_VITERBI_NUMBA_KERNEL = None
try:
    from numba import njit as _nb_njit, prange as _nb_prange

    def _viterbi_numba_impl(lp, txt_np, mel_np):
        B, F_max, T_max = lp.shape
        attn_hard = np.zeros((B, F_max, T_max), dtype=np.float32)
        durations = np.zeros((B, T_max), dtype=np.int64)
        for b in _nb_prange(B):
            Fm = mel_np[b]
            Tm = txt_np[b]
            if Fm <= 0 or Tm <= 0:
                continue
            if Fm > F_max:
                Fm = F_max
            if Tm > T_max:
                Tm = T_max
            dp = np.full((F_max, T_max), np.float32(-1e9), dtype=np.float32)
            dp[0, 0] = lp[b, 0, 0]
            for f in range(1, F_max):
                dp[f, 0] = dp[f - 1, 0] + lp[b, f, 0]
                t_hi = f + 1 if f + 1 < T_max else T_max
                for t in range(1, t_hi):
                    a = dp[f - 1, t]
                    c = dp[f - 1, t - 1]
                    dp[f, t] = (a if a >= c else c) + lp[b, f, t]
            tb = Tm - 1
            for f in range(Fm - 1, -1, -1):
                durations[b, tb] += 1
                attn_hard[b, f, tb] = 1.0
                if f > 0 and tb > 0:
                    if (dp[f - 1, tb - 1] > dp[f - 1, tb]) or (f <= tb):
                        tb -= 1
        return attn_hard, durations

    try:
        _VITERBI_NUMBA_KERNEL = _nb_njit(parallel=True, cache=True)(_viterbi_numba_impl)
    except Exception:
        _VITERBI_NUMBA_KERNEL = _nb_njit(parallel=True)(_viterbi_numba_impl)
except Exception:
    _VITERBI_NUMBA_KERNEL = None


@torch.no_grad()
def viterbi_monotonic_alignment(attn_logprob: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor):
    B, F_max, T_max = attn_logprob.shape
    lp = attn_logprob.detach().cpu().float().numpy()
    mel_np = mel_lens.detach().cpu().numpy().astype(np.int64)
    txt_np = text_lens.detach().cpu().numpy().astype(np.int64)

    if _VITERBI_NUMBA_KERNEL is not None and F_max > 0 and T_max > 0 and B > 0:
        attn_hard, durations = _VITERBI_NUMBA_KERNEL(
            np.ascontiguousarray(lp), np.ascontiguousarray(txt_np), np.ascontiguousarray(mel_np)
        )
        return torch.from_numpy(attn_hard).to(attn_logprob.device), torch.from_numpy(durations).to(attn_logprob.device)

    dp = np.full((B, F_max, T_max), -1e9, dtype=np.float32)
    if F_max > 0:
        dp[:, 0, 0] = lp[:, 0, 0]
    for f in range(1, F_max):
        np.add(dp[:, f - 1, 0], lp[:, f, 0], out=dp[:, f, 0])
        t_hi = min(f + 1, T_max)
        if t_hi > 1:
            np.maximum(dp[:, f - 1, 1:t_hi], dp[:, f - 1, 0:t_hi - 1], out=dp[:, f, 1:t_hi])
            dp[:, f, 1:t_hi] += lp[:, f, 1:t_hi]

    durations = np.zeros((B, T_max), dtype=np.int64)
    attn_hard = np.zeros((B, F_max, T_max), dtype=np.float32)
    t_cur = np.maximum(txt_np - 1, 0)
    for f in range(F_max - 1, -1, -1):
        active = np.nonzero(f < mel_np)[0]
        if active.size == 0:
            continue
        tb = t_cur[active]
        durations[active, tb] += 1
        attn_hard[active, f, tb] = 1.0
        if f > 0:
            d_left = dp[active, f - 1, np.maximum(tb - 1, 0)]
            d_stay = dp[active, f - 1, tb]
            move = (tb > 0) & ((d_left > d_stay) | (f <= tb))
            t_cur[active] = tb - move
    return torch.from_numpy(attn_hard).to(attn_logprob.device), torch.from_numpy(durations).to(attn_logprob.device)


def expand_by_duration(h: torch.Tensor, durations: torch.Tensor, max_frames: int = None):
    B, _, D = h.shape
    outs, out_lens = [], []
    for b in range(B):
        rep = torch.repeat_interleave(h[b], durations[b].clamp(min=0), dim=0)
        if max_frames is not None:
            rep = F.pad(rep, (0, 0, 0, max_frames - rep.shape[0])) if rep.shape[0] < max_frames else rep[:max_frames]
        outs.append(rep); out_lens.append(rep.shape[0])
    F_max = max(out_lens) if max_frames is None else max_frames
    padded = torch.zeros(B, F_max, D, device=h.device, dtype=h.dtype)
    for b, rep in enumerate(outs):
        padded[b, :rep.shape[0]] = rep
    return padded, torch.tensor(out_lens, device=h.device, dtype=torch.long)


FRAME_PHASE_DIM = 24


def frame_phase_and_dur(durations: torch.Tensor, max_frames: int):
    B, T = durations.shape
    device = durations.device
    if T == 0 or max_frames == 0:
        return (
            torch.zeros(B, max_frames, device=device, dtype=torch.long),
            torch.ones(B, max_frames, device=device, dtype=torch.long),
        )
    d = durations.long().clamp(min=0)
    ends = torch.cumsum(d, dim=1)
    starts = ends - d
    idx = torch.arange(max_frames, device=device, dtype=torch.long).unsqueeze(0).expand(B, max_frames).contiguous()
    tok_idx = torch.searchsorted(ends, idx, right=True)
    valid = tok_idx < T
    tok_safe = tok_idx.clamp(max=T - 1)
    s_f = starts.gather(1, tok_safe)
    d_f = d.gather(1, tok_safe)
    tau = torch.where(valid, idx - s_f, torch.zeros_like(idx))
    dur_f = torch.where(valid, d_f.clamp(min=1), torch.ones_like(idx))
    return tau, dur_f


def build_frame_phase_features(durations: torch.Tensor, max_frames: int) -> torch.Tensor:
    tau, dur_f = frame_phase_and_dur(durations, max_frames)
    tau_f = tau.to(torch.float32)
    dur_ff = dur_f.to(torch.float32)
    rem_f = (dur_ff - 1.0 - tau_f).clamp(min=0.0)
    prog = (tau_f + 0.5) / dur_ff

    prog_angles = prog.unsqueeze(-1) * torch.tensor([2.0 * math.pi * k for k in (1, 2, 4, 8)], device=durations.device, dtype=torch.float32)
    inv_scales = torch.tensor([1.0 / 2.0, 1.0 / 6.0, 1.0 / 18.0], device=durations.device, dtype=torch.float32)
    tau_angles = tau_f.unsqueeze(-1) * inv_scales
    rem_angles = rem_f.unsqueeze(-1) * inv_scales
    scalars = torch.stack([
        (tau_f / 32.0).clamp(max=2.0),
        (rem_f / 32.0).clamp(max=2.0),
        prog,
        torch.log1p(dur_ff) / 4.0,
    ], dim=-1)
    return torch.cat([
        torch.sin(prog_angles), torch.cos(prog_angles),
        torch.sin(tau_angles), torch.cos(tau_angles),
        torch.sin(rem_angles), torch.cos(rem_angles),
        scalars,
    ], dim=-1)


class CausalPredictorHead(nn.Module):
    """多尺度空洞因果深度可分离残差预测头（a9）：
    较旧版两层稠密 k=3 卷积（RF=5 帧）感受野扩至 29 帧（叠加 frame_pre 后达 33 帧≈352ms + 2 帧前瞻），
    参数量减半、ARM CPU 算力降 ~3x，且内置 Dropout 抗过拟合与 100% 数值等价流式缓存。"""

    def __init__(self, d_model: int = 256, kernel_size: int = 5, out_dim: int = 1, dilations=(1, 2, 4), dropout: float = 0.0):
        super().__init__()
        self.out_dim = out_dim
        self.dw_convs = nn.ModuleList([
            CausalConv1d(d_model, d_model, kernel_size, groups=d_model, dilation=d) for d in dilations
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in dilations])
        self.pws = nn.ModuleList([nn.Linear(d_model, d_model) for _ in dilations])
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for dw, ln, pw in zip(self.dw_convs, self.norms, self.pws):
            y = dw(h.transpose(1, 2)).transpose(1, 2)
            y = F.silu(pw(ln(y)))
            h = h + self.drop(y)
        out = self.proj(h)
        return out.squeeze(-1) if self.out_dim == 1 else out

    def init_state(self, batch_size: int, device, dtype):
        return [dw.init_state(batch_size, device, dtype) for dw in self.dw_convs]

    def forward_step(self, x: torch.Tensor, state):
        if x.shape[1] == 0:
            shape = (x.shape[0], 0) if self.out_dim == 1 else (x.shape[0], 0, self.out_dim)
            return torch.zeros(*shape, device=x.device, dtype=x.dtype), state
        h = x
        new_states = []
        for dw, ln, pw, st in zip(self.dw_convs, self.norms, self.pws, state):
            y, nst = dw.forward_step(h.transpose(1, 2), st)
            y = F.silu(pw(ln(y.transpose(1, 2))))
            h = h + self.drop(y)
            new_states.append(nst)
        out = self.proj(h)
        return (out.squeeze(-1) if self.out_dim == 1 else out), new_states


_MEL_FREQ_WEIGHT_CACHE = {}


def get_valid_mel_bins(n_mels: int, sample_rate: int = 24000, effective_fmax: float = None) -> int:
    """返回有效带宽内的 Mel bin 数量（如 LJSpeech 22.05kHz->24kHz 在 effective_fmax=10500Hz 时屏蔽顶部 11kHz 人工重采样悬崖）。"""
    nyq = sample_rate / 2.0
    if effective_fmax is None or effective_fmax >= nyq - 100.0:
        return n_mels
    m_max = 2595.0 * math.log10(1.0 + nyq / 700.0)
    m_pts = np.linspace(0.0, m_max, n_mels + 2, dtype=np.float64)[1:-1]
    hz = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    n_valid = int(np.sum(hz <= float(effective_fmax) + 300.0))
    return max(16, min(n_mels, n_valid))


def get_mel_freq_weights(n_mels: int, device: torch.device, dtype: torch.dtype, sample_rate: int = 24000, effective_fmax: float = None) -> torch.Tensor:
    """a10 感知频带权重（均值归一化为 1.0）：强化 1-4 kHz 共振峰清晰度频段 (1.45x) 与 4-10.5 kHz 空气/清擦音区 (1.35x)；
    当数据源带宽受限（如 LJSpeech 22.05kHz 重采样至 24kHz，effective_fmax=10500Hz）时，在 10.5-11.0kHz 以上平滑滚降，
    避免 L1 / df2 二阶曲率与判别器在 11.025kHz 砖墙悬崖上空耗容量。"""
    fmax_key = None if effective_fmax is None else round(float(effective_fmax), 1)
    key = (n_mels, sample_rate, fmax_key, device, dtype)
    w = _MEL_FREQ_WEIGHT_CACHE.get(key)
    if w is None:
        nyq = sample_rate / 2.0
        m_max = 2595.0 * math.log10(1.0 + nyq / 700.0)
        m_pts = np.linspace(0.0, m_max, n_mels + 2, dtype=np.float64)[1:-1]
        hz = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
        # 0-1 kHz: 1.0 -> 1-4 kHz 存在感/清晰度峰: 1.45 -> 4-12 kHz 空气/清擦音区: 1.35
        wt = np.interp(hz, [0.0, 600.0, 1000.0, 2200.0, 4000.0, 8000.0, 12000.0], [1.0, 1.0, 1.25, 1.45, 1.42, 1.35, 1.35])
        if effective_fmax is not None and float(effective_fmax) < nyq - 100.0:
            ef = float(effective_fmax)
            hi_edge = min(nyq, ef + 500.0)
            rolloff = np.interp(hz, [0.0, ef, hi_edge, nyq], [1.0, 1.0, 0.10, 0.02])
            wt = wt * rolloff
        wt = wt / float(np.mean(wt))
        w = torch.tensor(wt, device=device, dtype=dtype).view(1, n_mels, 1)
        _MEL_FREQ_WEIGHT_CACHE[key] = w
    return w


def mel_structure_loss(mel_pred: torch.Tensor, mel_gt: torch.Tensor, mel_mask: torch.Tensor, freq_weights: torch.Tensor = None) -> torch.Tensor:
    """多尺度 2D 频谱共振峰与瞬态结构损失（a10 频带加权升级版）：
    在一阶频/时差分基础上补充频率轴二阶曲率（直接拉起元音共振峰峰谷对比度）与 2 帧瞬态斜率，并重点加权 1-12 kHz 清晰度频段。"""
    n_mels = mel_pred.shape[1]
    m_sum = mel_mask.sum().clamp(min=1)
    if freq_weights is None:
        freq_weights = get_mel_freq_weights(n_mels, mel_pred.device, mel_pred.dtype)
    w_f1 = 0.5 * (freq_weights[:, 1:, :] + freq_weights[:, :-1, :])
    w_f2 = freq_weights[:, 1:-1, :] if n_mels > 2 else freq_weights
    # 1) 频率轴一阶差分 + 二阶曲率（共振峰峰谷锐度）
    df_p = mel_pred[:, 1:, :] - mel_pred[:, :-1, :]
    df_g = mel_gt[:, 1:, :] - mel_gt[:, :-1, :]
    loss_f1 = (F.l1_loss(df_p, df_g, reduction="none") * w_f1 * mel_mask[:, None, :]).sum() / (m_sum * max(n_mels - 1, 1))
    if n_mels > 2:
        df2_p = df_p[:, 1:, :] - df_p[:, :-1, :]
        df2_g = df_g[:, 1:, :] - df_g[:, :-1, :]
        loss_f2 = (F.l1_loss(df2_p, df2_g, reduction="none") * w_f2 * mel_mask[:, None, :]).sum() / (m_sum * max(n_mels - 2, 1))
    else:
        loss_f2 = mel_pred.new_tensor(0.0)
    # 2) 时间轴 1 帧 + 2 帧差分（约束清塞音爆发与协同发音过渡）
    if mel_pred.shape[-1] > 1:
        t1_mask = mel_mask[:, 1:] & mel_mask[:, :-1]
        dt1_p = mel_pred[:, :, 1:] - mel_pred[:, :, :-1]
        dt1_g = mel_gt[:, :, 1:] - mel_gt[:, :, :-1]
        loss_t1 = (F.l1_loss(dt1_p, dt1_g, reduction="none") * freq_weights * t1_mask[:, None, :]).sum() / (t1_mask.sum().clamp(min=1) * n_mels)
    else:
        loss_t1 = mel_pred.new_tensor(0.0)
    if mel_pred.shape[-1] > 2:
        t2_mask = mel_mask[:, 2:] & mel_mask[:, :-2]
        dt2_p = mel_pred[:, :, 2:] - mel_pred[:, :, :-2]
        dt2_g = mel_gt[:, :, 2:] - mel_gt[:, :, :-2]
        loss_t2 = (F.l1_loss(dt2_p, dt2_g, reduction="none") * freq_weights * t2_mask[:, None, :]).sum() / (t2_mask.sum().clamp(min=1) * n_mels)
    else:
        loss_t2 = mel_pred.new_tensor(0.0)
    return 0.40 * loss_f1 + 0.25 * loss_f2 + 0.25 * loss_t1 + 0.10 * loss_t2


class _MelPatchSubDisc(nn.Module):
    """单尺度 2D 频谱块判别器（仅声学训练期使用，推理/ONNX 完全剥离、零参数零延迟开销）。"""

    def __init__(self, kernels, strides, channels=(16, 32, 64, 64)):
        super().__init__()
        wn = getattr(nn.utils.parametrizations, "weight_norm", None) or nn.utils.weight_norm
        chs = [1] + [int(c) for c in channels]
        assert len(chs) == len(kernels) + 1, f"channels length mismatch: {channels} vs kernels {len(kernels)}" 
        layers = []
        for idx, (k, s) in enumerate(zip(kernels, strides)):
            pad = (k[0] // 2, k[1] // 2)
            layers.append(wn(nn.Conv2d(chs[idx], chs[idx + 1], kernel_size=k, stride=s, padding=pad)))
        layers.append(wn(nn.Conv2d(chs[-1], 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))))
        self.convs = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor, valid_lens=None):
        fmap = []
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h)
            if i < len(self.convs) - 1:
                h = F.leaky_relu(h, 0.2)
            if valid_lens is not None and i < len(self.convs) - 1:
                # 输入被补零到固定桶时，把每层输出在未补零长度右侧的部分清零，恢复"隐式零补边"的语义：
                # 否则输入补零区经卷积产生的边界响应会逐层向右扩散，与不补零的前向在边界处不一致
                h = h * (torch.arange(h.shape[-1], device=h.device) < int(valid_lens[i])).to(h.dtype)
            fmap.append(h)
        return h.flatten(1, -1), fmap


class MelPatchDiscriminator(nn.Module):
    """a10 训练期双尺度 2D Mel 频谱判别器（推理零开销）：
    - 分支 1（高分辨共振峰脊判别器）：细粒度频轴卷积专门捕捉元音共振峰峰谷对比度与高频清擦音纹理；
    - 分支 2（多帧协同发音判别器）：大感受野 2D 卷积捕捉跨帧起振瞬态与音节动态起伏。
    配合 Feature Matching 在硬对齐锁定后介入，从根源打破纯 L1 回归导致的 Mel 过平滑与发闷感。"""

    def __init__(self, pad_multiple: int = 64, channels=(16, 32, 64, 64)):
        super().__init__()
        # 输入时间轴补零到的帧数倍数：形状从"每批一个"收敛到每 N 帧一桶，cudnn 选算法 / 建执行计划只按桶付一次（0 关闭）
        self.pad_multiple = max(0, int(pad_multiple))
        self.channels = tuple(int(c) for c in channels)
        self.discs = nn.ModuleList([
            _MelPatchSubDisc(
                kernels=[(5, 3), (5, 3), (3, 3), (3, 3)],
                strides=[(2, 1), (2, 1), (2, 2), (1, 1)],
                channels=self.channels,
            ),
            _MelPatchSubDisc(
                kernels=[(7, 5), (5, 5), (3, 3), (3, 3)],
                strides=[(2, 2), (2, 2), (2, 1), (1, 1)],
                channels=self.channels,
            ),
        ])

    @staticmethod
    def _time_lens(sub: _MelPatchSubDisc, t: int):
        """子判别器各卷积层输出的时间轴长度（只由核宽 / 步长 / 补零决定）。"""
        outs = []
        for conv in sub.convs:
            k, s, p = conv.kernel_size[1], conv.stride[1], conv.padding[1]
            t = (t + 2 * p - k) // s + 1
            outs.append(int(t))
        return outs

    def _slice_time(self, sub: _MelPatchSubDisc, t_in: int, t_pad: int, ro, rf, fo, ff):
        """把按 t_pad 补零算出的输出切回未补零（t_in）时的时间范围；末层展平输出按 [B, C*H, T] 还原后切片。"""
        lens, pad_lens = self._time_lens(sub, t_in), self._time_lens(sub, t_pad)
        w = pad_lens[-1]
        assert rf[-1].shape[-1] == w and ff[-1].shape[-1] == w, "BUG: MelPatchDiscriminator output length mismatch"
        ro = ro.reshape(ro.shape[0], -1, w)[:, :, : lens[-1]].flatten(1)
        fo = fo.reshape(fo.shape[0], -1, w)[:, :, : lens[-1]].flatten(1)
        rf = [f[..., :n] for f, n in zip(rf, lens)]
        ff = [f[..., :n] for f, n in zip(ff, lens)]
        return ro, rf, fo, ff

    def forward(self, mel_real: torch.Tensor, mel_fake: torch.Tensor, mel_mask: torch.Tensor = None, no_grad_real: bool = False, n_mels_valid: int = None):
        # 严格将 padding 帧与超带宽无效高频 bin（如 LJSpeech >11kHz 悬崖）在真/假 Mel 上同步清零，杜绝判别器作弊或浪费容量
        if mel_mask is not None:
            m = mel_mask[:, None, None, :].to(mel_real.dtype)
            xr = mel_real.unsqueeze(1) * m
            xf = mel_fake.unsqueeze(1) * m
        else:
            xr = mel_real.unsqueeze(1)
            xf = mel_fake.unsqueeze(1)
        if n_mels_valid is not None and n_mels_valid < mel_real.shape[1]:
            fmask = (torch.arange(mel_real.shape[1], device=mel_real.device) < int(n_mels_valid)).to(mel_real.dtype).view(1, 1, -1, 1)
            xr = xr * fmask
            xf = xf * fmask
        # 时间轴按 pad_multiple 补零到固定桶（补的是已被掩码清零的静音帧）：
        # 每层输出在原长度右侧清零（恢复隐式零补边）、算完再按各层原时间长度切回：逐元素等价于不补零的前向，
        # 但输入形状从"每批一个"收敛到每桶一个，cudnn 选算法 / 建执行计划只按桶付一次（变长输入时判别器更新步会慢一个数量级）。
        t_in = int(xr.shape[-1])
        t_pad = ((t_in + self.pad_multiple - 1) // self.pad_multiple) * self.pad_multiple if self.pad_multiple > 0 else t_in
        if t_pad > t_in:
            xr = F.pad(xr, (0, t_pad - t_in))
            xf = F.pad(xf, (0, t_pad - t_in))
        ro_l, fo_l, rf_l, ff_l = [], [], [], []
        for d in self.discs:
            vl = self._time_lens(d, t_in) if t_pad > t_in else None
            if no_grad_real:
                with torch.no_grad():
                    ro, rf = d(xr, valid_lens=vl)
            else:
                ro, rf = d(xr, valid_lens=vl)
            fo, ff = d(xf, valid_lens=vl)
            if vl is not None:
                ro, rf, fo, ff = self._slice_time(d, t_in, t_pad, ro, rf, fo, ff)
            ro_l.append(ro); fo_l.append(fo); rf_l.append(rf); ff_l.append(ff)
        return ro_l, fo_l, rf_l, ff_l


def prosody_delta_std_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, weights: torch.Tensor = None):
    """a11 韵律轨迹与动态范围损失（推理零开销）：
    L1 + 0.35 * 连续有效帧一阶差分 L1 + 0.35 * 句内标准差匹配，
    防止纯 L1 回归把四声调型与能量起伏向条件均值压平。返回 (total_loss, base_l1_detached)。"""
    pf, tf = pred.float(), target.float()
    vm = valid_mask.bool()
    mf = vm.to(torch.float32)
    mw = mf * weights.float() if weights is not None else mf
    l1 = (torch.abs(pf - tf) * mw).sum() / mw.sum().clamp(min=1.0)
    if pf.shape[1] > 1:
        pm = vm[:, 1:] & vm[:, :-1]
        pw = pm.to(torch.float32)
        if weights is not None:
            pw = pw * (0.5 * (weights[:, 1:].float() + weights[:, :-1].float()))
        dp = pf[:, 1:] - pf[:, :-1]
        dg = tf[:, 1:] - tf[:, :-1]
        l_delta = (torch.abs(dp - dg) * pw).sum() / pw.sum().clamp(min=1.0)
    else:
        l_delta = pf.new_zeros(())
    cnt = mf.sum(dim=1)
    cnt_safe = cnt.clamp(min=1.0).unsqueeze(1)
    mean_p = (pf * mf).sum(dim=1, keepdim=True) / cnt_safe
    mean_g = (tf * mf).sum(dim=1, keepdim=True) / cnt_safe
    std_p = (((pf - mean_p).square() * mf).sum(dim=1) / cnt.clamp(min=1.0) + 1e-5).sqrt()
    std_g = (((tf - mean_g).square() * mf).sum(dim=1) / cnt.clamp(min=1.0) + 1e-5).sqrt()
    has4 = (cnt >= 4.0).to(torch.float32)
    l_std = (torch.abs(std_p - std_g) * has4).sum() / has4.sum().clamp(min=1.0)
    return (l1 + 0.35 * l_delta + 0.35 * l_std).to(pred.dtype), l1.detach()


class AetherAcousticModel(nn.Module):
    def __init__(self, vocab_size: int, backbone_type: str = "chunk_attn", d_model: int = 256, n_mels: int = 100, k_left: int = 3, lookahead: int = 8, swa_window: int = 48, chunk_size: int = 4, frame_lookahead: int = 2, dropout: float = 0.1, first_lookahead: int = None, effective_fmax: float = None, init_dur_bias: float = 9.0, num_sinks: int = 2, use_xsa: bool = True):
        super().__init__()
        self.backbone_type = backbone_type
        self.d_model = d_model
        self.n_mels = n_mels
        self.lookahead = lookahead
        self.first_lookahead = lookahead if first_lookahead is None else max(1, min(int(first_lookahead), lookahead))
        self.effective_fmax = effective_fmax
        self.frame_lookahead = frame_lookahead
        self.dropout = dropout
        self.num_sinks = int(num_sinks)
        self.use_xsa = bool(use_xsa)
        self.phoneme_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.lang_emb = nn.Embedding(4, d_model)
        self.boundary_emb = nn.Embedding(5, d_model)  # 0 音素内 / 1 词内音节首 / 2 韵律词首 / 3 韵律短语首 / 4 语调短语首
        nn.init.normal_(self.boundary_emb.weight, std=0.02)

        self.frame_phase_proj = nn.Linear(FRAME_PHASE_DIM, d_model)
        nn.init.normal_(self.frame_phase_proj.weight, std=0.02)
        nn.init.zeros_(self.frame_phase_proj.bias)

        if backbone_type == "offline_transformer":
            self.backbone = OfflineBiTransformerBackbone(d_model=d_model, n_layers=4, n_heads=4, d_ff=896)
        elif backbone_type == "conv_gru":
            self.backbone = ConvUniGRUBackbone(d_model=d_model, k_left=k_left, lookahead=lookahead, n_conv=4)
        elif backbone_type == "swa":
            self.backbone = SWABackbone(d_model=d_model, k_left=k_left, lookahead=lookahead, n_layers=5, n_heads=4, window_size=swa_window)
        elif backbone_type == "chunk_attn":
            self.backbone = ChunkLookaheadBackbone(d_model=d_model, chunk_size=chunk_size, lookahead=lookahead, n_layers=5, n_heads=4, window_size=swa_window, dropout=dropout, first_lookahead=self.first_lookahead, num_sinks=self.num_sinks, use_xsa=self.use_xsa)
        elif backbone_type == "gdn":
            self.backbone = GatedDeltaNetBackbone(d_model=d_model, k_left=k_left, lookahead=lookahead, n_layers=5, n_heads=4)
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}")

        self.is_streaming = self.backbone.is_streaming
        self.aligner = AlignmentEncoder(n_mels=n_mels, d_text=d_model, d_attn=80)
        # 训练期对称非因果对齐辅助头（左/右 RF 严格对称各 1 帧）：
        # 解耦因果 frame_decoder 对对齐边界的右漂拉扯，根治英文元音坍缩至 1-2 帧与辅音吞并元音问题；export_inference_copy 自动剥离零开销
        self.align_aux_head = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model, n_mels, kernel_size=1),
        )
        self.dur_predictor = CausalPredictorHead(d_model, kernel_size=3, out_dim=1, dilations=(1, 2), dropout=dropout)
        nn.init.constant_(self.dur_predictor.proj.bias, math.log(max(1.5, float(init_dur_bias))))
        # a9: 将共享帧级前瞻层前移至 F0/UV/Energy 预测之前（零额外延迟），平滑音素边界阶跃并让韵律头共享 2 帧右前瞻！
        self.frame_pre = CentralizedLookaheadBlock(d_model, k_left=4, lookahead=frame_lookahead, mult=2, dropout=dropout)
        # 多尺度空洞因果 (d=1,2,4, k=5 -> RF=29f + 4f = 33f≈352ms) 联合预测 (f0_norm, uv_logit) 与 energy
        self.f0_uv_predictor = CausalPredictorHead(d_model, kernel_size=5, out_dim=2, dilations=(1, 2, 4), dropout=dropout)
        with torch.no_grad():
            self.f0_uv_predictor.proj.bias[0] = 0.0
            self.f0_uv_predictor.proj.bias[1] = 1.0
        self.energy_predictor = CausalPredictorHead(d_model, kernel_size=5, out_dim=1, dilations=(1, 2, 4), dropout=dropout)
        self.f0_emb = nn.Linear(1, d_model)
        self.uv_emb = nn.Linear(1, d_model)
        self.energy_emb = nn.Linear(1, d_model)
        # a9: 6 层多尺度空洞因果 ConvNeXt 帧解码器（d=1,2,4,1,2,4 -> 左侧 RF=60 帧≈640ms + 2 帧右前瞻，消除 L1 浅层糊谱）
        self.frame_decoder = nn.ModuleList(
            [CausalConvNeXtBlock(d_model, kernel_size=5, mult=2, dilation=d, dropout=dropout) for d in (1, 2, 4, 1, 2, 4)]
        )
        # 训练期中层深监督辅助头（第 3 块后监督粗谱，export_inference_copy 自动剥离，推理零参数/零开销）
        self.mel_coarse_out = nn.Linear(d_model, n_mels)
        self.mel_out = nn.Linear(d_model, n_mels)

    def embed_text(self, phoneme_ids: torch.Tensor, lang_ids: torch.Tensor, text_mask: torch.Tensor = None, boundary_ids: torch.Tensor = None):
        x_emb = self.phoneme_emb(phoneme_ids) + self.lang_emb(lang_ids)
        if boundary_ids is not None:
            x_emb = x_emb + self.boundary_emb(boundary_ids)
        else:
            x_emb = x_emb + self.boundary_emb(torch.zeros_like(phoneme_ids))
        return x_emb if text_mask is None else x_emb * text_mask[:, :, None].to(x_emb.dtype)

    def encode_text(self, phoneme_ids: torch.Tensor, lang_ids: torch.Tensor, text_mask: torch.Tensor = None, boundary_ids: torch.Tensor = None):
        return self.backbone(self.embed_text(phoneme_ids, lang_ids, text_mask, boundary_ids=boundary_ids), mask=text_mask)

    def _frame_phase_embed(self, durations: torch.Tensor, max_frames: int, dtype: torch.dtype) -> torch.Tensor:
        w = self.frame_phase_proj.weight
        p_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32
        feats = build_frame_phase_features(durations, max_frames).to(dtype=p_dtype)
        return self.frame_phase_proj(feats).to(dtype)

    def expand_frames(self, h_txt: torch.Tensor, durations: torch.Tensor, max_frames: int = None):
        h_frame, out_lens = expand_by_duration(h_txt, durations, max_frames=max_frames)
        valid = torch.arange(h_frame.shape[1], device=h_frame.device)[None, :, None] < out_lens[:, None, None]
        h_frame = h_frame + self._frame_phase_embed(durations, h_frame.shape[1], h_frame.dtype)
        return h_frame * valid.to(h_frame.dtype), out_lens

    def _condition_decoder(self, h_pre: torch.Tensor, f0_val: torch.Tensor, uv_prob: torch.Tensor, e_val: torch.Tensor, mel_mask: torch.Tensor = None, return_coarse: bool = False, decoder_fn=None):
        # 清音帧 (uv_prob -> 0) 自动屏蔽伪插值 F0，杜绝清擦音/塞擦音声母被谐波污染
        f0_voiced = (f0_val * uv_prob).unsqueeze(-1)
        h_dec = h_pre + self.f0_emb(f0_voiced) + self.uv_emb(uv_prob.unsqueeze(-1)) + self.energy_emb(e_val.unsqueeze(-1))
        if mel_mask is not None:
            h_dec = h_dec * mel_mask[:, :, None].to(h_pre.dtype)
        mel_coarse = None
        if decoder_fn is not None:
            h_dec, h_mid = decoder_fn(h_dec)
            if return_coarse and h_mid is not None and not isinstance(self.mel_coarse_out, nn.Identity):
                mel_coarse = self.mel_coarse_out(h_mid).transpose(1, 2)
        else:
            mid_idx = len(self.frame_decoder) // 2 - 1
            for idx, blk in enumerate(self.frame_decoder):
                h_dec = blk(h_dec)
                if return_coarse and idx == mid_idx and not isinstance(self.mel_coarse_out, nn.Identity):
                    mel_coarse = self.mel_coarse_out(h_dec).transpose(1, 2)
        mel_final = self.mel_out(h_dec).transpose(1, 2)
        return (mel_final, mel_coarse) if return_coarse else mel_final

    def decode_from_frames(self, h_frame: torch.Tensor):
        """从已扩展帧特征执行前瞻平滑 + F0/UV/Energy 预测 + 6 层空洞帧解码（供离线推理与 INT8 校验统一调用）。"""
        h_pre = self.frame_pre(h_frame)
        f0_uv = self.f0_uv_predictor(h_pre)
        f0_pred, uv_prob = f0_uv[..., 0], torch.sigmoid(f0_uv[..., 1])
        e_pred = self.energy_predictor(h_pre)
        mel_out = self._condition_decoder(h_pre, f0_pred, uv_prob, e_pred, mel_mask=None)
        return mel_out, f0_pred, uv_prob, e_pred

    def forward_train(self, phoneme_ids, lang_ids, text_lens, mel_gt, f0_gt, energy_gt, mel_lens, step_ratio: float = 1.0, boundary_ids: torch.Tensor = None, uv_gt: torch.Tensor = None, decoder_fn=None):
        B, T_max = phoneme_ids.shape
        F_max = mel_gt.shape[-1]
        text_mask = torch.arange(T_max, device=phoneme_ids.device)[None, :] < text_lens[:, None]
        mel_mask = torch.arange(F_max, device=phoneme_ids.device)[None, :] < mel_lens[:, None]
        if uv_gt is None:
            uv_gt = torch.ones_like(f0_gt)

        # a9: 训练期以 25% 句级概率将 #2 (boundary_id=3) 退化为 #1 (2)，提升推理期启发式韵律边界的鲁棒性
        bids_eff = boundary_ids
        if self.training and boundary_ids is not None:
            drop_u = (torch.rand(B, 1, device=boundary_ids.device) < 0.25) & (boundary_ids == 3)
            bids_eff = torch.where(drop_u, torch.full_like(boundary_ids, 2), boundary_ids)

        x_emb = self.embed_text(phoneme_ids, lang_ids, text_mask, boundary_ids=bids_eff)
        h_txt = self.backbone(x_emb, mask=text_mask)
        attn_log_prior = build_beta_binomial_log_prior(text_lens, mel_lens, T_max, F_max, scaling=1.0)
        attn_logprob, attn_soft = self.aligner(mel_gt, x_emb, text_mask, attn_log_prior=attn_log_prior, mel_mask=mel_mask)
        loss_align = forward_sum_loss(attn_logprob, text_lens, mel_lens)
        attn_logprob_norm = F.log_softmax(attn_logprob, dim=-1)
        attn_hard, dur_gt = viterbi_monotonic_alignment(attn_logprob_norm, text_lens, mel_lens)

        with torch.no_grad():
            dur1_ratio = (((dur_gt == 1) & text_mask).float().sum() / text_mask.sum().clamp(min=1))
            dur_max = (dur_gt * text_mask).max().float()

        # 延迟软硬对齐退火（0.30 -> 0.50 线性过渡至纯 STE 硬对齐）：先让 Forward-Sum 充分锁定对角线，避免早期硬路径锁死坍缩
        attn_ste = attn_hard + (attn_soft - attn_soft.detach())
        if (not self.training) or step_ratio >= 0.50:
            hard_alpha = 1.0
            attn_use = attn_ste
        elif step_ratio <= 0.30:
            hard_alpha = 0.0
            attn_use = attn_soft
        else:
            hard_alpha = (step_ratio - 0.30) / 0.20
            attn_use = (1.0 - hard_alpha) * attn_soft + hard_alpha * attn_ste

        # 解耦因果 frame_decoder 与对齐器的反传梯度：防止 60 帧左因果感受野把元音对齐边界向右拖拽进后续辅音
        attn_dec = attn_use.detach() if step_ratio >= 0.30 else (0.15 * attn_use + 0.85 * attn_use.detach())
        # 软对齐热身期温和衰减 dur_gt 相位特征，迫使解码器依赖真实音素内容对齐而非靠长段相位偷懒糊谱
        phase_w = 1.0 if (not self.training) else (0.2 + 0.8 * hard_alpha)
        h_frame = (torch.bmm(attn_dec.to(h_txt.dtype), h_txt) + phase_w * self._frame_phase_embed(dur_gt, F_max, h_txt.dtype)) * mel_mask[:, :, None].to(h_txt.dtype)
        # a9: 先过共享帧级前瞻层 frame_pre，再同时送入 F0/UV、Energy 预测头与帧解码器（消除音素边界阶跃断层）
        h_pre = self.frame_pre(h_frame) * mel_mask[:, :, None].to(h_frame.dtype)

        # 二值化损失严格对归一化 log(attn_soft) 求交叉熵（与 NeMo/FastPitch BinLoss 一致，不混入未归一化先验偏置）
        loss_bin = -(attn_hard * attn_logprob_norm * mel_mask[:, :, None]).sum() / mel_mask.sum().clamp(min=1)
        # 二值化退火推迟至 0.30->0.60 且带防坍缩动态熔断：若 dur==1 > 35%，立即关停 loss_bin 绝不强化错误硬路径
        # 熔断因子留在 GPU 上（0/1 常量张量，在 loss_bin 处相乘），避免每步 dur1_ratio.item() 触发同步；数值与逐项判定完全一致
        bin_gate = 1.0 - (dur1_ratio > 0.35).float()
        bin_weight = 0.0 if step_ratio < 0.30 else min(1.0, (step_ratio - 0.30) / 0.30)

        # 对 dur_predictor 输入做 0.1x 梯度缩放（防止早期离散 Viterbi 时长噪声冲刷文本主干）
        h_dur_in = h_txt.detach() + 0.1 * (h_txt - h_txt.detach())
        log_dur_pred = self.dur_predictor(h_dur_in)
        loss_dur = (F.l1_loss(log_dur_pred, torch.log(dur_gt.float() + 1.0), reduction="none") * text_mask).sum() / text_mask.sum().clamp(min=1)
        # 真实推理时长（exp-1 后四舍五入并 clamp 到 [1, 60]）相对 Viterbi 时长的误差，供推理路径验证与 best.pt 选模使用
        with torch.no_grad():
            dur_pred = torch.clamp(torch.round(torch.exp(log_dur_pred.float()) - 1.0), min=1, max=60)
            dur_abs = (dur_pred - dur_gt.float()).abs() * text_mask
            dur_mae = dur_abs.sum() / text_mask.sum().clamp(min=1)
            dur_rel = (dur_abs.sum(1) / (dur_gt.float() * text_mask).sum(1).clamp(min=1)).mean()
            len_ratio = ((dur_pred * text_mask).sum(1) / (dur_gt.float() * text_mask).sum(1).clamp(min=1)).mean()

        f0_uv_out = self.f0_uv_predictor(h_pre)
        f0_pred, uv_logit = f0_uv_out[..., 0], f0_uv_out[..., 1]
        uv_prob = torch.sigmoid(uv_logit)
        energy_pred = self.energy_predictor(h_pre)

        # 仅在真实浊音帧 (uv_gt > 0.5) 监督 F0，并对句末 20% 语调尾段 (1.5x) 及疑问/感叹句 (?/!, id=6/7, 1.8x) 重点加权，改善英文疑问句上扬语调
        voiced_mask = mel_mask & (uv_gt > 0.5)
        has_expr_punc = (((phoneme_ids == 6) | (phoneme_ids == 7)) & text_mask).any(dim=1)
        f_idx = torch.arange(F_max, device=mel_gt.device, dtype=torch.float32)[None, :]
        is_tail = f_idx >= (0.80 * mel_lens[:, None].float())
        f0_w = torch.ones((B, F_max), device=mel_gt.device, dtype=f0_pred.dtype)
        f0_w = torch.where(is_tail, f0_w * 1.5, f0_w)
        f0_w = torch.where(has_expr_punc[:, None], f0_w * 1.8, f0_w)
        # a11: F0 与 Energy 改用 delta_std_loss（L1 + 时域斜率 + 句内动态范围），消除回归平调与压扁重音
        loss_f0, loss_f0_l1 = prosody_delta_std_loss(f0_pred, f0_gt, voiced_mask, weights=f0_w)
        loss_uv = (F.binary_cross_entropy_with_logits(uv_logit.float(), uv_gt.float(), reduction="none") * mel_mask).sum() / mel_mask.sum().clamp(min=1)
        loss_energy, loss_energy_l1 = prosody_delta_std_loss(energy_pred, energy_gt, mel_mask)

        # 预测特征 Scheduled Sampling（0.35 -> 0.80 线性升至 65%；验证期 100% 用预测特征）
        p_sched = 1.0 if (not self.training) else (0.0 if step_ratio < 0.35 else min(0.65, (step_ratio - 0.35) / 0.45 * 0.65))
        use_pred = (not self.training) or (p_sched > 0.0 and torch.rand(1).item() < p_sched)
        f0_in = f0_pred.detach() if use_pred else f0_gt
        uv_in = uv_prob.detach() if use_pred else uv_gt.to(h_pre.dtype)
        e_in = energy_pred.detach() if use_pred else energy_gt

        mel_pred, mel_coarse = self._condition_decoder(h_pre, f0_in, uv_in, e_in, mel_mask=mel_mask, return_coarse=True, decoder_fn=decoder_fn)
        m_denom = mel_mask.sum().clamp(min=1) * self.n_mels
        freq_w = get_mel_freq_weights(self.n_mels, mel_pred.device, mel_pred.dtype, effective_fmax=self.effective_fmax)
        loss_mel = (F.l1_loss(mel_pred, mel_gt, reduction="none") * freq_w * mel_mask[:, None, :]).sum() / m_denom
        loss_coarse = (F.l1_loss(mel_coarse, mel_gt, reduction="none") * freq_w * mel_mask[:, None, :]).sum() / m_denom if mel_coarse is not None else loss_mel.new_zeros(())
        loss_struct = mel_structure_loss(mel_pred, mel_gt, mel_mask, freq_weights=freq_w)
        # 对称非因果对齐辅助 Mel 损失：仅用严格对称 k=3 卷积将音素嵌入映射至 Mel，给 aligner 提供零右偏梯度
        if not isinstance(self.align_aux_head, nn.Identity):
            h_aln_sym = torch.bmm(attn_use.to(x_emb.dtype), x_emb) * mel_mask[:, :, None].to(x_emb.dtype)
            mel_aux = self.align_aux_head(h_aln_sym.transpose(1, 2))
            loss_align_aux = (F.l1_loss(mel_aux, mel_gt, reduction="none") * freq_w * mel_mask[:, None, :]).sum() / m_denom
        else:
            loss_align_aux = loss_mel.new_zeros(())

        with torch.no_grad():
            # a10 监控：有效带宽内共振峰二阶曲率保真比 (|Δ²f|_pred / |Δ²f|_gt，越接近 1.0 越清晰不发闷)
            n_val = get_valid_mel_bins(self.n_mels, effective_fmax=self.effective_fmax)
            if n_val > 2:
                mp_v = mel_pred[:, :n_val, :]
                mg_v = mel_gt[:, :n_val, :]
                _df2_p = (mp_v[:, 2:, :] - 2.0 * mp_v[:, 1:-1, :] + mp_v[:, :-2, :]).abs() * mel_mask[:, None, :]
                _df2_g = (mg_v[:, 2:, :] - 2.0 * mg_v[:, 1:-1, :] + mg_v[:, :-2, :]).abs() * mel_mask[:, None, :]
                sharp_ratio = (_df2_p.sum() / _df2_g.sum().clamp(min=1e-6)).detach()
            else:
                sharp_ratio = mel_pred.new_tensor(1.0)

        # a10: 频带加权 Mel + 二阶曲率结构损失 (0.60) + 对称对齐辅助损失 (0.35) + 语调加权 F0/UV 监督
        total_loss = (
            loss_mel
            + 0.30 * loss_coarse
            + 0.60 * loss_struct
            + 0.35 * loss_align_aux
            + 0.50 * loss_dur
            + 0.50 * loss_f0
            + 0.35 * loss_uv  # a11.1: 补偿 prosody_delta_std_loss 放大 F0 梯度后在共享 f0_uv_predictor 主干上对清浊音分类的挤压
            + 0.25 * loss_energy
            + 0.50 * loss_align
            + 0.15 * bin_weight * loss_bin * bin_gate
        )
        bos_ratio = (dur_gt[:, 0].float() / mel_lens.float().clamp(min=1)).mean().detach()
        return {
            "loss": total_loss, "mel": loss_mel.detach(), "struct": loss_struct.detach(),
            "align_aux": loss_align_aux.detach(),
            "dur": loss_dur.detach(), "f0": loss_f0_l1, "uv": loss_uv.detach(),
            "energy": loss_energy_l1, "align": loss_align.detach(),
            "bin": loss_bin.detach(), "bos_ratio": bos_ratio,
            "dur_mae": dur_mae, "dur_rel": dur_rel, "len_ratio": len_ratio,
            "dur1_ratio": dur1_ratio, "dur_max": dur_max,
            "sharp_ratio": sharp_ratio, "mel_pred": mel_pred,
        }

    @torch.no_grad()
    def extract_gta_mel(
        self, phoneme_ids: torch.Tensor, lang_ids: torch.Tensor, text_lens: torch.Tensor,
        mel_gt: torch.Tensor, mel_lens: torch.Tensor, boundary_ids: torch.Tensor = None,
        f0_gt: torch.Tensor = None, uv_gt: torch.Tensor = None, energy_gt: torch.Tensor = None,
    ) -> torch.Tensor:
        """导出与真声波形逐帧且同基频对齐的声学预测 Mel (GTA)：
        ★ a9 关键修复：当传入 f0_gt/uv_gt/energy_gt（声码器 GTA 闭环导出）时，强制用真声基频/清浊音/能量驱动帧解码器，
        确保 mel_gta 只保留声学解码器的频谱平滑纹理分布、同时与 wav_gt/f0_gt 100% 同基频对齐，彻底杜绝 GTA 基频错配把声码器训出电音！"""
        B, T_max = phoneme_ids.shape
        F_max = mel_gt.shape[-1]
        text_mask = torch.arange(T_max, device=phoneme_ids.device)[None, :] < text_lens[:, None]
        mel_mask = torch.arange(F_max, device=phoneme_ids.device)[None, :] < mel_lens[:, None]
        x_emb = self.embed_text(phoneme_ids, lang_ids, text_mask, boundary_ids=boundary_ids)
        h_txt = self.backbone(x_emb, mask=text_mask)
        prior = build_beta_binomial_log_prior(text_lens, mel_lens, T_max, F_max, scaling=1.0)
        alp, _ = self.aligner(mel_gt, x_emb, text_mask, attn_log_prior=prior, mel_mask=mel_mask)
        attn_hard, dur_gt = viterbi_monotonic_alignment(F.log_softmax(alp, dim=-1), text_lens, mel_lens)
        h_frame = (torch.bmm(attn_hard.to(h_txt.dtype), h_txt) + self._frame_phase_embed(dur_gt, F_max, h_txt.dtype)) * mel_mask[:, :, None].to(h_txt.dtype)
        h_pre = self.frame_pre(h_frame) * mel_mask[:, :, None].to(h_frame.dtype)
        if f0_gt is not None and uv_gt is not None and energy_gt is not None:
            f0_use = f0_gt.to(h_pre.dtype)
            uv_use = uv_gt.to(h_pre.dtype)
            e_use = energy_gt.to(h_pre.dtype)
        else:
            f0_uv_out = self.f0_uv_predictor(h_pre)
            f0_use, uv_use = f0_uv_out[..., 0], torch.sigmoid(f0_uv_out[..., 1])
            e_use = self.energy_predictor(h_pre)
        return self._condition_decoder(h_pre, f0_use, uv_use, e_use, mel_mask=mel_mask)

    @staticmethod
    def clamp_durations(log_dur: torch.Tensor, speed=1.0, phoneme_ids: torch.Tensor = None) -> torch.Tensor:
        """将 log 时长转为整数帧数，并对标点停顿施加合理上限（逗号 <=22f≈235ms，句末/分号 <=34f≈363ms），
        纯标准张量算子以保证 PyTorch / ONNX 离线与流式 100% 逐位一致。"""
        raw = torch.round((torch.exp(log_dur) - 1.0) / speed)
        if phoneme_ids is not None:
            max_d = torch.full_like(raw, 60.0)
            max_d = torch.where(phoneme_ids == 4, torch.full_like(raw, 22.0), max_d)
            is_major_punc = (phoneme_ids >= 5) & (phoneme_ids <= 9)
            max_d = torch.where(is_major_punc, torch.full_like(raw, 34.0), max_d)
            return torch.clamp(torch.minimum(raw, max_d), min=1.0).to(torch.long)
        return torch.clamp(raw, min=1.0, max=60.0).to(torch.long)

    @torch.no_grad()
    def infer_offline(self, phoneme_ids: torch.Tensor, lang_ids: torch.Tensor, speed: float = 1.0, boundary_ids: torch.Tensor = None):
        h_txt = self.encode_text(phoneme_ids, lang_ids, boundary_ids=boundary_ids)
        dur = self.clamp_durations(self.dur_predictor(h_txt), speed=speed, phoneme_ids=phoneme_ids)
        h_frame, _ = self.expand_frames(h_txt, dur)
        mel_out, f0_pred, _, e_pred = self.decode_from_frames(h_frame)
        return mel_out, dur, f0_pred, e_pred

    def init_stream_state(self, batch_size: int = 1, device=None, dtype=torch.float32):
        assert self.is_streaming
        device = device or next(self.parameters()).device
        return {
            "backbone": self.backbone.init_state(batch_size, device, dtype),
            "pid_buf": torch.zeros(batch_size, 0, dtype=torch.long, device=device),
            "dur": self.dur_predictor.init_state(batch_size, device, dtype),
            "frame_pre": self.frame_pre.init_state(batch_size, device, dtype),
            "f0_uv": self.f0_uv_predictor.init_state(batch_size, device, dtype),
            "energy": self.energy_predictor.init_state(batch_size, device, dtype),
            "frame_dec": [blk.init_state(batch_size, device, dtype) for blk in self.frame_decoder],
        }

    @torch.no_grad()
    def infer_stream_step(self, phoneme_chunk: torch.Tensor, lang_chunk: torch.Tensor, state: dict, is_final: bool = False, speed: float = 1.0, boundary_chunk: torch.Tensor = None):
        if phoneme_chunk.shape[1] > 0:
            b_chunk = boundary_chunk if boundary_chunk is not None else torch.zeros_like(phoneme_chunk)
            x = self.phoneme_emb(phoneme_chunk) + self.lang_emb(lang_chunk) + self.boundary_emb(b_chunk)
            pid_buf = state.get("pid_buf")
            state["pid_buf"] = torch.cat([pid_buf, phoneme_chunk], dim=1) if pid_buf is not None else phoneme_chunk
        else:
            x = torch.zeros(phoneme_chunk.shape[0], 0, self.d_model, device=phoneme_chunk.device, dtype=self.phoneme_emb.weight.dtype)
        h_emit, state["backbone"] = self.backbone.forward_step(x, state["backbone"], is_final=is_final)
        if h_emit.shape[1] == 0:
            if not is_final:
                return torch.zeros(x.shape[0], self.n_mels, 0, device=x.device, dtype=x.dtype), state
            h_frame = torch.zeros(x.shape[0], 0, self.d_model, device=x.device, dtype=x.dtype)
        else:
            log_dur, state["dur"] = self.dur_predictor.forward_step(h_emit, state["dur"])
            n_em = h_emit.shape[1]
            pid_buf = state.get("pid_buf")
            if pid_buf is not None and pid_buf.shape[1] >= n_em:
                emit_pids = pid_buf[:, :n_em]
                state["pid_buf"] = pid_buf[:, n_em:]
            else:
                emit_pids = None
            dur = self.clamp_durations(log_dur, speed=speed, phoneme_ids=emit_pids)
            h_frame, _ = self.expand_frames(h_emit, dur)
        h_pre, state["frame_pre"] = self.frame_pre.forward_step(h_frame, state["frame_pre"], is_final=is_final)
        if h_pre.shape[1] == 0:
            return torch.zeros(x.shape[0], self.n_mels, 0, device=x.device, dtype=x.dtype), state
        f0_uv, state["f0_uv"] = self.f0_uv_predictor.forward_step(h_pre, state["f0_uv"])
        f0_pred, uv_prob = f0_uv[..., 0], torch.sigmoid(f0_uv[..., 1])
        e_pred, state["energy"] = self.energy_predictor.forward_step(h_pre, state["energy"])
        h_dec = h_pre + self.f0_emb((f0_pred * uv_prob).unsqueeze(-1)) + self.uv_emb(uv_prob.unsqueeze(-1)) + self.energy_emb(e_pred.unsqueeze(-1))
        new_fdec = []
        for blk, fst in zip(self.frame_decoder, state["frame_dec"]):
            h_dec, nfst = blk.forward_step(h_dec, fst)
            new_fdec.append(nfst)
        state["frame_dec"] = new_fdec
        return self.mel_out(h_dec).transpose(1, 2), state

    def set_decoder_dropout(self, p: float):
        """a10: 训练后程将 frame_decoder Dropout 平滑退火至 0，消除测试期 Mel 方差压缩与发闷。"""
        p = float(max(0.0, min(1.0, p)))
        for blk in self.frame_decoder:
            blk.drop.p = p

    def export_inference_copy(self) -> nn.Module:
        """克隆纯推理解耦副本并剥离仅训练期使用的 aligner / align_aux_head / 中层深监督头，确保端侧导出/INT8 体积精确无冗余。"""
        m_inf = copy.deepcopy(self).to("cpu").eval()
        m_inf.aligner = nn.Identity()
        m_inf.mel_coarse_out = nn.Identity()
        m_inf.align_aux_head = nn.Identity()
        return m_inf


def chunk_attn_flags_from_ckpt(ckpt: dict) -> tuple:
    """从声学 checkpoint 解析 (num_sinks, use_xsa)，训练器 / PyTorch 推理 / 诊断 / QAD / ONNX 导出共用唯一口径。

    XSA 是零参数的结构开关，strict 加载查不出训练↔推理不一致，因此 a11 起训练器与 QAD 保存器都把 use_xsa
    作为顶层字段显式落盘并优先读取；仅历史 checkpoint（a9/a10、早期 a11）缺失该字段时才回退推断：
    Sinks 带权重、strict 加载能兜底，始终按权重键 shape 探测；XSA 只能读 cfg["chunk_use_xsa"]，
    且 arch_tag 为 a9/a10 时强制关闭——QAD 保存的 cfg 以本模块 CFG 起底、默认带 chunk_use_xsa=True，
    绝不能据此把 a10 教师误判为开启 XSA。"""
    sd = ckpt.get("model") if isinstance(ckpt.get("model"), dict) else ckpt
    num_sinks = int(sd["backbone.layers.0.sink_k"].shape[2]) if "backbone.layers.0.sink_k" in sd else 0
    if ckpt.get("use_xsa") is not None:
        return num_sinks, bool(ckpt["use_xsa"])
    legacy = str(ckpt.get("arch_tag") or "") in ("a9", "a10")
    return num_sinks, (not legacy) and bool((ckpt.get("cfg") or {}).get("chunk_use_xsa", num_sinks > 0))


# ==============================================================================
# 5.4 24 kHz 物理锚定连续相位谐波源-滤波器因果声码器 CausalVocosLite (a11) + 3 通道相位感知 SpecDisc & 相位损失
# ==============================================================================
def _make_mel_interp_and_minphase(n_bands: int = 64, n_fft: int = 1024, sample_rate: int = 24000) -> np.ndarray:
    """构建 [n_bands, 2 * n_bins] 预融合矩阵 [phi_mag, phi_min]：
    - phi_mag: HTK Mel 均匀带线性插值矩阵（每个频点列和恒为 1.0）；
    - phi_min: 对应每条基函数的精确因果倒谱最小相位响应（+Im(rfft(causal_ceps))，已验证严格因果至 1e-15）；
    推理时单次 MatMul 即可由 64 维平滑声道带直接导出全 513 频点声道幅值包络与解析最小相位，零额外 FFT。"""
    n_bins = n_fft // 2 + 1
    fmax = 0.5 * float(sample_rate)
    m_max = 2595.0 * np.log10(1.0 + fmax / 700.0)
    freqs = np.linspace(0.0, fmax, n_bins, dtype=np.float64)
    m_f = 2595.0 * np.log10(1.0 + freqs / 700.0)
    pos = np.clip(m_f / m_max * (n_bands - 1), 0.0, n_bands - 1.0)
    lo = np.minimum(np.floor(pos).astype(np.int64), n_bands - 2)
    alpha = pos - lo
    phi_mag = np.zeros((n_bands, n_bins), dtype=np.float64)
    for k in range(n_bins):
        phi_mag[lo[k], k] += 1.0 - alpha[k]
        phi_mag[lo[k] + 1, k] += alpha[k]
    ceps = np.fft.irfft(phi_mag, n=n_fft, axis=1)
    win = np.zeros(n_fft, dtype=np.float64)
    win[0] = 1.0
    win[1 : n_fft // 2] = 2.0
    win[n_fft // 2] = 1.0
    phi_min = np.fft.rfft(ceps * win[None, :], n=n_fft, axis=1).imag
    return np.concatenate([phi_mag, phi_min], axis=1).astype(np.float32)


def _make_bap_matrix(n_fft: int = 1024, sample_rate: int = 24000) -> np.ndarray:
    """构建 5 频带非周期性 (bap: 0-1k / 1-2k / 2-4k / 4-8k / 8-12k) 三角插值矩阵 [5, n_bins]。"""
    n_bins = n_fft // 2 + 1
    fmax = 0.5 * float(sample_rate)
    edges = (0.0, 1000.0, 2000.0, 4000.0, 8000.0, fmax)
    n_bap = 5
    freqs = np.linspace(0.0, fmax, n_bins, dtype=np.float64)
    centers = np.array([0.5 * (edges[i] + edges[i + 1]) for i in range(n_bap)], dtype=np.float64)
    mat = np.zeros((n_bap, n_bins), dtype=np.float64)
    for i in range(n_bap):
        left = centers[i - 1] if i > 0 else -1.0
        mid = centers[i]
        right = centers[i + 1] if i + 1 < n_bap else float(sample_rate)
        up = np.ones(n_bins) if i == 0 else np.clip((freqs - left) / max(mid - left, 1e-8), 0.0, 1.0)
        dn = np.ones(n_bins) if i == n_bap - 1 else np.clip((right - freqs) / max(right - mid, 1e-8), 0.0, 1.0)
        mat[i] = np.minimum(up, dn)
    mat = mat / np.maximum(mat.sum(axis=0, keepdims=True), 1e-8)
    return mat.astype(np.float32)


def _make_noise_spec_bank(
    n_frames: int = 128, n_fft: int = 1024, sample_rate: int = 24000,
    rms_target: float = 0.11, fmax_hz: float = None, seed: int = 12345,
):
    """生成固定随机种子、加周期 Hann 窗、与谐波载波等 RMS (0.11) 的复频谱激励库 [n_frames, n_bins]（结构性阻断 DC/Nyquist）。"""
    rng = np.random.default_rng(seed)
    hann = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)))
    wavs = rng.standard_normal((n_frames, n_fft))
    if fmax_hz is not None:
        sp = np.fft.rfft(wavs, axis=-1)
        cut = int(round(float(fmax_hz) * n_fft / float(sample_rate))) + 1
        sp[:, 0] = 0.0
        sp[:, cut:] = 0.0
        wavs = np.fft.irfft(sp, n=n_fft, axis=-1)
    rms = np.sqrt(np.mean(wavs ** 2, axis=-1, keepdims=True) + 1e-12)
    wavs = (wavs / rms) * float(rms_target)
    spec = np.fft.rfft(wavs * hann[None, :], n=n_fft, axis=-1)
    spec[:, 0] = 0.0
    spec[:, -1] = 0.0
    return spec.real.astype(np.float32), spec.imag.astype(np.float32)


class StreamingISTFTHead(nn.Module):
    """谐波源-滤波器 + 瞬态/噪声双分支流式 iSTFT 头（a11.1 free_a11 默认版，完整兼容 legacy free_a9 与实验性 physics_a11）：
    - a11.1 free_a11（默认）：
      1) 全容量 4×513 自由复频头：谐波滤波器 (gain_h, p_h) 调制全奈奎斯特连续相位谐波载波，
         噪声/瞬态分支 (amp_n, p_n) 具备完整独立复相位控制，精准刻画塞音/塞擦音 1–3 ms 瞬态与宽带高频气声（零噪声库瑞利幅度抖动、零 noise_pos 流式状态）；
      2) 结构性将 DC (bin 0) 与 Nyquist (bin N/2) 置零，彻底阻断直流偏置漂移；
    - free_a9：完整保留旧版 a9/a10 4×513 自由复频头以 100% 逐位兼容历史权重加载与导出；
    - physics_a11：保留初版 a11 最小相位基底 + 确定性噪声库头供消融对照与历史权重兼容。"""

    def __init__(self, dim: int, n_fft: int = 1024, hop_length: int = 256, head_mode: str = "free_a11", sample_rate: int = 24000, res_hidden: int = 128, n_vt_bands: int = 64, noise_bank_size: int = 64):
        super().__init__()
        self.dim = dim
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_bins = n_fft // 2 + 1
        self.head_mode = str(head_mode)
        self.sample_rate = int(sample_rate)
        self.res_hidden = int(res_hidden)
        self.n_vt_bands = int(n_vt_bands)
        self.noise_bank_size = int(noise_bank_size)
        self.noise_stride = 13
        self.n_creak_bins = min(self.n_bins, int(round(3000.0 * n_fft / float(sample_rate))) + 4)
        self.register_buffer("window", torch.hann_window(n_fft, periodic=True))

        if self.head_mode == "physics_a11":
            self.vt_head = nn.Linear(dim, self.n_vt_bands)
            self.bap_head = nn.Linear(dim, 5)
            self.creak_head = nn.Linear(dim, 1)
            self.res_bottleneck = nn.Linear(dim, self.res_hidden)
            self.res_out = nn.Linear(self.res_hidden, self.n_bins * 3)
            self.min_phase_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.theta_static = nn.Parameter(torch.zeros(1, 1, self.n_bins, dtype=torch.float32))
            with torch.no_grad():
                nn.init.zeros_(self.vt_head.bias)
                self.bap_head.bias.copy_(torch.tensor([-3.0, -2.5, -1.5, -0.5, 0.0], dtype=torch.float32))
                self.creak_head.bias.fill_(-2.0)
                nn.init.normal_(self.res_out.weight, std=0.01)
                nn.init.zeros_(self.res_out.bias)

            phi_fused = _make_mel_interp_and_minphase(self.n_vt_bands, n_fft, sample_rate)
            bap_mat = _make_bap_matrix(n_fft, sample_rate)
            n_re, n_im = _make_noise_spec_bank(self.noise_bank_size, n_fft, sample_rate, rms_target=0.11, fmax_hz=None, seed=12345)
            c_re, c_im = _make_noise_spec_bank(self.noise_bank_size, n_fft, sample_rate, rms_target=0.11, fmax_hz=3000.0, seed=54321)
            dc_mask = torch.ones(1, 1, self.n_bins, dtype=torch.float32)
            dc_mask[..., 0] = 0.0
            dc_mask[..., -1] = 0.0
            self.register_buffer("phi_fused", torch.from_numpy(phi_fused), persistent=False)
            self.register_buffer("bap_mat", torch.from_numpy(bap_mat), persistent=False)
            # 噪声/喉音激励库为确定性随机白噪：以 FP16 存表（SNR=73.6 dB）并仅存 <3 kHz 有效频点，节省 ~0.89 MB 体积且零音质损失
            self.register_buffer("noise_re", torch.from_numpy(n_re).half(), persistent=False)
            self.register_buffer("noise_im", torch.from_numpy(n_im).half(), persistent=False)
            self.register_buffer("creak_re", torch.from_numpy(c_re[:, : self.n_creak_bins].copy()).half(), persistent=False)
            self.register_buffer("creak_im", torch.from_numpy(c_im[:, : self.n_creak_bins].copy()).half(), persistent=False)
            self.register_buffer("dc_nyq_mask", dc_mask, persistent=False)
        else:
            self.out = nn.Linear(dim, self.n_bins * 4)
            with torch.no_grad():
                self.out.bias.zero_()
                # 噪声分支幅值初值置 -2.0（温和气声底），谐波滤波器增益初值 exp(0)=1.0，Step 1 起即具备相干谐波语音
                self.out.bias[2 * self.n_bins : 3 * self.n_bins].fill_(-2.0)
            if self.head_mode == "free_a11":
                dc_mask = torch.ones(1, 1, self.n_bins, dtype=torch.float32)
                dc_mask[..., 0] = 0.0
                dc_mask[..., -1] = 0.0
                self.register_buffer("dc_nyq_mask", dc_mask, persistent=False)

    def _frames_to_time(self, x: torch.Tensor, harm_spec: torch.Tensor = None, return_aux: bool = False, uv_prob: torch.Tensor = None, noise_pos: int = 0):
        with torch.autocast(x.device.type, enabled=False):  # 幅值 / 相位头强制 FP32：bf16 输出会给重建波形引入量化底噪
            xf = x.float()
            if self.head_mode != "physics_a11":
                mag_h, p_h, mag_n, p_n = self.out(xf).chunk(4, dim=-1)
                amp_n = torch.exp(mag_n.clamp(min=-12.0, max=4.6))
                spec_re = amp_n * torch.cos(p_n)
                spec_im = amp_n * torch.sin(p_n)
                harm_mag = None
                if harm_spec is not None:
                    gain_h = torch.exp(mag_h.clamp(min=-8.0, max=4.0))
                    filt_re = gain_h * torch.cos(p_h)
                    filt_im = gain_h * torch.sin(p_h)
                    hr_f = harm_spec.real.float()
                    hi_f = harm_spec.imag.float()
                    spec_re = spec_re + (hr_f * filt_re - hi_f * filt_im)
                    spec_im = spec_im + (hr_f * filt_im + hi_f * filt_re)
                    if return_aux:
                        harm_mag = torch.sqrt(hr_f.square() + hi_f.square() + 1e-10) * gain_h
                if self.head_mode == "free_a11":
                    spec_re = spec_re * self.dc_nyq_mask
                    spec_im = spec_im * self.dc_nyq_mask
                frames = torch.fft.irfft(torch.complex(spec_re, spec_im), n=self.n_fft, dim=-1) * self.window[None, None, :]
                if return_aux:
                    aux = {"p_h": p_h, "amp_n": amp_n, "harm_mag": harm_mag}
                    if self.head_mode == "free_a11":
                        aux["dc_nyq_max"] = torch.maximum(spec_re[..., [0, -1]].abs().max(), spec_im[..., [0, -1]].abs().max())
                    return frames, aux
                return frames

            B, T, _ = xf.shape
            nb = self.n_bins
            vt = self.vt_head(xf)
            vt_proj = torch.matmul(vt, self.phi_fused)
            base_log_h = vt_proj[..., :nb].clamp(min=-10.0, max=4.0)
            base_phi_min = vt_proj[..., nb:]

            res_mh, res_ph, res_mn = self.res_out(F.gelu(self.res_bottleneck(xf))).chunk(3, dim=-1)
            mag_h = (base_log_h + 2.5 * torch.tanh(res_mh * 0.4)).clamp(min=-10.0, max=4.5)
            gain_h = torch.exp(mag_h)
            res_p_bounded = (0.5 * math.pi) * torch.tanh(res_ph)
            p_h = self.min_phase_scale.clamp(min=0.0, max=2.0) * base_phi_min + self.theta_static + res_p_bounded

            bap = 0.02 + 0.98 * torch.sigmoid(self.bap_head(xf))
            aper = torch.matmul(bap, self.bap_mat).clamp(min=0.02, max=1.0)
            uv_3d = uv_prob.float().unsqueeze(-1) if uv_prob is not None else torch.full((B, T, 1), 0.5, device=xf.device, dtype=torch.float32)
            noise_gate = 1.0 - uv_3d * (1.0 - aper)
            env_base = torch.exp(base_log_h)
            amp_n = (env_base * noise_gate * torch.exp(res_mn.clamp(min=-5.0, max=3.5))).clamp(max=100.0)

            idx = ((int(noise_pos) + torch.arange(T, device=xf.device, dtype=torch.long)) * self.noise_stride) % self.noise_bank_size
            n_re = self.noise_re.index_select(0, idx).float().unsqueeze(0)
            n_im = self.noise_im.index_select(0, idx).float().unsqueeze(0)
            spec_re = amp_n * n_re
            spec_im = amp_n * n_im

            harm_mag = None
            if harm_spec is not None:
                nc = self.n_creak_bins
                c_re = self.creak_re.index_select(0, idx).float().unsqueeze(0)
                c_im = self.creak_im.index_select(0, idx).float().unsqueeze(0)
                creak_g = 0.15 * torch.sigmoid(self.creak_head(xf)) * uv_3d
                hr_f = harm_spec.real.float()
                hi_f = harm_spec.imag.float()
                xh_re = torch.cat([hr_f[..., :nc] + creak_g * c_re, hr_f[..., nc:]], dim=-1)
                xh_im = torch.cat([hi_f[..., :nc] + creak_g * c_im, hi_f[..., nc:]], dim=-1)
                filt_re = gain_h * torch.cos(p_h)
                filt_im = gain_h * torch.sin(p_h)
                spec_re = spec_re + (xh_re * filt_re - xh_im * filt_im)
                spec_im = spec_im + (xh_re * filt_im + xh_im * filt_re)
                if return_aux:
                    harm_mag = torch.sqrt(xh_re.square() + xh_im.square() + 1e-10) * gain_h

            spec_re = spec_re * self.dc_nyq_mask
            spec_im = spec_im * self.dc_nyq_mask
            frames = torch.fft.irfft(torch.complex(spec_re, spec_im), n=self.n_fft, dim=-1) * self.window[None, None, :]
            if return_aux:
                n_mag = amp_n * torch.sqrt(n_re.square() + n_im.square() + 1e-10)
                dc_nyq_max = torch.maximum(spec_re[..., [0, -1]].abs().max(), spec_im[..., [0, -1]].abs().max())
                return frames, {"p_h": p_h, "res_p_h": res_p_bounded, "amp_n": n_mag, "harm_mag": harm_mag, "dc_nyq_max": dc_nyq_max}
            return frames

    def forward(self, x: torch.Tensor, harm_spec: torch.Tensor = None, return_aux: bool = False, uv_prob: torch.Tensor = None):
        B, n_frames, _ = x.shape
        if return_aux:
            frames, aux = self._frames_to_time(x, harm_spec=harm_spec, return_aux=True, uv_prob=uv_prob, noise_pos=0)
        else:
            frames, aux = self._frames_to_time(x, harm_spec=harm_spec, return_aux=False, uv_prob=uv_prob, noise_pos=0), None
        pad = self.n_fft - self.hop_length
        total_len = n_frames * self.hop_length + pad
        out = F.fold(
            frames.transpose(1, 2),
            output_size=(1, total_len),
            kernel_size=(1, self.n_fft),
            stride=(1, self.hop_length),
        ).reshape(B, total_len)
        w2 = (self.window ** 2).view(1, self.n_fft, 1).expand(1, self.n_fft, n_frames)
        env = F.fold(
            w2,
            output_size=(1, total_len),
            kernel_size=(1, self.n_fft),
            stride=(1, self.hop_length),
        ).reshape(1, total_len)
        left_trim = self.n_fft // 2
        wav = out[:, left_trim : left_trim + n_frames * self.hop_length] / env[:, left_trim : left_trim + n_frames * self.hop_length].clamp(min=1e-6)
        return (wav, aux) if return_aux else wav

    def init_state(self, batch_size: int, device):
        pad = self.n_fft - self.hop_length
        return {
            "ola_out": torch.zeros(batch_size, pad, device=device, dtype=torch.float32),
            "ola_env": torch.zeros(batch_size, pad, device=device, dtype=torch.float32),
            "trim_remaining": self.n_fft // 2,
            "noise_pos": 0,
        }

    @torch.no_grad()
    def forward_step(self, x_chunk: torch.Tensor, state: dict, is_final: bool = False, harm_spec: torch.Tensor = None, uv_prob: torch.Tensor = None):
        B, C, _ = x_chunk.shape
        pad = self.n_fft - self.hop_length
        left_trim = self.n_fft // 2
        noise_pos = int(state.get("noise_pos", 0))
        if C == 0 and not is_final:
            return torch.zeros(B, 0, device=x_chunk.device, dtype=torch.float32), state
        out_len = C * self.hop_length + pad
        out = torch.zeros(B, out_len, device=x_chunk.device, dtype=torch.float32)
        env = torch.zeros(B, out_len, device=x_chunk.device, dtype=torch.float32)
        out[:, :pad] = state["ola_out"]
        env[:, :pad] = state["ola_env"]
        if C > 0:
            frames = self._frames_to_time(x_chunk, harm_spec=harm_spec, uv_prob=uv_prob, noise_pos=noise_pos)
            w2 = (self.window ** 2)[None, :]
            for m in range(C):
                st = m * self.hop_length
                out[:, st : st + self.n_fft] += frames[:, m, :]
                env[:, st : st + self.n_fft] += w2
        new_noise_pos = (noise_pos + C) % self.noise_bank_size
        emit_end = C * self.hop_length
        trim_rem = state["trim_remaining"]
        if is_final:
            tail_end = emit_end + left_trim
            wav_emit = torch.zeros(B, 0, device=x_chunk.device, dtype=torch.float32) if tail_end <= trim_rem else out[:, trim_rem:tail_end] / env[:, trim_rem:tail_end].clamp(min=1e-6)
            return wav_emit, self.init_state(B, x_chunk.device)
        if emit_end <= trim_rem:
            wav_emit = torch.zeros(B, 0, device=x_chunk.device, dtype=torch.float32)
            new_trim = trim_rem - emit_end
        else:
            wav_emit = out[:, trim_rem:emit_end] / env[:, trim_rem:emit_end].clamp(min=1e-6)
            new_trim = 0
        return wav_emit, {
            "ola_out": out[:, emit_end : emit_end + pad].clone(),
            "ola_env": env[:, emit_end : emit_end + pad].clone(),
            "trim_remaining": new_trim,
            "noise_pos": new_noise_pos,
        }


class CausalHarmonicSource(nn.Module):
    """连续相位 STFT 谐波激励源（a11 闭式全奈奎斯特几何级数 + 动态声门倾斜 + 因果线性啁啾升级版，兼容 a9/a10 切比雪夫）：
    - 2 层空洞因果基频头 (k=5, d=1,2 -> 叠加 4 帧前瞻后感受野 17 帧≈181ms) 精准预测 (log_f0, uv_logit)；
    - 在 float64 下做梯形相位积分，并叠加 strictly-causal 后向斜率线性啁啾二次项 0.5*slope*t²（四声陡降 OLA 一致性 >0.99）；
    - a11.1 closed_form 模式：以 O(1) 闭式几何级数求和（零循环）自动覆盖至 0.45*sr (10.8 kHz) 的全部谐波（男低音可达 100+ 阶），
      叠加小数阶奈奎斯特平滑渐隐防跨频爆音，并由独立 tilt_head(h) 控制音高无关频域衰减 α ∈ [0.06, 0.60] Np/kHz（r = exp(-α·f0/1000)），
      搭配无抵消误差分母 (1-r)² + 4r·sin²(θ/2)，男女全音域 4–10.8 kHz 高次谐波充沛且 FP32 误差 <1e-5；
    - pitch_out 梯度严格隔离（theta/k_int/uv_prob 全在 no_grad() 中计算），杜绝 GAN 反冲基频头，同时离线↔任意切块流式 100% 数学等价。"""

    def __init__(self, dim: int = 320, n_fft: int = 1024, hop_length: int = 256, sample_rate: int = 24000, n_harmonics: int = 48, n_cond_harm: int = 8, use_chirp: bool = True, osc_mode: str = "closed_form"):
        super().__init__()
        self.dim = dim
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.n_harmonics = n_harmonics
        self.n_cond_harm = n_cond_harm
        self.use_chirp = use_chirp
        self.osc_mode = str(osc_mode)
        hid = dim // 2
        self.pitch_conv1 = CausalConv1d(dim, hid, kernel_size=5, dilation=1)
        self.pitch_norm1 = nn.LayerNorm(hid)
        self.pitch_conv2 = CausalConv1d(hid, hid, kernel_size=5, dilation=2)
        self.pitch_norm2 = nn.LayerNorm(hid)
        self.pitch_out = nn.Linear(hid, 2)
        with torch.no_grad():
            self.pitch_out.bias[0] = math.log(220.0)
            self.pitch_out.bias[1] = 1.0
        if self.osc_mode == "closed_form":
            self.tilt_head = nn.Linear(dim, 1)
            with torch.no_grad():
                nn.init.normal_(self.tilt_head.weight, std=0.01)
                nn.init.zeros_(self.tilt_head.bias)
            # a11.2 闭式谐波频域衰减物理边界 [alpha_min, alpha_span, logit_bias, r_max]
            # 持久化入 state_dict；加载缺失该键的历史 a11.1 权重时自动回退至 a11.1 边界 [0.06, 0.54, 0.6931472, 0.988]
            self.register_buffer(
                "tilt_bounds",
                torch.tensor([0.14, 0.46, 1.2809338, 0.968], dtype=torch.float32),
                persistent=True,
            )
            self._tilt_cfg = (0.14, 0.46, 1.2809338, 0.968)
        feat_dim = n_cond_harm * 2 + 2
        self.in_proj = nn.Linear(feat_dim, dim)
        nn.init.normal_(self.in_proj.weight, std=0.02); nn.init.zeros_(self.in_proj.bias)

        self.register_buffer("cond_orders", torch.arange(1, n_cond_harm + 1, dtype=torch.float64)[None, None, :], persistent=False)
        t_off = (torch.arange(n_fft, dtype=torch.float64) - n_fft // 2) / float(sample_rate)
        self.register_buffer("time_offsets", t_off[None, None, :], persistent=False)
        self.register_buffer("time_offsets_sq", (0.5 * (t_off ** 2))[None, None, :], persistent=False)
        self.register_buffer("hann_win", torch.hann_window(n_fft, periodic=True)[None, None, :], persistent=False)
        amps = 1.0 / torch.sqrt(torch.arange(1, n_harmonics + 1, dtype=torch.float32))
        # 归一化使恒定滤波器下谐波载波 RMS ≈ 0.11（与语音响度归一化同量级）
        amps = amps / (torch.sqrt(0.5 * (amps ** 2).sum()) + 1e-8) * 0.11
        self.register_buffer("harm_amps", amps, persistent=False)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if self.osc_mode == "closed_form":
            tb_key = prefix + "tilt_bounds"
            if tb_key not in state_dict and (prefix + "tilt_head.weight") in state_dict:
                # 兼容历史 a11.1 权重：自动注入 a11.1 频域衰减边界，避免按 a11.2 公式静默偏移
                state_dict = dict(state_dict)
                state_dict[tb_key] = torch.tensor([0.06, 0.54, 0.6931472, 0.988], dtype=torch.float32)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        if self.osc_mode == "closed_form" and hasattr(self, "tilt_bounds"):
            self._tilt_cfg = tuple(float(x) for x in self.tilt_bounds.detach().cpu().tolist())

    def _oscillate(self, log_f0_pred: torch.Tensor, uv_logit: torch.Tensor, out_dtype: torch.dtype, phi_init: torch.Tensor = None, prev_f0: torch.Tensor = None, raw_r: torch.Tensor = None):
        # ★ 严格梯度隔离：log_f0 / uv_logit / 相位积分 / k_nyq 整段置于 no_grad()，杜绝 GAN/Mel 梯度反冲 pitch_out
        with torch.no_grad():
            f0_in = log_f0_pred.detach().float()
            uv_prob = torch.sigmoid(uv_logit.detach().float())
            B, C = f0_in.shape
            if C == 0:
                new_phi = phi_init if phi_init is not None else torch.zeros(B, 1, device=f0_in.device, dtype=torch.float64)
                new_prev = prev_f0 if prev_f0 is not None else torch.full((B, 1), -1.0, device=f0_in.device, dtype=torch.float64)
                empty_spec = torch.zeros(B, 0, self.n_fft // 2 + 1, device=f0_in.device, dtype=torch.complex64)
                empty_in = torch.zeros(B, 0, self.dim, device=f0_in.device, dtype=out_dtype)
                return empty_in, empty_spec, new_phi, new_prev

            f0_hz = torch.exp(f0_in.clamp(min=math.log(55.0), max=math.log(620.0))).double()
            if prev_f0 is None:
                first_prev = f0_hz[:, :1]
            else:
                first_prev = torch.where(prev_f0 > 0.0, prev_f0, f0_hz[:, :1])
            f0_prev_seq = torch.cat([first_prev, f0_hz[:, :-1]], dim=1)
            dt_hop = float(self.hop_length) / float(self.sample_rate)
            # 梯形相位积分：保证帧 m (+hop/2) 与帧 m+1 (-hop/2) 在 OLA 交汇中点相位精确一致
            delta_phi = 0.5 * (f0_prev_seq + f0_hz) * dt_hop
            csum = torch.cumsum(delta_phi, dim=1)
            if phi_init is not None:
                csum = phi_init + csum
            phi = csum - torch.floor(csum)
            new_phi = phi[:, -1:]
            new_prev = f0_hz[:, -1:]

            if self.use_chirp:
                # 严格因果后向斜率线性啁啾：任意线性滑音下 Φ_{m+1}(t-Δt) ≡ Φ_m(t) 在全 1024 点重叠区精确相等！
                f0_slope = ((f0_hz - f0_prev_seq) / dt_hop).clamp(min=-4000.0, max=4000.0)
                phase_raw = phi.unsqueeze(-1) + f0_hz.unsqueeze(-1) * self.time_offsets + f0_slope.unsqueeze(-1) * self.time_offsets_sq
            else:
                phase_raw = phi.unsqueeze(-1) + f0_hz.unsqueeze(-1) * self.time_offsets
            phase_grid = phase_raw - torch.floor(phase_raw)
            theta = (2.0 * math.pi * phase_grid).to(torch.float32)
            f0_f32 = f0_hz.to(torch.float32).unsqueeze(-1)
            nyq_lim = 0.45 * float(self.sample_rate)

            if self.osc_mode == "closed_form":
                k_real = (nyq_lim / f0_f32).clamp(min=1.0)
                k_int = torch.floor(k_real)
                k_frac = k_real - k_int
                k_int_d = k_int.double()
                pg_k = k_int_d * phase_grid
                pg_k = pg_k - torch.floor(pg_k)
                pg_k1 = (k_int_d + 1.0) * phase_grid
                pg_k1 = pg_k1 - torch.floor(pg_k1)
                sin_half = torch.sin(0.5 * theta)
                one_m_cos = 2.0 * sin_half * sin_half
                cos_k = torch.cos((2.0 * math.pi * pg_k).to(torch.float32))
                cos_k1 = torch.cos((2.0 * math.pi * pg_k1).to(torch.float32))
            else:
                c1 = torch.cos(theta)
                c_prev2 = torch.ones_like(c1)
                c_prev1 = c1
                s_time = torch.zeros_like(c1)
                for h_ord in range(1, self.n_harmonics + 1):
                    c_cur = c1 if h_ord == 1 else (2.0 * c1 * c_prev1 - c_prev2)
                    if h_ord > 1:
                        c_prev2, c_prev1 = c_prev1, c_cur
                    if self.use_chirp:
                        nyq_m = ((nyq_lim - f0_f32 * float(h_ord)) / 500.0).clamp(min=0.0, max=1.0)
                    else:
                        nyq_m = (f0_f32 * float(h_ord) < nyq_lim).to(torch.float32)
                    s_time = s_time + (self.harm_amps[h_ord - 1] * nyq_m) * c_cur
                harm_spec = torch.fft.rfft(s_time * self.hann_win, n=self.n_fft, dim=-1) * uv_prob.unsqueeze(-1)

            # 轻量帧率谐波/基频/清浊音条件嵌入（供主干 ConvNeXt 感知当前基频与清浊音状态）
            angles = (2.0 * math.pi * phi.unsqueeze(-1) * self.cond_orders).to(torch.float32)
            harms = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1) * uv_prob.unsqueeze(-1)
            f0_norm = ((f0_in - 5.3) / 0.5).unsqueeze(-1)
            w = self.in_proj.weight
            p_dtype = w.dtype if isinstance(w, torch.Tensor) else torch.float32
            feats = torch.cat([harms, f0_norm, uv_prob.unsqueeze(-1)], dim=-1).to(p_dtype)

        if self.osc_mode == "closed_form":
            with torch.autocast(f0_in.device.type, enabled=False):
                # 音高无关频域衰减 α ∈ [alpha_min, alpha_min+alpha_span] Np/kHz（a11.2 默认 [0.14, 0.60], r_max=0.968；自动兼容 a11.1 权重）
                _a_min, _a_span, _a_bias, _r_max = self._tilt_cfg
                if raw_r is not None:
                    alpha = _a_min + _a_span * torch.sigmoid(raw_r.float() - _a_bias)
                else:
                    alpha = torch.full((B, C, 1), 0.24, device=f0_in.device, dtype=torch.float32)
                r = torch.exp(-alpha * (f0_f32 / 1000.0)).clamp(min=0.70, max=_r_max)
                one_m_r = 1.0 - r
                r2 = r * r
                rk = torch.pow(r, k_int)
                rk1 = rk * r
                # 无抵消误差形式：1 - 2r cos(θ) + r² = (1-r)² + 2r(1-cos θ)，r 接近 0.988 且 θ→0 时 FP32 误差仍 <1e-5
                num = r * (one_m_r - one_m_cos) - rk1 * (cos_k1 - r * cos_k)
                denom = one_m_r * one_m_r + 2.0 * r * one_m_cos
                s_raw = num / denom + k_frac * rk1 * cos_k1
                rms = torch.sqrt(0.5 * (r2 * (1.0 - rk * rk) / (1.0 - r2) + (k_frac * k_frac) * (rk1 * rk1)) + 1e-8)
                s_time = (s_raw / rms) * 0.11
                harm_spec = torch.fft.rfft(s_time * self.hann_win, n=self.n_fft, dim=-1) * uv_prob.unsqueeze(-1)

        return self.in_proj(feats).to(out_dtype), harm_spec, new_phi, new_prev

    def forward(self, h: torch.Tensor, f0_override: torch.Tensor = None, uv_override: torch.Tensor = None):
        p_hid = F.silu(self.pitch_norm1(self.pitch_conv1(h.transpose(1, 2)).transpose(1, 2)))
        p_hid = p_hid + F.silu(self.pitch_norm2(self.pitch_conv2(p_hid.transpose(1, 2)).transpose(1, 2)))
        # 基频头强制 FP32：bf16/fp16 的 log_f0 量化会导致稳态元音期间参考谐波相位漂移
        with torch.autocast(h.device.type, enabled=False):
            p_out = self.pitch_out(p_hid.float())
            raw_r = self.tilt_head(h.float()) if self.osc_mode == "closed_form" else None
        log_f0_pred, uv_logit = p_out[..., 0], p_out[..., 1]
        osc_f0 = f0_override if f0_override is not None else log_f0_pred
        osc_uv = (uv_override.float() * 10.0 - 5.0) if uv_override is not None else uv_logit
        harm_in, harm_spec, _, _ = self._oscillate(osc_f0, osc_uv, h.dtype, phi_init=None, prev_f0=None, raw_r=raw_r)
        return harm_in, harm_spec, log_f0_pred, uv_logit

    def init_state(self, batch_size: int, device, dtype):
        return {
            "conv1": self.pitch_conv1.init_state(batch_size, device, dtype),
            "conv2": self.pitch_conv2.init_state(batch_size, device, dtype),
            "phi": torch.zeros(batch_size, 1, device=device, dtype=torch.float64),
            "prev_f0": torch.full((batch_size, 1), -1.0, device=device, dtype=torch.float64),
        }

    def forward_step_with_uv(self, h_chunk: torch.Tensor, state: dict):
        B, C, D = h_chunk.shape
        if C == 0:
            empty_in = torch.zeros(B, 0, D, device=h_chunk.device, dtype=h_chunk.dtype)
            empty_spec = torch.zeros(B, 0, self.n_fft // 2 + 1, device=h_chunk.device, dtype=torch.complex64)
            empty_uv = torch.zeros(B, 0, device=h_chunk.device, dtype=torch.float32)
            return empty_in, empty_spec, empty_uv, state
        p1, nc1 = self.pitch_conv1.forward_step(h_chunk.transpose(1, 2), state["conv1"])
        p_hid = F.silu(self.pitch_norm1(p1.transpose(1, 2)))
        p2, nc2 = self.pitch_conv2.forward_step(p_hid.transpose(1, 2), state["conv2"])
        p_hid = p_hid + F.silu(self.pitch_norm2(p2.transpose(1, 2)))
        with torch.autocast(h_chunk.device.type, enabled=False):
            p_out = self.pitch_out(p_hid.float())
            raw_r = self.tilt_head(h_chunk.float()) if self.osc_mode == "closed_form" else None
        log_f0_pred, uv_logit = p_out[..., 0], p_out[..., 1]
        uv_prob = torch.sigmoid(uv_logit.detach().float())
        harm_in, harm_spec, new_phi, new_prev = self._oscillate(
            log_f0_pred, uv_logit, h_chunk.dtype, phi_init=state["phi"], prev_f0=state["prev_f0"], raw_r=raw_r,
        )
        return harm_in, harm_spec, uv_prob, {"conv1": nc1, "conv2": nc2, "phi": new_phi, "prev_f0": new_prev}

    def forward_step(self, h_chunk: torch.Tensor, state: dict):
        harm_in, harm_spec, _, new_state = self.forward_step_with_uv(h_chunk, state)
        return harm_in, harm_spec, new_state


class CausalVocosLite(nn.Module):
    def __init__(
        self, n_mels: int = 100, dim: int = 320, n_layers: int = 8, kernel_size: int = 7,
        n_fft: int = 1024, hop_length: int = 256, lookahead: int = 4, sample_rate: int = 24000,
        dilations: tuple = (1, 2, 4, 1, 2, 4, 1, 2), n_harmonics: int = 48, use_chirp: bool = True,
        osc_mode: str = "closed_form", head_mode: str = "free_a11", ffn_mult: float = None,
    ):
        super().__init__()
        self.dim = dim
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.lookahead = lookahead
        self.n_harmonics = n_harmonics
        self.use_chirp = use_chirp
        self.osc_mode = str(osc_mode)
        self.head_mode = str(head_mode)
        self.ffn_mult = float(ffn_mult) if ffn_mult is not None else (2.5 if self.head_mode == "physics_a11" else 3.0)
        # 内置 Mel 归一化统计缓存：消除 LookaheadConv1d 首尾补 0 在原始 log-mel 下造成的 +16 能量爆炸，同时保持外部 raw-mel 接口不变
        self.register_buffer("mel_mean", torch.zeros(1, n_mels, 1, dtype=torch.float32))
        self.register_buffer("mel_std", torch.ones(1, n_mels, 1, dtype=torch.float32))
        self.embed = LookaheadConv1d(n_mels, dim, k_left=kernel_size - 1, lookahead=lookahead)
        self.norm_in = nn.LayerNorm(dim)
        self.harm_source = CausalHarmonicSource(
            dim=dim, n_fft=n_fft, hop_length=hop_length, sample_rate=sample_rate,
            n_harmonics=n_harmonics, use_chirp=use_chirp, osc_mode=self.osc_mode,
        )
        dils = [dilations[i % len(dilations)] for i in range(n_layers)]
        self.blocks = nn.ModuleList([CausalConvNeXtBlock(dim, kernel_size=kernel_size, mult=self.ffn_mult, dilation=d) for d in dils])
        self.norm_out = nn.LayerNorm(dim)
        self.head = StreamingISTFTHead(dim, n_fft=n_fft, hop_length=hop_length, head_mode=self.head_mode, sample_rate=sample_rate)

    def set_mel_stats(self, mel_mean, mel_std):
        with torch.no_grad():
            m = torch.as_tensor(mel_mean, dtype=torch.float32, device=self.mel_mean.device).view(1, -1, 1)
            s = torch.as_tensor(mel_std, dtype=torch.float32, device=self.mel_std.device).view(1, -1, 1).clamp(min=1e-4)
            self.mel_mean.copy_(m)
            self.mel_std.copy_(s)

    def _norm_input(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean.to(mel.dtype)) / self.mel_std.to(mel.dtype)

    def forward_with_aux(self, mel: torch.Tensor, f0_override: torch.Tensor = None, uv_override: torch.Tensor = None, return_head_aux: bool = False, blocks_fn=None):
        x = self._norm_input(mel)
        h = self.norm_in(self.embed(x).transpose(1, 2))
        harm_in, harm_spec, log_f0_pred, uv_logit = self.harm_source(h, f0_override=f0_override, uv_override=uv_override)
        # 严格保持 pitch_out 梯度隔离：传递给物理噪声/Creak 门控的 uv_prob 已 detach
        uv_eff = uv_override.float() if uv_override is not None else torch.sigmoid(uv_logit.detach().float())
        h = h + harm_in
        if blocks_fn is not None:
            h_out = blocks_fn(h)
        else:
            for blk in self.blocks:
                h = blk(h)
            h_out = self.norm_out(h)
        if return_head_aux:
            wav, head_aux = self.head(h_out, harm_spec=harm_spec, return_aux=True, uv_prob=uv_eff)
            return wav, log_f0_pred, uv_logit, head_aux
        wav = self.head(h_out, harm_spec=harm_spec, uv_prob=uv_eff)
        return wav, log_f0_pred, uv_logit

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        return self.forward_with_aux(mel)[0]

    def init_state(self, batch_size: int = 1, device=None, dtype=torch.float32):
        device = device or next(self.parameters()).device
        return {
            "embed": self.embed.init_state(batch_size, device, dtype),
            "harm": self.harm_source.init_state(batch_size, device, dtype),
            "blocks": [b.init_state(batch_size, device, dtype) for b in self.blocks],
            "head": self.head.init_state(batch_size, device),
        }

    @torch.no_grad()
    def forward_step(self, mel_chunk: torch.Tensor, state: dict, is_final: bool = False):
        x = self._norm_input(mel_chunk) if mel_chunk.shape[-1] > 0 else mel_chunk
        h_emb, state["embed"] = self.embed.forward_step(x, state["embed"], is_final=is_final)
        if h_emb.shape[-1] > 0:
            h = self.norm_in(h_emb.transpose(1, 2))
        else:
            h = torch.zeros(mel_chunk.shape[0], 0, self.dim, device=mel_chunk.device, dtype=mel_chunk.dtype)
        harm_in, harm_spec, uv_prob, state["harm"] = self.harm_source.forward_step_with_uv(h, state["harm"])
        h = h + harm_in
        new_blks = []
        for blk, bst in zip(self.blocks, state["blocks"]):
            h, nb = blk.forward_step(h, bst)
            new_blks.append(nb)
        state["blocks"] = new_blks
        h_out = self.norm_out(h) if h.shape[1] > 0 else h
        wav, state["head"] = self.head.forward_step(h_out, state["head"], is_final=is_final, harm_spec=harm_spec, uv_prob=uv_prob)
        return wav, state


def _apply_wn(module: nn.Module) -> nn.Module:
    wn = getattr(nn.utils.parametrizations, "weight_norm", None) or nn.utils.weight_norm
    return wn(module)


class PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            _apply_wn(nn.Conv2d(1, 32, (5, 1), (3, 1), (2, 0))),
            _apply_wn(nn.Conv2d(32, 64, (5, 1), (3, 1), (2, 0))),
            _apply_wn(nn.Conv2d(64, 128, (5, 1), (3, 1), (2, 0))),
            _apply_wn(nn.Conv2d(128, 256, (5, 1), (3, 1), (2, 0))),
            _apply_wn(nn.Conv2d(256, 1, (3, 1), 1, (1, 0))),
        ])

    def forward(self, x: torch.Tensor):
        B, T = x.shape
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - T % self.period), mode="reflect")
        x = x.view(B, 1, -1, self.period)
        fmap = []
        for i, conv in enumerate(self.convs):
            x = conv(x)
            if i < len(self.convs) - 1:
                x = F.leaky_relu(x, 0.1)
            fmap.append(x)
        return x.flatten(1, -1), fmap


class SpecDisc(nn.Module):
    """3 通道复数相位差分感知多分辨率频谱判别器（a9 MRD）：
    - 保留 Vocos 32ch 高效结构与 97-bin 频率感受野，同时把纯幅度 1 通道升级为
      [mag^0.3, mag^0.3·Re(Δₜu), mag^0.3·Im(Δₜu)] 3 通道（对全局起始相位不变，直接捕捉跨帧相位断层与 93.75 Hz 调制）；
    - 使用 sqrt(re² + im² + 1e-8) 替代复数 .abs()，零输入下反向梯度 100% 有限无 NaN。"""

    def __init__(self, n_fft: int, hop: int):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("win", torch.hann_window(n_fft))
        self.convs = nn.ModuleList([
            _apply_wn(nn.Conv2d(3, 32, (3, 9), (1, 1), (1, 4))),
            _apply_wn(nn.Conv2d(32, 32, (3, 9), (1, 2), (1, 4))),
            _apply_wn(nn.Conv2d(32, 32, (3, 9), (1, 2), (1, 4))),
            _apply_wn(nn.Conv2d(32, 32, (3, 9), (1, 2), (1, 4))),
            _apply_wn(nn.Conv2d(32, 32, (3, 3), (1, 1), (1, 1))),
            _apply_wn(nn.Conv2d(32, 1, (3, 3), (1, 1), (1, 1))),
        ])

    def forward(self, x: torch.Tensor):
        with torch.autocast(x.device.type, enabled=False):
            z = torch.stft(x.float(), self.n_fft, self.hop, self.n_fft, self.win, return_complex=True)
            mag = torch.sqrt(z.real.square() + z.imag.square() + 1e-8)
            u = z / mag
            dt = u[:, :, 1:] * u[:, :, :-1].conj()
            m_pow = mag[:, :, 1:].pow(0.3)
            h = torch.stack([m_pow, m_pow * dt.real, m_pow * dt.imag], dim=1).transpose(2, 3)
        h = h.to(x.dtype)
        fmap = []
        for i, conv in enumerate(self.convs):
            h = conv(h)
            if i < len(self.convs) - 1:
                h = F.leaky_relu(h, 0.1)
            fmap.append(h)
        return h.flatten(1, -1), fmap


class LiteVocoderDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList([
            PeriodDisc(2), PeriodDisc(3), PeriodDisc(5), PeriodDisc(7), PeriodDisc(11),
            SpecDisc(512, 128), SpecDisc(1024, 256), SpecDisc(2048, 512),
        ])

    def forward(self, y_real: torch.Tensor, y_fake: torch.Tensor, no_grad_real: bool = False):
        ro_l, fo_l, rf_l, ff_l = [], [], [], []
        for d in self.discs:
            if no_grad_real:
                with torch.no_grad():
                    ro, rf = d(y_real)
            else:
                ro, rf = d(y_real)
            fo, ff = d(y_fake)
            ro_l.append(ro); fo_l.append(fo); rf_l.append(rf); ff_l.append(ff)
        return ro_l, fo_l, rf_l, ff_l


_MR_STFT_WIN_CACHE = {}


def multi_res_stft_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    with torch.autocast(y_pred.device.type, enabled=False):
        yp, yt = y_pred.float(), y_true.float()
        loss = yp.new_zeros(())
        for n_fft, hop in [(512, 128), (1024, 256), (2048, 512)]:
            key = (n_fft, yp.device)
            win = _MR_STFT_WIN_CACHE.get(key)
            if win is None:
                win = torch.hann_window(n_fft, device=yp.device)
                _MR_STFT_WIN_CACHE[key] = win
            zp = torch.stft(yp, n_fft, hop, n_fft, win, return_complex=True)
            zt = torch.stft(yt, n_fft, hop, n_fft, win, return_complex=True)
            sp = torch.sqrt(zp.real.square() + zp.imag.square() + 1e-10)
            st = torch.sqrt(zt.real.square() + zt.imag.square() + 1e-10)
            loss = loss + torch.norm(st - sp, p="fro") / (torch.norm(st, p="fro") + 1e-6) + F.l1_loss(torch.log(sp), torch.log(st))
        return loss / 3.0


def multi_res_phase_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """多分辨率幅度加权瞬时频率 (Δₜφ) 与群延迟 (Δ_fφ) 相位一致性损失（a9，无 atan2 奇点、全 FP32 数值稳定）：
    直接监督跨帧相位连续旋转与谐波群延迟对齐，对全局起始相位平移不变，从损失函数层面彻底消除 93.75 Hz 电音与 OLA 相位塌陷。"""
    with torch.autocast(y_pred.device.type, enabled=False):
        yp, yt = y_pred.float(), y_true.float()
        total = yp.new_zeros(())
        for n_fft, hop in [(512, 128), (1024, 256), (2048, 512)]:
            key = (n_fft, yp.device)
            win = _MR_STFT_WIN_CACHE.get(key)
            if win is None:
                win = torch.hann_window(n_fft, device=yp.device)
                _MR_STFT_WIN_CACHE[key] = win
            zp = torch.stft(yp, n_fft, hop, n_fft, win, return_complex=True)
            zt = torch.stft(yt, n_fft, hop, n_fft, win, return_complex=True)
            mp = torch.sqrt(zp.real.square() + zp.imag.square() + 1e-10)
            mt = torch.sqrt(zt.real.square() + zt.imag.square() + 1e-10)
            up = zp / mp
            ut = zt / mt
            # 1) 瞬时频率（相邻帧单位复相量差 Δₜφ）：1 - cos(Δₜφ_pred - Δₜφ_true)
            dt_p = up[:, :, 1:] * up[:, :, :-1].conj()
            dt_t = ut[:, :, 1:] * ut[:, :, :-1].conj()
            wt = torch.sqrt(mt[:, :, 1:] * mt[:, :, :-1]).clamp(max=10.0)
            loss_if = ((1.0 - (dt_p.real * dt_t.real + dt_p.imag * dt_t.imag)) * wt).sum() / (wt.sum() + 1e-6)
            # 2) 群延迟（相邻频点单位复相量差 Δ_fφ）：约束声门脉冲时间对齐
            df_p = up[:, 1:, :] * up[:, :-1, :].conj()
            df_t = ut[:, 1:, :] * ut[:, :-1, :].conj()
            wf = torch.sqrt(mt[:, 1:, :] * mt[:, :-1, :]).clamp(max=10.0)
            loss_gd = ((1.0 - (df_p.real * df_t.real + df_p.imag * df_t.imag)) * wf).sum() / (wf.sum() + 1e-6)
            total = total + 0.65 * loss_if + 0.35 * loss_gd
        return total / 3.0


def vocoder_head_reg_loss(head_aux: dict, uv_gt: torch.Tensor, n_fft: int = 1024, sample_rate: int = 24000):
    """a10 声码器双分支头训练期物理正则（全 FP32、静音零 NaN，推理零开销）：
    1) loss_ph_smooth：在连续浊音帧上约束声道谐波滤波相位 p_h 慢变（防止 a9 中 |Δt p_h|=0.76 rad 破坏载波相位连贯性）；
    2) loss_noise_prior：在浊音帧的 0-1.5 kHz 核心基频/F1/F2 频段，抑制低相干噪声分支反超谐波分支（留出 25% 自然气声裕量，
       绝不限制清辅音 uv=0 及 >1.5 kHz 高频气声/清擦音）。"""
    p_h = head_aux["p_h"].float()
    amp_n = head_aux["amp_n"].float()
    harm_mag = head_aux["harm_mag"]
    with torch.autocast(p_h.device.type, enabled=False):
        uv_f = uv_gt.float()
        if harm_mag is None:
            z = p_h.new_zeros(())
            return z, z
        hm = harm_mag.detach().float()
        # 1) 声道滤波相位时域平滑（幅值加权 1 - cos(Δt p_h)）
        if p_h.shape[1] > 1:
            v_pair = ((uv_f[:, 1:] > 0.5) & (uv_f[:, :-1] > 0.5)).float().unsqueeze(-1)
            w_bin = torch.sqrt(hm[:, 1:, :] * hm[:, :-1, :] + 1e-10).clamp(max=5.0) * v_pair
            dp = p_h[:, 1:, :] - p_h[:, :-1, :]
            loss_ph_smooth = ((1.0 - torch.cos(dp)) * w_bin).sum() / (w_bin.sum() + 1e-6)
        else:
            loss_ph_smooth = p_h.new_zeros(())

        # 1b) a11 残差相位温和锚定：引导 res_p_h 贴近解析最小相位基底，防止多余相位自由度产生电音
        v_m = (uv_f > 0.5).float().unsqueeze(-1)
        res_p_h = head_aux.get("res_p_h")
        if res_p_h is not None:
            loss_res_p = (res_p_h.float().square() * v_m).sum() / (v_m.sum().clamp(min=1.0) * max(res_p_h.shape[-1], 1))
            loss_ph_smooth = loss_ph_smooth + 0.08 * loss_res_p

        # 2) 浊音 0-1.5 kHz 噪声入侵抑制（仅在 amp_n > 0.25 * harm_mag 时触发温和惩罚）
        low_bins = min(amp_n.shape[-1], max(2, int(round(1500.0 * n_fft / float(sample_rate)))))
        amp_n_lo = amp_n[:, :, 1:low_bins]
        harm_lo = hm[:, :, 1:low_bins]
        excess = F.relu(amp_n_lo - 0.25 * harm_lo)
        scale = harm_lo.mean().clamp(min=0.05)
        loss_noise_prior = (excess * v_m).sum() / (v_m.sum().clamp(min=1.0) * max(low_bins - 1, 1) * scale)
        return loss_ph_smooth, loss_noise_prior


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def soft_limit_wav(wav, knee: float = 0.92, ceil: float = 0.99):
    """a11.2 软限幅：|x| <= knee 保持线性恒等，超过 knee 以 tanh 平滑压至 ceil，消除偶发峰值硬削波。"""
    w = np.asarray(wav, dtype=np.float32)
    a = np.abs(w)
    over = a > knee
    if np.any(over):
        span = ceil - knee
        w = w.copy()
        w[over] = np.sign(w[over]) * (knee + span * np.tanh((a[over] - knee) / span))
    return np.clip(w, -1.0, 1.0)

def _make_adamw(params, **kwargs):
    """CUDA 上默认启用 fused=True（单 kernel 合并更新，数学完全等价）；不支持的环境自动回退标准 AdamW。"""
    if torch.cuda.is_available() and "fused" not in kwargs:
        try:
            return torch.optim.AdamW(params, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, **kwargs)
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
    global _EN_G2P, _EN_G2P_INIT_TRIED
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
    _saved = (_EN_G2P, _EN_G2P_INIT_TRIED)
    try:
        _EN_G2P, _EN_G2P_INIT_TRIED = None, True
        ids_fb, _, _ = FRONTEND.text_to_ids("Hello world")
        assert sum(1 for x in ids_fb if x not in (FRONTEND.bos_id, FRONTEND.eos_id)) >= 8, ids_fb
    finally:
        _EN_G2P, _EN_G2P_INIT_TRIED = _saved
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

def run_chunkwise_numerical_and_grad_tests():
    """验证保留的门控 DeltaNet (E4) 在强遗忘条件下的前向等价性与反向梯度有限性。"""
    torch.manual_seed(0)
    B, T, H, D = 2, 75, 4, 16
    q = F.normalize(torch.randn(B, T, H, D), dim=-1).detach().requires_grad_(True)
    kd = F.normalize(torch.randn(B, T, H, D), dim=-1).detach().requires_grad_(True)
    vd = torch.randn(B, T, H, D, requires_grad=True)
    beta = torch.rand(B, T, H).clamp(0.05, 0.95).detach().requires_grad_(True)
    log_a = (-torch.empty(B, T, H).uniform_(5.0, 30.0)).detach().requires_grad_(True)
    Sd0 = torch.randn(B, H, D, D, requires_grad=True)
    yo_chk, Sd_chk = gated_delta_rule_chunkwise(q, kd, vd, beta, log_a, Sd0)
    assert torch.isfinite(yo_chk).all() and torch.isfinite(Sd_chk).all()
    (yo_chk.pow(2).mean() + Sd_chk.pow(2).mean()).backward()
    for name, t in (("q", q), ("k", kd), ("v", vd), ("beta", beta), ("log_alpha", log_a), ("S0", Sd0)):
        assert torch.isfinite(t.grad).all(), f"GDN non-finite grad on {name}"
    with torch.no_grad():
        yo_rec, Sd_rec = gated_delta_rule_recurrent(q, kd, vd, beta, log_a, Sd0.clone())
        assert (yo_chk.detach() - yo_rec).abs().max().item() < 1e-5
        assert (Sd_chk.detach() - Sd_rec).abs().max().item() < 1e-5
    print(f"  [PASS] {'GDN Log-Space Chunk Scan':26s} | T={T} (>2×{SCAN_CHUNK}) | 强遗忘前向等价 & 反向全有限")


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

            # 2) GDN：外层 autocast 下分块扫描仍须与 fp32 逐步递推一致
            B, T, H, K = 2, 75, 4, 16
            q = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
            k = F.normalize(torch.randn(B, T, H, K, device=dev), dim=-1)
            v = torch.randn(B, T, H, K, device=dev)
            beta = torch.rand(B, T, H, device=dev).clamp(0.05, 0.95)
            log_a = -torch.empty(B, T, H, device=dev).uniform_(5.0, 30.0)
            S0 = torch.randn(B, H, K, K, device=dev)
            y_ref, S_ref = gated_delta_rule_recurrent(q, k, v, beta, log_a, S0.clone())
            with _ac():
                y_amp, S_amp = gated_delta_rule_chunkwise(q, k, v, beta, log_a, S0.clone())
            gdn_y, gdn_s = (y_amp - y_ref).abs().max().item(), (S_amp - S_ref).abs().max().item()
            assert gdn_y < 1e-5 and gdn_s < 1e-5, f"GDN chunk scan drift under autocast: y={gdn_y:.2e} S={gdn_s:.2e}"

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
        print(f"  [PASS] {'Autocast Precision':26s} | dtype={amp_name} | Aligner Δ={al_diff:.1e} | GDN Δ={gdn_y:.1e} | log_f0 on {amp_name}={on_amp_grid:.1%} | E3 par/seq rel={e3_rel:.3f}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32_mm
        torch.backends.cudnn.allow_tf32 = tf32_cudnn


def run_architecture_and_streaming_tests():
    print("=" * 72)
    print("前端音系 & 主力 E3 长流式局部 RoPE & 零前瞻膨胀 & 谐波源因果声码器 & autocast 精度硬门禁")
    print("=" * 72)
    run_frontend_phonology_tests()
    run_chunkwise_numerical_and_grad_tests()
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
                # a10: 训练后程 (0.60 -> 0.85) 平滑退火 frame_decoder Dropout 至 0，保留主干泛化同时消除 Mel 过平滑发闷
                if CFG["dropout_acoustic"] > 0.0:
                    dec_drop = CFG["dropout_acoustic"] * (1.0 - min(1.0, max(0.0, (cur_ratio - 0.60) / 0.25)))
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
                        # 判别器输入已按固定帧桶补零（形状有限）：仅在判别器 D/G 两段内开启 cudnn 自动选算法，每桶只付一次搜索；
                        # 外层 try/finally 保证第 1 步异常时也必恢复全局设置，避免泄漏到后续变长生成器卷积。
                        _cudnn_bench_prev = torch.backends.cudnn.benchmark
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
