#!/usr/bin/env python3
"""
AetherTTS Phase 1 (a11) — 纯模型与前端基础设施定义库（import 零副作用）。

由 scripts/sync_phase1_script.py 从 notebooks/AetherTTS_Colab_Phase1_Experiment.ipynb
的 Cell 3 与 Cell 5 确定性生成（请勿手改本文件，修改 Notebook 后运行 sync_phase1_script.py 即可同步）。
"""
import json
import math
import os
import random
import shutil
import signal
import sys
import tarfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

ENV_MODE = os.environ.get("AETHER_ENV_MODE", "local")
IS_COLAB = (ENV_MODE == "colab")
IS_LOCAL = (ENV_MODE == "local")
IS_KAGGLE = (ENV_MODE == "kaggle")
STORAGE_ROOT = Path(os.environ.get("AETHER_ROOT", "./aethertts_exp")).expanduser().resolve()
LOCAL_WORK = STORAGE_ROOT
DRIVE_ROOT = STORAGE_ROOT
_VOC_LA_DEFAULT = int(os.environ.get("AETHER_VOCODER_LOOKAHEAD", "4"))
_DATASET_DEFAULT = os.environ.get("AETHER_DATASET", "bznsyp")
_IS_EN_DEFAULT = (_DATASET_DEFAULT == "ljspeech")
_LA_DEFAULT = int(os.environ.get("AETHER_LOOKAHEAD", "12" if _IS_EN_DEFAULT else "8"))
_LA_FIRST_DEFAULT = int(os.environ.get("AETHER_FIRST_LOOKAHEAD", str(min(6, _LA_DEFAULT)) if _LA_DEFAULT >= 10 else str(_LA_DEFAULT)))
CFG = {
    "seed": 42,
    "sample_rate": 24000,
    "n_fft": 1024,
    "hop_length": 256,
    "win_length": 1024,
    "n_mels": 100,
    "min_audio_sec": 0.35,
    "max_audio_sec": 12.0,
    "d_model": 256,
    "k_left": 3,
    "swa_window": int(os.environ.get("AETHER_SWA_WINDOW", "72" if _IS_EN_DEFAULT else "48")),
    "chunk_attn_size": int(os.environ.get("AETHER_CHUNK_SIZE", "4")),
    "stream_text_chunk": int(os.environ.get("AETHER_CHUNK_SIZE", "4")),
    "text_lookahead": _LA_DEFAULT,
    "text_first_lookahead": _LA_FIRST_DEFAULT,
    "chunk_num_sinks": int(os.environ.get("AETHER_NUM_SINKS", "2")),
    "chunk_use_xsa": os.environ.get("AETHER_USE_XSA", "1") != "0",
    "effective_fmax": float(os.environ.get("AETHER_EFFECTIVE_FMAX", "10500.0" if _IS_EN_DEFAULT else "12000.0")),
    "stream_mel_first_chunk": max(6, _VOC_LA_DEFAULT + 3),
    "stream_mel_chunk": 16,
    "dropout_acoustic": float(os.environ.get("AETHER_DROPOUT", "0.1")),
    "vocoder_dim": int(os.environ.get("AETHER_VOCODER_DIM", "320")),
    "vocoder_ffn_mult": float(os.environ.get("AETHER_VOCODER_FFN_MULT", "3.0")),
    "vocoder_n_harmonics": int(os.environ.get("AETHER_VOCODER_HARMONICS", "48")),
    "vocoder_chirp": True,
    "vocoder_osc_mode": os.environ.get("AETHER_VOCODER_OSC", "closed_form"),
    "vocoder_head_mode": os.environ.get("AETHER_VOCODER_HEAD", "free_a11"),
    "vocoder_rms_weight": float(os.environ.get("AETHER_VOCODER_RMS_W", "0.2")),
    "vocoder_gta_prob": float(os.environ.get("AETHER_GTA_PROB", "0.25")),
    "vocoder_gta_start_ratio": float(os.environ.get("AETHER_GTA_START_RATIO", "0.75")),
    "frame_lookahead": int(os.environ.get("AETHER_FRAME_LOOKAHEAD", "2")),
    "vocoder_lookahead": _VOC_LA_DEFAULT,
    "profile": os.environ.get("AETHER_PROFILE", "standard_phase1"),
    "dataset_source": _DATASET_DEFAULT,
}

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
if __name__ == "__main__":  # FRONTEND_DEMO_PRINT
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
