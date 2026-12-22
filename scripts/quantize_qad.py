#!/usr/bin/env python3
"""
AetherTTS 两阶段 INT8 W8A32 量化感知蒸馏脚本（Quantization-Aware Distillation, QAD）。

借鉴 KittenTTS 2 Pico/Nano 的两阶段 QAD 策略，在 PyTorch 中通过与 ONNX `DequantizeLinear`
100% 数学等价的对称逐输出通道 INT8 STE 伪量化（scripts/w8a32_quant.py），将冻结的 FP32 教师
无损蒸馏到 W8A32 学生权重中：

  Stage 1（声学模型 QAD）：
    冻结 FP32 教师 (AetherAcousticModel) -> 同步蒸馏文本编码隐状态 h_txt、对数时长 log_dur、
    帧前瞻隐状态 h_pre、F0 / UV / Energy 以及频带加权 Mel + 二阶曲率结构损失；
    产出可直接加载/导出的精确 W8A32 烘焙权重 `acoustic_qad_w8a32.pt`。

  Stage 2（因果声码器 QAD）：
    冻结 FP32 教师 (CausalVocosLite) -> 在真实缓存 Mel 与 Stage 1 QAD 声学预测 Mel 混合分布上，
    蒸馏波形 L1 + 多分辨率幅度 STFT + 多分辨率瞬时频率/群延迟相位 + 基频/清浊音头 + 复频头；
    产出精确 W8A32 烘焙权重 `vocoder_qad_w8a32.pt`。

  Stage 3（自动导出 W8A32 ONNX，可选 --no-export-onnx 关闭）：
    直接调用 scripts/export_onnx.py 导出离线 + 三段流式 W8A32 ONNX，并在 ONNX Runtime 上
    验证 `PyTorch QAD <-> ONNX W8A32` 数值一致性与声码器 SNR。

用法示例:
    # 1) 自动发现 ./aethertts_exp 最新权重与特征缓存，两阶段 QAD 后直接导出 W8A32 ONNX
    python scripts/quantize_qad.py --root ./aethertts_exp --profile full_quality --out-dir ./onnx_export

    # 2) 纯文本驱动两阶段 QAD（无需音频特征缓存，自动用教师声学模型生成校准 Mel）
    python scripts/quantize_qad.py --acoustic-ckpt ./best.pt --vocoder-ckpt ./final.pt \\
        --text-file ./sentences.txt --out-dir ./onnx_export

    # 3) 无权重环境端到端冒烟测试（随机权重 QAD 几步 + 导出 W8A32 ONNX + 校验）
    python scripts/quantize_qad.py --dummy --ac-steps 4 --voc-steps 4 --out-dir /tmp/aether_qad_smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import aethertts_lib as lib
from scripts.export_onnx import (
    _resolve_export_language,
    find_acoustic_ckpt,
    find_vocoder_ckpt,
    load_acoustic_model,
    load_vocoder_model,
)
from scripts.w8a32_quant import (
    W8A32_MIN_NUMEL,
    W8A32_SCHEME,
    apply_w8a32_fake_quant_,
    snapshot_w8a32_state_dict,
)

# 内置中文 / 英文分语种校准语料（无缓存/文本文件时兜底）
BUILTIN_CALIB_TEXTS_ZH = [
    "你好，请问今天北京的天气怎么样？",
    "好的，没问题，我马上帮你处理。",
    "北京银行的行长明天上午九点来开会。",
    "展览馆门口有一点儿花儿，非常漂亮。",
    "不要忘记带儿童耳机，路上小心一点儿。",
    "这个东西很便宜，音乐让人很快乐。",
    "请把明天下午三点半的日程改成四点十五分。",
    "今天最高气温二十八度，最低十六度，微风。",
    "收到，已经为你打开客厅空调并调到二十六度。",
    "请问从这里到上海虹桥火车站大概需要多长时间？",
    "二零二六年第一季度营收同比增长百分之十五点六。",
    "他一个人走了很远的路，一直走到天黑才停下来。",
    "买把好雨伞，别等下大雨了再着急出门。",
    "重要的话要重复三遍，千万不要把重量算错了。",
    "我刚收到一封邮件，主题是关于下周项目发布计划。",
    "现在北京时间晚上八点整，祝你度过愉快的一天！",
    "大通道才能支撑物流腾飞，效率提升非常明显。",
    "会，不就是把一千改成四百嘛，很快就能搞定。",
    "后来我们有人送来涮羊肉和灌肠，它才吃起来。",
    "目前系统运行状态正常，CPU 占用率低于百分之十。",
    "请帮我导航到最近的充电站，优先走高速路段。",
    "好的，已将提醒添加到你的待办事项列表中。",
    "今天的空气质量为优，非常适合户外慢跑和散步。",
    "我想我也不会了，不过我们可以一起查一下资料。",
]

BUILTIN_CALIB_TEXTS_EN = [
    "Hello, welcome to AetherTTS streaming voice assistant.",
    "Good morning, how is the weather in Seattle today?",
    "The meeting moved to three thirty PM on March fourteenth.",
    "Please check the battery level and switch to low power mode.",
    "Can you play some relaxing jazz music in the living room?",
    "Turn off the bedroom lights and set an alarm for seven AM.",
    "Internationalization and pronunciation of heterogeneous systems require careful acoustic streaming.",
    "In 2026, quarterly throughput increased by 18.5 percent across distributed clusters.",
    "She walked quietly along the river before returning home for dinner.",
    "Clear articulation and natural prosody make long technical explanations effortless to follow.",
    "Please configure the high-performance audio pipeline and verify latency under two threads.",
    "Unfortunately, the train to Chicago was delayed due to unexpected weather conditions.",
]

BUILTIN_CALIB_TEXTS = BUILTIN_CALIB_TEXTS_ZH + BUILTIN_CALIB_TEXTS_EN


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_VERSION_RE = re.compile(r"v(\d+)")


def _cache_version(meta: dict, manifest_path: Path) -> int:
    """缓存版本号（v5 -> 5）；优先取清单自带的 cache_version，其次从文件名/目录名解析，解析失败为 -1。"""
    m = (
        _VERSION_RE.fullmatch(str((meta or {}).get("cache_version") or ""))
        or _VERSION_RE.search(manifest_path.name)
        or _VERSION_RE.search(manifest_path.parent.name)
    )
    return int(m.group(1)) if m else -1


def _feat_paths_from_manifest(manifest_path: Path, root: Path, dataset: str) -> Tuple[int, List[Path]]:
    """把清单解析为实际存在的 `.pt` 路径；返回 (缓存版本号, 路径列表)，无法解析时列表为空。

    feat_path 失效（如 Colab 云盘副本仍指向旧工作目录）时，按文件名重定位到分片池目录
    <dataset>_v<N>_pool（与 diagnose_phase1.resolve_feat_path 同约定）。
    """
    try:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return -1, []
    entries = [e for e in list(meta.get("train", [])) + list(meta.get("val", [])) if isinstance(e, dict) and e.get("feat_path")]
    ver = _cache_version(meta, manifest_path)

    shard_dirs = [manifest_path.parent]
    for name in (manifest_path.parent.name, manifest_path.name):
        shard_dirs.append(manifest_path.parent.parent / f"{name.split('_max')[0]}_pool")
    if ver >= 0:
        shard_dirs.append(root / "cache" / f"{dataset}_v{ver}_pool")
    if (root / "cache").exists():
        shard_dirs.extend(sorted((root / "cache").glob(f"{dataset}_v*_pool"), reverse=True))

    pts: List[Path] = []
    for e in entries:
        p = Path(e["feat_path"])
        cands = [p] if p.is_absolute() else [manifest_path.parent / p]
        pts.append(next((c for c in cands + [d / p.name for d in shard_dirs] if c.is_file()), None))
    n_missing = pts.count(None)
    if n_missing == len(pts):
        return ver, []
    if n_missing:
        print(f"[Warn] 清单 {manifest_path} 有 {n_missing}/{len(pts)} 条特征分片缺失，已跳过")
    return ver, [p for p in pts if p is not None]


def _discover_cache_files(root: Path, dataset: str, explicit_cache: str = "") -> List[Path]:
    """自动发现 Phase 1 特征缓存（优先 <root>/cache 清单与高版本 v5，其次 v4 / <root>/datasets），返回 `.pt` 列表。

    兼容 aethertts_phase1.py 的全部清单落盘位置（与 diagnose_phase1.find_manifest 同约定）：
      - 本地模式  : <root>/cache/<dataset>_v<N>_max<h>h/manifest.json（分片在 <root>/cache/<dataset>_v<N>_pool/）
      - Colab 模式: <root>/datasets/<dataset>_v<N>_max<h>h_manifest.json（云盘副本，feat_path 可能已失效）
      - 旧式/手传 : 目录下 metadata.json / manifest.json，或直接给出 *.pt 分片目录、清单文件路径
    train 条目排在 val 之前：下游按 cache_files[:max_samples] 截取，验证集仅在训练条目不足时才会参与校准。
    """
    manifest_cands: List[Path] = []
    dir_cands: List[Path] = []
    if explicit_cache:
        p = Path(explicit_cache).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"指定的特征缓存目录不存在: {p}")
        if p.is_file():
            manifest_cands.append(p)
        else:
            dir_cands.append(p)
            manifest_cands.extend(q for q in (p / "metadata.json", p / "manifest.json") if q.is_file())
    else:
        for base in (root / "cache", root / "datasets"):
            if base.exists():
                manifest_cands.extend(q for q in base.glob(f"{dataset}_v*_max*/manifest.json") if q.is_file())
                manifest_cands.extend(q for q in base.glob(f"{dataset}_v*_max*_manifest.json") if q.is_file())
        cache_root = root / "cache"
        if cache_root.exists():
            # 裸分片池回退：无清单时按目录名匹配 <root>/cache 下的分片目录（v5 优先）
            for pat in (
                f"{dataset}_v5_pool",
                f"{dataset}_v5*",
                f"*{dataset}*v5*",
                f"{dataset}_v4*",
                f"*{dataset}*",
                "*",
            ):
                dir_cands.extend(d for d in sorted(cache_root.glob(pat), reverse=True) if d.is_dir())
        ds_root = root / "datasets"
        if ds_root.exists():
            # 旧式：datasets/ 下任意 cache 目录（带清单则按清单，否则按裸 *.pt 分片）
            for pat in (
                f"*{dataset}*/cache*v5*",
                f"*{dataset}*/features*v5*",
                "**/cache*v5*",
                f"*{dataset}*/cache*v4*",
                f"*{dataset}*/cache*",
                "**/cache*",
            ):
                dir_cands.extend(d for d in sorted(ds_root.glob(pat), reverse=True) if d.is_dir())
        for d in dir_cands:
            manifest_cands.extend(q for q in (d / "metadata.json", d / "manifest.json") if q.is_file())

    # 1) 清单优先：按 (缓存版本, 修改时间) 降序，取第一个能解析出分片的清单（稳定排序保留同版本下的列出顺序）
    ranked = []
    for mp in dict.fromkeys(manifest_cands):
        ver, pts = _feat_paths_from_manifest(mp, root, dataset)
        if pts:
            ranked.append((ver, mp.stat().st_mtime, pts))
    if ranked:
        ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return ranked[0][2]

    # 2) 回退：目录内无清单时按裸 *.pt 分片
    for d in dict.fromkeys(dir_cands):
        pts = sorted([p for p in d.glob("*.pt") if p.name not in ("stats.pt", "metadata.pt")])
        if pts:
            return pts
    return []


def _load_text_samples(
    vocab: List[str],
    cache_files: List[Path],
    text_file: str = "",
    max_samples: int = 2000,
    language: str = "bilingual",
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """准备声学 QAD 所需的 (phoneme_ids, lang_ids, boundary_ids) 样本列表。"""
    samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    if cache_files:
        picked = cache_files[:max_samples]
        for fp in picked:
            try:
                d = torch.load(fp, map_location="cpu", weights_only=False)
                pids = d["phoneme_ids"].long()
                lids = d["lang_ids"].long()
                bids = d["boundary_ids"].long() if "boundary_ids" in d else torch.zeros_like(pids)
                if pids.numel() >= 3:
                    samples.append((pids, lids, bids))
            except Exception:
                continue

    texts: List[str] = []
    if text_file:
        tf = Path(text_file).expanduser().resolve()
        if not tf.exists():
            raise FileNotFoundError(f"指定的文本语料文件不存在: {tf}")
        texts.extend([ln.strip() for ln in tf.read_text(encoding="utf-8").splitlines() if ln.strip()])
    if not samples and not texts:
        if language == "en":
            texts = list(BUILTIN_CALIB_TEXTS_EN)
        elif language == "zh":
            texts = list(BUILTIN_CALIB_TEXTS_ZH)
        else:
            texts = list(BUILTIN_CALIB_TEXTS)

    if texts:
        # 优先使用零依赖静态词典前端（若存在），否则回退 aethertts_lib 内置前端
        lex_dir = REPO_ROOT / "lexicon"
        has_zh_lex = (lex_dir / "zh_chars.tsv").exists() and (lex_dir / "zh_words.tsv").exists()
        has_en_lex = (lex_dir / "en_words.tsv").exists()
        if has_zh_lex or (language == "en" and has_en_lex):
            from scripts.lexicon_frontend import LexiconPhonemeFrontend

            fe = LexiconPhonemeFrontend(lexicon_dir=lex_dir, vocab=vocab)
        else:
            fe = lib.BilingualPhonemeFrontend(vocab=vocab)
        for txt in texts[:max_samples]:
            pids, lids, bids = fe.text_to_ids(txt)
            if len(pids) >= 3:
                samples.append(
                    (
                        torch.tensor(pids, dtype=torch.long),
                        torch.tensor(lids, dtype=torch.long),
                        torch.tensor(bids, dtype=torch.long),
                    )
                )
    return samples


def _collate_text_batch(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], device: torch.device):
    B = len(batch)
    T_max = max(int(x[0].shape[0]) for x in batch)
    pids = torch.zeros(B, T_max, dtype=torch.long)
    lids = torch.zeros(B, T_max, dtype=torch.long)
    bids = torch.zeros(B, T_max, dtype=torch.long)
    t_lens = torch.zeros(B, dtype=torch.long)
    for i, (p, l, b) in enumerate(batch):
        t = int(p.shape[0])
        pids[i, :t] = p
        lids[i, :t] = l
        bids[i, :t] = b
        t_lens[i] = t
    return pids.to(device), lids.to(device), bids.to(device), t_lens.to(device)


# ==============================================================================
# Stage 1: 声学模型 W8A32 量化感知蒸馏 (Acoustic QAD)
# ==============================================================================
@torch.no_grad()
def _teacher_acoustic_targets(
    teacher: lib.AetherAcousticModel,
    pids: torch.Tensor,
    lids: torch.Tensor,
    bids: torch.Tensor,
    t_lens: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    _, T_max = pids.shape
    text_mask = torch.arange(T_max, device=pids.device)[None, :] < t_lens[:, None]
    h_txt = teacher.encode_text(pids, lids, text_mask, boundary_ids=bids)
    log_dur = teacher.dur_predictor(h_txt)
    dur_int = torch.clamp(torch.round(torch.exp(log_dur.float()) - 1.0), min=1, max=60).long()
    dur_int = dur_int * text_mask.long()
    h_frame, mel_lens = teacher.expand_frames(h_txt, dur_int)
    F_max = int(h_frame.shape[1])
    mel_mask = torch.arange(F_max, device=pids.device)[None, :] < mel_lens[:, None]
    h_pre = teacher.frame_pre(h_frame) * mel_mask[:, :, None].to(h_frame.dtype)
    f0_uv = teacher.f0_uv_predictor(h_pre)
    f0, uv_logit = f0_uv[..., 0], f0_uv[..., 1]
    uv_prob = torch.sigmoid(uv_logit)
    energy = teacher.energy_predictor(h_pre)
    mel = teacher._condition_decoder(h_pre, f0, uv_prob, energy, mel_mask=mel_mask)
    return {
        "text_mask": text_mask,
        "mel_mask": mel_mask,
        "mel_lens": mel_lens,
        "h_txt": h_txt,
        "log_dur": log_dur,
        "dur_int": dur_int,
        "h_pre": h_pre,
        "f0": f0,
        "uv_logit": uv_logit,
        "uv_prob": uv_prob,
        "energy": energy,
        "mel": mel,
    }


def _student_acoustic_forward(
    student: lib.AetherAcousticModel,
    pids: torch.Tensor,
    lids: torch.Tensor,
    bids: torch.Tensor,
    tgt: Dict[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    text_mask = tgt["text_mask"]
    mel_mask = tgt["mel_mask"]
    F_max = int(tgt["mel"].shape[-1])
    h_txt = student.encode_text(pids, lids, text_mask, boundary_ids=bids)
    log_dur = student.dur_predictor(h_txt)
    # 帧级蒸馏使用教师整数时长锁定逐帧对齐（避免离散舍入阻断梯度）
    h_frame, _ = student.expand_frames(h_txt, tgt["dur_int"], max_frames=F_max)
    h_pre = student.frame_pre(h_frame) * mel_mask[:, :, None].to(h_frame.dtype)
    f0_uv = student.f0_uv_predictor(h_pre)
    f0, uv_logit = f0_uv[..., 0], f0_uv[..., 1]
    uv_prob = torch.sigmoid(uv_logit)
    energy = student.energy_predictor(h_pre)
    mel = student._condition_decoder(h_pre, f0, uv_prob, energy, mel_mask=mel_mask)
    return {
        "h_txt": h_txt,
        "log_dur": log_dur,
        "h_pre": h_pre,
        "f0": f0,
        "uv_logit": uv_logit,
        "energy": energy,
        "mel": mel,
    }


@torch.no_grad()
def eval_acoustic_qad(
    teacher: lib.AetherAcousticModel,
    student: lib.AetherAcousticModel,
    val_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Dict[str, float]:
    teacher.eval()
    student.eval()
    total_tok, exact_tok = 0, 0
    mel_l1_sum, mel_cnt = 0.0, 0.0
    f0_l1_sum, f0_cnt = 0.0, 0.0
    bs = 8
    for i in range(0, len(val_samples), bs):
        pids, lids, bids, t_lens = _collate_text_batch(val_samples[i : i + bs], device)
        tgt = _teacher_acoustic_targets(teacher, pids, lids, bids, t_lens)
        stu = _student_acoustic_forward(student, pids, lids, bids, tgt)

        tmask = tgt["text_mask"]
        mmask = tgt["mel_mask"]
        dur_s = torch.clamp(torch.round(torch.exp(stu["log_dur"].float()) - 1.0), min=1, max=60).long()
        exact_tok += int(((dur_s == tgt["dur_int"]) & tmask).sum().item())
        total_tok += int(tmask.sum().item())

        mel_diff = (stu["mel"] - tgt["mel"]).abs() * mmask[:, None, :]
        mel_l1_sum += float(mel_diff.sum().item())
        mel_cnt += float(mmask.sum().item() * tgt["mel"].shape[1])

        vmask = mmask & (tgt["uv_prob"] > 0.5)
        f0_l1_sum += float(((stu["f0"] - tgt["f0"]).abs() * vmask).sum().item())
        f0_cnt += float(vmask.sum().item())

    return {
        "dur_exact_pct": 100.0 * exact_tok / max(total_tok, 1),
        "mel_mae": mel_l1_sum / max(mel_cnt, 1.0),
        "f0_mae": f0_l1_sum / max(f0_cnt, 1.0),
    }


def _disable_dropout_(model: nn.Module):
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0


def run_acoustic_qad(
    teacher: lib.AetherAcousticModel,
    samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    min_numel: int = W8A32_MIN_NUMEL,
    protect_head: bool = False,
    log_every: int = 50,
) -> Tuple[lib.AetherAcousticModel, Dict[str, object]]:
    teacher = teacher.to(device).eval()
    _disable_dropout_(teacher)
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).to(device)
    _disable_dropout_(student)
    for p in student.parameters():
        p.requires_grad_(True)
    q_info = apply_w8a32_fake_quant_(student, min_numel=min_numel, protect_head=protect_head)

    n_val = max(1, min(32, len(samples) // 10 if len(samples) >= 20 else len(samples)))
    val_samples = samples[:n_val]
    train_samples = samples[n_val:] if len(samples) > n_val else samples

    before = eval_acoustic_qad(teacher, student, val_samples, device)
    print(
        f"[QAD Stage 1 | Acoustic] modules={q_info['n_quantized_modules']} "
        f"({q_info['coverage_pct']:.1f}% params) | PTQ baseline: "
        f"dur_exact={before['dur_exact_pct']:.2f}%, mel_MAE={before['mel_mae']:.5f}, f0_MAE={before['f0_mae']:.5f}"
    )

    best_mel_mae = before["mel_mae"]
    best_sd = snapshot_w8a32_state_dict(student)

    if steps > 0:
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
        warmup = max(1, min(50, steps // 10))

        def _lr_lambda(s: int) -> float:
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = float(s - warmup) / float(max(1, steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
        freq_w = lib.get_mel_freq_weights(teacher.n_mels, device=device, dtype=torch.float32)

        t0 = time.perf_counter()
        eff_bs = min(batch_size, len(train_samples))
        for step in range(1, steps + 1):
            batch = random.sample(train_samples, eff_bs) if len(train_samples) >= eff_bs else random.choices(train_samples, k=eff_bs)
            pids, lids, bids, t_lens = _collate_text_batch(batch, device)

            tgt = _teacher_acoustic_targets(teacher, pids, lids, bids, t_lens)
            stu = _student_acoustic_forward(student, pids, lids, bids, tgt)

            tmask = tgt["text_mask"]
            mmask = tgt["mel_mask"]
            vmask = mmask & (tgt["uv_prob"] > 0.5)
            t_denom = tmask.sum().clamp(min=1)
            m_denom = mmask.sum().clamp(min=1)
            mel_denom = m_denom * teacher.n_mels

            loss_mel = (F.l1_loss(stu["mel"], tgt["mel"], reduction="none") * freq_w * mmask[:, None, :]).sum() / mel_denom
            loss_struct = lib.mel_structure_loss(stu["mel"], tgt["mel"], mmask, freq_weights=freq_w)
            loss_dur = (
                (F.l1_loss(stu["log_dur"], tgt["log_dur"], reduction="none") * tmask).sum() / t_denom
                + (F.mse_loss(stu["log_dur"], tgt["log_dur"], reduction="none") * tmask).sum() / t_denom
            )
            loss_h_txt = (F.l1_loss(stu["h_txt"], tgt["h_txt"], reduction="none") * tmask[:, :, None]).sum() / (
                t_denom * teacher.d_model
            )
            loss_h_pre = (F.l1_loss(stu["h_pre"], tgt["h_pre"], reduction="none") * mmask[:, :, None]).sum() / (
                m_denom * teacher.d_model
            )
            loss_f0 = (F.l1_loss(stu["f0"], tgt["f0"], reduction="none") * vmask).sum() / vmask.sum().clamp(min=1)
            loss_uv = (F.l1_loss(stu["uv_logit"], tgt["uv_logit"], reduction="none") * mmask).sum() / m_denom
            loss_e = (F.l1_loss(stu["energy"], tgt["energy"], reduction="none") * mmask).sum() / m_denom

            loss = (
                1.0 * loss_mel
                + 0.5 * loss_struct
                + 2.0 * loss_dur
                + 0.5 * loss_h_txt
                + 0.5 * loss_h_pre
                + 0.5 * loss_f0
                + 0.25 * loss_uv
                + 0.25 * loss_e
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % max(1, log_every) == 0 or step == steps:
                cur = eval_acoustic_qad(teacher, student, val_samples, device)
                if cur["mel_mae"] <= best_mel_mae:
                    best_mel_mae = cur["mel_mae"]
                    best_sd = snapshot_w8a32_state_dict(student)
                print(
                    f"  [Ac-QAD {step:4d}/{steps}] loss={loss.item():.5f} | "
                    f"val dur_exact={cur['dur_exact_pct']:.2f}%, mel_MAE={cur['mel_mae']:.5f}, "
                    f"f0_MAE={cur['f0_mae']:.5f} | lr={sched.get_last_lr()[0]:.2e} | {time.perf_counter()-t0:.1f}s"
                )

    # 重建干净烘焙版学生模型用于下游 Stage 2 与保存
    baked_student = copy.deepcopy(teacher).cpu()
    baked_student.load_state_dict(best_sd, strict=True)
    baked_student.eval()
    after = eval_acoustic_qad(teacher, baked_student.to(device), val_samples, device)
    baked_student = baked_student.cpu()
    print(
        f"[QAD Stage 1 | Done] dur_exact: {before['dur_exact_pct']:.2f}% -> {after['dur_exact_pct']:.2f}% | "
        f"mel_MAE: {before['mel_mae']:.5f} -> {after['mel_mae']:.5f} | "
        f"f0_MAE: {before['f0_mae']:.5f} -> {after['f0_mae']:.5f}"
    )
    return baked_student, {
        "steps": steps,
        "quant_info": {k: v for k, v in q_info.items() if k != "quantized_names"},
        "before": before,
        "after": after,
    }


# ==============================================================================
# Stage 2: 因果声码器 W8A32 量化感知蒸馏 (Vocoder QAD)
# ==============================================================================
def _build_vocoder_mel_bank(
    cache_files: List[Path],
    acoustic_for_mel: Optional[lib.AetherAcousticModel],
    text_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    mel_mean: np.ndarray,
    mel_std: np.ndarray,
    seg_frames: int,
    n_mels: int,
    device: torch.device,
    max_cache_mels: int = 1000,
    max_synth_mels: int = 64,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """收集真声缓存 Mel 与声学合成 Mel 池（CPU float32，按需随机切片 seg_frames）。"""
    real_mels: List[torch.Tensor] = []
    if cache_files:
        for fp in cache_files[:max_cache_mels]:
            try:
                d = torch.load(fp, map_location="cpu", weights_only=False)
                m = d["mel"].float()
                if m.ndim == 2 and m.shape[0] == n_mels and m.shape[1] >= 8:
                    real_mels.append(m)
            except Exception:
                continue

    synth_mels: List[torch.Tensor] = []
    if acoustic_for_mel is not None and text_samples:
        mm = torch.tensor(mel_mean, dtype=torch.float32, device=device).view(1, n_mels, 1)
        ms = torch.tensor(mel_std, dtype=torch.float32, device=device).view(1, n_mels, 1)
        ac_dev = acoustic_for_mel.to(device).eval()
        with torch.no_grad():
            for pids, lids, bids in text_samples[:max_synth_mels]:
                mel_norm, _, _, _ = ac_dev.infer_offline(
                    pids.unsqueeze(0).to(device),
                    lids.unsqueeze(0).to(device),
                    speed=1.0,
                    boundary_ids=bids.unsqueeze(0).to(device),
                )
                mel_raw = (mel_norm * ms + mm).squeeze(0).cpu()
                if mel_raw.shape[-1] >= 8:
                    synth_mels.append(mel_raw)
        acoustic_for_mel.cpu()

    if not real_mels and not synth_mels:
        # 极端回退（仅 --dummy --no-acoustic 场景）：生成符合物理统计的平滑测试谱
        rng = np.random.default_rng(42)
        mm = mel_mean.reshape(n_mels, 1)
        ms = mel_std.reshape(n_mels, 1)
        for _ in range(16):
            raw = rng.standard_normal((n_mels, seg_frames + 16)).astype(np.float32) * ms * 0.7 + mm
            synth_mels.append(torch.from_numpy(raw))

    return real_mels, synth_mels


def _sample_mel_batch(
    real_mels: List[torch.Tensor],
    synth_mels: List[torch.Tensor],
    batch_size: int,
    seg_frames: int,
    ac_mel_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    segs = []
    for _ in range(batch_size):
        use_synth = (not real_mels) or (bool(synth_mels) and random.random() < ac_mel_ratio)
        pool = synth_mels if use_synth else real_mels
        m = random.choice(pool)
        n_f = int(m.shape[-1])
        if n_f <= seg_frames:
            seg = F.pad(m, (0, seg_frames - n_f), mode="replicate")
        else:
            st = random.randint(0, n_f - seg_frames)
            seg = m[:, st : st + seg_frames]
        segs.append(seg)
    return torch.stack(segs, dim=0).to(device)


@torch.no_grad()
def eval_vocoder_qad(
    teacher: lib.CausalVocosLite,
    student: lib.CausalVocosLite,
    val_mels: List[torch.Tensor],
    device: torch.device,
) -> Dict[str, float]:
    teacher.eval()
    student.eval()
    sig_p, err_p = 0.0, 0.0
    stft_sum, f0_sum, cnt = 0.0, 0.0, 0
    for m in val_mels:
        mel_b = m.unsqueeze(0).to(device)
        wav_t, lf0_t, _ = teacher.forward_with_aux(mel_b)
        wav_s, lf0_s, _ = student.forward_with_aux(mel_b)
        sig_p += float((wav_t.float() ** 2).mean().item())
        err_p += float(((wav_t.float() - wav_s.float()) ** 2).mean().item())
        stft_sum += float(lib.multi_res_stft_loss(wav_s.float(), wav_t.float()).item())
        f0_sum += float(F.l1_loss(lf0_s.float(), lf0_t.float()).item())
        cnt += 1
    snr_db = 10.0 * math.log10(max(sig_p, 1e-12) / max(err_p, 1e-12))
    return {
        "snr_db": snr_db,
        "stft_loss": stft_sum / max(cnt, 1),
        "f0_mae": f0_sum / max(cnt, 1),
    }


def run_vocoder_qad(
    teacher: lib.CausalVocosLite,
    real_mels: List[torch.Tensor],
    synth_mels: List[torch.Tensor],
    steps: int,
    batch_size: int,
    seg_frames: int,
    lr: float,
    ac_mel_ratio: float,
    device: torch.device,
    min_numel: int = W8A32_MIN_NUMEL,
    protect_head: bool = False,
    log_every: int = 50,
) -> Tuple[lib.CausalVocosLite, Dict[str, object]]:
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).to(device)
    for p in student.parameters():
        p.requires_grad_(True)
    q_info = apply_w8a32_fake_quant_(student, min_numel=min_numel, protect_head=protect_head)

    all_for_val = (real_mels[:12] if real_mels else []) + (synth_mels[:6] if synth_mels else [])
    val_mels = [m[:, : min(m.shape[-1], max(seg_frames, 96))] for m in all_for_val[:12]]
    train_real = real_mels[12:] if len(real_mels) > 16 else real_mels

    before = eval_vocoder_qad(teacher, student, val_mels, device)
    print(
        f"[QAD Stage 2 | Vocoder]  modules={q_info['n_quantized_modules']} "
        f"({q_info['coverage_pct']:.1f}% params) | PTQ baseline: "
        f"SNR={before['snr_db']:.2f} dB, STFT={before['stft_loss']:.5f}, f0_MAE={before['f0_mae']:.5f}"
    )

    best_snr = before["snr_db"]
    best_sd = snapshot_w8a32_state_dict(student)

    if steps > 0:
        opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
        warmup = max(1, min(50, steps // 10))

        def _lr_lambda(s: int) -> float:
            if s < warmup:
                return float(s + 1) / float(warmup)
            prog = float(s - warmup) / float(max(1, steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            mel_b = _sample_mel_batch(train_real, synth_mels, batch_size, seg_frames, ac_mel_ratio, device)
            with torch.no_grad():
                wav_t, lf0_t, uvl_t, aux_t = teacher.forward_with_aux(mel_b, return_head_aux=True)
                # f0_override 与 log_f0_pred 同单位（自然对数 log-F0，_oscillate 内部再 exp 成 Hz）
                f0_ov = lf0_t.float()
                uv_ov = (torch.sigmoid(uvl_t.float()) > 0.5).float()

            # 75% 步锁教师载波相位直追逐采样波形，25% 步走学生自预测 F0/UV 端到端闭环
            use_teacher_carrier = (step % 4) != 0
            wav_s, lf0_s, uvl_s, aux_s = student.forward_with_aux(
                mel_b,
                f0_override=(f0_ov if use_teacher_carrier else None),
                uv_override=(uv_ov if use_teacher_carrier else None),
                return_head_aux=True,
            )

            loss_wav = F.l1_loss(wav_s.float(), wav_t.float())
            loss_stft = lib.multi_res_stft_loss(wav_s.float(), wav_t.float())
            loss_phase = lib.multi_res_phase_loss(wav_s.float(), wav_t.float())
            loss_f0 = F.l1_loss(lf0_s.float(), lf0_t.float())
            loss_uv = F.l1_loss(uvl_s.float(), uvl_t.float())

            loss_amp_n = F.l1_loss(
                torch.log(aux_s["amp_n"].float().clamp(min=1e-5)),
                torch.log(aux_t["amp_n"].float().clamp(min=1e-5)),
            )
            loss_ph = (1.0 - torch.cos(aux_s["p_h"].float() - aux_t["p_h"].float())).mean()
            loss_head = loss_amp_n + loss_ph

            loss = (
                2.0 * loss_wav
                + 1.0 * loss_stft
                + 2.0 * loss_phase
                + 1.0 * loss_f0
                + 0.5 * loss_uv
                + 0.5 * loss_head
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

            if step % max(1, log_every) == 0 or step == steps:
                cur = eval_vocoder_qad(teacher, student, val_mels, device)
                if cur["snr_db"] >= best_snr:
                    best_snr = cur["snr_db"]
                    best_sd = snapshot_w8a32_state_dict(student)
                print(
                    f"  [Voc-QAD {step:4d}/{steps}] loss={loss.item():.5f} | "
                    f"val SNR={cur['snr_db']:.2f} dB, STFT={cur['stft_loss']:.5f}, "
                    f"f0_MAE={cur['f0_mae']:.5f} | lr={sched.get_last_lr()[0]:.2e} | {time.perf_counter()-t0:.1f}s"
                )

    baked_student = copy.deepcopy(teacher).cpu()
    baked_student.load_state_dict(best_sd, strict=True)
    baked_student.eval()
    after = eval_vocoder_qad(teacher, baked_student.to(device), val_mels, device)
    baked_student = baked_student.cpu()
    print(
        f"[QAD Stage 2 | Done] SNR: {before['snr_db']:.2f} dB -> {after['snr_db']:.2f} dB | "
        f"STFT: {before['stft_loss']:.5f} -> {after['stft_loss']:.5f} | "
        f"f0_MAE: {before['f0_mae']:.5f} -> {after['f0_mae']:.5f}"
    )
    return baked_student, {
        "steps": steps,
        "quant_info": {k: v for k, v in q_info.items() if k != "quantized_names"},
        "before": before,
        "after": after,
    }


def _save_qad_acoustic_ckpt(
    baked_student: lib.AetherAcousticModel,
    orig_ckpt: Optional[dict],
    cfg: dict,
    stats: dict,
    vocab: List[str],
    qad_meta: dict,
    out_path: Path,
):
    """保存与 AetherTTS 所有推理/导出脚本 100% 兼容的 W8A32 QAD 声学 checkpoint。"""
    sd = baked_student.state_dict()
    # 保留原 checkpoint 的训练期辅助键（aligner / mel_coarse_out），确保 strict=True 加载无损兼容
    if isinstance(orig_ckpt, dict) and isinstance(orig_ckpt.get("model"), dict):
        for k, v in orig_ckpt["model"].items():
            if k not in sd:
                sd[k] = v.cpu() if torch.is_tensor(v) else v

    # a11 结构开关按 baked student 的真实配置落盘：XSA 零参数、strict 加载查不出不一致，必须显式写顶层字段；
    # 同时改写 cfg 里以 lib.CFG 起底带入的默认值，避免 a10 教师被下游误判为开启 XSA
    n_sinks = int(getattr(baked_student, "num_sinks", 0) or 0)
    use_xsa = bool(getattr(baked_student, "use_xsa", False))
    cfg = dict(cfg)
    cfg["chunk_num_sinks"], cfg["chunk_use_xsa"] = n_sinks, use_xsa

    payload = {
        "model": sd,
        "cfg": cfg,
        "stats": stats,
        "vocab": list(vocab),
        "backbone_type": baked_student.backbone_type,
        "lookahead": int(getattr(baked_student.backbone, "lookahead", 8)),
        "num_sinks": n_sinks,
        "use_xsa": use_xsa,
        "arch_tag": (orig_ckpt.get("arch_tag") if isinstance(orig_ckpt, dict) else None)
        or ("a11" if (n_sinks > 0 or use_xsa) else "a10"),
        "step": (orig_ckpt.get("step") if isinstance(orig_ckpt, dict) else 0) or 0,
        "inference_only": not any(k.startswith("aligner.") for k in sd),
        "quantization": {
            "scheme": W8A32_SCHEME,
            "qad": True,
            "weight_type": "int8_sym_per_channel",
            "activation_type": "fp32",
            **qad_meta,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[Save] 声学 W8A32 QAD 权重已保存: {out_path}")


def _save_qad_vocoder_ckpt(
    baked_student: lib.CausalVocosLite,
    orig_voc_path: Optional[Path],
    arch_tag: str,
    qad_meta: dict,
    out_path: Path,
):
    payload = {
        "voc": baked_student.state_dict(),
        "arch_tag": arch_tag,
        "source_ckpt": str(orig_voc_path) if orig_voc_path else "dummy",
        "quantization": {
            "scheme": W8A32_SCHEME,
            "qad": True,
            "weight_type": "int8_sym_per_channel",
            "activation_type": "fp32",
            **qad_meta,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[Save] 声码器 W8A32 QAD 权重已保存: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="AetherTTS 两阶段 INT8 W8A32 量化感知蒸馏 (QAD) 脚本")
    ap.add_argument("--root", default="./aethertts_exp", help="训练产物根目录（自动发现 checkpoint 与特征缓存）")
    ap.add_argument("--profile", default="full_quality", help="训练档位名称（如 full_quality / standard_phase1）")
    ap.add_argument("--dataset", default="bznsyp", help="数据集标识 (bznsyp / ljspeech / custom_bilingual)")
    ap.add_argument("--language", default="auto", choices=["auto", "zh", "en", "bilingual"], help="目标语种（auto 根据 dataset 自动推断：bznsyp->zh, ljspeech->en）")
    ap.add_argument("--model", default="auto", help="声学实验目录前缀（auto 按数据集自动匹配 E3_chunk_attn_C4_L8 或 E3_chunk_attn_C4_L12_W72）")
    ap.add_argument("--lookahead", type=int, default=None, help="覆写声学前瞻 L（仅用于 --dummy；默认随语种/数据集 zh=8 / en=12）")
    ap.add_argument("--swa-window", type=int, default=None, help="覆写声学左窗口 W（仅用于 --dummy；默认随语种/数据集 zh=48 / en=72）")
    ap.add_argument("--acoustic-ckpt", default="", help="手动指定 FP32 教师声学 checkpoint")
    ap.add_argument("--vocoder-ckpt", default="", help="手动指定 FP32 教师声码器 checkpoint")
    ap.add_argument("--cache-dir", default="", help="手动指定 Phase 1 特征缓存目录 (含 *.pt / metadata.json / manifest.json，也可直接给清单文件路径)")
    ap.add_argument("--text-file", default="", help="可选纯文本语料（每行一句，无特征缓存时用于蒸馏）")
    ap.add_argument("--stage", default="both", choices=["acoustic", "vocoder", "both"], help="执行阶段（默认两阶段 both）")
    ap.add_argument("--qad-dir", default="", help="QAD checkpoint 保存目录（默认 <root>/qad_w8a32_<dataset>）")
    ap.add_argument("--out-dir", default="", help="自动导出 W8A32 ONNX 的输出目录（留空时 en 默认 ./onnx_export_en，其余默认 ./onnx_export）")
    ap.add_argument("--no-export-onnx", action="store_true", help="仅保存 QAD PyTorch checkpoint，不自动导出 ONNX")
    ap.add_argument("--export-mode", default="both", choices=["offline", "streaming", "both"], help="自动导出 ONNX 模式")
    ap.add_argument("--ac-steps", type=int, default=800, help="Stage 1 声学 QAD 步数（默认 800）")
    ap.add_argument("--voc-steps", type=int, default=1200, help="Stage 2 声码器 QAD 步数（默认 1200）")
    ap.add_argument("--ac-batch-size", type=int, default=16, help="Stage 1 批大小")
    ap.add_argument("--voc-batch-size", type=int, default=16, help="Stage 2 批大小")
    ap.add_argument("--seg-frames", type=int, default=64, help="Stage 2 声码器训练切片帧长")
    ap.add_argument("--ac-lr", type=float, default=1e-5, help="Stage 1 学习率（默认 1e-5，带线性预热）")
    ap.add_argument("--voc-lr", type=float, default=1e-5, help="Stage 2 学习率（默认 1e-5，带线性预热）")
    ap.add_argument("--ac-mel-ratio", type=float, default=0.30, help="Stage 2 混入 Stage 1 声学预测 Mel 的比例")
    ap.add_argument("--min-numel", type=int, default=W8A32_MIN_NUMEL, help="W8A32 最小量化权重元素数（默认 4096）")
    ap.add_argument("--protect-head", action="store_true", help="可选保留 head.out / res_out / mel_out 为 FP32")
    ap.add_argument("--device", default="", help="训练设备: cuda / cpu（默认自动检测）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    ap.add_argument("--log-every", type=int, default=50, help="日志打印间隔步数")
    ap.add_argument("--dummy", action="store_true", help="随机权重冒烟测试模式（无需真实 checkpoint）")
    args = ap.parse_args()

    _set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    root = Path(args.root).expanduser().resolve()
    qad_dir = Path(args.qad_dir).expanduser().resolve() if args.qad_dir else (root / f"qad_w8a32_{args.dataset}")
    qad_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f"[QAD] AetherTTS W8A32 INT8 量化感知蒸馏 | stage={args.stage} | dataset={args.dataset} | device={device}")
    print("=" * 76)

    cfg = dict(lib.CFG)
    cfg["dataset_source"] = args.dataset
    vocab = list(lib.FRONTEND.vocab)
    stats = None
    orig_ac_ckpt = None
    orig_voc_path = None
    teacher_ac = None
    teacher_voc = None

    if args.dummy:
        eff_lang = _resolve_export_language(args.language, args.dataset, cfg)
        dummy_la = int(args.lookahead) if args.lookahead is not None else (12 if eff_lang == "en" else 8)
        dummy_la0 = min(6, dummy_la) if dummy_la >= 10 else dummy_la
        dummy_w = int(args.swa_window) if args.swa_window is not None else (72 if eff_lang == "en" else 48)
        cfg["text_lookahead"] = dummy_la
        cfg["text_first_lookahead"] = dummy_la0
        cfg["swa_window"] = dummy_w
        cfg["chunk_num_sinks"] = int(cfg.get("chunk_num_sinks", 2))
        cfg["chunk_use_xsa"] = bool(cfg.get("chunk_use_xsa", True))
        cfg["vocoder_osc_mode"] = str(cfg.get("vocoder_osc_mode", "closed_form"))
        cfg["vocoder_head_mode"] = str(cfg.get("vocoder_head_mode", "physics_a11"))
        cfg["vocoder_ffn_mult"] = float(cfg.get("vocoder_ffn_mult", 2.5))
        print(
            f"[Load] --dummy 模式：初始化随机权重 a11 "
            f"(lang={eff_lang}, C={cfg['chunk_attn_size']}, L={dummy_la}, L0={dummy_la0}, W={dummy_w}, "
            f"sinks={cfg['chunk_num_sinks']}, xsa={cfg['chunk_use_xsa']}) "
            f"与 CausalVocosLite (dim={cfg['vocoder_dim']}, mult={cfg['vocoder_ffn_mult']:g}, osc={cfg['vocoder_osc_mode']}, head={cfg['vocoder_head_mode']})"
        )
        stats = {
            "mel_mean": [-4.5] * cfg["n_mels"],
            "mel_std": [2.2] * cfg["n_mels"],
        }
        if args.stage in ("acoustic", "both"):
            teacher_ac = lib.AetherAcousticModel(
                vocab_size=len(vocab),
                backbone_type="chunk_attn",
                d_model=cfg["d_model"],
                n_mels=cfg["n_mels"],
                k_left=cfg["k_left"],
                lookahead=dummy_la,
                swa_window=dummy_w,
                chunk_size=cfg["chunk_attn_size"],
                frame_lookahead=cfg["frame_lookahead"],
                dropout=0.0,
                first_lookahead=dummy_la0,
                num_sinks=cfg["chunk_num_sinks"],
                use_xsa=cfg["chunk_use_xsa"],
            ).export_inference_copy().float().eval()
        if args.stage in ("vocoder", "both"):
            teacher_voc = lib.CausalVocosLite(
                n_mels=cfg["n_mels"],
                dim=cfg["vocoder_dim"],
                n_fft=cfg["n_fft"],
                hop_length=cfg["hop_length"],
                lookahead=cfg["vocoder_lookahead"],
                sample_rate=cfg["sample_rate"],
                n_harmonics=int(cfg.get("vocoder_n_harmonics", 48)),
                use_chirp=bool(cfg.get("vocoder_chirp", True)),
                osc_mode=cfg["vocoder_osc_mode"],
                head_mode=cfg["vocoder_head_mode"],
                ffn_mult=(cfg["vocoder_ffn_mult"] if cfg["vocoder_head_mode"] == "physics_a11" else 3.0),
            ).float().eval()
            teacher_voc.set_mel_stats(
                np.full(cfg["n_mels"], -4.5, dtype=np.float32),
                np.full(cfg["n_mels"], 2.2, dtype=np.float32),
            )
    else:
        if args.stage in ("acoustic", "both") or args.acoustic_ckpt:
            ac_path = find_acoustic_ckpt(root, args.model, args.profile, args.dataset, args.acoustic_ckpt)
            teacher_ac, ac_cfg, stats, vocab, orig_ac_ckpt = load_acoustic_model(ac_path)
            cfg.update(ac_cfg)
            print(
                f"[Load] 教师声学权重: {ac_path} ({lib.count_params_m(teacher_ac):.2f}M, "
                f"L={teacher_ac.lookahead}, sinks={getattr(teacher_ac, 'num_sinks', 0)}, xsa={getattr(teacher_ac, 'use_xsa', False)})"
            )
        if args.stage in ("vocoder", "both"):
            orig_voc_path = find_vocoder_ckpt(root, args.profile, args.dataset, args.vocoder_ckpt)
            if orig_voc_path is None:
                raise FileNotFoundError("未找到声码器权重，请通过 --vocoder-ckpt 指定或使用 --stage acoustic")
            teacher_voc = load_vocoder_model(orig_voc_path, cfg)
            print(
                f"[Load] 教师声码器权重: {orig_voc_path} "
                f"(dim={teacher_voc.dim}, osc={getattr(teacher_voc, 'osc_mode', 'chebyshev')}, "
                f"head={getattr(teacher_voc, 'head_mode', 'free_a9')}, H={teacher_voc.n_harmonics}, "
                f"chirp={teacher_voc.use_chirp}, {lib.count_params_m(teacher_voc):.2f}M)"
            )
        eff_lang = _resolve_export_language(args.language, args.dataset, cfg)

    default_out = "./onnx_export_en" if eff_lang == "en" else "./onnx_export"
    out_dir = Path(args.out_dir or default_out).expanduser().resolve()

    n_mels = teacher_ac.n_mels if teacher_ac is not None else teacher_voc.mel_mean.shape[1]
    if stats is not None and "mel_mean" in stats and "mel_std" in stats:
        mel_mean = np.asarray(stats["mel_mean"], dtype=np.float32).reshape(-1)
        mel_std = np.asarray(stats["mel_std"], dtype=np.float32).reshape(-1)
    elif teacher_voc is not None:
        mel_mean = teacher_voc.mel_mean.detach().cpu().numpy().reshape(-1)
        mel_std = teacher_voc.mel_std.detach().cpu().numpy().reshape(-1)
        stats = {"mel_mean": mel_mean.tolist(), "mel_std": mel_std.tolist()}
    else:
        mel_mean = np.zeros(n_mels, dtype=np.float32)
        mel_std = np.ones(n_mels, dtype=np.float32)
        stats = {"mel_mean": mel_mean.tolist(), "mel_std": mel_std.tolist()}

    cache_files = [] if args.dummy else _discover_cache_files(root, args.dataset, args.cache_dir)
    if cache_files:
        print(f"[Data] 发现特征缓存: {len(cache_files)} 条 ({cache_files[0].parent})")
    else:
        print(
            f"[Warn] 未发现特征缓存（已查找 {root / 'cache'} 与 {root / 'datasets'} 下的清单/分片目录），"
            f"回退为 {eff_lang} 文本语料（内置校准句或 --text-file）+ 教师自蒸馏 Mel；"
            "如需真实 Mel 蒸馏请通过 --cache-dir 指定特征缓存目录"
        )

    text_samples = _load_text_samples(vocab, cache_files, text_file=args.text_file, language=eff_lang)
    print(f"[Data] 文本校准样本数: {len(text_samples)} (lang={eff_lang})")

    qad_ac_path: Optional[Path] = None
    qad_voc_path: Optional[Path] = None
    baked_ac: Optional[lib.AetherAcousticModel] = None

    # --- Stage 1: Acoustic QAD ---
    if args.stage in ("acoustic", "both") and teacher_ac is not None:
        baked_ac, ac_meta = run_acoustic_qad(
            teacher=teacher_ac,
            samples=text_samples,
            steps=args.ac_steps,
            batch_size=args.ac_batch_size,
            lr=args.ac_lr,
            device=device,
            min_numel=args.min_numel,
            protect_head=args.protect_head,
            log_every=args.log_every,
        )
        qad_ac_path = qad_dir / "acoustic_qad_w8a32.pt"
        _save_qad_acoustic_ckpt(baked_ac, orig_ac_ckpt, cfg, stats, vocab, ac_meta, qad_ac_path)

    # --- Stage 2: Vocoder QAD ---
    if args.stage in ("vocoder", "both") and teacher_voc is not None:
        ac_for_mel = baked_ac if baked_ac is not None else teacher_ac
        real_mels, synth_mels = _build_vocoder_mel_bank(
            cache_files=cache_files,
            acoustic_for_mel=ac_for_mel,
            text_samples=text_samples,
            mel_mean=mel_mean,
            mel_std=mel_std,
            seg_frames=args.seg_frames,
            n_mels=n_mels,
            device=device,
        )
        print(f"[Data] 声码器 Mel 池: 真实缓存 {len(real_mels)} 条 + 声学预测 {len(synth_mels)} 条")
        baked_voc, voc_meta = run_vocoder_qad(
            teacher=teacher_voc,
            real_mels=real_mels,
            synth_mels=synth_mels,
            steps=args.voc_steps,
            batch_size=args.voc_batch_size,
            seg_frames=args.seg_frames,
            lr=args.voc_lr,
            ac_mel_ratio=args.ac_mel_ratio,
            device=device,
            min_numel=args.min_numel,
            protect_head=args.protect_head,
            log_every=args.log_every,
        )
        is_a11_voc = (
            getattr(teacher_voc, "osc_mode", "chebyshev") == "closed_form"
            or getattr(teacher_voc, "head_mode", "free_a9") == "physics_a11"
        )
        arch_tag = (
            (orig_ac_ckpt.get("arch_tag") if isinstance(orig_ac_ckpt, dict) else None)
            or ("a11" if is_a11_voc else ("a10" if teacher_voc.use_chirp else "a9"))
        )
        qad_voc_path = qad_dir / "vocoder_qad_w8a32.pt"
        _save_qad_vocoder_ckpt(baked_voc, orig_voc_path, arch_tag, voc_meta, qad_voc_path)

    # --- Stage 3: 导出 W8A32 ONNX ---
    if not args.no_export_onnx:
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_onnx.py"),
            "--dataset",
            str(cfg.get("dataset_source", args.dataset)),
            "--language",
            eff_lang,
            "--mode",
            args.export_mode,
            "--out-dir",
            str(out_dir),
            "--quant-mode",
            W8A32_SCHEME,
            "--w8a32-min-numel",
            str(args.min_numel),
        ]
        if args.protect_head:
            cmd.append("--protect-head")
        if qad_ac_path is not None:
            cmd.extend(["--acoustic-ckpt", str(qad_ac_path)])
        else:
            cmd.append("--no-acoustic")
        if qad_voc_path is not None:
            cmd.extend(["--vocoder-ckpt", str(qad_voc_path)])
        else:
            cmd.append("--no-vocoder")
        print("\n[Stage 3] 调用 export_onnx.py 导出 W8A32 QAD ONNX 并校验:")
        print("  " + " ".join(cmd))
        subprocess.run(cmd, check=True)

    print("\n[Done] 两阶段 W8A32 QAD 流程全部完成！")


if __name__ == "__main__":
    main()
