#!/usr/bin/env python3
"""
AetherTTS ONNX eval_samples 生成脚本（纯本地组件：零 PyTorch / 零 jieba / 零 pypinyin / 零 g2p_en）。

评测套件与 aethertts_phase1.py Cell 10 逐句一致：v5 特征缓存 manifest 的前 eval_max_utts 句验证集
+ GOLDEN_ZH 黄金句（均通过 ast 从 phase1 脚本读取，无导入副作用）。文本统一走静态词典前端
(LexiconPhonemeFrontend)，推理复用 scripts/infer_onnx.py 的 ONNX Runtime CPU 引擎，同时产出
「离线两段式」与「三段流式」两套 24 kHz PCM16 WAV；可选再用独立的原始 FP32 ONNX 目录走完全相同的
前端/推理链路生成参考音频，并逐句统计量化漂移。

用法示例:
    # 为 W8A32-QAD INT8 ONNX 生成 61 句 eval_samples，并以原始 FP32 ONNX 为参考生成 A/B 对照
    python scripts/make_eval_samples_onnx.py --onnx-dir ./onnx_export \\
        --out-dir ./aethertts_exp/eval_samples/bznsyp_full_quality_a10_fL2_vL4/E3_chunk_attn_C4_L8_w8a32_qad_onnx \\
        --fp32-onnx-dir /tmp/aether_onnx_fp32_ref \\
        --fp32-ref-dir ./aethertts_exp/eval_samples/bznsyp_full_quality_a10_fL2_vL4/E3_chunk_attn_C4_L8_fp32_onnx

    # 仅生成量化版
    python scripts/make_eval_samples_onnx.py --onnx-dir ./onnx_export --out-dir <目录>
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.infer_onnx import AetherONNXOfflineEngine, AetherONNXStreamingEngine, _resolve_model


# ==============================================================================
# 1. 评测套件（与 aethertts_phase1.py Cell 10 的 build_eval_suite 完全一致）
# ==============================================================================
def _ast_value(tree: ast.Module, name: str, *keys: str) -> ast.expr:
    """从 phase1 脚本 AST 读取模块级字典字面量中的值（兄弟键可含条件表达式，零导入副作用）。"""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            cur = node.value
            for k in keys:
                cur = next(v for kk, v in zip(cur.keys, cur.values) if isinstance(kk, ast.Constant) and kk.value == k)
            return cur
    raise KeyError(f"未在 phase1 脚本中找到模块级定义: {name}")


def find_manifest(root: Path, dataset: str) -> Path:
    """自动发现特征缓存清单（<root>/cache/<dataset>_v*_max*h/manifest.json，取最高缓存版本）。"""
    cands = sorted(d for d in (root / "cache").glob(f"{dataset}_v*_max*") if (d / "manifest.json").exists())
    if not cands:
        raise FileNotFoundError(f"未在 {root / 'cache'} 下找到 {dataset}_v*_max*/manifest.json，请通过 --manifest 指定")
    return cands[-1] / "manifest.json"


def build_eval_suite(manifest_path: Path, phase1_path: Path, profile: str, dataset_source: str) -> List[Dict]:
    tree = ast.parse(phase1_path.read_text(encoding="utf-8"))
    eval_max_utts = int(ast.literal_eval(_ast_value(tree, "PROFILE_PRESETS", profile, "eval_max_utts")))
    golden_keys = {"bznsyp": ("GOLDEN_ZH",), "ljspeech": ("GOLDEN_EN",)}.get(dataset_source, ("GOLDEN_ZH", "GOLDEN_EN"))
    extras: List = []
    for gk in golden_keys:
        extras.extend(ast.literal_eval(_ast_value(tree, gk)))

    meta = json.loads(manifest_path.read_text(encoding="utf-8"))
    suite = [{"utt_id": f"val_{e['utt_id']}", "text": e["text"], "is_val": True} for e in meta["val"][:eval_max_utts]]
    suite.extend({"utt_id": uid, "text": txt, "is_val": False} for uid, txt in extras)
    return suite


# ==============================================================================
# 2. WAV 写出与量化漂移统计（纯 numpy）
# ==============================================================================
def _write_wav(path: Path, wav: np.ndarray, sample_rate: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -1.0, 1.0)
    sf.write(str(path), pcm, sample_rate, subtype="PCM_16")


def _snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    """逐采样点 SNR（相位敏感：谐波源 F0 的微小漂移会使其显著偏低，仅供同载波场景参考）。"""
    n = min(len(ref), len(est))
    if n <= 0:
        return float("nan")
    sig = float(np.sum(ref[:n].astype(np.float64) ** 2))
    err = float(np.sum((ref[:n].astype(np.float64) - est[:n].astype(np.float64)) ** 2))
    return 10.0 * math.log10(max(sig, 1e-12) / max(err, 1e-12))


def _log_mag_stft(wav: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    win = np.hanning(n_fft + 1)[:n_fft]
    return np.log(np.abs(np.fft.rfft(frames * win, axis=-1)) + 1e-5)


def _spec_l1(ref: np.ndarray, est: np.ndarray) -> float:
    """相位无关的对数幅度谱 L1（多帧平均），作为可听频谱差异的客观代理。"""
    a, b = _log_mag_stft(ref), _log_mag_stft(est)
    n = min(len(a), len(b))
    return float(np.mean(np.abs(a[:n] - b[:n]))) if n > 0 else float("nan")


def _mel_mae(ref: np.ndarray, est: np.ndarray) -> float:
    f = min(ref.shape[-1], est.shape[-1])
    return float(np.mean(np.abs(ref[..., :f] - est[..., :f]))) if f > 0 else float("nan")


# ==============================================================================
# 3. 主流程
# ==============================================================================
def main():
    ap = argparse.ArgumentParser(description="用纯本地组件（静态词典前端 + ONNX Runtime）生成 AetherTTS eval_samples")
    ap.add_argument("--onnx-dir", default="./onnx_export", help="待评测 ONNX 目录（含 *.onnx、onnx_meta.json；默认同时要求 *.int8.onnx）")
    ap.add_argument("--out-dir", required=True, help="eval_samples 输出目录（含 offline/ 与 streaming/）")
    ap.add_argument("--fp32-onnx-dir", default="", help="可选：原始 FP32 权重导出的 ONNX 目录（同前端同链路生成参考音频 + 逐句量化漂移）")
    ap.add_argument("--fp32-ref-dir", default="", help="FP32 参考 WAV 输出目录（默认 <out-dir>_fp32_ref）")
    ap.add_argument("--lexicon-dir", default="", help="静态词典目录（默认 <onnx-dir>/lexicon）")
    ap.add_argument("--root", default="./aethertts_exp", help="训练产物根目录（自动发现特征缓存 manifest）")
    ap.add_argument("--profile", default="full_quality", help="训练档位名称（决定 eval_max_utts）")
    ap.add_argument("--dataset", default="bznsyp", help="数据集标识")
    ap.add_argument("--manifest", default="", help="手动指定特征缓存 manifest.json")
    ap.add_argument("--speed", type=float, default=1.0, help="语速倍率")
    ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime CPU 线程数（默认 2，对齐端侧目标）")
    args = ap.parse_args()

    onnx_dir = Path(args.onnx_dir).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    lex_dir = Path(args.lexicon_dir).expanduser().resolve() if args.lexicon_dir else onnx_dir / "lexicon"
    fp32_dir = Path(args.fp32_onnx_dir).expanduser().resolve() if args.fp32_onnx_dir else None
    manifest_path = Path(args.manifest).expanduser().resolve() if args.manifest else find_manifest(root, args.dataset)
    phase1_path = REPO_ROOT / "scripts" / "aethertts_phase1.py"

    def _load_meta(d: Path) -> dict:
        m = json.loads((d / "onnx_meta.json").read_text(encoding="utf-8"))
        if "streaming" in m.get("modes", []) and not (d / "text_step.onnx").exists():
            raise FileNotFoundError(f"{d / 'onnx_meta.json'} 声明 streaming 模式，但缺少 text_step.onnx")
        return m

    meta = _load_meta(onnx_dir)
    q_meta = meta.get("quantization") or {}
    scheme = str(q_meta.get("scheme", "")).lower()
    is_qad = bool(q_meta.get("qad", False))
    label = f"{scheme.upper()}-QAD" if is_qad else (scheme.upper() or "INT8")
    has_streaming = "streaming" in meta.get("modes", [])

    suite = build_eval_suite(manifest_path, phase1_path, args.profile, args.dataset)
    n_val = sum(1 for x in suite if x["is_val"])
    print("=" * 76)
    print(f"[EvalSamples] {label} ONNX | 清单: {manifest_path} | 套件: {len(suite)} 句（验证集 {n_val} + 黄金句 {len(suite) - n_val}）")
    print("=" * 76)

    # 量化引擎：确保真正加载到 *.int8.onnx（否则 infer_onnx 会静默回退 FP32）
    q_stems = ["acoustic", "vocoder"] + (["text_step", "frame_step", "vocoder_step"] if has_streaming else [])
    for stem in q_stems:
        resolved = _resolve_model(onnx_dir, stem, True)
        if not resolved.name.endswith((".int8.onnx", ".w8a32.onnx")):
            raise FileNotFoundError(f"未找到量化模型 {stem}.int8.onnx（解析到 {resolved.name}）")
        print(f"  [Quant] {stem:13s} -> {resolved.name}")

    def _engines(d: Path, use_int8: bool):
        off = AetherONNXOfflineEngine(d, use_int8=use_int8, num_threads=args.threads, frontend_mode="lexicon", lexicon_dir=lex_dir)
        st = (
            AetherONNXStreamingEngine(d, use_int8=use_int8, num_threads=args.threads, frontend_mode="lexicon", lexicon_dir=lex_dir)
            if has_streaming
            else None
        )
        if st is not None and st.voc_sess is None:
            raise RuntimeError(f"{d / 'onnx_meta.json'} 的流式元数据缺少声码器配置 (streaming.vocoder)")
        return off, st

    off_q, str_q = _engines(onnx_dir, use_int8=True)
    print(f"  [Engine] offline={off_q.quantization_label} | streaming={str_q.quantization_label if str_q else '-'} | frontend=lexicon ({lex_dir})")

    off_r = str_r = None
    ref_dir: Optional[Path] = None
    if fp32_dir is not None:
        ref_meta = _load_meta(fp32_dir)
        if bool((ref_meta.get("quantization") or {}).get("qad")) and fp32_dir == onnx_dir:
            raise ValueError("--fp32-onnx-dir 与 --onnx-dir 相同且为 QAD 目录：其中的 FP32 ONNX 是 QAD 烘焙权重而非原始 FP32 模型")
        for stem in (["acoustic", "vocoder"] + (["text_step", "frame_step", "vocoder_step"] if has_streaming else [])):
            if not (fp32_dir / f"{stem}.onnx").exists():
                raise FileNotFoundError(f"FP32 参考目录缺少 {fp32_dir / (stem + '.onnx')}")
        ref_dir = Path(args.fp32_ref_dir).expanduser().resolve() if args.fp32_ref_dir else out_dir.with_name(out_dir.name + "_fp32_ref")
        off_r, str_r = _engines(fp32_dir, use_int8=False)
        print(f"  [Ref]    原始 FP32 ONNX 参考 ({off_r.quantization_label}) -> {ref_dir}")

    rows: List[Dict] = []
    t_all = time.perf_counter()
    for i, item in enumerate(suite, 1):
        uid, text = item["utt_id"], item["text"]
        pids, lids, bids = off_q.frontend.text_to_ids(text)

        wav_q_off, mel_q_off, dur_q, st_q_off = off_q.synthesize_ids(pids, lids, bids, speed=args.speed)
        _write_wav(out_dir / "offline" / f"{uid}.wav", wav_q_off, off_q.sample_rate)
        wav_q_str, mel_q_str, st_q_str = (None, None, None)
        if str_q is not None:
            wav_q_str, mel_q_str, st_q_str = str_q.synthesize_ids(pids, lids, bids, speed=args.speed)
            _write_wav(out_dir / "streaming" / f"{uid}.wav", wav_q_str, str_q.sample_rate)

        row = {
            "utt_id": uid,
            "is_val": int(item["is_val"]),
            "text": text,
            "n_phonemes": len(pids),
            "n_frames_offline": int(mel_q_off.shape[-1]),
            "n_frames_streaming": int(mel_q_str.shape[-1]) if mel_q_str is not None else -1,
            "audio_sec_offline": f"{st_q_off['audio_sec']:.3f}",
            "rtf_offline": f"{st_q_off['rtf']:.4f}",
            "ttfa_ms_streaming": f"{st_q_str['ttfa_ms']:.1f}" if st_q_str is not None else "",
            "rtf_streaming": f"{st_q_str['rtf']:.4f}" if st_q_str is not None else "",
            "peak_offline": f"{float(np.max(np.abs(wav_q_off))) if len(wav_q_off) else 0.0:.4f}",
            "n_frames_fp32": "",
            "dur_tokens_mismatch": "",
            "mel_MAE_vs_fp32": "",
            "spec_L1_offline_vs_fp32": "",
            "spec_L1_streaming_vs_fp32": "",
            "wav_SNR_offline_vs_fp32": "",
            "wav_SNR_streaming_vs_fp32": "",
        }
        if off_r is not None:
            wav_r_off, mel_r_off, dur_r, _ = off_r.synthesize_ids(pids, lids, bids, speed=args.speed)
            _write_wav(ref_dir / "offline" / f"{uid}.wav", wav_r_off, off_r.sample_rate)
            n_tok = min(len(dur_q), len(dur_r))
            row["n_frames_fp32"] = int(mel_r_off.shape[-1])
            row["dur_tokens_mismatch"] = int(np.sum(np.asarray(dur_q)[:n_tok] != np.asarray(dur_r)[:n_tok]))
            row["mel_MAE_vs_fp32"] = f"{_mel_mae(mel_r_off, mel_q_off):.6f}"
            row["spec_L1_offline_vs_fp32"] = f"{_spec_l1(wav_r_off, wav_q_off):.5f}"
            row["wav_SNR_offline_vs_fp32"] = f"{_snr_db(wav_r_off, wav_q_off):.2f}"
            if str_r is not None and wav_q_str is not None:
                wav_r_str, _, _ = str_r.synthesize_ids(pids, lids, bids, speed=args.speed)
                _write_wav(ref_dir / "streaming" / f"{uid}.wav", wav_r_str, str_r.sample_rate)
                row["spec_L1_streaming_vs_fp32"] = f"{_spec_l1(wav_r_str, wav_q_str):.5f}"
                row["wav_SNR_streaming_vs_fp32"] = f"{_snr_db(wav_r_str, wav_q_str):.2f}"
        rows.append(row)
        if i % 10 == 0 or i == len(suite):
            print(f"  [{i:3d}/{len(suite)}] {uid}: phonemes={len(pids)} frames={row['n_frames_offline']} audio={row['audio_sec_offline']}s")

    # 逐句清单 + 汇总
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.tsv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    def _stats(key: str, subset: Optional[List[Dict]] = None) -> str:
        vals = [float(r[key]) for r in (subset if subset is not None else rows) if r[key] != "" and not math.isnan(float(r[key]))]
        return f"mean={np.mean(vals):.4f} median={np.median(vals):.4f} min={np.min(vals):.4f} max={np.max(vals):.4f} (n={len(vals)})" if vals else "-"

    frame_mismatch = sum(1 for r in rows if r["n_frames_streaming"] not in (-1, r["n_frames_offline"]))
    print("\n" + "=" * 76)
    print(f"[Summary] {label} | {len(rows)} 句 | 总耗时 {time.perf_counter() - t_all:.1f}s | 帧数不一致(离线 vs 流式): {frame_mismatch}")
    n_dur_mis = sum(1 for r in rows if r["dur_tokens_mismatch"] != "" and int(r["dur_tokens_mismatch"]) > 0)
    if off_r is not None:
        aligned = [r for r in rows if r["dur_tokens_mismatch"] == 0]
        print(f"  时长逐音素完全一致的句子: {len(aligned)}/{len(rows)}（其余 {n_dur_mis} 句存在整数时长舍入差异，逐点指标含时间对齐误差）")
        print(f"  量化漂移 (相对原始 FP32 ONNX) — 时长一致子集: mel_MAE {_stats('mel_MAE_vs_fp32', aligned)}")
        print(f"                                              spec_L1 offline  {_stats('spec_L1_offline_vs_fp32', aligned)}")
        if str_q is not None:
            print(f"                                              spec_L1 streaming {_stats('spec_L1_streaming_vs_fp32', aligned)}")
        print(f"  量化漂移 (相对原始 FP32 ONNX) — 全部句子:     spec_L1 offline  {_stats('spec_L1_offline_vs_fp32')}")
        print(f"                                              wav_SNR offline  {_stats('wav_SNR_offline_vs_fp32')} dB (相位敏感，仅供参考)")

    sr = off_q.sample_rate
    readme = [
        f"AetherTTS eval_samples — {label} INT8 ONNX（纯本地组件生成）",
        f"ONNX 目录      : {onnx_dir}",
        f"量化元数据     : scheme={q_meta.get('scheme')} qad={is_qad} acoustic_qad={q_meta.get('acoustic_qad')} "
        f"vocoder_qad={q_meta.get('vocoder_qad')} weight={q_meta.get('weight_type')} act={q_meta.get('activation_type')}",
        f"前端           : {lex_dir} 静态词典 (LexiconPhonemeFrontend, 零 jieba/pypinyin/g2p_en)",
        f"推理           : scripts/infer_onnx.py (onnxruntime CPU, threads={args.threads}, speed={args.speed})",
        f"评测套件       : 清单 {manifest_path} 的前 {n_val} 句验证集 + {len(suite) - n_val} 句黄金句 = {len(suite)} 句",
        "                 (验证集句子在训练评测中带标贝 #1-#3 标注韵律边界；此处为推理期静态词典启发式边界)",
        f"真声参考       : {out_dir.parent / '00_ground_truth'}",
        f"offline/       : acoustic.int8.onnx -> vocoder.int8.onnx ({sr} Hz, PCM16)",
        "streaming/     : text_step -> frame_step -> vocoder_step (*.int8.onnx)",
        "manifest.tsv   : 逐句音素/帧数/时长 + 相对 FP32 参考的量化漂移 (spec_L1 = 对数幅度谱 L1，相位无关)",
    ]
    if ref_dir is not None:
        readme.append(f"FP32 参照      : {ref_dir} (offline/ + streaming/，原始 FP32 权重 ONNX，前端与输入音素完全相同)")
        readme.append(f"FP32 ONNX 目录 : {fp32_dir}")
    (out_dir / "README.txt").write_text("\n".join(readme) + "\n", encoding="utf-8")
    print(f"  [Saved] {out_dir}")
    print("=" * 76)


if __name__ == "__main__":
    main()
