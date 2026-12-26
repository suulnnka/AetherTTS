#!/usr/bin/env python3
"""
AetherTTS 轻量纯 CPU ONNX Runtime Python 推理脚本（零 PyTorch 依赖）。

仅依赖 numpy + onnxruntime + pypinyin（可选 jieba / g2p_en / soundfile），
支持直接加载 scripts/export_onnx.py 导出的离线两段式与三段流式 ONNX 模型并合成 24 kHz WAV。

用法示例:
    # 1) 离线推理（默认）
    python scripts/infer_onnx.py --onnx-dir ./onnx_export \\
        --text "你好，请问今天北京的天气怎么样？" --out out.wav

    # 2) 三段式真流式推理（实时逐块吐出 PCM，并统计首包延迟 TTFA 与 RTF）
    python scripts/infer_onnx.py --onnx-dir ./onnx_export --mode streaming \\
        --text "你好，请问今天北京的天气怎么样？" --out out_stream.wav

    # 3) 使用 INT8 量化模型 + 2 线程 CPU + 1.1x 语速
    python scripts/infer_onnx.py --onnx-dir ./onnx_export --int8 --threads 2 --speed 1.1 \\
        --text "帮我把 Wi-Fi 切换到 5G，一会儿见！" --out out_int8.wav
"""
import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.lexicon_frontend import LexiconPhonemeFrontend, SpeculativeStreamingFrontend
from scripts.w8a32_quant import W8A32_SCHEME, configure_ort_session_options_for_w8a32


def _load_frontend(
    onnx_dir: Path,
    vocab: list,
    frontend_mode: str = "auto",
    lexicon_dir: Path = None,
    default_lang: str = "bilingual",
):
    lex_dir = Path(lexicon_dir).expanduser().resolve() if lexicon_dir else (onnx_dir / "lexicon")
    if frontend_mode in ("auto", "lexicon"):
        has_zh = (lex_dir / "zh_chars.tsv").exists() and (lex_dir / "zh_words.tsv").exists()
        has_en = (lex_dir / "en_words.tsv").exists()
        if has_zh or has_en:
            return LexiconPhonemeFrontend(lexicon_dir=lex_dir, vocab=vocab, default_lang=default_lang)
        if frontend_mode == "lexicon":
            raise FileNotFoundError(
                f"未找到静态词典 {lex_dir}，请先运行: python scripts/build_lexicon.py --out-dir {lex_dir}"
            )
    # 仅在显式指定 legacy 或缺少静态词典时才延迟导入 pypinyin/jieba 前端
    from scripts.text_frontend import BilingualPhonemeFrontend

    return BilingualPhonemeFrontend(vocab=vocab)


def _quant_info_from_meta(meta: dict, use_int8: bool, resolved_path: Path = None) -> tuple:
    """根据 onnx_meta.json 与实际文件路径返回 (is_w8a32, quantization_label)。"""
    if not use_int8:
        return False, "FP32"
    if resolved_path is not None and not (
        resolved_path.name.endswith(".int8.onnx") or resolved_path.name.endswith(".w8a32.onnx")
    ):
        return False, "FP32"
    q_meta = meta.get("quantization") or {}
    scheme = str(q_meta.get("scheme", "")).lower()
    is_qad = bool(q_meta.get("qad", False))
    if scheme == W8A32_SCHEME or (resolved_path is not None and resolved_path.name.endswith(".w8a32.onnx")):
        return True, ("W8A32-QAD" if is_qad else "W8A32")
    return False, "INT8"


def _create_session(onnx_path: Path, num_threads: int = 2, is_w8a32: bool = False) -> ort.InferenceSession:
    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    configure_ort_session_options_for_w8a32(opts, is_w8a32=is_w8a32)
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _resolve_model(onnx_dir: Path, stem: str, use_int8: bool) -> Path:
    if use_int8:
        for suf in (".w8a32.onnx", ".int8.onnx"):
            cand = onnx_dir / f"{stem}{suf}"
            if cand.exists():
                return cand
        print(f"[Warn] 未找到 {stem}.int8.onnx / {stem}.w8a32.onnx，自动回退到 FP32 模型 {stem}.onnx")
    return onnx_dir / f"{stem}.onnx"


def soft_limit_wav(wav: np.ndarray, knee: float = 0.92, ceil: float = 0.99) -> np.ndarray:
    """a11.2 软限幅：|x| <= knee 保持线性恒等，超过 knee 以 tanh 平滑压至 ceil，抑制偶发峰值硬削波。"""
    w = np.asarray(wav, dtype=np.float32)
    a = np.abs(w)
    over = a > knee
    if np.any(over):
        span = ceil - knee
        w = w.copy()
        w[over] = np.sign(w[over]) * (knee + span * np.tanh((a[over] - knee) / span))
    return np.clip(w, -1.0, 1.0)


def save_wav(path: Path, wav: np.ndarray, sample_rate: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = soft_limit_wav(np.asarray(wav, dtype=np.float32).reshape(-1))
    try:
        import soundfile as sf

        sf.write(str(path), wav, sample_rate)
    except ImportError:
        pcm16 = (wav * 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())


# ==============================================================================
# 1. 离线两段式推理引擎 (acoustic.onnx -> vocoder.onnx)
# ==============================================================================
class AetherONNXOfflineEngine:
    def __init__(
        self,
        onnx_dir: Path,
        use_int8: bool = False,
        num_threads: int = 2,
        frontend_mode: str = "auto",
        lexicon_dir: Path = None,
    ):
        self.onnx_dir = Path(onnx_dir).expanduser().resolve()
        self.meta = json.loads((self.onnx_dir / "onnx_meta.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.meta["sample_rate"])
        self.default_speed = float(self.meta.get("default_speed", 1.0))
        self.frontend = _load_frontend(
            self.onnx_dir,
            self.meta.get("vocab"),
            frontend_mode,
            lexicon_dir,
            default_lang=self.meta.get("language", "bilingual"),
        )
        ac_path = _resolve_model(self.onnx_dir, "acoustic", use_int8)
        voc_path = _resolve_model(self.onnx_dir, "vocoder", use_int8)
        is_w8a32, self.quantization_label = _quant_info_from_meta(self.meta, use_int8, ac_path)
        self.acoustic_sess = _create_session(ac_path, num_threads, is_w8a32=is_w8a32)
        self.vocoder_sess = _create_session(voc_path, num_threads, is_w8a32=is_w8a32)

    def synthesize_ids(self, phoneme_ids: list, lang_ids: list, boundary_ids: list, speed: float = 1.0):
        t0 = time.perf_counter()
        mel, durations = self.acoustic_sess.run(
            None,
            {
                "phoneme_ids": np.asarray([phoneme_ids], dtype=np.int64),
                "lang_ids": np.asarray([lang_ids], dtype=np.int64),
                "boundary_ids": np.asarray([boundary_ids], dtype=np.int64),
                "speed": np.asarray([speed], dtype=np.float32),
            },
        )
        t_ac = time.perf_counter() - t0

        t1 = time.perf_counter()
        (wav,) = self.vocoder_sess.run(None, {"mel": mel})
        t_voc = time.perf_counter() - t1

        wav_1d = wav.squeeze(0).astype(np.float32)
        dur_sec = max(len(wav_1d) / float(self.sample_rate), 1e-6)
        total_sec = t_ac + t_voc
        stats = {
            "n_phonemes": len(phoneme_ids),
            "n_frames": int(mel.shape[-1]),
            "audio_sec": dur_sec,
            "acoustic_ms": t_ac * 1000.0,
            "vocoder_ms": t_voc * 1000.0,
            "total_ms": total_sec * 1000.0,
            "rtf": total_sec / dur_sec,
        }
        return wav_1d, mel, durations, stats

    def synthesize(self, text: str, speed: float = 1.0):
        pids, lids, bids = self.frontend.text_to_ids(text)
        return self.synthesize_ids(pids, lids, bids, speed=float(speed) * self.default_speed)


# ==============================================================================
# 2. 三段式流式推理引擎 (text_step -> frame_step -> vocoder_step + OLA)
# ==============================================================================
class StreamingOLA:
    """与 StreamingISTFTHead.forward_step 逐采样等价的 FP32 流式重叠相加 (OLA) 缓冲。"""

    def __init__(self, n_fft: int = 1024, hop_length: int = 256):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.pad = n_fft - hop_length
        self.left_trim = n_fft // 2
        win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)))
        self.w2 = (win.astype(np.float32)) ** 2
        self.reset()

    def reset(self):
        self.ola_out = np.zeros(self.pad, dtype=np.float32)
        self.ola_env = np.zeros(self.pad, dtype=np.float32)
        self.trim_remaining = self.left_trim

    def push(self, time_frames: np.ndarray, is_final: bool = False) -> np.ndarray:
        # time_frames: [C, n_fft]
        C = time_frames.shape[0]
        if C == 0 and not is_final:
            return np.zeros(0, dtype=np.float32)
        out_len = C * self.hop_length + self.pad
        out = np.zeros(out_len, dtype=np.float32)
        env = np.zeros(out_len, dtype=np.float32)
        out[: self.pad] = self.ola_out
        env[: self.pad] = self.ola_env
        for m in range(C):
            st = m * self.hop_length
            out[st : st + self.n_fft] += time_frames[m]
            env[st : st + self.n_fft] += self.w2

        emit_end = C * self.hop_length
        trim_rem = self.trim_remaining
        if is_final:
            tail_end = emit_end + self.left_trim
            wav = (
                np.zeros(0, dtype=np.float32)
                if tail_end <= trim_rem
                else out[trim_rem:tail_end] / np.maximum(env[trim_rem:tail_end], 1e-6)
            )
            self.reset()
            return wav.astype(np.float32, copy=False)

        if emit_end <= trim_rem:
            wav = np.zeros(0, dtype=np.float32)
            self.trim_remaining = trim_rem - emit_end
        else:
            wav = out[trim_rem:emit_end] / np.maximum(env[trim_rem:emit_end], 1e-6)
            self.trim_remaining = 0
        self.ola_out = out[emit_end : emit_end + self.pad].copy()
        self.ola_env = env[emit_end : emit_end + self.pad].copy()
        return wav.astype(np.float32, copy=False)


class AetherONNXStreamingSession:
    """支持「零延迟推测发射 + 未提交前瞻音素就地修改 (patch_phonemes)」的双向流式会话。

    与 C++17 核心 cpp/src/streaming_engine.cpp 严格同构：
      - 维护 uncommitted 滑窗缓冲 p_buf/l_buf/b_buf 与已提交计数 committed_phonemes；
      - 每次仅在 len(p_buf) >= C + L 时提交前 C 个音素（后 L 个前瞻音素永不入 KV/Conv 缓存）；
      - 当后续文本改变尚未提交音素的读音/变调/儿化/词界时，前端调用 patch_phonemes(from_global_idx, ...)
        就地覆写 p_buf 中对应区段；若 from_global_idx < committed_phonemes，则严格冻结已生成语音的前缀。
    """

    def __init__(self, engine: "AetherONNXStreamingEngine", speed: float = 1.0, apply_default_speed: bool = True):
        self.engine = engine
        self.apply_default_speed = bool(apply_default_speed)
        self.speed = float(speed)
        self.reset(speed)

    def reset(self, speed: float = 1.0):
        base_speed = float(speed)
        self.speed = base_speed * self.engine.default_speed if self.apply_default_speed else base_speed
        ac = self.engine.ac_cfg
        self._C = int(ac["chunk_size"])
        self._L = int(ac["lookahead"])
        self._L_first = max(1, min(int(ac.get("first_lookahead", self._L)), self._L))
        self._D = int(ac["d_model"])
        self._fp_kl = int(ac["frame_pre_k_left"])
        self._fp_la = int(ac["frame_pre_lookahead"])
        self._fp_k = self._fp_kl + 1 + self._fp_la

        self.text_st, self.frame_st, self.voc_st = self.engine._init_states()
        self.h_frame_buf = np.zeros((1, self._fp_kl, self._D), dtype=np.float32)

        self.ola = StreamingOLA(self.engine.n_fft, self.engine.hop_length) if self.engine.voc_sess is not None else None
        if self.engine.voc_sess is not None:
            vc = self.engine.voc_cfg
            self._v_kl = int(vc["k_left"])
            self._v_la = int(vc["lookahead"])
            self._v_keep = self._v_kl + self._v_la
            self._first_m = int(vc["stream_mel_first_chunk"])
            self._steady_m = int(vc["stream_mel_chunk"])
            self.mel_ctx = np.repeat(self.engine.mel_mean, self._v_kl, axis=2)
            self.mel_pending = np.zeros((1, self.engine.n_mels, 0), dtype=np.float32)
            self.first_emitted = False

        self.p_buf: list = []
        self.l_buf: list = []
        self.b_buf: list = []
        self.committed_phonemes = 0
        self.patches_applied = 0
        self.patches_clipped = 0
        self.used_text_frontend = False

        self.streaming_fe = (
            SpeculativeStreamingFrontend(
                self.engine.frontend,
                default_lang=self.engine.meta.get("language", "bilingual"),
            )
            if isinstance(self.engine.frontend, LexiconPhonemeFrontend)
            else None
        )

    @property
    def total_phonemes(self) -> int:
        return self.committed_phonemes + len(self.p_buf)

    def _drain_frame_and_vocoder(self, is_final: bool):
        eng = self.engine
        mel_chunk = np.zeros((1, eng.n_mels, 0), dtype=np.float32)
        if self.h_frame_buf.shape[1] >= self._fp_k:
            mel_chunk, self.frame_st = eng._run_frame_step(self.h_frame_buf, self.frame_st)
            keep_f = self._fp_kl + self._fp_la
            self.h_frame_buf = self.h_frame_buf[:, -keep_f:, :] if keep_f > 0 else self.h_frame_buf[:, :0, :]

        if eng.voc_sess is None:
            if mel_chunk.shape[-1] > 0 or is_final:
                yield np.zeros(0, dtype=np.float32), mel_chunk, is_final
            return

        if mel_chunk.shape[-1] > 0:
            self.mel_pending = np.concatenate([self.mel_pending, mel_chunk], axis=2)

        emitted_mel_sent = False
        empty_mel = np.zeros((1, eng.n_mels, 0), dtype=np.float32)
        while True:
            m_step = self._first_m if not self.first_emitted else self._steady_m
            if self.mel_pending.shape[-1] < m_step:
                break
            cur_m = self.mel_pending[:, :, :m_step]
            self.mel_pending = self.mel_pending[:, :, m_step:]
            self.mel_ctx = np.concatenate([self.mel_ctx, cur_m], axis=2)
            if self.mel_ctx.shape[-1] >= self._v_keep + 1:
                tf, self.voc_st = eng._run_vocoder_step(self.mel_ctx, self.voc_st)
                self.mel_ctx = self.mel_ctx[:, :, -self._v_keep :] if self._v_keep > 0 else self.mel_ctx[:, :, :0]
                wc = self.ola.push(tf, is_final=False)
                if wc.size > 0:
                    self.first_emitted = True
                    yield wc, (mel_chunk if not emitted_mel_sent else empty_mel), False
                    emitted_mel_sent = True

        if is_final:
            parts = [self.mel_ctx]
            if self.mel_pending.shape[-1] > 0:
                parts.append(self.mel_pending)
                self.mel_pending = empty_mel
            if self._v_la > 0:
                parts.append(np.repeat(eng.mel_mean, self._v_la, axis=2))
            self.mel_ctx = np.concatenate(parts, axis=2)
            tf = (
                eng._run_vocoder_step(self.mel_ctx, self.voc_st)[0]
                if self.mel_ctx.shape[-1] >= self._v_keep + 1
                else np.zeros((0, eng.n_fft), dtype=np.float32)
            )
            wc = self.ola.push(tf, is_final=True)
            yield wc, (mel_chunk if not emitted_mel_sent else empty_mel), True
        elif mel_chunk.shape[-1] > 0 and not emitted_mel_sent:
            yield np.zeros(0, dtype=np.float32), mel_chunk, False

    def _advance(self, is_final: bool = False):
        eng = self.engine
        C, L, L0 = self._C, self._L, self._L_first
        while True:
            cur_la = L0 if self.committed_phonemes == 0 else L
            if len(self.p_buf) < C + cur_la:
                break
            win_end = C + cur_la
            hf, self.text_st = eng._run_text_step(
                self.p_buf[:win_end], self.l_buf[:win_end], self.b_buf[:win_end], C, self.speed, self.text_st
            )
            self.p_buf, self.l_buf, self.b_buf = self.p_buf[C:], self.l_buf[C:], self.b_buf[C:]
            self.committed_phonemes += C
            self.h_frame_buf = np.concatenate([self.h_frame_buf, hf], axis=1)
            yield from self._drain_frame_and_vocoder(is_final=False)

        if is_final:
            new_h_frames = []
            while len(self.p_buf) > 0:
                cur_la = L0 if self.committed_phonemes == 0 else L
                c_len = min(C, len(self.p_buf))
                win_end = min(len(self.p_buf), c_len + cur_la)
                hf, self.text_st = eng._run_text_step(
                    self.p_buf[:win_end], self.l_buf[:win_end], self.b_buf[:win_end], c_len, self.speed, self.text_st
                )
                new_h_frames.append(hf)
                self.p_buf, self.l_buf, self.b_buf = self.p_buf[c_len:], self.l_buf[c_len:], self.b_buf[c_len:]
                self.committed_phonemes += c_len
            if new_h_frames:
                self.h_frame_buf = np.concatenate([self.h_frame_buf, *new_h_frames], axis=1)
            if self._fp_la > 0:
                self.h_frame_buf = np.concatenate(
                    [self.h_frame_buf, np.zeros((1, self._fp_la, self._D), dtype=np.float32)], axis=1
                )
            yield from self._drain_frame_and_vocoder(is_final=True)

    def push_phonemes(self, phoneme_ids: list, lang_ids: list, boundary_ids: list):
        if phoneme_ids:
            self.p_buf.extend(phoneme_ids)
            self.l_buf.extend(lang_ids)
            self.b_buf.extend(boundary_ids)
        yield from self._advance(is_final=False)

    def patch_phonemes(self, from_global_idx: int, phoneme_ids: list, lang_ids: list, boundary_ids: list):
        """修改仍在未提交前瞻缓冲中的音素；若 from_global_idx < committed_phonemes，已提交部分保持不动。"""
        skip = 0
        if from_global_idx < self.committed_phonemes:
            skip = self.committed_phonemes - from_global_idx
            self.patches_clipped += 1
            from_global_idx = self.committed_phonemes
        local_idx = from_global_idx - self.committed_phonemes
        if 0 <= local_idx <= len(self.p_buf):
            del self.p_buf[local_idx:]
            del self.l_buf[local_idx:]
            del self.b_buf[local_idx:]
        if skip < len(phoneme_ids):
            self.p_buf.extend(phoneme_ids[skip:])
            self.l_buf.extend(lang_ids[skip:])
            self.b_buf.extend(boundary_ids[skip:])
        self.patches_applied += 1
        yield from self._advance(is_final=False)

    def _apply_fe_updates(self, updates: list):
        for op in updates:
            if op[0] == "append":
                toks = op[1]
                if toks:
                    yield from self.push_phonemes(
                        [t[0] for t in toks], [t[1] for t in toks], [t[2] for t in toks]
                    )
            else:
                _, from_idx, toks = op
                yield from self.patch_phonemes(
                    from_idx, [t[0] for t in toks], [t[1] for t in toks], [t[2] for t in toks]
                )

    def push_text(self, text_chunk: str):
        """零延迟推入流式文本（支持逐字推入），自动推测发射音素并在读音变化时向声学缓冲发送补丁。"""
        if self.streaming_fe is None:
            raise RuntimeError("push_text 需要静态词典前端 (LexiconPhonemeFrontend)，请确保存在 onnx_export/lexicon/")
        self.used_text_frontend = True
        updates = self.streaming_fe.push_text(text_chunk, committed_count=self.committed_phonemes)
        yield from self._apply_fe_updates(updates)

    def finish(self):
        if self.used_text_frontend and self.streaming_fe is not None:
            updates = self.streaming_fe.finish(committed_count=self.committed_phonemes)
            yield from self._apply_fe_updates(updates)
        yield from self._advance(is_final=True)

    @property
    def stats(self) -> dict:
        fe_clipped = self.streaming_fe.patches_clipped if self.streaming_fe is not None else 0
        spec_emits = self.streaming_fe.speculative_emits if self.streaming_fe is not None else 0
        return {
            "total_phonemes": self.total_phonemes,
            "committed_phonemes": self.committed_phonemes,
            "uncommitted_phonemes": len(self.p_buf),
            "speculative_emits": spec_emits,
            "patches_applied": self.patches_applied,
            "patches_clipped_by_commit": self.patches_clipped + fe_clipped,
        }


class AetherONNXStreamingEngine:
    def __init__(
        self,
        onnx_dir: Path,
        use_int8: bool = False,
        use_vocoder: bool = True,
        num_threads: int = 2,
        frontend_mode: str = "auto",
        lexicon_dir: Path = None,
    ):
        self.onnx_dir = Path(onnx_dir).expanduser().resolve()
        self.meta = json.loads((self.onnx_dir / "onnx_meta.json").read_text(encoding="utf-8"))
        self.sample_rate = int(self.meta["sample_rate"])
        self.default_speed = float(self.meta.get("default_speed", 1.0))
        self.n_fft = int(self.meta["n_fft"])
        self.hop_length = int(self.meta["hop_length"])
        self.n_mels = int(self.meta["n_mels"])
        self.mel_mean = np.asarray(self.meta["mel_mean"], dtype=np.float32).reshape(1, self.n_mels, 1)
        self.ac_cfg = self.meta["streaming"]["acoustic"]
        self.voc_cfg = self.meta["streaming"].get("vocoder") if use_vocoder else None
        self.frontend = _load_frontend(
            self.onnx_dir,
            self.meta.get("vocab"),
            frontend_mode,
            lexicon_dir,
            default_lang=self.meta.get("language", "bilingual"),
        )

        text_path = _resolve_model(self.onnx_dir, "text_step", use_int8)
        frame_path = _resolve_model(self.onnx_dir, "frame_step", use_int8)
        is_w8a32, self.quantization_label = _quant_info_from_meta(self.meta, use_int8, text_path)
        self.text_sess = _create_session(text_path, num_threads, is_w8a32=is_w8a32)
        self.frame_sess = _create_session(frame_path, num_threads, is_w8a32=is_w8a32)
        self.voc_sess = (
            _create_session(_resolve_model(self.onnx_dir, "vocoder_step", use_int8), num_threads, is_w8a32=is_w8a32)
            if self.voc_cfg is not None
            else None
        )

    def create_session(self, speed: float = 1.0, apply_default_speed: bool = True) -> AetherONNXStreamingSession:
        return AetherONNXStreamingSession(self, speed=speed, apply_default_speed=apply_default_speed)

    def _init_states(self):
        ac = self.ac_cfg
        D, nL, H, dh, W = ac["d_model"], ac["n_layers"], ac["n_heads"], ac["head_dim"], ac["window_size"]
        text_st = {"past_len": np.array([0], dtype=np.int64)}
        for i in range(nL):
            text_st[f"k_cache_{i}"] = np.zeros((1, H, W, dh), dtype=np.float32)
            text_st[f"v_cache_{i}"] = np.zeros((1, H, W, dh), dtype=np.float32)
            text_st[f"conv_cache_{i}"] = np.zeros((1, D, ac["conv_pad"]), dtype=np.float32)
        for i, p in enumerate(ac["dur_pads"]):
            text_st[f"dur_cache_{i}"] = np.zeros((1, D, p), dtype=np.float32)

        frame_st = {}
        for prefix, key in (("f0_cache", "f0_pads"), ("energy_cache", "energy_pads"), ("fdec_cache", "fdec_pads")):
            for i, p in enumerate(ac[key]):
                frame_st[f"{prefix}_{i}"] = np.zeros((1, D, p), dtype=np.float32)

        voc_st = None
        if self.voc_cfg is not None:
            vc = self.voc_cfg
            vd = vc["dim"]
            voc_st = {
                "harm_conv1_cache": np.zeros((1, vd, vc["harm_conv1_pad"]), dtype=np.float32),
                "harm_conv2_cache": np.zeros((1, vd // 2, vc["harm_conv2_pad"]), dtype=np.float32),
                "phi": np.zeros((1, 1), dtype=np.float64),
                "prev_f0": np.full((1, 1), -1.0, dtype=np.float64),
            }
            for i, p in enumerate(vc["block_pads"]):
                voc_st[f"block_cache_{i}"] = np.zeros((1, vd, p), dtype=np.float32)
            voc_in_names = {inp.name for inp in self.voc_sess.get_inputs()} if self.voc_sess is not None else set()
            if vc.get("has_noise_pos", False) or ("noise_pos" in voc_in_names):
                voc_st["noise_pos"] = np.array([0], dtype=np.int64)
        return text_st, frame_st, voc_st

    def _run_text_step(self, p_win, l_win, b_win, commit_len: int, speed: float, text_st: dict):
        feed = {
            "phoneme_ids": np.asarray([p_win], dtype=np.int64),
            "lang_ids": np.asarray([l_win], dtype=np.int64),
            "boundary_ids": np.asarray([b_win], dtype=np.int64),
            "commit_len": np.asarray([commit_len], dtype=np.int64),
            "speed": np.asarray([speed], dtype=np.float32),
            **text_st,
        }
        outs = self.text_sess.run(None, feed)
        out_names = [o.name for o in self.text_sess.get_outputs()]
        h_frame = outs[0]
        new_st = {}
        for name, val in zip(out_names[2:], outs[2:]):
            new_st[name[4:] if name.startswith("new_") else name] = val
        return h_frame, new_st

    def _run_frame_step(self, h_frame_win: np.ndarray, frame_st: dict):
        outs = self.frame_sess.run(None, {"h_frame_win": h_frame_win, **frame_st})
        out_names = [o.name for o in self.frame_sess.get_outputs()]
        mel = outs[0]
        new_st = {}
        for name, val in zip(out_names[1:], outs[1:]):
            new_st[name[4:] if name.startswith("new_") else name] = val
        return mel, new_st

    def _run_vocoder_step(self, mel_win: np.ndarray, voc_st: dict):
        outs = self.voc_sess.run(None, {"mel_win": mel_win, **voc_st})
        out_names = [o.name for o in self.voc_sess.get_outputs()]
        time_frames = outs[0].squeeze(0)
        new_st = {}
        for name, val in zip(out_names[1:], outs[1:]):
            new_st[name[4:] if name.startswith("new_") else name] = val
        return time_frames, new_st

    def stream_synthesize_ids(
        self,
        phoneme_ids: list,
        lang_ids: list,
        boundary_ids: list,
        speed: float = 1.0,
        apply_default_speed: bool = False,
    ):
        """流式生成器：逐块产出生效音频分片 (wav_chunk, mel_chunk, is_final)。"""
        sess = self.create_session(speed=speed, apply_default_speed=apply_default_speed)
        C = self.ac_cfg["chunk_size"]
        T = len(phoneme_ids)
        for pos in range(0, T, C):
            yield from sess.push_phonemes(
                phoneme_ids[pos : pos + C],
                lang_ids[pos : pos + C],
                boundary_ids[pos : pos + C],
            )
        yield from sess.finish()

    def synthesize_ids(
        self,
        phoneme_ids: list,
        lang_ids: list,
        boundary_ids: list,
        speed: float = 1.0,
        apply_default_speed: bool = False,
    ):
        t0 = time.perf_counter()
        ttfa_ms = None
        wav_chunks, mel_chunks = [], []
        for wc, mc, _ in self.stream_synthesize_ids(
            phoneme_ids, lang_ids, boundary_ids, speed=speed, apply_default_speed=apply_default_speed
        ):
            if mc.shape[-1] > 0:
                mel_chunks.append(mc)
            if wc.size > 0:
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                wav_chunks.append(wc)
        total_sec = time.perf_counter() - t0
        wav = np.concatenate(wav_chunks) if wav_chunks else np.zeros(0, dtype=np.float32)
        mel = np.concatenate(mel_chunks, axis=2) if mel_chunks else np.zeros((1, self.n_mels, 0), dtype=np.float32)
        audio_sec = max(len(wav) / float(self.sample_rate), 1e-6)
        stats = {
            "n_phonemes": len(phoneme_ids),
            "n_frames": int(mel.shape[-1]),
            "n_chunks": len(wav_chunks),
            "audio_sec": audio_sec,
            "ttfa_ms": ttfa_ms if ttfa_ms is not None else total_sec * 1000.0,
            "total_ms": total_sec * 1000.0,
            "rtf": total_sec / audio_sec,
        }
        return wav, mel, stats

    def synthesize(self, text: str, speed: float = 1.0, stream_chars: int = 0):
        if stream_chars > 0 and isinstance(self.frontend, LexiconPhonemeFrontend):
            t0 = time.perf_counter()
            ttfa_ms = None
            first_audio_char = -1
            wav_chunks, mel_chunks = [], []
            sess = self.create_session(speed=speed, apply_default_speed=True)
            for i in range(0, len(text), stream_chars):
                piece = text[i : i + stream_chars]
                for wc, mc, _ in sess.push_text(piece):
                    if mc.shape[-1] > 0:
                        mel_chunks.append(mc)
                    if wc.size > 0:
                        if ttfa_ms is None:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                            first_audio_char = min(len(text), i + stream_chars)
                        wav_chunks.append(wc)
            for wc, mc, _ in sess.finish():
                if mc.shape[-1] > 0:
                    mel_chunks.append(mc)
                if wc.size > 0:
                    if ttfa_ms is None:
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                    wav_chunks.append(wc)
            total_sec = time.perf_counter() - t0
            wav = np.concatenate(wav_chunks) if wav_chunks else np.zeros(0, dtype=np.float32)
            mel = np.concatenate(mel_chunks, axis=2) if mel_chunks else np.zeros((1, self.n_mels, 0), dtype=np.float32)
            audio_sec = max(len(wav) / float(self.sample_rate), 1e-6)
            s = sess.stats
            stats = {
                "n_phonemes": s["total_phonemes"],
                "n_frames": int(mel.shape[-1]),
                "n_chunks": len(wav_chunks),
                "audio_sec": audio_sec,
                "ttfa_ms": ttfa_ms if ttfa_ms is not None else total_sec * 1000.0,
                "total_ms": total_sec * 1000.0,
                "rtf": total_sec / audio_sec,
                "patches_applied": s["patches_applied"],
                "patches_clipped": s["patches_clipped_by_commit"],
                "first_audio_char": first_audio_char,
            }
            return wav, mel, stats

        pids, lids, bids = self.frontend.text_to_ids(text)
        return self.synthesize_ids(pids, lids, bids, speed=speed, apply_default_speed=True)


def main():
    ap = argparse.ArgumentParser(description="AetherTTS 轻量纯 CPU ONNX Runtime Python 推理脚本（零 jieba/pypinyin 依赖）")
    ap.add_argument("--onnx-dir", default="./onnx_export", help="包含 .onnx、onnx_meta.json 与 lexicon/ 的目录")
    ap.add_argument("--mode", default="offline", choices=["offline", "streaming"], help="推理模式: offline 或 streaming")
    ap.add_argument("--text", required=True, help="待合成的中/英/混读文本")
    ap.add_argument("--out", default="output.wav", help="输出 WAV 文件路径")
    ap.add_argument("--speed", type=float, default=1.0, help="语速倍率（>1 变快，<1 变慢）")
    ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime CPU 线程数（嵌入式目标默认 2）")
    ap.add_argument("--int8", "--w8a32", dest="int8", action="store_true", help="优先加载 *.w8a32.onnx / *.int8.onnx 量化模型（支持 W8A32 QAD）")
    ap.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "w8a32", "int8", "fp32"],
        help="精度选择: auto (与 --int8/--w8a32 联动，否则优先已导出的 W8A32/INT8) / w8a32 / int8 / fp32",
    )
    ap.add_argument("--frontend", default="auto", choices=["auto", "lexicon", "legacy"],
                    help="前端模式: auto (优先零依赖静态词典) / lexicon / legacy (jieba+pypinyin)")
    ap.add_argument("--stream-chars", type=int, default=0,
                    help="流式模拟: 每次向零延迟推测式前端推入 N 个字符 (0=整句, 1=逐字模拟 LLM)")
    ap.add_argument("--native", action="store_true",
                    help="直接调用原生 C++17 libaethertts_c_api 动态库 (需先编译 cpp/build)")
    args = ap.parse_args()

    onnx_dir = Path(args.onnx_dir).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()

    if args.precision == "fp32":
        use_int8 = False
    elif args.precision in ("w8a32", "int8") or args.int8:
        use_int8 = True
    else:
        # auto: 若命令行未显式传 --int8，保持历史默认（FP32，若无 FP32 则自动回退到量化模型）
        stem0 = "text_step" if args.mode == "streaming" else "acoustic"
        use_int8 = (not (onnx_dir / f"{stem0}.onnx").exists()) and (
            (onnx_dir / f"{stem0}.int8.onnx").exists() or (onnx_dir / f"{stem0}.w8a32.onnx").exists()
        )

    if args.native:
        from bindings.python.aethertts_native import NativeAetherEngine

        with NativeAetherEngine(model_dir=str(onnx_dir), use_int8=use_int8, num_threads=args.threads) as eng:
            with eng.create_stream(speed=args.speed) as st:
                wav_list = []
                n_chunks = 0
                first_char = -1

                def _cb(samples, _is_final):
                    nonlocal n_chunks
                    if samples:
                        wav_list.extend(samples)
                        n_chunks += 1
                    return True

                if args.stream_chars > 0:
                    for i in range(0, len(args.text), args.stream_chars):
                        st.push_text(args.text[i : i + args.stream_chars], on_chunk=_cb)
                        if first_char < 0 and wav_list:
                            first_char = min(len(args.text), i + args.stream_chars)
                else:
                    st.push_text(args.text, on_chunk=_cb)
                st.finish(on_chunk=_cb)
                s = st.stats()
                wav_arr = np.asarray(wav_list, dtype=np.float32)
                save_wav(out_path, wav_arr, eng.sample_rate)
                dur = max(len(wav_arr) / float(eng.sample_rate), 1e-6)
                extra = f" | first_audio_at_char={first_char}" if first_char > 0 else ""
                q_str = eng.quantization_scheme.upper()
                print(
                    f"[Native C++ Streaming ONNX | {q_str}] phonemes={s.total_phonemes} | frames={s.total_frames} | "
                    f"chunks={n_chunks} | audio={dur:.2f}s | TTFA={s.ttfa_ms:.1f}ms | total={s.total_ms:.1f}ms | "
                    f"RTF={(s.total_ms / 1000.0) / dur:.3f} | patches={s.patches_applied}{extra} -> {out_path}"
                )
        return

    if args.mode == "offline":
        engine = AetherONNXOfflineEngine(
            onnx_dir, use_int8=use_int8, num_threads=args.threads, frontend_mode=args.frontend
        )
        wav, _, _, st = engine.synthesize(args.text, speed=args.speed)
        save_wav(out_path, wav, engine.sample_rate)
        print(
            f"[Offline ONNX | {engine.quantization_label}] phonemes={st['n_phonemes']} | frames={st['n_frames']} | audio={st['audio_sec']:.2f}s | "
            f"acoustic={st['acoustic_ms']:.1f}ms + vocoder={st['vocoder_ms']:.1f}ms = {st['total_ms']:.1f}ms | "
            f"RTF={st['rtf']:.3f} -> {out_path}"
        )
    else:
        engine = AetherONNXStreamingEngine(
            onnx_dir, use_int8=use_int8, num_threads=args.threads, frontend_mode=args.frontend
        )
        wav, _, st = engine.synthesize(args.text, speed=args.speed, stream_chars=args.stream_chars)
        save_wav(out_path, wav, engine.sample_rate)
        extra = ""
        if "patches_applied" in st:
            extra = (
                f" | patches={st['patches_applied']} (clipped={st['patches_clipped']})"
                f" | first_audio_at_char={st['first_audio_char']}"
            )
        print(
            f"[Streaming ONNX | {engine.quantization_label}] phonemes={st['n_phonemes']} | frames={st['n_frames']} | chunks={st['n_chunks']} | "
            f"audio={st['audio_sec']:.2f}s | TTFA={st['ttfa_ms']:.1f}ms | total={st['total_ms']:.1f}ms | "
            f"RTF={st['rtf']:.3f}{extra} -> {out_path}"
        )


if __name__ == "__main__":
    main()

