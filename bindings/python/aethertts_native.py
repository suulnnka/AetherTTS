#!/usr/bin/env python3
"""
AetherTTS 原生 C ABI Python 绑定（仅依赖 Python 标准库 ctypes）。

推理期完全无需安装 jieba / pypinyin / g2p_en / onnxruntime-python / torch / numpy，
直接通过 libaethertts_c_api (.so / .dylib / .dll) 调用 C++17 流式引擎，
支持零延迟推测式流式文本推入 (push_text) 与未提交前瞻音素补丁 (patch_phonemes)。
"""
import array
import ctypes
import json
import os
import platform
import struct
import wave
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Sequence, Tuple


def _default_lib_names() -> List[str]:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return ["aethertts_c_api.dll", "libaethertts_c_api.dll"]
    if sys_name == "darwin":
        return ["libaethertts_c_api.dylib"]
    return ["libaethertts_c_api.so"]


def find_native_library(explicit_path: Optional[str] = None) -> Path:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if p.exists():
            return p
        raise FileNotFoundError(f"AetherTTS native library not found: {p}")

    env_p = os.environ.get("AETHERTTS_LIB")
    if env_p and Path(env_p).exists():
        return Path(env_p).resolve()

    repo_root = Path(__file__).resolve().parent.parent.parent
    search_dirs = [
        repo_root / "cpp" / "build",
        repo_root / "cpp" / "build" / "Release",
        repo_root / "build",
        Path.cwd(),
    ]
    for d in search_dirs:
        for name in _default_lib_names():
            cand = d / name
            if cand.exists():
                return cand
    raise FileNotFoundError(
        "未找到 libaethertts_c_api 动态库。请先编译 C++ 核心：\n"
        "  cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=/path/to/ort\n"
        "  cmake --build cpp/build -j"
    )


class _AetherTtsConfig(ctypes.Structure):
    _fields_ = [
        ("model_dir", ctypes.c_char_p),
        ("lexicon_dir", ctypes.c_char_p),
        ("use_int8", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("provider", ctypes.c_char_p),
    ]


class _AetherTtsAudio(ctypes.Structure):
    _fields_ = [
        ("samples", ctypes.POINTER(ctypes.c_float)),
        ("n_samples", ctypes.c_int32),
        ("sample_rate", ctypes.c_int32),
    ]


class AetherTtsStreamStats(ctypes.Structure):
    _fields_ = [
        ("total_phonemes", ctypes.c_int64),
        ("committed_phonemes", ctypes.c_int64),
        ("uncommitted_phonemes", ctypes.c_int64),
        ("total_frames", ctypes.c_int64),
        ("total_samples", ctypes.c_int64),
        ("speculative_emits", ctypes.c_int64),
        ("patches_applied", ctypes.c_int64),
        ("patches_clipped_by_commit", ctypes.c_int64),
        ("ttfa_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
    ]


_AUDIO_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_void_p,
)


def _bind_lib(lib: ctypes.CDLL):
    lib.AetherTtsDefaultConfig.argtypes = [ctypes.POINTER(_AetherTtsConfig)]
    lib.AetherTtsDefaultConfig.restype = None

    lib.AetherTtsCreateEngine.argtypes = [ctypes.POINTER(_AetherTtsConfig)]
    lib.AetherTtsCreateEngine.restype = ctypes.c_void_p

    lib.AetherTtsDestroyEngine.argtypes = [ctypes.c_void_p]
    lib.AetherTtsDestroyEngine.restype = None

    lib.AetherTtsGetSampleRate.argtypes = [ctypes.c_void_p]
    lib.AetherTtsGetSampleRate.restype = ctypes.c_int32

    lib.AetherTtsGetChunkSize.argtypes = [ctypes.c_void_p]
    lib.AetherTtsGetChunkSize.restype = ctypes.c_int32

    lib.AetherTtsGetLookahead.argtypes = [ctypes.c_void_p]
    lib.AetherTtsGetLookahead.restype = ctypes.c_int32

    if hasattr(lib, "AetherTtsGetQuantizationScheme"):
        lib.AetherTtsGetQuantizationScheme.argtypes = [ctypes.c_void_p]
        lib.AetherTtsGetQuantizationScheme.restype = ctypes.c_char_p

    lib.AetherTtsSynthesize.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
    lib.AetherTtsSynthesize.restype = ctypes.POINTER(_AetherTtsAudio)

    lib.AetherTtsDestroyAudio.argtypes = [ctypes.POINTER(_AetherTtsAudio)]
    lib.AetherTtsDestroyAudio.restype = None

    lib.AetherTtsCreateStream.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.AetherTtsCreateStream.restype = ctypes.c_void_p

    lib.AetherTtsDestroyStream.argtypes = [ctypes.c_void_p]
    lib.AetherTtsDestroyStream.restype = None

    lib.AetherTtsStreamReset.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.AetherTtsStreamReset.restype = None

    lib.AetherTtsStreamPushText.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        _AUDIO_CB_TYPE,
        ctypes.c_void_p,
    ]
    lib.AetherTtsStreamPushText.restype = ctypes.c_int32

    lib.AetherTtsStreamFinish.argtypes = [
        ctypes.c_void_p,
        _AUDIO_CB_TYPE,
        ctypes.c_void_p,
    ]
    lib.AetherTtsStreamFinish.restype = ctypes.c_int32

    lib.AetherTtsStreamPushPhonemes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        _AUDIO_CB_TYPE,
        ctypes.c_void_p,
    ]
    lib.AetherTtsStreamPushPhonemes.restype = ctypes.c_int32

    lib.AetherTtsStreamPatchPhonemes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        _AUDIO_CB_TYPE,
        ctypes.c_void_p,
    ]
    lib.AetherTtsStreamPatchPhonemes.restype = ctypes.c_int32

    lib.AetherTtsStreamGetStats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AetherTtsStreamStats),
    ]
    lib.AetherTtsStreamGetStats.restype = None

    lib.AetherTtsLastError.argtypes = []
    lib.AetherTtsLastError.restype = ctypes.c_char_p

    if hasattr(lib, "AetherTtsTextToPhonemes"):  # 仅前端：文本 -> 音素（需 a10 之后的原生库）
        lib.AetherTtsTextToPhonemes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.AetherTtsTextToPhonemes.restype = ctypes.c_int32
    if hasattr(lib, "AetherTtsGetLanguage"):
        lib.AetherTtsGetLanguage.argtypes = [ctypes.c_void_p]
        lib.AetherTtsGetLanguage.restype = ctypes.c_char_p


class NativeAetherStream:
    """双向流式会话：支持逐字/逐 token 推入文本并实时回调 float32 音频分片。"""

    def __init__(self, engine: "NativeAetherEngine", speed: float = 1.0):
        self._engine = engine
        self._lib = engine._lib
        self._handle = self._lib.AetherTtsCreateStream(engine._handle, ctypes.c_float(speed))
        if not self._handle:
            raise RuntimeError(self._engine._last_error() or "Failed to create native stream")

    def close(self):
        if self._handle:
            self._lib.AetherTtsDestroyStream(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def reset(self, speed: float = 1.0):
        self._lib.AetherTtsStreamReset(self._handle, ctypes.c_float(speed))

    def _wrap_cb(
        self,
        on_chunk: Optional[Callable[[List[float], bool], Optional[bool]]] = None,
        on_chunk_bytes: Optional[Callable[[bytes, bool], Optional[bool]]] = None,
    ):
        """把 C 回调包成 Python 回调。on_chunk_bytes 收到 float32 小端裸数据（零拷贝，服务端用 numpy 直接转），
        返回 False 表示取消合成；两者都为空时按 List[float] 收集到 chunks。"""
        chunks: List[List[float]] = []

        @_AUDIO_CB_TYPE
        def _c_cb(samples_ptr, n_samples, is_final, _ud):
            if on_chunk_bytes is not None:
                data = ctypes.string_at(samples_ptr, n_samples * 4) if (samples_ptr and n_samples > 0) else b""
                res = on_chunk_bytes(data, bool(is_final))
                return 0 if res is False else 1
            if samples_ptr and n_samples > 0:
                vals = array.array("f")
                vals.frombytes(ctypes.string_at(samples_ptr, n_samples * 4))
                if on_chunk is not None:
                    res = on_chunk(vals.tolist(), bool(is_final))
                    return 0 if res is False else 1
                chunks.append(vals.tolist())
            elif on_chunk is not None:
                res = on_chunk([], bool(is_final))
                return 0 if res is False else 1
            return 1

        return _c_cb, chunks

    def push_text(
        self,
        text: str,
        on_chunk: Optional[Callable[[List[float], bool], Optional[bool]]] = None,
        on_chunk_bytes: Optional[Callable[[bytes, bool], Optional[bool]]] = None,
    ) -> List[List[float]]:
        c_cb, chunks = self._wrap_cb(on_chunk, on_chunk_bytes)
        rc = self._lib.AetherTtsStreamPushText(self._handle, text.encode("utf-8"), c_cb, None)
        if rc != 0:
            raise RuntimeError(self._engine._last_error() or "AetherTtsStreamPushText failed")
        return chunks

    def finish(
        self,
        on_chunk: Optional[Callable[[List[float], bool], Optional[bool]]] = None,
        on_chunk_bytes: Optional[Callable[[bytes, bool], Optional[bool]]] = None,
    ) -> List[List[float]]:
        c_cb, chunks = self._wrap_cb(on_chunk, on_chunk_bytes)
        rc = self._lib.AetherTtsStreamFinish(self._handle, c_cb, None)
        if rc != 0:
            raise RuntimeError(self._engine._last_error() or "AetherTtsStreamFinish failed")
        return chunks

    def push_phonemes(
        self,
        phoneme_ids: Sequence[int],
        lang_ids: Sequence[int],
        boundary_ids: Sequence[int],
        on_chunk: Optional[Callable[[List[float], bool], Optional[bool]]] = None,
    ) -> List[List[float]]:
        n = len(phoneme_ids)
        arr_t = ctypes.c_int64 * n
        c_cb, chunks = self._wrap_cb(on_chunk)
        rc = self._lib.AetherTtsStreamPushPhonemes(
            self._handle, arr_t(*phoneme_ids), arr_t(*lang_ids), arr_t(*boundary_ids), n, c_cb, None
        )
        if rc != 0:
            raise RuntimeError(self._engine._last_error() or "AetherTtsStreamPushPhonemes failed")
        return chunks

    def patch_phonemes(
        self,
        from_global_idx: int,
        phoneme_ids: Sequence[int],
        lang_ids: Sequence[int],
        boundary_ids: Sequence[int],
        on_chunk: Optional[Callable[[List[float], bool], Optional[bool]]] = None,
    ) -> List[List[float]]:
        n = len(phoneme_ids)
        arr_t = ctypes.c_int64 * n
        c_cb, chunks = self._wrap_cb(on_chunk)
        rc = self._lib.AetherTtsStreamPatchPhonemes(
            self._handle,
            ctypes.c_int64(from_global_idx),
            arr_t(*phoneme_ids),
            arr_t(*lang_ids),
            arr_t(*boundary_ids),
            n,
            c_cb,
            None,
        )
        if rc != 0:
            raise RuntimeError(self._engine._last_error() or "AetherTtsStreamPatchPhonemes failed")
        return chunks

    def stats(self) -> AetherTtsStreamStats:
        s = AetherTtsStreamStats()
        self._lib.AetherTtsStreamGetStats(self._handle, ctypes.byref(s))
        return s


class NativeAetherEngine:
    """线程安全可复用的原生 C++17 ONNX 引擎包装器（零 Python 前端/推理依赖）。"""

    def __init__(
        self,
        model_dir: str = "./onnx_export",
        lexicon_dir: Optional[str] = None,
        use_int8: bool = True,
        num_threads: int = 2,
        provider: str = "cpu",
        lib_path: Optional[str] = None,
        w8a8: bool = False,
    ):
        self.lib_path = find_native_library(lib_path)
        self._lib = ctypes.CDLL(str(self.lib_path))
        _bind_lib(self._lib)

        cfg = _AetherTtsConfig()
        self._lib.AetherTtsDefaultConfig(ctypes.byref(cfg))
        self._model_dir_b = str(Path(model_dir).expanduser().resolve()).encode("utf-8")
        self._lex_dir_b = (
            str(Path(lexicon_dir).expanduser().resolve()).encode("utf-8") if lexicon_dir else None
        )
        self._provider_b = provider.encode("utf-8")
        cfg.model_dir = self._model_dir_b
        cfg.lexicon_dir = self._lex_dir_b
        cfg.use_int8 = 2 if w8a8 else (1 if use_int8 else 0)  # 0 FP32 / 1 W8A32 / 2 W8A8
        cfg.num_threads = int(num_threads)
        cfg.provider = self._provider_b

        self._handle = self._lib.AetherTtsCreateEngine(ctypes.byref(cfg))
        if not self._handle:
            raise RuntimeError(self._last_error() or "Failed to create NativeAetherEngine")

        self.sample_rate = int(self._lib.AetherTtsGetSampleRate(self._handle))
        self.chunk_size = int(self._lib.AetherTtsGetChunkSize(self._handle))
        self.lookahead = int(self._lib.AetherTtsGetLookahead(self._handle))
        if hasattr(self._lib, "AetherTtsGetQuantizationScheme"):
            raw_q = self._lib.AetherTtsGetQuantizationScheme(self._handle)
            self.quantization_scheme = raw_q.decode("utf-8", errors="replace") if raw_q else "fp32"
        else:
            self.quantization_scheme = "int8" if use_int8 else "fp32"
        if w8a8 and (not hasattr(self._lib, "AetherTtsGetQuantizationScheme") or self.quantization_scheme in ("w8a32", "w8a32_qad")):
            self.close()  # 旧版原生库把 use_int8=2 当作普通 INT8（W8A32）处理
            raise RuntimeError("当前 libaethertts_c_api 不支持 W8A8，请重新编译 cpp/")
        meta_path = Path(self._model_dir_b.decode("utf-8")) / "onnx_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.vocab = list(self.meta.get("vocab") or [])
        if hasattr(self._lib, "AetherTtsGetLanguage"):
            raw_lang = self._lib.AetherTtsGetLanguage(self._handle)
            self.language = raw_lang.decode("utf-8", errors="replace") if raw_lang else "bilingual"
        else:
            self.language = str(self.meta.get("language") or "bilingual")

    def text_to_tokens(self, text: str) -> List[Tuple[int, int, int]]:
        """原生 C++ 前端：文本 -> [(phoneme_id, lang_id, boundary_id), ...]（含 <bos>/<eos>，不跑模型）。"""
        if not hasattr(self._lib, "AetherTtsTextToPhonemes"):
            raise RuntimeError("当前 libaethertts_c_api 不含 AetherTtsTextToPhonemes，请重新编译 cpp/")
        cap = max(16, len(text.encode("utf-8")) * 8 + 2)
        p = (ctypes.c_int64 * cap)()
        l = (ctypes.c_int64 * cap)()
        b = (ctypes.c_int64 * cap)()
        n = self._lib.AetherTtsTextToPhonemes(self._handle, text.encode("utf-8"), cap, p, l, b)
        if n < 0:
            raise RuntimeError(self._last_error() or "AetherTtsTextToPhonemes failed")
        if n > cap:
            p = (ctypes.c_int64 * n)()
            l = (ctypes.c_int64 * n)()
            b = (ctypes.c_int64 * n)()
            n = self._lib.AetherTtsTextToPhonemes(self._handle, text.encode("utf-8"), n, p, l, b)
        return [(p[i], l[i], b[i]) for i in range(n)]

    def iter_stream(self, text: str, speed: float = 1.0, push_chars: int = 1) -> Iterator[bytes]:
        """纯流式生成器：按 push_chars 个字符一组推入文本，边合成边产出 float32 小端裸音频块。

        生成器被关闭（客户端断开）时流随之销毁，C++ 侧不再继续推理。
        """
        with self.create_stream(speed=speed) as st:
            queue: List[bytes] = []
            state = {"cancel": False}

            def _cb(data: bytes, _is_final: bool) -> bool:
                if data:
                    queue.append(data)
                return not state["cancel"]

            step = max(1, int(push_chars))
            for i in range(0, len(text), step):
                if state["cancel"]:
                    return
                try:
                    st.push_text(text[i : i + step], on_chunk_bytes=_cb)
                except RuntimeError:
                    if state["cancel"]:
                        return
                    raise
                while queue:
                    yield queue.pop(0)
            st.finish(on_chunk_bytes=_cb)
            while queue:
                yield queue.pop(0)

    def _last_error(self) -> str:
        raw = self._lib.AetherTtsLastError()
        return raw.decode("utf-8", errors="replace") if raw else ""

    def close(self):
        if getattr(self, "_handle", None):
            self._lib.AetherTtsDestroyEngine(self._handle)
            self._handle = None

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def create_stream(self, speed: float = 1.0) -> NativeAetherStream:
        return NativeAetherStream(self, speed=speed)

    def synthesize(self, text: str, speed: float = 1.0) -> List[float]:
        audio_ptr = self._lib.AetherTtsSynthesize(
            self._handle, text.encode("utf-8"), ctypes.c_float(speed)
        )
        if not audio_ptr:
            raise RuntimeError(self._last_error() or "AetherTtsSynthesize failed")
        try:
            a = audio_ptr.contents
            if not a.samples or a.n_samples <= 0:
                return []
            vals = array.array("f")
            vals.frombytes(ctypes.string_at(a.samples, a.n_samples * 4))
            return vals.tolist()
        finally:
            self._lib.AetherTtsDestroyAudio(audio_ptr)

    def synthesize_bytes(self, text: str, speed: float = 1.0) -> bytes:
        """同 synthesize，但直接返回 float32 小端裸数据（服务端用 numpy.frombuffer 零拷贝转换）。"""
        audio_ptr = self._lib.AetherTtsSynthesize(
            self._handle, text.encode("utf-8"), ctypes.c_float(speed)
        )
        if not audio_ptr:
            raise RuntimeError(self._last_error() or "AetherTtsSynthesize failed")
        try:
            a = audio_ptr.contents
            return ctypes.string_at(a.samples, a.n_samples * 4) if (a.samples and a.n_samples > 0) else b""
        finally:
            self._lib.AetherTtsDestroyAudio(audio_ptr)


def save_wav_stdlib(path: str, samples: Sequence[float], sample_rate: int = 24000):
    """纯标准库写 16-bit PCM WAV（连 numpy / soundfile 也不需要）。"""
    pcm = bytearray()
    for v in samples:
        if v > 1.0:
            v = 1.0
        elif v < -1.0:
            v = -1.0
        pcm += struct.pack("<h", int(round(v * 32767.0)))
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)


def _main():
    import argparse

    ap = argparse.ArgumentParser(description="AetherTTS 原生 C ABI Python 零依赖演示")
    ap.add_argument("--model-dir", default="./onnx_export")
    ap.add_argument("--text", default="你好，请问今天北京银行的行长一会儿见吗？")
    ap.add_argument("--out", default="out_native_py.wav")
    ap.add_argument("--stream-chars", type=int, default=1)
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    with NativeAetherEngine(model_dir=args.model_dir) as eng:
        with eng.create_stream(speed=args.speed) as st:
            wav: List[float] = []
            chunks = 0

            def _cb(samples, _is_final):
                nonlocal chunks
                if samples:
                    wav.extend(samples)
                    chunks += 1
                return True

            if args.stream_chars > 0:
                for i in range(0, len(args.text), args.stream_chars):
                    st.push_text(args.text[i : i + args.stream_chars], on_chunk=_cb)
            else:
                st.push_text(args.text, on_chunk=_cb)
            st.finish(on_chunk=_cb)
            s = st.stats()
            save_wav_stdlib(args.out, wav, eng.sample_rate)
            dur = max(len(wav) / eng.sample_rate, 1e-6)
            print(
                f"[Python Native C-ABI] phonemes={s.total_phonemes} | frames={s.total_frames} | "
                f"chunks={chunks} | audio={dur:.2f}s | TTFA={s.ttfa_ms:.1f}ms | "
                f"total={s.total_ms:.1f}ms | RTF={(s.total_ms/1000.0)/dur:.3f} | "
                f"patches={s.patches_applied} -> {args.out}"
            )


if __name__ == "__main__":
    _main()
