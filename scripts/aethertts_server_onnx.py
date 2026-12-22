#!/usr/bin/env python3
"""
AetherTTS (a10) 网页演示服务 · 原生 C++ 流式引擎版（推理链路不加载 PyTorch / onnxruntime-python）：
浏览器输入文本 -> 本服务合成 -> 浏览器自动播放（边合成边推流、边收边播）。

默认后端为 **Python 绑定 (bindings/python/aethertts_native.py) -> libaethertts_c_api (C++17 流式引擎)**：
加载 scripts/quantize_qad.py 导出的 W8A32-QAD INT8 模型，文本按字符推入零延迟推测式前端，
声学 text_step -> frame_step -> vocoder_step 三段纯流式推理，音频块算出即下发。
未编译原生库时可用 --backend python-ort 退回纯 Python onnxruntime 推理（scripts/infer_onnx.py）。

中英文各自是独立模型目录（中文 ./onnx_export，英文 ./onnx_export_en），网页端可按需选择语种，
也可让服务按文本自动判断（含汉字即中文，否则英文）。

    GET  /               网页端 (web/index.html)
    GET  /api/info       {"sample_rate", "arch_tag", "device", "backend", "max_chars", "speed_range",
                          "languages", "default_language", "options"}
    POST /api/tts        {"text", "speed", "lang"?: "zh"|"en", "backend"?, "precision"?}
                        -> 流式返回裸 PCM (audio/pcm; format=s16le; 单声道)
    POST /api/tts/wav    同上 -> 合成完毕后返回完整 WAV (PCM_16)

用法：
    # 1) 先导出中英文模型（默认即 W8A32-QAD INT8）
    python scripts/quantize_qad.py --root ./aethertts_exp --dataset bznsyp   --profile full_quality --out-dir ./onnx_export
    python scripts/quantize_qad.py --root ./aethertts_exp --dataset ljspeech --profile full_quality --out-dir ./onnx_export_en

    # 2) 编译原生库（见 bindings/README.md），启动服务（CPU 2 线程；INT8 QAD；逐字符推入纯流式）
    python scripts/aethertts_server_onnx.py                                  # http://127.0.0.1:8001
    python scripts/aethertts_server_onnx.py --host 0.0.0.0 --threads 4
    python scripts/aethertts_server_onnx.py --backend python-ort              # 未编译原生库时的纯 Python 推理
    python scripts/aethertts_server_onnx.py --with-python-ort --with-pytorch  # 额外提供对比后端（选中时才加载）

默认只监听 127.0.0.1；--host 0.0.0.0 可供局域网 / WSL 宿主机浏览器访问（无鉴权，请勿直接暴露到公网）。
"""
import argparse
import json
import re
import sys
import threading
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import tts_http

MODEL_STEMS = {"streaming": ("text_step", "frame_step", "vocoder_step"), "offline": ("acoustic", "vocoder")}
BACKEND_LABELS = {"native": "C++ 流式引擎", "streaming": "Python-ORT 三段流式", "offline": "Python-ORT 离线两段式", "pytorch": "PyTorch"}
QUANT_SUFFIXES = (".w8a32.onnx", ".int8.onnx")
LANGUAGE_LABELS = {"zh": "中文", "en": "English"}
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _quant_precision_id(meta: dict, onnx_dir: Path, mode: str) -> str:
    q_meta = meta.get("quantization") or {}
    scheme = str(q_meta.get("scheme", "")).lower()
    is_qad = bool(q_meta.get("qad", False))
    has_w8_file = any((onnx_dir / f"{stem}.w8a32.onnx").exists() for stem in MODEL_STEMS[mode])
    if scheme == "w8a32" or has_w8_file:
        return "w8a32_qad" if is_qad else "w8a32"
    return "int8"


def _has_quant_models(onnx_dir: Path, mode: str) -> bool:
    return all(any((onnx_dir / f"{stem}{suf}").exists() for suf in QUANT_SUFFIXES) for stem in MODEL_STEMS[mode])


def _has_fp32_models(onnx_dir: Path, mode: str) -> bool:
    return all((onnx_dir / f"{stem}.onnx").exists() for stem in MODEL_STEMS[mode])


def _w8a8_capable(meta: dict, onnx_dir: Path) -> bool:
    """W8A8 依赖 W8A32 导出的 INT8 图（int8 权重 + DequantizeLinear，激活由运行时动态量化）。"""
    q_meta = meta.get("quantization") or {}
    scheme = str(q_meta.get("scheme", "")).lower()
    return scheme == "w8a32" or any((onnx_dir / f"{stem}.w8a32.onnx").exists() for stem in MODEL_STEMS["streaming"])


def _fmt_precision(precision: str) -> str:
    return precision.replace("_", "-").upper()


def _scheme_to_precision(scheme: str) -> str:
    return {"w8a32_qad": "w8a32_qad", "w8a32": "w8a32", "w8a8_qad": "w8a8", "w8a8": "w8a8", "int8": "int8"}.get(scheme, "fp32")


def _ort_version() -> str:
    """onnxruntime 版本号（只读包元数据，不 import，保持原生链路不加载 onnxruntime-python）。"""
    try:
        from importlib.metadata import version

        v = version("onnxruntime")
        return f"{v} " if v else ""
    except Exception:
        return ""


def detect_language(text: str) -> str:
    """按文本判断语种：含汉字即中文，否则英文。"""
    return "zh" if _CJK_RE.search(text) else "en"


# ==============================================================================
# 原生 C++ 引擎（Python 绑定）：INT8 QAD + 纯流式
# ==============================================================================
class NativeEngine:
    """单个语种模型目录的原生引擎：文本逐字符推入，音频块边算边产出。"""

    def __init__(self, model_dir: Path, num_threads: int = 2, use_int8: bool = True, push_chars: int = 1, lib_path=None, w8a8: bool = False):
        from bindings.python.aethertts_native import NativeAetherEngine

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.engine = NativeAetherEngine(
            model_dir=str(self.model_dir), use_int8=use_int8, num_threads=num_threads, lib_path=lib_path, w8a8=w8a8
        )
        self.sample_rate = self.engine.sample_rate
        self.language = self.engine.language
        self.push_chars = max(1, int(push_chars))
        scheme = self.engine.quantization_scheme
        self.precision = _scheme_to_precision(scheme)
        self.label = f"{_fmt_precision(self.precision)} · {BACKEND_LABELS['native']}"
        self.info = {
            "arch_tag": "a10 · C++17 零延迟推测式流式",
            "device": "cpu",
            "backend": f"Python 绑定 → libaethertts_c_api · onnxruntime {_ort_version()}· {num_threads} 线程 · {self.label}",
        }

    def _check(self, text: str):
        if len(self.engine.text_to_tokens(text)) <= 2:  # 只有 <bos>/<eos>，没有可发音的音素
            raise ValueError("文本中没有可发音的内容")

    def stream(self, text: str, speed: float = 1.0):
        """生成器：逐块产出 float32 波形（每次 push_text 产出的音频立即下发）。"""
        self._check(text)
        for data in self.engine.iter_stream(text, speed, push_chars=self.push_chars):
            if data:
                yield np.frombuffer(data, dtype=np.float32)

    def synthesize(self, text: str, speed: float = 1.0) -> np.ndarray:
        self._check(text)
        return np.frombuffer(self.engine.synthesize_bytes(text, speed), dtype=np.float32)

    def warmup(self):
        sample = "Hello, this is a warm up." if self.language == "en" else "预热。"
        self.synthesize(sample)
        for _ in self.stream(sample):
            pass


# ==============================================================================
# 纯 Python onnxruntime 引擎（未编译原生库时的回退 / 对比后端）
# ==============================================================================
class OnnxEngine:
    """单一（后端, 精度）组合的引擎：把 infer_onnx.py 适配成 tts_http.py 的 Engine 协议。"""

    def __init__(self, onnx_dir, mode: str, use_int8: bool, num_threads: int = 2):
        from scripts.infer_onnx import AetherONNXOfflineEngine, AetherONNXStreamingEngine

        self.mode = mode
        engine_cls = AetherONNXStreamingEngine if mode == "streaming" else AetherONNXOfflineEngine
        self.engine = engine_cls(onnx_dir, use_int8=use_int8, num_threads=num_threads)
        self.sample_rate = self.engine.sample_rate
        self.language = str(self.engine.meta.get("language", "bilingual")).lower()
        meta = self.engine.meta
        voc_cfg = (meta.get("streaming") or {}).get("vocoder") or {}
        # 离线模型整句合成后按流式稳态块长下发，网页端的起播缓冲行为与流式一致
        self.chunk = int(voc_cfg.get("stream_mel_chunk", 16)) * int(meta["hop_length"])
        self.info = {
            "arch_tag": "ONNX", "device": "cpu",
            "backend": f"onnxruntime {self.engine.quantization_label} · {BACKEND_LABELS[mode]}",
        }

    def _ids(self, text: str):
        pids, lids, bids = self.engine.frontend.text_to_ids(text)
        if len(pids) <= 2:  # 只有 <bos>/<eos>，没有可发音的音素
            raise ValueError("文本中没有可发音的内容")
        return pids, lids, bids

    def stream(self, text: str, speed: float = 1.0):
        """生成器：逐块产出 float32 波形。流式后端由三段式 ONNX 边算边出；无有效音素时在首次迭代抛 ValueError。"""
        ids = self._ids(text)
        if self.mode == "streaming":
            for wav, _, _ in self.engine.stream_synthesize_ids(*ids, speed=speed):
                if wav.size > 0:
                    yield wav
        else:
            wav = self.engine.synthesize_ids(*ids, speed=speed)[0]
            for i in range(0, len(wav), self.chunk):
                yield wav[i : i + self.chunk]

    def synthesize(self, text: str, speed: float = 1.0) -> np.ndarray:
        ids = self._ids(text)
        if self.mode == "offline":
            return self.engine.synthesize_ids(*ids, speed=speed)[0]
        chunks = [wav for wav, _, _ in self.engine.stream_synthesize_ids(*ids, speed=speed) if wav.size > 0]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def warmup(self):
        lang = self.language
        sample = "Hello." if lang == "en" else "预热。"
        self.synthesize(sample)
        for _ in self.stream(sample):
            pass


class _PyTorchEngine:
    """--with-pytorch 对比后端：选中时才 import torch（scripts/aethertts_infer.py）。"""

    def __init__(self, pytorch_root: str, device, prefer_qad: bool):
        try:
            import torch  # noqa: F401
            from scripts.aethertts_infer import AetherTTS

            self.tts = AetherTTS(root=pytorch_root, device=device, prefer_qad=prefer_qad)
        except (ImportError, FileNotFoundError, RuntimeError) as e:
            raise RuntimeError(f"加载 PyTorch 后端失败（--pytorch-root {pytorch_root}）: {e}") from e
        self.sample_rate = self.tts.sample_rate
        self.language = "zh"
        self.info = {"arch_tag": self.tts.arch_tag, "device": str(self.tts.device), "backend": f"PyTorch · {self.tts.quantization_label}"}

    def stream(self, text: str, speed: float = 1.0):
        yield from self.tts.stream(text, speed)

    def synthesize(self, text: str, speed: float = 1.0) -> np.ndarray:
        return self.tts.synthesize(text, speed)

    def warmup(self):
        self.tts.warmup()


# ==============================================================================
# 服务级引擎：语种 (zh / en / auto) × 后端 × 精度，首次用到才加载并缓存
# ==============================================================================
class SelectableEngine:
    def __init__(
        self,
        language_dirs: dict,
        num_threads: int = 2,
        backend: str = "native",
        push_chars: int = 1,
        lib_path=None,
        default_precision: str = "auto",
        extra_backends: tuple = (),
        pytorch_root: str = "./aethertts_exp",
        pytorch_device=None,
    ):
        self.num_threads, self.push_chars, self.lib_path = num_threads, push_chars, lib_path
        self.backend, self.default_precision = backend, default_precision
        self.extra_backends, self.pytorch_root, self.pytorch_device = extra_backends, pytorch_root, pytorch_device
        self.languages = []  # 每项 {"id", "label", "dir", "available"}
        self.metas = {}
        for lang, d in language_dirs.items():
            d = Path(d).expanduser().resolve()
            meta_p = d / "onnx_meta.json"
            available = meta_p.exists()
            self.languages.append({"id": lang, "label": LANGUAGE_LABELS.get(lang, lang), "dir": str(d), "available": available})
            if available:
                try:
                    self.metas[lang] = json.loads(meta_p.read_text(encoding="utf-8"))
                except ValueError as e:
                    sys.exit(f"[Error] {meta_p} 不是合法 JSON: {e}")
        available_langs = [l["id"] for l in self.languages if l["available"]]
        if not available_langs:
            dirs = " / ".join(l["dir"] for l in self.languages)
            sys.exit(
                f"[Error] 没有找到任何模型目录（需含 onnx_meta.json）：{dirs}\n"
                f"       请先运行 python scripts/quantize_qad.py --dataset bznsyp --out-dir ./onnx_export（英文 --dataset ljspeech --out-dir ./onnx_export_en）"
            )
        first_meta = self.metas[available_langs[0]]
        self.sample_rate = int(first_meta["sample_rate"])
        for lang in available_langs[1:]:
            if int(self.metas[lang]["sample_rate"]) != self.sample_rate:
                sys.exit("[Error] 中英模型采样率不一致，无法在同一服务中切换")

        # 可选后端 / 精度（网页端下拉框；只有一种选择时不显示）：精度取目录里实际导出的量化档，其次 FP32
        available = [l for l in self.languages if l["available"]]

        def precs_for(mode: str):
            precs = []
            if any(_has_quant_models(Path(l["dir"]), mode) for l in available):
                precs.append(_quant_precision_id(self.metas[available[0]["id"]], Path(available[0]["dir"]), mode))
            if any(_has_fp32_models(Path(l["dir"]), mode) for l in available):
                precs.append("fp32")
            return precs

        self.backends = []
        if backend == "native":
            precs = precs_for("streaming") or ["int8"]
            if any(_w8a8_capable(self.metas[l["id"]], Path(l["dir"])) for l in available):
                precs.insert(1, "w8a8")  # int8 GEMM：内存更低，输出与 W8A32 不同
            self.backends.append({"id": "native", "label": BACKEND_LABELS["native"], "precisions": precs})
        for mode in extra_backends:
            if mode == "pytorch":
                self.backends.append({"id": "pytorch", "label": BACKEND_LABELS["pytorch"], "precisions": ["fp32", "w8a32_qad"]})
                continue
            precs = precs_for(mode)
            if precs:
                self.backends.append({"id": mode, "label": BACKEND_LABELS[mode], "precisions": precs})
        if not self.backends:
            sys.exit(
                "[Error] 当前目录没有完整的模型组合（原生后端需 text_step/frame_step/vocoder_step[.int8].onnx，"
                "Python-ORT 离线后端需 acoustic/vocoder.onnx）"
            )
        by_id = {b["id"]: b for b in self.backends}
        self.default_backend = backend if backend in by_id else self.backends[0]["id"]
        self.default_precision_resolved = self._resolve_precision(by_id[self.default_backend], default_precision)
        self.default = {"backend": self.default_backend, "precision": self.default_precision_resolved}
        self._cache, self._lock = {}, threading.Lock()
        default_label = self.label(self.default["backend"], self.default["precision"])
        self.info = {
            "arch_tag": "AetherTTS", "device": "cpu",
            "backend": f"{default_label} · {num_threads} 线程",
            "languages": [{"id": l["id"], "label": l["label"], "available": l["available"]} for l in self.languages],
            "default_language": "auto",
            "options": {"backends": self.backends, "default": self.default},
        }

    @staticmethod
    def _resolve_precision(backend: dict, requested: str):
        precs = backend["precisions"]
        if requested == "auto":
            for cand in ("w8a32_qad", "w8a32", "int8"):
                if cand in precs:
                    return cand
            return precs[0]
        if requested in precs:
            return requested
        if requested in ("int8", "w8a32", "w8a32_qad"):  # 兼容别名：匹配当前目录导出的量化档
            for cand in ("w8a32_qad", "w8a32", "int8"):
                if cand in precs:
                    return cand
        return None

    def label(self, backend: str, precision: str) -> str:
        return f"{_fmt_precision(precision)} · {BACKEND_LABELS[backend]}"

    def resolve_language(self, lang: str, text: str) -> str:
        available = [l["id"] for l in self.languages if l["available"]]
        if lang in (None, "", "auto"):
            lang = detect_language(text)
        if lang not in {l["id"] for l in self.languages}:
            raise ValueError(f"未知语种: {lang}（可选: {', '.join(l['id'] for l in self.languages)}）")
        if lang not in available:
            raise ValueError(f"{LANGUAGE_LABELS.get(lang, lang)} 模型未导出（{self._dir_of(lang)} 下缺少 onnx_meta.json）")
        return lang

    def _dir_of(self, lang: str) -> str:
        return next(l["dir"] for l in self.languages if l["id"] == lang)

    def select(self, backend: str = None, precision: str = None, lang: str = None, text: str = None):
        """返回 (engine, 日志标签)。缺省项取服务默认值；lang 为空或 auto 时按文本判断；未知组合抛 ValueError。"""
        by_id = {b["id"]: b for b in self.backends}
        backend = backend or self.default["backend"]
        if backend not in by_id:
            raise ValueError(f"未知后端: {backend}（可选: {', '.join(by_id)}）")
        req_prec = precision or (self.default["precision"] if backend == self.default["backend"] else by_id[backend]["precisions"][0])
        resolved = self._resolve_precision(by_id[backend], req_prec)
        if resolved is None:
            raise ValueError(f"{BACKEND_LABELS[backend]} 不支持精度 {req_prec}（可选: {', '.join(by_id[backend]['precisions'])}）")
        lang = self.resolve_language(lang, text or "")
        return self._load(backend, resolved, lang), f"{self.label(backend, resolved)} · {LANGUAGE_LABELS.get(lang, lang)}"

    def _load(self, backend: str, precision: str, lang: str):
        with self._lock:  # 并发的首次请求只加载一次
            key = (backend, precision, lang)
            if key not in self._cache:
                model_dir = Path(self._dir_of(lang))
                if backend == "native":
                    try:
                        engine = NativeEngine(
                            model_dir, num_threads=self.num_threads, use_int8=(precision != "fp32"),
                            push_chars=self.push_chars, lib_path=self.lib_path, w8a8=(precision == "w8a8"),
                        )
                    except FileNotFoundError as e:
                        raise RuntimeError(
                            f"{e}\n       请先编译原生库：python scripts/fetch_ort_sdk.py && cmake -S cpp -B cpp/build "
                            f"-DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_DIR=$(pwd)/cpp/third_party/onnxruntime-<ver> && cmake --build cpp/build -j\n"
                            f"       或改用纯 Python 推理：python scripts/aethertts_server_onnx.py --backend python-ort"
                        ) from e
                    if engine.precision != precision and precision != "fp32":
                        precision = engine.precision  # 目录里实际导出的量化档
                elif backend == "pytorch":
                    engine = _PyTorchEngine(self.pytorch_root, self.pytorch_device, prefer_qad=(precision == "w8a32_qad"))
                else:
                    engine = OnnxEngine(model_dir, mode=backend, use_int8=(precision != "fp32"), num_threads=self.num_threads)
                engine.warmup()
                self._cache[key] = engine
            return self._cache[key]

    def warmup(self):
        first = next(l["id"] for l in self.languages if l["available"])
        self._load(self.default["backend"], self.default["precision"], first)


def main():
    ap = argparse.ArgumentParser(description="AetherTTS web demo server (Python binding -> C++17 streaming engine, INT8 QAD): text -> streaming speech.")
    tts_http.add_common_args(ap, port=8001)
    ap.add_argument("--zh-dir", "--onnx-dir", dest="zh_dir", default="./onnx_export", help="中文模型目录 (含 .onnx / onnx_meta.json / lexicon/).")
    ap.add_argument("--en-dir", default="./onnx_export_en", help="英文模型目录 (未导出时该语种在网页端不可选).")
    ap.add_argument("--backend", default="native", choices=["native", "streaming", "offline", "python-ort"],
                    help="默认后端: native = Python 绑定 -> libaethertts_c_api 纯流式 (默认); streaming/offline = 纯 Python onnxruntime; python-ort = 自动选可用的 ORT 后端.")
    ap.add_argument("--threads", type=int, default=2, help="CPU 线程数 (默认 2，与嵌入式目标一致).")
    ap.add_argument("--push-chars", type=int, default=1, help="原生后端每次向前端推入的字符数 (1 = 模拟 LLM 逐字流式，默认).")
    ap.add_argument("--lib", default=None, help="libaethertts_c_api 动态库路径 (默认按 bindings/python 的搜索顺序).")
    ap.add_argument("--precision", default="auto", choices=["auto", "w8a32_qad", "w8a32", "int8", "w8a8", "fp32"],
                    help="默认精度: auto 优先 W8A32-QAD/W8A32/INT8 否则 FP32 (默认); w8a8 = int8 GEMM（内存更低，"
                         "输出与 W8A32 不同）; 也可显式指定.")
    ap.add_argument("--with-python-ort", action="store_true", help="额外提供纯 Python onnxruntime 后端用于对比（选中时才加载 onnxruntime）.")
    ap.add_argument("--with-pytorch", action="store_true", help="额外提供 PyTorch 后端用于对比（选中时才加载 torch）.")
    ap.add_argument("--pytorch-root", default="./aethertts_exp", help="PyTorch 后端读取的 checkpoint 目录 (runs / vocoder / qad_w8a32).")
    ap.add_argument("--pytorch-device", default=None, help="PyTorch 后端的设备: cuda / cpu (默认有 CUDA 则用 CUDA).")
    args = ap.parse_args()

    zh_dir = Path(args.zh_dir).expanduser().resolve()
    en_dir = Path(args.en_dir).expanduser().resolve()
    if not any((d / "onnx_meta.json").exists() for d in (zh_dir, en_dir)):
        sys.exit(
            f"[Error] {zh_dir} 与 {en_dir} 下都没有 onnx_meta.json：请先运行 python scripts/quantize_qad.py --dataset bznsyp --out-dir {zh_dir}\n"
            f"       （英文：--dataset ljspeech --out-dir {en_dir}）"
        )
    extra = ()
    if args.with_python_ort:
        extra = extra + ("streaming", "offline")
    if args.with_pytorch:
        extra = extra + ("pytorch",)
    backend = args.backend
    if backend == "python-ort":
        backend = "streaming"
        extra = extra + ("streaming", "offline")
    try:
        engine = SelectableEngine(
            {"zh": zh_dir, "en": en_dir}, num_threads=args.threads, backend=backend, push_chars=args.push_chars,
            lib_path=args.lib, default_precision=args.precision, extra_backends=extra,
            pytorch_root=args.pytorch_root, pytorch_device=args.pytorch_device,
        )
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[Error] {e}")
    try:
        engine.warmup()
    except RuntimeError as e:
        sys.exit(f"[Error] {e}")
    combos = " / ".join(f"{engine.label(b['id'], p)}" for b in engine.backends for p in b["precisions"])
    langs = ", ".join(f"{l['label']}(可用)" if l["available"] else f"{l['label']}(未导出)" for l in engine.languages)
    ort_loaded = "onnxruntime" in sys.modules
    print(
        f"[Load] backend={engine.label(engine.default['backend'], engine.default['precision'])} | device=cpu | {engine.sample_rate} Hz | {args.threads} 线程\n"
        f"       语种: {langs}\n"
        f"       可选: {combos}\n"
        f"       PyTorch {'已加载' if 'torch' in sys.modules else '未加载'} | onnxruntime-python {'已加载' if ort_loaded else '未加载（原生库内置 onnxruntime）'}",
        flush=True,
    )
    tts_http.serve(engine, host=args.host, port=args.port, max_chars=args.max_chars)


if __name__ == "__main__":
    main()
