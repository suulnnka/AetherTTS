#!/usr/bin/env python3
"""
AetherTTS W8A32（Weight-Only 对称逐输出通道 INT8 + FP32 算术）统一量化核心库。

设计铁律：
  1. 训练期 QAD（Quantization-Aware Distillation）的 PyTorch STE 伪量化与
     ONNX 导出期的 `DequantizeLinear` 权重量化使用 **100% 数学等价** 的公式：
       - 对称逐输出通道 INT8：scale[c] = clamp(max_abs(W[c]) / 127.0, min=1e-8)
       - 银行家舍入（round-half-to-even）：torch.round <-> np.rint
       - q = clip(round(W / scale), -127, 127) (int8), zp = 0 (int8)
       - 反量化：W_hat = q.float() * scale (fp32)
  2. 全程 **无动态激活量化（NO MatMulInteger / NO ConvInteger）**：
     - 彻底杜绝非 VNNI AVX2 16-bit 饱和溢出与声码器 Post-GELU `pw2`（Crest=39.7x）离群失真；
     - 谐波源相位积分（FP64/FP32）、Cooley-Tukey FFT 与 OLA 均保持纯 FP32；
     - 全部重权重层（Conv + MatMul + Gemm + 大 Embedding）统一压至 1 byte/param，
       声码器体积可从 balanced 17.5 MB 压至 ~6.4 MB（全三段流式 ~11.9 MB）。
  3. 挂接 PyTorch QAD 使用 `torch.nn.utils.parametrize`：
     - 自动拦截模块 forward 与直接读取 `mod.weight`（如 ChunkLookaheadLayer 的 `self.qkv.weight.split(...)`）；
     - 烘焙（bake）后还原为标准 `nn.Parameter`，state_dict 键名与原模型 100% 一致。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

W8A32_SCHEME = "w8a32"
W8A32_MIN_NUMEL = 4096
# 极小但高敏感的条件/标量投影（合计 < 50 KB）与 FFT 常量始终保留 FP32
W8A32_SENSITIVE_TOKENS = (
    "pitch_out",
    "in_proj",
    "f0_emb",
    "uv_emb",
    "energy_emb",
    "frame_phase_proj",
    "lang_emb",
    "bound_emb",
    "sink_k",
    "sink_v",
    "tilt_head",
    "bap_head",
    "creak_head",
    "vt_head",
    "theta_static",
    "min_phase_scale",
    "phi_fused",
    "bap_mat",
    "noise_re",
    "noise_im",
    "creak_re",
    "creak_im",
    "dc_nyq_mask",
    "w1_re",
    "w1_im",
    "w2_re",
    "w2_im",
    "tw_re",
    "tw_im",
    "iw1_re",
    "iw1_im",
    "iw2_re",
    "iw2_im",
    "itw_re",
    "itw_im",
)
W8A32_HEAD_TOKENS = ("head.out", "/head/out", "res_out", "/out/", "mel_out")
W8A32_PITCH_TOKENS = ("pitch_conv", "embed.conv", "/embed/conv")
W8A32_SCALE_MIN = 1e-8


def is_sensitive_name(name: str, protect_head: bool = False, protect_pitch: bool = False) -> bool:
    low = name.lower()
    if any(tok in low for tok in W8A32_SENSITIVE_TOKENS):
        return True
    if protect_head and any(tok in low for tok in W8A32_HEAD_TOKENS):
        return True
    if protect_pitch and any(tok in low for tok in W8A32_PITCH_TOKENS):
        return True
    return False


# ==============================================================================
# 1. NumPy / ONNX 侧对称逐通道 INT8 量化原语
# ==============================================================================
def quantize_tensor_w8_sym(w: np.ndarray, axis: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对称逐通道 INT8 量化（[-127, 127]，round-half-to-even，零点恒 0）。

    Args:
        w: FP32 权重张量
        axis: 输出通道维度（Conv=0, Gemm(transB=1)=0, MatMul(X, W^T)=1, Embedding/Gather=0）

    Returns:
        (q_int8, scale_fp32[C], zp_int8[C])
    """
    w32 = np.asarray(w, dtype=np.float32)
    ndim = w32.ndim
    ax = axis % ndim
    reduce_axes = tuple(i for i in range(ndim) if i != ax)
    max_abs = np.max(np.abs(w32), axis=reduce_axes) if reduce_axes else np.abs(w32)
    scale = np.maximum(max_abs / 127.0, W8A32_SCALE_MIN).astype(np.float32)

    shape_bc = [1] * ndim
    shape_bc[ax] = w32.shape[ax]
    scale_bc = scale.reshape(shape_bc)
    q = np.clip(np.rint(w32 / scale_bc), -127.0, 127.0).astype(np.int8)
    zp = np.zeros(w32.shape[ax], dtype=np.int8)
    return q, scale, zp


def dequantize_tensor_w8_sym(q: np.ndarray, scale: np.ndarray, axis: int) -> np.ndarray:
    ax = axis % q.ndim
    shape_bc = [1] * q.ndim
    shape_bc[ax] = q.shape[ax]
    return q.astype(np.float32) * scale.reshape(shape_bc).astype(np.float32)


def weight_snr_db(w_ref: np.ndarray, w_hat: np.ndarray) -> float:
    sig = float(np.mean(w_ref.astype(np.float64) ** 2))
    err = float(np.mean((w_ref.astype(np.float64) - w_hat.astype(np.float64)) ** 2))
    if err <= 1e-18:
        return 120.0
    return float(10.0 * np.log10(max(sig, 1e-18) / err))


# ==============================================================================
# 2. PyTorch 侧 W8A32 STE 伪量化（QAD 训练与评估与 ONNX 逐位同构）
# ==============================================================================
def _import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.utils.parametrize as parametrize

    return torch, nn, parametrize


def fake_quant_w8_sym_torch(w, axis: int = 0):
    """PyTorch STE 对称逐输出通道 INT8 伪量化（与 quantize_tensor_w8_sym 数学完全一致）。"""
    torch, _, _ = _import_torch()
    w32 = w.float()
    ndim = w32.ndim
    ax = axis % ndim
    reduce_dims = tuple(i for i in range(ndim) if i != ax)
    with torch.no_grad():
        max_abs = w32.abs().amax(dim=reduce_dims, keepdim=True) if reduce_dims else w32.abs()
        scale = (max_abs / 127.0).clamp(min=W8A32_SCALE_MIN)
    # torch.round 使用 round-half-to-even，与 np.rint 一致
    q = torch.clamp(torch.round(w32 / scale), -127.0, 127.0)
    w_q = (q * scale).to(w.dtype)
    return w + (w_q - w).detach()


def should_quantize_module(
    name: str,
    module,
    min_numel: int = W8A32_MIN_NUMEL,
    protect_head: bool = False,
    protect_pitch: bool = False,
) -> Optional[int]:
    """判断 PyTorch 模块是否参与 W8A32 量化；若参与则返回输出通道 axis，否则返回 None。"""
    _, nn, _ = _import_torch()
    if not isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)):
        return None
    if is_sensitive_name(name, protect_head=protect_head, protect_pitch=protect_pitch):
        return None
    w = getattr(module, "weight", None)
    if w is None or w.numel() < min_numel:
        return None
    # Linear [C_out, C_in] / Conv1d [C_out, C_in/g, K] / Embedding [V, D] 输出/行轴均为 0
    return 0


def apply_w8a32_fake_quant_(
    model,
    min_numel: int = W8A32_MIN_NUMEL,
    protect_head: bool = False,
    protect_pitch: bool = False,
) -> Dict[str, int]:
    """原位为模型所有符合条件的 Linear / Conv / Embedding 挂接 W8A32 STE 权重参数化。

    使用 `nn.utils.parametrize` 确保即使直接读取 `mod.weight`（例如 `self.qkv.weight.split`）
    也自动经过精确的 W8A32 伪量化。
    """
    torch, nn, parametrize = _import_torch()

    class W8A32WeightParametrization(nn.Module):
        def __init__(self, axis: int = 0):
            super().__init__()
            self.axis = axis

        def forward(self, weight: torch.Tensor) -> torch.Tensor:
            return fake_quant_w8_sym_torch(weight, axis=self.axis)

    n_quant = 0
    quant_params = 0
    total_params = sum(p.numel() for p in model.parameters())
    quantized_names: List[str] = []

    for name, mod in list(model.named_modules()):
        if parametrize.is_parametrized(mod, "weight"):
            continue
        axis = should_quantize_module(
            name, mod, min_numel=min_numel, protect_head=protect_head, protect_pitch=protect_pitch
        )
        if axis is None:
            continue
        quant_params += mod.weight.numel()
        parametrize.register_parametrization(mod, "weight", W8A32WeightParametrization(axis=axis))
        n_quant += 1
        quantized_names.append(name)

    return {
        "n_quantized_modules": n_quant,
        "quantized_params": quant_params,
        "total_params": total_params,
        "coverage_pct": 100.0 * quant_params / max(total_params, 1),
        "quantized_names": quantized_names,
    }


def snapshot_w8a32_state_dict(model) -> dict:
    """在不破坏 QAD 训练态（master 浮点权重 + 优化器状态）的前提下，导出精确烘焙后的 W8A32 state_dict。"""
    torch, _, parametrize = _import_torch()
    out = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if ".parametrizations." in name or name.endswith(".parametrizations"):
                continue
            prefix = f"{name}." if name else ""
            non_persist = getattr(mod, "_non_persistent_buffers_set", set())
            if parametrize.is_parametrized(mod, "weight"):
                # 读取 mod.weight 即触发 W8A32WeightParametrization.forward -> 精确 q * scale
                out[prefix + "weight"] = mod.weight.detach().cpu().clone()
                for pname, p in mod.named_parameters(recurse=False):
                    if pname != "weight":
                        out[prefix + pname] = p.detach().cpu().clone()
            else:
                for pname, p in mod.named_parameters(recurse=False):
                    out[prefix + pname] = p.detach().cpu().clone()
            for bname, b in mod.named_buffers(recurse=False):
                if bname in non_persist:
                    continue
                out[prefix + bname] = b.detach().cpu().clone()
    return out


def bake_w8a32_weights_(model) -> int:
    """移除参数化并将精确的 W8A32 量化值（q * scale）烘焙回普通 nn.Parameter。"""
    _, _, parametrize = _import_torch()
    baked = 0
    for _, mod in list(model.named_modules()):
        if parametrize.is_parametrized(mod, "weight"):
            parametrize.remove_parametrizations(mod, "weight", leave_parametrized=True)
            baked += 1
    return baked


def snap_model_w8a32_(
    model,
    min_numel: int = W8A32_MIN_NUMEL,
    protect_head: bool = False,
) -> Dict[str, int]:
    """一次性对 FP32 模型执行原位 W8A32 PTQ 舍入（用于推理期快速模拟 W8A32 效果）。"""
    stats = apply_w8a32_fake_quant_(model, min_numel=min_numel, protect_head=protect_head)
    bake_w8a32_weights_(model)
    return stats


# ==============================================================================
# 3. ONNX 图级 W8A32 量化器（INT8 权重 + DequantizeLinear -> FP32 算术）
# ==============================================================================
def _get_attr_int(node, attr_name: str, default: int = 0) -> int:
    for a in node.attribute:
        if a.name == attr_name:
            return int(a.i)
    return default


def quantize_onnx_w8a32(
    src_path: Path,
    dst_path: Optional[Path] = None,
    min_numel: int = W8A32_MIN_NUMEL,
    protect_head: bool = False,
    protect_pitch: bool = False,
    is_qad: bool = False,
) -> Tuple[Path, Dict[str, object]]:
    """将 FP32 ONNX 图转换为 W8A32 Weight-Only INT8 ONNX 图。

    覆盖全部重权重算子：
      - Conv   : input[1] 权重 [C_out, C_in/g, ...] -> axis=0
      - Gemm   : input[1] 权重，transB=1 时 axis=0，否则 axis=1
      - MatMul : 常量输入端（通常 input[1]: [C_in, C_out] -> axis=1；若 input[0] 为常量则 axis=0）
      - Gather : input[0] 词表/嵌入表 [V, D] -> axis=0

    全程不插入任何 QuantizeLinear / DynamicQuantizeLinear / MatMulInteger，
    推理期通过 DequantizeLinear 还原为 FP32 算术（或在 ORT 初始化期常量折叠为 FP32 融合核）。
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    src_path = Path(src_path)
    if dst_path is None:
        dst_path = src_path.with_name(src_path.stem + ".int8.onnx")
    dst_path = Path(dst_path)

    model = onnx.load(str(src_path))
    graph = model.graph

    # 确保默认 domain opset >= 13（支持 per-axis DequantizeLinear）
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx") and imp.version < 13:
            imp.version = 13

    init_map = {t.name: t for t in graph.initializer}
    # 同时支持某些 dynamo 导出产生的具名 Constant 权重节点（排除 legacy 导出的匿名 /Constant_* DSP 查找表与物理基底，
    # 如 phi_fused / noise_re / creak_re / FFT 旋转因子，确保与 PyTorch QAD 量化集合 100% 严格对齐）
    const_node_map = {}
    for idx, node in enumerate(graph.node):
        if node.op_type == "Constant" and len(node.output) == 1:
            out_name = node.output[0]
            if out_name.startswith("/Constant") or out_name.startswith("Constant"):
                continue
            for a in node.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.FLOAT:
                    const_node_map[out_name] = (idx, a.t)

    # 扫描每个权重张量的消费节点、输出通道轴以及最早出现位置
    # weight_name -> (first_node_idx, axis, consumer_node_names)
    candidates: Dict[str, Tuple[int, int, List[str]]] = {}
    ambiguous: set = set()

    def _register(w_name: str, node_idx: int, axis: int, node_name: str):
        if w_name not in init_map and w_name not in const_node_map:
            return
        if w_name in candidates:
            prev_idx, prev_ax, names = candidates[w_name]
            if prev_ax != axis:
                ambiguous.add(w_name)
                return
            names.append(node_name)
            candidates[w_name] = (min(prev_idx, node_idx), prev_ax, names)
        else:
            candidates[w_name] = (node_idx, axis, [node_name])

    for idx, node in enumerate(graph.node):
        op = node.op_type
        nname = node.name or f"{op}_{idx}"
        if op == "Conv" and len(node.input) >= 2:
            _register(node.input[1], idx, axis=0, node_name=nname)
        elif op == "Gemm" and len(node.input) >= 2:
            trans_b = _get_attr_int(node, "transB", 0)
            _register(node.input[1], idx, axis=(0 if trans_b else 1), node_name=nname)
        elif op == "MatMul" and len(node.input) >= 2:
            in0, in1 = node.input[0], node.input[1]
            c0 = (in0 in init_map) or (in0 in const_node_map)
            c1 = (in1 in init_map) or (in1 in const_node_map)
            if c1 and not c0:
                _register(in1, idx, axis=-1, node_name=nname)
            elif c0 and not c1:
                _register(in0, idx, axis=0, node_name=nname)
        elif op == "Gather" and len(node.input) >= 1:
            _register(node.input[0], idx, axis=0, node_name=nname)

    # 筛选并执行 W8A32 量化
    quant_plan: List[Tuple[int, str, int, np.ndarray]] = []
    skipped_sensitive = 0
    skipped_small = 0
    total_fp32_params = 0
    quant_params = 0
    snrs: List[float] = []

    for t in graph.initializer:
        if t.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(t)
            total_fp32_params += int(arr.size)

    used_const_nodes: set = set()
    for w_name, (first_idx, axis, consumer_names) in candidates.items():
        if w_name in ambiguous:
            continue
        t_proto = init_map[w_name] if w_name in init_map else const_node_map[w_name][1]
        if t_proto.data_type != TensorProto.FLOAT:
            continue
        w_arr = numpy_helper.to_array(t_proto)
        if w_arr.ndim < 2 or w_arr.size < min_numel:
            skipped_small += 1
            continue
        # 检查张量名与所有消费者节点名是否命中敏感保护列表
        if is_sensitive_name(w_name, protect_head=protect_head, protect_pitch=protect_pitch) or any(
            is_sensitive_name(cn, protect_head=protect_head, protect_pitch=protect_pitch) for cn in consumer_names
        ):
            skipped_sensitive += 1
            continue
        eff_axis = axis % w_arr.ndim
        quant_plan.append((first_idx, w_name, eff_axis, w_arr))
        if w_name in const_node_map:
            used_const_nodes.add(const_node_map[w_name][0])
            total_fp32_params += int(w_arr.size)

    # 构建新 initializer 列表与按拓扑顺序插入 DequantizeLinear 节点
    quantized_names = {w_name for _, w_name, _, _ in quant_plan}
    new_inits = [t for t in graph.initializer if t.name not in quantized_names]

    # 按 first_idx 分组准备插入的 DequantizeLinear 节点
    insert_before: Dict[int, List] = {}
    for first_idx, w_name, eff_axis, w_arr in sorted(quant_plan, key=lambda x: x[0]):
        q_int8, scale_fp32, zp_int8 = quantize_tensor_w8_sym(w_arr, axis=eff_axis)
        w_hat = dequantize_tensor_w8_sym(q_int8, scale_fp32, axis=eff_axis)
        snrs.append(weight_snr_db(w_arr, w_hat))
        quant_params += int(w_arr.size)

        q_name = f"{w_name}__w8"
        s_name = f"{w_name}__w8_scale"
        z_name = f"{w_name}__w8_zp"

        new_inits.append(numpy_helper.from_array(q_int8, name=q_name))
        new_inits.append(numpy_helper.from_array(scale_fp32, name=s_name))
        new_inits.append(numpy_helper.from_array(zp_int8, name=z_name))

        dq_node = helper.make_node(
            "DequantizeLinear",
            inputs=[q_name, s_name, z_name],
            outputs=[w_name],
            name=f"DequantW8_{w_name}",
            axis=eff_axis,
        )
        insert_before.setdefault(first_idx, []).append(dq_node)

    new_nodes = []
    for idx, node in enumerate(graph.node):
        if idx in insert_before:
            new_nodes.extend(insert_before[idx])
        if idx in used_const_nodes:
            continue
        new_nodes.append(node)

    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    del graph.node[:]
    graph.node.extend(new_nodes)

    # 写入 ONNX 模型元数据属性（方便 C++ / Python 推理器与诊断工具直接识别）
    meta_props = {p.key: p.value for p in model.metadata_props}
    meta_props["aethertts_quant_scheme"] = W8A32_SCHEME
    meta_props["aethertts_qad"] = "true" if is_qad else "false"
    meta_props["aethertts_weight_type"] = "int8_sym_per_channel"
    meta_props["aethertts_activation_type"] = "fp32"
    meta_props["aethertts_w8_tensors"] = str(len(quant_plan))
    del model.metadata_props[:]
    for k, v in meta_props.items():
        p = model.metadata_props.add()
        p.key = k
        p.value = v

    onnx.checker.check_model(model)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst_path))

    src_mb = src_path.stat().st_size / (1024 * 1024)
    dst_mb = dst_path.stat().st_size / (1024 * 1024)
    stats = {
        "scheme": W8A32_SCHEME,
        "qad": bool(is_qad),
        "n_quantized": len(quant_plan),
        "n_skipped_sensitive": skipped_sensitive,
        "n_skipped_small": skipped_small,
        "quant_params": quant_params,
        "total_fp32_params": total_fp32_params,
        "coverage_pct": 100.0 * quant_params / max(total_fp32_params, 1),
        "src_mb": src_mb,
        "dst_mb": dst_mb,
        "compression_ratio": src_mb / max(dst_mb, 1e-6),
        "mean_weight_snr_db": float(np.mean(snrs)) if snrs else 0.0,
        "min_weight_snr_db": float(np.min(snrs)) if snrs else 0.0,
    }
    return dst_path, stats


def configure_ort_session_options_for_w8a32(sess_options, is_w8a32: bool = True) -> None:
    """为 W8A32 ONNX 模型配置最优 ONNX Runtime SessionOptions。

    关键优化：启用 `session.disable_quant_qdq = "1"` 后，ONNX Runtime 在加载期将常量
    `DequantizeLinear(const_int8, scale, zp)` 折叠进 FP32 融合算子核（MLAS / KleidiAI），
    推理期享受满速 FP32 算术且零激活量化误差；旧式动态 INT8（DynamicQuantizeLinear）不受影响。
    """
    if not is_w8a32:
        return
    try:
        sess_options.add_session_config_entry("session.disable_quant_qdq", "1")
    except Exception:
        pass
