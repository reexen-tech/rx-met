"""
从 AIMET QuantizationSimModel 导出 **干净** ONNX + encodings（sidecar）。

核心特性：
- 使用 AIMET 的导出链路（节点名/张量名尽量与 encodings 对齐）
- 按模块类型自动分派 GRU 导出路径（导出为标准 ONNX `GRU` 节点）：
    * OptimizedQuantizableGRU -> replace_optimized_gru_modules（原生单节点导出）
    * 原生 QuantGRU / QuantLSTM -> 通过统一接口启用标准 ONNX 单节点导出
- ONNX 图不包含 Q/DQ/fakequant（encodings 单独文件）
- 导出后强制执行：onnx-simplifier + 静态 shape inference + 折叠 Reshape shape 子图 + 折叠常量 If
"""

from __future__ import annotations

from numbers import Integral
from typing import Tuple
from contextlib import ExitStack
import os
import shutil
from collections import Counter

import onnx
import numpy as np
import torch
from aimet_common.compiler_encodings import finalize_compiler_encodings
from aimet_common.run_context import logged_export, log_print as print
from .custom_gru_onnx import (
    ensure_custom_gru_op_registered,
    replace_optimized_gru_modules,
)
from .postprocess import postprocess_all
from .postprocess.io_utils import load_encodings, save_encodings
from .parameter_names import restore_parameter_names
from .linear import (
    finalize_static_matmul_encodings, prepare_linear_export, restore_linear_names,
)
from .validation import (
    collect_expected_encodings, observe_non_tensor_inputs, validate_exported_artifacts,
)

from aimet_torch.optimized_quantizable_gru import OptimizedQuantizableGRU

# 单输入调用的兼容默认值。
STATIC_DUMMY_INPUT_SHAPE: Tuple[int, int, int] = (1, 16000, 1)


from aimet_torch.native_recurrent import (
    named_native_recurrent, recurrent_export_mode, export_recurrent_encodings,
)

# ---------- Internal helpers ----------
def _prepare_export_inputs(dummy_input_shape):
    """Accept one shape, multiple shapes, or positional Tensor/NumPy inputs."""
    def is_shape(value):
        return isinstance(value, (tuple, list)) and all(
            isinstance(dim, Integral) and not isinstance(dim, bool) for dim in value
        )

    if is_shape(dummy_input_shape) or isinstance(dummy_input_shape, (torch.Tensor, np.ndarray)):
        inputs = (dummy_input_shape,)
    elif isinstance(dummy_input_shape, (tuple, list)) and dummy_input_shape:
        inputs = tuple(dummy_input_shape)
    else:
        raise TypeError("dummy_input_shape must be a shape or a tuple of input shapes/arrays")

    tensors = []
    for index, value in enumerate(inputs):
        if is_shape(value):
            value = torch.zeros(tuple(value), device="cpu")
        elif isinstance(value, np.ndarray):
            value = torch.from_numpy(np.array(value, copy=True))
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"dummy_input_shape[{index}] must be a shape, Tensor, or NumPy array")
        tensors.append(value.detach().cpu())
    return tuple(tensors)


def _is_truthy_env(name: str) -> bool:
    v = os.getenv(name, "").strip()
    return v not in ("", "0", "false", "False", "FALSE", "no", "No", "NO")


def _pick_encodings_input_path(export_dir: str, filename_prefix: str) -> str:
    """
    选择 AIMET 导出的 encodings 输入文件路径：
    1) 优先 *_torch.encodings*（更接近 module-name 的层级格式，利于后处理）
    2) 其次是 {prefix}.encodings / {prefix}.json
    3) 再不行就挑 export_dir 下最新修改的 encodings/json
    """
    torch_cand = [
        os.path.join(export_dir, filename_prefix + "_torch.encodings"),
        os.path.join(export_dir, filename_prefix + "_torch.encodings.json"),
        os.path.join(export_dir, filename_prefix + "_torch.json"),
    ]
    enc_in_path = next((p for p in torch_cand if os.path.exists(p)), "")
    if enc_in_path:
        return enc_in_path

    cand = [
        os.path.join(export_dir, filename_prefix + ".encodings"),
        os.path.join(export_dir, filename_prefix + ".encodings.json"),
        os.path.join(export_dir, filename_prefix + ".json"),
    ]
    enc_in_path = next((p for p in cand if os.path.exists(p)), "")
    if enc_in_path:
        return enc_in_path

    files = [os.path.join(export_dir, f) for f in os.listdir(export_dir)]
    files = [
        f
        for f in files
        if f.endswith(".encodings") or f.endswith(".encodings.json") or f.endswith(".json")
    ]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return files[0] if files else ""


def _maybe_keep_raw_exports(*, export_dir: str, filename_prefix: str, onnx_path: str, enc_in_path: str) -> None:
    """
    Debug：保留 raw 导出物（用于判断后处理/constant folding 是否把某些节点折叠掉）。
    用法：AIMET_EXPORT_KEEP_RAW=1 python your_script.py
    """
    if not _is_truthy_env("AIMET_EXPORT_KEEP_RAW"):
        return

    raw_onnx = os.path.join(export_dir, filename_prefix + "_raw.onnx")
    try:
        shutil.copyfile(onnx_path, raw_onnx)
        print(f"🧪 已保留 raw ONNX: {raw_onnx}")
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 保留 raw ONNX 失败：{e}")

    try:
        base, ext = os.path.splitext(enc_in_path)
        # 兼容 .encodings / .json / .encodings.json 之类
        ext2 = ""
        if base.endswith(".encodings") and ext == ".json":
            ext2 = ".encodings.json"
        raw_enc = os.path.join(export_dir, filename_prefix + "_raw" + (ext2 or ext or ".encodings"))
        shutil.copyfile(enc_in_path, raw_enc)
        print(f"🧪 已保留 raw encodings: {raw_enc}")
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 保留 raw encodings 失败：{e}")


def _postprocess_with_retry(
    *,
    onnx_path: str,
    enc_in_path: str,
    enc_out_path: str,
) -> None:
    def _postprocess_and_verify(tag: str) -> None:
        postprocess_all(
            onnx_path=onnx_path,
            encodings_path=enc_in_path,
            output_onnx_path=onnx_path,
            output_encodings_path=enc_out_path,
            verbose=True,
        )
        mm = onnx.load(onnx_path)
        ops_cnt = Counter([(n.domain, n.op_type) for n in mm.graph.node])
        print(
            f"✅ postprocess[{tag}] ops: "
            f"GRU={ops_cnt.get(('', 'GRU'), 0)}, "
            f"If={ops_cnt.get(('', 'If'), 0)}, "
            f"Shape={ops_cnt.get(('', 'Shape'), 0)}, "
            f"Gather={ops_cnt.get(('', 'Gather'), 0)}"
        )

    try:
        _postprocess_and_verify("first")
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 第一次后处理失败：{e}，尝试再次后处理…")
        _postprocess_and_verify("second")


# ---------- Public API ----------
@logged_export('export_dir', task='torch_export')
def export_onnx_json(
    sim,
    export_dir: str,
    filename_prefix: str,
    dummy_input_shape: Tuple | torch.Tensor | np.ndarray = STATIC_DUMMY_INPUT_SHAPE,
    opset: int = 18,
) -> Tuple[str, str]:
    """
    从 AIMET sim 导出 ONNX + encodings，并强制后处理 ONNX（去除辅助节点/If 并补齐静态 shape）。

    按 original_model 中实际出现的 GRU 模块类型自动分派导出路径：
      - OptimizedQuantizableGRU -> replace_optimized_gru_modules（原生单节点导出）
      - QuantGRU / QuantLSTM     -> 统一调用原生算子的导出接口
    各类循环层可独立共存，编码和参数归一化由算子库负责。

    - ONNX 保持“干净”：不导出 Q/DQ/fakequant（固定为 sidecar encodings）
    - torch.onnx.export 强制 legacy：dynamo=False
    - 返回前统一校验最终 ONNX 及启用量化器的编码；缺失或不一致时抛出 RuntimeError
    - 保留既有接口：返回 (onnx_path, encodings_path) 字符串元组
    - dummy_input_shape 可传单个 shape，或按 forward 参数顺序排列的多个 shape/数组
    - 数组输入保留实际值和 dtype；shape 输入生成浮点零张量
    """
    for name, module in sim.model.named_modules():
        for side in ("input", "output"):
            for index, quantizer in enumerate(getattr(module, f"{side}_quantizers", ())):
                if getattr(quantizer, "shape", ()):
                    raise ValueError(f"RX compiler export does not support ordinary per-channel activation grids ({name}.{side}[{index}])")
    os.makedirs(export_dir, exist_ok=True)
    export_inputs = _prepare_export_inputs(dummy_input_shape)
    export_dummy_input = export_inputs[0] if len(export_inputs) == 1 else export_inputs

    if not hasattr(sim, "get_original_model"):
        raise RuntimeError("sim 没有 get_original_model()，无法走 sim.export 链路")

    with ExitStack() as export_stack:
        disabled_recurrent = {
            name: op.onnx_type for name, module, op in named_native_recurrent(sim.model)
            if not module.use_quantization
        }
        original_model = sim.get_original_model(sim.model, qdq_weights=False)
        original_model = original_model.cpu().eval()
        linear_names = prepare_linear_export(original_model)
        has_opt_gru = any(isinstance(m, OptimizedQuantizableGRU) for m in original_model.modules())
        if has_opt_gru:
            ensure_custom_gru_op_registered(opset=opset)
            original_model = replace_optimized_gru_modules(original_model)

        custom_opsets = export_stack.enter_context(
            recurrent_export_mode(sim.model, original_model, opset))
        if has_opt_gru:
            custom_opsets.setdefault("custom_gru", 1)

        onnx_export_args = {
            "opset_version": opset,
            "output_names": ["output"],
            "do_constant_folding": True,
            # 关键：强制 legacy exporter，避免 dynamo/export 路径导致自定义 symbolic 不命中
            "dynamo": False,
            # 关键：告诉 exporter 这些自定义 domain 的 opset version
            "custom_opsets": custom_opsets,
        }
        if len(export_inputs) == 1:
            onnx_export_args["input_names"] = ["input"]

        onnx_path = os.path.join(export_dir, filename_prefix + ".onnx")
        with observe_non_tensor_inputs(original_model) as scalar_inputs:
            sim.__class__.export_onnx_model_and_encodings(  # type: ignore[attr-defined]
                export_dir,
                filename_prefix,
                original_model,
                sim.model,
                export_dummy_input,
                onnx_export_args,
                propagate_encodings=False,
                module_marker_map=getattr(sim, "_module_marker_map", None),
                is_conditional=getattr(sim, "_is_conditional", False),
                excluded_layer_names=getattr(sim, "_excluded_layer_names", None),
                quantizer_args=getattr(sim, "quant_args", None),
                export_model=True,
                filename_prefix_encodings=filename_prefix,
            )
        restore_linear_names(onnx_path, linear_names)
        expected_encodings = collect_expected_encodings(sim.model, scalar_inputs)
        reference_graph = onnx.load(onnx_path)

        # -------------------------------------------------------------------------------------------------------------
        # 后处理 ONNX（去除辅助节点/If 并补齐静态 shape）
        # -------------------------------------------------------------------------------------------------------------
        enc_in_path = _pick_encodings_input_path(export_dir, filename_prefix)
        if not enc_in_path:
            raise RuntimeError("未找到 AIMET 导出的 encodings 文件（.encodings/.json）")

        # 最终对外输出为 JSON 文件；AIMET 原始 .encodings 仍作为后处理输入。
        enc_out_path = os.path.join(export_dir, filename_prefix + ".json")

        _maybe_keep_raw_exports(
            export_dir=export_dir,
            filename_prefix=filename_prefix,
            onnx_path=onnx_path,
            enc_in_path=enc_in_path,
        )
        _postprocess_with_retry(
            onnx_path=onnx_path,
            enc_in_path=enc_in_path,
            enc_out_path=enc_out_path,
        )

        try:
            encodings = finalize_compiler_encodings(load_encodings(enc_out_path))
        except ValueError as exc:
            raise RuntimeError(f"Export artifact validation failed: {exc}") from exc
        save_encodings(encodings, enc_out_path)
        export_recurrent_encodings(sim.model, onnx_path, enc_out_path)
        restore_parameter_names(onnx_path, original_model, expected_encodings)
        finalize_static_matmul_encodings(onnx_path, enc_out_path, sim.model, expected_encodings)
        validate_exported_artifacts(
            onnx_path, enc_out_path, expected_encodings,
            scalar_inputs=scalar_inputs, reference_graph=reference_graph,
            disabled_recurrent=disabled_recurrent,
        )

        return onnx_path, enc_out_path
