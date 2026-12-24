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
from pathlib import Path
from typing import Tuple
from contextlib import ExitStack
import json
import os
import tempfile
from collections import Counter

import onnx
import numpy as np
import torch
from aimet_common.compiler_encoding_coverage import attach_compiler_encoding_coverage
from aimet_common.compiler_encodings import finalize_compiler_encodings
from aimet_common.rx_config import quantization_config_hint
from aimet_common.rx_workflow import check_exportable
from aimet_common.run_context import log_details, logged_export, log_print as print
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


def _postprocess_with_retry(
    *,
    onnx_path: str,
    encodings: dict,
    enc_out_path: str,
) -> None:
    serialized = json.dumps(encodings)

    def _postprocess_and_verify(tag: str) -> None:
        postprocess_all(
            onnx_path=onnx_path,
            encodings=json.loads(serialized),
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
        with log_details(False):
            _postprocess_and_verify("first")
    except Exception as e:  # noqa: BLE001
        print(f"⚠️ 第一次后处理失败：{e}，尝试再次后处理…")
        with log_details(False):
            _postprocess_and_verify("second")


# ---------- Public API ----------
@logged_export('export_dir', task='torch_export', report_artifacts=True)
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
    check_exportable(sim)
    for name, module in sim.model.named_modules():
        for side in ("input", "output"):
            for index, quantizer in enumerate(getattr(module, f"{side}_quantizers", ())):
                if getattr(quantizer, "shape", ()):
                    raise ValueError(
                        f"{name}.{side}[{index}] 使用逐通道激活量化。编译器导出需要逐张量激活网格（compiler 不支持 per-channel activation）。"
                        f"请在{quantization_config_hint(sim.model)}中将对应算子的 "
                        f"{side}_per_channel_quantization 设为 false，并重新校准。"
                    )
    os.makedirs(export_dir, exist_ok=True)
    export_inputs = _prepare_export_inputs(dummy_input_shape)
    export_dummy_input = export_inputs[0] if len(export_inputs) == 1 else export_inputs

    if not hasattr(sim, "get_original_model"):
        raise RuntimeError("sim 没有 get_original_model()，无法走 sim.export 链路")

    with ExitStack() as export_stack:
        staging_dir = export_stack.enter_context(
            tempfile.TemporaryDirectory(prefix=".rx-met-export-", dir=export_dir))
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

        onnx_path = os.path.join(staging_dir, filename_prefix + ".onnx")
        with observe_non_tensor_inputs(original_model) as scalar_inputs:
            module_encodings = sim.__class__.export_onnx_model_and_encodings(  # type: ignore[attr-defined]
                staging_dir,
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
                _return_module_encodings=True,
            )
        restore_linear_names(onnx_path, linear_names)
        expected_encodings = collect_expected_encodings(sim.model, scalar_inputs)
        reference_graph = onnx.load(onnx_path)

        # -------------------------------------------------------------------------------------------------------------
        # 后处理 ONNX（去除辅助节点/If 并补齐静态 shape）
        # -------------------------------------------------------------------------------------------------------------
        enc_out_path = os.path.join(staging_dir, filename_prefix + ".json")

        _postprocess_with_retry(
            onnx_path=onnx_path,
            encodings=module_encodings,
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
        # Only an explicitly floating input may consume distinct native
        # direction grids without an independent integer encoding.
        float_inputs = set()
        for name, module in sim.model.named_modules():
            rules = getattr(module, "_rx_applied_node_rules", None)
            if rules is None:
                continue
            inputs = getattr(module, "input_quantizers", ())
            for index, (settings, quantizer) in enumerate(zip(rules.inputs, inputs)):
                if settings.get("is_quantized") is False and quantizer is None:
                    float_inputs.add((name, index))
        float_consumers = validate_exported_artifacts(
            onnx_path, enc_out_path, expected_encodings,
            scalar_inputs=scalar_inputs, reference_graph=reference_graph,
            disabled_recurrent=disabled_recurrent, float_inputs=float_inputs,
        )

        final_onnx = os.path.join(export_dir, os.path.basename(onnx_path))
        final_encodings = os.path.join(export_dir, os.path.basename(enc_out_path))
        stored = onnx.load(onnx_path, load_external_data=False)
        attach_compiler_encoding_coverage(stored, expected_encodings, float_consumers=float_consumers)
        onnx.save_model(stored, onnx_path)
        external_data = onnx.external_data_helper
        locations = {external_data.ExternalDataInfo(tensor).location
                     for tensor in external_data._get_all_tensors(stored)
                     if external_data.uses_external_data(tensor)}
        for location in sorted(locations):
            source = (Path(staging_dir) / location).resolve()
            destination = (Path(export_dir) / location).resolve()
            if (not source.is_relative_to(Path(staging_dir).resolve())
                    or not destination.is_relative_to(Path(export_dir).resolve())):
                raise ValueError(f"Invalid ONNX external data location: {location}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            source.replace(destination)
        os.replace(onnx_path, final_onnx)
        os.replace(enc_out_path, final_encodings)
        from aimet_common.rx_report import log_quantization_report
        log_quantization_report(sim, "export")
        return final_onnx, final_encodings
