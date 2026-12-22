"""Validate live ONNX quantizers without changing their configuration."""

import math

from aimet_common.defs import QuantizationDataType


def validate_quantizer_state(sim, *, allow_pending_bias: bool = False) -> None:
    """Reject missing required quantizers and invalid enabled integer grids."""
    quantizers = sim.qc_quantize_op_dict
    roles = getattr(sim, "_input_roles", None)
    if roles is not None:
        invalid = sorted(name for name in roles.control_only
                         if name in quantizers and quantizers[name].enabled)
        if invalid:
            raise ValueError("Enabled quantizers on control-only ONNX tensors: " + ", ".join(invalid))
    native = getattr(sim, "_rx_native_recurrent", {})
    missing_native = [name for name in getattr(sim, "_rx_expected_native_recurrent", ())
                      if name not in native or not native[name].module.use_quantization]
    if missing_native:
        raise RuntimeError("Required native recurrent quantization is missing or disabled: " + ", ".join(missing_native))
    for name, adapter in getattr(sim, "_rx_native_recurrent", {}).items():
        if adapter.module.use_quantization and not adapter.module.is_calibrated():
            raise RuntimeError(f"Recurrent node {name}: internal quantizers are not calibrated")
    pending_bias = set(getattr(sim, "_rx_calibration_bias_quantizers", ()))
    if pending_bias and not allow_pending_bias:
        raise RuntimeError("Bias quantizers still await scale alignment: " + ", ".join(sorted(pending_bias)))
    missing = [
        name for name in getattr(sim, "_rx_expected_quantizers", ())
        if name not in quantizers or (
            not quantizers[name].enabled and not (allow_pending_bias and name in pending_bias)
        )
    ]
    if missing:
        raise RuntimeError("Required quantizers are missing or disabled: " + ", ".join(sorted(missing)))
    for (node, index), tensor in getattr(sim, "_rx_required_input_grids", {}).items():
        if tensor not in quantizers or not quantizers[tensor].enabled:
            raise RuntimeError(
                f"{node}.input[{index}] 要求量化，但网格 {tensor} 缺失或已关闭。"
                "请检查输入量化配置及上游输出网格。"
            )
    for name, quantizer in quantizers.items():
        if not quantizer.enabled or quantizer.data_type != QuantizationDataType.int:
            continue
        encodings = quantizer.get_encodings()
        if not encodings:
            raise RuntimeError(f"Enabled quantizer has no encodings: {name}")
        for channel, encoding in enumerate(encodings):
            if not math.isfinite(encoding.delta) or encoding.delta <= 0:
                raise ValueError(f"{name}[{channel}]: scale must be finite and positive")
            if not all(math.isfinite(value) for value in (encoding.min, encoding.max, encoding.offset)):
                raise ValueError(f"{name}[{channel}]: encoding range and offset must be finite")
