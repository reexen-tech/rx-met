"""Shared RX Po2 arithmetic and bias-grid validation, independent of frontends."""

import math
from typing import Optional, Tuple, Union

import numpy as np
from .rx_config import quantization_config_hint


def is_power_of_2(value: float, relative_tolerance: float = 0.02) -> bool:
    """
    判断一个值是否接近 2 的幂次方（考虑相对误差）
    
    由于量化校准时的浮点数误差和统计波动，real_range 可能不会精确等于 2^n。
    例如：real_range = 2.007884，非常接近 2.0 (误差 0.39%)，应该被视为"是 2^n"。
    
    Args:
        value: 要检查的值
        relative_tolerance: 相对容差（默认 2%）
            - 如果 |value - 2^n| / 2^n < relative_tolerance，则认为是 2^n
            - 例如：2% 容差允许 [1.96, 2.04] 范围内的值被视为 2.0
        
    Returns:
        是否接近 2 的幂次方
        
    Examples:
        >>> is_power_of_2(2.0)          # True (精确匹配)
        >>> is_power_of_2(2.007884)     # True (误差 0.39% < 2%)
        >>> is_power_of_2(2.05)         # False (误差 2.5% > 2%)
        >>> is_power_of_2(1.98)         # True (误差 1% < 2%)
    """
    if value <= 0:
        return False
    
    # 计算 log2(value)
    log2_val = math.log2(value)
    
    # 找到最接近的整数 n
    n_nearest = round(log2_val)
    
    # 计算最接近的 2^n
    nearest_power_of_2 = 2 ** n_nearest
    
    # 计算相对误差
    relative_error = abs(value - nearest_power_of_2) / nearest_power_of_2
    
    # 检查相对误差是否在容差范围内
    return relative_error < relative_tolerance


def find_closest_power_of_2_scale(scale: float, method: str = "round", 
                                   qmin: float = None, qmax: float = None,
                                   rmin: float = None, rmax: float = None,
                                   tolerance: float = 0.02) -> Tuple[float, int]:
    """
    找到最接近给定scale的2的幂次方scale (1/2^n)
    
    Args:
        scale: 原始scale值
        method: 选择策略
            - "round": 四舍五入到最近的 2^n（默认）
            - "cover_range": 智能策略
                - 如果 real_max - real_min 接近 2^n（相对误差 < tolerance）：使用四舍五入
                - 否则：向上取整以覆盖原范围
        qmin: 量化最小值（method="cover_range" 时需要）
        qmax: 量化最大值（method="cover_range" 时需要）
        rmin: 浮点最小值（method="cover_range" 时需要）
        rmax: 浮点最大值（method="cover_range" 时需要）
        tolerance: 判断是否为 2^n 的相对容差（默认 2%）
            - 例如：real_range=2.007884 与 2.0 的相对误差 0.39% < 2%，被视为 2^n
        
    Returns:
        (new_scale, n): 新的scale值和对应的n值，其中new_scale = 1/2^n
    """
    if scale <= 0:
        raise ValueError(f"Scale必须为正数，得到: {scale}")
    
    # 计算log2(1/scale) = -log2(scale)
    # 如果scale = 1/2^n, 那么log2(1/scale) = n
    n = -math.log2(scale)
    
    if method == "round":
        # 四舍五入到最近的整数（最小化 |new_scale - old_scale|）
        n_rounded = round(n)
    elif method == "cover_range":
        # 智能策略：判断 real_range 是否接近 2^n
        if qmin is None or qmax is None or rmin is None or rmax is None:
            raise ValueError("cover_range 方法需要提供 qmin, qmax, rmin, rmax 参数")
        
        # 计算 real_range
        real_range = abs(rmax - rmin)
        
        # 判断 real_range 是否接近 2^n（使用相对容差）
        if is_power_of_2(real_range, relative_tolerance=tolerance):
            # real_range 接近 2^n，使用四舍五入
            n_rounded = round(n)
        else:
            # real_range 不接近 2^n，向上取整以覆盖原范围
            # 向上取整 = floor(n)，这样 scale 会更大，覆盖范围更大
            n_rounded = math.floor(n)
    else:
        raise ValueError(f"不支持的 method: {method}，必须是 'round' 或 'cover_range'")
    
    # 计算新的scale = 1/2^n
    new_scale = 1.0 / (2 ** n_rounded)
    
    return new_scale, n_rounded


def verify_power_of_2_scale(scale: float, tolerance: float = 1e-9) -> Tuple[bool, int]:
    """
    验证给定的scale是否为2的幂次方
    
    Args:
        scale: 要验证的scale值
        tolerance: 容差
        
    Returns:
        (is_power_of_2, n): 是否为2的幂次方，以及对应的n值
    """
    if scale <= 0:
        return False, -1
    
    # 计算log2(1/scale)
    n = -math.log2(scale)
    n_rounded = round(n)
    
    # 检查是否接近整数
    if abs(n - n_rounded) < tolerance:
        expected_scale = 1.0 / (2 ** n_rounded)
        if abs(scale - expected_scale) / expected_scale < tolerance:
            return True, n_rounded
    
    return False, -1


def recompute_min_max_for_new_scale(
    new_scale: float,
    qmin: float,
    qmax: float,
    rmin: float,
    offset: Optional[float],
    symmetric: bool,
) -> Tuple[Optional[float], float, float, float, float]:
    """Return consistent integer-offset grids for scalar or NumPy-array scales."""
    if not np.all(np.isfinite(new_scale)) or not np.all(np.asarray(new_scale) > 0):
        raise ValueError("Scale must be finite and positive")
    if symmetric or offset is None:
        new_offset = offset
    else:
        new_offset = np.clip(np.rint(np.asarray(rmin) / new_scale - qmin), -qmax, -qmin)
    effective_offset = 0 if new_offset is None else new_offset
    new_min = new_scale * (qmin + effective_offset)
    new_max = new_scale * (qmax + effective_offset)
    return new_offset, new_min, new_max, qmin, qmax


def compute_aligned_bias_range(
    input_scale: float,
    weight_scale: float,
    bias_bitwidth: int,
) -> Tuple[float, Union[int, float], Union[int, float], float, float]:
    """
    原文来自 ``aimet_torch.utils_rx._align_conv_bias_scale`` 步骤 2-3：
    ``Sb = Sx * Sw``，再按对称整数域算新的浮点范围。
    """
    Qmin, Qmax = validate_bias_bitwidth(bias_bitwidth)
    if not all(math.isfinite(value) and value > 0 for value in (input_scale, weight_scale)):
        raise ValueError("bias input/weight scales must be finite and positive")
    # ===== 步骤 2: 计算新的 bias scale =====
    Sb_new = float(input_scale) * float(weight_scale)
    if not math.isfinite(Sb_new) or Sb_new <= 0:
        raise ValueError("bias accumulator scale must be finite and positive")

    # ===== 步骤 3: 计算新的浮点表示范围 =====
    # 计算量化整数范围（对称量化）
    fmin_new = Qmin * Sb_new
    fmax_new = Qmax * Sb_new
    if not math.isfinite(fmin_new) or not math.isfinite(fmax_new):
        raise ValueError("bias accumulator range must be finite")
    return Sb_new, Qmin, Qmax, fmin_new, fmax_new


def validate_bias_bitwidth(bitwidth: int) -> Tuple[int, int]:
    """Return the supported signed bias bounds shared by both frontends."""
    if type(bitwidth) is not int or not 2 <= bitwidth <= 32:
        raise ValueError("bias 对齐位宽必须是 2 到 32 的整数。请检查 JSON1 的 bias_alignment.bitwidth 或显式传入的 bias_bitwidth。")
    return -(2 ** (bitwidth - 1)), 2 ** (bitwidth - 1) - 1


def bias_alignment_issues(quantizers, is_integer, *, calibrated=True):
    issues = []
    roles = {"input": "输入", "weight": "权重", "bias": "bias"}
    for role, quantizer in quantizers:
        label = roles[role]
        if quantizer is None or not getattr(quantizer, "enabled", True):
            issues.append(f"{label}量化已关闭或缺少可用量化器")
        elif not is_integer(quantizer):
            issues.append(f"{label}量化器没有整数 scale")
        elif calibrated and not quantizer.is_initialized():
            issues.append(f"{label}量化器已启用，尚未校准")
    return issues


def raise_bias_alignment_errors(errors, model):
    if not errors:
        return
    message = (
        "以下节点的整数 bias 无法对齐到 Sx * Sw\n"
        + "\n".join(f"  - {error}" for error in errors)
        + f"\n在{quantization_config_hint(model)}中修改对应算子的配置。"
        "\n保留浮点 bias 时，将 op_type.<算子类型>.params.bias.is_quantized 设为 false，"
        "例如 Conv 对应 op_type.Conv.params.bias.is_quantized。"
        "\n需要对齐时，检查对应算子的 is_input_quantized 和 params.weight.is_quantized，"
        "设为 true，并校准已启用的量化器。若保留独立 bias 网格，将 defaults.bias_alignment.enabled 设为 false。"
    )
    rules = getattr(model, "_rx_quantization_rules", None)
    if rules is not None and rules.names:
        location = f"JSON2 节点覆盖文件「{rules.node_path}」" if rules.node_path != "JSON2" else "传入的 JSON2"
        message += (
            f"\n若{location}覆盖了这些设置，请检查 layer_name_config 中对应的节点名或通配规则。"
            "关闭单个节点的 bias 量化时，将该规则的 params.bias.is_quantized 设为 false。"
        )
    raise ValueError(message)


def validate_bias_values(bias_values, scales, bitwidth: int, *, name: str = "bias", model=None) -> None:
    """Reject bias values that cannot be represented on the accumulator grid."""
    import numpy as np

    qmin, qmax = validate_bias_bitwidth(bitwidth)
    bias = np.asarray(bias_values, dtype=np.float64).reshape(-1)
    scale = np.asarray(scales, dtype=np.float64).reshape(-1)
    if not bias.size or scale.size not in (1, bias.size):
        raise ValueError(f"{name}: bias alignment requires scalar or output-channel scales")
    if not np.all(np.isfinite(scale) & (scale > 0)):
        raise ValueError(f"{name}: bias accumulator scale must be finite and positive")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        codes = np.rint(bias / scale)
    if not np.all(np.isfinite(codes) & (codes >= qmin) & (codes <= qmax)):
        raise ValueError(
            f"{name} 的 bias 超出 Sx * Sw 网格下有符号 {bitwidth} 位的可表示范围。"
            f"请在{quantization_config_hint(model)}中检查 bias_alignment.bitwidth "
            "及对应层的输入和权重量化配置。"
        )
