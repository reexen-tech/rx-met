"""
AIMET 量化工具函数库
专注于量化相关的工具函数：Percentile 校准、Power-of-2 量化、量化器分析等
"""
from typing import Dict, Any, Iterable, Mapping, Set, Tuple
import json
import math
from pathlib import Path
from aimet_common.run_context import get_run, log_details, log_print as print, logged_operation
from aimet_common.utils import deprecated


# ============================================================================
# Percentile 校准相关函数
# ============================================================================

@logged_operation
def setup_percentile_calibration(sim_model, percentile: float = 99.0, num_bins: int = 2048, verbose: bool = True, 
                                only_params: bool = False) -> int:
    """
    将所有量化器的校准方法从 MinMax 改为 Percentile
    
    Args:
        sim_model: AIMET QuantizationSimModel.model
        percentile: 百分位数 (例如 99.0 表示排除最小1%和最大1%的极端值)
        num_bins: 直方图的 bin 数量
        verbose: 是否打印详细信息
        only_params: 如果为 True，只对参数量化器使用 Percentile，激活量化器保持 MinMax
    
    Returns:
        转换的量化器数量
    """
    from aimet_torch.v2.quantization.encoding_analyzer import PercentileEncodingAnalyzer
    
    with log_details(verbose):
        print(f"\n设置校准方法为 Percentile ({percentile}% 分位数)...")
        print(f"  这将排除最小 {(100-percentile)/2:.1f}% 和最大 {(100-percentile)/2:.1f}% 的极端数据")
        if only_params:
            print(f"  ⚠️  只对参数量化器使用 Percentile，激活量化器保持 MinMax")
    
    converted_count = 0
    
    # 转换 output_quantizers（如果 only_params=False）
    # 注意：不转换 input_quantizers，因为它们可能接收特殊值（如常量、离散值）
    # 使用 Percentile 直方图可能导致 NaN 或索引越界
    if not only_params:
        for name, module in sim_model.named_modules():
            if hasattr(module, 'output_quantizers'):
                for idx, quantizer in enumerate(module.output_quantizers):
                    if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                        original_shape = quantizer.encoding_analyzer.observer.shape
                        quantizer.encoding_analyzer = PercentileEncodingAnalyzer(
                            shape=original_shape,
                            num_bins=num_bins,
                            percentile=percentile
                        )
                        converted_count += 1
    
    # 转换 param_quantizers（总是转换）
    for name, module in sim_model.named_modules():
        # 转换 param_quantizers
        if hasattr(module, 'param_quantizers'):
            for param_name, quantizer in module.param_quantizers.items():
                if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                    original_shape = quantizer.encoding_analyzer.observer.shape
                    quantizer.encoding_analyzer = PercentileEncodingAnalyzer(
                        shape=original_shape,
                        num_bins=num_bins,
                        percentile=percentile
                    )
                    converted_count += 1
    
    with log_details(verbose):
        print(f"✅ 已将 {converted_count} 个量化器的校准方法改为 Percentile")
    
    return converted_count


@logged_operation
def setup_selective_percentile_calibration(
    sim_model, 
    percentile: float = 99.0, 
    num_bins: int = 2048, 
    exclude_modules: list = None,
    verbose: bool = True
) -> Dict[str, int]:
    """
    选择性地设置 Percentile 校准，可以排除特定模块
    
    适用场景：
    - GRU/LSTM 等循环结构对 Percentile 敏感，需要使用 MinMax
    - 其他层（Conv2d, Linear）使用 Percentile 效果更好
    
    Args:
        sim_model: AIMET QuantizationSimModel.model
        percentile: 百分位数
        num_bins: 直方图 bin 数量
        exclude_modules: 要排除的模块名称关键字列表 (例如 ['seq_t', 'gru', 'lstm'])
        verbose: 是否打印详细信息
    
    Returns:
        统计字典 {'converted': int, 'excluded': int}
    
    示例:
        # 对 GRU 相关模块使用 MinMax，其他使用 Percentile
        stats = setup_selective_percentile_calibration(
            sim.model,
            exclude_modules=['seq_t', 'gru'],  # 排除 GRU 相关模块
            verbose=True
        )
    """
    from aimet_torch.v2.quantization.encoding_analyzer import PercentileEncodingAnalyzer
    
    if exclude_modules is None:
        exclude_modules = []
    
    with log_details(verbose):
        print(f"\n设置选择性 Percentile 校准 ({percentile}% 分位数)...")
        print(f"  排除模块关键字: {exclude_modules if exclude_modules else '无 (全部使用 Percentile)'}")
    
    converted_count = 0
    excluded_quantizer_count = 0  # 统计被排除的量化器数量
    excluded_modules_list = []  # 记录被排除的顶层模块
    
    def should_exclude(module_name: str) -> bool:
        """检查模块名是否应该被排除"""
        for keyword in exclude_modules:
            if keyword.lower() in module_name.lower():
                return True
        return False
    
    # 遍历所有模块
    for name, module in sim_model.named_modules():
        # 检查是否应该排除
        if should_exclude(name):
            # 只记录顶层被排除的模块（避免输出太多子模块）
            if name and '.' not in name[name.find('seq_t'):].replace('seq_t', '', 1):
                # 这是一个 seq_t 顶层模块
                if name not in excluded_modules_list:
                    excluded_modules_list.append(name)
            
            # 统计被排除的量化器数量
            if hasattr(module, 'input_quantizers'):
                for quantizer in module.input_quantizers:
                    if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                        excluded_quantizer_count += 1
            if hasattr(module, 'output_quantizers'):
                for quantizer in module.output_quantizers:
                    if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                        excluded_quantizer_count += 1
            if hasattr(module, 'param_quantizers'):
                for quantizer in module.param_quantizers.values():
                    if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                        excluded_quantizer_count += 1
            continue
        
        # 转换 output_quantizers
        # 注意：不转换 input_quantizers，避免对特殊值（常量、离散值）使用 Percentile 导致错误
        if hasattr(module, 'output_quantizers'):
            for idx, quantizer in enumerate(module.output_quantizers):
                if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                    original_shape = quantizer.encoding_analyzer.observer.shape
                    quantizer.encoding_analyzer = PercentileEncodingAnalyzer(
                        shape=original_shape,
                        num_bins=num_bins,
                        percentile=percentile
                    )
                    converted_count += 1
        
        # 转换 param_quantizers
        if hasattr(module, 'param_quantizers'):
            for param_name, quantizer in module.param_quantizers.items():
                if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                    original_shape = quantizer.encoding_analyzer.observer.shape
                    quantizer.encoding_analyzer = PercentileEncodingAnalyzer(
                        shape=original_shape,
                        num_bins=num_bins,
                        percentile=percentile
                    )
                    converted_count += 1
    
    with log_details(verbose):
        print(f"\n✅ 已将 {converted_count} 个量化器改为 Percentile")
        print(f"⏭️  排除了 {excluded_quantizer_count} 个量化器（保持原始 Analyzer）")
        if excluded_modules_list:
            print(f"   排除的顶层模块: {', '.join(excluded_modules_list)}")
    
    return {
        'converted': converted_count,
        'excluded': excluded_quantizer_count,
        'excluded_modules': excluded_modules_list
    }


@logged_operation
def verify_percentile_calibration(sim_model, verbose: bool = True) -> Dict[str, int]:
    """
    验证 Percentile 校准设置是否成功
    
    Args:
        sim_model: AIMET QuantizationSimModel.model
        verbose: 是否打印详细信息
    
    Returns:
        统计字典 {'minmax': count, 'percentile': count, 'other': count, 'other_types': dict}
    """
    minmax_count = 0
    percentile_count = 0
    other_count = 0
    other_types = {}  # 记录其他类型的 analyzer
    
    for name, module in sim_model.named_modules():
        # 检查 input_quantizers
        if hasattr(module, 'input_quantizers'):
            for quantizer in module.input_quantizers:
                if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                    analyzer_type = type(quantizer.encoding_analyzer).__name__
                    if 'MinMax' in analyzer_type:
                        minmax_count += 1
                    elif 'Percentile' in analyzer_type:
                        percentile_count += 1
                    else:
                        other_count += 1
                        # 记录具体类型
                        if analyzer_type not in other_types:
                            other_types[analyzer_type] = 0
                        other_types[analyzer_type] += 1
        
        # 检查 output_quantizers
        if hasattr(module, 'output_quantizers'):
            for quantizer in module.output_quantizers:
                if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                    analyzer_type = type(quantizer.encoding_analyzer).__name__
                    if 'MinMax' in analyzer_type:
                        minmax_count += 1
                    elif 'Percentile' in analyzer_type:
                        percentile_count += 1
                    else:
                        other_count += 1
                        # 记录具体类型
                        if analyzer_type not in other_types:
                            other_types[analyzer_type] = 0
                        other_types[analyzer_type] += 1
        
        # 检查 param_quantizers
        if hasattr(module, 'param_quantizers'):
            for quantizer in module.param_quantizers.values():
                if quantizer is not None and hasattr(quantizer, 'encoding_analyzer'):
                    analyzer_type = type(quantizer.encoding_analyzer).__name__
                    if 'MinMax' in analyzer_type:
                        minmax_count += 1
                    elif 'Percentile' in analyzer_type:
                        percentile_count += 1
                    else:
                        other_count += 1
                        # 记录具体类型
                        if analyzer_type not in other_types:
                            other_types[analyzer_type] = 0
                        other_types[analyzer_type] += 1
    
    with log_details(verbose):
        print("\n验证校准方法:")
        print(f"  MinMaxEncodingAnalyzer:     {minmax_count} 个")
        print(f"  PercentileEncodingAnalyzer: {percentile_count} 个 ✅")
        print(f"  其他:                       {other_count} 个")
        
        # 显示其他类型的详细信息
        if other_types:
            print(f"\n  其他类型详情:")
            for analyzer_type, count in other_types.items():
                print(f"    - {analyzer_type}: {count} 个")
        
        if percentile_count > 0:
            print(f"\n✅ 替换成功！将使用 Percentile 校准方法")
        else:
            print(f"\n⚠️ 警告：未找到 PercentileEncodingAnalyzer，仍使用默认 MinMax 方法")
    
    return {
        'minmax': minmax_count,
        'percentile': percentile_count,
        'other': other_count,
        'other_types': other_types
    }


# ============================================================================
# 量化后处理：bias 对齐与可选 Power-of-2 转换
# ============================================================================

@logged_operation
def align_bias_scale(sim_model, verbose: bool = True,
                     bias_bitwidth: int | None = None) -> Dict[str, Any]:
    """Align ordinary layer biases to Sx * Sw without changing other grids."""
    if hasattr(sim_model, "qc_quantize_op_dict"):
        from aimet_onnx.rx_ptq.po2 import align_onnx_bias_scale

        return align_onnx_bias_scale(sim_model, bias_bitwidth=bias_bitwidth)
    return _align_conv_bias_scale(
        sim_model, verbose=verbose, bias_bitwidth=bias_bitwidth,
    )


@logged_operation
def apply_power_of_2_workflow(sim_model, method: str | None = None, tolerance: float | None = None,
                              align_bias_scale: bool = False, verbose: bool = True,
                              bias_bitwidth: int | None = None) -> Dict[str, Any]:
    """
    完整的 Power-of-2 量化工作流
    
    包括：
    1. 分别检查普通量化器和原生算子的校准状态
    2. 由原生算子设置并验证自己的有效 Po2 编码
    3. 转换普通量化器并按需对齐 Conv/Linear bias
    4. 验证最终参数，再生成比较报告
    
    Args:
        sim_model: Torch 侧传 ``QuantizationSimModel.model``；ONNX 侧传
            ``aimet_onnx.QuantizationSimModel``（含 ``qc_quantize_op_dict``）
        method: Power-of-2 选择策略
            - "round": 全部四舍五入
            - "cover_range": 智能策略（默认）
                - 如果 real_max - real_min 接近 2^n（相对误差 < tolerance）：使用四舍五入
                - 否则：增大 scale 使得覆盖原范围
        tolerance: 判断 real_range 是否接近 2^n 的相对容差（默认 2%）
            - 仅在 method="cover_range" 时生效
            - 例如：real_range=2.007884 与 2.0 的相对误差 0.39% < 2%，被视为 2^n
        align_bias_scale: 是否将卷积层的 bias scale 对齐到 Sx * Sw（默认 False）
            - True: 执行对齐，使得硬件可以直接计算 (Qx*Qw + Qb)
            - False: 跳过对齐
        verbose: 是否打印详细信息
        bias_bitwidth: 对齐后的有符号 bias 位宽；PyTorch Conv/Linear 与 ONNX 均使用，默认 32。不可表示时拒绝对齐
    
    Returns:
        结果字典，保留既有统计字段；verification 分别说明普通量化器和原生算子的
        验证范围。没有处理对象时状态为 not_applicable，不代表已验证某个模型。
    """
    if hasattr(sim_model, "qc_quantize_op_dict"):
        from aimet_onnx.rx_ptq.po2 import (
            apply_power_of_2_workflow as apply_onnx_power_of_2_workflow,
        )

        return apply_onnx_power_of_2_workflow(
            sim_model,
            method=method,
            tolerance=tolerance,
            align_bias_scale=align_bias_scale,
            verbose=verbose,
            bias_bitwidth=bias_bitwidth,
        )

    import torch
    from aimet_torch.power_of_2_quantization import (
        print_quantizer_info,
        apply_power_of_2_quantization,
        verify_model_power_of_2,
        named_generic_quantizers,
    )
    from aimet_torch.compare_before_after_po2 import collect_quantizer_info, compare_quantizers
    from aimet_torch.native_recurrent import (
        validate_native_po2_targets, apply_native_po2, verify_native_po2,
    )
    from aimet_common.power_of_2 import validate_bias_bitwidth
    from aimet_common.rx_config import quantization_option

    method = quantization_option(sim_model, "power_of_2", "method", method, "cover_range")
    tolerance = quantization_option(sim_model, "power_of_2", "tolerance", tolerance, 0.02)
    if method not in ('round', 'cover_range'):
        raise ValueError("method must be round or cover_range")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if align_bias_scale:
        bias_bitwidth = quantization_option(sim_model, "bias_alignment", "bitwidth", bias_bitwidth, 32)
        validate_bias_bitwidth(bias_bitwidth)
        _bias_alignment_candidates(sim_model)
    generic_targets = list(named_generic_quantizers(sim_model))
    for name, quantizer in generic_targets:
        if not quantizer.is_initialized():
            raise RuntimeError(f"Quantizer is not initialized; calibrate before Po2: {name}")
        if not hasattr(quantizer, 'get_scale'):
            raise ValueError(f"Po2 requires an integer-scale quantizer: {name}")
        scale = torch.as_tensor(quantizer.get_scale()).detach()
        if not scale.numel() or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(f"Quantizer scale must be finite and positive: {name}")
    native_targets = validate_native_po2_targets(sim_model)
    before_po2_info = collect_quantizer_info(sim_model)

    with log_details(verbose):
        original_info = print_quantizer_info(sim_model, "校准后的原始量化参数", verbose=verbose)
        # 原生层统一预检后，再由各算子从自己的校准来源派生编码。
        # 同一 method/tolerance 控制普通层与 GRU/LSTM；bias 保留各自安全规则。
        apply_native_po2(native_targets, method, tolerance)
        native_info = verify_native_po2(native_targets)
        stats = apply_power_of_2_quantization(
            sim_model, method=method, tolerance=tolerance, verbose=verbose,
        )
        results = {'original_info': original_info, 'before_count': len(before_po2_info),
                   'before_info': before_po2_info, 'stats': stats}
        if align_bias_scale:
            results['bias_alignment'] = _align_conv_bias_scale(
                sim_model, verbose=verbose, bias_bitwidth=bias_bitwidth,
            )

        after_po2_info = collect_quantizer_info(sim_model)
        if not verify_model_power_of_2(sim_model, verbose=verbose):
            raise RuntimeError("Ordinary AIMET quantizers failed Po2 verification")
        results.update(after_count=len(after_po2_info), after_info=after_po2_info,
                       modified_info=print_quantizer_info(sim_model, "最终普通量化参数", verbose=verbose),
                       all_power_of_2=True)
        for _, _, op in native_targets:
            key = f'{op.package}_po2_count'
            results[key] = results.get(key, 0) + 1
            results[f'{op.package}_pot2_count'] = results[key]
        results['verification'] = {
            'status': 'verified' if generic_targets or native_targets else 'not_applicable',
            'generic': {'status': 'verified' if generic_targets else 'not_applicable',
                        'quantizer_count': len(after_po2_info)},
            'native': {'status': 'verified' if native_targets else 'not_applicable',
                       'module_count': len(native_targets), 'modules': native_info},
        }
        print(f"普通量化器: {len(after_po2_info)}；原生循环算子: {len(native_targets)}")
        if native_targets:
            print("原生 GRU/LSTM 的实际 Po2 编码已同步并通过验证")
        if not generic_targets and not native_targets:
            print("没有启用的量化目标，Po2 工作流不适用")
        detailed_issues = compare_quantizers(before_po2_info, after_po2_info, show_details=verbose)
    results['issues'] = detailed_issues if verbose else []
    return results


# ============================================================================
# 量化器参数冻结相关函数
# ============================================================================

def _batchnorm_modules(model):
    """Find BatchNorm owners, including modules inlined by prepare_model."""
    from torch import fx, nn
    from aimet_torch.quantizable_batchnorm import QuantizableBatchNorm2d

    bn_types = (nn.modules.batchnorm._BatchNorm, QuantizableBatchNorm2d)
    owners = {module for module in model.modules() if isinstance(module, bn_types)}
    for traced in model.modules():
        if not isinstance(traced, fx.GraphModule):
            continue
        # FX replaces inlined owners with plain Modules. The node scope keeps
        # their original type and path, even after QuantSim inserts quantizers.
        modules = dict(traced.named_modules())
        for node in traced.graph.nodes:
            for path, cls in node.meta.get('nn_module_stack', {}).values():
                owner = modules.get(path)
                if type(owner) is nn.Module and isinstance(cls, type) and issubclass(cls, bn_types):
                    owners.add(owner)
    return owners


def _bn_affine_parameters(bn_modules):
    return {param for module in bn_modules
            for name, param in module.named_parameters(recurse=False)
            if name in ('weight', 'bias')}


@logged_operation
def freeze_quantizer_parameters(sim_model, verbose: bool = True, freeze_bn_affine: bool = True) -> Dict[str, Any]:
    """
    冻结量化器参数（scale、offset 等），仅训练模型权重
    
    在 QAT 微调时，通常需要冻结量化器的参数（如 scale、offset），
    只训练模型的权重参数（weights、bias）
    
    Args:
        sim_model: AIMET QuantizationSimModel.model
        verbose: 是否打印详细信息
        freeze_bn_affine: 是否冻结 BatchNorm 的 affine 参数（weight、bias）
    
    Returns:
        结果字典，包含：
        - trainable_params: 可训练参数名称列表
        - frozen_params: 本次调用新冻结的参数名称列表
        - frozen_quantizer_params: 冻结的量化器参数列表
        - frozen_bn_params: 冻结的 BN affine 参数列表
        - trainable_count: 可训练参数数量
        - frozen_count: 冻结参数数量
    """
    from aimet_torch.v2.quantization.base import QuantizerBase

    quantizer_params = {p for module in sim_model.modules() if isinstance(module, QuantizerBase)
                        for p in module.parameters()}
    bn_affine_params = _bn_affine_parameters(_batchnorm_modules(sim_model)) if freeze_bn_affine else set()

    trainable_params = []
    frozen_params = []
    frozen_quantizer_params = []
    frozen_bn_params = []
    
    for name, param in sim_model.named_parameters():
        if not param.requires_grad:
            continue
        if param in quantizer_params:
            frozen_quantizer_params.append(name)
        elif param in bn_affine_params:
            frozen_bn_params.append(name)
        else:
            trainable_params.append(name)
            continue
        param.requires_grad = False
        frozen_params.append(name)
    
    with log_details(verbose):
        print(f"冻结量化器参数:         {len(frozen_quantizer_params)} 个")
        if freeze_bn_affine:
            print(f"冻结 BN affine 参数:    {len(frozen_bn_params)} 个")
            if frozen_bn_params:
                print("  冻结的 BN 参数示例:")
                for param_name in frozen_bn_params[:5]:  # 只显示前5个
                    print(f"    - {param_name}")
        print(f"总冻结参数:             {len(frozen_params)} 个")
        print(f"可训练参数:             {len(trainable_params)} 个")
    
    return {
        'trainable_params': trainable_params,
        'frozen_params': frozen_params,
        'frozen_quantizer_params': frozen_quantizer_params,
        'frozen_bn_params': frozen_bn_params,
        'trainable_count': len(trainable_params),
        'frozen_count': len(frozen_params)
    }


@logged_operation
def set_train_mode_freeze_bn(model, verbose: bool = False) -> int:
    """
    设置模型为训练模式，但保持 BatchNorm 层为评估模式
    
    在 QAT 微调时，通常需要保持 BatchNorm 层的统计信息不变，
    避免量化后的统计信息与浮点模型差异过大
    
    支持的 BatchNorm 类型：
    - 标准 PyTorch BatchNorm 及其子类
    - QuantizableBatchNorm2d (自定义可量化 BN)
    - prepare_model 展开后仍保留 FX 类型信息的 BN
    
    Args:
        model: PyTorch 模型或 AIMET QuantizationSimModel.model
        verbose: 是否打印详细信息
    
    Returns:
        冻结的 BatchNorm 层数量
    """
    model.train()
    bn_modules = _batchnorm_modules(model)
    for module in bn_modules:
        module.eval()
    bn_count = len(bn_modules)
    
    with log_details(verbose):
        print(f"✅ 模型设置为训练模式，{bn_count} 个 BatchNorm 层保持评估模式")
    
    return bn_count


# ============================================================================
# 混合精度位宽配置相关函数
# ============================================================================

def load_mixed_precision_config(config_file: str) -> Dict[str, Any]:
    """
    加载混合精度位宽配置文件
    
    Args:
        config_file: JSON 配置文件路径
    
    Returns:
        配置字典
    """
    from aimet_common.mixed_precision import load_mixed_precision_config as load_config
    return load_config(config_file)


_LAYER_TYPE_CONFIG_JSON_ALIASES = frozenset(
    {
        "QuantizedSign",
    }
)


def _is_layer_type_config_comment(key: str) -> bool:
    from aimet_common.mixed_precision import is_config_comment
    return is_config_comment(key)


def known_layer_type_config_keys() -> Set[str]:
    """Registered ``Quantized*`` class names that JSON 2 may list, plus aliases."""
    names: Set[str] = set(_LAYER_TYPE_CONFIG_JSON_ALIASES)
    try:
        import aimet_torch.v2.nn.true_quant  # noqa: F401
        import aimet_torch.v2.nn.modules.custom  # noqa: F401
        from aimet_torch.quantizable_batchnorm import QuantizableBatchNorm2d  # noqa: F401
        from aimet_torch.v2.nn import QuantizationMixin

        names.update(qcls.__name__ for qcls in QuantizationMixin.cls_to_qcls.values())
    except ImportError:
        pass
    return names


def classify_unused_layer_type_config_keys(
    layer_type_config: Mapping[str, Any],
    present_layer_types: Iterable[str],
) -> Tuple[list, list]:
    """Split JSON 2 type keys that are not in the model into (ignored, typos).

    * Present in ``sim.model``: applied later, not returned.
    * Registered ``Quantized*`` (or a documented alias) but absent here: ignore.
    * Anything else: treat as a misspelled type name.
    """
    present = set(present_layer_types)
    known = known_layer_type_config_keys()
    ignored = []
    unknown = []
    for layer_type in layer_type_config:
        if _is_layer_type_config_comment(layer_type) or layer_type in present:
            continue
        if layer_type in known:
            ignored.append(layer_type)
        else:
            unknown.append(layer_type)
    return sorted(ignored), sorted(unknown)


def _validate_input_config_size(name, module, settings):
    """在修改任何量化器之前校验当前模块的输入槽，拒绝多余的端口设置。"""
    quantizers = getattr(module, 'input_quantizers', None)
    if quantizers is None:
        return
    for field in ('input_bitwidths', 'input_signeds'):
        values = settings.get(field)
        if values is not None and len(values) > len(quantizers):
            raise ValueError(
                f'{name} ({type(module).__name__}).{field}: got {len(values)} entries, '
                f'but the current module has {len(quantizers)} input quantizer slot(s); '
                'configure parameters with weight_bitwidth/weight_signed instead of extra input entries'
            )


def _set_weight_granularity(module, per_channel, name):
    import copy
    import torch.nn as nn
    from aimet_torch.v2.quantization.affine import QuantizeDequantize

    quantizers = getattr(module, 'param_quantizers', {})
    quantizer = quantizers['weight'] if 'weight' in quantizers else None
    if quantizer is None:
        return
    shape = ()
    if per_channel:
        transposed = isinstance(module, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d))
        supported = isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)) or transposed
        if not supported or (transposed and module.groups != 1):
            raise ValueError(f'{name}: unsupported per-channel weight configuration')
        axis = 1 if transposed else 0
        shape = tuple(size if index == axis else 1 for index, size in enumerate(module.weight.shape))
    if quantizer.shape == shape:
        return
    if type(quantizer) is not QuantizeDequantize or quantizer.block_size is not None:
        raise ValueError(f'{name}: unsupported weight quantizer granularity change')
    if quantizer.is_initialized():
        raise ValueError(f'{name}: configure per_channel_quantization before calibration')
    analyzer = copy.deepcopy(quantizer.encoding_analyzer)
    analyzer.observer.shape = shape
    analyzer.observer.reset_stats()
    parameter = next(quantizer.parameters())
    replacement = QuantizeDequantize(
        shape, qmin=quantizer.qmin, qmax=quantizer.qmax, symmetric=quantizer.symmetric,
        encoding_analyzer=analyzer, zero_point_shift=quantizer.zero_point_shift,
    ).to(device=parameter.device, dtype=parameter.dtype)
    replacement.train(quantizer.training)
    replacement.requires_grad_(parameter.requires_grad)
    module.param_quantizers['weight'] = replacement


@logged_operation(capture_config=False, step=("node_overrides", "应用节点级量化覆盖"))
def apply_node_override_config(
    sim_model, node_override_config_file: str | Path | dict | None, verbose: bool = True
) -> Dict[str, int]:
    """在基础量化规则上应用 JSON2 节点例外。

    ``layer_name_config`` 使用准备后的 Torch 模块名或 ONNX 节点名。精确名优先，
    通配规则取文件中的首条有效匹配。节点例外只覆盖显式填写的字段。
    普通节点的启停和位宽分别设置，``input_bitwidth`` 可按输入下标填写列表。
    GRU/LSTM 节点的配置按原生算子格式解析。

    Args:
        sim_model: Torch 的 QuantizationSimModel.model 或 ONNX QuantSim
        node_override_config_file: JSON2 配置文件路径或配置对象
        verbose: 是否打印详细信息

    Returns:
        统计字典，包含各类型层的设置数量
    """
    if hasattr(sim_model, "qc_quantize_op_dict"):
        from aimet_onnx.rx_ptq import apply_node_override_config as apply_onnx_overrides

        return apply_onnx_overrides(sim_model, node_override_config_file, verbose=verbose)

    get_run().snapshot_config(node_override_config_file, "config_file")
    from aimet_torch.v2.nn import BaseQuantizationMixin
    if (hasattr(sim_model, "_rx_quantization_rules") or any(
            isinstance(module, BaseQuantizationMixin) or getattr(module, "owns_quantization", False)
            for module in sim_model.modules())):
        from aimet_common.rx_config import QuantizationRules
        from aimet_torch.rx_rules import apply_rules
        base = getattr(sim_model, "_rx_quantization_rules", None)
        rules = (base.with_nodes(node_override_config_file) if base
                 else QuantizationRules(None, node_override_config_file))
        return apply_rules(sim_model, rules, verbose=verbose)

    from aimet_common.mixed_precision import (
        QuantizerConfigPlan, default_layer_config, is_config_comment, select_layer_config,
    )
    
    # 加载配置
    config = load_mixed_precision_config(node_override_config_file)
    
    default_bitwidth = config.get('default_bitwidth', {})
    default_config = config.get('default_config', {})  # 读取 default_config 字段
    layer_type_config = config.get('layer_type_config', {})
    layer_name_config = config.get('layer_name_config', {})
    
    # 过滤掉注释字段
    layer_name_config = {k: v for k, v in layer_name_config.items() 
                        if not is_config_comment(k)}
    
    # 检查默认配置是否要求禁用量化
    default_disable_quantization = default_config.get('is_quantized') is False
    
    with log_details(verbose):
        print("\n" + "="*70)
        print("🔧 应用节点覆盖配置")
        print("="*70)
        print(f"📄 配置文件: {node_override_config_file}")
        print(f"📝 默认位宽: weight={default_bitwidth.get('weight', 8)}-bit, output={default_bitwidth.get('output', 8)}-bit")
        if default_disable_quantization:
            print(f"📝 默认策略: 禁用所有未匹配层的量化")
        print(f"📝 类型配置数量: {len(layer_type_config)} 个层类型")
        print(f"📝 名称配置数量: {len(layer_name_config)} 个具体层")
        print("="*70)
    
    present_layer_types = {type(module).__name__ for _, module in sim_model.named_modules()}
    ignored_layer_types, unknown_layer_types = classify_unused_layer_type_config_keys(
        layer_type_config, present_layer_types
    )
    if unknown_layer_types:
        unknown_msg = ", ".join(repr(name) for name in unknown_layer_types)
        raise ValueError(
            "Unknown layer_type_config key(s): "
            f"{unknown_msg}. "
            "Not a registered Quantized* type and not present in sim.model; "
            "check spelling. Types that exist but are absent from this model are ignored."
        )
    if ignored_layer_types:
        with log_details(verbose):
            print(f"  忽略当前模型没有的类型: {ignored_layer_types}")

    # 统计信息
    stats = {
        'conv_count': 0,
        'linear_count': 0,
        'activation_count': 0,
        'add_count': 0,
        'multiply_count': 0,
        'subtract_count': 0,
        'disabled_count': 0,
        'name_matched_count': 0,
        'type_matched_count': 0,
        'default_count': 0
    }

    from aimet_torch.native_recurrent import (
        named_native_recurrent, validate_native_po2_config_support,
    )
    recurrent_modules = list(named_native_recurrent(sim_model))
    # 在普通位宽变更前拒绝旧 wheel 无法消费的新策略字段，避免看似加载成功却未生效。
    validate_native_po2_config_support(recurrent_modules, config)
    recurrent_names = {name for name, _, _ in recurrent_modules}

    domain_plan = QuantizerConfigPlan()
    for name, module in sim_model.named_modules():
        if any(name == native or name.startswith(native + '.') for native in recurrent_names):
            continue
        settings, _, _ = select_layer_config(
            name, type(module).__name__, layer_type_config, layer_name_config,
        )
        if settings is None and default_disable_quantization:
            continue
        settings = settings or {}
        # 先完整校验当前量化模型，再统一应用设置，避免过期配置被部分执行。
        _validate_input_config_size(name, module, settings)
        if settings.get('is_quantized') is False:
            continue
        bindings = [(role if role in ('weight', 'bias') else 'param', None, q)
                    for role, q in getattr(module, 'param_quantizers', {}).items()]
        bindings += [(role, index, q) for role in ('input', 'output')
                     for index, q in enumerate(getattr(module, f'{role}_quantizers', []))]
        for role, index, quantizer in bindings:
            domain_plan.request(quantizer, 'signed', default_config.get('signed'),
                                f'default_config.{name}.{role}', fallback=True)
            signs = settings.get('input_signeds') if role == 'input' else None
            signed = ((signs[index] if index < len(signs) else None) if signs is not None
                      else settings.get(f'{role}_signed'))
            domain_plan.request(quantizer, 'signed', signed, f'{name}.{role}[{index}]')
    for quantizer, settings in domain_plan.entries():
        if 'signed' in settings and hasattr(quantizer, 'signed'):
            quantizer.signed = settings['signed']

    # 遍历所有模块
    for name, module in sim_model.named_modules():
        module_type = type(module).__name__

        # Native operators parse their own stage configuration.
        if name in recurrent_names:
            continue

        # 确定使用哪个配置
        # 优先级：精确名称 > 类型 > 模式匹配 > 默认
        #   类型 > 模式：避免宽泛通配符（如 *.act*）意外覆盖子模块的类型配置；
        #   模式匹配保留在类型之后，专门用于无类型配置的父 Module（如 Snake2d 包装层的 alpha）。
        layer_config = None
        match_type = None
        matched_pattern = None

        layer_config, match_type, matched_pattern = select_layer_config(
            name, module_type, layer_type_config, layer_name_config,
        )
        if match_type in ('name', 'pattern'):
            stats['name_matched_count'] += 1
        elif match_type == 'type':
            stats['type_matched_count'] += 1

        # 4. 对于未匹配的模块，检查是否需要禁用量化
        if layer_config is None:
            has_quantizers = (
                (hasattr(module, 'param_quantizers') and module.param_quantizers) or
                (hasattr(module, 'output_quantizers') and len(module.output_quantizers) > 0 and any(q is not None for q in module.output_quantizers)) or
                (hasattr(module, 'input_quantizers') and len(module.input_quantizers) > 0 and any(q is not None for q in module.input_quantizers))
            )
            if default_disable_quantization and has_quantizers:
                _disable_quantization(module, name, verbose=False)
                stats['disabled_count'] += 1
                continue
            elif has_quantizers:
                layer_config = default_layer_config(default_bitwidth)
                match_type = 'default'
                stats['default_count'] += 1

        # 应用配置
        if layer_config:
            if layer_config.get('is_quantized') is False:
                _disable_quantization(module, name, verbose)
                stats['disabled_count'] += 1
                continue

            if 'per_channel_quantization' in layer_config:
                _set_weight_granularity(module, layer_config['per_channel_quantization'], name)

            # 设置权重量化参数
            if hasattr(module, 'param_quantizers') and 'weight' in module.param_quantizers:
                weight_quantizer = module.param_quantizers['weight']
                if weight_quantizer is not None:
                    changes = []
                    weight_bw = layer_config.get('weight_bitwidth')
                    if weight_bw:
                        weight_quantizer.bitwidth = weight_bw
                        changes.append(f"{weight_bw}-bit")
                    weight_sym = layer_config.get('weight_symmetric')
                    if weight_sym is not None:
                        weight_quantizer.symmetric = weight_sym
                        changes.append(f"{'sym' if weight_sym else 'asym'}")
                    if changes:
                        with log_details(verbose):
                            label = f"pattern: {matched_pattern}" if match_type == 'pattern' else match_type
                            print(f"  ✅ [{label}] {name}.weight: {', '.join(changes)}")
                    if 'Conv' in module_type:
                        stats['conv_count'] += 1
                    elif 'Linear' in module_type:
                        stats['linear_count'] += 1
                    elif 'Add' in module_type:
                        stats['add_count'] += 1
                    elif 'Multiply' in module_type:
                        stats['multiply_count'] += 1
                    elif 'Subtract' in module_type:
                        stats['subtract_count'] += 1
            
            # 设置 bias 量化参数（新增）
            if hasattr(module, 'param_quantizers') and 'bias' in module.param_quantizers:
                bias_quantizer = module.param_quantizers['bias']
                if bias_quantizer is not None:
                    changes = []
                    
                    # 位宽
                    bias_bw = layer_config.get('bias_bitwidth')
                    if bias_bw:
                        bias_quantizer.bitwidth = bias_bw
                        changes.append(f"{bias_bw}-bit")
                    
                    # bias 通常使用对称量化
                    bias_sym = layer_config.get('bias_symmetric')
                    if bias_sym is not None:
                        bias_quantizer.symmetric = bias_sym
                        changes.append(f"{'sym' if bias_sym else 'asym'}")
                    
                    if changes:
                        with log_details(verbose):
                            if match_type == 'pattern':
                                print(f"  ✅ [pattern: {matched_pattern}] {name}.bias: {', '.join(changes)}")
                            else:
                                print(f"  ✅ [{match_type}] {name}.bias: {', '.join(changes)}")
            
            # 设置通用参数量化器（param_bitwidth / param_symmetric）
            # 作用于所有非 weight/bias 的 param_quantizers 键，如 Snake2d 的 alpha
            param_bw = layer_config.get('param_bitwidth')
            param_sym = layer_config.get('param_symmetric')
            if (param_bw is not None or param_sym is not None) and hasattr(module, 'param_quantizers'):
                for param_key, param_quantizer in module.param_quantizers.items():
                    if param_key in ('weight', 'bias'):
                        continue  # weight/bias 已由专用字段处理
                    if param_quantizer is not None:
                        changes = []
                        if param_bw is not None:
                            param_quantizer.bitwidth = param_bw
                            changes.append(f"{param_bw}-bit")
                        if param_sym is not None:
                            param_quantizer.symmetric = param_sym
                            changes.append(f"{'sym' if param_sym else 'asym'}")
                        if changes:
                            with log_details(verbose):
                                prefix = f"pattern: {matched_pattern}" if match_type == 'pattern' else match_type
                                print(f"  ✅ [{prefix}] {name}.{param_key}: {', '.join(changes)}")

            # 设置输入量化参数
            if hasattr(module, 'input_quantizers') and len(module.input_quantizers) > 0:
                input_bws = layer_config.get('input_bitwidths')
                default_input_bw = layer_config.get('input_bitwidth')
                input_sym = layer_config.get('input_symmetric')
                for idx, input_quantizer in enumerate(module.input_quantizers):
                    if input_bws is not None:
                        input_bw = input_bws[idx] if idx < len(input_bws) else None
                    else:
                        input_bw = default_input_bw

                    # 若 slot 为 None 但配置了当前输入位宽，且是第 0 个输入（主输入），则创建新 quantizer
                    # （如 QuantizedVar / QuantizedSnake2d 因无 ONNX 映射，无法由 JSON config 自动创建）
                    # 仅对 idx==0 补建缺失 quantizer（QuantizedVar 等）；
                    # Mul/Add/Sub 的第二路 input 由 tutorial.json is_input_quantized 启用
                    # 标量输入槽（构造期已判定为“无 shape”并移除量化器）不得重建，否则会破坏
                    # 训练/reload 的量化器集合一致性，并使导出 encodings 重新包含标量路参数。
                    _is_scalar_slot = idx in getattr(module, "_scalar_input_slots", set())
                    if (input_quantizer is None and idx == 0 and input_bw is not None
                            and match_type != 'default' and not _is_scalar_slot):
                        try:
                            from aimet_torch.v2.quantization.affine import QuantizeDequantize
                            import torch.nn as _nn
                            sym = input_sym if input_sym is not None else True
                            signed = layer_config.get('input_signed', default_config.get('signed', True))
                            signs = layer_config.get('input_signeds')
                            if signs is not None and idx < len(signs) and signs[idx] is not None:
                                signed = signs[idx]
                            new_q = QuantizeDequantize(shape=(), bitwidth=input_bw, symmetric=sym, signed=signed)
                            q_device = _infer_quant_module_device(module)
                            if q_device is not None:
                                new_q = new_q.to(q_device)
                            # nn.ModuleList 不支持直接用索引赋值 None 元素，需重建整个列表
                            slots = list(module.input_quantizers)
                            slots[idx] = new_q
                            module.input_quantizers = _nn.ModuleList(slots)
                            input_quantizer = new_q
                            with log_details(verbose):
                                label = f"pattern: {matched_pattern}" if match_type == 'pattern' else match_type
                                print(f"  ➕ [{label}] {name}.input[{idx}]: 创建新 quantizer {input_bw}-bit {'sym' if sym else 'asym'}")
                        except Exception as _e:
                            with log_details(verbose):
                                print(f"  ⚠️  {name}.input[{idx}]: 创建 quantizer 失败 - {_e}")

                    if input_quantizer is not None:
                        changes = []

                        if input_bw:
                            input_quantizer.bitwidth = input_bw
                            changes.append(f"{input_bw}-bit")

                        if input_sym is not None:
                            input_quantizer.symmetric = input_sym
                            changes.append(f"{'sym' if input_sym else 'asym'}")

                        if changes:
                            with log_details(verbose):
                                label = f"pattern: {matched_pattern}" if match_type == 'pattern' else match_type
                                if len(module.input_quantizers) > 1:
                                    print(f"  ✅ [{label}] {name}.input[{idx}]: {', '.join(changes)}")
                                else:
                                    print(f"  ✅ [{label}] {name}.input: {', '.join(changes)}")
            
            # 设置输出量化参数
            if hasattr(module, 'output_quantizers') and len(module.output_quantizers) > 0:
                output_quantizer = module.output_quantizers[0]
                output_bw = layer_config.get('output_bitwidth')
                output_sym = layer_config.get('output_symmetric')
                if output_quantizer is None and output_bw is not None:
                    try:
                        from aimet_torch.v2.quantization.affine import QuantizeDequantize
                        import torch.nn as _nn
                        sym = output_sym if output_sym is not None else True
                        signed = layer_config.get('output_signed', default_config.get('signed', True))
                        new_q = QuantizeDequantize(shape=(), bitwidth=output_bw, symmetric=sym, signed=signed)
                        slots = list(module.output_quantizers)
                        slots[0] = new_q
                        module.output_quantizers = _nn.ModuleList(slots)
                        output_quantizer = new_q
                        with log_details(verbose):
                            label = f"pattern: {matched_pattern}" if match_type == 'pattern' else match_type
                            print(f"  ➕ [{label}] {name}.output[0]: 创建新 quantizer {output_bw}-bit {'sym' if sym else 'asym'}")
                    except Exception as _e:
                        with log_details(verbose):
                            print(f"  ⚠️  {name}.output[0]: 创建 quantizer 失败 - {_e}")
                if output_quantizer is not None:
                    changes = []
                    
                    # 位宽
                    if output_bw:
                        output_quantizer.bitwidth = output_bw
                        changes.append(f"{output_bw}-bit")
                    
                    # 对称性
                    if output_sym is not None:
                        output_quantizer.symmetric = output_sym
                        changes.append(f"{'sym' if output_sym else 'asym'}")
                    
                    if changes:
                        with log_details(verbose):
                            # 只在没有设置权重时打印，避免重复
                            if not (hasattr(module, 'param_quantizers') and 'weight' in module.param_quantizers):
                                print(f"  ✅ [{match_type}] {name}.output: {', '.join(changes)}")
                    
                    # 统计不同类型的层（只统计有输出量化器的层）
                    if 'Tanh' in module_type or 'Sigmoid' in module_type or 'ReLU' in module_type:
                        stats['activation_count'] += 1
                    elif 'Add' in module_type:
                        stats['add_count'] += 1
                    elif 'Multiply' in module_type:
                        stats['multiply_count'] += 1
                    elif 'Subtract' in module_type:
                        stats['subtract_count'] += 1
    
    for name, module, op in recurrent_modules:
        module.set_module_name(name)
        module.load_bitwidth_config(node_override_config_file, verbose=verbose)
        key = op.package
        stats[f"{key}_count"] = stats.get(f"{key}_count", 0) + 1
        for state in ("enabled", "disabled"):
            stats.setdefault(f"{key}_{state}", 0)
        state = "enabled" if module.use_quantization else "disabled"
        stats[f"{key}_{state}"] += 1

    # 打印统计
    with log_details(verbose):
        print("="*70)
        print(f"📊 位宽设置统计:")
        print(f"  • Conv 层:             {stats['conv_count']} 个")
        print(f"  • Linear 层:           {stats['linear_count']} 个")
        print(f"  • Add 层:              {stats['add_count']} 个")
        print(f"  • Multiply 层:         {stats['multiply_count']} 个")
        print(f"  • Subtract 层:         {stats['subtract_count']} 个")
        print(f"  • 激活函数层:          {stats['activation_count']} 个")
        for op in dict((op.package, op) for _, _, op in recurrent_modules).values():
            key = op.package
            print(f"  • {op.module_type.__name__}: {stats[f'{key}_count']} 个 "
                  f"(启用量化: {stats[f'{key}_enabled']}, 未启用: {stats[f'{key}_disabled']})")
        print(f"  • 禁用量化层:          {stats['disabled_count']} 个")
        print(f"  • 按名称匹配:          {stats['name_matched_count']} 个")
        print(f"  • 按类型匹配:          {stats['type_matched_count']} 个")
        print(f"  • 使用默认值:          {stats['default_count']} 个")
        print("="*70)

    return stats


@deprecated("Use apply_node_override_config instead.")
def apply_mixed_precision_bitwidth(sim_model, config_file: str, verbose: bool = True) -> Dict[str, int]:
    """Compatibility entry point for JSON2 node overrides."""
    return apply_node_override_config(sim_model, config_file, verbose=verbose)


def _infer_quant_module_device(module) -> "torch.device | None":
    """从已有 quantizer / 参数 / buffer 推断模块设备。"""
    import torch
    for qlist in (
        getattr(module, "input_quantizers", []),
        getattr(module, "output_quantizers", []),
    ):
        for q in qlist:
            if q is not None:
                try:
                    return next(q.parameters()).device
                except StopIteration:
                    pass
    for p in module.parameters(recurse=False):
        return p.device
    for b in module.buffers(recurse=False):
        return b.device
    return None


def _disable_quantization(module, name: str, verbose: bool):
    """
    禁用模块的量化（辅助函数）
    
    Args:
        module: 要禁用量化的模块
        name: 模块名称
        verbose: 是否打印详细信息
    """
    # 移除输出量化器
    if hasattr(module, 'output_quantizers') and len(module.output_quantizers) > 0:
        for idx in range(len(module.output_quantizers)):
            if module.output_quantizers[idx] is not None:
                with log_details(verbose):
                    print(f"  🚫 {name}: 禁用输出量化器 [{idx}]")
                module.output_quantizers[idx] = None
    
    # 移除输入量化器
    if hasattr(module, 'input_quantizers') and len(module.input_quantizers) > 0:
        for idx in range(len(module.input_quantizers)):
            if module.input_quantizers[idx] is not None:
                with log_details(verbose):
                    print(f"  🚫 {name}: 禁用输入量化器 [{idx}]")
                module.input_quantizers[idx] = None
    
    # 移除参数量化器
    if hasattr(module, 'param_quantizers'):
        for param_name in list(module.param_quantizers.keys()):
            if module.param_quantizers[param_name] is not None:
                with log_details(verbose):
                    print(f"  🚫 {name}: 禁用参数量化器 [{param_name}]")
                module.param_quantizers[param_name] = None



@logged_operation
def check_bn_params_status(model, verbose: bool = True) -> Dict[str, Any]:
    """
    检查 BatchNorm 参数的状态（是否可训练、是否存在）
    
    这个函数用于诊断 BatchNorm affine 参数的状态，帮助排查 QAT 训练问题。
    
    Args:
        model: PyTorch 模型或 AIMET QuantizationSimModel.model
        verbose: 是否打印详细信息
    
    Returns:
        结果字典，包含：
        - bn_modules: BatchNorm 模块的名称和对象列表
        - bn_module_count: BatchNorm 模块数量
        - trainable_affine_params: 可训练的 affine 参数列表
        - frozen_affine_params: 冻结的 affine 参数列表
        - total_affine_params: affine 参数总数
    """
    owners = _batchnorm_modules(model)
    bn_modules = [(name, module) for name, module in model.named_modules() if module in owners]
    affine_params = _bn_affine_parameters(owners)
    trainable_affine_params = []
    frozen_affine_params = []
    for name, param in model.named_parameters():
        if param not in affine_params:
            continue
        if param.requires_grad:
            trainable_affine_params.append(name)
        else:
            frozen_affine_params.append(name)
    
    with log_details(verbose):
        print("\n" + "="*70)
        print("BatchNorm 参数状态检查")
        print("="*70)
        print(f"发现 BatchNorm 模块:     {len(bn_modules)} 个")
        
        if bn_modules:
            print("\nBatchNorm 模块列表:")
            for bn_name, bn_module in bn_modules:
                affine_status = "affine=True" if hasattr(bn_module, 'weight') and bn_module.weight is not None else "affine=False"
                training_status = "train" if bn_module.training else "eval"
                print(f"  - {bn_name}: {type(bn_module).__name__} ({affine_status}, {training_status})")
        
        print(f"\n可训练的 affine 参数:   {len(trainable_affine_params)} 个")
        if trainable_affine_params:
            print("  ⚠️  警告：以下 BN affine 参数仍可训练（可能导致 QAT 不稳定）:")
            for param_name in trainable_affine_params:
                print(f"      - {param_name}")
        
        print(f"\n冻结的 affine 参数:     {len(frozen_affine_params)} 个")
        if frozen_affine_params and len(frozen_affine_params) <= 10:
            print("  ✅ 已冻结的参数:")
            for param_name in frozen_affine_params:
                print(f"      - {param_name}")
        
        if trainable_affine_params:
            print("\n💡 建议：在 QAT 训练前调用 freeze_quantizer_parameters(sim.model, freeze_bn_affine=True)")
        else:
            print("\n✅ 所有 BatchNorm affine 参数已正确冻结")
        
        print("="*70 + "\n")
    
    return {
        'bn_modules': bn_modules,
        'bn_module_count': len(bn_modules),
        'trainable_affine_params': trainable_affine_params,
        'frozen_affine_params': frozen_affine_params,
        'total_affine_params': len(trainable_affine_params) + len(frozen_affine_params)
    }


def _bias_alignment_candidates(model, *, calibrated=True):
    import torch.nn as nn
    from aimet_torch.v2.nn import QuantizationMixin
    from aimet_torch.v2.quantization.affine.quantizer import AffineQuantizerBase
    from aimet_common.power_of_2 import bias_alignment_issues, raise_bias_alignment_errors

    stats = {'total_conv': 0, 'modified_conv': 0, 'skipped': [], 'scale_changes': []}
    conv_types = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d,
                  nn.ConvTranspose2d, nn.ConvTranspose3d, nn.Linear)
    candidates, errors = [], []
    for name, module in model.named_modules():
        if not isinstance(module, conv_types):
            continue
        stats['total_conv'] += 1
        if module.bias is None or not isinstance(module, QuantizationMixin):
            stats['skipped'].append((name, 'no bias or not quantized'))
            continue
        bias_q = module.param_quantizers['bias']
        if not isinstance(bias_q, AffineQuantizerBase) or not getattr(bias_q, 'enabled', True):
            stats['skipped'].append((name, 'bias quantization disabled or not integer'))
            continue
        weight_q = module.param_quantizers['weight']
        input_q = module.input_quantizers[0] if module.input_quantizers else None
        issues = bias_alignment_issues(
            (('input', input_q), ('weight', weight_q), ('bias', bias_q)),
            lambda quantizer: isinstance(quantizer, AffineQuantizerBase),
            calibrated=calibrated,
        )
        if issues:
            errors.append(f"{name or '<root>'}: {', '.join(issues)}")
            continue
        candidates.append((name, module, input_q, weight_q, bias_q))
    raise_bias_alignment_errors(errors, model)
    return candidates, stats


def _align_conv_bias_scale(model, verbose: bool = True, bias_bitwidth: int | None = None) -> Dict[str, Any]:
    """Align Conv/Linear bias to the accumulator grid, rejecting unrepresentable values.

    The requested signed bias width is applied to the actual PyTorch quantizer.
    All candidate bias grids are checked before any bias quantizer is replaced.
    """
    import copy
    import torch
    from aimet_common.power_of_2 import validate_bias_bitwidth, validate_bias_values
    from aimet_common.rx_config import quantization_config_hint, quantization_option

    bias_bitwidth = quantization_option(model, "bias_alignment", "bitwidth", bias_bitwidth, 32)
    validate_bias_bitwidth(bias_bitwidth)
    candidates, stats = _bias_alignment_candidates(model)

    pending = []
    shared = {}
    for name, module, input_q, weight_q, bias_q in candidates:
        sx = input_q.get_scale().detach()
        sw = weight_q.get_scale().detach()
        if sx.numel() != 1:
            raise ValueError(
                f"{name} 的 bias 对齐要求逐张量输入 scale。请在{quantization_config_hint(model)}中"
                "将对应算子的 input_per_channel_quantization 设为 false，并重新校准。"
            )
        if sw.numel() not in (1, module.bias.numel()):
            raise ValueError(f"{name} 的权重 scale 数量须为 1 或与 bias 通道数一致。")
        target = (sx.reshape(()) * sw.reshape(-1)).to(module.bias.device)
        validate_bias_values(module.bias.detach().double().cpu().numpy(),
                             target.double().cpu().numpy(), bias_bitwidth, name=name, model=model)

        if not all(bias_q._is_overwrite_allowed.values()):
            if (bias_q.bitwidth != bias_bitwidth or not bias_q.signed or not bias_q.symmetric
                    or not torch.all(bias_q.get_scale().flatten() == target)):
                raise ValueError(f"{name} 的 bias 已冻结且不匹配累加器网格")
            continue

        aligned = copy.deepcopy(bias_q)
        aligned.bitwidth = bias_bitwidth
        aligned.signed = True
        aligned.symmetric = True
        aligned._reparametrize_to_scale_offset()
        if target.numel() == 1:
            target = target.reshape(()).expand_as(aligned.scale)
        elif target.numel() == aligned.scale.numel():
            target = target.reshape_as(aligned.scale)
        else:
            raise ValueError(
                f"{name} 的 bias 量化网格无法容纳各输出通道的 scale。"
                f"请在{quantization_config_hint(model)}中检查对应算子的 params.bias.per_channel_quantization。"
            )
        with torch.no_grad():
            aligned.scale.copy_(target)
        if not torch.equal(aligned.get_scale(), target):
            raise ValueError(f"{name}: bias accumulator scale is below the quantizer's representable scale range")
        other, original = shared.setdefault(id(bias_q), (name, aligned))
        if not torch.equal(original.get_scale(), target):
            raise ValueError(f"{name} 和 {other} 共享 bias 但 Sx * Sw 不同，请检查"
                             f"{quantization_config_hint(model)}或关闭 defaults.bias_alignment.enabled。")
        pending.append((name, module, original, sx, sw, bias_q.get_scale().detach().clone(), target))

    for name, module, aligned, sx, sw, previous, target in pending:
        module.param_quantizers['bias'] = aligned
        stats['modified_conv'] += 1
        stats['scale_changes'].append({
            'layer': name, 'Sx': sx.cpu().tolist(), 'Sw': sw.cpu().tolist(),
            'Sb_old': previous.cpu().tolist(), 'Sb_new': target.cpu().tolist(),
            'bias_bitwidth': bias_bitwidth, 'is_per_channel': target.numel() > 1,
        })
        with log_details(verbose):
            print(f"{name}: bias aligned to Sx*Sw, signed {bias_bitwidth}-bit; range checked")
    return stats
