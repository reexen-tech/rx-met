# QuantGRU 配置说明

本目录保存 [gru_quant_bitwidth_config.json](gru_quant_bitwidth_config.json)，用于
`QuantGRU.load_bitwidth_config()`。完整使用流程见[模块 README](../../README.md)，
算子计算与 scale 推导见[量化计算流程](../../docs/GRU量化计算流程.md)。

## 配置层次

使用 rx-met 整数 QuantSim 时，GRU 默认参与量化，可以省略整个 `GRU_config`。JSON1 的 `defaults.activations` 和 `defaults.params` 提供默认属性，`op_type.Gemm`、`Sigmoid`、`Tanh`、`Mul` 按内部算子的实际端口覆盖。显式 `operator_config` 优先于类型规则，JSON2 命名节点优先级最高。普通算子的 TE、VE 开关不关闭原生量化点。

下面的 JSON1 把更新门输出设为无符号 8 位，输入权重使用逐通道网格。

```json
{
  "GRU_config": {
    "operator_config": {
      "update_gate_output": {"bitwidth": 8, "signed": false},
      "weight_ih": {"bitwidth": 8, "granularity": "per_channel"}
    }
  }
}
```

## 整层配置

只需整网 Po2 时设置 `defaults.power_of_2`。需要原生校准阶段的例外时，才在 `GRU_config.quantization_config` 填写下列字段。

| 字段 | 配置值与行为 |
| --- | --- |
| `power_of_2.enabled` | `true` 在原生校准阶段使用 Po2，`false` 使用仿射网格。两种情况下仍会执行已启用的整网转换 |
| `power_of_2.method` | `cover_range` 或 `round` |
| `power_of_2.tolerance` | 有限非负数，仅 `cover_range` 使用 |
| `is_quantized` | 兼容整层开关，显式 `false` 使该层走浮点路径 |

单独构造 QuantGRU 默认关闭量化。随附的独立算子配置显式开启量化。使用 rx-met 的完整 JSON1 时，`load_bitwidth_config()` 会加载继承值。没有整网转换步骤时，继承的 Po2 直接在校准时应用。

旧 `use_quantization` 与 `is_quantized` 同义。旧 `scale_mode` 的 `pot2`、`affine` 对应 `power_of_2.enabled` 的 `true`、`false`。旧 `po2_method` 和 `po2_tolerance` 分别对应块内 `method` 和 `tolerance`。旧 `default_config.disable_quantization` 取反后对应整层开关。Python 属性仍叫 `use_quantization`。

## 算子配置字段

| 字段 | 含义 |
| --- | --- |
| `bitwidth` | 整数量化位宽，范围为 1 至 32，实际限制见下文 |
| `is_symmetric` | `true` 使用对称标定。权重和偏置必须使用对称标定 |
| `signed` | `true` 采用 INT，`false` 采用 UINT，与旧字段 `is_unsigned` 取值相反 |
| `granularity` | 仅权重和 bias，接受 `per_tensor`、`per_gate`、`per_channel`，旧 `quantization_granularity` 仍接受对应大写值 |

新建算子使用下表中的原生初值。单独加载稀疏原生配置时，缺失的整个条目保留实例设置，已列出的点使用显式属性和加载器缺省值。使用 rx-met JSON1 时，省略的可继承属性与 `null` 等效。32 位量化使用 INT32 范围，实际可用位宽还受存储类型、累加宽度和模型数值分布约束。

## 算子名称与初始配置

以下表格描述新建实例在加载 JSON 之前的配置。所有条目的初始位宽均为 8。

| JSON 算子名称 | 用途 | `is_symmetric` | `signed` |
| --- | --- | --- | --- |
| `input` | 当前输入序列 | `true` | `true` |
| `output` | 每个时间步的隐藏状态 | `true` | `true` |
| `weight_ih`、`weight_hh` | 输入权重、循环权重 | `true` | `true` |
| `bias_ih`、`bias_hh` | 输入偏置、循环偏置 | `true` | `true` |
| `weight_ih_linear`、`weight_hh_linear` | 两路矩阵乘与偏置相加结果 | `true` | `true` |
| `update_gate_input`、`reset_gate_input` | sigmoid 输入 | `true` | `true` |
| `update_gate_output`、`reset_gate_output` | sigmoid 输出 | `true` | `false` |
| `new_gate_input` | tanh 输入 | `true` | `true` |
| `new_gate_output` | tanh 输出 | `true` | `true` |
| `mul_reset_hidden` | 重置门与隐藏线性结果的乘积 | `true` | `true` |
| `mul_old_contribution` | 更新门与旧隐藏状态的乘积 | `true` | `true` |
| `mul_new_contribution` | 候选状态对新隐藏状态的贡献 | `true` | `true` |

三个 `mul_*` 条目仍用于配置、校准与参数表示。执行内核将这些乘积直接对齐到目标
量化空间，计算关系见[量化计算流程](../../docs/GRU量化计算流程.md)。

`weight_ih`、`weight_hh`、`bias_ih` 和 `bias_hh` 支持以下粒度：

| 粒度 | scale 共享范围 |
| --- | --- |
| `per_tensor` | 整个参数张量 |
| `per_gate` | 每个门，合计三个 scale |
| `per_channel` | 每个门的每个输出通道，合计 `3 * hidden_size` 个 scale |

## Scale 与整数范围

实数与量化整数的关系为：

```text
q = clamp(round(x / scale) + zero_point, qmin, qmax)
x_hat = scale * (q - zero_point)
```

公共整数前向先对 `x / scale` 舍入，再加零点；`round` 使用 round half to even，
例如 `1.5 -> 2`、`2.5 -> 2`。逐位对齐时使用执行后端的有效 scale；输入输出网格
可通过 `get_io_quant_meta()` 查询。

affine 模式保存连续 scale，定点执行时将缩放比编码为乘子和移位。Po2 模式的 scale
为 `2^-n`，按默认 `CoverRange` 规则生成。
`enable_po2(method="cover_range", tolerance=0.02)` 以严格的相对误差 `< tolerance`
判断校准范围跨度是否接近 2 的幂：
满足时取最近的 Po2 scale，否则向上取 Po2 scale；`round` 始终取最近值。
因此容差 `0` 与默认 `0.02` 的结果可能不同，不存在对所有模型都更优的容差。
方法参数中的容差必须是有限非负数；传入 C++ 后使用 float32，会溢出为无穷大或
从正数下溢为 0 的值也会被拒绝。

| 位宽 | 有符号范围 | 无符号范围 |
| --- | --- | --- |
| 1 至 31 | `[-2^(b-1), 2^(b-1)-1]` | `[0, 2^b-1]` |
| 32 | `[-2147483648, 2147483647]` | 按 INT32 范围处理 |

## 加载和调整

配置加载位于校准之前，已校准或已加载量化参数的实例会跳过
`load_bitwidth_config()`。重新标定使用以下顺序：

```python
import torch

gru.set_quant_params_locked(False)
gru.reset_calibration()
gru.load_bitwidth_config(
    "pytorch/config/gru_quant_bitwidth_config.json"
)
gru.calibrating = True
with torch.no_grad():
    for inputs in calibration_loader:
        gru(inputs.to(device="cuda", dtype=torch.float32))
gru.calibrating = False
gru.finalize_calibration()
```

以上片段从 QuantGRU 目录解析路径。`gru` 为已创建的 CUDA QuantGRU 实例，
`calibration_loader` 返回与该实例输入布局一致的代表性张量。

`set_all_bitwidth(bitwidth, is_symmetric=True)` 设置统一位宽和激活对称性，权重、
偏置保持对称。已有标定参数可通过 `adjust_quant_config()` 显式设置
`bitwidth`、`is_symmetric`、`scale` 和 `zero_point`。修改位宽后，调用方负责
提供配套 scale 或重新标定，并验证输出变化。权重和偏置的 `scale` 必须传入与当前
逐通道数组等长的列表，不能传标量广播。该方法不自动重新校准；双向模型的直接 scale
修改只作用于正向参数，调整整个双向模型时应重新校准两方向。

`get_quant_config()` 返回当前位宽和对称性。标定完成后，结果还包含可用的
`scale` 和 `zero_point`。权重、偏置 scale 以逐通道数组表示：

```python
config = gru.get_quant_config("update_gate_output")
print(config["bitwidth"], config["is_symmetric"])
print(config.get("scale"), config.get("zero_point"))
```

## 校准与执行属性

这些属性在 Python 实例上设置：

| 属性 | 初始值 | 用途 |
| --- | --- | --- |
| `calibration_method` | `"minmax"` | MinMax 范围统计；`"sqnr"` 使用直方图误差搜索；`"percentile"` 使用百分位裁剪 |
| `percentile_value` | `100.0` | Percentile 校准百分位 |
| `quant_storage_dtype` | `"float32"` | CUDA 下选择 FP32 量化码、SGEMM 和浮点重缩放；`"int32"` 选择整数矩阵乘与重缩放。CPU 下两者均使用整数核心，仅返回的量化码缓存类型不同 |
| `calibrating` | `False` | 收集校准数据 |
| `export_mode` | `False` | ONNX 图导出 |

CUDA 两种 carrier 的量化激活均由构建开关 `USE_REAL_ACTIVATION` 选择 LUT 或真实
sigmoid/tanh，独立于 `quant_storage_dtype`。构建方式和载体精度限制见
[模块 README](../../README.md#环境与安装)。

## 错误与验证

| 条件 | 结果与处理 |
| --- | --- |
| JSON 含未知算子名 | 加载器抛出 `ValueError`，并列出支持的名称 |
| 位宽超出 1 至 32 | 加载器抛出 `ValueError` |
| 权重或偏置采用非对称配置 | 校准接口报告配置错误；参数使用 `is_symmetric=true` |
| 量化启用时缺少校准数据和量化参数 | 前向报告校准状态错误；先完成校准或加载导出参数 |
| 配置或校准数据变化 | 参数更新后重新评估误差、范围覆盖和保存重载一致性 |

性能与精度结果记录模型、校准数据、位宽、scale 模式和执行后端。
