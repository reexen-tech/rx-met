# 示例量化配置

KWS 和 ONNX PTQ 示例默认使用本目录的两份 JSON。示例先按基础配置创建
`QuantizationSimModel`，再应用位宽配置，校准后独立对齐普通层 bias，再评估 PTQ。运行方法见[示例说明](../README.md)，
下文的普通层匹配优先级适用于 KWS 使用的 PyTorch 路径。

| 文件 | 用途 |
| --- | --- |
| [`mrnn_quantsim_config_custom_mixed_precision_v2.json`](mrnn_quantsim_config_custom_mixed_precision_v2.json) | 基础量化规则：是否量化、对称性、per-channel |
| [`quick_start_full_quant.json`](quick_start_full_quant.json) | 普通层位宽，以及 `GRU_config`、`LSTM_config` |

PyTorch v2 整数 QuantSim 创建后会自动启用已有 QuantGRU / QuantLSTM 的内部量化，
只使用基础配置也可完成循环层校准与量化。位宽配置用于按需覆盖普通层和循环层设置；
省略循环层开关保留当前状态，显式禁用仍生效。原生内部位宽沿用算子配置，不随 QuantSim
的通用默认位宽统一改变。默认行为和调用顺序见[量化配置参考](../../docs/Quant_config.md)。

KWS 的 `--rnn-type` 决定模型使用的循环算子。两个配置节可以同时放在完整 JSON 中，
模型中的循环算子只读取各自的配置。可用 `--quant-config` 指定另一份位宽配置；改动量化参数后
重新校准。普通 Conv/Linear（ONNX 的 Conv/ConvTranspose/Gemm/MatMul）中已启用的 bias
在校准后按 INT32、`Sb = Sx * Sw` 对齐，标准示例的最终 bias 位宽由该步骤确定。
Po2 是可选转换；示例默认演示转换，随后按新 scale 重新对齐普通 bias。
整块注释 Po2 调用后，仍可导出和恢复 affine PTQ；KWS 的 QAT 沿用最终选定的固定网格。
这不改变 `GRU_config` / `LSTM_config` 控制的内部 bias 位宽与独立网格。

## 普通层

`layer_type_config` 控制卷积、全连接等普通层。类型名对应 QuantSim 模型中的类名，
例如 `QuantizedConv2d`、`QuantizedLinear`；它不控制 GRU / LSTM 的内部量化。

匹配优先级：`layer_name_config` 精确名 → `layer_type_config` → 名称通配符 → 默认配置。
`default_bitwidth.weight` 为未匹配普通层设置权重位宽，`default_bitwidth.output`
同时设置其输入和输出位宽；省略字段保留现有值。匹配规则按整条选择，不逐字段继承
低优先级规则。普通层位宽字段接受 2 到 32 的整数；`default_config.disable_quantization`
控制未匹配普通层，单条规则的 `disable_quantization` 控制该规则匹配的层。

按 MatMul 名称设置 `"input_bitwidths": [8, 8]` 可将左右操作数设为 8 位，
`[8, null]` 只覆盖左侧；该名称规则优先于 `default_bitwidth` 中的默认激活位宽。Torch 和 ONNX
均支持，ONNX 会为已有上游输出及共享模型输入的 MatMul 分支保留独立输入网格。
规范化为 Linear 后，原 MatMul 的右输入配置映射到权重，显式 `weight_*` 设置优先。

## GRU 与 LSTM 的区别

| 内容 | `GRU_config` | `LSTM_config` |
| --- | --- | --- |
| 量化开关 | `default_config.disable_quantization` | `use_quantization` |
| 内部算子配置 | `operator_config` | `quant_config.operators` |
| 参数粒度字段 | `quantization_granularity` | `granularity` |
| 参数粒度值 | `PER_TENSOR` / `PER_GATE` / `PER_CHANNEL` | `per_tensor` / `per_gate` / `per_channel` |
| 循环状态 | 隐藏状态 `output` | 隐藏状态 `output`、细胞状态 `cell_state` |

GRU 示例的各量化点和说明已列在完整 JSON 的 `GRU_config` 中。
LSTM 使用独立的原生配置格式，不能只把 GRU 配置节改名后复用。
若需保留浮点循环层，在创建 QuantSim 后、校准或加载编码前应用
`GRU_config.default_config.disable_quantization=true` 或 `LSTM_config.use_quantization=false`。

两种算子的所有量化点默认均为对称量化，新建实例省略算子条目或 `is_symmetric`
不会启用非对称量化；激活量化点仍可显式配置 `is_symmetric=false`。
sigmoid 门输出的默认无符号设置与对称性独立。

## LSTM 配置示例

以下配置节放在完整 JSON 顶层，与 `layer_type_config`、`GRU_config` 同级：

```json
{
  "LSTM_config": {
    "use_quantization": true,
    "quant_config": {
      "schema_version": 1,
      "operators": {
        "input": {"bitwidth": 8},
        "output": {"bitwidth": 8},
        "cell_state": {"bitwidth": 16},
        "weight_ih": {"bitwidth": 8, "granularity": "per_channel"},
        "weight_hh": {"bitwidth": 8, "granularity": "per_channel"}
      }
    }
  }
}
```

- `input` 是输入序列；`output` 是隐藏状态 h，同时作为序列输出和下一时间步输入。
- `cell_state` 是细胞状态 c。本示例设置为 16 位，用于演示混合位宽；是否需要调整应通过任务精度评估决定。
- `weight_ih` / `weight_hh` 分别为输入权重、循环权重；`bias_ih` / `bias_hh` 为对应偏置。
- 权重和偏置使用有符号对称量化，支持 2 到 32 位及三种参数粒度。激活和状态使用 per-tensor，可设置 `is_symmetric`、`is_unsigned`；有符号对称模式支持 2 到 32 位，有符号非对称模式支持 1 到 32 位，无符号模式支持 1 到 31 位。`UINT32` 和有符号对称 `INT1` 会报错。
- 未列出的量化点沿用算子默认配置，默认位宽为 8。门计算可以通过 `input_gate_input`、`forget_gate_input`、`cell_gate_input`、`output_gate_input` 及其 `_output` 配置；`cell_tanh_output` 控制细胞状态经过 tanh 后的量化点。
- rx-met 的阶段保存和 ONNX 导出均将两组 bias 合并，因此 `bias_ih` / `bias_hh` 位宽应一致。

`comment` 字段用于配置说明。配置在校准前生效；已有量化参数时改变配置需先清除旧校准结果。
恢复模型时，使用同次保存的权重与 encodings，并保持网络类型和配置一致。

## Po2 策略

校准后整网转换使用 `apply_power_of_2_workflow(model, method="cover_range", tolerance=0.02)`，
同一组参数控制普通量化器、GRU 和 LSTM。`tolerance=0.0` 关闭近幂次容差分支；
`method="round"` 改为就近取整，内部 bias 仍遵循算子的安全范围规则。

示例先校准 affine 网格，再通过上述接口按需执行 Po2。参数约束、旧算子包兼容要求及
消融实验的起始状态见[校准和 Power-of-2](../../docs/Quant_config.md#校准和-power-of-2)。

## MFCC 前处理与 Log 量化边界

当前 KWS 示例在分类网络外以浮点计算 MFCC；QuantSim 校准和导出的 ONNX 接收
`[1,49,20]` 特征，不包含 MFCC 中的 Clamp/Log。配置中的相应类型规则仅在模型内
存在这些模块时生效。恢复或部署时仍需使用检查点保存的前处理参数。

若将 MFCC 放回量化图，Log 前的低位宽 QDQ 可能把 epsilon 和弱信号舍入为零；
Log 输出量化又可能将负无穷截为有限值，因此最终输出有限不能证明内部定义域和
小信号保真正确。外置浮点前处理不证明整数 MFCC 满足这一约束，量化前处理需要
单独验证其数值行为和任务精度。
