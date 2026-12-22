# 接入 QuantGRU 和 QuantLSTM

QuantGRU 和 QuantLSTM 自行完成内部量化，AIMET 管理模型其余部分，并提供统一的
校准、QAT 和整模型导出入口。本文说明两种算子在 rx-met 中的调用顺序、框架协作和
部署约束；算子自身的配置字段、编码布局和方法语义由对应接口参考维护。

| 当前任务 | 阅读入口 |
| --- | --- |
| 在已安装的 rx-met 中接入自己的模型 | [PyTorch 模型量化](pytorch.md)，循环层要求见下文 |
| 运行 KWS | [运行示例](../../examples/README.md) |

## 使用与配置

通过应用包安装的用户已经具备对应的算子 wheel，无需为整模型量化再次独立编译。
通过 PyTorch 路径量化 GRU/LSTM 并导出 RX-MET 编译器编码时，需要将模型中的
`torch.nn.GRU` / `torch.nn.LSTM` 显式替换为 `QuantGRU` / `QuantLSTM`。
`prepare_model()` 保留已有的原生循环层，不自动完成这项替换。

AIMET 对普通 GRU/LSTM 的默认包装在整个循环算子调用前后，对输入、初始状态、参数、
输出和最终状态执行量化与反量化（QDQ）。QuantGRU / QuantLSTM 进一步在循环计算中
校准和量化每个时间步的门控、中间结果及状态更新，并导出相应的 `internal_ops` 编码。
内部量化点继承可用的全局属性和类型规则，按需用 `GRU_config.operator_config` 或 `LSTM_config.operator_config` 覆盖。LSTM 的 `cell_state` 继承全局输出位宽、符号和对称性，独立统计自己的 scale 与零点。
RX-MET 编译器导出校验要求已量化的标准 GRU/LSTM 节点具有原生打包编码，只有普通
输入、输出和参数编码时会报错。因此，这条部署路径需要使用对应的原生循环算子。

| 约束 | QuantGRU / QuantLSTM |
| --- | --- |
| 结构 | 单层、`dropout=0`、单向或双向、可选 bias；LSTM 不支持 projection |
| 数据 | 三维 CPU/CUDA float32 Tensor，布局与原模型一致；使用 `PackedSequence` 或无 batch 维的模型须先适配输入 |
| CPU | `eval()` 下的浮点前向、校准、PTQ、Po2、保存恢复和 ONNX 导出；实际反向传播报错 |
| CUDA | 浮点训练、校准、PTQ 和 QAT |
| 安装 | 使用与设备匹配的 CPU/CUDA wheel；CUDA binding 不隐式回退到 CPU |

上述可选 bias 指常规 PyTorch 前向。当前 QuantGRU 的 ONNX 导出要求 `bias=True`，
即使关闭量化也不能导出无 bias GRU；QuantLSTM 支持无 bias 导出。需要部署无 bias
GRU 时，可在创建 QuantSim 前改用 `bias=True` 并将两个 bias 参数置零，验证浮点等价性；
这仍会引入 bias 量化点，需重新校准并验证量化结果。

普通 CPU 前向无需额外关闭梯度；推荐 `torch.no_grad()` 或
`torch.inference_mode()` 减少推理开销。已有 ONNX 模型可直接进入 ONNX PTQ，
工具会自动识别受支持的标准 GRU/LSTM 节点并调用原生适配器。支持范围及输入限制见
[ONNX GRU/LSTM 适配](onnx.md#gru--lstm-原生适配)。

以下片段将已经加载浮点权重的单个 `nn.GRU` / `nn.LSTM` 转为对应原生算子，
保留权重、方向、bias、布局、设备、参数冻结状态和训练模式。`model.encoder.rnn` 代表模型中实际的
循环层属性；如果有多个循环层，需要逐一替换。

```python
import torch
from torch import nn
from quant_gru import QuantGRU
from quant_lstm import QuantLSTM

def replace_recurrent_layer(original):
    if type(original) not in (nn.GRU, nn.LSTM):
        raise TypeError("expected nn.GRU or nn.LSTM")
    if original.num_layers != 1 or original.dropout != 0:
        raise ValueError("requires num_layers=1 and dropout=0")
    if isinstance(original, nn.LSTM) and original.proj_size != 0:
        raise ValueError("LSTM projection is unsupported")
    weight = original.weight_ih_l0
    if weight.dtype != torch.float32:
        raise ValueError("requires float32 weights")
    module_type = QuantGRU if isinstance(original, nn.GRU) else QuantLSTM
    replacement = module_type(
        original.input_size, original.hidden_size,
        num_layers=1, bias=original.bias, batch_first=original.batch_first,
        dropout=0, bidirectional=original.bidirectional,
    ).to(device=weight.device, dtype=weight.dtype)
    replacement.load_state_dict(original.state_dict(), strict=True)
    for name, parameter in original.named_parameters():
        replacement.get_parameter(name).requires_grad_(parameter.requires_grad)
    replacement.train(original.training)
    return replacement

model.encoder.rnn = replace_recurrent_layer(model.encoder.rnn)
```

替换在模型准备、QuantSim 和 optimizer 创建之前完成。原生算子独立构造时默认使用
浮点，`prepare_model()` 不改变其量化开关。先在浮点模式下用固定输入
检查输出、状态和任务指标，再开始校准；CPU 前向前需切换到 `eval()`。不同实现的浮点累加
不保证逐位相同。

整模型按以下顺序接入：

1. 创建与原模型形状、方向、bias 和布局一致的 QuantGRU / QuantLSTM，严格加载浮点权重。
2. 调用 `prepare_model()`，再通过 `config_file` 把 JSON1 路径传给 `QuantizationSimModel`。
   整类普通算子的规则写在 JSON1 的 `op_type`，原生循环层的类型规则写在顶层的
   `GRU_config`、`LSTM_config`。原生循环层保持叶节点，由各算子管理其输入、输出和参数量化。
   整数 QuantSim 缺省开启循环层的内部量化，浮点 QuantSim 的初始值沿用现有开关状态。
3. 有节点例外时，在校准前应用 JSON2 的
   `layer_name_config`。 [循环层配置](../reference/configuration.md#quantgru-和-quantlstm)
4. 使用同一次 `compute_encodings` 前向校准整模型。量化方案和 Percentile 值传入
   原生收集器，已锁定参数跳过收集，异常时恢复校准标志。新建原生循环层默认使用
   affine 网格。整模型入口按 `defaults.bias_alignment.enabled` 对齐普通层 bias。
   原生循环层内部 bias 使用自身网格和累加域重缩放。
5. `defaults.power_of_2.enabled` 控制整网 Po2。关闭时原生层沿用自身 `quantization_config.power_of_2.enabled` 决定的校准结果。
   该入口分别处理普通量化器与原生循环层；模型只有循环层时仍执行并验证原生 Po2。
   `method`、`tolerance` 对两类目标统一生效，并覆盖循环层的初始 Po2 策略。
   默认 `"cover_range"`、`0.02` 保持不变；可设 `tolerance=0.0` 关闭容差分支。
6. CPU 路径直接评估和导出；CUDA 路径可冻结量化参数后执行 QAT，沿用已校准网格。
7. 配套保存主权重和编码，重建模型后比较相同输入的输出及任务指标。

整模型配置在校准前应用。对于已校准或锁定的 GRU 和 LSTM，重复应用相同配置仍可保留
当前网格，改变位宽、缩放策略或量化开关会报错。整模型配置的字段与限制见[循环层配置](../reference/configuration.md#quantgru-和-quantlstm)。

## 导出和恢复约定

`export_onnx_json()` 生成标准 ONNX GRU/LSTM 与公共 schema 4 `.json`，二者必须
按同次导出结果配套使用。ONNX 表达浮点计算；整数部署还需要消费编码并支持相应
内部量化点。编码文件不保存主权重，也不等同于算子独立的原生参数检查点。

整模型保存、检查点类型和严格恢复步骤见[导出与恢复](../reference/export.md)。

`save_quantizer_encodings()` 和 `export_onnx_json()` 按层的量化开关筛选编码。
关闭量化的层保留标准浮点 ONNX 节点。启用量化的层须校准或加载有效参数后才能导出。
`load_quantizer_encodings()` 在 `skip_if_not_found=False` 时要求每个启用层有对应编码。
加载有效编码会启用该层量化。传入 `allow_overwrite=False` 会同时锁定参数，
供后续校准跳过该层。

恢复时沿用相同的模型结构、准备方式和配置。若保存阶段的某个循环层使用浮点，需在
创建整数 QuantSim 后、加载编码前重新应用该层的禁用配置，或显式设置其
`use_quantization=False`，包括恢复旧版本保存的浮点阶段。
只替换 JSON 而继续使用语义不同的旧版算子库不能保证等价。请使用配套的应用包和运行环境。
