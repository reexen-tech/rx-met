# 接入 QuantGRU 和 QuantLSTM

QuantGRU 和 QuantLSTM 负责循环层内部的量化。AIMET 管理模型的其余部分，并提供统一的校准、QAT 和整模型导出接口。下面按替换、校准、导出和恢复的顺序说明它们如何配合。算子自身的字段、编码布局和方法含义见各自的接口参考。

| 当前任务 | 阅读入口 |
| --- | --- |
| 在已安装的 rx-met 中接入自己的模型 | [PyTorch 模型量化](pytorch.md)，循环层要求见下文 |
| 运行 KWS | [运行示例](../../examples/README.md) |

## 使用与配置

应用包已包含与运行环境匹配的算子 wheel，无需另行编译。要通过 PyTorch 量化 GRU 或 LSTM 并导出编译器所需的内部编码，请先将 `torch.nn.GRU` 或 `torch.nn.LSTM` 分别替换为 `QuantGRU` 或 `QuantLSTM`。`prepare_model()` 会保留已经替换好的循环层，但不会替你执行替换。

对普通 GRU/LSTM，AIMET 默认只在算子的调用边界对输入、初始状态、参数、输出和最终状态执行量化与反量化（QDQ）。QuantGRU 和 QuantLSTM 还会在每个时间步校准并量化门控、中间结果和状态更新，导出对应的 `internal_ops` 编码。编译器导出时会检查已量化的标准 GRU/LSTM 节点是否有这些原生编码。只有普通输入、输出和参数编码时，检查会失败。

内部量化点继承适用的全局设置和类型规则。要调整个别量化点，可用 `GRU_config.operator_config` 或 `LSTM_config.operator_config` 覆盖。例如，LSTM 的 `cell_state` 继承全局输出的位宽、符号和对称性，但单独统计自己的 scale 和零点。

| 约束 | QuantGRU / QuantLSTM |
| --- | --- |
| 结构 | 单层、`dropout=0`、单向或双向、可选 bias；LSTM 不支持 projection |
| 数据 | 三维 CPU/CUDA float32 Tensor，布局与原模型一致；使用 `PackedSequence` 或无 batch 维的模型须先适配输入 |
| CPU | `eval()` 下的浮点前向、校准、PTQ、Po2、保存恢复和 ONNX 导出；执行反向传播会报错 |
| CUDA | 浮点训练、校准、PTQ 和 QAT |
| 安装 | 使用与设备匹配的 CPU/CUDA wheel；CUDA 绑定不会自动回退到 CPU |

上表中的 bias 可选仅指常规 PyTorch 前向计算。导出 ONNX 时，QuantLSTM 可以不带 bias，QuantGRU 则要求 `bias=True`，即使关闭量化也一样。

如果原 GRU 没有 bias，可以在创建 QuantSim 前改用 `bias=True`，将两个 bias 参数都置零，先验证浮点结果是否等价。这样做仍会引入 bias 量化点，必须重新校准并验证量化结果。

在 CPU 上做普通前向计算时，无需额外关闭梯度。推理时建议使用 `torch.no_grad()` 或 `torch.inference_mode()` 来减小开销。

如果已有 ONNX 模型，可以直接做 ONNX PTQ，无需执行下面的替换步骤。工具会识别支持的标准 GRU/LSTM 节点并调用原生适配器。输入要求见 [ONNX GRU/LSTM 适配](onnx.md#gru--lstm-原生适配)。

下面的代码替换一个已加载浮点权重的 `nn.GRU` 或 `nn.LSTM`。请将 `model.encoder.rnn` 换成模型中实际的循环层属性。有多个循环层时，逐层替换。替换后，权重、方向、bias、布局、设备、参数冻结状态和训练模式均保持不变。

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

先替换循环层，再准备模型、创建 QuantSim 和优化器。单独创建的原生算子默认使用浮点计算，`prepare_model()` 不会改变其量化开关。

校准前，先在浮点模式下用固定输入比较替换前后的输出、状态和任务指标。使用 CPU 时，前向计算前要调用 `eval()`。不同实现的浮点累加结果不保证逐位相同。

整模型按以下顺序接入：

1. 创建与原层形状、方向、bias 和布局一致的 QuantGRU 或 QuantLSTM，严格加载浮点权重。
2. 调用 `prepare_model()`。创建 `QuantizationSimModel` 时通过 `base_config_file` 传入 JSON1 路径。普通算子的类型规则写在 `op_type` 下，循环层的类型规则写在顶层 `GRU_config` 或 `LSTM_config` 中。原生循环层保留为叶节点，自行管理输入、输出和参数量化。整数 QuantSim 默认开启内部量化，浮点 QuantSim 保留已有的开关状态。
3. 如果个别节点需要例外，在上一步的构造器中传入 `node_override_config_file`，应用 JSON2 中的 `layer_name_config`。字段说明见[循环层配置](../reference/configuration.md#quantgru-和-quantlstm)。
4. 调用一次 `compute_encodings` 校准整模型。原生收集器使用同一套量化方案和百分位，跳过已锁定的参数。发生异常时，工具会恢复校准标志。新建的原生循环层默认使用 affine 网格。`defaults.bias_alignment.enabled` 控制 bias 对齐，循环层在算子内部处理两路 bias 和累加器之间的缩放。
5. 用 `defaults.power_of_2.enabled` 控制整网 Po2。关闭时，原生层保留按自身 `quantization_config.power_of_2.enabled` 得到的校准结果。开启时，普通量化器和原生层都使用全局 `method` 和 `tolerance`，即使模型只有循环层，工具也会执行并验证转换。默认方法为 `"cover_range"`，容差为 `0.02`。设为 `tolerance=0.0` 可关闭容差分支。
6. 在 CPU 上可以直接评估和导出。在 CUDA 上还可冻结量化参数，用已校准的网格做 QAT。
7. 配套保存主权重和编码。重建模型后，用相同输入比较恢复前后的输出和任务指标。

整模型配置在校准前应用。对于已校准或锁定的 GRU 和 LSTM，重复应用相同配置仍可保留
当前网格，改变位宽、缩放策略或量化开关会报错。整模型配置的字段与限制见[循环层配置](../reference/configuration.md#quantgru-和-quantlstm)。

## 导出和恢复约定

`export_onnx_json()` 生成含标准 GRU/LSTM 节点的 ONNX 模型和符合公共 schema 4 的 `.json` 文件。部署时必须配对使用同一次导出的文件。ONNX 描述浮点计算，整数部署还要求后端能读取编码并支持相应的内部量化点。编码文件不含主权重，也不能代替算子独立的原生参数检查点。

整模型保存、检查点类型和严格恢复步骤见[导出与恢复](../reference/export.md)。

`save_quantizer_encodings()` 和 `export_onnx_json()` 按层的量化开关筛选编码。
关闭量化的层保留标准浮点 ONNX 节点。启用量化的层须校准或加载有效参数后才能导出。
`load_quantizer_encodings()` 在 `skip_if_not_found=False` 时要求每个启用层有对应编码。
加载有效编码会启用该层量化。传入 `allow_overwrite=False` 会同时锁定参数，
供后续校准跳过该层。

恢复时请沿用保存时的模型结构、准备方式和配置。如果某个循环层在保存时使用浮点计算，请在创建整数 QuantSim 后、加载编码前重新应用该层的禁用配置，或显式设置 `use_quantization=False`。恢复旧版本保存的浮点阶段时也要这样做。

如果旧版算子库对编码的解释不同，只替换 JSON 无法保证结果一致。请使用配套的应用包和运行环境。
