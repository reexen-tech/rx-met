# 接入 QuantGRU 和 QuantLSTM

要从 PyTorch 模型导出 GRU 或 LSTM 的门内编码，请在加载浮点权重后、调用 `prepare_model()` 前替换循环层。已有 ONNX 模型可直接使用 [ONNX PTQ 的原生适配](onnx.md#gru--lstm-原生适配)，无需手动替换。

## 使用与配置

应用包已包含匹配的算子 wheel。`prepare_model()` 保留已替换的循环层，不会自动替换 `torch.nn.GRU` 或 `torch.nn.LSTM`。

| 约束 | QuantGRU / QuantLSTM |
| --- | --- |
| 结构 | 单层、`dropout=0`、单向或双向、可选 bias；LSTM 不支持 projection |
| 数据 | 三维 CPU/CUDA float32 Tensor，布局与原模型一致；使用 `PackedSequence` 或无 batch 维的模型须先适配输入 |
| CPU | `eval()` 下的浮点前向、校准、PTQ、Po2、保存恢复和 ONNX 导出；执行反向传播会报错 |
| CUDA | 浮点训练、校准、PTQ 和 QAT |
| 安装 | 使用与设备匹配的 CPU/CUDA wheel；CUDA 绑定不会自动回退到 CPU |

上表中的 bias 可选仅指常规 PyTorch 前向计算。导出 ONNX 时，QuantLSTM 可以不带 bias，QuantGRU 则要求 `bias=True`，即使关闭量化也一样。

若要导出原来没有 bias 的 GRU，请给**每个方向**补上全零的输入偏置和循环偏置。单向共两个张量，双向共四个。新偏置会引入量化点，替换后须核对浮点结果，再重新校准。

### 替换已加载权重的循环层

将 `model.encoder.rnn` 改成实际属性名，有多个循环层时逐层替换。函数默认保留 bias 设置、方向、布局、设备、已有参数的冻结状态和训练模式。对无偏置 GRU，传入 `for_onnx=True` 时会补齐零偏置并冻结新增参数。

```python
import torch
from torch import nn
from quant_gru import QuantGRU
from quant_lstm import QuantLSTM

def replace_recurrent_layer(original, *, for_onnx=False):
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
    add_bias = for_onnx and isinstance(original, nn.GRU) and not original.bias
    replacement = module_type(
        original.input_size, original.hidden_size,
        num_layers=1, bias=original.bias or add_bias, batch_first=original.batch_first,
        dropout=0, bidirectional=original.bidirectional,
    ).to(device=weight.device, dtype=weight.dtype)
    state = original.state_dict()
    if add_bias:
        for name, parameter in replacement.named_parameters():
            if name.startswith("bias_"):
                state[name] = torch.zeros_like(parameter)
                parameter.requires_grad_(False)
    replacement.load_state_dict(state, strict=True)
    for name, parameter in original.named_parameters():
        replacement.get_parameter(name).requires_grad_(parameter.requires_grad)
    replacement.train(original.training)
    return replacement

model.encoder.rnn = replace_recurrent_layer(model.encoder.rnn, for_onnx=True)
```

单独创建的原生算子默认使用浮点计算。用固定输入核对替换前后的输出、最终状态和任务指标，浮点累加结果可能存在微小差异。CPU 前向前请调用 `eval()`，可用 `torch.no_grad()` 或 `torch.inference_mode()` 减小开销。

### 整模型校准与训练

对普通 GRU/LSTM，AIMET 默认只在算子的调用边界对输入、初始状态、参数、输出和最终状态执行量化与反量化（QDQ）。QuantGRU 和 QuantLSTM 还会在每个时间步校准并量化门控、中间结果和状态更新，导出对应的 `internal_ops` 编码。编译器导出时会检查已量化的标准 GRU/LSTM 节点是否有这些原生编码。只有普通输入、输出和参数编码时，检查会失败。

内部量化点继承适用的全局设置和类型规则。要调整个别量化点，可用 `GRU_config.operator_config` 或 `LSTM_config.operator_config` 覆盖。例如，LSTM 的 `cell_state` 继承全局输出的位宽、符号和对称性，但单独统计自己的 scale 和零点。

1. 调用 `prepare_model()`。创建 `QuantizationSimModel` 时通过 `base_config_file` 传入 JSON1 路径。普通算子的类型规则写在 `op_type` 下，循环层的类型规则写在顶层 `GRU_config` 或 `LSTM_config` 中。原生循环层保留为叶节点，自行管理输入、输出和参数量化。整数 QuantSim 默认开启内部量化，浮点 QuantSim 保留已有的开关状态。
2. 如果个别节点需要例外，在上一步的构造器中同时传入 `node_override_config_file`，按 JSON2 的 `layer_name_config` 覆盖相应字段。
3. 调用一次 `compute_encodings` 校准整模型。原生收集器使用同一套量化方案和百分位，跳过已锁定的参数。发生异常时，工具会恢复校准标志。新建的原生循环层默认使用 affine 网格。`defaults.bias_alignment.enabled` 控制 bias 对齐，循环层在算子内部处理两路 bias 和累加器之间的缩放。
4. 用 `defaults.power_of_2.enabled` 控制整网 Po2。关闭时，原生层保留按自身 `quantization_config.power_of_2.enabled` 得到的校准结果。开启时，普通量化器和原生层都使用全局 `method` 和 `tolerance`，即使模型只有循环层，工具也会执行并验证转换。默认方法为 `"cover_range"`，容差为 `0.02`。设为 `tolerance=0.0` 可关闭容差分支。
5. 在 CPU 上可以直接评估和导出。在 CUDA 上还可冻结量化参数，用已校准的网格做 QAT。

整模型配置在校准前应用。对于已校准或锁定的 GRU 和 LSTM，重复应用相同配置仍可保留
当前网格，改变位宽、缩放策略或量化开关会报错。整模型配置的字段与限制见[循环层配置](../reference/quant_config.md#quantgru-和-quantlstm)。

## 导出和恢复约定

`export_onnx_json()` 生成含标准 GRU/LSTM 节点的 ONNX 模型和符合公共 schema 4 的 `.json` 文件。部署时必须配对使用同一次导出的文件。ONNX 描述浮点计算，整数部署还要求后端能读取编码并支持相应的内部量化点。编码文件不含主权重，也不能代替算子独立的原生参数检查点。

使用 `sim.get_original_model(sim.model, qdq_weights=False).state_dict()` 保存主权重，另存配套编码。即使保存了完整的 `sim.model.state_dict()`，原生循环层仍需单独恢复编码。

`save_quantizer_encodings()` 和 `export_onnx_json()` 按层的量化开关筛选编码。
关闭量化的层保留标准浮点 ONNX 节点。启用量化的层须校准或加载有效参数后才能导出。
`load_quantizer_encodings()` 在 `skip_if_not_found=False` 时要求每个启用层有对应编码。
加载有效编码会启用该层量化。传入 `allow_overwrite=False` 会同时锁定参数，
供后续校准跳过该层。

恢复时请沿用保存时的模型结构、准备方式和配置。如果某个循环层在保存时使用浮点计算，请在创建整数 QuantSim 后、加载编码前重新应用该层的禁用配置，或显式设置 `use_quantization=False`。恢复旧版本保存的浮点阶段时也要这样做。

如果旧版算子库对编码的解释不同，只替换 JSON 无法保证结果一致。请使用配套的应用包和运行环境。

按原结构和配置严格加载权重、恢复编码后，用相同输入比较保存前后的输出和任务指标。完整示例见 [PyTorch 模型量化](pytorch.md)和[运行 KWS](../../examples/README.md)。
