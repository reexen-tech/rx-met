# 算子配置索引

从模块类或节点类型查 JSON1 的配置键，按实际实例名设置 JSON2 的例外。 [PyTorch 类型表](#pytorch-普通算子) · [ONNX 类型表](#onnx-类型名) · [量化字段参考](Quant_config.md)

## 查找配置键

| 模型输入 | JSON1 类型键 | JSON2 实例键 |
| --- | --- | --- |
| PyTorch | 用准备后的模块类在下方表格查找 `op_type` 键。 | `layer_name_config` 下的完整模块名，例如 `encoder.0.conv`。 |
| ONNX | 用归一化后的 `node.op_type` 写 `op_type` 键，保留大小写。 | `layer_name_config` 下的主图唯一节点名。规范化 Linear 使用下文的原节点名规则。 |
| 原生 QuantGRU 和 QuantLSTM | 分别写入 `GRU_config` 或 `LSTM_config`。 | `layer_name_config` 下使用对应模块或节点的名称，沿用 `quantization_config` 与 `operator_config` 的内部结构。 |

## 设置类型规则和节点例外

[常用算子填写示例](Quant_config.md#常用算子填写示例)覆盖 Conv、Gemm、MatMul、Add、Mul、Sigmoid、Tanh、GRU 和 LSTM。

假设模型有多个带独立浮点输出的 ReLU。PyTorch 的 `torch.nn.ReLU` 映射为 `Relu`，ONNX 节点的 `op_type` 为 `Relu`。两条路径都在 `base_config.json` 中为这类算子的输出启用 16 位量化。

```json
{
  "op_type": {
    "Relu": {
      "is_output_quantized": true,
      "output_bitwidth": 16
    }
  }
}
```

要将一个实例的输出改为 8 位，在 `node_override_config.json` 中填写它的实际名称。下面假设 PyTorch 准备后的模块全名或 ONNX 节点的 `name` 为 `encoder_relu`。

```json
{
  "layer_name_config": {
    "encoder_relu": {
      "output_bitwidth": 8
    }
  }
}
```

按配置加载方式调用时，将示例路径替换为上面这两份文件的实际路径。`encoder_relu` 的输出沿用 JSON1 的量化开关，位宽取 JSON2 的 8。其他 `Relu` 输出采用 JSON1 的 16 位设置。 [配置加载方式](Quant_config.md#节点覆盖配置) · [Conv 和原生 GRU 示例](Quant_config.md#json1-类型规则示例)

按名称批量覆盖多个实例时，可在 JSON2 中用 `encoder.*` 或 `*conv` 作键。 [通配符写法和匹配顺序](Quant_config.md#使用通配符)

## 输入、输出和参数

普通激活字段作用于实际存在的浮点数据端口。输入列表下标对应原输入位置，`null` 继承上一级。整数、布尔张量和受保护的控制端口保持各自的类型，例如 Gather 的索引、Reshape 的形状和 Clip 的上下界。单独请求融合内边量化会触发边界检查。 [激活字段](Quant_config.md#普通激活字段) · [共享张量与融合](Quant_config.md#共享张量与融合)

| 模型或算子 | `params` 下的角色及适用条件 |
| --- | --- |
| PyTorch 普通模块 | 使用模块实际存在的 `param_quantizers` 键，例如 Conv 的 `weight` 和 `bias`。展开模块仍按拥有参数的模块配置。 |
| ONNX `Conv`、`ConvTranspose`、`Gemm`、`InstanceNormalization`、`LayerNormalization`、`GroupNormalization` | 前端识别到静态参数时使用 `weight` 和 `bias`。缺省或动态输入的角色以模型报告为准。 |
| ONNX `BatchNormalization` | `weight`、`bias`、`running_mean`、`running_var`。Conv 与 BN 组合遵循融合量化边界。 |
| ONNX `MatMul` | 识别到静态权重时使用 `weight`，动态操作数按激活处理。规范化为 Gemm 时用 `op_type.Gemm`。 |
| ONNX `Add` | 图中保留的 MatMul 加偏置结构可识别静态一维偏置，对应 `bias`。合并成 Gemm 后使用 Gemm 的 `bias` 规则。 |
| ONNX `RNN` | 已识别的静态输入权重和循环权重对应 `weight_x`、`weight_r`。 |
| 其他 ONNX 普通节点 | 按图中识别到的参数角色和浮点数据端口配置。 |

原生 GRU 和 LSTM 的整层开关和内部量化点见专用字段表。普通 `torch.nn.GRU` 和 `torch.nn.LSTM` 的类型键仍是 `GRU` 和 `LSTM`。 [GRU 和 LSTM 配置](Quant_config.md#quantgru-和-quantlstm) · [静态 MatMul](Quant_config.md#静态-matmul-的角色配置)

ONNX 将 MatMul 和 Add 规范化为 Linear 后，JSON2 用原 MatMul 名配置输入、参数和输出。原 Add 名可配置最终输出。从原 Add 名设置 `is_quantized: false` 时，原 MatMul 的规则也需要设置 `is_quantized: false`。两个名称对同一输出提出冲突设置时会报错。 Linear 节点规则见源码 `aimet_onnx/rx_ptq/rules.py`

## 在模型中核对

使用模型和样例输入创建 QuantSim 并应用配置后，校准前可查看 1.2.0 的只读诊断报告。先列出实例名和 `type`，再用目标实例名查看其设置。

```python
from pprint import pprint

# sim 是当前流程已创建的 QuantSim
report = sim.model._rx_quantization_report  # PyTorch
# ONNX 路径将上一行替换为 report = sim._rx_quantization_report

for name, node in report.items():
    print(name, node["type"])

pprint(report["encoder_relu"])  # 换成模型中的实际名称
```

普通节点的 `match` 是命中的 JSON2 键，`inputs` 和 `outputs` 记录端口设置，`params` 按角色列出参数设置。ONNX 输入端口按 `index` 核对，PyTorch 输入端口按列表位置读取。上面的示例中，`encoder_relu` 的 `outputs[0]` 应显示 `is_quantized=True` 和 `bitwidth=8`。

原生循环层使用 `is_quantized` 查看整层开关，使用 `config` 查看合并后的显式设置。遇到规则未命中的告警，先核对报告中的实例名或 `type`。 [普通激活字段](Quant_config.md#普通激活字段) · [原生循环层字段](Quant_config.md#quantgru-和-quantlstm)

在 `run.log` 查找节点名查看实际量化格式，`quantization_report.json` 的 `operators` 保存完整配置和字段来源。`debug.log` 中的 `quantization_config_match` 记录命中的 JSON2 规则。ONNX 的 `run_onnx_ptq` 还会在 `.meta.json` 中保存 `quantization_report`。 [配置校验与生效记录](Quant_config.md#配置校验与生效记录)

## PyTorch 普通算子

表格覆盖 1.2.0 的 CPU、CU118、CU126 和 CU130 发布环境中默认可转换的 237 个普通模块类，共 214 个 `op_type` 键。QuantSim 优先使用主注册表，再尝试旧版伪量化包装。表中以“回退”标记只在后一张注册表中命中的类。普通 `nn.Identity` 和可合并的变换会绕过量化包装。 PyTorch 模块转换见源码 `aimet_torch/v2/quantsim/quantsim.py`

`nn` 表示 `torch.nn`，`custom` 表示 rx-met 在模型准备中使用的自定义模块。Transformers 行随该依赖的默认模块注册提供。加载其他适配器或注册自定义类后，从模型诊断报告查找实际类型键。

有多个 ONNX 映射时，普通字段使用第一个匹配的类型名。例如 `nn.Linear` 使用 `Gemm`。没有映射时，使用去掉 `Quantized` 前缀后的量化类名，例如 `Conv3d`。回退类的 `FakeQuantized` 前缀保留，例如 `FakeQuantizedRound`。`supergroups` 等图配置还会校验相应前端的图类型。 PyTorch 类型解析见源码 `aimet_torch/rx_rules.py` · [图规则与可选约束](Quant_config.md#图规则与可选约束)

旧图配置器遇到无法识别的键时，例如 `Conv3d` 或 `FakeQuantizedRound`，可能报告 `unrecognized graph configuration type; ignored`。普通量化字段由 rx-met 规则应用，实际生效值见上方的模型诊断报告。

| `op_type` 键 | 模型模块类 |
| --- | --- |
| `Abs` | `custom.Abs` |
| `AdaptiveAvgPool1d` | `nn.AdaptiveAvgPool1d` |
| `AdaptiveAvgPool3d` | `nn.AdaptiveAvgPool3d` |
| `AdaptiveMaxPool1d` | `nn.AdaptiveMaxPool1d` |
| `AdaptiveMaxPool2d` | `nn.AdaptiveMaxPool2d` |
| `AdaptiveMaxPool3d` | `nn.AdaptiveMaxPool3d` |
| `Add` | `custom.Add` |
| `Addmm` | `custom.Addmm` |
| `AlphaDropout` | `nn.AlphaDropout` |
| `AveragePool` | `nn.AvgPool2d` |
| `AvgPool1d` | `nn.AvgPool1d` |
| `AvgPool2d` | `custom.AvgPool2d` |
| `AvgPool3d` | `nn.AvgPool3d` |
| `Baddbmm` | `custom.Baddbmm` |
| `BatchNorm` | `custom.BatchNorm` |
| `BatchNorm3d` | `nn.BatchNorm3d` |
| `BatchNormalization` | `nn.BatchNorm1d`、`nn.BatchNorm2d` |
| `BCELoss` | `nn.BCELoss` |
| `BCEWithLogitsLoss` | `nn.BCEWithLogitsLoss` |
| `Bilinear` | `nn.Bilinear` |
| `Bmm` | `custom.Bmm` |
| `Cast` | `custom.Cast`（回退） |
| `CELU` | `nn.CELU` |
| `ChannelShuffle` | `custom.ChannelShuffle`（回退）、`nn.ChannelShuffle` |
| `CircularPad1d` | `nn.CircularPad1d` |
| `CircularPad2d` | `nn.CircularPad2d` |
| `CircularPad3d` | `nn.CircularPad3d` |
| `Clip` | `custom.Clamp`、`custom.Clip`、`nn.ReLU6` |
| `Concat` | `custom.Concat` |
| `ConstantPad1d` | `nn.ConstantPad1d` |
| `ConstantPad2d` | `nn.ConstantPad2d` |
| `ConstantPad3d` | `nn.ConstantPad3d` |
| `Conv` | `nn.Conv1d`、`nn.Conv2d` |
| `Conv3d` | `nn.Conv3d` |
| `ConvTranspose` | `nn.ConvTranspose2d` |
| `ConvTranspose1d` | `nn.ConvTranspose1d` |
| `ConvTranspose3d` | `nn.ConvTranspose3d` |
| `Cos` | `custom.Cos` |
| `CosineEmbeddingLoss` | `nn.CosineEmbeddingLoss` |
| `CosineSimilarity` | `nn.CosineSimilarity` |
| `CrossEntropyLoss` | `nn.CrossEntropyLoss` |
| `CTCLoss` | `nn.CTCLoss` |
| `CumSum` | `custom.CumSum` |
| `CustomSiLU` | `custom.CustomSiLU` |
| `DepthToSpace` | `custom.DepthToSpaceDCRMode`（回退）、`nn.PixelShuffle` |
| `Div` | `custom.Divide` |
| `Dropout` | `nn.Dropout`、`nn.Dropout2d` |
| `Dropout1d` | `nn.Dropout1d` |
| `Dropout3d` | `nn.Dropout3d` |
| `ELU` | `nn.ELU` |
| `EmbeddingBag` | `nn.EmbeddingBag` |
| `Erf` | `custom.Erf` |
| `Expand` | `custom.Expand`（回退） |
| `Exponential` | `custom.Exponential` |
| `FakeQuantizedAdaptiveAvgPool2d` | `custom.AdaptiveAvgPool2d`（回退） |
| `FakeQuantizedAdaptiveLogSoftmaxWithLoss` | `nn.AdaptiveLogSoftmaxWithLoss`（回退） |
| `FakeQuantizedAMax` | `custom.AMax`（回退） |
| `FakeQuantizedAMin` | `custom.AMin`（回退） |
| `FakeQuantizedArgmax` | `custom.Argmax`（回退） |
| `FakeQuantizedArgmin` | `custom.Argmin`（回退） |
| `FakeQuantizedAsin` | `custom.Asin`（回退） |
| `FakeQuantizedAtan` | `custom.Atan`（回退） |
| `FakeQuantizedCrossMapLRN2d` | `nn.CrossMapLRN2d`（回退） |
| `FakeQuantizedDepthToSpaceCRDMode` | `custom.DepthToSpaceCRDMode`（回退） |
| `FakeQuantizedDynamicConv2d` | `custom.DynamicConv2d`（回退） |
| `FakeQuantizedDynamicLinear` | `custom.DynamicLinear`（回退） |
| `FakeQuantizedElementwiseCeil` | `custom.ElementwiseCeil`（回退） |
| `FakeQuantizedElementwiseFloor` | `custom.ElementwiseFloor`（回退） |
| `FakeQuantizedEqual` | `custom.Equal`（回退） |
| `FakeQuantizedFmod` | `custom.Fmod`（回退） |
| `FakeQuantizedGreater` | `custom.Greater`（回退） |
| `FakeQuantizedGreaterEqual` | `custom.GreaterEqual`（回退） |
| `FakeQuantizedHypot` | `custom.Hypot`（回退） |
| `FakeQuantizedInterpolate` | `custom.Interpolate`（回退） |
| `FakeQuantizedLess` | `custom.Less`（回退） |
| `FakeQuantizedLessEqual` | `custom.LessEqual`（回退） |
| `FakeQuantizedLogicalAnd` | `custom.LogicalAnd`（回退） |
| `FakeQuantizedLogicalNot` | `custom.LogicalNot`（回退） |
| `FakeQuantizedLogicalOr` | `custom.LogicalOr`（回退） |
| `FakeQuantizedMaskedFill` | `custom.MaskedFill`（回退） |
| `FakeQuantizedMaximum` | `custom.Maximum`（回退） |
| `FakeQuantizedMinimum` | `custom.Minimum`（回退） |
| `FakeQuantizedNotEqual` | `custom.NotEqual`（回退） |
| `FakeQuantizedOneHot` | `custom.OneHot`（回退） |
| `FakeQuantizedProd` | `custom.Prod`（回退） |
| `FakeQuantizedRemainder` | `custom.Remainder`（回退） |
| `FakeQuantizedRound` | `custom.Round`（回退） |
| `FakeQuantizedScatterND` | `custom.ScatterND`（回退） |
| `FakeQuantizedShape` | `custom.Shape`（回退） |
| `FakeQuantizedSquare` | `custom.Square`（回退） |
| `FakeQuantizedSum` | `custom.Sum`（回退） |
| `FakeQuantizedSyncBatchNorm` | `nn.SyncBatchNorm`（回退） |
| `FakeQuantizedWhere` | `custom.Where`（回退） |
| `FeatureAlphaDropout` | `nn.FeatureAlphaDropout` |
| `Flatten` | `nn.Flatten` |
| `Floor` | `custom.FloorDivide` |
| `Fold` | `nn.Fold` |
| `FractionalMaxPool2d` | `nn.FractionalMaxPool2d` |
| `FractionalMaxPool3d` | `nn.FractionalMaxPool3d` |
| `Gather` | `custom.CustomGather`（回退）、`custom.Gather`（回退）、`custom.IndexSelect`（回退）、`nn.Embedding`、`Gemma3TextScaledWordEmbedding`（Transformers） |
| `GatherND` | `custom.GatherNd`（回退） |
| `GaussianNLLLoss` | `nn.GaussianNLLLoss` |
| `Gelu` | `nn.GELU` |
| `Gemm` | `nn.Linear` |
| `Gemma3RMSNorm` | `Gemma3RMSNorm`（Transformers） |
| `GlobalAveragePool` | `nn.AdaptiveAvgPool2d` |
| `GLU` | `nn.GLU` |
| `GridSample` | `custom.GridSample` |
| `GroupNorm` | `custom.GroupNorm` |
| `GroupNormalization` | `nn.GroupNorm` |
| `GRU` | `nn.GRU` |
| `GRUCell` | `nn.GRUCell` |
| `HadamardRotation` | `custom.HadamardRotation` |
| `Hardshrink` | `nn.Hardshrink` |
| `Hardsigmoid` | `nn.Hardsigmoid` |
| `HardSwish` | `nn.Hardswish` |
| `Hardtanh` | `nn.Hardtanh` |
| `HingeEmbeddingLoss` | `nn.HingeEmbeddingLoss` |
| `HuberLoss` | `nn.HuberLoss` |
| `InstanceNorm3d` | `nn.InstanceNorm3d` |
| `InstanceNormalization` | `nn.InstanceNorm1d`、`nn.InstanceNorm2d` |
| `KLDivLoss` | `nn.KLDivLoss` |
| `L1Loss` | `nn.L1Loss` |
| `LayerNormalization` | `nn.LayerNorm` |
| `LeakyRelu` | `nn.LeakyReLU` |
| `LlamaRMSNorm` | `LlamaRMSNorm`（Transformers） |
| `LlamaRotaryEmbedding` | `LlamaRotaryEmbedding`（Transformers） |
| `LocalResponseNorm` | `nn.LocalResponseNorm` |
| `Log` | `custom.Log` |
| `LogSigmoid` | `nn.LogSigmoid` |
| `LogSoftmax` | `nn.LogSoftmax` |
| `LPPool1d` | `nn.LPPool1d` |
| `LPPool2d` | `nn.LPPool2d` |
| `LSTM` | `nn.LSTM` |
| `LSTMCell` | `nn.LSTMCell` |
| `MarginRankingLoss` | `nn.MarginRankingLoss` |
| `MatMul` | `custom.MatMul`、`custom.Outer` |
| `MaxPool` | `custom.MaxPool2d`（回退）、`nn.MaxPool1d`、`nn.MaxPool2d`、`nn.MaxPool3d` |
| `MaxUnpool` | `nn.MaxUnpool1d`、`nn.MaxUnpool2d`、`nn.MaxUnpool3d` |
| `Mish` | `nn.Mish` |
| `MSELoss` | `nn.MSELoss` |
| `Mul` | `custom.Multiply` |
| `MultiLabelMarginLoss` | `nn.MultiLabelMarginLoss` |
| `MultiLabelSoftMarginLoss` | `nn.MultiLabelSoftMarginLoss` |
| `MultiMarginLoss` | `nn.MultiMarginLoss` |
| `Neg` | `custom.Neg` |
| `NLLLoss` | `nn.NLLLoss` |
| `NLLLoss2d` | `nn.NLLLoss2d` |
| `NonMaxSuppression` | `custom.NonMaxSuppression`（回退） |
| `NonZero` | `custom.NonZero`（回退） |
| `Norm` | `custom.Norm` |
| `Normalize` | `custom.Normalize` |
| `Pad` | `custom.Pad` |
| `PairwiseDistance` | `nn.PairwiseDistance` |
| `Phi3RMSNorm` | `Phi3RMSNorm`（Transformers） |
| `Phi3RotaryEmbedding` | `Phi3RotaryEmbedding`（Transformers） |
| `PoissonNLLLoss` | `nn.PoissonNLLLoss` |
| `Pow` | `custom.Pow` |
| `PRelu` | `nn.PReLU` |
| `PytorchGELUTanh` | `GELUTanh`（Transformers） |
| `Qwen2RMSNorm` | `Qwen2RMSNorm`（Transformers） |
| `Qwen2RotaryEmbedding` | `Gemma3RotaryEmbedding`（Transformers）、`Qwen2RotaryEmbedding`（Transformers） |
| `Reciprocal` | `custom.Reciprocal` |
| `ReduceMax` | `custom.Max`（回退） |
| `ReduceMean` | `custom.Mean` |
| `ReduceMin` | `custom.Min`（回退） |
| `ReflectionPad1d` | `nn.ReflectionPad1d` |
| `ReflectionPad2d` | `nn.ReflectionPad2d` |
| `ReflectionPad3d` | `nn.ReflectionPad3d` |
| `Relu` | `nn.ReLU` |
| `ReplicationPad1d` | `nn.ReplicationPad1d` |
| `ReplicationPad2d` | `nn.ReplicationPad2d` |
| `ReplicationPad3d` | `nn.ReplicationPad3d` |
| `Reshape` | `custom.NullRequant`、`custom.Reshape` |
| `Resize` | `nn.Upsample`、`nn.UpsamplingBilinear2d`、`nn.UpsamplingNearest2d` |
| `RMSNormalization` | `custom.RmsNorm` |
| `RNN` | `nn.RNN` |
| `RNNCell` | `nn.RNNCell` |
| `RoiAlign` | `custom.RoiAlign`（回退） |
| `RReLU` | `nn.RReLU` |
| `ScatterElements` | `custom.ScatterElements`（回退） |
| `SELU` | `nn.SELU` |
| `Sigmoid` | `nn.Sigmoid` |
| `Sign` | `custom.ElementwiseUnarySign` |
| `SiLU` | `nn.SiLU` |
| `Sin` | `custom.Sin` |
| `Slice` | `custom.StridedSlice`（回退） |
| `SmoothL1Loss` | `nn.SmoothL1Loss` |
| `Snake2d` | `custom.Snake2d` |
| `SoftMarginLoss` | `nn.SoftMarginLoss` |
| `Softmax` | `nn.Softmax` |
| `Softmax2d` | `nn.Softmax2d` |
| `Softmin` | `nn.Softmin` |
| `Softplus` | `nn.Softplus` |
| `Softshrink` | `nn.Softshrink` |
| `Softsign` | `nn.Softsign` |
| `SpaceToDepth` | `nn.PixelUnshuffle` |
| `Split` | `custom.Split`（回退） |
| `Sqrt` | `custom.RSqrt`、`custom.Sqrt` |
| `Sub` | `custom.Subtract` |
| `Tanh` | `nn.Tanh` |
| `Tanhshrink` | `nn.Tanhshrink` |
| `Threshold` | `nn.Threshold` |
| `Tile` | `custom.Tile`（回退） |
| `TopK` | `custom.TopK`（回退） |
| `Transpose` | `custom.Permute`（回退） |
| `TripletMarginLoss` | `nn.TripletMarginLoss` |
| `TripletMarginWithDistanceLoss` | `nn.TripletMarginWithDistanceLoss` |
| `Unflatten` | `nn.Unflatten` |
| `Unfold` | `nn.Unfold` |
| `Var` | `custom.Var` |
| `ZeroPad1d` | `nn.ZeroPad1d` |
| `ZeroPad2d` | `nn.ZeroPad2d` |
| `ZeroPad3d` | `nn.ZeroPad3d` |

## ONNX 类型名

下表列出随包 ONNX 1.17.0 注册的 216 个类型名，用于查找 JSON1 的 `op_type` 键。例如 `Conv` 类型的规则写在 `op_type.Conv`。单个节点的例外按实例名设置。 [JSON2 示例](#设置类型规则和节点例外)

规则应用于主图中实际匹配的类型及其浮点数据端口和参数。模型的 opset、数据类型、执行提供器和可选算子包也会影响该节点能否运行。对于用户加载的自定义算子，按实际节点类型和诊断报告查询。

形状、索引和控制流类型也列在表中，以便查名字。是否设置普通量化按实际端口判断。`Constant` 按常量张量解析，相关量化配置从消费端的数据端口或识别到的参数角色查起。ONNX 的原生 `GRU`、`LSTM` 用章节开头的专用规则，归一化后的 MatMul/Gemm 按实际类型填写。目标编译器的接收范围按对应部署要求核对。 [ONNX PTQ 输入与部署约束](ONNX_PTQ_COMPILER.md)

| ONNX 类型名 |
| --- |
| `Abs` |
| `Acos` |
| `Acosh` |
| `Adagrad` |
| `Adam` |
| `Add` |
| `AffineGrid` |
| `And` |
| `ArgMax` |
| `ArgMin` |
| `ArrayFeatureExtractor` |
| `Asin` |
| `Asinh` |
| `Atan` |
| `Atanh` |
| `AveragePool` |
| `BatchNormalization` |
| `Bernoulli` |
| `Binarizer` |
| `BitShift` |
| `BitwiseAnd` |
| `BitwiseNot` |
| `BitwiseOr` |
| `BitwiseXor` |
| `BlackmanWindow` |
| `Cast` |
| `CastLike` |
| `CastMap` |
| `CategoryMapper` |
| `Ceil` |
| `Celu` |
| `CenterCropPad` |
| `Clip` |
| `Col2Im` |
| `Compress` |
| `Concat` |
| `ConcatFromSequence` |
| `Constant` |
| `ConstantOfShape` |
| `Conv` |
| `ConvInteger` |
| `ConvTranspose` |
| `Cos` |
| `Cosh` |
| `CumSum` |
| `DeformConv` |
| `DepthToSpace` |
| `DequantizeLinear` |
| `Det` |
| `DFT` |
| `DictVectorizer` |
| `Div` |
| `Dropout` |
| `DynamicQuantizeLinear` |
| `Einsum` |
| `Elu` |
| `Equal` |
| `Erf` |
| `Exp` |
| `Expand` |
| `EyeLike` |
| `FeatureVectorizer` |
| `Flatten` |
| `Floor` |
| `Gather` |
| `GatherElements` |
| `GatherND` |
| `Gelu` |
| `Gemm` |
| `GlobalAveragePool` |
| `GlobalLpPool` |
| `GlobalMaxPool` |
| `Gradient` |
| `Greater` |
| `GreaterOrEqual` |
| `GridSample` |
| `GroupNormalization` |
| `GRU` |
| `HammingWindow` |
| `HannWindow` |
| `Hardmax` |
| `HardSigmoid` |
| `HardSwish` |
| `Identity` |
| `If` |
| `ImageDecoder` |
| `Imputer` |
| `InstanceNormalization` |
| `IsInf` |
| `IsNaN` |
| `LabelEncoder` |
| `LayerNormalization` |
| `LeakyRelu` |
| `Less` |
| `LessOrEqual` |
| `LinearClassifier` |
| `LinearRegressor` |
| `Log` |
| `LogSoftmax` |
| `Loop` |
| `LpNormalization` |
| `LpPool` |
| `LRN` |
| `LSTM` |
| `MatMul` |
| `MatMulInteger` |
| `Max` |
| `MaxPool` |
| `MaxRoiPool` |
| `MaxUnpool` |
| `Mean` |
| `MeanVarianceNormalization` |
| `MelWeightMatrix` |
| `Min` |
| `Mish` |
| `Mod` |
| `Momentum` |
| `Mul` |
| `Multinomial` |
| `Neg` |
| `NegativeLogLikelihoodLoss` |
| `NonMaxSuppression` |
| `NonZero` |
| `Normalizer` |
| `Not` |
| `OneHot` |
| `OneHotEncoder` |
| `Optional` |
| `OptionalGetElement` |
| `OptionalHasElement` |
| `Or` |
| `Pad` |
| `Pow` |
| `PRelu` |
| `QLinearConv` |
| `QLinearMatMul` |
| `QuantizeLinear` |
| `RandomNormal` |
| `RandomNormalLike` |
| `RandomUniform` |
| `RandomUniformLike` |
| `Range` |
| `Reciprocal` |
| `ReduceL1` |
| `ReduceL2` |
| `ReduceLogSum` |
| `ReduceLogSumExp` |
| `ReduceMax` |
| `ReduceMean` |
| `ReduceMin` |
| `ReduceProd` |
| `ReduceSum` |
| `ReduceSumSquare` |
| `RegexFullMatch` |
| `Relu` |
| `Reshape` |
| `Resize` |
| `ReverseSequence` |
| `RNN` |
| `RoiAlign` |
| `Round` |
| `Scaler` |
| `Scan` |
| `Scatter` |
| `ScatterElements` |
| `ScatterND` |
| `Selu` |
| `SequenceAt` |
| `SequenceConstruct` |
| `SequenceEmpty` |
| `SequenceErase` |
| `SequenceInsert` |
| `SequenceLength` |
| `SequenceMap` |
| `Shape` |
| `Shrink` |
| `Sigmoid` |
| `Sign` |
| `Sin` |
| `Sinh` |
| `Size` |
| `Slice` |
| `Softmax` |
| `SoftmaxCrossEntropyLoss` |
| `Softplus` |
| `Softsign` |
| `SpaceToDepth` |
| `Split` |
| `SplitToSequence` |
| `Sqrt` |
| `Squeeze` |
| `STFT` |
| `StringConcat` |
| `StringNormalizer` |
| `StringSplit` |
| `Sub` |
| `Sum` |
| `SVMClassifier` |
| `SVMRegressor` |
| `Tan` |
| `Tanh` |
| `TfIdfVectorizer` |
| `ThresholdedRelu` |
| `Tile` |
| `TopK` |
| `Transpose` |
| `TreeEnsemble` |
| `TreeEnsembleClassifier` |
| `TreeEnsembleRegressor` |
| `Trilu` |
| `Unique` |
| `Unsqueeze` |
| `Upsample` |
| `Where` |
| `Xor` |
| `ZipMap` |
