# rx-met 量化配置

标准 PyTorch v2 和 ONNX PTQ 共用 JSON1 和 JSON2 的规则。

- 省略 `config_file` 或传入 `None`，使用 RX 内置基础规则。普通层的位宽初值可通过构造参数指定。例如 A16W8 在 PyTorch v2 使用 `default_output_bw=16`、`default_param_bw=8`，在 ONNX 使用 `activation_type="int16"`、`param_type="int8"`。
- 传入文件路径时读取指定的 JSON1。相对路径以当前工作目录为起点，路径不存在时会报错。[base_config.json](../examples/config/base_config.json) 提供标准整数 PTQ 的完整示例，其中显式填写的 A8W8 会覆盖构造位宽。

字符串统一按文件路径解析。原来传入 AIMET 预设别名 `"default"` 或 `htp_v*` 的调用可省略 `config_file` 来采用 RX 默认。旧预设中仍受支持的规则可写入当前 JSON1，已移除字段的回退见[迁移说明](Quant_config_proposal.md#33-b2-迁移范围)。需要节点例外时可使用 [node_override_config.json](../examples/config/node_override_config.json)。两份文件的读取顺序及完整字段见[配置方案](Quant_config_proposal.md)。

## QuantSim 基础配置

`defaults.activations` 独立设置普通算子输入、输出的整数量化开关、位宽、符号、对称性。`defaults.params.weight` 与 `defaults.params.bias` 分别设置参数开关、位宽、符号、对称性和 `per_channel_quantization`。具体算子使用 ONNX 类型名在 `op_type` 中稀疏覆盖。模板使用标准整数 PTQ 默认 A8W8。

例如，令所有 Conv 的数据输入和输出启用 16 位、权重启用 8 位，可将下面的对象放在 `op_type.Conv` 内。

```json
{
  "is_input_quantized": true,
  "is_output_quantized": true,
  "input_bitwidth": 16,
  "output_bitwidth": 16,
  "params": {
    "weight": {
      "is_quantized": true,
      "bitwidth": 8
    }
  }
}
```

未量化的数据端口按 `unquantized_input_dtype` 或 `unquantized_output_dtype` 做标准 FP16、BF16 或 FP32 往返 cast。运算仍采用原计算精度。两份文件的位宽字段与启停独立。普通 bias 同时具备有效的输入和权重 scale 时，标准流程在校准后按运行参数 `bias_bitwidth` 做累加器对齐，默认 INT32。

### 普通激活粒度

输入和输出默认逐张量。启用整数量化后，可分别设置 `input_per_channel_quantization` 或 `output_per_channel_quantization` 为 `true`。对应的 `input_channel_axis`、`output_channel_axis` 接受从 0 开始的轴或负轴，缺省为 `-1`（末轴）。例如 NCHW 输入可指定轴 `1`。字段可写在 JSON1 的 `defaults.activations` 或 `op_type` 中，也可写在 JSON2 的节点规则中。后两处的两个输入字段支持逐端口列表，`null` 沿用该端口的上一级值。

逐通道校准和评估要求已知秩及固定、正数的通道维度。Torch 从构造时的样例输入捕获端口形状，ONNX 从图和形状推断获取固定通道数。评估可改变其他维度，例如批大小，前提是模型接受该形状。原生 GRU/LSTM 的内部点仍用各自的配置。

逐通道普通激活可用于 Torch 和 ONNX 的模拟评估。ONNX 使用 `sim.export(path, filename_prefix, export_model=False)` 保存 raw `1.0.0` 编码。重载时先用相同 JSON1、JSON2 和量化参数重建 QuantSim，再用 `load_encodings_to_sim` 加载 `.encodings`。若目标已有对应的网格位置，`strict=False` 还允许恢复与当前粒度不同的轴和网格。两端的 RX compiler JSON 导出发现此类有效网格时会报错。rx-mlir 的普通激活没有通用的轴解析契约，Conv 和 MatMul 等降低路径要求一个激活 scale。在需要编译器制品的流程中，将普通激活设为逐张量。累加器 bias 对齐也要求一个输入 scale。

## 混合精度配置

在 JSON2 的 `layer_name_config` 中使用准备后的 Torch 模块名或 ONNX 节点名。精确名称优先，否则取第一条有有效字段的匹配通配规则。每个字段独立继承 JSON1，未匹配节点沿用 JSON1 的解析结果。`input_bitwidth` 可写整数或按输入端口排列的列表，例如 `[8, null]`。静态权重使用参数规则。未知字段、角色或零命中的配置会报告 Warning。

在 Torch 中用 `sim.model.named_modules()` 查询完整模块名。校准前应用 JSON2，再检查目标模块的 `input_quantizers`、`output_quantizers` 和 `param_quantizers` 中与例外规则对应的量化器。

在源码仓库根目录运行时，可以直接使用示例目录中的文件。

```python
sim = QuantizationSimModel(model, dummy_input, config_file="examples/config/base_config.json")
apply_mixed_precision_bitwidth(sim.model, "examples/config/node_override_config.json")
```

## 从 1.1.2 升级

从 1.1.2 或使用旧配置格式的内部测试版升级时，顶层 `params`、`defaults.ops`、JSON2 的 `default_config`、`default_bitwidth`、`layer_type_config` 和复数输入键需按迁移表更新。 [旧配方迁移表](Quant_config_proposal.md#33-b2-迁移范围)

## QuantGRU 和 QuantLSTM

JSON1 顶层的 `GRU_config` 和 `LSTM_config` 使用相同结构。`quantization_config` 设置整层开关 `use_quantization`、缩放模式和 Po2 策略，`operator_config` 设置各个量化点。JSON2 按节点名覆盖时沿用这两个块，例如 `operator_config.cell_state.bitwidth`。旧结构兼容读取并提示迁移。两个显式类型声明归一化后在同一字段取不同值时，校准前报冲突。[迁移说明](Quant_config_proposal.md#33-b2-迁移范围) · [GRU 原生字段](../operators/quant-gru/pytorch/config/README.md) · [LSTM 原生字段](../operators/quant-lstm/docs/configuration.md)

## 静态 MatMul 的角色配置

JSON1 的 `op_type` 使用归一化后的算子类型。Torch 静态 MatMul 转成 Linear 后用
`op_type.Gemm`。ONNX 保留 MatMul 时用 `op_type.MatMul`，转成 Gemm 时用
`op_type.Gemm`。识别出的静态权重由 `params.weight` 的生效规则控制。

对于 ONNX 的 `MatMul(W, X)`，当 `W` 是直接连接的静态矩阵 initializer、`X` 是动态输入时，原图仍执行 `W @ X`。左权重的逐通道轴是倒数第二轴，对应输出行。JSON2 的 `input_bitwidth: [8, 16]` 按原图端口 0、1 分别设置 W8、A16，显式 `weight_bitwidth` 优先于端口 0 的位宽。启用对应权重和输入量化后，W8 写入编译器 JSON 的 `param_encodings[W]`，右侧 A16 写入节点的激活输入 1。

启用权重量化时，工具从原始浮点权重计算编码，已有锁定编码则直接复用。
校准前向使用量化再反量化（QDQ）后的权重收集激活范围。
关闭权重量化时，校准和评估都使用原始浮点权重。

## 校准和 Power-of-2

校准必须使用能代表实际输入分布的数据：

```python
import torch
import aimet_torch.v2 as aimet
from aimet_torch.utils_rx import align_bias_scale

sim.model.eval()
with torch.no_grad(), aimet.nn.compute_encodings(sim.model):
    for index, (inputs, _) in enumerate(calib_loader):
        if index >= 100:
            break
        sim.model(inputs.to(device))

align_bias_scale(sim.model, bias_bitwidth=32, verbose=True)
```

普通层 bias 对齐独立于 Power-of-2：校准后先以 INT32、`Sb = Sx * Sw` 对齐，再评估 PTQ。
`align_bias_scale()` 接收 PyTorch 的 `sim.model`；传入 ONNX QuantSim 时分发到
`align_onnx_bias_scale()`。它只调整普通层 bias，不改变其他量化网格。

Power-of-2 是按目标后端要求选用的阶段，PTQ 和 QAT 本身不要求执行此转换。
需要 Po2 时，在上述对齐后把 scale 调整为 2 的幂，再按新的输入、权重 scale 重新对齐 bias，
然后评估。KWS 和 ONNX 示例保留独立的可选转换块；以下为 PyTorch 侧调用片段：

```python
from aimet_torch.utils_rx import apply_power_of_2_workflow

apply_power_of_2_workflow(
    sim.model,
    method="cover_range",
    tolerance=0.02,
    align_bias_scale=False,
    verbose=True,
)
align_bias_scale(sim.model, bias_bitwidth=32, verbose=True)
```

不需要 Po2 时省略上面整段，保留校准后的 bias 对齐，直接进入评估、可选 QAT 和导出。
底层 `apply_power_of_2_workflow(..., align_bias_scale=True, bias_bitwidth=32)` 保留原有的
合并调用方式；标准流程使用独立 helper，使 bias 对齐不依赖可选的 Po2 阶段。

`apply_power_of_2_workflow()` 的 `method`、`tolerance` 同时传给普通量化器和原生
QuantGRU / QuantLSTM，默认分别为 `"cover_range"`、`0.02`。这两个参数控制
Po2 转换，不改变此前选择的 MinMax、SQNR 或 Percentile 校准方法。

| 参数 | 取值与行为 |
| --- | --- |
| `method="cover_range"` | 当校准网格跨度与最近的 2 的幂的相对差小于容差时，scale 取最接近的 2 的幂；否则向上取整到 2 的幂 |
| `method="round"` | scale 取最接近的 2 的幂，不使用容差判断；仍校验 `tolerance` 的合法性 |
| `tolerance` | 有限非负数，`0.02` 表示 2%；设为 `0.0` 可关闭接近幂次时的容差分支。GRU 要求非零值在 C++ float32 中可表示 |

原生算子保留各自的位宽、对称性和范围构造规则；内部 bias 仍按各自的安全范围及
余量规则处理，不能据此认为 `round` 会对内部 bias 无条件就近取整。

全局工作流显式使用自己的 `method`、`tolerance`，覆盖循环层原先的 Po2 策略，
包括已启用 Po2 的循环层。单独使用循环算子时，调用
`gru.enable_po2(method=..., tolerance=...)` 或 `lstm.enable_po2(method=..., tolerance=...)`；
省略的参数继承该实例当前策略，显式参数覆盖当前值。

原生层重复应用已经生效的相同策略保持编码不变；改变策略时从保留的原始校准来源重新
计算。若参数已锁定或缺少所需来源，会在应用原生转换前拒绝该请求。公共编译器编码
不保存校准统计或策略来源；若导入的编码不能提供改变策略所需的原始范围，需要
重新校准。原生独立参数文件及 pickle 保留策略配置。整网的不同策略对照应分别从同一份 Po2 转换前的
校准状态开始，或用相同数据重新校准：普通量化器转换会覆盖当前网格，不能在已转换
的模型上连续改变参数来代替独立消融实验。

自定义策略要求匹配的 GRU / LSTM 算子包。旧包若不能应用这些参数，工作流会明确
报错；升级 LSTM 时需要同时更新 Python 包和原生扩展，不能只替换 Python 文件。

PyTorch 工作流分别处理普通 AIMET 量化器与原生 QuantGRU/QuantLSTM。模型只有原生
循环层时，普通量化器列表可以为空，仍会执行原生 Po2，并同步、验证实际生效的编码。
校准缺失、非法 scale 或算子参数锁阻止转换时会抛出异常；FX 图中明确为非 Tensor
常量的输入槽不要求校准。Po2 工作流验证普通量化器和原生编码并生成比较报告；
标准流程随后独立对齐普通 bias，再评估或导出。

返回值保留原有统计字段，并增加 `verification`：`generic` 记录普通量化器数量，
`native` 记录原生模块数量和编码验证结果。各分支的 `status` 为 `verified` 或
`not_applicable`；没有启用的量化目标时，总状态为 `not_applicable`。
原生模块的结果还记录当前 `po2_method`、`po2_tolerance`；实际 scale 是否为
2 的幂由独立的编码校验确认，这两个配置字段不用于推断导入编码的历史来源。
`all_power_of_2` 保留原有布尔兼容行为，无目标时仍为 `True`，不表示实际验证过模型。

### Conv/Linear bias 对齐的范围检查

`align_bias_scale(sim.model, bias_bitwidth=32)` 在 PyTorch 中
实际将已校准 Conv/Linear 的 bias 量化器设为指定的有符号位宽（默认 32），并使用精确的
`Sb = Sx * Sw`。对齐前逐通道检查当前 bias 的整数码是否可表示。显式请求 16 位但范围
不足、32 位仍溢出、scale 小于量化器下限或通道布局不兼容时抛出 `ValueError`，不再静默
截断或吞掉错误。普通未校准/未量化层仍报告为 skipped，需在使用部署结果前检查统计。

支持标量输入 scale，以及逐张量或与输出通道一一对应的权重/bias scale。目标后端需要支持
所选 bias 位宽；不能仅修改元数据而让部署继续按 bias16 执行。对齐只检查当前参数，QAT
期间仍应监测固定编码下的参数饱和；重复调用不会改变已经对齐的网格。

该对齐不覆盖原生 QuantGRU/QuantLSTM 内部 bias。循环算子当前保留独立配置的
bias 编码，再重缩放到乘积 scale 的累加域；它与 INT32、`Sb = Sx * Sw` 的直接
累加方案存在设计差异，详见 [Bias 编码差异](QuantLSTM_integration.md#bias-编码差异)。

## QAT 和重新加载

进入 QAT 前应冻结量化参数，并在训练模式下保持 BatchNorm 统计量冻结：

```python
from aimet_torch.utils_rx import freeze_quantizer_parameters
from aimet_torch.utils_rx import set_train_mode_freeze_bn

freeze_quantizer_parameters(sim.model, freeze_bn_affine=True)
set_train_mode_freeze_bn(sim.model)
```

冻结和创建训练 optimizer 应在校准、bias 对齐及所选的 Po2 转换与重新对齐后执行；
恢复已有编码时，在编码加载完成后执行。CPU 只支持校准
和 PTQ；浮点训练与 QAT 使用 CUDA。

恢复顺序取决于权重的保存形式。KWS 保存的是主权重，先严格加载到对应模型，再创建
QuantSim、应用相同配置并加载编码；完整 QuantSim `state_dict` 则要求匹配的量化模型。
保存方式、代码片段和输出对照见
[权重和编码恢复](Export_and_reload.md#权重和编码恢复)。

## 分阶段量化

每个模型根据自身结构与精度评估维护阶段划分、配置、校准数据、权重和评估结果。
新阶段可通过 `load_quantizer_encodings(..., allow_overwrite=False)` 锁定已确认的编码，
避免后续校准覆盖。保存、筛选和精确网格恢复规则见
[分阶段编码保存与恢复](Export_and_reload.md#分阶段编码保存与恢复)。

## 检查清单

- 传入 `config_file` 时，路径指向实际存在的 JSON1 文件。
- 基础配置在创建 QuantSim 时加载；如需混合精度覆盖，在校准前应用。
- 百分位参数在 `compute_encodings` 前设置。
- 校准数据与部署输入的名称、形状、类型和分布一致。
- 普通层 bias 在校准后对齐到乘积 scale，再评估 PTQ；执行 Po2 后重新对齐再评估。
- QuantGRU / QuantLSTM 配置在校准前加载，并使用共享校准过程。
- QAT 前冻结量化参数和 BatchNorm。
- 重建模型使用与训练侧相同的模型预处理和量化配置。
- 性能或精度结论包含模型版本、数据集、配置和复现命令。
