# 导出与恢复参考

部署和重载 ONNX QuantSim 时，使用同一次导出的 ONNX、编译器 JSON 及模型引用的外置权重。恢复 PyTorch 量化训练时，准备模型检查点、配套编码和原配置。

[导出前检查](#导出前提与校验) · [恢复主权重](#主权重检查点) · [恢复 QuantSim](#quantsim-state_dict) · [恢复阶段编码](#分阶段编码保存与恢复)

## 制品与用途

| 制品 | 内容与用途 |
| --- | --- |
| 主权重检查点 | 保存模型权重及业务所需的网络类型、前处理状态等信息，供 PyTorch 重建模型 |
| `<prefix>.onnx` | 不含 Q/DQ 的部署图，保存计算结构和模型参数 |
| 外置权重（如 `<prefix>.data`） | 仅在 ONNX 引用外置数据时需要。交付和重载时保留所有引用文件及其相对位置 |
| `<prefix>.json` | 与同次 ONNX 配套的公共编译器编码，当前为 schema 4 |
| 阶段编码 JSON | `save_quantizer_encodings()` 保存的全部或部分量化网格，供分阶段校准和训练恢复 |

以导出接口返回的路径为准。旧目录中的 `.encodings` 和 `.aimet.encodings` 可忽略。`.meta.json` 和[运行记录](runtime.md)用于诊断和评估。

## 导出前提与校验

1. 普通激活使用逐张量网格。逐通道激活仅用于 QuantSim 评估。若已启用，请将相应的 `input_per_channel_quantization` 或 `output_per_channel_quantization` 改为 `false`，重新创建模拟器并校准。权重可以逐通道量化。
2. 要导出原生循环层，QuantGRU 必须有 bias，即使关闭量化也一样。QuantLSTM 支持 `bias=False`。无偏置 GRU 的处理方法见[循环层约束](../guides/recurrent.md#使用与配置)。
3. 确保所有启用的量化点都已校准或加载有效编码。两端的 `rx_quant.compute_encodings` 根据配置执行 Po2 转换和 bias 对齐。默认按最终的 `Sb = Sx * Sw` 对齐到 INT32，原生循环层在内部对齐两路 bias。导出和恢复也支持 affine 编码，不会自动重新校准或转换。
4. PyTorch 需要 QAT 时，先用校准好的网格训练。导出前将 `sim.model` 移到 CPU 并切换到 `eval()` 模式，确认样例输入的静态形状符合部署要求。

两端都会把预期编码写入 ONNX 元数据，核对图结构、节点名、形状以及端口和 initializer 的对应关系。每个启用的端口、参数和原生内部量化点都要有匹配的编码，各通道的 scale 必须为有限正数。关闭量化的端口和参数保留浮点值，标量常量和控制输入保持原值。

校验失败时，先按报错中的字段路径定位，例如 `encodings.activation_encodings.module_add.output.0`。Torch 允许保留可追溯到原图、后来被简化掉的节点编码。形状算子的例外见[继承编码](#形状算子的继承编码)。

文件校验通过后仍须验证任务精度。失败时已写出的文件只用于排查，不应作为通过验证的部署制品。

## 导出入口

整模型流程调用对应框架的 `rx_quant.export_onnx_json(sim, output_dir, filename_prefix)`。从返回字典的 `onnx` 和 `encodings` 获取实际路径。PyTorch 默认复用创建模拟器时的样例输入，若部署批量不同，请显式传入 `dummy_input_shape`。

下面以已完成校准的 PyTorch 模型为例。ONNX 使用相同的调用方式，改从 `aimet_onnx` 导入 `rx_quant`，跳过 `sim.model.cpu().eval()`。

```python
from aimet_torch import rx_quant

sim.model.cpu().eval()
files = rx_quant.export_onnx_json(sim, output_dir="output", filename_prefix="model")
onnx_path, encodings_path = files["onnx"], files["encodings"]
```

如果需要自行传入原图或控制底层导出器，参阅 [PyTorch 底层接口](#pytorch-quantsim) 或 [ONNX 底层接口](#onnx-quantsim)。

## 权重和编码恢复

本节用于从 PyTorch 检查点继续评估或训练。首先确认检查点保存的是主权重还是量化模型状态。恢复时必须使用相同的网络类型、模型
准备方式、基础配置及所用的可选覆盖配置、默认位宽和量化方案，不能用 `strict=False` 隐藏模型结构差异。

### 主权重检查点

KWS 在保存前调用 `sim.get_original_model(sim.model, qdq_weights=False)`，检查点中的
`model` 是提取后的主权重，另保存 `rnn_type`、`model_variant` 和外置 MFCC 状态
`speech_features`。它不依赖 QuantSim 的内部 Python 状态。使用 KWS 时由示例的
`load_checkpoint()` 校验网络类型、前处理和兼容迁移，并严格加载权重。

自有模型可以采用相同的分离方式。以下片段假定已按原配置导出，`encodings_path` 指向该次编译器 JSON。`build_model()` 提供相同结构的浮点模型，`dummy_input` 与模型在同一设备上，`base_config` 和 `node_override_config` 是保存时使用的配置路径。未使用节点覆盖时将 `node_override_config` 设为 `None`。

```python
from pathlib import Path

import torch
from aimet_torch import model_preparer, rx_quant
from aimet_torch.staged_quantization_utils import load_quantizer_encodings

weights_path = Path(encodings_path).with_suffix(".weights.pth")
master = sim.get_original_model(sim.model, qdq_weights=False)
torch.save({"model": master.state_dict()}, weights_path)

sim_options = dict(
    dummy_input=dummy_input,
    base_config_file=base_config,
    node_override_config_file=node_override_config,
)
fresh_model = model_preparer.prepare_model(build_model().eval())
template_sim = rx_quant.QuantizationSimModel(fresh_model, **sim_options)
master_model = template_sim.get_original_model(template_sim.model, qdq_weights=False)
del template_sim
state = torch.load(weights_path, map_location="cpu", weights_only=True)
master_model.load_state_dict(state["model"], strict=True)
fresh_sim = rx_quant.QuantizationSimModel(master_model, **sim_options)
load_report = load_quantizer_encodings(
    fresh_sim.model,
    load_path=encodings_path,
    skip_if_not_found=False,
    allow_overwrite=False,
)
fresh_sim.model.eval()
```

如果保存时显式指定了位宽、量化方案等，请将相同参数加入 `sim_options`。直接使用 `aimet_torch.v2.quantsim.QuantizationSimModel` 时，基础配置参数名为 `config_file`。

模板 QuantSim 用于重建图结构，无需校准。它会对目标主模型执行与保存时相同的规范化。即使原模型的 MatMul 左侧是常量，重建后的权重键也能与检查点严格匹配。

恢复时还须重复项目自定义的图改写，并重新应用量化开关和输入量化策略，例如 KWS 的 attention 量化器设置。不要跳过不匹配的条目。

### QuantSim state_dict

如果保存的是 `sim.model.state_dict()`，请先按原配置重建 QuantSim，再加载这份状态。普通量化器的参数和形状取决于图结构和实现版本，因此不能把这份状态当作主权重直接加载到普通模型中。

即使保存的是完整 `state_dict`，原生 GRU/LSTM 的内部量化状态也需另存。请配套保存编译器 JSON 或阶段编码。加载权重后，对重建的 `sim.model` 调用 `load_quantizer_encodings()` 恢复编码。保存时关闭量化的循环层，要在加载编码前重新禁用。

旧流程若刻意只把量化模型中的主权重部分加载到新 QuantSim，可以使用非严格加载，
但必须检查返回的 `missing_keys` 只包含预期的量化器参数、`unexpected_keys` 为空，
随后从配套文件完整加载编码。该方式不是处理任意缺失键的通用修复。

### 恢复结果验证

先核对 `load_report["loaded"]`、`load_report["skipped"]` 和启用的量化器。对同一批输入比较恢复前后的模型输出，记录设备、容差和任务指标。[PyTorch 教程](../guides/pytorch.md#7-严格恢复并比较结果)显式调用 `torch.testing.assert_close`，示例容差为 `atol=1e-5`、`rtol=1e-4`。请按模型的数值范围调整。

KWS 示例会在恢复后重新评估，有标签时计算分类精度。ONNX PTQ 示例在 `evaluation.reloaded` 记录推理批次数和可选的分类精度。两个脚本都不对恢复前后的输出做逐元素一致性断言。库函数 `run_onnx_ptq()` 另将重载输出与导出前最终量化状态的输出作比较。

若名称不匹配，先核对模型准备方式、配置和默认位宽。继续 QAT 时，请按 [QAT 冻结要求](../guides/pytorch.md#5-可选cuda-qat)设置量化器和 BatchNorm，固定编码后再创建优化器。

## 分阶段编码保存与恢复

`save_quantizer_encodings(sim.model, save_path, layer_types=None)` 只保存量化参数，不保存模型权重。可以保存所有层，也可以用 `layer_types` 选择类型。加载时，`load_quantizer_encodings()` 同时支持 `layer_types` 和 `exclude_layer_types`，排除规则优先。

`skip_if_not_found` 默认为 `True`。设为 `False` 后，如果选中的原生循环层缺少编码，或部分普通量化器加载失败，工具会报错。对于普通层，加载器按编译器 JSON 中已有的条目逐条处理。文件里缺失的条目以及无法匹配的模块或输入槽仍可能被跳过。要确认是否恢复完整，请核对加载统计、目标量化器和恢复前后的输出。

加载器默认使用 `allow_overwrite=False`，锁定导入的网格，避免后续校准或 QAT 改写量化参数。需要重新校准时，显式传入 `allow_overwrite=True`。如需保留原有的锁定策略，传入 `allow_overwrite=None`。

分阶段加载会先检查相邻端口的锁定状态是否冲突。检查失败时，模型保留加载前的状态。由于加载可能重新绑定共享量化器或改变参数的表示方式，建议加载完成后再创建 QAT 优化器。

普通激活编码按模块的输入或输出端口恢复。一个端口下的多条通道记录共同描述该端口的量化网格，
通道数须与目标量化器的形状相容。旧文件中带额外端口包装的记录也可加载。

阶段文件加载以保存的 `qmin/qmax/symmetric/scale/offset` 为准，包括独立 bias 对齐后与初始
配置不同的位宽，以及所选的 Po2 网格。普通 affine 量化器通过 scale/offset 参数化精确恢复，不从
实数 min/max 反推网格；目标量化器形状必须匹配，非法 scale、offset 或不一致范围
会抛出 `ValueError`。加载后再冻结量化器参数或创建训练 optimizer。

关闭量化的原生循环层可以不写编码；文件中有效的原生循环层编码被显式加载后，会启用
该层量化。原生阶段参数、状态和编码回读规则见 [循环算子接入](../guides/recurrent.md)。
每个阶段应配套保存配置、模型权重和评估结果，并记录可追溯的校准数据版本与前处理。
精度结论还应注明模型版本、验证集和复现命令。

## 底层导出接口

### PyTorch QuantSim

```python
from aimet_torch.rx_export import export_onnx_json

onnx_path, encodings_path = export_onnx_json(
    sim,
    export_dir="output/export",
    filename_prefix="model",
    dummy_input_shape=(1, 49, 20),
    opset=18,
)
```

按 `forward` 的实际输入设置 `dummy_input_shape`。底层接口省略该参数时使用兼容旧调用的默认形状 `(1, 16000, 1)`。

`opset` 默认为 18。导出器使用 PyTorch 的传统导出接口（`dynamo=False`），返回元组 `(onnx_path, encodings_path)`。两个值都是字符串，分别指向最终的 ONNX 和 `.json` 文件。

多输入模型可按 `forward` 的位置参数顺序传入多个 shape、Tensor 或 NumPy 数组。
数组输入保留实际值、dtype 和 shape，并转到 CPU；shape 输入生成浮点零张量。
单输入模型继续支持一个 shape tuple。例如双输入 Add：

```python
onnx_path, encodings_path = export_onnx_json(
    sim, export_dir, "two_input_add",
    dummy_input_shape=(left_array, right_array),
)
```

这里的 `left_array`、`right_array` 是模型所需的实际示例输入，`export_dir` 是输出根目录。
单输入导出时请求 ONNX 输入名 `input`；多输入时由导出器生成输入名，后处理从生成的图
读取实际输入名和静态 shape。`filename_prefix` 只能是单个文件名，不能包含目录。

### ONNX QuantSim

```python
from aimet_onnx.rx_ptq import export_onnx_json

artifacts = export_onnx_json(
    sim,
    original_model,
    output_dir="output/export",
    filename_prefix="model",
)
```

此片段接收 ONNX QuantSim 和对应的原模型。返回字典包含：

| 键 | 值 |
| --- | --- |
| `onnx` | Clean ONNX 的 `Path` |
| `encodings` | 最终编译器 `.json` 的 `Path` |
| `coverage` | 编译器编码覆盖率记录 |
| `onnx_shapes` | ONNX shape 补全报告 |
| `quantization_rules` | 供运行报告使用的配置快照 |

重载时，工具根据 ONNX 记录的端口归属恢复独立输入网格和浮点评估时的舍入方式，再从编译器 JSON 读取实际位宽、scale 和 zero point。例如，即使上游输出使用 A16，下游单独关闭量化的输入端口也会保持关闭。

校准方案和百分位优先使用调用时显式传入的值，其次使用 ONNX 中保存的生效值，最后依次使用 JSON1 和 API 默认值。运行 `run_onnx_ptq()` 或 ONNX PTQ 示例还会生成 `.meta.json` 评估报告。

兼容名称 `export_onnx_compiler_artifacts()` 接受同样的参数，返回相同的字典。两端共用[编译器编码规范](compiler.md)。从磁盘重载时，用 `load_onnx_ptq_artifacts(artifacts, dummy_input, providers=providers)`，其中 `dummy_input` 是一份按输入名组织的 NumPy 数组字典。完整示例见 [ONNX PTQ](../guides/onnx.md#输出)。

## 图准备与后处理

### Linear 与量化边界

带偏置的高维 Linear 在导出副本中转换为 Reshape → Gemm → Reshape，保留融合计算
和原有输入、输出、参数编码；无偏置 Linear 保持单个 MatMul。Gemm 使用原模块名，
权重与偏置名称保持对应，不新增中间量化位置，也不修改训练侧 QuantSim。
乘一、加零和单输入 Concat 的量化边界保留在最终 ONNX。

### 静态 MatMul

PyTorch QuantSim 在校准前规范化的静态矩阵乘法，导出为标准右常量 MatMul。
左常量路径通常含输入和输出的 Transpose，常量转置直接折叠进 initializer；不引入
自定义 ONNX 算子。外部输入输出形状保持，内部节点和权重存储方向可能变化。

内部 Linear 权重为 `[输出通道, 输入通道]`，ONNX 右权重为
`[输入通道, 输出通道]`。逐通道 scale 的数量和顺序不变，最终编译器参数编码
显式记录 `axis=1`；方阵也不能依赖 scale 数量猜测轴。
权重位于 `param_encodings`，动态输入位于算子的 `input[0]`，同一权重边不重复
生成另一份激活量化。布局变换沿用原量化网格。

恢复量化模型时，先从原浮点模型开始，重复保存时的模型准备和 QuantSim 创建步骤，再加载保存的 `state_dict` 和编码。规范化后的主权重和 QuantSim 状态使用内部结构的键，不能直接严格加载到未经转换的模型。原始浮点检查点仍可在模型准备之前加载。

如果从旧版的双输入逐张量配置改用逐通道权重量化，请重新校准。不能沿用旧的冻结编码，也不能保证旧优化器状态可以直接用于续训。具体转换见运行目录中的 `config/static_matmul.json`。

### GELU

`prepare_model()` 自动把 `nn.GELU` 和 `F.gelu` 替换为显式计算模块，保留
`approximate="none"` 的 Erf 公式和 `approximate="tanh"` 的近似公式。
Div/Erf/Add/Mul/Pow/Tanh 按所选公式参与校准与 QAT，标量常量仍豁免。
准备必须在创建 QuantSim 前完成；旧浮点权重可复用，原模块边界编码不能覆盖新增
中间量化器，需要重新校准并评估 QAT 精度。

### BatchNorm 与 FX 参数

KWS 使用 `QuantizableBatchNorm2d`，准备时展开为 Sub/Div/Mul/Add，统计量通过算子
输入参与校准。标准 BatchNorm 未启用统计量量化时，统计量以浮点形式导出。
导出器按 FX 参数的使用位置，把 reshape/常量折叠后的 initializer 恢复为参数编码名称，
不通过参数数值猜测归属。

使用 Percentile 校准时，FX 展开的 BatchNorm 和自定义模块的权重、偏置也按配置的百分位校准。
FX 展开模块的参数只由原模块 `param_quantizers` 量化一次，导出通过 `param_encodings`
覆盖参数边，不再写一份不同的 activation encoding。普通主权重模型提取会移除辅助
FX 量化调用；提取 QDQ 权重模型时则把实际执行的参数网格应用到副本。
旧版同时保存无效父参数编码和子输入编码的阶段文件不保证兼容，应从固定 FP 权重重新校准。

### 形状算子的继承编码

`Flatten`、`Reshape` 等算子只改变形状。输入已经量化时，编译器仍需知道输出用哪个网格。例如，在 `Conv → Flatten` 中，rx-mlir 可以根据 Conv 的输出网格确定 Flatten 的量化类型。

因此，PyTorch 导出的编译器 JSON 可以省略这类继承来的端口编码。ONNX PTQ 则会为能推导出网格的浮点数据端口显式写入编码。目前两种导出方式仍有这一区别。

如果 `load_onnx_ptq_artifacts()` 能沿图推导出继承的网格，文件中就可以省略对应记录。已经写入的编码必须与恢复结果逐项一致。独立量化点仍须提供自己的编码。
