# 整模型量化 Python API

在已安装 rx-met 的环境里，选择与你的模型对应的示例，在可写目录中运行。PyTorch 和 ONNX 的调用顺序相同。先创建量化模拟器（QuantSim），再校准并导出。如果需要调整个别节点，请在校准前应用节点规则。下面两个示例都使用内置规则，无需准备 JSON 文件。

[PyTorch 示例](#用-pytorch-完成一次量化) · [ONNX 示例](#用自己的-onnx-接入) · [创建](#创建-quantsim) · [覆盖](#按节点覆盖可选) · [校准](#校准并检查结果) · [导出](#导出)

## 用 PyTorch 完成一次量化

以下代码在 CPU 上创建一个线性层，用八批随机输入验证 API。接入自己的网络时，换成已加载浮点权重的模型和经过实际前处理的校准数据。

```python
import torch
from aimet_torch import rx_quant as rx

torch.manual_seed(7)
model = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval()
samples = [torch.randn(1, 4) for _ in range(8)]
sim = rx.QuantizationSimModel(model, samples[0])
sim.model.eval()
report = rx.compute_encodings(sim, samples)
print(report["calibration"], report["stages"])
sim.model.cpu().eval()
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(files["onnx"], files["encodings"])
```

校准报告应显示 8 个批次。程序最后会打印本次导出的 `model.onnx` 和 `model.json` 的实际路径。

## 用自己的 ONNX 接入

下面的代码读取单输入静态模型 `model.onnx` 和预处理后的样本 `sample.npy`。样本数组的形状（含 batch 维）和数据类型必须与模型输入一致。

多输入模型的每个输入名都要在 `feed` 中有对应的数组。用多批数据校准时，每批建一个输入字典，再把这些字典按顺序组成列表，替换下方的 `[feed]`。

```python
import numpy as np
import onnx
from aimet_onnx import rx_quant as rx

model = onnx.load("model.onnx")
feed = {model.graph.input[0].name: np.load("sample.npy")}
sim = rx.QuantizationSimModel(model, feed, providers=["CPUExecutionProvider"])
report = rx.compute_encodings(sim, [feed])
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(files["onnx"], files["encodings"])
```

导出成功后，程序打印的两个路径分别指向部署图和编译器编码。如果 ONNX 使用外置权重，请一并保留图中引用的数据文件。

## 两端的输入要求

| 接口 | PyTorch | ONNX |
| --- | --- | --- |
| 导入 | `from aimet_torch import rx_quant as rx` | `from aimet_onnx import rx_quant as rx` |
| `model` | 评估模式的 `torch.nn.Module` | 已加载的静态 `onnx.ModelProto` |
| `dummy_input` 和每批校准输入 | Tensor 或按位置传参的 Tensor 元组，不带标签 | `{输入名: NumPy 数组}`，包含全部模型输入 |
| 评估对象 | `sim.model` | ONNX QuantSim 的 `sim.session` |
| 导出前 | `sim.model.cpu().eval()` | 无需迁移模型 |

## 创建 QuantSim

```text
PyTorch  rx.QuantizationSimModel(model, dummy_input, *, base_config_file=None, config_file=None, **kwargs)
ONNX     rx.QuantizationSimModel(model, dummy_input, *, base_config_file=None, **kwargs)
```

下面以加载自定义基础配置为例。运行时，请将示例文件名换成实际路径。

```python
sim = rx.QuantizationSimModel(model, dummy_input, base_config_file="base.json")
```

函数返回对应框架的量化模拟器。`base_config_file` 指向基础配置文件（JSON1），相对路径从当前工作目录解析。省略该参数或传入 `None` 时使用内置规则。要使用[示例 JSON1](../../examples/config/base_config.json)，请显式传入它的路径。

在 PyTorch 中，先准备好模型。需要量化循环层内部的计算时，创建模拟器前先[替换循环层](../guides/recurrent.md#使用与配置)。在 ONNX 中，可传入 `providers=["CPUExecutionProvider"]` 选择 CPU。

## 按节点覆盖（可选）

`rx.apply_node_override_config(sim, node_override_config_file, verbose=True)` 在当前模拟器上应用节点规则，返回统计字典。

```python
rx.apply_node_override_config(sim, node_override_config_file="nodes.json")
```

在校准前调用此函数。它直接更新传入的 `sim`，后续校准仍使用这个对象。只用基础规则时可以跳过这一步。[JSON 配置](configuration.md#查找配置键)列出了类型键、实例名和覆盖规则。

## 校准并检查结果

`rx.compute_encodings(sim, calibration_data, *, on_stage_end=None, **options)` 返回本次校准的报告字典。

```python
report = rx.compute_encodings(sim, calibration_data)
print(report["calibration"], report["effective_config"], report["stages"])
```

`calibration_data` 必须是非空的可迭代对象。函数只遍历一次，每批输入的格式应与 `dummy_input` 一致。请确保整套数据能覆盖所有已启用的量化点。

ONNX 只有一批输入时，可以像上面的示例一样传入 `[feed]`，让函数每次迭代拿到一个完整的输入字典。PyTorch 模型有多个输入时，每批用一个元组按位置传参。

校准完成后，函数按配置执行 Power-of-2 转换和 bias 对齐，并把结果保存在模拟器中。无需再手动转换。

| 返回字典的键 | 含义 |
| --- | --- |
| `calibration` | `batches` 和 `samples` 统计 |
| `effective_config` | 实际生效的校准、Power-of-2 和 bias 策略 |
| `stages` | 运行顺序、完成或跳过状态及原因 |
| `po2`、`bias_align` | 转换报告，跳过时为 `None` |

要比较各阶段的精度，传入 `on_stage_end=callback`。函数会在 `ptq` 阶段和已启用的 `po2` 阶段调用 `callback(stage, sim)`。在回调里用独立验证集评估模型，不要修改 `sim`。

`enable_po2`、`po2_method` 和 `po2_tolerance` 控制 Power-of-2 转换，`align_bias_scale` 和 `bias_bitwidth` 控制 bias 对齐。显式传入的值优先于配置文件。如果两项都启用，先执行转换，再对 bias 做最终对齐。

## 导出

```text
PyTorch  rx.export_onnx_json(sim, output_dir, filename_prefix, *, dummy_input_shape=None, opset=18)
ONNX     rx.export_onnx_json(sim, output_dir, filename_prefix)
```

```python
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(files["onnx"], files["encodings"])
```

PyTorch 和 ONNX 都返回字典。`onnx` 和 `encodings` 的值都是 `pathlib.Path`，分别指向部署模型和配套的编译器 JSON。默认运行目录带时间戳，后续步骤请直接使用返回的路径。如果模型引用了外置权重，交付时还要保留相应的数据文件。

PyTorch 还可指定 `dummy_input_shape` 和 `opset`（默认 18）。省略 `dummy_input_shape` 时，导出器复用创建模拟器时的样例输入。ONNX 的返回字典还包含 `coverage`、`onnx_shapes` 和 `quantization_rules`。

同名函数的参数和返回值取决于导入路径。上面的 `rx_quant` 接口都返回字典。如果直接调用[底层导出接口](export.md#导出入口)，`aimet_torch.rx_export.export_onnx_json` 返回两个字符串组成的元组，`aimet_onnx.rx_ptq.export_onnx_json` 则需要额外传入原模型。

## 延伸阅读

模型包含循环层时，使用与设备匹配的应用包。要验证部署模型，请看 [ONNX 重载与验证](../guides/onnx.md#输出)。要继续训练，请看 [PyTorch 训练恢复](export.md#权重和编码恢复)。
