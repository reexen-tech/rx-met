# 整模型量化 Python API

安装好 rx-met 后，在可写目录中选择一条路径运行。两端都按创建 QuantSim、按需覆盖节点、校准、导出的顺序调用。直接运行下面的示例无需准备 JSON 配置。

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

校准报告应显示 8 个批次。最后打印同一次导出的 `model.onnx` 和 `model.json` 的实际路径。

## 用自己的 ONNX 接入

以下片段假设有单输入静态 `model.onnx` 和已预处理的 `sample.npy`，数组的 shape（含 batch）和 dtype 必须与模型一致。
多输入时，请为每个输入名提供数组。多批校准时把每批的输入字典按顺序放入列表，替换下方的 `[feed]`。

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

校准成功后，打印出的两个路径分别指向部署图和编译器编码。同一模型如果使用外置权重，还要保留部署图引用的数据文件。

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

以下片段展示可选参数。使用自定义规则时，把示例中的文件名替换为本地路径。

```python
sim = rx.QuantizationSimModel(model, dummy_input, base_config_file="base.json")
```

返回对应框架的量化模拟器。`base_config_file` 是基础规则文件（JSON1），路径相对于进程工作目录。
省略或传 `None` 使用内置规则。随附的[示例 JSON1](../../examples/config/base_config.json)需要显式传入才能应用其中的设置。
PyTorch 在创建前完成[循环层替换](../guides/recurrent.md#使用与配置)和模型准备。ONNX 可传 `providers=["CPUExecutionProvider"]` 选择运行提供程序。

## 按节点覆盖（可选）

`rx.apply_node_override_config(sim, node_override_config_file, verbose=True)` 在当前模拟器上应用节点规则，返回统计字典。

```python
rx.apply_node_override_config(sim, node_override_config_file="nodes.json")
```

在校准前调用，继续使用原来的 `sim`。只用基础规则时跳过此行。
[JSON 配置](configuration.md#查找配置键)列出类型键、实例名和覆盖规则。

## 校准并检查结果

`rx.compute_encodings(sim, calibration_data, *, on_stage_end=None, **options)` 返回本次校准的报告字典。

```python
report = rx.compute_encodings(sim, calibration_data)
print(report["calibration"], report["effective_config"], report["stages"])
```

`calibration_data` 是非空可迭代对象，只遍历一次。每批格式与 `dummy_input` 相同。
单个 ONNX 输入字典要放在列表里，多输入 PyTorch 的每批使用元组。数据须覆盖所有启用的量化点。
校准后按配置执行 Power-of-2 转换和 bias 对齐，结果保存在模拟器内。不要重复手动转换。

| 返回字典的键 | 含义 |
| --- | --- |
| `calibration` | `batches` 和 `samples` 统计 |
| `effective_config` | 实际生效的校准、Power-of-2 和 bias 策略 |
| `stages` | 运行顺序、完成或跳过状态及原因 |
| `po2`、`bias_align` | 转换报告，跳过时为 `None` |

可传 `on_stage_end=callback`，回调签名为 `callback(stage, sim)`。在 `ptq` 和启用时的 `po2` 阶段用独立验证集只读评估。
可通过 `enable_po2`、`po2_method`、`po2_tolerance` 控制转换，通过 `align_bias_scale`、`bias_bitwidth` 控制对齐。显式传值优先于配置文件。转换先于最终的 bias 对齐。

## 导出

```text
PyTorch  rx.export_onnx_json(sim, output_dir, filename_prefix, *, dummy_input_shape=None, opset=18)
ONNX     rx.export_onnx_json(sim, output_dir, filename_prefix)
```

```python
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(files["onnx"], files["encodings"])
```

两端返回字典。`onnx` 和 `encodings` 都是 `pathlib.Path`，分别指向部署模型和配套编译器 JSON。
使用返回路径，默认运行目录带时间戳。若 ONNX 引用了外置权重，交付时保留对应数据文件。
PyTorch 可额外指定 `dummy_input_shape` 和 `opset`（默认 18），省略输入时复用构造模拟器的样例。
ONNX 还返回 `coverage`、`onnx_shapes` 和 `quantization_rules`。

注意导入路径。[底层导出接口](export.md#导出入口)中，`aimet_torch.rx_export.export_onnx_json` 返回两个字符串组成的元组，`aimet_onnx.rx_ptq.export_onnx_json` 还需要原模型参数。上面的 `rx_quant` 调用统一使用字典。

## 延伸阅读

使用循环层时选择与设备匹配的应用包。继续查看 [ONNX 重载与验证](../guides/onnx.md#输出)和 [PyTorch 训练恢复](export.md#权重和编码恢复)。
