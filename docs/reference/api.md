# 整模型量化 Python API

**新建量化任务必须显式传入 `base_config_file`（JSON1）。** 有节点例外时，在同一次构造中传入 `node_override_config_file`（JSON2）。PyTorch 和 ONNX 都使用以下三步。

| 步骤 | 函数 | 返回值 |
| --- | --- | --- |
| 1. [加载配置并创建模拟器](#创建-quantsim) | `rx.QuantizationSimModel` | 量化模拟器 `sim` |
| 2. [校准](#校准并检查结果) | `rx.compute_encodings` | 校准报告 `report` |
| 3. [导出](#导出) | `rx.export_onnx_json` | 包含模型和编码路径的字典 `files` |

运行以下任一示例前，请在工作目录准备 `base_config.json`。这份最小配置显式选择校准方法，其他字段沿用库的默认值。也可以传入自己的[基础配置](configuration.md#基础配置)。

```json
{"defaults": {"calibration": {"method": "min_max"}}}
```

## 用 PyTorch 完成一次量化

在可写目录中运行。示例在 CPU 上用 8 批随机输入验证接口。接入自己的模型时，请加载浮点权重，用经过部署前处理的代表性样本校准。

```python
import torch
from aimet_torch import rx_quant as rx

torch.manual_seed(7)
model = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval()
samples = [torch.randn(1, 4) for _ in range(8)]
sim = rx.QuantizationSimModel(model, samples[0], base_config_file="base_config.json")
sim.model.eval()
report = rx.compute_encodings(sim, samples)
print(report["calibration"], report["stages"])
sim.model.cpu().eval()
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(files["onnx"], files["encodings"])
```

`report["calibration"]["batches"]` 应为 8。最后一行打印 `model.onnx` 和 `model.json` 的路径。

## 用自己的 ONNX 接入

以下示例使用 CPU。请在工作目录中准备单输入静态模型 `model.onnx` 和预处理后的 `sample.npy`。样本形状（含 batch 维）和数据类型须与模型一致。

```python
import numpy as np
import onnx
from aimet_onnx import rx_quant as rx

model = onnx.load("model.onnx")
weights = {tensor.name for tensor in model.graph.initializer}
input_name, = [x.name for x in model.graph.input if x.name not in weights]
feed = {input_name: np.load("sample.npy")}
sim = rx.QuantizationSimModel(
    model, feed, base_config_file="base_config.json", providers=["CPUExecutionProvider"],
)
report = rx.compute_encodings(sim, [feed])
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(files["onnx"], files["encodings"])
```

多输入模型要把 `input_name, = ...` 和 `feed = ...` 换成包含**所有外部输入**的字典，例如 `feed = {"left": left_array, "right": right_array}`。多个批次就传入字典列表。

含原生 GRU/LSTM 时，CPU provider 需要 CPU 版算子。使用 CUDA 版应用包时，改用 `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]` 并确保 GPU 可用。CUDA 循环层不会自动退回 CPU。

## 两端的输入要求

| 项目 | PyTorch | ONNX |
| --- | --- | --- |
| `model` | 评估模式的 `torch.nn.Module` | 静态 `onnx.ModelProto` |
| `dummy_input` 和每批校准输入 | Tensor 或按位置传参的 Tensor 元组，不带标签 | 输入名到 NumPy 数组的字典 |
| 评估对象 | `sim.model` | `sim.session` |
| 导出前 | `sim.model.cpu().eval()` | 无需切换设备 |

## 创建 QuantSim

```python
sim = rx.QuantizationSimModel(
    model, dummy_input,
    base_config_file="base_config.json",
    node_override_config_file="node_override_config.json",  # 没有例外时省略
)
```

| 参数 | 要求 |
| --- | --- |
| `base_config_file` | **必填**。指向已有 JSON1 的字符串或 Path，省略或传 `None` 会报错。旧名 `config_file` 仅用于兼容，不能同时指定两个名称 |
| `node_override_config_file` | 可选。传入 JSON2 路径或字典，省略或传 `None` 时不应用节点例外 |

相对路径从当前工作目录解析。两个前端都按合并后的规则校验端口和 bias，再创建对应的量化网格。创建 PyTorch 模拟器前，如需量化 GRU/LSTM 内部计算，先[替换循环层](../guides/recurrent.md#使用与配置)。

## 按节点覆盖（可选）

已有模拟器、需要在校准前动态应用 JSON2 时，仍可调用 `rx.apply_node_override_config(sim, node_override_config_file, verbose=True)`。它直接更新原来的 `sim` 并返回统计字典。构造时已传入同一份 JSON2 就无需重复调用。

```python
stats = rx.apply_node_override_config(sim, node_override_config_file="nodes.json")
print(stats)  # PyTorch 看 name_matched_count，ONNX 看 name_matched
```

分步调用要求基础配置本身能通过创建时的校验。如果节点规则会改变输入、权重或 bias 的启停条件，请优先在构造时传入。实际位宽见[节点配置和字段来源](configuration.md#在模型中核对)。

## 校准并检查结果

`rx.compute_encodings(sim, calibration_data, *, on_stage_end=None, **options)` 只遍历一次 `calibration_data`。数据不能为空，所有批次合起来须覆盖全部已启用的量化点。

| 报告字段 | 查看内容 |
| --- | --- |
| `calibration` | 批次数 `batches` 和按首维估算的样本数 `samples`。无法推断时样本数为 `None` |
| `effective_config` | 生效的校准、Power-of-2 和 bias 策略 |
| `stages` | 执行顺序、状态和跳过原因 |
| `po2`、`bias_align` | 转换及对齐结果，跳过时为 `None` |

用 `enable_po2`、`po2_method`、`po2_tolerance` 控制 Power-of-2（Po2）转换，用 `align_bias_scale`、`bias_bitwidth` 控制 bias 对齐。两步都启用时，先转换，再按最终网格对齐。需要比较精度时，传入 `on_stage_end=callback`，在 `callback(stage, sim)` 中用独立验证集只读评估 `ptq` 和可选的 `po2` 阶段。

**校准参数不能绕过创建时的配置检查。** 例如，关闭输入或权重量化、保留整数 bias 时，先在 JSON1 中设 `defaults.bias_alignment.enabled=false`。否则创建模拟器或应用 JSON2 就可能报错，等校准时再传 `align_bias_scale=False` 已经太晚。

本轮校准开始后，如果校准、转换或评估回调中断，请排除错误并重新完整运行 `compute_encodings`。若数据来自一次性迭代器，请重新创建迭代器。校准未完成时不能直接导出。

## 导出

```text
PyTorch  rx.export_onnx_json(sim, output_dir, filename_prefix, *, dummy_input_shape=None, opset=18)
ONNX     rx.export_onnx_json(sim, output_dir, filename_prefix)
```

导出编译器制品时，普通激活须按张量量化。PyTorch 默认复用 `dummy_input` 的形状，包括批量大小。如果部署时用不同的静态形状，请显式指定 `dummy_input_shape`。

两端都返回字典。`files["onnx"]` 和 `files["encodings"]` 是 `pathlib.Path`，请按这两个路径取同次导出的模型和编译器 JSON。若模型引用外置权重，交付时保留相对路径和数据文件。ONNX 还返回 `coverage`、`onnx_shapes` 和 `quantization_rules`。

注意同名[底层接口](export.md#导出入口)的差异。`aimet_torch.rx_export.export_onnx_json` 返回两个字符串组成的元组，`aimet_onnx.rx_ptq.export_onnx_json` 需要额外传入原模型。

## 延伸阅读

[ONNX 重载与验证](../guides/onnx.md#输出) · [PyTorch 训练恢复](export.md#权重和编码恢复)
