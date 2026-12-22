# 量化已有 ONNX 模型

用 `aimet_onnx.rx_quant` 做训练后量化（PTQ），只需静态 ONNX 模型、预处理好的校准样本和你选定的量化策略。下面的代码按顺序组成一个 Python 脚本，无需调用示例脚本。要做 QAT，请使用 [PyTorch 流程](pytorch.md)。

[准备样本](#量化自己的-onnx-模型) · [配置 JSON](#2-选择量化配置) · [创建模拟器](#3-评估浮点模型并创建-quantsim) · [校准](#4-校准并评估量化误差) · [导出与重载](#输出)

## 运行前提

按[安装指南](../getting-started.md#加载并启动镜像)进入匹配的 CPU 或 CUDA 容器。下面在可写目录 `/workspace` 中运行。模型和数据可只读挂载。示例使用 CPU，CUDA 用户须在下文统一修改 `providers`。

如果图中有 GRU 或 LSTM，算子 wheel 必须与设备匹配。这两类节点都要求 float32 和常量权重。GRU 还要求常量 bias 和 `linear_before_reset=1`。完整约束见[原生适配](#gru--lstm-原生适配)。

## 量化自己的 ONNX 模型

### 1. 准备模型和样本

将路径换成自己的模型和数据目录。`calib/` 用于校准，`val/` 用于独立评估。请按部署时的方式完成裁剪、归一化或音频特征提取。每份样本包含一次前向所需的所有外部输入，名称、数据类型和静态形状（含 batch 维）必须与模型一致。

| 模型输入 | 保存方式 |
| --- | --- |
| 一个输入 | 每份样本一个 `.npy`，文件名不限 |
| 多个输入 | 每份样本一个 `.npz`，键与外部输入名一一对应。例如 `np.savez("00000.npz", left=x, right=y)` |
| 兼容旧的 IMU、音频文件对 | 输入名为 `input` 和 `audio_data` 时，可配对 `00000_input_fp32.npy` 和 `00000_audio_data_fp32.npy` |

多文件配对只识别特定的 `input`、`imu`、`audio` 命名模式。`left` 和 `right` 等自定义输入名即使共用前缀也可能无法配对，请使用 NPZ。

单文件样本按文件名排序，配对的 NPY 按样本前缀排序。**目录里只要有 NPZ 文件，加载器就只读取 NPZ。**

```python
from pathlib import Path

import numpy as np
from aimet_onnx import rx_quant as rx
from aimet_onnx.rx_ptq import (
    evaluate_onnx_dataset, load_onnx_ptq_artifacts,
    load_onnx_ptq_inputs, load_onnx_validation_inputs,
)

model_path = Path("/models/model.onnx")
calib_dir = Path("/datasets/my_model/calib")
val_dir = Path("/datasets/my_model/val")
providers = ["CPUExecutionProvider"]
# CUDA 版改为 ["CUDAExecutionProvider", "CPUExecutionProvider"]

model, input_shapes, feeds = load_onnx_ptq_inputs(model_path, calib_dir)
val_feeds, labels = load_onnx_validation_inputs(model, val_dir)
print(input_shapes, len(feeds), len(val_feeds))
```

`feeds` 和 `val_feeds` 都是非空列表，每一项都是 `{输入名: NumPy 数组}`。已有自己的数据加载器时，可以直接按这个结构组织数据。没有独立验证集时，可用 `val_feeds, labels = feeds, None` 替换验证数据加载行。这样只能检查这批样本上的差异。

<details>
<summary>样本类型转换、分类标签和 Top-1 计算</summary>

请直接按模型声明的 dtype 准备数据，以免转换时损失精度或溢出。加载器会核对样本形状，检查数值是否有限。需要转换类型时，只允许 NumPy 的 `same_kind` 转换，整数输入还要检查取值范围。字符串、对象和非有限值都不能用来校准。

对分类模型，如果要计算 Top-1，请在验证目录的上一级提供 `manifest.json`。用 `val_files` 列出文件名，用 `val_labels` 按相同顺序列出标签。清单按文件名配对，每个文件对应一个标签，因此只适用于 batch 为 1 的单输入 NPY 或每份样本一个 NPZ，不适用于多输入配对的 NPY 文件。

评估函数只用 `output[0]` 计算 Top-1，要求它的形状为 `[batch, classes]`。函数不会在后续输出中查找分类结果。没有标签时可以比较数值，但不会计算分类精度。正式评估精度时，请使用独立于校准数据的验证集，并选择适合模型的任务指标。

</details>

### 2. 选择量化配置

**JSON1 定义基础规则，JSON2 只写节点例外。** 在工作目录准备 `config/base_config.json`。例如，下面选择 8 位激活和权重，使用最小最大值校准，保留 affine 网格并对齐 bias。请按后端要求选择是否开启 Po2。

```json
{
  "defaults": {
    "activations": {"input_bitwidth": 8, "output_bitwidth": 8},
    "params": {"weight": {"bitwidth": 8}},
    "calibration": {"method": "min_max"},
    "power_of_2": {"enabled": false},
    "bias_alignment": {"enabled": true, "bitwidth": 32}
  }
}
```

若某个节点需要更高精度，再准备 `config/node_override_config.json`。假设模型中有一个已开启输出量化的节点 `classifier`，要把它的输出改为 16 位，可以这样写。

```json
{
  "layer_name_config": {
    "classifier": {"output_bitwidth": 16}
  }
}
```

用实际节点名替换 `classifier`。只改位宽不会重新开启已关闭的量化点。普通激活导出时必须按张量量化，权重可以按通道量化。

```python
base_config = Path("config/base_config.json")
node_config = Path("config/node_override_config.json")  # 不需要节点例外时改成 None
```

如果输入或权重量化已关闭，而 bias 仍要独立做整数量化，创建模拟器前就要把 `defaults.bias_alignment.enabled` 设为 `false`。字段与优先级见[量化 JSON 配置](../reference/quant_config.md)。

### 3. 评估浮点模型并创建 QuantSim

保留浮点模型的输出，让后面的各阶段都与同一批数据、同一份基准比较。创建模拟器时，同时传入 JSON1 和可选的 JSON2。这样工具会先合并规则，再检查 bias 对齐条件。

```python
fp_outputs, fp_metrics = evaluate_onnx_dataset(
    model_path, val_feeds, labels=labels, providers=providers,
)
print("FP32", fp_metrics)

sim = rx.QuantizationSimModel(
    model, feeds[0],
    base_config_file=base_config,
    node_override_config_file=node_config,
    providers=providers,
)
```

如果只使用 JSON1，可省略 `node_override_config_file` 或传入 `None`。**省略 JSON2 不会读取随包的 KWS 节点配置。** 若已在构造器中指定，不要重复调用 `apply_node_override_config`。

### 4. 校准并评估量化误差

`rx.compute_encodings` 校准所有已启用的量化点，并按配置执行 Po2 转换和 bias 对齐。工具会在校准前显示配置来源和全局策略。先核对文件路径与节点匹配数，特别留意未匹配的规则。

```python
def evaluate_stage(stage, current):
    _, metrics = evaluate_onnx_dataset(
        current, val_feeds, reference=fp_outputs,
        labels=labels, providers=providers,
    )
    print(stage, metrics)

report = rx.compute_encodings(sim, feeds, on_stage_end=evaluate_stage)
print(report["effective_config"], report["stages"])
```

回调会评估 `ptq`，开启 Po2 时还会评估 `po2`。`comparison` 记录各输出相对于浮点基准的误差。有分类标签时再检查 `top1_accuracy`。要确认某个节点是否真的使用了 16 位，请在本次运行的 `quantization_report.json` 中查看 `operators` 下对应节点的 `outputs` 和 `sources`。

## 输出

### 5. 导出并重载

先保留最终量化模型的输出，再导出并从磁盘重载。这里比较的是**重载前后的量化输出**。第 4 步比较的是量化模型和浮点模型，两次比较回答的问题不同。

```python
expected, _ = evaluate_onnx_dataset(sim, val_feeds, providers=providers)
artifacts = rx.export_onnx_json(
    sim, output_dir="output/my_model", filename_prefix="my_model",
)
print(artifacts["onnx"], artifacts["encodings"])

restored = load_onnx_ptq_artifacts(artifacts, val_feeds[0], providers=providers)
actual, metrics = evaluate_onnx_dataset(
    restored, val_feeds, reference=expected, labels=labels, providers=providers,
)
for batch, reference in zip(actual, expected):
    for output, target in zip(batch, reference):
        np.testing.assert_allclose(output, target, atol=1e-5, rtol=1e-4)
print("重载验证通过", metrics)
```

**交付时使用同次导出的 `my_model.onnx` 和 `my_model.json`。** 如果 ONNX 引用外置权重，还须保留所有引用文件及相对位置。请以返回路径为准，默认运行目录带时间戳。`.encodings` 和 `.aimet.encodings` 是旧文件，标准部署和重载不需要它们。

上面的容差是示例值，请根据模型的输出尺度确定验收标准。通过重载检查后，仍须在独立验证集上核对任务精度，并在目标后端验证。手动调用 `rx.export_onnx_json` 只完成导出，不会自动执行上面的输出断言。

<details>
<summary>另起进程重载时需要哪些文件和参数</summary>

重新导入第 1 步的函数，准备匹配的 `providers` 和一份真实输入字典 `feed`。用上面打印出的路径替换下面的两个文件名。

```python
artifacts = {"onnx": "my_model.onnx", "encodings": "my_model.json"}
restored = load_onnx_ptq_artifacts(artifacts, feed, providers=providers)
print([value.shape for value in restored.session.run(None, feed)])
```

加载器从 JSON 恢复量化网格，从 ONNX 读取模拟器状态，再核对图中的映射关系和恢复后的网格。校准方法和百分位分别按以下优先级确定。显式 API 参数优先，其次是 ONNX 中保存的生效值，仍缺少的字段依次从 JSON1 和 API 默认值补齐。

旧版 ONNX 缺少元数据时，加载器会用配套的 schema 4 编译器 JSON 重建能确定的网格。只有缺少内嵌规则时，才用 `base_config_file` 提供 JSON1。如果根据旧图和 JSON 仍无法确定端口归属或 BF16/FP16 的评估舍入方式，必须用支持内嵌状态的版本重新导出，才能精确恢复。

形状算子继承的编码可以省略，前提是能从恢复后的网格推导出来。文件中显式保存的编码仍须与恢复结果一致。两个前端的导出差异见[形状算子的继承编码](../reference/export.md#形状算子的继承编码)。

</details>

### 可选：用一个函数执行 PTQ

只需从目录加载样本、校准、导出和验证时，可以用 `run_onnx_ptq` **替代**上面的分步流程。下例沿用第 1、2 步的路径、配置和设备设置。

```python
import json
from aimet_onnx.rx_ptq import run_onnx_ptq

files = run_onnx_ptq(
    model_path=model_path, calibration_dir=calib_dir, validation_dir=val_dir,
    base_config_file=base_config, node_override_config_file=node_config,
    output_dir="output/my_model", filename_prefix="my_model",
    providers=providers,
)
metadata = json.loads(Path(files["metadata"]).read_text(encoding="utf-8"))
print(metadata["restored_quantized_vs_pre_export"])
```

`run_onnx_ptq` 会比较重载前后的量化输出，并额外写入 `.meta.json`。省略 `validation_dir` 时，库直接用校准样本评估，不会自动查找同级 `val/`。已有制品和参考输出时可单独调用 `verify_onnx_ptq_artifacts`。

要获取每个样本的结果，可以传入回调 `on_evaluation(stage, batches)`。每个实际执行的阶段（`fp32`、`ptq`、`po2`）完成评估后，库会调用一次回调。`batches` 按输入顺序列出历次前向结果。每次的结果是一个 NumPy 数组列表，顺序与 ONNX 输出一致。回调可以保存这些数组，但不应修改它们。回调抛出的异常会传给调用方。

## 默认配置与校准行为

新建 ONNX 量化任务时，`rx.QuantizationSimModel`、`create_onnx_ptq_sim` 和 `run_onnx_ptq` 都要求显式指定 `base_config_file`。未在 JSON1 中设置的字段才用库默认值，例如省略校准方法时使用 99.99 百分位。上例选择 `min_max`。校准、转换或回调中断后，请重新完整校准再导出。

<details>
<summary>显式选择随包模板时会用到哪些规则</summary>

以下设置来自 [base_config.json](../../examples/config/base_config.json)。只有明确选择这份文件才会应用它们。另选的 [node_override_config.json](../../examples/config/node_override_config.json) 使用 KWS 的节点名，接入自己的模型时要改成实际名称。

| 配置 | 这份 JSON1 的设置 |
| --- | --- |
| 校准 | `min_max` 使用观测范围。改成 `percentile` 后才读取 `percentile_value`，缺省为 99.99 |
| 普通算子 | TE 组开启，VE 组关闭。类型和节点规则可逐项覆盖。`Sigmoid` 设有 `output_signed=false`，启用输出量化时使用无符号整数。该设置本身不会开启量化 |
| 整数网格 | 启用的激活默认对称 INT8、逐张量，权重默认对称 INT8、逐通道，Gemm 也按通道量化。没有 Conv+Relu supergroup |
| Po2 | `defaults.power_of_2.enabled=true`，用 `cover_range` 和 2% 容差将 scale 转为 2 的幂，也可选 `round` 就近取整 |
| bias | 启用的 bias 先按独立网格校准。默认再用最终输入和权重的 scale 计算 `Sb = Sx * Sw`，对齐位宽由 `defaults.bias_alignment.bitwidth` 指定，默认为 INT32 |

</details>

- **保留普通 affine 网格**，给 `compute_encodings()` 或 `run_onnx_ptq()` 传入 `enable_po2=False`。导出与重载都支持 affine。已有 ONNX 元数据不会覆盖本次指定的校准方案。
- **保留独立 bias 网格**，在 JSON1 设 `defaults.bias_alignment.enabled=false`，或在创建模拟器的 `create_onnx_ptq_sim()`、`run_onnx_ptq()` 中传入 `align_bias_scale=False`。关闭输入或权重量化但保留整数 bias 时，创建阶段就会检查对齐条件。原生层的两路 Linear 在算子内部处理，见 [Bias 编码](../explanation/quantization.md#bias-编码差异)。

### 核对节点与端口设置

| 现象 | 查看或调整 |
| --- | --- |
| 位宽改了，节点仍关闭 | 用 `is_input_quantized`、`is_output_quantized` 或参数角色的 `is_quantized` 显式开启。节点禁用优先于模型 I/O 默认规则，`force_model_io_quantizers()` 也不会重新开启 |
| 负数被截成零 | `*_signed=false` 选择 UINT。它与 `*_symmetric` 独立，无符号对称量化不会自动切回 INT |
| 多个分支的设置不同 | 共享图输入时各分支可以独立量化。如果实际共用同一量化器且配置冲突，修改前会报错。共享权重也受此限制 |
| InstanceNorm 类型不匹配 | 按节点自身输入的空间维数选择 1d/2d/3d。图内可能插入 Unsqueeze。秩未知且别名规则不一致时会报错 |
| MatMul 输入需要不同位宽 | 上游计算输出可保留 INT16，MatMul 数据输入用独立的 INT8 网格。两个动态输入可写 `"input_bitwidth": [8, 8]`，`[8, null]` 表示第二个继承 JSON1。[静态权重](../reference/quant_config.md#静态-matmul-的角色配置)写入 `param_encodings` |
| 端口没有自己的编码 | Transpose、Reshape 等搬运数据的算子可能沿用上游网格。Gather 的 indices、Reshape 的 shape、TopK/MaxPool 索引、Dropout mask、Pad 控制参数以及整数、布尔输入输出不继承浮点数据网格 |

导出时检查真实 dtype、量化器覆盖率和编码归属。向非浮点端口写入编码或给索引端口追加编码会导致导出或恢复失败。schema 4 的 `excluded_layers` 记录排除的节点，ONNX 记录端口禁用状态。重载时用这些记录和共享关系核对网格。数学常量、原生层、Linear 生成的视图和 Conv→BN 内部端口另有[图处理规则](../explanation/onnx.md)。

## 复用 KWS ONNX

如需参考完整实现，[quick_start_onnx_ptq.py](../../examples/quick_start_onnx_ptq.py) 演示了数据准备、配置、回调、导出和重载。脚本必须传入 `--base-config`，只在需要时传 `--node-override-config`。使用 KWS 的 `--ptq-only` 导出时，须用 `--model` 指定 `att_mh_rnn_kws_ptq.onnx`。脚本的运行命令和数据约定见[示例说明](../../examples/README.md#onnx-ptq量化已有模型)。

## GRU / LSTM 原生适配

`create_onnx_ptq_sim` 自动识别标准 GRU 和 LSTM，分别调用 `quant_gru` / `quant_lstm`
算子包中的 ONNX 适配器，同一模型可同时包含两种循环层。门内统计、量化前向、Po2、
编码打包和恢复均由对应的原生算子负责；普通层继续使用 ONNX QuantSim。
循环层后的普通计算层保留自己的输入网格，用于混合精度和 bias 对齐。
这些输入在 Gather/Reshape 等操作之后采样，不在整个循环层输出上追加通用 QDQ；
普通计算分支后的 Concat 单独共享输入网格，保留各分支的输出网格。
仿真会在运行时创建独立的输入量化点。编译器 JSON 将其编码映射到原节点输入端口，
clean ONNX 通过元数据保存恢复这些量化点所需的归属。

GRU 需要安装包含 `quant_gru_onnx` 和 `quant_gru_onnx_runtime` 的 QuantGRU wheel。LSTM 需要安装包含 `quant_lstm_onnx` 和 `quant_lstm_onnx_runtime` 的 QuantLSTM wheel。

算子包必须与设备匹配。CPU PTQ 使用 CPU wheel，CUDA PTQ 使用 CUDA wheel。CUDA 绑定不会回退到 CPU。如果安装的算子包与设备不匹配，单独切换 `--device` 或 provider 无法解决问题。

如果注册桥接扩展时出现 `Unsupported ONNX Runtime API version`，当前运行时不支持编译扩展所用头文件的 API 版本。请使用与应用包匹配的 runtime，避免混用不同变体的 wheel。自行编译扩展时，使用目标运行时对应的头文件重新构建。

桥接节点用于仿真。导出的 ONNX 保存标准 GRU/LSTM、权重和张量名称。编译器 JSON
包含 `is_GRU`、`is_LSTM`、门内和方向编码及原生参数编码。重载时从该 JSON
恢复原生状态，缺少必要的门内、参数或方向编码会报错。

两种适配器都支持 CPU 和 CUDA 上的 float32 计算。权重须为常量。可以使用单向前向或双向、layout 0 或 1，初始状态可选。

GRU 要求 W、R、B 都为常量，`linear_before_reset=1`，并使用默认的 Sigmoid/Tanh 激活。GRU 不能省略 bias。LSTM 要求 W 和 R 为常量，B 可以省略，提供时也须为常量。LSTM 使用默认的 Sigmoid/Tanh/Tanh 激活，`initial_h` 和 `initial_c` 可以分别省略，细胞状态使用独立网格。

如果模型显式传入 `sequence_lens`，使用自定义激活或其参数、clip、反向单向计算、可覆盖或共享的权重，工具会在校准前报错。LSTM 还不支持 peephole 和耦合输入遗忘门（`input_forget=1`）。

桥接层通过主机缓冲区与原生算子交换数据，因此使用 CUDA 时会产生额外的数据拷贝。

## AdaRound：可选 PTQ 优化

AdaRound 利用无标签校准样本，为每个权重选择向上还是向下取整，使量化层的输出尽量接近浮点层。Torch 和 ONNX 各有独立接口。两个 quick-start 示例和 `run_onnx_ptq()` 都不会调用 AdaRound，也没有对应的命令行开关。需要这项优化时，请在自己的流程中调用下表中的接口。

| 模型路径 | 接口与输入 | 结果 |
| --- | --- | --- |
| Torch | `aimet_torch.adaround.Adaround.apply_adaround(...)`；接收 `nn.Module`、`dummy_input`、包含校准 DataLoader 的 `AdaroundParameters` 及输出路径等参数 | 返回更新权重后的模型，另存权重量化编码，供后续 QuantSim 加载 |
| ONNX | `aimet_onnx.apply_adaround(sim, inputs, ...)`；接收 ONNX QuantSim 和 `{输入名: NumPy 数组}` 样本集合 | 原地更新 sim 中的权重并冻结对应编码，重建推理 session |

只有 ONNX 模型时也可使用 ONNX 接口；内部优化使用 PyTorch，不要求提供原始
Torch 模型。Torch 版本支持 `Conv2d`、`ConvTranspose2d`、`Linear`；ONNX 版本
支持带常量权重的二维 `Conv` / `ConvTranspose`、`Gemm` 和 `MatMul`。两者均不
优化原生 GRU/LSTM 内部权重，因此 KWS 中的循环层误差不能由该模块直接解决。

接入时须保持权重、量化网格和导出产物一致：

- **按最终权重网格优化。** 位宽、通道粒度、scale 和 offset 要与部署配置一致。
  Torch 接口的 `default_param_bw` 默认为 4，使用当前 W8 或混合位宽配置时须显式
  对齐。需要 Po2 时，应在最终 Po2 权重网格上做 AdaRound；优化后再改变权重
  scale，原有取整选择可能失效。Torch 顶层接口自行创建 QuantSim 并计算权重编码，
  不能假定它会自动沿用外部 sim 的 Po2 网格。
- **保存更新后的权重。** 后续激活校准、bias 对齐和评估应使用优化后的模型，并
  保留对应权重编码。当前 RX ONNX 导出从创建 sim 时保存的模型副本生成 clean
  ONNX，不会自动同步 AdaRound 修改的权重；自定义接入需先适配权重回写与导出，
  再用同一输入核对导出、重载后的量化输出，不能直接沿用当前导出步骤。
- **单独验证精度收益。** 可先在普通卷积、全连接权重量化误差明显的 PTQ-only
  模型上做对照。当前 ONNX 接口默认每层优化 10,000 次；Torch 默认在最低参数量化位宽
  不低于 8 时为 10,000 次，低于 8 时为 15,000 次，会增加离线处理时间。
  使用相同校准集、独立验证集和最终部署网格比较任务精度与耗时。
  KWS 完整流程中的 QAT 会继续更新权重，AdaRound 作为初始化是否有益也需实测，
  不保证两者叠加后精度更高。

## 校准与数值实现

选择 Percentile 时，Torch 和 ONNX 共用 `aimet_common.percentile` 的 2048 桶动态直方图、样本计数和百分位取点。后续批次超出范围时扩容并合并历史统计，百分位设为 100 时保留完整观测范围。

校准时，ONNX 适配器用临时 session 采集中间张量，再把公共模块算出的网格写回原生量化器。公共模块用 Torch 张量做统计和范围计算，计算设备与 CPU/CUDA provider 一致，避免跨设备标量运算造成末位差异。观测值经过主机缓冲区传输，会增加校准时的传输和内存开销。工具每处理完一批就释放这批观测值，无需保存全部样本。

可用 `session.run` 配合迭代器、回调或校准上下文执行校准。校准期间暂不支持 IO binding、OrtValue 和异步执行。原生 GRU/LSTM 分别调用 QuantGRU 和 QuantLSTM 自身的校准接口。推理和导出仍用原 session 和原图。

CPU 和 CUDA 的原生 QDQ 都在以零为中心的整数网格上计算。nearest 采用 ties-to-even，即遇到正好在两个整数中间的值时取偶数。INT32 不会先用 float32 平移 2^31，避免丢失较小的整数码。从旧版源码升级时，须同步重建实现这套运算的原生库。匹配的应用包已包含该库。

原生 QDQ 和 Torch 显式量化都先按计算精度对 `value / scale` 舍入，再按上述规则取整。旧版先对 `1 / scale` 舍入再乘，因此在非 Po2 网格的半格附近，结果可能相差一个码。两版的 scale、offset/zero_point 和保存格式相同。

公共 Percentile 模块按目标整数范围执行一次最小范围保护。CUDA provider 默认设置 `use_tf32=0`，让校准、评估和恢复都使用完整的 FP32 矩阵计算。显式传入的 provider 选项优先。
