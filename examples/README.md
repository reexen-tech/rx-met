# 运行示例

[无需数据的第一次运行](../docs/getting-started.md#运行最小示例) · [Python API](../docs/reference/api.md) · [如何配置 JSON](../docs/reference/configuration.md) · [用户文档](../docs/README.md)

两份代码示例展示准备模型、校准、可选 QAT、导出和重新加载，并评估量化前后的任务精度。

- 为 PyTorch 模型编写量化代码时，可从 [quick_start_kws.py](quick_start_kws.py) 看如何把量化接入训练循环。
- 已有静态 ONNX 时，可从 [quick_start_onnx_ptq.py](quick_start_onnx_ptq.py) 看如何用校准数据做 PTQ。

这两份示例在模型外完成数据前处理，导出的 ONNX 接收前处理后的特征。接入自己的模型时，校准与实际推理应使用相同的前处理，输入形状和 dtype 须与模型匹配。

## 选择配置文件

按[安装指南](../docs/getting-started.md#运行完整示例)将整个 `examples/` 目录复制到容器的 `/workspace`。以下命令都从 `/workspace` 执行。

- **必填 `--base-config`**。用随包的[基础配置（JSON1）](config/base_config.json)试跑，或指定自己的文件。JSON1 设置校准方法、Po2 转换、bias 对齐和算子量化规则。
- **可选 `--node-override-config`**。只需基础规则时省略此项。要调整个别节点的位宽或量化开关，可参考[节点例外（JSON2）](config/node_override_config.json)，按准备后的 PyTorch 模块名或 ONNX 节点名填写。

## 两端共用的量化步骤

两个示例都先创建 QuantSim，再校准和导出。两端都要在构造时传入 `base_config_file`，节点例外用可选参数 `node_override_config_file`。下面用已经准备好的 PyTorch 模型和输入演示如何加载随包配置。

```python
from aimet_torch.rx_quant import (
    QuantizationSimModel, compute_encodings, export_onnx_json,
)

sim = QuantizationSimModel(
    model, dummy_input,
    base_config_file="examples/config/base_config.json",
    node_override_config_file="examples/config/node_override_config.json",  # 可选
)
sim.model.eval()
report = compute_encodings(sim, calibration_data)
sim.model.cpu().eval()
artifacts = export_onnx_json(sim, output_dir="output", filename_prefix="model")
```

库会自动输出量化步骤、每步耗时、校准样本数、转换结果和导出路径。无需额外初始化日志或编写计时器。调用重载接口时，库也会记录恢复结果。示例保留模型与数据准备、任务精度和训练 Loss，详见[运行记录](../docs/reference/runtime.md#步骤与耗时)。

Torch 使用评估模式，校准样本为张量或按位置传参的元组，导出前将模型切到 CPU。ONNX 使用输入名到 NumPy 数组的字典。需要比较中间精度时，给 `compute_encodings` 传入回调 `on_stage_end(stage, sim)`，用独立验证集只读评估各阶段。

## KWS：GRU / LSTM

从 [quick_start_kws.py](quick_start_kws.py) 的 `_run_kws()` 开始读。示例量化的是 `AttMHRNN` 分类网络。`SpeechFeatures` 和 `FeatureLoader` 将波形转换为 MFCC，供 QuantSim 的 `dummy_input`、校准前向和 ONNX 导出使用。接入自己的项目时，替换模型、浮点权重、数据加载和验证指标。

数据集、MFCC 和输入文件加载位于 [common/kws_data.py](common/kws_data.py)。模型、图准备和检查点读写位于 [common/kws_model.py](common/kws_model.py)。量化和训练步骤位于示例入口。

| 代码位置 | 在自己的量化脚本中如何使用 |
| --- | --- |
| `prepare_model()` 和 `QuantizationSimModel` | 按网络结构设置 FX 排除项，准备模型后用样例输入创建 QuantSim。 |
| 注意力分支 | 校准前调用 KWS 专用的 `configure_attention_quantizers(sim.model)` 共享网格。如有 JSON2，先应用节点例外。 |
| 校准和 PTQ 评估 | 调用 `compute_encodings(sim, calibration_data)` 校准所有启用的量化器。用回调评估 PTQ 和可选 Po2 阶段。 |
| QAT 微调 | 需要 QAT 时，参考 `freeze_quantizer_parameters` 和 `qat_finetune()`，使用项目自己的训练数据、损失函数和优化器微调 `sim.model`。 |
| 导出和恢复 | 用 `export_onnx_json` 导出浮点 ONNX 与配套编码。另存主权重，按相同配置重建 QuantSim，加载权重和编码后继续推理。 |

**试跑 GRU 示例。** 将 [Speech Commands v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) 解压到宿主机挂载的数据目录。在 CUDA 容器中运行以下命令，使用随包的基础配置和节点例外。

```bash
python3 examples/quick_start_kws.py \
  --base-config examples/config/base_config.json \
  --node-override-config examples/config/node_override_config.json \
  --rnn-type gru \
  --data-dir /datasets/speech_commands_v0.02
```

试跑 LSTM 时，将 `gru` 改为 `lstm`。只用基础配置时，删去 `--node-override-config` 所在行即可。脚本重载时会复用本次选择的配置。

GRU 示例默认浮点训练和 QAT 各 1 个 epoch，结果在 `output/quick_start_kws/gru/<execution-id>/`。其中 `exports/att_mh_rnn_kws.onnx` 与 `exports/att_mh_rnn_kws.json` 配套使用。

### 从浮点检查点运行 PTQ

只做校准和 PTQ 时，可阅读同一脚本的 `_run_kws_ptq()`：它先加载浮点权重，再校准、评估、导出，最后重新加载模型。用本示例的浮点检查点试跑时，在上面的命令中加上 `--ptq-only --fp-checkpoint /models/model_fp_kws.pth`，模型类型与检查点保持一致。CPU 包支持这一模式，运行时另加 `--device cpu`。

### MFCC 前处理与 Log 量化边界

当前 KWS 示例在分类网络外以浮点计算 MFCC；QuantSim 校准和导出的 ONNX 接收
`[1,49,20]` 特征，不包含 MFCC 中的 Clamp/Log。将 MFCC 移入量化图后，可按实际出现的
ONNX 类型添加所需规则。恢复或部署时仍需使用检查点保存的前处理参数。

若将 MFCC 放回量化图，Log 前的低位宽 QDQ 可能把 epsilon 和弱信号舍入为零；
Log 输出量化又可能将负无穷截为有限值，因此最终输出有限不能证明内部定义域和
小信号保真正确。外置浮点前处理不证明整数 MFCC 满足这一约束，量化前处理需要
单独验证其数值行为和任务精度。

## ONNX PTQ：量化已有模型

从 [quick_start_onnx_ptq.py](quick_start_onnx_ptq.py) 的 `_run_onnx_ptq()` 开始读。它以已有的静态 ONNX 为输入，逐步调用 `aimet_onnx.rx_quant` 中的接口。示例沿用语音模型只是为了提供具体的输入、输出和精度指标，模型可以来自其他项目。

1. **准备输入。** 示例用 `load_onnx_ptq_inputs` 读取模型和已完成前处理的样本。写自己的数据加载器时，每次前向将处理后的数组组织成 `{输入名: NumPy 数组}` 字典，各输入的形状（含 batch 维）和 dtype 与 ONNX 一致。验证数据和评估指标按自己的任务准备。
2. **创建 QuantSim。** 将基础配置与可选的节点例外一起传给构造函数。这样可在创建时按合并后的规则检查 bias 对齐条件。

   ```python
   from aimet_onnx.rx_quant import QuantizationSimModel

   sim = QuantizationSimModel(
       original_model, feeds[0],
       base_config_file=args.base_config,
       node_override_config_file=args.node_overrides,
       providers=choose_providers(args.device),
   )
   ```

3. **校准。** 用 `compute_encodings(sim, feeds)` 为启用的量化器生成编码，包括 bias。在 JSON1 中用 `defaults.power_of_2.enabled` 和 `defaults.bias_alignment.enabled` 分别控制 Po2 转换和 bias 对齐。两个开关都关闭时保留校准网格。
4. **导出和加载。** 用 `export_onnx_json` 导出 ONNX 和编译器量化参数，再用 `load_onnx_ptq_artifacts` 加载同次导出的模型和编码。示例在有分类验证标签时计算 Top-1。换成其他任务时，可用 `evaluate_onnx_dataset` 返回的输出计算自己的指标。

已有静态 ONNX 和预处理好的校准样本目录时，也可从 `aimet_onnx.rx_ptq` 调用 `run_onnx_ptq()`。该接口默认使用 CPU provider 并执行 bias 对齐。目标后端使用独立 bias 网格时，传入 `align_bias_scale=False`。示例的 `choose_providers()` 展示了如何选择 CUDA provider。

输入模型中 Gemm 的非单位 `alpha` / `beta` 由库在校准前自动处理，支持独占的
FP32 常量权重和偏置；共享参数的这类用法暂时报错，详见
[全连接量化边界](../docs/explanation/onnx.md#全连接量化边界)。已有非单位系数模型的旧编码需要重新校准。

**试跑 ONNX 示例。** 完成上面的 GRU 训练和导出后，在同一工作目录中运行以下命令，沿用 Speech Commands 挂载目录，仅应用基础配置。

```bash
python3 examples/quick_start_onnx_ptq.py \
  --base-config examples/config/base_config.json
```

脚本自动选择 `output/quick_start_kws/gru/` 下最近一次成功运行的 `exports/att_mh_rnn_kws.onnx`，并提取校准和验证用的 MFCC。传入 `--rnn-type lstm` 可改为查找 LSTM 导出。若运行的是 KWS 的 `--ptq-only` 模式，请用 `--model` 指定该次运行的 `exports/att_mh_rnn_kws_ptq.onnx`。量化结果写入 `output/quick_start_onnx_ptq/<execution-id>/exports/`，包含模型、编码和评估元数据。

使用自己的模型和预处理样本时，指定模型及校准目录：

```bash
python3 examples/quick_start_onnx_ptq.py \
  --base-config examples/config/base_config.json \
  --model /models/model.onnx \
  --calib-dir /datasets/my_model/calib
```

`--calib-dir` 接收已预处理的 NPY/NPZ 样本。脚本默认从校准目录旁的 `val/` 读取验证样本；该目录不存在时，用校准样本比较数值。使用 CPU 包时加上 `--device cpu`。量化配置见[示例配置说明](../docs/reference/configuration.md#使用随包示例)。

对采用标准 KWS 前处理、输入为 `input: float32 [1,49,20]` 的模型，可省略 `--calib-dir`，用 `--data-dir` 指定 Speech Commands v0.02，默认路径为 `/datasets/speech_commands_v0.02`。脚本从共享的 [common/kws_data.py](common/kws_data.py) 加载数据和 MFCC 前处理，生成的特征分别写入本次运行的 `mfcc_feeds/calib/` 和 `mfcc_feeds/val/`。

## 可选优化：AdaRound

AdaRound 可用校准样本优化普通卷积和全连接的权重取整。Torch、ONNX 均有接口，
但这两个示例及 `run_onnx_ptq()` 尚未接入，也没有相应命令行开关。
若计划在 PTQ-only 流程中试验，先阅读 [AdaRound 接入边界](../docs/guides/onnx.md#adaround可选-ptq-优化)：
需保持最终权重网格一致，并处理更新权重的导出；启用 Po2 时，在最终 Po2 权重网格上优化。
AdaRound 不覆盖原生 GRU/LSTM 内部权重，精度收益应通过独立验证集比较。
