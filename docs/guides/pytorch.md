# 接入自己的 PyTorch 模型

**已有浮点模型和校准数据时，先完成第 1 至 4 步。** 若 PTQ 精度达标，直接[导出](#6-导出部署图并保存主权重)并[验证恢复](#7-严格恢复并比较结果)。需要微调时，导出前加上 [CUDA QAT](#5-可选cuda-qat)。[分阶段训练](#8-分阶段量化训练)是独立示例。

请先按[安装指南](../getting-started.md)进入容器。下面以单个 Tensor 输入、输出分类 logits 的模型为例，第 0 维为 batch，部署时每次推理一个样本。请在 `my_project` 中提供模型和数据加载函数，多输入、多输出或其他任务还需修改前向调用、损失函数和评估指标。只想运行现成模型时，可直接使用 [KWS 示例](../../examples/README.md)。

## 1. 准备模型、权重与数据

示例假定项目提供下列函数和数据。

| 对象 | 示例对它的要求 |
| --- | --- |
| `build_model()` | 每次创建相同结构的浮点模型；原生循环层初始关闭量化 |
| `make_loaders()` | 返回 `train_loader, calibration_loader, validation_loader`；仅 PTQ 时训练 loader 可为 `None` |
| loader 的每个 batch | `(inputs, labels)`；本模板中 `inputs` 是模型实际输入的 Tensor，分类标签为整数类别编号 |
| 浮点检查点 | 本模板约定字典的 `model` 字段是 `build_model()` 对应的浮点 `state_dict` |

校准数据加载器只需提供一轮非空数据。请选择有代表性的样本，使用与部署时相同的固定前处理，避免随机数据增强。随机 Tensor 只能用来检查接口和形状，不能代替正式校准数据。

验证集用于独立评估精度，加载器需要支持多次遍历。如果前处理放在模型外，请将前处理参数与主权重一起保存。

如果模型含有 GRU 或 LSTM，且要导出 rx-met 编译器所需的内部编码，请手动将 `torch.nn.GRU` 和 `torch.nn.LSTM` 分别替换为 `QuantGRU` 和 `QuantLSTM`。`prepare_model()` 不会自动替换。

AIMET 对普通循环层的包装只在算子边界对输入、输出、首尾状态和参数执行量化与反量化（QDQ）。原生算子还会逐时间步校准和量化门控、中间结果及状态，并生成内部编码。完整的替换代码和适用条件见[循环算子接入](recurrent.md#使用与配置)。

可以先把原始检查点加载到普通模型，再逐层替换并复制权重。也可以直接准备与 `build_model()` 创建的结构匹配的检查点。创建 QuantSim 前，请先核对替换前后的浮点输出。

在容器的可写工作目录运行，确保 `my_project` 可导入：

```python
from itertools import chain
from pathlib import Path

import torch
import torch.nn.functional as F
from aimet_torch import model_preparer
from aimet_torch.rx_quant import (
    QuantizationSimModel, compute_encodings, export_onnx_json,
)
from aimet_torch.utils_rx import freeze_quantizer_parameters, set_train_mode_freeze_bn
from aimet_torch.staged_quantization_utils import load_quantizer_encodings

from my_project import build_model, make_loaders

device = torch.device("cuda")  # CPU PTQ 改为 "cpu"
fp_checkpoint = Path("/models/model_fp.pth")
output_root = Path("output/my_model")
config_dir = Path("config")  # 工作目录中已核对的配置
base_config = config_dir / "base_config.json"
node_override_config = config_dir / "node_override_config.json"  # 不需要例外时设为 None

train_loader, calibration_loader, validation_loader = make_loaders()
model = build_model().to(device).eval()
checkpoint = torch.load(fp_checkpoint, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"], strict=True)
calibration_iter = iter(calibration_loader)
dummy_input = next(calibration_iter)[0].to(device)
# 校准仍使用首批完整数据，导出时使用目标批量。
deployment_input = dummy_input[:1]
```

请按项目实际路径和检查点格式调整 `checkpoint["model"]`。在工作目录的 `config/` 中准备 `base_config.json`（JSON1）。仅当个别节点需要不同的规则时，才提供 `node_override_config.json`（JSON2）。校准与恢复使用同一套配置。可从[随包模板](../reference/quant_config.md#使用随包示例)开始修改，库不会自动读取这些文件。

本模板用分类 Top-1 作为任务指标；其他任务替换此函数：

```python
@torch.no_grad()
def evaluate(module):
    module.eval()
    correct, total = 0, 0
    for inputs, labels in validation_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = module(inputs)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite validation output")
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    if total == 0:
        raise ValueError("validation loader is empty")
    return correct / total

print("FP32:", evaluate(model))
```

## 2. 准备模型并创建 QuantSim

先对浮点模型调用 `prepare_model()`。创建 QuantSim 时一起传入必填的 JSON1 和可选的 JSON2，工具会先合并规则，再检查节点与 bias 对齐条件。首次量化和恢复都调用下面的 `create_sim()`。

显式选择随包 JSON1 时，示例使用 `min_max` 校准，开启 TE、关闭 VE。整数 QuantSim 默认启用已替换的原生循环层。若使用 JSON2，请将模板里的 KWS 节点名替换为模型准备后的实际模块名。

默认还会对齐 bias。如果要关闭输入或权重量化，同时保留独立的整数 bias，请在创建模拟器前将 JSON1 中的 `defaults.bias_alignment.enabled` 设为 `false`。创建模拟器和应用节点规则时就会检查对齐条件。

```python
def create_sim(prepared_model):
    return QuantizationSimModel(
        prepared_model,
        dummy_input=dummy_input,
        base_config_file=base_config,
        node_override_config_file=node_override_config,
    )

prepared = model_preparer.prepare_model(model)
sim = create_sim(prepared)
```

选择能覆盖实际前向路径的 `dummy_input`。如果模型含有依赖输入数据的 Python 分支或自定义模块，请核对导出图是否覆盖要部署的计算。不要跳过量化器来掩盖导出错误。

应用节点规则后，检查需要量化的输入是否都有对应的量化器，尤其是多输入算子的第二路及后续输入。恢复时也要重现所有自定义开关和输入量化策略，请将这些操作集中在 `create_sim()` 中。按节点调整位宽时，使用 `sim.model.named_modules()` 查到的完整模块名填写 JSON2 的 `layer_name_config`。详见[节点覆盖配置](../reference/quant_config.md#节点覆盖配置)。

### 静态矩阵乘法

当 FX 图中 MatMul 的一侧是可解析的静态浮点矩阵时，QuantSim 会把支持的计算转成无 bias 的 Linear。默认 `in_place=False`，只转换模型副本。左常量路径自动转置激活和输出，外部形状不变。独立可训练权重仍可训练，固定张量和 buffer 保持冻结。

支持二维矩阵、前导维全为 1 的广播矩阵及可解析的静态形状或转置视图。两侧都动态、前向会写入的 buffer 或被调用的叶子模块状态保持原计算。任一模块或全局注册了前向或反向 hook 时，整网跳过转换。共享可训练权重、批量维度不为 1 的常量等不支持的情况会报错。

在 `config/static_matmul.json` 中核对转换节点、常量来源、形状、方向和权重轴。转换后用 JSON1 的 `op_type.Gemm` 或 JSON2 的实际模块名配置。权重可按输出通道量化，普通激活导出时须按张量量化。从旧逐张量网格切换到逐通道权重时须重新校准。

## 3. 校准并评估 PTQ

```python
sim.model.to(device).eval()
calibration_data = chain((dummy_input,), (inputs.to(device) for inputs, _ in calibration_iter))
report = compute_encodings(sim, calibration_data)
print(report["effective_config"], report["stages"])
print(evaluate(sim.model))
```

输入可以是张量或按位置排列的张量元组。数据只遍历一次，需覆盖所有启用的量化点，包括普通层 bias 和原生循环层。
需要比较转换前后精度时，在上面的调用中传入 `on_stage_end=lambda stage, s: print(stage, evaluate(s.model))`。回调使用独立验证集，只读评估 `ptq` 和启用时的 `po2` 状态。

## 4. 检查部署策略

在 JSON1 中分别用 `defaults.power_of_2.enabled` 和 `defaults.bias_alignment.enabled` 控制 Po2 转换和 bias 对齐。两者都开启时，工具先转换 scale，再按最终的 `Sb = Sx * Sw` 对齐普通层 bias。关闭对齐后，独立 bias 仍参与校准和已启用的 Po2 转换。原生 GRU/LSTM 在算子内部处理 bias 编码和重缩放。

查看报告的 `po2` 和 `bias_align`，跳过的步骤对应 `None`。**本轮校准开始后，若校准、转换、对齐或评估回调失败，请排除错误并重新完整运行 `compute_encodings`。** 一次性迭代器要重新创建。普通量化器和原生循环层的回滚时点不同，不能直接导出失败调用留下的模拟器。

局部校准仍使用 `aimet_torch.v2.nn.compute_encodings(sim.model)`，由调用方决定何时手动转换。各选项的优先级见[校准与转换设置](../reference/quant_config.md#校准与转换设置)。

## 5. 可选：CUDA QAT

如果 PTQ 已经达到要求，可以直接导出。需要 QAT 时，请使用 CUDA。下例用一轮分类训练演示调用顺序，实际轮数、学习率、损失函数和验证方法由项目决定。

```python
do_qat = False
if do_qat:
    if device.type != "cuda":
        raise ValueError("QAT requires CUDA")
    if train_loader is None:
        raise ValueError("QAT requires a training loader")
    freeze_quantizer_parameters(sim.model, freeze_bn_affine=True)
    optimizer = torch.optim.Adam(
        [parameter for parameter in sim.model.parameters() if parameter.requires_grad],
        lr=1e-4,
    )
    set_train_mode_freeze_bn(sim.model)
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(sim.model(inputs), labels)
        loss.backward()
        optimizer.step()
    print("QAT:", evaluate(sim.model))
```

每次评估都会把模型切回 eval 模式，因此每轮训练开始时要重新调用 `set_train_mode_freeze_bn()`，让模型恢复训练，同时保持 BatchNorm 的统计量不变。`freeze_bn_affine=True` 单独控制 BatchNorm 的 `weight` 和 `bias` 是否冻结，对 `Sequential` 中的 BatchNorm 也生效。

QAT 沿用校准好的固定网格，无需每个 batch 重新校准。CPU 版只支持本教程中的校准和 PTQ，浮点训练与 QAT 需要 CUDA。

## 6. 导出部署图并保存主权重

先记录一批固定验证样本的输出，再把模型切到 CPU 导出。省略 `dummy_input_shape` 时，导出器会复用创建模拟器的 `dummy_input`，将首批校准数据的 batch 固定进 ONNX。本例显式传入单样本输入。请按部署所需形状调整 `deployment_input`，并检查导出图的实际输入。

```python
sim.model.to(device).eval()
check_input = next(iter(validation_loader))[0].to(device)
with torch.no_grad():
    expected_output = sim.model(check_input).detach().cpu()

master_model = sim.get_original_model(sim.model, qdq_weights=False).cpu().eval()
sim.model.cpu().eval()
artifacts = export_onnx_json(
    sim, output_dir=output_root, filename_prefix="model",
    dummy_input_shape=deployment_input,
)
onnx_path, encodings_path = artifacts["onnx"], artifacts["encodings"]
weights_path = Path(onnx_path).parent / "model.weights.pth"
torch.save({"model": master_model.state_dict()}, weights_path)
print("ONNX:", onnx_path)
print("Encodings:", encodings_path)
print("Master weights:", weights_path)
```

导出器默认创建独立的运行目录，请使用返回的实际文件路径。部署时交付同次导出的 ONNX 和 `.json`，若 ONNX 引用外置权重，一并保留引用文件及其相对路径。本例另存的主权重用于 PyTorch 恢复。有外置前处理或网络变体时，也要保存并校验对应状态。

导出失败时，已写出的文件只用于排查。涉及 GELU、BatchNorm 或 FX 参数时，详见[图准备与后处理](../reference/export.md#图准备与后处理)。

## 7. 严格恢复并比较结果

从 QuantSim 提取的主权重可能包含静态 MatMul 转换后的内部键。要让这些键和待恢复的模型匹配，先按原流程创建一个模板 QuantSim，提取与保存时结构相同的主模型。严格加载主权重后，再创建最终的 QuantSim。第二次创建会沿用已规范化的图，不会重复转换。

`skip_if_not_found=False` 能让部分加载失败抛出异常，但不会反向检查文件是否覆盖了每个目标量化器。即使没有异常，也要检查加载统计和恢复结果。

```python
fresh_model = model_preparer.prepare_model(build_model().to(device).eval())
template_sim = create_sim(fresh_model)
master_model = template_sim.get_original_model(template_sim.model, qdq_weights=False)
del template_sim
saved = torch.load(weights_path, map_location="cpu", weights_only=True)
master_model.load_state_dict(saved["model"], strict=True)
restored_sim = create_sim(master_model)
load_report = load_quantizer_encodings(
    restored_sim.model,
    load_path=encodings_path,
    skip_if_not_found=False,
    allow_overwrite=False,
    verbose=True,
)
print("Encoding load:", load_report)
restored_sim.model.to(device).eval()
with torch.no_grad():
    restored_output = restored_sim.model(check_input).detach().cpu()
torch.testing.assert_close(restored_output, expected_output, atol=1e-5, rtol=1e-4)
print("Restored:", evaluate(restored_sim.model))
```

`atol=1e-5` 和 `rtol=1e-4` 是本教程选用的示例容差。请根据模型的输出范围调整。要比较各阶段的变化，可为 FP32、PTQ 和启用的 Po2、QAT 阶段保存相同输入的输出与独立验证指标。

导出记录中的 `success` 只表示导出完成。主权重保存和恢复断言发生在导出之后。请确认脚本正常退出、恢复断言通过，并检查任务指标是否达到预期。

如果恢复失败，先核对模型结构、准备方式、基础配置、节点覆盖、默认位宽和量化方案，再检查编码是否完整。如果保存的是 QuantSim `state_dict` 或阶段文件，请使用[对应的恢复方式](../reference/export.md#权重和编码恢复)，不要与本例的主权重检查点混用。

## 8. 分阶段量化训练

本节是独立的 CUDA QAT 示例。每轮用 `base_config_file` 指定该轮的 JSON1。若只想先开启多个 Conv 中的一个，同时传入 `node_override_config_file`，按节点名指定例外。

以 `Conv1d → QuantGRU → Add` 为例，三个模块分别命名为 `conv`、`rnn`、`add`。
使用带 bias 的单向 GRU，直连端口采用相同的逐张量 INT8 格式。
整数 QuantSim 默认启用原生 GRU。关闭 TE、VE 两组普通算子后，用 `op_type` 逐轮开启需要的类型。
以下两段代码在仓库根目录依次执行。

| 本轮 JSON1 | 累计开启的量化类型 | 本轮更新的模型权重 |
|---|---|---|
| `base1.json` | GRU | GRU |
| `base2.json` | GRU、Conv | Conv |
| `base3.json` | GRU、Conv、Add | Add 没有可训练权重，只校准和评估 |

从[基础配置](../../examples/config/base_config.json)生成三份配置。Conv 的输入、输出、权重和 bias 分别开启，第三轮保留第二轮的 Conv 规则。

```python
import json
from pathlib import Path

config = json.loads(Path("examples/config/base_config.json").read_text())
for group in ("TE", "VE"):
    config["op_group"][group]["is_quantized"] = False

ports = {"is_input_quantized": True, "is_output_quantized": True}
for stage in (1, 2, 3):
    if stage == 2:
        config["op_type"]["Conv"] = {
            **ports,
            "params": {"weight": {"is_quantized": True}, "bias": {"is_quantized": True}},
        }
    if stage == 3:
        config["op_type"]["Add"] = ports
    Path(f"base{stage}.json").write_text(json.dumps(config, indent=2))
```

将以下片段接入自己的训练脚本。`build_model()` 要返回一个带初始权重的同结构模型，且能严格加载上一轮导出的主权重。`dummy_input` 和 `calibration_data` 使用 CUDA 张量，后者要能反复遍历。

训练脚本负责提供 `train` 和 `evaluate`，训练时保持 BatchNorm 统计量冻结。导入编码时默认锁定已有网格。每轮更新哪些模型权重，由传给优化器的参数列表决定。

```python
import torch
from aimet_torch import rx_quant as tq
from aimet_torch.staged_quantization_utils import load_quantizer_encodings
from aimet_torch.utils_rx import freeze_quantizer_parameters, set_train_mode_freeze_bn

for stage, target in [(1, "rnn"), (2, "conv"), (3, None)]:
    model = build_model()
    if stage > 1:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
    sim = tq.QuantizationSimModel(
        model.cuda().eval(), dummy_input, base_config_file=f"base{stage}.json"
    )
    if stage > 1:
        load_quantizer_encodings(sim.model, str(encodings), skip_if_not_found=False)
    tq.compute_encodings(sim, calibration_data)

    if target:
        freeze_quantizer_parameters(sim.model)
        set_train_mode_freeze_bn(sim.model)
        layer = getattr(sim.model, target)
        optimizer = torch.optim.Adam((p for p in layer.parameters() if p.requires_grad))
        train(sim.model, optimizer)

    sim.model.eval()
    evaluate(sim.model)
    sim.model.cpu().eval()
    artifacts = tq.export_onnx_json(sim, f"output/stage{stage}", "model")
    encodings = Path(artifacts["encodings"])
    weights = encodings.parent / "model.weights.pth"
    master = sim.get_original_model(sim.model, qdq_weights=False)
    torch.save({"model": master.state_dict()}, weights)
```

每轮都要保留导出目录中的 `model.onnx`、编译器编码 `model.json` 和主权重 `model.weights.pth`。如果换一个进程继续训练，请把 `weights` 和 `encodings` 分别指向上一轮配套的 PTH 和 JSON，再从下一轮开始执行。

第二轮应看到 Conv 输出继承 GRU 的输入网格。第三轮加入 Add 后，与 GRU 输出直接相连的 Add 输入应继承 GRU 的输出网格。

首次接入时，用本轮 JSON1、PTH 和 JSON 重建同一轮模型，比较相同输入的推理结果。
如果导出后节点名与模块名无法对应，部分编码可能被跳过。检查方法和阶段编码的替代路径见
[权重和编码恢复](../reference/export.md#权重和编码恢复)及[分阶段编码保存与恢复](../reference/export.md#分阶段编码保存与恢复)。
