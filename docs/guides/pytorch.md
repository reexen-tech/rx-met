# 接入自己的 PyTorch 模型

如果你已经有 PyTorch 浮点模型、权重和代表性数据，可以按下文完成校准、PTQ、导出和恢复。需要进一步微调时，在导出前加入 QAT。开始前，按[安装指南](../getting-started.md)进入匹配的 CPU 或 CUDA 容器。如果只想复现项目自带的模型，可以直接运行 [KWS 示例](../../examples/README.md)。

下面的代码片段按执行顺序排列，适用于**接收单个 Tensor、输出分类 logits** 的模型。请在自己的 Python 模块 `my_project` 中提供模型和数据加载函数，并按项目的检查点格式调整加载代码。rx-met 不包含这个模块。多输入、多输出模型或其他任务还需调整前向调用、损失函数和评估指标。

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
    QuantizationSimModel, apply_node_override_config, compute_encodings, export_onnx_json,
)
from aimet_torch.utils_rx import freeze_quantizer_parameters, set_train_mode_freeze_bn
from aimet_torch.staged_quantization_utils import load_quantizer_encodings

from my_project import build_model, make_loaders

device = torch.device("cuda")  # CPU PTQ 改为 "cpu"
fp_checkpoint = Path("/models/model_fp.pth")
output_root = Path("output/my_model")
config_dir = Path("/opt/rx-met/examples/config")
base_config = config_dir / "base_config.json"
node_override_config = config_dir / "node_override_config.json"

train_loader, calibration_loader, validation_loader = make_loaders()
model = build_model().to(device).eval()
checkpoint = torch.load(fp_checkpoint, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"], strict=True)
calibration_iter = iter(calibration_loader)
dummy_input = next(calibration_iter)[0].to(device)
```

路径和 `checkpoint["model"]` 应按项目实际格式调整。在源码仓库运行时，将 `config_dir`
改为仓库内的 `examples/config`。应用目录只读；需要自定义配置时，先复制需要修改的 JSON 到
工作目录，再改为使用副本路径。基础配置与可选覆盖配置的职责、默认值和匹配优先级见[配置参考](../reference/configuration.md)。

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

先对浮点模型调用 `prepare_model()`，再创建 QuantSim。下面把创建模拟器和应用节点规则写进同一个函数，首次量化和恢复时都调用它。

校准方法、百分位和量化规则来自同一份 JSON1。整数 QuantSim 默认启用已替换的 QuantGRU 和 QuantLSTM 的内部量化。只用基础配置时，可以省略 `apply_node_override_config()`，内部位宽沿用算子配置。

```python
def create_sim(prepared_model):
    sim = QuantizationSimModel(
        prepared_model,
        dummy_input=dummy_input,
        base_config_file=base_config,
    )
    apply_node_override_config(
        sim, node_override_config_file=node_override_config,
    )
    return sim

prepared = model_preparer.prepare_model(model)
sim = create_sim(prepared)
```

选择能覆盖实际前向路径的 `dummy_input`。如果模型含有依赖输入数据的 Python 分支或自定义模块，请核对导出图是否覆盖要部署的计算。不要跳过量化器来掩盖导出错误。

调用 `apply_node_override_config()` 后，确认需要量化的输入都有对应的量化器。多输入算子尤其要检查第 2 路及后续输入。涉及 GELU、BatchNorm、FX 参数或多输入模型时，请先核对[图准备与导出约束](../reference/export.md#图准备与后处理)。

若项目另外调整了输入量化器或原生算子的开关，把这些操作也放入 `create_sim()`，
保证恢复时执行相同设置。

按单个算子调整位宽时，先查询本次 `sim.model` 的完整模块名并确认输入关系，再修改
项目 JSON 的 `layer_name_config`；名称查找、配置示例和生效校验见
[节点覆盖配置](../reference/configuration.md#节点覆盖配置)。

### 静态矩阵乘法

如果准备好的 FX 图中有一侧为静态矩阵的 MatMul，QuantSim 会在创建量化器之前将支持的计算转换为不带 bias 的 Linear。按默认设置 `in_place=False`，转换发生在模型副本上。如果常量在左侧，工具会自动转置激活和输出，模型对外的输入输出形状保持不变。

矩阵权重按普通参数量化，粒度由基础配置和节点覆盖决定。设置 `per_channel_quantization=True` 后，权重按输出通道量化，激活仍按张量量化。

支持的输入包括二维浮点矩阵、前导维全部为 1 的广播矩阵，以及工具能解析的静态形状或转置视图。独立的可训练参数仍可训练，固定 Tensor 和 buffer 仍保持冻结。前向计算会写入的 buffer 和被调用的叶子模块状态保留原来的计算方式。

动态矩阵相乘时不做转换。只要模型中任一模块或全局注册了 forward/backward hook，整个模型都会跳过静态 MatMul 规范化，因为 hook 可能修改状态。遇到共享可训练权重、批量维度不为 1 的常量等不支持的情况，工具会明确报错。

要核对转换结果，请查看运行目录中的 `config/static_matmul.json`。它记录了已转换的节点、原常量的来源、形状、方向和权重轴。

转换后用 JSON1 的 `op_type.Gemm` 配置整类规则，JSON2 按实际模块名覆盖权重或激活端口。
配置和校准行为见[静态 MatMul 配置](../reference/configuration.md#静态-matmul-的角色配置)。转换后的量化模型状态
具有新的权重与量化器名称；旧逐张量网格需要重新校准，不能直接用来恢复新的逐通道配方。
导出图和检查点的对应关系见[静态 MatMul 导出](../reference/export.md#静态-matmul)。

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

查看报告的 `po2` 和 `bias_align` 即可核对两步的结果。跳过的步骤对应 `None`。如果转换失败，工具会恢复到本轮校准完成时的网格。如果校准中断，需要重新完成校准。

局部校准仍使用 `aimet_torch.v2.nn.compute_encodings(sim.model)`，由调用方决定何时手动转换。各选项的优先级见[校准与转换设置](../reference/configuration.md#校准与转换设置)。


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

先记录模型在一批固定验证样本上的输出，留作恢复后的比较基准。再把模型切到 CPU 导出。导出器默认创建独立的运行目录，请使用 `export_onnx_json()` 返回的实际文件路径，不要直接在 `output_root` 下拼接文件名。

```python
sim.model.to(device).eval()
check_input = next(iter(validation_loader))[0].to(device)
with torch.no_grad():
    expected_output = sim.model(check_input).detach().cpu()

master_model = sim.get_original_model(sim.model, qdq_weights=False).cpu().eval()
sim.model.cpu().eval()
artifacts = export_onnx_json(sim, output_dir=output_root, filename_prefix="model")
onnx_path, encodings_path = artifacts["onnx"], artifacts["encodings"]
weights_path = Path(onnx_path).parent / "model.weights.pth"
torch.save({"model": master_model.state_dict()}, weights_path)
print("ONNX:", onnx_path)
print("Encodings:", encodings_path)
print("Master weights:", weights_path)
```

主权重文件是本教程显式保存的 PyTorch 检查点，与该次 ONNX/JSON 放在一起，
供后续恢复；部署使用同次导出的 ONNX 和 `.json`。
有外置前处理、网络变体等业务状态时，也要放入检查点并在恢复时校验。
导出严格检查不替代设备推理或任务精度验证，失败时已写出的文件只用于排查。
接口参数、编码格式、文件用途和图覆盖规则见[导出与恢复参考](../reference/export.md)。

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

本例沿用了 KWS 示例的输出容差。换用其他模型时，请根据输出的数值范围确定验收标准。对 FP32、PTQ、实际启用的 Po2 或 QAT 阶段以及恢复后的模型，都要比较固定样本的输出，并记录独立验证集上的任务指标。

导出记录中的 `success` 只表示导出完成。主权重保存和恢复断言发生在导出之后。请确认脚本正常退出、恢复断言通过，并检查任务指标是否达到预期。

如果恢复失败，先核对模型结构、准备方式、基础配置、节点覆盖、默认位宽和量化方案，再检查编码是否完整。如果保存的是 QuantSim `state_dict` 或阶段文件，请使用[对应的恢复方式](../reference/export.md#权重和编码恢复)，不要与本例的主权重检查点混用。

## 8. 分阶段量化训练

本节是独立的 CUDA QAT 示例。同一类型的算子一起启用时，每轮给 `base_config_file` 传一份 JSON1 即可，无需调用
`apply_node_override_config()`。如果同一模型有多个 Conv，只想先开启其中一个，再用 JSON2 按节点名覆盖。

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
