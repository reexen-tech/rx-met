# 接入自己的 PyTorch 模型

本文面向已有浮点模型、权重和代表性数据的使用者，按 PTQ、可选 QAT、导出与恢复的
顺序接入 RX-MET。先按[用户使用指南](../getting-started.md)安装应用并进入匹配的 CPU/CUDA
runtime。复现项目现成模型时，直接使用[KWS 示例](../../examples/README.md)。

下面的代码按顺序组成一个接入模板，面向**单个 Tensor 输入、输出分类 logits**的模型。
`my_project` 是用户自己的 Python 模块，不由 RX-MET 提供；完成模型、数据与检查点适配后
才能运行。多输入、多输出或其他任务需要相应调整前向调用、损失函数和评估指标。

## 1. 准备模型、权重与数据

项目侧需要提供以下对象：

| 对象 | 契约 |
| --- | --- |
| `build_model()` | 每次创建相同结构的浮点模型；原生循环层初始关闭量化 |
| `make_loaders()` | 返回 `train_loader, calibration_loader, validation_loader`；仅 PTQ 时训练 loader 可为 `None` |
| loader 的每个 batch | `(inputs, labels)`；本模板中 `inputs` 是模型实际输入的 Tensor，分类标签为整数类别编号 |
| 浮点检查点 | 本模板约定字典的 `model` 字段是 `build_model()` 对应的浮点 `state_dict` |

校准 loader 使用代表性数据和固定前处理，避免随机训练增强；验证集用于独立评估精度。
校准 loader 只需提供一轮非空数据，验证 loader 需要支持多次评估。前处理应与实际部署一致，
并明确放在模型内还是模型外；外置前处理的参数需随主权重另行保存。
随机 Tensor 只适合检查接口和 shape，不能替代正式校准数据。

通过本教程的 PyTorch 路径量化 GRU/LSTM 并导出 RX-MET 编译器编码时，需要将
`torch.nn.GRU` / `torch.nn.LSTM` 显式替换为 `QuantGRU` / `QuantLSTM`。
原生算子负责每个时间步的门控、中间结果和状态量化，生成编译器所需的内部编码。
普通 GRU/LSTM 的 AIMET 包装对输入、输出、首尾状态和参数执行量化与反量化（QDQ），覆盖的是整个
循环算子的调用边界。两者的作用、支持限制及替换代码见
[循环算子接入](recurrent.md#使用与配置)。`prepare_model()` 不会自动替换。
可先将原始检查点加载到普通模型，再逐层替换并复制权重，或准备与
`build_model()` 所建结构匹配的检查点。验证替换前后的浮点输出后，再创建 QuantSim。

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

先在浮点模型上调用 `prepare_model()`，再创建模拟器，按需应用节点覆盖配置。
整数 QuantSim 默认启用已替换的 QuantGRU / QuantLSTM 内部量化；只使用基础配置时，
可省略下面的 `apply_node_override_config()` 调用，原生内部位宽沿用算子配置。
校准方案、百分位和量化规则都来自同一份 JSON1。下面的辅助函数供首次量化和后续恢复共用。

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

`dummy_input` 必须能走过实际前向路径。数据相关的 Python 控制流、自定义模块及部署图
覆盖问题需要按模型适配；不要通过跳过量化器来掩盖导出错误。调用
`apply_node_override_config()` 后应确认所需的输入量化器存在，尤其是多输入算子的
第 2 路及后续输入。涉及 GELU、BatchNorm、
FX 参数及多输入模型时，先核对[图准备与导出约束](../reference/export.md#图准备与后处理)。

若项目另外调整了输入量化器或原生算子的开关，把这些操作也放入 `create_sim()`，
保证恢复时执行相同设置。

按单个算子调整位宽时，先查询本次 `sim.model` 的完整模块名并确认输入关系，再修改
项目 JSON 的 `layer_name_config`；名称查找、配置示例和生效校验见
[节点覆盖配置](../reference/configuration.md#节点覆盖配置)。

### 静态矩阵乘法

对准备后的 FX 图，QuantSim 在创建量化器之前自动识别单侧静态矩阵的 MatMul，
并在内部转换为无 bias Linear。用户继续提供原模型；默认 `in_place=False` 在副本上转换。
左常量的激活和输出方向由工具自动转置，模型外部的输入输出形状保持。
矩阵权重走普通参数量化路径，粒度由基础配置和节点覆盖决定。使用
`per_channel_quantization=True` 可获得逐输出通道权重，激活继续使用逐张量量化。

支持二维浮点矩阵、前导维全部为 1 的广播矩阵，以及可解析的静态形状/转置视图。
单独使用的可训练参数保持可训练，固定 Tensor/buffer 保持冻结。前向中有写入的
buffer 和被调用叶子模块的状态保持原计算。模型任意模块或全局注册了 forward/backward
hook 时，整个模型跳过静态 MatMul 规范化；工具不能假定 hook 只读取数据。
共享可训练权重、非 singleton 批量常量等尚不支持的改写明确报错。动态×动态的
MatMul 不转为 Linear。运行目录的 `config/static_matmul.json` 记录已转换节点、
原常量来源、形状、方向及权重轴。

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

在 JSON1 设置 `defaults.power_of_2.enabled` 和 `defaults.bias_alignment.enabled`。
两个开关都开启时，工具先转换 scale，再按最终的 `Sb = Sx * Sw` 对齐普通层 bias。
仅关闭对齐时，独立 bias 仍参与校准和可选的 Po2 转换。原生 GRU/LSTM 使用各自的 bias 编码和重缩放规则。
报告的 `po2` 和 `bias_align` 包含实际执行的转换结果，跳过时为 `None`。
转换失败会恢复到本次校准完成时的网格。校准中断后需要重新完整校准。
局部校准仍使用 `aimet_torch.v2.nn.compute_encodings(sim.model)`，由调用方选择手动转换时机。
详见[配置优先级和迁移](../reference/configuration.md#校准与转换设置)。


## 5. 可选：CUDA QAT

PTQ 达到要求时可直接进入导出。需要 QAT 时使用 CUDA，下面以一轮分类训练演示
调用顺序；轮数、学习率、损失和验证策略由项目决定：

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

每轮训练开始重新调用 `set_train_mode_freeze_bn()`；评估会将模型切回 eval。
`freeze_bn_affine=True` 会冻结实际 BatchNorm 的 `weight` 和 `bias`，包括 `Sequential`
中的 BN。`set_train_mode_freeze_bn()` 控制 BN 统计量的训练模式。这两个选项的作用独立。
QAT 沿用已校准的固定量化网格，不在每个训练 batch 重新校准。
CPU runtime 支持本教程的校准与 PTQ 路径，不支持浮点训练或 QAT。

## 6. 导出部署图并保存主权重

先保留同批验证样本的输出，再切到 CPU 导出。`export_onnx_json()` 返回实际制品路径；
导出器按默认策略创建独立运行目录，不能假设最终文件直接位于 `output_root`。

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

这里保存的是 QuantSim 提取的主权重，可能包含静态 MatMul 规范化后的内部键。
先按相同流程创建一个模板 QuantSim，提取与保存侧一致的主模型，再严格加载主权重并重建
最终 QuantSim。第二次创建沿用已规范化的拓扑，不重复转换。`skip_if_not_found=False` 会把部分加载失败转为异常，
仍需检查加载统计和恢复结果；它不做反向覆盖检查，无法保证文件覆盖每个目标量化器。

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

上面的输出容差与项目 KWS 示例一致，其他模型需要制定适合其数值尺度的验收标准。
同时比较固定样本输出和独立验证集指标，记录 FP32、PTQ、已选用的 Po2/QAT 阶段及恢复后的结果。
本模板直接组合库 API；导出运行记录的 `success` 只表示该次导出结束，不包含后续的
主权重保存和恢复断言。完整接入应以脚本正常退出、恢复断言和任务指标共同判断。
若恢复失败，先核对模型结构、准备方式、基础配置及所用的可选覆盖配置、默认位宽和量化方案，再检查编码覆盖。
保存的是 QuantSim `state_dict` 或阶段文件时，按[对应恢复方式](../reference/export.md#权重和编码恢复)
处理，不与本教程的主权重检查点混用。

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

下面是接入训练脚本的片段。`build_model()` 返回带初始权重的同结构模型，能严格加载导出的主权重。
`dummy_input` 和可重复迭代的 `calibration_data` 使用 CUDA 张量。
`train` 和 `evaluate` 由训练脚本提供，训练时保持 BatchNorm 统计量冻结。
导入默认锁定已有量化网格，优化器参数列表决定更新哪些模型权重。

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

每轮在返回的导出目录中保留`model.onnx`、编译器编码 `model.json` 和主权重 `model.weights.pth`。
跨进程接续时，将 `weights` 和 `encodings` 分别指向上一轮配套的 PTH 和 JSON，从下一轮开始执行。
第二轮 Conv 输出应继承 GRU 输入网格，第三轮与 GRU 输出直连的 Add 输入应继承该输出网格。

首次接入时，用本轮 JSON1、PTH 和 JSON 重建同一轮模型，比较相同输入的推理结果。
如果导出后节点名与模块名无法对应，部分编码可能被跳过。检查方法和阶段编码的替代路径见
[权重和编码恢复](../reference/export.md#权重和编码恢复)及[分阶段编码保存与恢复](../reference/export.md#分阶段编码保存与恢复)。
