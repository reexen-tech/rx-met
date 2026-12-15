# PyTorch 与 ONNX 量化配置和接口统一方案

第一阶段已实施。使用方式见[示例说明](../examples/README.md)，字段与兼容规则见[量化配置](Quant_config.md)。第二阶段保留为设计提案。

## 1. 实施范围

第一阶段统一两个示例的整模型 PTQ 步骤、配置名称和结果读取方式。用户通过 JSON1 选择校准方法、Po2 转换和普通层 bias 对齐，通过 JSON2 调整个别节点。校准成功后，工具按配置完成转换，返回可用于评估、QAT 或导出的模型状态。

第二阶段处理 GRU/LSTM 的配置继承和内部量化点开关。内部乘法、门控、状态更新可能共享量化网格。关闭一个点会影响相邻操作使用的 scale、整数计算和导出编码，需要同时验证原生算子、模拟器和编译器的行为。第一阶段可独立交付。

## 2. 两个示例使用同一套调用名称

两个示例分别从 `aimet_torch.rx_quant` 和 `aimet_onnx.rx_quant` 直接导入同名接口。PyTorch 的 PTQ 和 QAT 共用模型创建、节点覆盖、校准和导出步骤。ONNX 示例面向 PTQ。创建模型后，两个示例都传入 `sim`，由 Torch 适配代码取出 `sim.model`。

| 步骤 | 当前 PyTorch | 当前 ONNX PTQ | 建议的公共用法 |
| --- | --- | --- | --- |
| 创建 | `QuantizationSimModel(..., config_file=...)` | `create_onnx_ptq_sim(..., base_config_file=...)` | `QuantizationSimModel(model, dummy_input, base_config_file=...)` |
| 节点级量化覆盖 | `apply_node_override_config(sim.model, ...)` | `apply_node_override_config(sim, ...)` | `apply_node_override_config(sim, node_override_config_file=...)` |
| 整模型校准 | `aimet.nn.compute_encodings(sim.model)` 上下文 | `sim.compute_encodings(feeds)` | `compute_encodings(sim, calibration_data)` |
| 导出 | `export_onnx_json` 返回路径元组 | `export_onnx_json` 返回制品字典 | `export_onnx_json(sim, output_dir=..., filename_prefix=...)` |

以下是两份示例各自的导入语句。PyTorch 示例先准备浮点模型，ONNX 示例先加载静态图。两端都使用随附 JSON2 演示可选步骤。

```python
# PyTorch
from aimet_torch.rx_quant import (
    QuantizationSimModel, apply_node_override_config, compute_encodings, export_onnx_json,
)
```

```python
# ONNX
from aimet_onnx.rx_quant import (
    QuantizationSimModel, apply_node_override_config, compute_encodings, export_onnx_json,
)
```

选用对应的导入语句后，两个示例共用下面的调用顺序。`model`、`dummy_input` 和 `calibration_data` 由调用方按框架准备。

```python
sim = QuantizationSimModel(model, dummy_input, base_config_file="examples/config/base_config.json")

# 可选。个别节点需要不同位宽或量化开关时，在校准前应用 JSON2。
apply_node_override_config(
    sim, node_override_config_file="examples/config/node_override_config.json"
)

# 全部样本校准成功后，按 JSON1 完成 Po2 转换和普通层 bias 对齐。
report = compute_encodings(sim, calibration_data)
artifacts = export_onnx_json(sim, output_dir="output", filename_prefix="model")
print(artifacts["onnx"], artifacts["encodings"])
```

- 创建沿用 `QuantizationSimModel`。Torch 接收准备后的模型和样例张量，兼容已有的 `config_file`。ONNX 接收 ModelProto 和输入字典，复用 `create_onnx_ptq_sim` 的图规范化、循环层适配与配置逻辑，保留 `providers` 和 `work_dir`。两端都返回原框架的 QuantSim 对象。
- 节点覆盖沿用 `apply_node_override_config`。原有 Torch 调用仍可传入 `sim.model`，统一入口传入 `sim`。仅 PyTorch KWS 示例在应用节点覆盖后、校准前调用 `configure_attention_quantizers(sim.model)`，让注意力分支共享网格。
- `compute_encodings` 接收可迭代的模型输入，原地更新 `sim` 并返回执行报告。Torch 的单个样本可为张量或按位置排列的张量元组，ONNX 使用输入名到 NumPy 数组的字典。示例在数据加载处完成预处理、剥离标签及设备放置。校准数据只遍历一次。
- 两端沿用 `export_onnx_json`。新入口返回包含 `onnx` 和 `encodings` 两个 Path 的字典。原 Torch 导出路径继续返回元组，由 `aimet_torch.rx_quant` 适配。原 ONNX 导出入口继续接收 `original_model`，新入口从 `sim` 取建模时保存的规范图。Torch 默认沿用样例输入结构和类型，可用 `dummy_input_shape` 指定部署形状，例如将 KWS 训练批次换为单条 MFCC。
- 恢复时保留各自所需的输入。Torch 训练恢复需要模型结构、主权重和编码，并重建相同的节点覆盖。ONNX PTQ 从配套 ONNX、JSON 和样例输入恢复。QAT、数据预处理和任务指标留在对应示例中。

PyTorch QAT 在校准后、导出前插入冻结量化参数、创建优化器、微调和评估。导出使用训练后的状态。KWS 仍单独保存主权重，导出时按现有要求切到 CPU 和评估模式。两个新模块复用现有的运行记录和导出目录管理，每次操作只生成一份记录。

## 3. JSON1 的层级和命名

把常用策略放在 `defaults` 开头，排在 `op_type` 之前。按用途分组，新增策略时可直接增加同级配置块。以下是普通算子的配置节选，第一阶段继续接受现有的顶层 `GRU_config` 和 `LSTM_config`。

```json
{
  "defaults": {
    "calibration": {
      "method": "percentile",
      "percentile_value": 99.99
    },
    "power_of_2": {
      "enabled": true,
      "method": "cover_range",
      "tolerance": 0.02
    },
    "bias_alignment": {
      "enabled": true,
      "bitwidth": 32
    },
    "activations": {
      "is_input_quantized": true,
      "is_output_quantized": true,
      "input_bitwidth": 8,
      "output_bitwidth": 8
    },
    "params": {
      "weight": {"is_quantized": true, "bitwidth": 8},
      "bias": {"is_quantized": true, "bitwidth": 8}
    }
  },
  "op_type": {
    "Conv": {"is_input_quantized": null}
  }
}
```

| 字段 | 第一阶段的含义 |
| --- | --- |
| `calibration.method` | 整模型统计方法。支持 `percentile`、`min_max`、`tf_enhanced`，兼容 `tf` 作为 `min_max` 的别名。 |
| `calibration.percentile_value` | 仅在百分位校准时生效，取值 50 到 100。 |
| `power_of_2.enabled` | 控制整模型校准后的 Po2 转换。 |
| `power_of_2.method`、`tolerance` | 方法可选 `cover_range` 或 `round`。容差是有限非负数，仅供 `cover_range` 使用。 |
| `bias_alignment.enabled` | 控制普通层的累加器 bias 对齐。 |
| `bias_alignment.bitwidth` | 对齐后的有符号位宽，取值 2 到 32。独立校准位宽由 `params.bias.bitwidth` 决定。 |

`enabled` 控制流程步骤，`is_quantized` 控制具体端口或参数。把 `bias_alignment.enabled` 设为 `false`，已启用的 bias 仍参与校准。要让 Conv 的 bias 保持浮点，在 JSON1 中将 `op_type.Conv.params.bias.is_quantized` 设为 `false`。

第一阶段三个策略块仅支持整网设置，放在 `defaults` 下为后续继承预留统一位置。普通端口和参数继续按前端初值、JSON1 全局、JSON1 类型、JSON2 节点的顺序逐字段覆盖。`null` 与省略均沿用前一级值。示例中 Conv 输入因此继承 `true`。控制输入、FX 参数占用的端口和融合内部边界仍由图规则保护。

## 4. 自动执行时机

从 `rx_quant` 导入的 `compute_encodings(sim, calibration_data)` 在整模型校准成功后自动执行所选步骤，`run_onnx_ptq` 复用这一流程。原有的 `sim.compute_encodings(...)` 和 Torch 的 `aimet.nn.compute_encodings(sim.model)` 上下文仍只负责校准。这样，单层、参数和分阶段校准都能沿用原来的调用方式，避免提前触发整网转换。

1. 加载配置并检查字段类型、取值和冲突。按第 5 节的优先级合并显式参数、JSON1 和缺省值，生成 `effective_config`。预检与执行使用同一份生效配置。应用节点覆盖后，仅当生效的 bias 对齐开关为 `true` 时，才在校准前检查参与对齐的普通层整数 bias 是否具备可用的输入和权重整数量化器。
2. 完成所有启用量化器的统计，包括独立 bias。数据为空、前向异常或缺少必要校准结果时停止，不执行后续转换。
3. 若启用 Po2，使用同一次校准得到的 scale 进行转换。若启用累加器对齐，按最终的 `Sb = Sx × Sw` 设置普通层 bias，默认 32 位。正常流程只对齐一次。
4. 校验最终网格，返回报告字典。`effective_config` 记录合并后的三个策略块，`stages` 按执行顺序记录阶段名、状态和跳过原因，`po2`、`bias_align` 复用现有报告，跳过时为 `None`。重载直接恢复已保存的网格。重新校准时基于新的统计生成网格，已冻结参数遵守原有锁定规则。

| Po2 | bias 对齐 | 普通层最终结果 |
| --- | --- | --- |
| 关 | 关 | 保留校准得到的独立网格 |
| 开 | 关 | 对启用的整数网格做 Po2 转换，包括独立 bias |
| 关 | 开 | 保留输入和权重的 affine scale，bias 对齐到两者乘积 |
| 开 | 开 | 先转换输入和权重，再按乘积对齐 bias |

### 中间评估与异常恢复

需要比较转换前后的精度时，向新入口传入可选的 `on_stage_end(stage, sim)`。每次校准先提供 `ptq` 状态，启用 Po2 时再提供 `po2` 状态。回调使用单独的验证集，只读访问当时的模型。现有 `run_onnx_ptq` 继续负责浮点评估以及 `on_evaluation(stage, batches)`，保留 `fp32`、`ptq` 和可选的 `po2` 阶段及原有的输出格式。

两个开关都开启且需要中间指标时，先临时按 affine scale 对齐 bias，评估后恢复原始 bias 网格，再执行 Po2 和最终对齐。恢复放在 `finally` 中，评估异常也要恢复。只取最终结果时省略临时对齐。关闭 Po2 时直接评估最终 PTQ 状态。

`run_onnx_ptq` 即使省略 `on_evaluation` 也要执行并记录中间评估。省略 `validation_dir` 时复用已加载的校准样本。旧版 metadata 的 `bias_align` 对应 PTQ 阶段，`po2_bias_align` 对应 Po2 阶段，跳过 Po2 时省略后者。新入口报告的 `bias_align` 表示最终对齐结果，封装接口需按阶段分别保存报告。

转换前保留受影响的普通量化器和原生层的校准状态，先校验冻结约束和网格条件。Po2、最终对齐或转换结果校验失败时，恢复整网到此次校准完成、转换开始前的状态，并向调用方抛出异常。校准本身中断时终止本次流程，清理临时钩子和校准模式，重新完整校准后再导出。

## 5. 迁移和第二阶段

| 当前工作树中的 JSON1 字段 | 目标字段 |
| --- | --- |
| `calibration.scheme` | `defaults.calibration.method` |
| `calibration.percentile_value` | `defaults.calibration.percentile_value` |
| `power_of_2.method`、`power_of_2.tolerance` | `defaults.power_of_2` 下同名字段 |
| `bias_alignment.bitwidth` | `defaults.bias_alignment.bitwidth` |

按字段读取旧文件，先将别名归一化。新旧位置的有效值冲突时，报错并显示两个来源。新策略块中的字段省略或设为 `null` 时使用缺省值。两个 `enabled` 字段接受 JSON 布尔值。加载时校验所有给定值，包括已关闭步骤中的参数。第一阶段在 `op_type` 或 JSON2 中误填整网策略块时，提示移到 JSON1 的 `defaults`，并停止加载。

配置优先级为显式 API 参数、JSON1、入口缺省值。新入口采用第 3 节示例中的策略缺省值。已有 Torch 构造器和 ONNX PTQ 的校准缺省值分别沿用 `min_max` 和 `percentile`（99.99）。`run_onnx_ptq` 的 `enable_po2` 和 `align_bias_scale` 需要区分参数省略和显式传值，省略时读取 JSON1，文件也省略时才回退到原默认值 `True`。显式 `True` 和 `False` 都优先于文件。

原有 `aimet_onnx.rx_ptq`、Torch v2 和导出模块保留各自的参数、调用方式和返回类型。低层手动转换仍由调用方显式触发。两个示例迁移时删除重复的手动转换和对齐调用。ONNX 重载沿用制品保存的有效配置，显式恢复参数优先，缺少配置快照的旧制品才使用外部 JSON1 补齐。模型导出和加载均不再次触发校准或转换。

第一阶段保留原生 GRU/LSTM 的整层开关、内部网格和独立 bias。原生校准使用 `quantization_config.power_of_2` 的 `enabled`、`method`、`tolerance`，兼容旧 `scale_mode`、`po2_method`、`po2_tolerance`。关闭全局 Po2 转换时保留原生校准结果，开启时按整网策略处理已启用的原生层。

第二阶段再设计 `op_type.GRU`、`op_type.LSTM` 与 `defaults` 的逐字段继承。先确定输入、输出、输入权重、循环权重和两组 bias 的角色映射，再为门控、中间乘法和状态更新定义独立量化开关。需要一并定义共享网格的冲突处理、浮点与整数之间的转换、双向层编码、旧配置迁移及编译器支持范围。由于原生 bias 会重缩放到累加域，普通层的对齐开关不能直接套用到循环层内部。

## 6. 第一阶段验收

- 先实现共享配置解析与迁移，再接入两端的创建、校准和导出接口，最后迁移示例与发布包。分别从源码和已安装的 wheel 导入四个同名 API，使用同一段调用代码跑通两个框架。
- 覆盖 `run_onnx_ptq` 两个开关的省略、显式开启和显式关闭。特别验证 JSON1 关闭、API 省略时确实跳过，以及显式 API 参数能覆盖 JSON1。
- 省略回调和验证目录运行 `run_onnx_ptq`，检查 PTQ 和 Po2 阶段的样本数、评估结果及各自的 bias 对齐报告。
- 使用一次性校准迭代器、独立验证集和故意抛错的回调验证阶段顺序与恢复。模拟 Po2 成功后对齐失败，核对普通层和原生层均恢复到转换前的状态。
- 用同一份 JSON1 在 CPU 和一个 CUDA 环境验证两端的四种开关组合。核对实际 scale、bias 位宽、执行报告及导出重载结果。
- 用 GRU 和 LSTM 的 KWS 模型分别验证随附 JSON2 和跳过节点覆盖。Conv 输入为浮点、bias 启用整数量化时，关闭对齐应能独立校准 bias 并完成导出和重载，开启对齐应在校准前报告缺少输入量化。两端应给出一致的结果。
- 验证缺输入或权重量化、未校准、粒度不匹配、位宽溢出时的中文提示，包含节点名和实际配置文件路径。对齐失败时各层保留原有 bias 编码。
- 覆盖旧 JSON、显式 API 覆盖、配置冲突、局部校准、冻结参数、重复校准、校准中断和重载。校验旧调用的返回结构及中间阶段评估口径。
- 核对两个示例的 API 顺序和输出路径。用保留的低层调用复算相同策略，逐项对比最终编码和推理结果。
