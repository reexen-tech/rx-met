# 量化 JSON 配置

PyTorch 和 ONNX 共用两份规则。**全网或同类算子写在基础配置（JSON1）中。只有个别节点需要例外时，才加节点配置（JSON2）。** 两份文件都可省略，未传入基础配置时使用库的内置规则。

| 要解决的问题 | 直接跳到 |
| --- | --- |
| 第一次写配置，验证位宽是否改变 | [基础配置](#基础配置) · [节点配置](#节点配置) · [运行并检查结果](#运行并检查结果) |
| 改随包脚本用的配置 | [示例文件与命令行参数](#使用随包示例) |
| 查模块名、节点名或 `op_type` | [命名规则](#查找配置键) · [PyTorch 对照表](#pytorch-普通算子) · [ONNX 类型表](#onnx-类型名) |
| 查字段、默认值和优先级 | [覆盖顺序](#覆盖顺序) · [激活](#普通激活字段) · [参数](#普通参数字段) · [节点覆盖](#节点覆盖配置) |
| 设置校准、Po2 与 bias | [配置项和默认值](#校准与转换设置) · [转换顺序](#校准和-power-of-2) |
| 配某类算子或循环层 | [九种算子示例](#常用算子填写示例) · [TE 和 VE 分组](#普通算子分组) · [GRU 与 LSTM](#quantgru-和-quantlstm) |
| 规则没生效、报错或旧配方无法加载 | [匹配与校验](#配置校验与生效记录) · [共享张量](#共享张量与融合) · [旧字段迁移](#从-112-升级) |

## 基础配置

在已安装 rx-met 的容器里进入可写工作目录，例如 `/workspace`。将以下内容保存为 `base.json`。普通激活和权重默认使用 8 位，所有 `Gemm` 输出使用 16 位。下面的 PyTorch 示例中，`Linear` 对应的类型键是 `Gemm`。

```json
{
  "defaults": {
    "activations": {"input_bitwidth": 8, "output_bitwidth": 8},
    "params": {"weight": {"bitwidth": 8}},
    "calibration": {"method": "min_max"}
  },
  "op_type": {
    "Gemm": {"output_bitwidth": 16}
  }
}
```

## 节点配置

只想把最小示例中名字为 `0` 的 Linear 输出改回 8 位时，另存 `nodes.json`。
这个名字来自 `torch.nn.Sequential` 的第一个子模块。自己的模型需要替换为准备后的完整模块名或 ONNX 主图的唯一节点名。

```json
{
  "layer_name_config": {
    "0": {"output_bitwidth": 8}
  }
}
```

## 运行并检查结果

在两个文件所在目录执行以下命令。示例用相同的权重和输入做两次校准，分别检查类型规则和节点例外。随机输入只用于验证配置。

```bash
python3 - <<'PY'
import json
from pathlib import Path

import torch
from aimet_torch import rx_quant as rx

for override in (False, True):
    torch.manual_seed(7)
    model = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval()
    samples = [torch.randn(1, 4) for _ in range(8)]
    sim = rx.QuantizationSimModel(model, samples[0], base_config_file="base.json")
    if override:
        rx.apply_node_override_config(sim, node_override_config_file="nodes.json")
    sim.model.eval()
    rx.compute_encodings(sim, samples)
    sim.model.cpu().eval()
    files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="demo")
    run = Path(files["onnx"]).parent.parent
    report = json.loads((run / "quantization_report.json").read_text())
    node = report["operators"]["0"]
    width = node["outputs"][0]["bitwidth"]
    print(width, node["sources"]["output"][0]["bitwidth"])
    assert width == (8 if override else 16)
PY
```

第一次应看到 `16`，来源是 `JSON1.op_type.Gemm.output_bitwidth`。第二次应看到 `8`，来源是 `JSON2.layer_name_config["0"].output_bitwidth`。这里使用默认的运行目录布局。更改配置后重新创建模拟器并校准，避免复用上次的网格。

在 ONNX 脚本中使用 `from aimet_onnx import rx_quant as rx`，把模型和输入换成 `onnx.ModelProto` 和按输入名组织的 NumPy 数组字典。两端传入 JSON1 和应用 JSON2 的时机相同。ONNX 无需调用 `sim.model.eval()` 或 `sim.model.cpu()`。

## 使用随包示例

KWS 和 ONNX 示例默认同时加载 [base_config.json](../../examples/config/base_config.json) 和 [node_override_config.json](../../examples/config/node_override_config.json)。复制到可写目录后修改。示例基础配置启用 TE、关闭 VE，并使用 `min_max` 校准。这些显式值会覆盖库的初值。

在原运行命令后追加 `--base-config base.json --node-override-config nodes.json`。只需基础规则时，节点文件可写成 `{"layer_name_config": {}}`。本文的节点名 `0` 仅适用于上面的线性层，换模型后按[实际名称](#在模型中核对)填写。随包 KWS 配置中的 `grus.0` 调整 GRU 输出，`lstms.0` 调整 LSTM 的 `cell_state`。

## 覆盖顺序

| 文件 | 主要配置 |
| --- | --- |
| JSON1 | `defaults.activations` 设置激活，`defaults.params` 按角色设置参数，`op_group` 控制普通算子分组，`op_type` 覆盖指定类型。原生 GRU、LSTM 的类型规则写在顶层。 [base_config.json](../../examples/config/base_config.json) |
| JSON2 | `layer_name_config` 按完整名称设置单个节点，或用通配规则设置一组节点。 [node_override_config.json](../../examples/config/node_override_config.json) |

从 `aimet_torch.rx_quant` 或 `aimet_onnx.rx_quant` 导入同名接口。两端都通过 `QuantizationSimModel(model, dummy_input, base_config_file=...)` 加载 JSON1。需要节点例外时，在校准前调用 `apply_node_override_config(sim, node_override_config_file=...)`。省略 JSON1 路径或传入 `None` 时使用 RX 内置规则。相对路径从当前工作目录解析。

量化配置按字段从低到高覆盖，依次为前端初值、JSON1 的 `defaults`、`op_group`、`op_type`、JSON2 命中的节点规则。省略可继承字段、整个量化点或整个配置块，与将其中的可继承字段设为 `null` 等效。显式 `false` 或 `0` 仍然生效。普通参数在同一角色内继承。示例 JSON1 的 A8W8 会覆盖构造时指定的 A16W8。

直接使用内置规则时，PyTorch 可用 `default_output_bw=16` 和 `default_param_bw=8` 设置 A16W8 初值，ONNX 对应 `activation_type="int16"` 和 `param_type="int8"`。

两份文件都可在文件或具体规则对象中写说明字段。`description` 描述用途，`common` 或 `comment` 补充配置说明，`examples` 存放供人查看的示例。读取规则时会跳过这些说明。

## 查找配置键

| 模型输入 | JSON1 类型键 | JSON2 实例键 |
| --- | --- | --- |
| PyTorch | 用准备后的模块类在下方表格查找 `op_type` 键。 | `layer_name_config` 下的完整模块名，例如 `encoder.0.conv`。 |
| ONNX | 用归一化后的 `node.op_type` 写 `op_type` 键，保留大小写。 | `layer_name_config` 下的主图唯一节点名。规范化 Linear 使用下文的原节点名规则。 |
| 原生 QuantGRU 和 QuantLSTM | 分别写入 `GRU_config` 或 `LSTM_config`。 | `layer_name_config` 下使用对应模块或节点的名称，沿用 `quantization_config` 与 `operator_config` 的内部结构。 |

## 输入、输出和参数

普通激活字段作用于实际存在的浮点数据端口。输入列表下标对应原输入位置，`null` 继承上一级。整数、布尔张量和受保护的控制端口保持各自的类型，例如 Gather 的索引、Reshape 的形状和 Clip 的上下界。单独请求融合内边量化会触发边界检查。 [激活字段](#普通激活字段) · [共享张量与融合](#共享张量与融合)

| 模型或算子 | `params` 下的角色及适用条件 |
| --- | --- |
| PyTorch 普通模块 | 使用模块实际存在的 `param_quantizers` 键，例如 Conv 的 `weight` 和 `bias`。展开模块仍按拥有参数的模块配置。 |
| ONNX `Conv`、`ConvTranspose`、`Gemm`、`InstanceNormalization`、`LayerNormalization`、`GroupNormalization` | 前端识别到静态参数时使用 `weight` 和 `bias`。缺省或动态输入的角色以模型报告为准。 |
| ONNX `BatchNormalization` | `weight`、`bias`、`running_mean`、`running_var`。Conv 与 BN 组合遵循融合量化边界。 |
| ONNX `MatMul` | 识别到静态权重时使用 `weight`，动态操作数按激活处理。规范化为 Gemm 时用 `op_type.Gemm`。 |
| ONNX `Add` | 图中保留的 MatMul 加偏置结构可识别静态一维偏置，对应 `bias`。合并成 Gemm 后使用 Gemm 的 `bias` 规则。 |
| ONNX `RNN` | 已识别的静态输入权重和循环权重对应 `weight_x`、`weight_r`。 |
| 其他 ONNX 普通节点 | 按图中识别到的参数角色和浮点数据端口配置。 |

原生 GRU 和 LSTM 的整层开关和内部量化点见专用字段表。普通 `torch.nn.GRU` 和 `torch.nn.LSTM` 的类型键仍是 `GRU` 和 `LSTM`。 [GRU 和 LSTM 配置](#quantgru-和-quantlstm) · [静态 MatMul](#静态-matmul-的角色配置)

ONNX 将 MatMul 和 Add 规范化为 Linear 后，JSON2 用原 MatMul 名配置输入、参数和输出。原 Add 名可配置最终输出。从原 Add 名设置 `is_quantized: false` 时，原 MatMul 的规则也需要设置 `is_quantized: false`。两个名称对同一输出提出冲突设置时会报错。 Linear 节点规则见源码 `aimet_onnx/rx_ptq/rules.py`

## QuantSim 基础配置

### 普通激活字段

字段可写在 `defaults.activations`，也可直接写在 `op_type.<类型键>` 下。JSON2 的普通节点规则同样接受表中的整数字段。 [算子配置索引](#查找配置键)

| 输入字段 | 输出字段 | 作用和取值 | 随仓 `base_config.json` 的值（输入，输出） |
| --- | --- | --- | --- |
| `is_input_quantized` | `is_output_quantized` | `true` 启用对应端口的整数量化，`false` 关闭。 | `true`，`true` |
| `input_bitwidth` | `output_bitwidth` | 指定量化整数位宽，配置范围为 2 到 32 位，实际支持范围由前端和算子校验。 | `8`，`8` |
| `input_signed` | `output_signed` | `true` 对应有符号 INT，`false` 对应无符号 UINT。完整 INT8 码域为 `[-128, 127]`，UINT8 为 `[0, 255]`。 | `true`，`true` |
| `input_symmetric` | `output_symmetric` | `true` 使用对称标定，`false` 使用非对称标定，独立于符号设置。 | `true`，`true` |
| `input_per_channel_quantization` | `output_per_channel_quantization` | `true` 按通道分别标定，`false` 为整个激活张量使用一套量化参数。 | `false`，`false` |
| `input_channel_axis` | `output_channel_axis` | 指定逐通道轴，接受整数。从 0 开始，负轴从末尾往前数，`-1` 为末轴。 | `-1`，`-1` |
| `unquantized_input_dtype` | `unquantized_output_dtype` | 浮点端口的评估舍入格式，接受 `"float32"`、`"float16"` 或 `"bfloat16"`，仅写在 JSON1。 | `"float32"`，`"float32"` |

修改位宽、符号、对称性或粒度时，端口是否启用继续由开关控制。

在 `op_type` 和 JSON2 节点规则中，`input_bitwidth`、`input_signed`、`input_per_channel_quantization`、`input_channel_axis` 可以写单值或按原输入下标填写列表。单值作用于各适用的数据输入。`[8, null]` 只为输入 0 指定 8 位，输入 1 继承上一级。越界、索引或控制端口等不适用位置的非空项会告警并跳过，有效项继续应用。ONNX 静态左权重 MatMul 的兼容规则见[静态 MatMul 的角色配置](#静态-matmul-的角色配置)。

### 普通参数字段

参数配置写在 `defaults.params.<角色>` 或 `op_type.<类型>.params.<角色>` 下。`weight` 对应权重，`bias` 对应偏置。ONNX 图中独立的 BatchNormalization 也可使用 `running_mean`（运行均值）和 `running_var`（运行方差）。这些统计量可在 `op_type.BatchNormalization.params` 下分别配置，设 `is_quantized: false` 可保留其浮点值。其他角色以模型中前端实际识别的参数为准。

| 字段 | 作用和取值 | 随仓 `base_config.json` 的权重和 bias 默认值 |
| --- | --- | --- |
| `is_quantized` | `true` 开启该参数角色的整数量化，`false` 关闭。 | `true` |
| `bitwidth` | 指定整数位宽，配置范围为 2 到 32 位。 | `8` |
| `signed` | `true` 选有符号 INT，`false` 选无符号 UINT。 | `true` |
| `is_symmetric` | `true` 使用对称标定，`false` 使用非对称标定。 | `true` |
| `per_channel_quantization` | `true` 在该算子支持的参数通道轴上逐通道设置量化参数，`false` 使用逐张量设置。 | `true` |

遇到 `UNKNOWN` 分组时，告警会给出 JSON2 可用的精确节点键。将对应规则合并到 `layer_name_config`，再检查该节点的实际量化状态。详见[用 JSON2 调整未知节点](#用-json2-调整未知节点)。

### 自定义参数

普通参数按前端识别的角色名精确匹配。Torch 中的 `bias1`、`mean_weight`、`var_weight` 不会按名称后缀自动归入 `bias` 或 `weight`。例如只关闭 `defaults.params.bias.is_quantized` 时，自动创建的 `bias1` 量化器仍可能开启。ONNX 使用图中识别出的语义角色，初始化器名为 `bias1` 的卷积偏置仍可对应 `bias`。

检查 `run.log` 的 `Other params` 和 `quantization_report.json` 的 `operators.<节点名>.sources.params.<角色>.is_quantized`。`frontend` 表示开关取自前端初值。仅关闭某个实际参数，可按参数持有者的名称在 JSON2 填写规则。

```json
{
  "layer_name_config": {
    "encoder.norm": {"params": {"bias1": {"is_quantized": false}}}
  }
}
```

### JSON1 类型规则示例

这份 JSON1 先关闭常见普通量化点，再为 Conv 启用 A16W8 和 bias 量化。未整数量化的输入使用 BF16 评估，输出使用缺省的 FP32。原生 GRU 单独设置为 16 位输入和输出、8 位权重，其余内部点继承适用的类型和全局配置，没有对应配置时保留实例初值。

```json
{
  "defaults": {
    "activations": {
      "is_input_quantized": false,
      "is_output_quantized": false,
      "unquantized_input_dtype": "bfloat16"
    },
    "params": {
      "weight": {"is_quantized": false, "bitwidth": 8},
      "bias": {"is_quantized": false}
    }
  },
  "op_type": {
    "Conv": {
      "is_input_quantized": true,
      "is_output_quantized": true,
      "input_bitwidth": 16,
      "output_bitwidth": 16,
      "params": {
        "weight": {"is_quantized": true},
        "bias": {"is_quantized": true}
      }
    }
  },
  "GRU_config": {
    "operator_config": {
      "input": {"bitwidth": 16},
      "output": {"bitwidth": 16},
      "weight_ih": {"bitwidth": 8},
      "weight_hh": {"bitwidth": 8}
    }
  }
}
```

已启用的普通 bias 按 JSON 中的位宽、符号和对称性校准。目标后端要求累加器 bias 网格时，开启 `defaults.bias_alignment.enabled`，位宽取自 `defaults.bias_alignment.bitwidth`，默认采用有符号对称 INT32。对齐需要有效的输入和权重整数 scale。权重有多个通道 scale 时，bias 网格须能容纳对应的通道 scale，通常设置为逐通道。缺少量化器或校准结果时，Torch 和 ONNX 会在写入编码前报告受影响的节点及原因。要为 Conv 保留浮点 bias，将 JSON1 的 `op_type.Conv.params.bias.is_quantized` 设为 `false`，并检查 JSON2 是否对对应节点另有设置。

### 普通激活粒度

输入和输出默认逐张量。对应端口启用整数量化且逐通道开关为 `true` 时，按该端口的轴分别校准 scale。轴从 0 开始编号，支持负轴，缺省为 `-1`（末轴）。NCHW 输入按通道量化时指定轴 `1`。

逐通道校准和评估要求已知秩及固定、正数的通道维度。Torch 从构造时的样例输入捕获端口形状，ONNX 从图和形状推断获取固定通道数。评估可改变其他维度，例如批大小，前提是模型接受该形状。原生 GRU/LSTM 的内部点仍用各自的配置。

逐通道普通激活可用于 Torch 和 ONNX 的 QuantSim 评估。测试这类配置时，在校准后的 QuantSim 上运行验证数据。标准导出和重载使用配套的 ONNX 和编译器 JSON，旧 AIMET 编码文件可以忽略。 [导出与恢复](export.md)

需要 RX 编译器制品时，将普通激活设为逐张量。两端导出发现逐通道普通激活时会报错。rx-mlir 中 Conv 和 MatMul 等算子的降低路径需要一个激活 scale。普通 bias 的累加器对齐也要求一个输入 scale。

### 未量化端口的浮点评估

`unquantized_input_dtype` 和 `unquantized_output_dtype` 只在 JSON1 的 `defaults.activations` 和 `op_type.<类型>` 中设置，分别接受 `"float32"`、`"float16"`、`"bfloat16"`，默认 `"float32"`。在 JSON1、JSON2 的整数量化开关生效后，未启用整数量化的浮点端口按设定格式做标准 cast，再转回原数据类型参与评估。算子内部使用原计算精度。

例如，在 `defaults.activations` 设 `"unquantized_input_dtype": "bfloat16"`，再在 `op_type.Add` 将同一字段设为 `"float32"`，即可让 Add 的浮点输入使用 FP32 规则，其余浮点输入继承 BF16。

Conv 仅启用 W8 权重时，在 `op_type.Conv` 关闭输入、输出的整数量化，并设置 `params.bias.is_quantized: false` 以保留浮点 bias。浮点端口可分别设为 BF16 输入和 FP32 输出。ONNX 的往返 cast 位于模拟评估图，导出的 ONNX 元数据记录舍入方式以供二文件重载。 [导出与恢复](export.md)

### 图规则与可选约束

| JSON1 字段 | 用途 |
| --- | --- |
| `supergroups` | 填写组合列表。每组的 `op_list` 给出至少两个算子类型，按生产者到消费者的顺序匹配数据流。命中时关闭组合内边的独立量化点。示例 `[{"op_list":["Conv","Relu"]}]`。省略、空列表及 `op_list: null` 均可用于留空。 |
| `model_input.is_input_quantized` | 设为 `true` 以请求整张模型的输入边界量化。省略子字段或将子字段设为 `null` 时沿用图默认处理。外层 `model_input` 可省略或写 `{}`。子字段显式写 `false` 会报错。 |
| `model_output.is_output_quantized` | 设为 `true` 以请求整张模型的输出边界量化。省略子字段或将子字段设为 `null` 时沿用图默认处理。外层 `model_output` 可省略或写 `{}`。子字段显式写 `false` 会报错。 |
| `supergroup_pass_list` | 在 ONNX PTQ 中按名称启用已注册的图处理，值为字符串列表，例如 `["LayerNormalization"]`。ONNX 遇到未知名称时告警并跳过该项。Torch 对所填名称告警并跳过。 |
| `op_type.<类型>.encoding_constraints` | 固定该类型输出的编码边界。填写对象时 `min` 给出有限下界，`max` 可选，给出时须为大于 `min` 的有限数值，省略时由校准确定上界。示例 `{"min":0.0,"max":1.0}`。 |
| `defaults.supported_kernels`、`op_type.<类型>.supported_kernels` | 声明供校验或自动混合精度搜索使用的候选组合。每项的 `activation` 描述激活，`param` 描述参数。全局候选需要两者，类型候选可以省略 `param`。手工 PTQ 的生效位宽由实际量化规则决定。 |

每个内核候选里的 `activation` 或 `param` 都包含 `bitwidth` 和 `dtype`。前者从 `4`、`8`、`16`、`32` 取值，后者用 `"int"` 或 `"float"`。例如 A8W8 整数候选可写为 `{"activation":{"bitwidth":8,"dtype":"int"},"param":{"bitwidth":8,"dtype":"int"}}`。这些可选约束省略时沿用前端处理。

## 节点覆盖配置

在 JSON2 的 `layer_name_config` 中使用准备后的完整 Torch 模块名或 ONNX 节点名。键可以是精确名称或通配模式。命中的规则按字段覆盖 JSON1，缺省字段继续继承。普通节点可用以下规则覆盖参数或关闭量化。 [通配符写法和匹配顺序](#使用通配符)

| JSON2 字段 | 作用 |
| --- | --- |
| `is_quantized` | `false` 关闭整个节点的量化。`true` 允许普通节点参与量化，即使其分组已关闭，具体端口和参数仍按各自的规则决定。省略或 `null` 继承上一级。 |
| `params.<角色>.is_quantized` | 单独开启或关闭指定参数角色。 |
| `weight_bitwidth`、`bias_bitwidth`、`param_bitwidth` | 分别覆盖权重、偏置和其他参数角色的整数位宽，取值与 JSON1 的参数 `bitwidth` 相同。 |
| `weight_signed`、`bias_signed`、`param_signed` | 分别覆盖权重、偏置和其他参数角色的符号，`true` 对应 INT，`false` 对应 UINT。 |
| `weight_symmetric`、`bias_symmetric`、`param_symmetric` | 分别设置权重、偏置和其他参数角色的标定方式，`true` 为对称，`false` 为非对称。 |
| `per_channel_quantization` | 覆盖权重粒度，`true` 为逐通道，`false` 为逐张量。偏置粒度可在 JSON1 对应类型或默认角色中设置。 |

同一条规则中，`is_quantized: false` 与显式开启输入、输出或参数的设置冲突。只想关闭某个参数时，用 `params.<角色>.is_quantized`。GRU 和 LSTM 节点也接受直接的 `is_quantized`，与旧的 `quantization_config.is_quantized` 同时填写时须一致。

下面的 JSON2 可与前面的 JSON1 示例配合使用。节点名按实际模型填写。

```json
{
  "layer_name_config": {
    "conv0": {"output_bitwidth": 8},
    "conv1": {"params": {"bias": {"is_quantized": false}}},
    "conv2": {"is_quantized": false},
    "gru0": {"operator_config": {"output": {"bitwidth": 8}}}
  }
}
```

应用后，`conv0` 的输出为 8 位，输入和权重分别继承 16 位和 8 位。`conv1` 保持 A16W8，bias 使用浮点。`conv2` 的浮点输入使用 BF16 舍入，输出沿用 FP32。`gru0` 的输出点改为 8 位，其他 GRU 的输出点为 16 位。

在 Torch 中用 `sim.model.named_modules()` 查询完整模块名。校准前应用 JSON2，再检查目标模块的 `input_quantizers`、`output_quantizers` 和 `param_quantizers` 中与例外规则对应的量化器。

两端的调用顺序见[配置运行示例](#运行并检查结果)。已有的 ONNX 入口 `create_onnx_ptq_sim()` 和 `run_onnx_ptq()` 也可通过 `node_override_config_file` 直接接收节点例外。

### 使用通配符

将包含 `*` 的模式写在 JSON2 的 `layer_name_config` 键中。模式区分大小写，匹配完整的 Torch 模块名或 ONNX 节点名。`*` 可以匹配零个或多个字符，也可以跨过名称中的 `.` 或 `/`。

| 模式 | 匹配范围 |
| --- | --- |
| `encoder.*` | 以 `encoder.` 开头的名称，例如 `encoder.0.relu`。 |
| `*conv` | 以 `conv` 结尾的名称，例如 `encoder.0.conv`。 |
| `*` | 所有接受该规则的实例名，可放在末尾作为兜底。 |

先检查精确名称是否有适用的设置，再按规则在文件中的顺序取第一条有适用设置的通配匹配。每次按名称匹配只选一条规则，缺省字段继续从 JSON1 继承。

假设 JSON1 已开启下列实例的输出量化，可用三条规则设置不同的输出位宽。

```json
{
  "layer_name_config": {
    "encoder.*": {"output_bitwidth": 16},
    "*": {"output_bitwidth": 8},
    "encoder.0.relu": {"output_bitwidth": 4}
  }
}
```

`encoder.0.relu` 命中精确名称，输出为 4 位。`encoder.1.relu` 命中先写的 `encoder.*`，输出为 16 位。`head.relu` 命中 `*`，输出为 8 位。三者的输出量化开关均由 JSON1 提供。 [核对命中的规则](#在模型中核对)

ONNX 将 MatMul 和 Add 规范化为 Linear 后，会分别按两个原节点名匹配。通配规则命中原 Add 名时，仍需使用该名称允许的字段，设置输入或参数会报错。 [规范化 Linear 的节点规则](#输入输出和参数)

### 共享张量与融合

新建模型时，保持网格的算子（例如 ReduceMax）默认关闭输出，计算算子（例如 Sub）默认开启数据输入。两侧省略开关时分别继承，JSON1 和 JSON2 仍可覆盖。重载旧制品时保留已保存的生产者网格绑定。

生产者输出和消费者输入分别继承自己的开关。以下规则适用于普通算子直接相连的数据端口。

| 上游输出 | 下游输入 | 前向行为 |
|---|---|---|
| 关 | 关 | 不执行整数 QDQ，仍按各端口的浮点格式舍入 |
| 开 | 关 | 下游收到上游量化后的值，入口不再量化 |
| 关 | 开 | 只在下游入口量化，其他分支可读取浮点值 |
| 开 | 开 | 兼容时可复用上游网格，格式不同则保留两次量化 |

在 ONNX RX PTQ 推理中，直接相连的两个普通整数端口即使保留各自的量化器，也可能只执行一次舍入。仅当两侧都使用不超过 16 位的逐张量最近舍入，格式、scale、零点、范围和冻结状态一致时，消费端才可直通。校准仍分别统计，导出保留两端编码，重载后重新判断。该优化不跨越 Concat、GRU、LSTM 或 Cast，不改变 Torch QAT。

关闭输出后，如果下游继承了开启的输入开关，ONNX 会给下游分配独立网格。构图阶段的临时开关冲突和规则处理结果可查 `debug.log`。检查 `quantization_report.json` 中的端口状态、`sources` 和 `shared_with`，并对照编码文件。规则应用时会检查内部连接所需的网格，校准和导出时还会检查这些连接的独立输入网格是否缺失或关闭。

Concat 各输入使用联合校准的网格，各生产者保留自己的输出网格。同步 scale 时不会通过 Concat 连接不同分支。分阶段加载 Torch 编码时，已冻结的相邻网格与本次加载的同组网格必须一致，冲突会在写回前报错。`allow_overwrite=True` 允许后续重新校准，`None` 保留原锁定状态，两者都会应用本次加载的值。

在 ONNX 图中，关闭一个消费者的输入量化只影响该消费者的端口。上游输出的舍入会反映在所有消费者收到的值里。需要不同网格的有效分支可以使用各自的输入量化点，例如同一张量分给做 BF16 输入舍入的 Add 和使用 A16 输入的 Conv。 [ONNX 共享输入](../explanation/onnx.md#共享输入与复合算子)

在 `supergroups` 命中的组合中，类型规则或节点规则对融合内端口提出的独立整数网格请求会报错。例如 JSON2 列表用 `null` 继承的类型级位宽请求也会被检查。组合外部的输入和输出可继续按对应端口配置。

## 普通算子分组

Torch、ONNX 共用 JSON1 的 `op_group`。这是量化配置的分组规则，不代表编译器实际分配的执行设备。

### 仅开启 TE，额外量化 Sigmoid

```json
{
  "op_group": {
    "TE": {"is_quantized": true},
    "VE": {"is_quantized": false}
  },
  "op_type": {
    "Sigmoid": {
      "is_input_quantized": true,
      "is_output_quantized": true,
      "output_signed": false
    }
  }
}
```

每组只配置 `is_quantized`。普通算子按字段从前端初值、`defaults`、`op_group`、`op_type` 到 JSON2 依次覆盖。

- `true` 允许量化，保留默认关闭的端口和参数。
- `false` 默认关闭本组所有可量化的数据输入、输出和参数。只修改位宽不会重新开启量化，请在类型或节点规则中显式打开需要的端口。
- `null` 或省略沿用上一级。

### 分组判定

| 对象 | 分组 | 处理方式 |
| --- | --- | --- |
| Conv、ConvTranspose | TE | 深度卷积除外。一般分组卷积仍属 TE |
| 深度卷积 | VE | 分组数大于 1 且等于输入通道数，支持输出通道倍增 |
| MatMul、Gemm、Linear | TE | 规范化后按实际算子类型读取规则 |
| 其他已识别的普通算子 | VE | 包括 Sigmoid、Tanh、Mul、Add、ReLU 等 |
| 无法判断的类型、非标准域节点和信息不足的分组卷积 | UNKNOWN | 给出告警，沿用前端初值和 defaults。op_type 和 JSON2 可继续覆盖 |
| 原生 GRU、LSTM | 不参与分组 | 整数 QuantSim 自动启用，内部点按算子类型和全局配置继承 |

Torch 从卷积模块读取分组数和输入通道数。ONNX 从 `group` 属性、权重形状和输入形状判断。单通道且分组数为 1 时视作普通卷积。分组数大于 1，且通道信息不足或与权重形状矛盾时，标为 UNKNOWN 并告警。

能安全融合的 MatMul 加常量 bias 会规范化为 Gemm，整组按 TE 处理一次。其他未融合的 Add 仍按 VE 处理。相邻算子的输入和输出可以分别启用或关闭；控制输入和融合内部端口沿用原有保护规则。

### 未知分组

TE 或 VE 的开关只作用在已识别的分组上。即使两组都关闭，`UNKNOWN` 节点仍可能按 `defaults` 或前端初值启用量化。请核对 `run.log` 中的未知分组告警和节点表。实际图中存在的自定义模块可能没有可靠的硬件分组，配置里拼错的算子名仍会触发校验错误。

例如 PyTorch FX 将模块展开后，保存其参数的对象可能只剩 `Module` 这一类型。参数按实际角色名配置，消费者的量化开关不改写参数持有者的规则。详见[普通参数字段](#普通参数字段)。

#### 用 JSON2 调整未知节点

每个 `UNKNOWN` 节点都会给出实际节点名、可单独设置的参数名和一段 JSON2 示例。按本次运行的提示填写，不要用类型名或参数完整路径代替节点名。Torch 使用准备后的模块路径，ONNX 使用规范化后的节点名，两端名称可能不同。

例如告警给出的节点名为 `encoder.norm`，要关闭整个节点，可将下面的规则合并到现有 JSON2 的 `layer_name_config` 里。

```json
{
  "layer_name_config": {
    "encoder.norm": {"is_quantized": false}
  }
}
```

只想关闭该节点的 `bias1` 时，将同名规则改为 `{"params": {"bias1": {"is_quantized": false}}}`。同一节点只保留一个键。精确名称优先于通配符，原先依赖通配符的其他设置应一并写入该节点的规则。

校准前可在 `run.json` 的 `config_check.unknown_nodes` 查询节点名、`json2_key` 和参数列表。校准后可在 `quantization_report.json` 的 `operators` 下核对该节点的 `match`、`status` 和 `params`。名字含字面星号时请使用示例给出的转义键。节点覆盖只改变启停或网格配置，分组仍为 `UNKNOWN`。

### 对齐与报告

`defaults.bias_alignment.enabled` 控制普通层的 bias 对齐。分组关闭时，相应 bias 默认不参与校准和对齐。如重新启用整数 bias 并要求对齐，还需开启输入和权重量化。未启用对齐时，整数 bias 沿用独立网格。无 bias 的 MatMul 不参与对齐。

普通节点的 `_rx_quantization_report` 包含 `op_group` 和 `sources`。例如某个端口因分组关闭时，可从来源路径看到 `op_group.VE.is_quantized`。ONNX 的 `run_onnx_ptq` 将该报告写入运行元数据。

### 循环层边界

循环层输入和输出属于激活，沿用 `defaults.activations`。线性分支、门控和乘积的内部网格属性继续从对应 `op_type` 继承。TE、VE 开关不改变这些内部点的启停和原生 bias 重缩放。内部量化点的启停和 Linear 输入限制见[循环层字段](#quantgru-和-quantlstm)。

### 归一化除零风险

归一化计算常用 `sqrt(方差 + epsilon)` 作分母。即使浮点分母始终为正，整数量化也可能在开方前丢失 `epsilon` 的贡献，或在开方后把很小的正数舍入为零，导致 `Div` 输出 `NaN` 或 `Inf`。

目标芯片支持 VE 浮点计算时，可按算子类型或具体节点关闭量化，无需修改整个 VE 组的默认开关 `op_group.VE.is_quantized`。

**按类型关闭**时，在 JSON1 的 `op_type` 中添加对应规则。下例关闭模型中所有 `Sqrt` 和 `Div` 的输入、输出量化。检查 JSON2 是否对个别节点重新启用了量化。

```json
{
  "op_type": {
    "Sqrt": {"is_input_quantized": false, "is_output_quantized": false},
    "Div": {"is_input_quantized": false, "is_output_quantized": false}
  }
}
```

**按节点关闭**适用于只有个别节点受影响的情况。对比浮点模型和量化模型中 `Sqrt` 的输入、输出以及 `Div` 的第二个输入，定位非零值变为零的位置。在 JSON2 的 `layer_name_config` 中按精确节点名将对应算子的 `is_quantized` 设为 `false`。

调整后重新校准，用相同输入复测，确认浮点模型中非零的分母在量化模型中仍为非零，且输出均为有限值。

当前工具不会自动抬高分母。评估数值风险时，注意区分浮点模型已有的零值和量化引入的零值。

## 校准与转换设置

在 [base_config.json](../../examples/config/base_config.json) 的 `defaults` 下填写整网策略。显式 API 参数优先于 JSON1，省略或 `null` 使用下一优先级，布尔值 `false` 明确关闭。即使关闭某一步，也会校验该块内的参数。请勿把策略放到 `op_type` 或 JSON2。

| JSON1 字段 | 新入口默认值 | 用途 |
| --- | --- | --- |
| `defaults.calibration.method` | `percentile` | 可选 `min_max`、`tf_enhanced`，也接受 `min_max` 的别名 `tf`。 |
| `defaults.calibration.percentile_value` | 99.99 | 仅百分位校准生效，范围 50 到 100。 |
| `defaults.power_of_2.enabled` | true | 全部校准成功后转换整数网格，包括启用的原生循环层。 |
| `defaults.power_of_2.method` | `cover_range` | 也可选 `round`。 |
| `defaults.power_of_2.tolerance` | 0.02 | 有限非负数，仅 `cover_range` 使用。 |
| `defaults.bias_alignment.enabled` | true | 按最终输入和权重 scale 的乘积对齐普通层及原生 GRU/LSTM 两路 Linear 的 bias。关闭后沿用独立网格。 |
| `defaults.bias_alignment.bitwidth` | 32 | 对齐后的有符号位宽，范围 2 到 32。独立校准使用 `defaults.params.bias.bitwidth`。 |

早期嵌套写法 `defaults.calibration.percentile` 仍可读取，运行报告统一输出 `percentile_value`。旧顶层 `calibration.scheme`、`calibration.percentile_value` 和顶层 Po2、bias 块按字段迁移。新旧有效值冲突时请删除重复设置或统一取值。原 Torch v2 构造器仍默认 `min_max`。旧 ONNX PTQ 构造器默认使用百分位 99.99。
两端新构造器接受 `quant_scheme` 和 `percentile_value`。整模型 `compute_encodings` 及 `run_onnx_ptq` 支持 `enable_po2`、`po2_method`、`po2_tolerance`、`align_bias_scale`、`bias_bitwidth`。

## 校准和 Power-of-2

### 整模型校准

调用示例和返回值见 [整模型 API](api.md#校准并检查结果)。

`compute_encodings` 只遍历一次校准样本。工具先验证生效规则，再校准启用的量化器，包括普通层 bias。开启 Po2 时转换整数网格，随后按需用最终输入和权重的 scale 对齐 bias。返回后可直接评估、微调或导出。导出和重载不会再次转换。

| `power_of_2.enabled` | `bias_alignment.enabled` | 已量化普通层 bias 的最终网格 |
| --- | --- | --- |
| false | false | 独立校准网格 |
| true | false | 独立的 Po2 网格 |
| false | true | 仿射输入和权重 scale 的乘积 |
| true | true | 转换后输入和权重 scale 的乘积 |

`report["effective_config"]` 给出三个整网策略块，`report["stages"]` 记录执行顺序和跳过原因。`report["po2"]` 和 `report["bias_align"]` 返回转换报告，跳过时为 `None`。查看具体节点的字段来源可参考[在模型中核对](#在模型中核对)。

如需比较精度，在同一次调用中传入 `on_stage_end(stage, sim)`。回调用单独验证集只读评估 `ptq` 和可选的 `po2`。两项转换都启用时，工具在 PTQ 评估前临时对齐 bias，评估后恢复独立网格，再转换和最终对齐。转换失败会回滚至本轮校准后的状态。校准中断后需重新完整校准再导出。

### 分阶段校准与手动转换

单层、局部或分阶段流程仍可使用 Torch 的 `aimet_torch.v2.nn.compute_encodings(sim.model)` 上下文或 ONNX 的 `sim.compute_encodings(feeds)`。这些接口只校准。所有目标量化器准备好后，调用方可以手动执行 `apply_power_of_2_workflow` 和 bias 对齐。已使用上述整模型入口时无需重复调用。

### Po2 参数

`defaults.power_of_2.method` 和 `tolerance` 同时控制普通量化器与原生 GRU/LSTM，默认分别为 `"cover_range"` 和 `0.02`。它们只控制 Po2 转换。

| 参数 | 取值与行为 |
| --- | --- |
| `method="cover_range"` | 当校准网格跨度与最近的 2 的幂的相对差小于容差时，scale 取最接近的 2 的幂；否则向上取整到 2 的幂 |
| `method="round"` | scale 取最接近的 2 的幂，不使用容差判断；仍校验 `tolerance` 的合法性 |
| `tolerance` | 有限非负数，`0.02` 表示 2%；设为 `0.0` 可关闭接近幂次时的容差分支。GRU 要求非零值在 C++ float32 中可表示 |

原生算子保留各自的位宽、对称性和范围构造规则；内部 bias 仍按各自的安全范围及
余量规则处理，不能据此认为 `round` 会对内部 bias 无条件就近取整。

全局工作流显式使用自己的 `method`、`tolerance`，覆盖循环层原先的 Po2 策略，
包括已启用 Po2 的循环层。单独使用循环算子时，调用
`gru.enable_po2(method=..., tolerance=...)` 或 `lstm.enable_po2(method=..., tolerance=...)`；
省略的参数继承该实例当前策略，显式参数覆盖当前值。

原生层重复应用已经生效的相同策略保持编码不变；改变策略时从保留的原始校准来源重新
计算。若参数已锁定或缺少所需来源，会在应用原生转换前拒绝该请求。公共编译器编码
不保存校准统计或策略来源；若导入的编码不能提供改变策略所需的原始范围，需要
重新校准。原生独立参数文件及 pickle 保留策略配置。整网的不同策略对照应分别从同一份 Po2 转换前的
校准状态开始，或用相同数据重新校准：普通量化器转换会覆盖当前网格，不能在已转换
的模型上连续改变参数来代替独立消融实验。

自定义策略要求匹配的 GRU / LSTM 算子包。旧包若不能应用这些参数，工作流会明确
报错；升级 LSTM 时需要同时更新 Python 包和原生扩展，不能只替换 Python 文件。

PyTorch 工作流分别处理普通 AIMET 量化器与原生 QuantGRU/QuantLSTM。模型只有原生
循环层时，普通量化器列表可以为空，仍会执行原生 Po2，并同步、验证实际生效的编码。
校准缺失、非法 scale 或算子参数锁阻止转换时会抛出异常；FX 图中明确为非 Tensor
常量的输入槽不要求校准。Po2 工作流验证普通量化器和原生编码并生成比较报告。
启用 bias 对齐时，整模型入口在 Po2 转换后自动对齐。

Torch 的 `report["po2"]["verification"]` 中，`generic` 记录普通量化器数量，
`native` 记录原生模块数量和编码验证结果。各分支的 `status` 为 `verified` 或
`not_applicable`；没有启用的量化目标时，总状态为 `not_applicable`。
原生模块的结果还记录当前 `po2_method`、`po2_tolerance`；实际 scale 是否为
2 的幂由独立的编码校验确认，这两个配置字段不用于推断导入编码的历史来源。
`all_power_of_2` 保留原有布尔兼容行为，无目标时仍为 `True`，不表示实际验证过模型。

### Conv/Linear bias 对齐的范围检查

`align_bias_scale(sim.model)` 在 PyTorch 中
实际将已校准 Conv/Linear 的 bias 量化器设为指定的有符号位宽（默认 32），并使用精确的
`Sb = Sx * Sw`。对齐前逐通道检查当前 bias 的整数码是否可表示。显式请求 16 位但范围
不足、32 位仍溢出、scale 小于量化器下限或通道布局不兼容时抛出 `ValueError`。
两端跳过关闭 bias 量化的层。对已启用整数 bias 的层，若输入或权重量化关闭、网格不是整数型，
或所需量化器尚未校准，对齐会在修改任何 bias 前列出受影响的节点和原因。

支持标量输入 scale，以及逐张量或与输出通道一一对应的权重/bias scale。目标后端需要支持
所选 bias 位宽；不能仅修改元数据而让部署继续按 bias16 执行。对齐只检查当前参数，QAT
期间仍应监测固定编码下的参数饱和；重复调用不会改变已经对齐的网格。

原生 QuantGRU/QuantLSTM 在生成内部网格时执行同一对齐策略。单独调用普通层
`align_bias_scale` 不会改动这些原生参数。整网校准的 `align_bias_scale` 和
`bias_bitwidth` 参数优先于 JSON 设置，详见 [Bias 编码差异](../explanation/bias.md#bias-编码差异)。

## QuantGRU 和 QuantLSTM

整数 QuantSim 自动启用原生 GRU 和 LSTM，通常可以省略整个 `GRU_config` 和 `LSTM_config`。只有需要修改个别点时，才在 `operator_config` 中写出相应的字段。

JSON2 的 `layer_name_config` 可以覆盖单个实例。例如设置 `operator_config.cell_state.bitwidth` 只改变该 LSTM 的状态位宽。命名规则优先于 JSON1 的原生类型配置、算子类型及全局默认值。

即使完全省略 `GRU_config`、`LSTM_config` 或其中的 `operator_config`，也会从可匹配的 `defaults` 和 `op_type` 生成原生网格设置。显式原生类型配置优先于这些继承值，JSON2 节点规则最后覆盖。

迁移旧的稀疏配置时，若过去依赖省略字段保留原生初值，现在请显式写出需要固定的值。没有上级设置的字段仍保留前端初值。

| 原生 `operator_config` 量化点 | JSON1 中的继承来源 |
| --- | --- |
| 层输入 `input`、输出 `output` | `op_type.GRU` 或 `op_type.LSTM` 对应端口，回退到 `defaults.activations` |
| `weight_ih_linear`、`weight_hh_linear` | `op_type.Gemm.output_*` |
| `weight_ih`、`weight_hh` 和两组 bias | `op_type.Gemm.params.weight` 或 `bias`，回退到 `defaults.params` 对应角色 |
| GRU 重置门、更新门和 LSTM 输入门、遗忘门、输出门 | `op_type.Sigmoid.input_*` 或 `output_*` |
| GRU 候选隐藏状态、LSTM 候选细胞状态 | `op_type.Tanh.input_*` 或 `output_*` |
| LSTM `cell_tanh_output` | `op_type.Tanh.output_*` |
| GRU `mul_reset_hidden`、`mul_old_contribution`、`mul_new_contribution` | `op_type.Mul.output_*` |
| LSTM `cell_state` | 直接继承 `defaults.activations` 的 `output_bitwidth`、`output_signed` 和 `output_symmetric`。未设置的属性保留原生初值 |

激活点的 `bitwidth`、`signed`、`is_symmetric` 分别对应端口的 `*_bitwidth`、`*_signed`、`*_symmetric`。按字段从 `defaults.activations`、`op_type`、原生量化点到 JSON2 依次覆盖。单输入激活取端口列表第 0 项。例如设置 `op_type.Sigmoid.output_signed` 为 `false`，普通 Sigmoid 和采用继承的循环层门输出都使用 UINT。

整层启用量化时，`Linear_ih` 始终使用量化输入。设置 `defaults.activations.is_input_quantized=false`
或 `operator_config.input.is_quantized=false` 仍保留循环层的输入网格及相邻网格共享。
量化报告在输入点记录 `requested_is_quantized=false` 和实际生效的 `is_quantized=true`。
关闭整个循环层的量化后，输入随该层走浮点路径。

`operator_config.output.is_quantized=false` 时，序列输出、最终隐藏状态和 GRU 直接反馈支路
保留 FP32。只有进入 `Linear_hh` 的副本按隐藏状态网格量化。导出时该网格放在
`internal_ops.linear_hh_input`，双向层的反向网格放在 `internal_ops_reverse.linear_hh_input`。
开启输出量化时直接复用已量化的隐藏状态，无需额外的入口编码。

量化层的可选点有关闭项时使用混合前向。两路 Linear 使用 FP32 承载量化码值，
按各自的输入、权重、bias 和输出网格进行零点补偿、bias 对齐、重缩放和饱和。
门和状态更新用 FP32 标准公式，只在开启的边界执行 QDQ。CUDA QAT 采用独立反向接口，
真实激活值用于求导，饱和掩码只截断经过对应量化点的梯度。关闭 output 时，
Linear_hh 入口的掩码不会截断 GRU 的直接反馈梯度。

校准时跳过框架默认补零的初始隐藏状态和 LSTM 初始 Cell 状态。显式传入的初态（包括全零张量）
与各时间步实际产生的状态都参与统计。LSTM 的 `cell_state` 单独统计 scale 和零点。
修改 `op_type.LSTM.output_bitwidth` 仅影响隐藏输出。示例 JSON2 还会将 `lstms.0` 的状态位宽覆盖为 16 位。

权重和独立 bias 的 `granularity` 按对应参数的 `per_channel_quantization` 选择逐通道或逐张量，逐门请显式填 `per_gate`。普通算子的启停开关和激活逐通道配置不应用到原生内部量化点。

启用 `defaults.bias_alignment` 后，原生 GRU/LSTM 仍收集 bias 统计。最终两路均使用
`defaults.bias_alignment.bitwidth`（默认 INT32），有符号、零点为 0。每个方向按通道计算
`Sb_ih[c] = Sx * Sw_ih[c]` 和 `Sb_hh[c] = Sh * Sw_hh[c]`。关闭 output 时，Sh 取自
`linear_hh_input`。Po2 转换或相邻网格共享改变输入或权重 scale 时，重新计算对应乘积。
若当前 bias 码超出配置范围，校准报错。QAT 使用固定编码，训练期间仍需监测饱和。
关闭 `defaults.bias_alignment.enabled` 后，两路使用同一份 `operator_config.bias` 位宽和粒度，
按各自的统计分别计算 scale。字段优先级从高到低为 JSON2 命名节点、循环层类型、
`op_type.Gemm.params.bias` 和 `defaults.params.bias`。例如下面的配置让两路 bias
均按 16 位逐门校准，保留两路权重的独立设置。

```json
{
  "defaults": {"bias_alignment": {"enabled": false}},
  "GRU_config": {
    "operator_config": {
      "weight_ih": {"bitwidth": 8},
      "weight_hh": {"bitwidth": 16},
      "bias": {"bitwidth": 16, "granularity": "per_gate"}
    }
  }
}
```

LSTM 使用同样的 `bias` 配置。部署时应选择目标硬件和编译器支持的权重组合。

### 混合编码的保存与恢复

加载阶段编码前，请先对模型应用保存时的点位配置。加载会校验门、状态和
Linear 网格，检查两个方向的参数数量和输入输出摘要。缺失门编码不会自动关闭该门。
直接调用 `load_bitwidth_config` 和 QuantSim 均支持点位开关。

带偏置的 GRU/LSTM 在 Torch 阶段编码和编译器 JSON 中都使用单条 `<模块名>.bias`。
每个方向按输入偏置、循环偏置的顺序拼接。临时拆分为 `.bias_ih` 和 `.bias_hh` 的文件
无法直接加载，请用原始模型和统一配置重新生成。原生参数包仍保存两个物理偏置。

混合阶段编码默认锁定。以 `allow_overwrite=True` 恢复后可执行 Po2 转换。
转换依据保存的 affine 网格覆盖范围。独立 bias 的 scale 向上取整到二次幂，对齐 bias 使用转换后的乘积。
若要依据原始数据重新估计范围，请先重置并重新校准。

### 整层字段

| `quantization_config` 字段 | 作用和取值 | 示例配置 |
| --- | --- | --- |
| `power_of_2.enabled` | `null` 跟随整网转换。显式 `true` 在原生校准时使用 Po2，`false` 在原生校准时保留仿射网格。 | 省略，继承全局策略 |
| `power_of_2.method` | 继承全局策略，可选 `cover_range` 或 `round`。 | 省略，继承全局策略 |
| `power_of_2.tolerance` | 继承全局相对容差，须为有限非负数，仅 `cover_range` 使用。 | 省略，继承全局策略 |

GRU 和 LSTM 使用相同的写法。

```json
{
  "quantization_config": {
    "power_of_2": {
      "enabled": null,
      "method": null,
      "tolerance": null
    }
  }
}
```

使用随仓配置时，只需修改 `defaults.power_of_2`。整模型入口先完成仿射校准，再统一转换，回调可读取转换前的 PTQ 状态。旧底层校准接口不触发整网转换。
显式原生设置只影响校准阶段，开启整网转换后仍按全局策略转换所有已启用层。直接用原生模块的 `load_bitwidth_config` 读取 JSON1 时，没有后续整网步骤，继承的 Po2 在原生校准时生效。
旧字段 `scale_mode` 的 `affine` 和 `pot2` 分别对应 `enabled` 为 `false` 和 `true`。旧 `po2_method`、`po2_tolerance` 对应新块下的 `method`、`tolerance`。新旧值冲突时请删除旧字段或统一取值。

### 量化点属性

`operator_config` 以量化点名称为键。普通层的 A16W8 位宽设置作用于普通网格。原生层用下列量化点分别设置内部激活、权重和 bias。

| 属性 | 作用和范围 |
| --- | --- |
| `bitwidth` | 指定该点的整数位宽，随仓配置的原生点默认使用 `8` 位。GRU 接受 1 到 32 位配置，组合及可表示范围由原生算子校验。LSTM 的有符号点支持 1 到 32 位，无符号点支持 1 到 31 位，有符号对称点及权重、bias 从 2 位起。 |
| `is_symmetric` | `true` 使用对称标定，`false` 使用非对称标定。随仓配置的原生激活点采用对称标定。GRU 的权重和 bias 要求 `true`。LSTM 的参数固定为有符号对称，只提供位宽和粒度属性。 |
| `signed` | `true` 使用 INT，`false` 使用 UINT。旧 `is_unsigned` 按相反含义兼容读取。两个字段同时填写时必须互为反值。 |
| `granularity`（GRU 和 LSTM） | 用于 `weight_ih`、`weight_hh`、`bias`。`per_tensor` 为每个物理参数共用一个 scale，`per_gate` 为每个门一个 scale，`per_channel` 为每个输出通道一个 scale。GRU 仍接受 `quantization_granularity` 和对应大写值。 |

每个方向的 `per_gate` 分组分别有 3 个（GRU）或 4 个（LSTM）scale。`per_channel` 按门展开到每组的隐藏输出通道。原生激活点使用逐张量网格。

### GRU 和 LSTM 共用的量化点

| 字段 | 对应的张量 |
| --- | --- |
| `input` | 当前时间步所用的输入序列数据。 |
| `output` | 每个时间步输出的隐藏状态。 |
| `weight_ih` | 输入线性分支的权重。 |
| `weight_hh` | 隐藏状态线性分支的循环权重。 |
| `bias` | 两路线性分支共用的偏置配置。对齐开启时，以 `defaults.bias_alignment` 为准。 |
| `weight_ih_linear` | 输入序列经过输入权重的线性分支输出。 |
| `weight_hh_linear` | 上一时刻隐藏状态经过循环权重的线性分支输出。 |

### GRU 专用量化点

| 字段 | 对应的张量 |
| --- | --- |
| `reset_gate_input`、`reset_gate_output` | 重置门的 sigmoid 输入和输出。 |
| `update_gate_input`、`update_gate_output` | 更新门的 sigmoid 输入和输出。 |
| `new_gate_input`、`new_gate_output` | 候选隐藏状态的 tanh 输入和输出。 |
| `mul_reset_hidden` | 重置门与隐藏线性分支结果的乘积。 |
| `mul_old_contribution` | 更新门与上一时刻隐藏状态的乘积。 |
| `mul_new_contribution` | 候选隐藏状态对新隐藏状态的贡献，即 `(1 - 更新门) × 候选隐藏状态`。 |

### LSTM 专用量化点

| 字段 | 对应的张量 |
| --- | --- |
| `input_gate_input`、`input_gate_output` | 输入门的 sigmoid 输入和输出。 |
| `forget_gate_input`、`forget_gate_output` | 遗忘门的 sigmoid 输入和输出。 |
| `cell_gate_input`、`cell_gate_output` | 候选细胞状态的 tanh 输入和输出。 |
| `output_gate_input`、`output_gate_output` | 输出门的 sigmoid 输入和输出。 |
| `cell_state` | 每个时间步更新后的细胞状态。 |
| `cell_tanh_output` | 细胞状态的 tanh 输出，用于与输出门相乘。 |

### 兼容旧原生配方

旧 JSON2 顶层同名的原生类型块仍可读取。两份文件的显式类型规则按字段合并，同字段异值在应用前报错，命名例外在类型规则通过检查后覆盖。旧 GRU 的 `default_config` 及旧 LSTM 的 `use_quantization`、`quant_config` 兼容读取并提示迁移。LSTM 的旧 `quant_config` 可为内嵌对象、JSON 字符串或文件路径，相对路径以当前工作目录解析。原生模块独立使用时可通过各自的 `load_bitwidth_config` 加载配置。

| 旧字段 | 兼容含义 |
| --- | --- |
| GRU `default_config.disable_quantization` | 取反后等于 `quantization_config.is_quantized`。 |
| GRU `default_config.use_po2_scale`、`default_config.use_pot2_scale` | 迁到 `quantization_config.power_of_2.enabled`。两个旧别名同时出现时须一致。旧 `po2_method`、`po2_tolerance` 迁到同一块的 `method`、`tolerance`。 |
| GRU 点位 `W`、`R`、`x`、`h` | 依次对应 `weight_ih`、`weight_hh`、`input`、`output`。别名归一后的同字段异值会报冲突。 |
| 已移除的 `bias_ih`、`bias_hh`、`bw`、`br` | 请只填写 `operator_config.bias`。即使两路配置相同，旧键也会报错。 |
| LSTM 块内的旧 `use_quantization` | 移到 `quantization_config.is_quantized`。 |
| LSTM `quant_config.schema_version`、`quant_config.operators` | 兼容对象中的可选版本字段接受 `1`，量化点写在旧 `operators` 对象里。迁移时将点位移到 `operator_config`，将缩放与 Po2 字段移到 `quantization_config`。新结构由原生接口处理 schema 版本。 |

### 仅量化选定类型和 GRU

整数 QuantSim 默认启用原生循环层。兼容旧配方时仍可用 `quantization_config.is_quantized` 对整层显式覆盖。旧的 `use_quantization` 同义，两者同时填写时取值必须相同。Python 模块属性仍为 `use_quantization`。

## 静态 MatMul 的角色配置

JSON1 的 `op_type` 使用归一化后的算子类型。Torch 静态 MatMul 转成 Linear 后用
`op_type.Gemm`。ONNX 保留 MatMul 时用 `op_type.MatMul`，转成 Gemm 时用
`op_type.Gemm`。识别出的静态权重由 `params.weight` 的生效规则控制。

对于 ONNX 的 `MatMul(W, X)`，当 `W` 是直接连接的静态矩阵 initializer、`X` 是动态输入时，原图仍执行 `W @ X`。左权重的逐通道轴是倒数第二轴，对应输出行。JSON2 的 `input_bitwidth: [8, 16]` 可按原图端口 0、1 分别设置 W8、A16。`input_signed` 列表同样按原图端口映射。显式 `weight_bitwidth`、`weight_signed` 优先于端口 0 的同类设置。启用对应权重和输入量化后，W8 写入编译器 JSON 的 `param_encodings[W]`，右侧 A16 写入节点的激活输入 1。

启用权重量化时，工具从原始浮点权重计算编码，已有锁定编码则直接复用。
校准前向使用量化再反量化（QDQ）后的权重收集激活范围。
关闭权重量化时，校准和评估都使用原始浮点权重。

## 分阶段量化

按算子类型逐轮启用量化时，可只用 JSON1，见[分阶段量化训练](../guides/pytorch.md#8-分阶段量化训练)。

每个模型根据自身结构与精度评估维护阶段划分、配置、校准数据、权重和评估结果。
使用 `StagedQuantizationManager` 时，在各阶段的 `node_override_config_file` 指定 JSON2。
该路径相对于阶段配置文件所在目录。调用 `prepare_stage(..., apply_node_overrides=False)`
可跳过该阶段的节点覆盖。
新阶段可通过 `load_quantizer_encodings(..., allow_overwrite=False)` 锁定已确认的编码，
避免后续校准覆盖。保存、筛选和精确网格恢复规则见
[分阶段编码保存与恢复](export.md#分阶段编码保存与恢复)。

## 配置校验与生效记录

开关使用 JSON 布尔值 `true`、`false`，JSON1 的普通开关也支持旧字符串 `"True"`、`"False"`。

读取 JSON1 和 JSON2 时会检查已识别字段的结构和取值。无效的浮点端口 dtype、布尔值、位宽、候选内核 dtype 和循环量化策略枚举会报错，异常指出配置来源、字段路径和错误值。JSON2 的普通覆盖、循环层通用策略和量化点的通用取值在匹配节点前校验。依赖 GRU 或 LSTM 类型的量化点约束在匹配时校验。

普通字段省略或设为 `null` 时继承上一级。加载配置时先校验字段，再匹配图中的算子与节点。未知字段即使值为 `null`、所属节点未命中，也会报错。旧版明确支持迁移的字段保留兼容提示。

| 情况 | 处理方式 |
| --- | --- |
| JSON1 算子名拼错，如 `op_type.Ad1d` | 停止加载并提示相近的合法名称 `Add`。算子名区分大小写 |
| JSON1 或 JSON2 字段拼错，如 `output_bitwdith` | 停止加载并建议改为 `output_bitwidth`。同一份 JSON2 内的其他修改也不生效 |
| JSON 语法错误、重复键、值类型或范围错误、配置冲突 | 停止加载，修正后再执行 |
| 合法的 `Add` 在当前模型中未出现 | 告警，保留其他规则 |
| JSON2 节点名或通配符未命中，或端口下标不适用 | 告警，跳过该项。核对准备或规范化后的节点名和输入位置 |

校准前，终端和 `run.log` 分别列出 JSON1 的 `op_type`、JSON2 的 `layer_name_config` 规则总数与匹配数，并汇总未匹配、实际覆盖节点数、告警和错误。一条通配规则即使匹配多个节点，也只算一条规则。多个规则命中同一节点时，最终覆盖仍按精确名优先和首条有效通配规则执行。
配置错误和告警可在终端、`run.log` 和 `debug.log` 查阅。加载失败时遇到第一个错误即停止，不会尝试校准。查看 `run.json` 的 `config_check` 可获取检查结果和未匹配名称，完整诊断见 `debug.log`。

在 `run.log` 查阅步骤、逐算子表格、转换统计及重载差异，`debug.log` 保留节点命中、AIMET 诊断和完整异常堆栈。通过 `quantization_report.json` 的 `operators` 查看生效配置、来源及每通道 scale 和零点。配置快照和制品校验值记录在 `run.json`。详见[运行日志](runtime.md#逐算子量化报告)和[校准前检查](#在模型中核对)。

## 在模型中核对

使用模型和样例输入创建 QuantSim 并应用配置后，校准前可查看 只读诊断报告。先列出实例名和 `type`，再用目标实例名查看其设置。

```python
from pprint import pprint

# sim 是当前流程已创建的 QuantSim
report = sim.model._rx_quantization_report  # PyTorch
# ONNX 路径将上一行替换为 report = sim._rx_quantization_report

for name, node in report.items():
    print(name, node["type"])

pprint(report["0"])  # 换成模型中的实际名称
```

普通节点的 `match` 是命中的 JSON2 键，`inputs` 和 `outputs` 记录端口设置，`params` 按角色列出参数设置。ONNX 输入端口按 `index` 核对，PyTorch 输入端口按列表位置读取。上面的示例中，`0` 的 `outputs[0]` 应显示 `is_quantized=True` 和 `bitwidth=8`。

原生循环层使用 `is_quantized` 查看整层开关，使用 `config` 查看合并后的显式设置。遇到规则未命中的告警，先核对报告中的实例名或 `type`。 [普通激活字段](#普通激活字段) · [原生循环层字段](#quantgru-和-quantlstm)

在 `run.log` 查找节点名查看实际量化格式，`quantization_report.json` 的 `operators` 保存完整配置和字段来源。`debug.log` 中的 `quantization_config_match` 记录命中的 JSON2 规则。ONNX 的 `run_onnx_ptq` 还会在 `.meta.json` 中保存 `quantization_report`。 [配置校验与生效记录](#配置校验与生效记录)

## 常用算子填写示例

[Conv](#conv) · [Gemm](#gemm) · [MatMul](#matmul) · [Add](#add) · [Mul](#mul) · [Sigmoid](#sigmoid) · [Tanh](#tanh) · [GRU](#gru) · [LSTM](#lstm)

以下每段都是合法的 JSON1 对象。要沿用随仓策略，请把示例中需要的子项合并到已有的同名对象中。比如修改 Conv 时在现有 `op_type` 下添加 `Conv`，保留 `Sigmoid` 等其他规则。不要重复写顶层键。单独用一个片段作为文件时，未出现的字段回退到内置设置，不会自动读取示例文件。

### Conv

将卷积的输入和输出设为 16 位，权重用 8 位逐通道量化，bias 保持浮点。只想关闭一个卷积的 bias 时，改用 [JSON2](#节点覆盖配置)。

```json
{
  "op_type": {
    "Conv": {
      "is_input_quantized": true,
      "is_output_quantized": true,
      "input_bitwidth": 16,
      "output_bitwidth": 16,
      "params": {
        "weight": {"is_quantized": true, "bitwidth": 8, "per_channel_quantization": true},
        "bias": {"is_quantized": false}
      }
    }
  }
}
```

### Gemm

PyTorch Linear 和归一化后的 ONNX Gemm 使用同一配置键。下面显式启用输入、权重和 bias 的整数量化。bias 先按 8 位独立校准，启用全局对齐后使用 `defaults.bias_alignment.bitwidth`。Gemm 参数位宽也会传给采用继承的原生循环层。

```json
{
  "op_type": {
    "Gemm": {
      "is_input_quantized": true,
      "input_bitwidth": 8,
      "params": {
        "weight": {"is_quantized": true, "bitwidth": 8},
        "bias": {"is_quantized": true, "bitwidth": 8}
      }
    }
  }
}
```

### MatMul

两个动态输入按原端口顺序分别使用 8 位和 16 位。若第二个输入是静态权重，在 `params.weight` 中设置位宽。MatMul 与常量偏置已合并为 Gemm 时改用上面的 Gemm 规则。详见[静态矩阵的角色](#静态-matmul-的角色配置)。

```json
{
  "op_type": {
    "MatMul": {
      "is_input_quantized": true,
      "input_bitwidth": [8, 16]
    }
  }
}
```

### Add

在残差相加时让第一路输入使用 16 位，第二路沿用上一级位宽。此规则只作用于独立的 Add。

```json
{
  "op_type": {
    "Add": {"is_input_quantized": true, "input_bitwidth": [16, null]}
  }
}
```

### Mul

将乘积输出设为 16 位。GRU 的三个内部乘积继承这里的输出位宽，普通 Mul 的开关只控制普通节点。

```json
{
  "op_type": {
    "Mul": {"is_output_quantized": true, "output_bitwidth": 16}
  }
}
```

### Sigmoid

Sigmoid 输出在 0 到 1 之间，采用无符号 8 位。下面同时为普通 Sigmoid 开启两个端口，即使 VE 组关闭也生效。原生循环层的 Sigmoid 门继承输出的位宽和符号。

```json
{
  "op_type": {
    "Sigmoid": {
      "is_input_quantized": true,
      "is_output_quantized": true,
      "output_bitwidth": 8,
      "output_signed": false
    }
  }
}
```

### Tanh

Tanh 输出包含负值，采用有符号对称 8 位。该输出规则也适用于 GRU 和 LSTM 的候选状态及 LSTM 的 `cell_tanh_output`。

```json
{
  "op_type": {
    "Tanh": {"is_output_quantized": true, "output_bitwidth": 8, "output_signed": true, "output_symmetric": true}
  }
}
```

### GRU

在 JSON1 顶层写 `GRU_config`。下面只改两组权重的粒度和更新门输出的位宽。其余门按对应激活算子的规则量化。

```json
{
  "GRU_config": {
    "operator_config": {
      "weight_ih": {"granularity": "per_gate"},
      "weight_hh": {"granularity": "per_gate"},
      "update_gate_output": {"bitwidth": 8, "signed": false}
    }
  }
}
```

### LSTM

在 JSON1 顶层写 `LSTM_config`。将细胞状态单独设为有符号 16 位，其他点继续继承。随附 JSON2 会对指定实例覆盖该点，检查效果时同时核对节点配置。

```json
{
  "LSTM_config": {
    "operator_config": {
      "cell_state": {"bitwidth": 16, "signed": true, "is_symmetric": true}
    }
  }
}
```

完整点名、原生参数限制和旧字段迁移见[循环层配置](#quantgru-和-quantlstm)。

### 设置类型规则和节点例外

[常用算子填写示例](#常用算子填写示例)覆盖 Conv、Gemm、MatMul、Add、Mul、Sigmoid、Tanh、GRU 和 LSTM。

假设模型有多个带独立浮点输出的 ReLU。PyTorch 的 `torch.nn.ReLU` 映射为 `Relu`，ONNX 节点的 `op_type` 为 `Relu`。两条路径都在 `base_config.json` 中为这类算子的输出启用 16 位量化。

```json
{
  "op_type": {
    "Relu": {
      "is_output_quantized": true,
      "output_bitwidth": 16
    }
  }
}
```

要将一个实例的输出改为 8 位，在 `node_override_config.json` 中填写它的实际名称。下面假设 PyTorch 准备后的模块全名或 ONNX 节点的 `name` 为 `encoder_relu`。

```json
{
  "layer_name_config": {
    "encoder_relu": {
      "output_bitwidth": 8
    }
  }
}
```

按配置加载方式调用时，将示例路径替换为上面这两份文件的实际路径。`encoder_relu` 的输出沿用 JSON1 的量化开关，位宽取 JSON2 的 8。其他 `Relu` 输出采用 JSON1 的 16 位设置。 [配置加载方式](#节点覆盖配置) · [Conv 和原生 GRU 示例](#json1-类型规则示例)

按名称批量覆盖多个实例时，可在 JSON2 中用 `encoder.*` 或 `*conv` 作键。 [通配符写法和匹配顺序](#使用通配符)

## PyTorch 普通算子

表格覆盖 1.2.0 的 CPU、CU118、CU126 和 CU130 发布环境中默认可转换的 237 个普通模块类，共 214 个 `op_type` 键。QuantSim 优先使用主注册表，再尝试旧版伪量化包装。表中以“回退”标记只在后一张注册表中命中的类。普通 `nn.Identity` 和可合并的变换会绕过量化包装。 PyTorch 模块转换见源码 `aimet_torch/v2/quantsim/quantsim.py`

`nn` 表示 `torch.nn`，`custom` 表示 rx-met 在模型准备中使用的自定义模块。Transformers 行随该依赖的默认模块注册提供。加载其他适配器或注册自定义类后，从模型诊断报告查找实际类型键。

有多个 ONNX 映射时，普通字段使用第一个匹配的类型名。例如 `nn.Linear` 使用 `Gemm`。没有映射时，使用去掉 `Quantized` 前缀后的量化类名，例如 `Conv3d`。回退类的 `FakeQuantized` 前缀保留，例如 `FakeQuantizedRound`。`supergroups` 等图配置还会校验相应前端的图类型。 PyTorch 类型解析见源码 `aimet_torch/rx_rules.py` · [图规则与可选约束](#图规则与可选约束)

旧图配置器遇到无法识别的键时，例如 `Conv3d` 或 `FakeQuantizedRound`，可能报告 `unrecognized graph configuration type; ignored`。普通量化字段由 rx-met 规则应用，实际生效值见上方的模型诊断报告。

| `op_type` 键 | 模型模块类 |
| --- | --- |
| `Abs` | `custom.Abs` |
| `AdaptiveAvgPool1d` | `nn.AdaptiveAvgPool1d` |
| `AdaptiveAvgPool3d` | `nn.AdaptiveAvgPool3d` |
| `AdaptiveMaxPool1d` | `nn.AdaptiveMaxPool1d` |
| `AdaptiveMaxPool2d` | `nn.AdaptiveMaxPool2d` |
| `AdaptiveMaxPool3d` | `nn.AdaptiveMaxPool3d` |
| `Add` | `custom.Add` |
| `Addmm` | `custom.Addmm` |
| `AlphaDropout` | `nn.AlphaDropout` |
| `AveragePool` | `nn.AvgPool2d` |
| `AvgPool1d` | `nn.AvgPool1d` |
| `AvgPool2d` | `custom.AvgPool2d` |
| `AvgPool3d` | `nn.AvgPool3d` |
| `Baddbmm` | `custom.Baddbmm` |
| `BatchNorm` | `custom.BatchNorm` |
| `BatchNorm3d` | `nn.BatchNorm3d` |
| `BatchNormalization` | `nn.BatchNorm1d`、`nn.BatchNorm2d` |
| `BCELoss` | `nn.BCELoss` |
| `BCEWithLogitsLoss` | `nn.BCEWithLogitsLoss` |
| `Bilinear` | `nn.Bilinear` |
| `Bmm` | `custom.Bmm` |
| `Cast` | `custom.Cast`（回退） |
| `CELU` | `nn.CELU` |
| `ChannelShuffle` | `custom.ChannelShuffle`（回退）、`nn.ChannelShuffle` |
| `CircularPad1d` | `nn.CircularPad1d` |
| `CircularPad2d` | `nn.CircularPad2d` |
| `CircularPad3d` | `nn.CircularPad3d` |
| `Clip` | `custom.Clamp`、`custom.Clip`、`nn.ReLU6` |
| `Concat` | `custom.Concat` |
| `ConstantPad1d` | `nn.ConstantPad1d` |
| `ConstantPad2d` | `nn.ConstantPad2d` |
| `ConstantPad3d` | `nn.ConstantPad3d` |
| `Conv` | `nn.Conv1d`、`nn.Conv2d` |
| `Conv3d` | `nn.Conv3d` |
| `ConvTranspose` | `nn.ConvTranspose2d` |
| `ConvTranspose1d` | `nn.ConvTranspose1d` |
| `ConvTranspose3d` | `nn.ConvTranspose3d` |
| `Cos` | `custom.Cos` |
| `CosineEmbeddingLoss` | `nn.CosineEmbeddingLoss` |
| `CosineSimilarity` | `nn.CosineSimilarity` |
| `CrossEntropyLoss` | `nn.CrossEntropyLoss` |
| `CTCLoss` | `nn.CTCLoss` |
| `CumSum` | `custom.CumSum` |
| `CustomSiLU` | `custom.CustomSiLU` |
| `DepthToSpace` | `custom.DepthToSpaceDCRMode`（回退）、`nn.PixelShuffle` |
| `Div` | `custom.Divide` |
| `Dropout` | `nn.Dropout`、`nn.Dropout2d` |
| `Dropout1d` | `nn.Dropout1d` |
| `Dropout3d` | `nn.Dropout3d` |
| `ELU` | `nn.ELU` |
| `EmbeddingBag` | `nn.EmbeddingBag` |
| `Erf` | `custom.Erf` |
| `Expand` | `custom.Expand`（回退） |
| `Exponential` | `custom.Exponential` |
| `FakeQuantizedAdaptiveAvgPool2d` | `custom.AdaptiveAvgPool2d`（回退） |
| `FakeQuantizedAdaptiveLogSoftmaxWithLoss` | `nn.AdaptiveLogSoftmaxWithLoss`（回退） |
| `FakeQuantizedAMax` | `custom.AMax`（回退） |
| `FakeQuantizedAMin` | `custom.AMin`（回退） |
| `FakeQuantizedArgmax` | `custom.Argmax`（回退） |
| `FakeQuantizedArgmin` | `custom.Argmin`（回退） |
| `FakeQuantizedAsin` | `custom.Asin`（回退） |
| `FakeQuantizedAtan` | `custom.Atan`（回退） |
| `FakeQuantizedCrossMapLRN2d` | `nn.CrossMapLRN2d`（回退） |
| `FakeQuantizedDepthToSpaceCRDMode` | `custom.DepthToSpaceCRDMode`（回退） |
| `FakeQuantizedDynamicConv2d` | `custom.DynamicConv2d`（回退） |
| `FakeQuantizedDynamicLinear` | `custom.DynamicLinear`（回退） |
| `FakeQuantizedElementwiseCeil` | `custom.ElementwiseCeil`（回退） |
| `FakeQuantizedElementwiseFloor` | `custom.ElementwiseFloor`（回退） |
| `FakeQuantizedEqual` | `custom.Equal`（回退） |
| `FakeQuantizedFmod` | `custom.Fmod`（回退） |
| `FakeQuantizedGreater` | `custom.Greater`（回退） |
| `FakeQuantizedGreaterEqual` | `custom.GreaterEqual`（回退） |
| `FakeQuantizedHypot` | `custom.Hypot`（回退） |
| `FakeQuantizedInterpolate` | `custom.Interpolate`（回退） |
| `FakeQuantizedLess` | `custom.Less`（回退） |
| `FakeQuantizedLessEqual` | `custom.LessEqual`（回退） |
| `FakeQuantizedLogicalAnd` | `custom.LogicalAnd`（回退） |
| `FakeQuantizedLogicalNot` | `custom.LogicalNot`（回退） |
| `FakeQuantizedLogicalOr` | `custom.LogicalOr`（回退） |
| `FakeQuantizedMaskedFill` | `custom.MaskedFill`（回退） |
| `FakeQuantizedMaximum` | `custom.Maximum`（回退） |
| `FakeQuantizedMinimum` | `custom.Minimum`（回退） |
| `FakeQuantizedNotEqual` | `custom.NotEqual`（回退） |
| `FakeQuantizedOneHot` | `custom.OneHot`（回退） |
| `FakeQuantizedProd` | `custom.Prod`（回退） |
| `FakeQuantizedRemainder` | `custom.Remainder`（回退） |
| `FakeQuantizedRound` | `custom.Round`（回退） |
| `FakeQuantizedScatterND` | `custom.ScatterND`（回退） |
| `FakeQuantizedShape` | `custom.Shape`（回退） |
| `FakeQuantizedSquare` | `custom.Square`（回退） |
| `FakeQuantizedSum` | `custom.Sum`（回退） |
| `FakeQuantizedSyncBatchNorm` | `nn.SyncBatchNorm`（回退） |
| `FakeQuantizedWhere` | `custom.Where`（回退） |
| `FeatureAlphaDropout` | `nn.FeatureAlphaDropout` |
| `Flatten` | `nn.Flatten` |
| `Floor` | `custom.FloorDivide` |
| `Fold` | `nn.Fold` |
| `FractionalMaxPool2d` | `nn.FractionalMaxPool2d` |
| `FractionalMaxPool3d` | `nn.FractionalMaxPool3d` |
| `Gather` | `custom.CustomGather`（回退）、`custom.Gather`（回退）、`custom.IndexSelect`（回退）、`nn.Embedding`、`Gemma3TextScaledWordEmbedding`（Transformers） |
| `GatherND` | `custom.GatherNd`（回退） |
| `GaussianNLLLoss` | `nn.GaussianNLLLoss` |
| `Gelu` | `nn.GELU` |
| `Gemm` | `nn.Linear` |
| `Gemma3RMSNorm` | `Gemma3RMSNorm`（Transformers） |
| `GlobalAveragePool` | `nn.AdaptiveAvgPool2d` |
| `GLU` | `nn.GLU` |
| `GridSample` | `custom.GridSample` |
| `GroupNorm` | `custom.GroupNorm` |
| `GroupNormalization` | `nn.GroupNorm` |
| `GRU` | `nn.GRU` |
| `GRUCell` | `nn.GRUCell` |
| `HadamardRotation` | `custom.HadamardRotation` |
| `Hardshrink` | `nn.Hardshrink` |
| `Hardsigmoid` | `nn.Hardsigmoid` |
| `HardSwish` | `nn.Hardswish` |
| `Hardtanh` | `nn.Hardtanh` |
| `HingeEmbeddingLoss` | `nn.HingeEmbeddingLoss` |
| `HuberLoss` | `nn.HuberLoss` |
| `InstanceNorm3d` | `nn.InstanceNorm3d` |
| `InstanceNormalization` | `nn.InstanceNorm1d`、`nn.InstanceNorm2d` |
| `KLDivLoss` | `nn.KLDivLoss` |
| `L1Loss` | `nn.L1Loss` |
| `LayerNormalization` | `nn.LayerNorm` |
| `LeakyRelu` | `nn.LeakyReLU` |
| `LlamaRMSNorm` | `LlamaRMSNorm`（Transformers） |
| `LlamaRotaryEmbedding` | `LlamaRotaryEmbedding`（Transformers） |
| `LocalResponseNorm` | `nn.LocalResponseNorm` |
| `Log` | `custom.Log` |
| `LogSigmoid` | `nn.LogSigmoid` |
| `LogSoftmax` | `nn.LogSoftmax` |
| `LPPool1d` | `nn.LPPool1d` |
| `LPPool2d` | `nn.LPPool2d` |
| `LSTM` | `nn.LSTM` |
| `LSTMCell` | `nn.LSTMCell` |
| `MarginRankingLoss` | `nn.MarginRankingLoss` |
| `MatMul` | `custom.MatMul`、`custom.Outer` |
| `MaxPool` | `custom.MaxPool2d`（回退）、`nn.MaxPool1d`、`nn.MaxPool2d`、`nn.MaxPool3d` |
| `MaxUnpool` | `nn.MaxUnpool1d`、`nn.MaxUnpool2d`、`nn.MaxUnpool3d` |
| `Mish` | `nn.Mish` |
| `MSELoss` | `nn.MSELoss` |
| `Mul` | `custom.Multiply` |
| `MultiLabelMarginLoss` | `nn.MultiLabelMarginLoss` |
| `MultiLabelSoftMarginLoss` | `nn.MultiLabelSoftMarginLoss` |
| `MultiMarginLoss` | `nn.MultiMarginLoss` |
| `Neg` | `custom.Neg` |
| `NLLLoss` | `nn.NLLLoss` |
| `NLLLoss2d` | `nn.NLLLoss2d` |
| `NonMaxSuppression` | `custom.NonMaxSuppression`（回退） |
| `NonZero` | `custom.NonZero`（回退） |
| `Norm` | `custom.Norm` |
| `Normalize` | `custom.Normalize` |
| `Pad` | `custom.Pad` |
| `PairwiseDistance` | `nn.PairwiseDistance` |
| `Phi3RMSNorm` | `Phi3RMSNorm`（Transformers） |
| `Phi3RotaryEmbedding` | `Phi3RotaryEmbedding`（Transformers） |
| `PoissonNLLLoss` | `nn.PoissonNLLLoss` |
| `Pow` | `custom.Pow` |
| `PRelu` | `nn.PReLU` |
| `PytorchGELUTanh` | `GELUTanh`（Transformers） |
| `Qwen2RMSNorm` | `Qwen2RMSNorm`（Transformers） |
| `Qwen2RotaryEmbedding` | `Gemma3RotaryEmbedding`（Transformers）、`Qwen2RotaryEmbedding`（Transformers） |
| `Reciprocal` | `custom.Reciprocal` |
| `ReduceMax` | `custom.Max`（回退） |
| `ReduceMean` | `custom.Mean` |
| `ReduceMin` | `custom.Min`（回退） |
| `ReflectionPad1d` | `nn.ReflectionPad1d` |
| `ReflectionPad2d` | `nn.ReflectionPad2d` |
| `ReflectionPad3d` | `nn.ReflectionPad3d` |
| `Relu` | `nn.ReLU` |
| `ReplicationPad1d` | `nn.ReplicationPad1d` |
| `ReplicationPad2d` | `nn.ReplicationPad2d` |
| `ReplicationPad3d` | `nn.ReplicationPad3d` |
| `Reshape` | `custom.NullRequant`、`custom.Reshape` |
| `Resize` | `nn.Upsample`、`nn.UpsamplingBilinear2d`、`nn.UpsamplingNearest2d` |
| `RMSNormalization` | `custom.RmsNorm` |
| `RNN` | `nn.RNN` |
| `RNNCell` | `nn.RNNCell` |
| `RoiAlign` | `custom.RoiAlign`（回退） |
| `RReLU` | `nn.RReLU` |
| `ScatterElements` | `custom.ScatterElements`（回退） |
| `SELU` | `nn.SELU` |
| `Sigmoid` | `nn.Sigmoid` |
| `Sign` | `custom.ElementwiseUnarySign` |
| `SiLU` | `nn.SiLU` |
| `Sin` | `custom.Sin` |
| `Slice` | `custom.StridedSlice`（回退） |
| `SmoothL1Loss` | `nn.SmoothL1Loss` |
| `Snake2d` | `custom.Snake2d` |
| `SoftMarginLoss` | `nn.SoftMarginLoss` |
| `Softmax` | `nn.Softmax` |
| `Softmax2d` | `nn.Softmax2d` |
| `Softmin` | `nn.Softmin` |
| `Softplus` | `nn.Softplus` |
| `Softshrink` | `nn.Softshrink` |
| `Softsign` | `nn.Softsign` |
| `SpaceToDepth` | `nn.PixelUnshuffle` |
| `Split` | `custom.Split`（回退） |
| `Sqrt` | `custom.RSqrt`、`custom.Sqrt` |
| `Sub` | `custom.Subtract` |
| `Tanh` | `nn.Tanh` |
| `Tanhshrink` | `nn.Tanhshrink` |
| `Threshold` | `nn.Threshold` |
| `Tile` | `custom.Tile`（回退） |
| `TopK` | `custom.TopK`（回退） |
| `Transpose` | `custom.Permute`（回退） |
| `TripletMarginLoss` | `nn.TripletMarginLoss` |
| `TripletMarginWithDistanceLoss` | `nn.TripletMarginWithDistanceLoss` |
| `Unflatten` | `nn.Unflatten` |
| `Unfold` | `nn.Unfold` |
| `Var` | `custom.Var` |
| `ZeroPad1d` | `nn.ZeroPad1d` |
| `ZeroPad2d` | `nn.ZeroPad2d` |
| `ZeroPad3d` | `nn.ZeroPad3d` |

## ONNX 类型名

下表列出随包 ONNX 1.17.0 注册的 216 个类型名，用于查找 JSON1 的 `op_type` 键。例如 `Conv` 类型的规则写在 `op_type.Conv`。单个节点的例外按实例名设置。 [JSON2 示例](#设置类型规则和节点例外)

规则应用于主图中实际匹配的类型及其浮点数据端口和参数。模型的 opset、数据类型、执行提供器和可选算子包也会影响该节点能否运行。对于用户加载的自定义算子，按实际节点类型和诊断报告查询。

形状、索引和控制流类型也列在表中，以便查名字。是否设置普通量化按实际端口判断。`Constant` 按常量张量解析，相关量化配置从消费端的数据端口或识别到的参数角色查起。ONNX 的原生 `GRU`、`LSTM` 用章节开头的专用规则，归一化后的 MatMul/Gemm 按实际类型填写。目标编译器的接收范围按对应部署要求核对。 [ONNX PTQ 输入与部署约束](../guides/onnx.md)


`Abs` · `Acos` · `Acosh` · `Adagrad` · `Adam` · `Add`

`AffineGrid` · `And` · `ArgMax` · `ArgMin` · `ArrayFeatureExtractor` · `Asin`

`Asinh` · `Atan` · `Atanh` · `AveragePool` · `BatchNormalization` · `Bernoulli`

`Binarizer` · `BitShift` · `BitwiseAnd` · `BitwiseNot` · `BitwiseOr` · `BitwiseXor`

`BlackmanWindow` · `Cast` · `CastLike` · `CastMap` · `CategoryMapper` · `Ceil`

`Celu` · `CenterCropPad` · `Clip` · `Col2Im` · `Compress` · `Concat`

`ConcatFromSequence` · `Constant` · `ConstantOfShape` · `Conv` · `ConvInteger` · `ConvTranspose`

`Cos` · `Cosh` · `CumSum` · `DeformConv` · `DepthToSpace` · `DequantizeLinear`

`Det` · `DFT` · `DictVectorizer` · `Div` · `Dropout` · `DynamicQuantizeLinear`

`Einsum` · `Elu` · `Equal` · `Erf` · `Exp` · `Expand`

`EyeLike` · `FeatureVectorizer` · `Flatten` · `Floor` · `Gather` · `GatherElements`

`GatherND` · `Gelu` · `Gemm` · `GlobalAveragePool` · `GlobalLpPool` · `GlobalMaxPool`

`Gradient` · `Greater` · `GreaterOrEqual` · `GridSample` · `GroupNormalization` · `GRU`

`HammingWindow` · `HannWindow` · `Hardmax` · `HardSigmoid` · `HardSwish` · `Identity`

`If` · `ImageDecoder` · `Imputer` · `InstanceNormalization` · `IsInf` · `IsNaN`

`LabelEncoder` · `LayerNormalization` · `LeakyRelu` · `Less` · `LessOrEqual` · `LinearClassifier`

`LinearRegressor` · `Log` · `LogSoftmax` · `Loop` · `LpNormalization` · `LpPool`

`LRN` · `LSTM` · `MatMul` · `MatMulInteger` · `Max` · `MaxPool`

`MaxRoiPool` · `MaxUnpool` · `Mean` · `MeanVarianceNormalization` · `MelWeightMatrix` · `Min`

`Mish` · `Mod` · `Momentum` · `Mul` · `Multinomial` · `Neg`

`NegativeLogLikelihoodLoss` · `NonMaxSuppression` · `NonZero` · `Normalizer` · `Not` · `OneHot`

`OneHotEncoder` · `Optional` · `OptionalGetElement` · `OptionalHasElement` · `Or` · `Pad`

`Pow` · `PRelu` · `QLinearConv` · `QLinearMatMul` · `QuantizeLinear` · `RandomNormal`

`RandomNormalLike` · `RandomUniform` · `RandomUniformLike` · `Range` · `Reciprocal` · `ReduceL1`

`ReduceL2` · `ReduceLogSum` · `ReduceLogSumExp` · `ReduceMax` · `ReduceMean` · `ReduceMin`

`ReduceProd` · `ReduceSum` · `ReduceSumSquare` · `RegexFullMatch` · `Relu` · `Reshape`

`Resize` · `ReverseSequence` · `RNN` · `RoiAlign` · `Round` · `Scaler`

`Scan` · `Scatter` · `ScatterElements` · `ScatterND` · `Selu` · `SequenceAt`

`SequenceConstruct` · `SequenceEmpty` · `SequenceErase` · `SequenceInsert` · `SequenceLength` · `SequenceMap`

`Shape` · `Shrink` · `Sigmoid` · `Sign` · `Sin` · `Sinh`

`Size` · `Slice` · `Softmax` · `SoftmaxCrossEntropyLoss` · `Softplus` · `Softsign`

`SpaceToDepth` · `Split` · `SplitToSequence` · `Sqrt` · `Squeeze` · `STFT`

`StringConcat` · `StringNormalizer` · `StringSplit` · `Sub` · `Sum` · `SVMClassifier`

`SVMRegressor` · `Tan` · `Tanh` · `TfIdfVectorizer` · `ThresholdedRelu` · `Tile`

`TopK` · `Transpose` · `TreeEnsemble` · `TreeEnsembleClassifier` · `TreeEnsembleRegressor` · `Trilu`

`Unique` · `Unsqueeze` · `Upsample` · `Where` · `Xor` · `ZipMap`

## 从 1.1.2 升级

从 1.1.2 或采用旧格式的内部测试版升级时，用 `base_config.json` 替换旧示例 `mrnn_quantsim_config_custom_mixed_precision_v2.json`，用 `node_override_config.json` 替换 `quick_start_full_quant.json`。迁移自定义配方时，以旧规则实际生效的值为准。 [当前示例文件](#使用随包示例)

| 旧写法 | 当前写法 |
| --- | --- |
| `config_file="default"` 或 `htp_v*` 等预设别名 | 使用文件路径。采用 RX 内置默认值时，省略该参数或传入 `None`。 |
| JSON1 `defaults.ops`、激活的 `is_symmetric` | 激活默认值移入 `defaults.activations`，共同对称开关拆成 `input_symmetric` 和 `output_symmetric`。 |
| JSON1 顶层 `params`、旧 `defaults.params` 的公共属性 | 将实际生效的属性分别移入 `defaults.params.<角色>`。默认或类型层的 `per_channel_quantization` 也移到各参数角色下。 |
| JSON1 `defaults.unsigned_symmetric` | 旧值为 `true` 时，对受影响的端口和角色设置 `input_signed`、`output_signed` 或参数的 `signed` 为 `false`。对称性使用对应的对称字段单独设置。 |
| JSON1 `defaults.strict_symmetric`、`defaults.hw_version` | 删除旧入口。按需要在实际端口或参数角色指定符号、对称性和位宽。普通有符号对称 INT8 使用 `[-128, 127]`。已有 ONNX 严格对称编码可随制品恢复。 |
| 普通 JSON2 `default_bitwidth.output`、`default_bitwidth.weight` | 将拟用作全局基线的旧 `output` 迁入 JSON1 两侧激活位宽，将旧 `weight` 迁入 `defaults.params.weight.bitwidth`。核对旧节点例外中未指定的输入和输出位宽。 |
| JSON2 节点的旧 `disable_quantization` | 原值为 `true` 时改成 `is_quantized: false`。原值为 `false` 时省略该字段即可保留原有继承行为。新旧开关同时填写时必须互为反值。 |
| 普通 JSON2 `default_config.signed`、`default_config.disable_quantization` | 按旧范围将符号迁入 JSON1 的输入、输出和参数角色。旧配方默认关闭时，显式关闭对应端口和角色，再为实际需要量化的类型或节点开启。 |
| 普通 JSON2 顶层 `layer_type_config` | 类型设置迁到 JSON1 的 `op_type`，例如 `QuantizedConv2d` 改为 `Conv`，`QuantizedLinear` 改为 `Gemm`。将参数属性放入对应类型的 `params.<角色>`。旧 `param_bitwidth`、`param_signed`、`param_symmetric` 对应权重和 bias 之外的角色，分别写为该角色的 `bitwidth`、`signed`、`is_symmetric`。 |
| `input_bitwidths`、`input_signeds` | 将实际生效的列表写入 `input_bitwidth`、`input_signed`。旧标量键和复数键同时存在时，以旧列表为起点，核对 `null` 或未列下标原本继承的值。新列表的 `null` 从上一级继承。 |
| GRU `default_config`、LSTM `use_quantization` 和 `quant_config` | 整层启停和 Po2 策略写入 `quantization_config`，量化点写入 `operator_config`。新配方在 JSON1 顶层设置原生类型规则。 |

对于会规范化为 Gemm 的 ONNX `MatMul + Add`，若旧的 `input_bitwidths: [8, 16]` 生效为 A8W16，当前 JSON2 对应字段为 `input_bitwidth: 8` 和 `weight_bitwidth: 16`。旧第二项的符号迁到 `weight_signed`。已有显式权重设置时，以实际生效的权重规则为准。迁移后对照带名称的生效报告，核对启停、位宽和参数角色。

旧配方曾按精确名称、类型、通配规则的顺序选择整条规则。迁移后，JSON1 类型规则先建立基线，命名例外再逐字段覆盖。原来同时命中多种规则的节点需要逐项复核。如果旧版仅写输入位宽就使某路量化器启用，迁移时补上该输入的显式启用开关。

### 配置接口名称

| 使用位置 | 当前名称 | 兼容名称 |
| --- | --- | --- |
| ONNX PTQ 创建、运行、恢复和验证接口的 JSON1 参数 | `base_config_file` | `config_file` |
| ONNX PTQ 创建、运行接口的 JSON2 参数 | `node_override_config_file` | `bitwidth_config_file` |
| ONNX 和 PyTorch 对已有 QuantSim 应用 JSON2 | `apply_node_override_config(..., node_override_config_file=...)` | `apply_mixed_precision_bitwidth(..., config_file=...)`、ONNX 的 `apply_onnx_mixed_precision_bitwidth()` |
| `aimet_onnx.rx_ptq` 提供的随包示例路径 | `DEFAULT_BASE_CONFIG`、`DEFAULT_NODE_OVERRIDE_CONFIG` | `DEFAULT_QUANTSIM_CONFIG`、`DEFAULT_BITWIDTH_CONFIG` |
| 分阶段配置中的 JSON2 路径 | `node_override_config_file` | `bitwidth_config_file` |
| `StagedQuantizationManager` 查询阶段的 JSON2 路径 | `get_stage_node_override_config_file()` | `get_stage_bitwidth_config_file()` |
| `StagedQuantizationManager.prepare_stage()` 中的覆盖开关 | `apply_node_overrides` | `apply_bitwidth` |
| KWS、ONNX PTQ 示例脚本 | `--base-config`、`--node-override-config` | `--config-file`、`--quant-config` |

通过兼容函数或关键字调用库时会收到弃用告警。同一份配置只传一个参数名。示例路径常量的兼容名称指向相同的模板文件。
