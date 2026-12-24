# 量化 JSON 配置

**基础配置（JSON1）管整网和算子类型，节点配置（JSON2）只写例外。** PyTorch 和 ONNX 共用这套规则。新建整网量化任务必须显式指定 JSON1，JSON2 可选。

| 我想改什么 | 在哪里改 | 示例 |
| --- | --- | --- |
| 全网激活、权重位宽 | JSON1 的 `defaults` | [激活 8 位、权重 8 位](#基础配置) |
| 一类算子 | JSON1 的 `op_type` | [Conv、Gemm、Add 等](#常用算子填写示例) |
| 某个节点 | JSON2 的 `layer_name_config` | [只改一个输出](#节点配置) · [按名称批量改](#使用通配符) |
| 校准方法、Po2 或 bias 对齐 | JSON1 的 `defaults` | [默认值和开关](#校准与转换设置) |
| GRU 或 LSTM 的门、权重或状态 | JSON1 顶层 `GRU_config`、`LSTM_config` | [循环层配置](#quantgru-和-quantlstm) |

[修改随包示例](#使用随包示例) · [配置没生效](#在模型中核对) · [查类型键](#查找配置键) · [高级设置](#高级设置) · [迁移旧配置](#从-112-升级)

## 基础配置

在 rx-met 容器的可写目录（如 `/workspace`）将以下内容保存为 `base.json`。激活和权重默认用 8 位，再把所有 `Gemm` 的输出改为 16 位。PyTorch 的 `Linear` 对应 `Gemm`。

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

在同一目录创建 `nodes.json`。下例的 `0` 是 `torch.nn.Sequential` 中第一个子模块的名称。只有这个模块的输出改回 8 位，其他字段继续继承 JSON1。

```json
{
  "layer_name_config": {
    "0": {"output_bitwidth": 8}
  }
}
```

## 运行并检查结果

在两个文件所在目录执行。两次校准使用相同的权重和输入，第二次额外加载 JSON2。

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
    sim = rx.QuantizationSimModel(
        model, samples[0], base_config_file="base.json",
        node_override_config_file="nodes.json" if override else None,
    )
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

终端会显示两次结果，分别列出实际位宽和对应的配置来源。

```text
16 JSON1.op_type.Gemm.output_bitwidth
8 JSON2.layer_name_config["0"].output_bitwidth
```

创建模拟器时，两份配置会先合并再校验。改完配置后，重新创建模拟器并校准。随机数据只用于验证配置，正式校准请使用代表性样本。

<details>
<summary>如何把这个例子换成自己的 ONNX 模型</summary>

用 `from aimet_onnx import rx_quant as rx` 导入接口，传入 `onnx.ModelProto` 和以输入名为键的 NumPy 数组字典，省略对 `sim.model` 的调用。先核对图规范化后的类型和节点名，再将示例里的 `Gemm`、JSON2 的 `0` 和 `report["operators"]["0"]` 换成实际值。只有目标端口已开启输出量化、两条位宽规则都命中时，才适用上面的 16 → 8 断言。

ONNX 的 `create_onnx_ptq_sim()` 和 `run_onnx_ptq()` 同样要求显式传入 `base_config_file`，也可以传入 `node_override_config_file`。

</details>

## 使用随包示例

运行 KWS 或 ONNX 示例脚本时，**必须用 `--base-config` 指定 JSON1**。两个脚本都不会自动读取随包文件。要试用模板，可以直接指定 [基础配置](../../examples/config/base_config.json) 的路径。要修改模板，先在可写目录复制一份。

```bash
cp /opt/rx-met/examples/config/base_config.json .
```

| 需求 | 在示例命令后追加 |
| --- | --- |
| 只用基础配置 | `--base-config base_config.json` |
| 覆盖个别节点 | `--base-config base_config.json --node-override-config nodes.json` |

第二种情况需要准备 `nodes.json`，可参考[节点例外模板](../../examples/config/node_override_config.json)。请把 KWS 节点名改成你模型中的实际名称。省略 `--node-override-config` 时，不读取 JSON2，也不需要空文件。

**模板里的设置和库默认值**

- 示例模板明确选择 `min_max`，开启 TE、关闭 VE，并把 Sigmoid 输出格式设为无符号。只有选择这份模板才应用其中的规则。
- 未在 JSON1 指定的字段沿用默认值，例如省略校准方法时使用 `percentile`。要明确使用全部内置初值，可以将 `{}` 保存为 JSON1 文件并传入路径。库不会自动读取模板。

校准前先看终端的配置摘要。确认 JSON1 路径正确，JSON2 显示预期路径或“未使用”。摘要中的输入、输出和权重位宽是**全局默认值**。[逐算子报告](#在模型中核对)会列出类型规则与节点例外覆盖后的结果。

## 覆盖顺序

普通算子的设置逐字段覆盖，**右侧优先**。

`前端初值 → JSON1 defaults → op_group → op_type → JSON2 匹配的节点`

- 省略字段或填 `null` 时继承上一级。显式 `false` 和 `0` 生效。参数只继承同一角色的设置。
- **只改位宽不会打开量化。** 例如，若输出已关闭，须同时设置 `"is_output_quantized": true`。
- 每个节点只选一条适用的 JSON2 规则。精确名称优先，其次按文件顺序取第一条有效的通配规则。没有指定的字段从 JSON1 继承。

## 在模型中核对

要查配置是否生效，请在本次运行的 `quantization_report.json` 中展开 `operators`，按节点名查询。

| 要确认什么 | 查哪个字段 |
| --- | --- |
| 命中了哪条节点规则 | `match` 是命中的 JSON2 键，`sources` 记录各属性来源 |
| 端口是否量化、实际位宽是多少 | `inputs` 或 `outputs` 中的 `is_quantized` 和 `bitwidth`。PyTorch 按位置读取，ONNX 按 `index` 核对 |
| 权重和偏置是否量化 | `params` 下对应的参数角色 |
| 循环层是否启用、内部点如何设置 | 整层查 `is_quantized`，实际量化点查 `operator_config` |

<details>
<summary>校准前列出节点名，查看模拟器上的配置</summary>

应用配置后，在已有的 `sim` 上运行。把 `"0"` 换成列出的实际名称。

```python
from pprint import pprint

# sim 是当前流程已创建的 QuantSim
report = sim.model._rx_quantization_report  # PyTorch
# ONNX 路径将上一行替换为 report = sim._rx_quantization_report

for name, node in report.items():
    print(name, node["type"])

pprint(report["0"])  # 换成模型中的实际名称
```

线性层示例中，单独加载 JSON1 时输出为 16 位，应用 JSON2 后才是 8 位。原生层在这里用 `config` 查看合并后的显式设置。ONNX 的 `run_onnx_ptq` 还会在 `.meta.json` 中保存 `quantization_report`。

</details>

## 配置校验与生效记录

**报错会停止加载，告警通常只跳过不适用的项。** 先看 `run.log` 的匹配统计，再查 `run.json` 中的 `config_check`。一条规则可以命中多个节点，匹配数不一定等于节点数。

<details>
<summary>字段拼写、名称未命中和参数冲突怎么排查</summary>

| 情况 | 处理方式 |
| --- | --- |
| JSON1 算子名拼错，如 `op_type.Ad1d` | 停止加载并提示相近的合法名称 `Add`。算子名区分大小写 |
| JSON1 或 JSON2 字段拼错，如 `output_bitwdith` | 停止加载并建议改为 `output_bitwidth`。同一份 JSON2 内的其他修改也不生效 |
| JSON 语法错误、重复键、值类型或范围错误、配置冲突 | 停止加载，修正后再执行 |
| 合法的 `Add` 在当前模型中未出现 | 告警，保留其他规则 |
| JSON2 节点名或通配符未命中，或端口下标不适用 | 告警，跳过该项。核对准备或规范化后的节点名和输入位置 |

通用字段在匹配节点前校验，即使值为 `null` 或节点不存在，未知字段也会报错。GRU/LSTM 专有的量化点限制在匹配到具体类型时检查。错误信息会指出配置来源、字段路径和错误值。

错误消息会指出字段路径。完整堆栈和 `quantization_config_match` 见 `debug.log`。详见[运行记录](runtime.md#逐算子量化报告)。

</details>

## 常用算子填写示例

Conv 到 LSTM 的九个示例都可单独保存为 JSON1，未写出的字段使用内置设置。修改已有配置时，只将需要的字段合并到同名对象中，避免重复写 `op_type`。最后的 ReLU 示例同时使用 JSON1 和 JSON2。

<details>
<summary>Conv 与 Gemm / Linear 的激活、权重和 bias</summary>

**Conv · 16 位输入输出，8 位逐通道权重，浮点 bias**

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

**Gemm / Linear · 量化权重并对齐 bias**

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

</details>

<details>
<summary>MatMul、Add、Mul 的多输入和输出位宽</summary>

**MatMul · 两个输入分别用 8 位和 16 位**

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

**Add · 只调整第一路输入**

在残差相加时让第一路输入使用 16 位，第二路沿用上一级位宽。此规则只作用于独立的 Add。

```json
{
  "op_type": {
    "Add": {"is_input_quantized": true, "input_bitwidth": [16, null]}
  }
}
```

**Mul · 乘积输出设为 16 位**

将乘积输出设为 16 位。GRU 的三个内部乘积继承这里的输出位宽，普通 Mul 的开关只控制普通节点。

```json
{
  "op_type": {
    "Mul": {"is_output_quantized": true, "output_bitwidth": 16}
  }
}
```

</details>

<details>
<summary>Sigmoid 和 Tanh 的输出符号与位宽</summary>

**Sigmoid · 显式启用无符号 8 位输出**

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

**Tanh · 使用有符号对称 8 位输出**

Tanh 输出包含负值，采用有符号对称 8 位。该输出规则也适用于 GRU 和 LSTM 的候选状态及 LSTM 的 `cell_tanh_output`。

```json
{
  "op_type": {
    "Tanh": {"is_output_quantized": true, "output_bitwidth": 8, "output_signed": true, "output_symmetric": true}
  }
}
```

</details>

<details>
<summary>GRU 和 LSTM 的内部量化点</summary>

**GRU · 按门量化权重，更新门输出用无符号 8 位**

在 JSON1 顶层写 `GRU_config`。下面把两组权重改为逐门量化，并把更新门输出设为无符号 8 位。其余门按对应激活算子的规则量化。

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

**LSTM · 细胞状态单独用有符号 16 位**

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

</details>

<details>
<summary>ReLU · 先改整个类型，再给一个节点设例外</summary>

`torch.nn.ReLU` 和 ONNX 的 `Relu` 都使用类型键 `Relu`。假设输出端口独立，先在 JSON1 中为所有 ReLU 启用 16 位输出。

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

再在 JSON2 中让 `encoder_relu` 这一个实例沿用量化开关，输出降为 8 位。其他实例仍使用 16 位。

```json
{
  "layer_name_config": {
    "encoder_relu": {
      "output_bitwidth": 8
    }
  }
}
```

</details>

## 节点覆盖配置

把精确名称或通配模式写在 JSON2 的 `layer_name_config` 下。常用的三种写法如下。

| 目标 | 节点的配置 |
| --- | --- |
| 将已开启的输出设为 16 位 | `{"output_bitwidth": 16}` |
| 只保留浮点 bias | `{"params": {"bias": {"is_quantized": false}}}` |
| 关闭整个节点 | `{"is_quantized": false}` |

普通节点可用 `weight_bitwidth`、`bias_bitwidth` 或 `param_bitwidth` 覆盖对应参数的位宽。**同一条规则不能既关闭节点又开启其端口或参数。** 循环层兼容旧的 `quantization_config.is_quantized`，与节点开关同时出现时必须同值。

<details>
<summary>节点字段、权重粒度和冲突检查</summary>

| JSON2 字段 | 作用 |
| --- | --- |
| `is_quantized` | `false` 关闭整个节点的量化。`true` 允许普通节点参与量化，即使其分组已关闭，具体端口和参数仍按各自的规则决定。省略或 `null` 继承上一级。 |
| `params.<角色>.is_quantized` | 单独开启或关闭指定参数角色。 |
| `weight_bitwidth`、`bias_bitwidth`、`param_bitwidth` | 分别覆盖权重、偏置和其他参数角色的整数位宽，取值与 JSON1 的参数 `bitwidth` 相同。 |
| `weight_signed`、`bias_signed`、`param_signed` | 分别覆盖权重、偏置和其他参数角色的符号，`true` 对应 INT，`false` 对应 UINT。 |
| `weight_symmetric`、`bias_symmetric`、`param_symmetric` | 分别设置权重、偏置和其他参数角色的标定方式，`true` 为对称，`false` 为非对称。 |
| `per_channel_quantization` | 覆盖权重粒度，`true` 为逐通道，`false` 为逐张量。偏置粒度可在 JSON1 对应类型或默认角色中设置。 |

</details>

<details>
<summary>实际示例：按类型设置 Conv 和 GRU，再逐个节点覆盖</summary>

先关闭常见普通量化点，再为 Conv 启用 A16W8 和整数 bias。未启用整数量化的输入按 BF16 评估，输出保留 FP32。GRU 使用 16 位输入输出和 8 位权重，其余内部点按规则继承。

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

以上是 JSON1。再应用下面的 JSON2，将节点名替换为实际名称。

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

</details>

### 使用通配符

`*` 可匹配零个或多个字符，也能跨过名称中的 `.` 和 `/`。区分大小写。例如 `encoder.*` 匹配整个编码器，`*conv` 匹配以 `conv` 结尾的节点。若使用 `*` 匹配所有节点，建议把它放在通配规则末尾，以免先匹配到它。

<details>
<summary>精确名称与通配符同时命中时，怎样确定输出位宽</summary>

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

</details>

## 查找配置键

| 模型 | JSON1 类型键 | JSON2 实例键 |
| --- | --- | --- |
| PyTorch | 按准备后的模块类查[对照表](#pytorch-普通算子)。如 `nn.Linear` 用 `Gemm`，`nn.ReLU` 用 `Relu` | `sim.model.named_modules()` 给出的完整模块名，如 `encoder.0.conv` |
| ONNX | 按规范化后的 `node.op_type` 查[类型名](#onnx-类型名)，区分大小写 | 主图中唯一的节点名。合并成 Linear 的节点按原 MatMul 名配置输入和参数，输出也可用原 Add 名 |
| 原生 QuantGRU / QuantLSTM | 顶层 `GRU_config` 或 `LSTM_config` | 以模块名或节点名为键，保留 `quantization_config`、`operator_config` 的内部结构 |

[普通激活和权重](#quantsim-基础配置) · [TE 和 VE](#普通算子分组) · [校准与 bias](#校准与转换设置) · [GRU 和 LSTM](#quantgru-和-quantlstm)

## QuantSim 基础配置

激活写在 `defaults.activations` 或 `op_type.<类型>` 下。权重和偏置分别写在 `params.weight` 和 `params.bias` 下。下表的示例值来自随包文件，字段区分大小写。

**普通激活逐通道量化只用于 QuantSim 评估。** 导出编译器文件前须改回逐张量并重新校准，权重可按通道量化。

<details>
<summary>普通激活字段：输入、输出、符号和通道轴</summary>

| 输入字段 | 输出字段 | 作用和取值 | 示例 `base_config.json` 中的值（输入，输出） |
| --- | --- | --- | --- |
| `is_input_quantized` | `is_output_quantized` | `true` 启用对应端口的整数量化，`false` 关闭。 | `true`，`true` |
| `input_bitwidth` | `output_bitwidth` | 指定量化整数位宽，配置范围为 2 到 32 位，实际支持范围由前端和算子校验。 | `8`，`8` |
| `input_signed` | `output_signed` | `true` 对应有符号 INT，`false` 对应无符号 UINT。完整 INT8 码域为 `[-128, 127]`，UINT8 为 `[0, 255]`。 | `true`，`true` |
| `input_symmetric` | `output_symmetric` | `true` 使用对称标定，`false` 使用非对称标定，独立于符号设置。 | `true`，`true` |
| `input_per_channel_quantization` | `output_per_channel_quantization` | `true` 按通道分别标定，`false` 为整个激活张量使用一套量化参数。 | `false`，`false` |
| `input_channel_axis` | `output_channel_axis` | 用整数指定通道轴。正向从 0 开始，负数从末尾倒数，`-1` 表示最后一轴。 | `-1`，`-1` |
| `unquantized_input_dtype` | `unquantized_output_dtype` | 浮点端口的评估舍入格式，接受 `"float32"`、`"float16"` 或 `"bfloat16"`，仅写在 JSON1。 | `"float32"`，`"float32"` |

在 `op_type` 和 JSON2 节点规则中，`input_bitwidth`、`input_signed`、`input_per_channel_quantization` 和 `input_channel_axis` 都可以填单值，也可以按原输入下标填列表。

单值适用于所有符合条件的数据输入。列表 `[8, null]` 只把输入 0 设为 8 位，输入 1 仍继承上一级的位宽。若在越界位置、索引或控制端口等不适用的位置填入非空值，工具会告警并跳过该项，其余有效项照常生效。ONNX 静态左权重 MatMul 的兼容规则见[静态 MatMul 的角色配置](#静态-matmul-的角色配置)。

输入和输出默认按张量量化。要让一个端口按通道分别校准 scale，须同时启用该端口的整数量化和逐通道开关。轴从 0 开始编号，也可以用负数从末尾倒数。默认值 `-1` 表示最后一轴。对于 NCHW 布局，通道轴应设为 1。

逐通道校准和评估要求张量的秩已知，通道数固定且大于零。Torch 从创建模拟器时的样例输入获取端口形状，ONNX 则根据图和形状推断确定通道数。只要模型支持，评估时可以改变批大小等其他维度。原生 GRU/LSTM 的内部量化点仍使用各自的配置。

</details>

<details>
<summary>普通参数字段：权重、bias、BatchNorm 和自定义参数</summary>

参数配置写在 `defaults.params.<角色>` 或 `op_type.<类型>.params.<角色>` 下。`weight` 对应权重，`bias` 对应偏置。ONNX 图中独立的 BatchNormalization 也可使用 `running_mean`（运行均值）和 `running_var`（运行方差）。这些统计量可在 `op_type.BatchNormalization.params` 下分别配置，设 `is_quantized: false` 可保留其浮点值。其他角色以模型中前端实际识别的参数为准。

| 字段 | 作用和取值 | 示例 `base_config.json` 中权重和 bias 的设置 |
| --- | --- | --- |
| `is_quantized` | `true` 开启该参数角色的整数量化，`false` 关闭。 | `true` |
| `bitwidth` | 指定整数位宽，配置范围为 2 到 32 位。 | `8` |
| `signed` | `true` 选有符号 INT，`false` 选无符号 UINT。 | `true` |
| `is_symmetric` | `true` 使用对称标定，`false` 使用非对称标定。 | `true` |
| `per_channel_quantization` | `true` 在该算子支持的参数通道轴上逐通道设置量化参数，`false` 使用逐张量设置。 | `true` |

Torch 精确匹配参数角色名。关闭 `defaults.params.bias.is_quantized` 不会自动关闭 `bias1`，`mean_weight` 和 `var_weight` 也不自动归入 `weight`。ONNX 则按图中的用途识别参数，名为 `bias1` 的卷积偏置仍可能对应 `bias`。

查 `run.log` 中的 `Other params`，再核对 `operators.<节点名>.sources.params.<角色>.is_quantized`。`frontend` 表示沿用前端初值。下面的 JSON2 只关闭 `encoder.norm` 的 `bias1`。

```json
{
  "layer_name_config": {
    "encoder.norm": {"params": {"bias1": {"is_quantized": false}}}
  }
}
```

</details>

<details>
<summary>浮点端口：模拟 FP16 和 BF16 舍入</summary>

`unquantized_input_dtype` 和 `unquantized_output_dtype` 只能写在 JSON1 的 `defaults.activations` 或 `op_type.<类型>` 中。两者均可选 `"float32"`、`"float16"` 或 `"bfloat16"`，默认值为 `"float32"`。

工具先根据 JSON1 和 JSON2 确定哪些端口使用整数量化。评估其余浮点端口时，先将数据转换为指定格式，再转回原数据类型。这样可以模拟格式转换带来的舍入误差，算子内部的计算精度保持不变。

例如，在 `defaults.activations` 设 `"unquantized_input_dtype": "bfloat16"`，再在 `op_type.Add` 将同一字段设为 `"float32"`，即可让 Add 的浮点输入使用 FP32 规则，其余浮点输入继承 BF16。

Conv 仅启用 W8 权重时，在 `op_type.Conv` 关闭输入、输出的整数量化，并设置 `params.bias.is_quantized: false` 以保留浮点 bias。浮点端口可分别设为 BF16 输入和 FP32 输出。ONNX 只在模拟评估图中执行这两次类型转换。导出时，工具把舍入方式写入 ONNX 元数据，以便用模型和配套 JSON 重载时恢复。 [导出与恢复](export.md)

</details>

<details>
<summary>前端初值、注释字段和相对路径</summary>

例如，PyTorch 用 `default_output_bw=16` 和 `default_param_bw=8` 设置 A16W8 初值，ONNX 对应 `activation_type="int16"` 和 `param_type="int8"`。如果 JSON1 明确指定 A8W8，最终就按 A8W8 处理。

可用 `description`、`comment`、`examples` 添加说明。只有字符串形式的 `common` 会被当成注释，名为 `common` 的节点或参数对象仍按规则解析。

常规 JSON 路径从进程工作目录解析。[分阶段训练](#分阶段量化)中的节点例外路径有单独的基准目录。

</details>

## 校准与转换设置

整网策略只写在 JSON1 的 `defaults` 中。下表列出**直接调用 `rx_quant`** 的默认值。

| JSON1 字段 | `rx_quant` 默认值 | 用途 |
| --- | --- | --- |
| `defaults.calibration.method` | `percentile` | 可选 `percentile`、`min_max`、`tf_enhanced`，也接受 `min_max` 的别名 `tf`。 |
| `defaults.calibration.percentile_value` | 99.99 | 仅百分位校准生效，范围 50 到 100。 |
| `defaults.power_of_2.enabled` | true | 全部校准成功后转换整数网格，包括启用的原生循环层。 |
| `defaults.power_of_2.method` | `cover_range` | 也可选 `round`。 |
| `defaults.power_of_2.tolerance` | 0.02 | 有限非负数，仅 `cover_range` 使用。 |
| `defaults.bias_alignment.enabled` | true | 按最终输入和权重 scale 的乘积对齐普通层及原生 GRU/LSTM 两路 Linear 的 bias。关闭后沿用独立网格。 |
| `defaults.bias_alignment.bitwidth` | 32 | 对齐后的有符号位宽，范围 2 到 32。独立校准使用 `defaults.params.bias.bitwidth`。 |

**关闭输入或权重量化、保留独立整数 bias 时，先在 JSON1 设置 `defaults.bias_alignment.enabled=false`。** 创建模拟器或应用节点配置时就会校验对齐条件，到校准阶段再关闭可能已经报错。

<details>
<summary>API 参数何时覆盖 JSON1，如何在 ONNX 创建阶段关闭对齐</summary>

| 时机 | 可以设置什么 |
| --- | --- |
| 创建模拟器前 | 如果要关闭输入或权重量化，同时保留整数 bias 独立校准，请先在 JSON1 设置 `defaults.bias_alignment.enabled=false` |
| 创建模拟器时 | 传入 `quant_scheme`、`percentile_value`。ONNX 的 `create_onnx_ptq_sim` 和 `run_onnx_ptq` 也可用 `align_bias_scale=False` 在预检前关闭对齐 |
| 调用 `compute_encodings` 或 `run_onnx_ptq` 时 | 用 `enable_po2`、`po2_method`、`po2_tolerance`、`align_bias_scale`、`bias_bitwidth` 覆盖相应策略 |

同一阶段显式传入的 API 参数优先。省略或填 `null` 沿用下一级，`false` 表示关闭。即使关闭某一步，工具仍会校验该配置块。

</details>

`compute_encodings` 完成校准、可选的 Power-of-2（Po2）转换和 bias 对齐。导出和重载不会重复转换。**若校准开始后转换或回调中断，请重新完整校准再导出。**

<details>
<summary>Po2 的转换方法、容差及 bias 对齐顺序</summary>

**Po2 和 bias 分别开启时，采用哪种网格**

| `power_of_2.enabled` | `bias_alignment.enabled` | 已量化普通层 bias 的最终网格 |
| --- | --- | --- |
| false | false | 独立校准网格 |
| true | false | 独立的 Po2 网格 |
| false | true | 仿射输入和权重 scale 的乘积 |
| true | true | 转换后输入和权重 scale 的乘积 |

要检查执行结果，请看 [API 返回值](api.md#校准并检查结果)和[节点报告](#在模型中核对)。使用 `on_stage_end(stage, sim)` 比较精度时，回调应只读评估模型。如果两步都启用，工具会在 `ptq` 回调前临时对齐 bias，评估后恢复独立网格，再执行 Po2 转换和最终对齐。

**Po2 方法、容差和原生算子的转换限制**

`defaults.power_of_2.method` 和 `tolerance` 同时控制普通量化器与原生 GRU/LSTM，默认分别为 `"cover_range"` 和 `0.02`。它们只控制 Po2 转换。

| 参数 | 取值与行为 |
| --- | --- |
| `method="cover_range"` | 当校准网格跨度与最近的 2 的幂的相对差小于容差时，scale 取最接近的 2 的幂；否则向上取整到 2 的幂 |
| `method="round"` | scale 取最接近的 2 的幂，不使用容差判断；仍校验 `tolerance` 的合法性 |
| `tolerance` | 有限非负数，`0.02` 表示 2%；设为 `0.0` 可关闭接近幂次时的容差分支。GRU 要求非零值在 C++ float32 中可表示 |

原生算子仍按各自的位宽、对称性和范围规则生成编码。即使选择 `round`，内部 bias 也要满足安全范围和余量要求，不能假定它总会取最接近的 2 的幂。

整网转换会覆盖已启用循环层的 Po2 策略。模型只有原生循环层时，也会执行并验证转换。

</details>

<details>
<summary>切换策略、比较精度和核对 Po2 验证报告</summary>

单独使用循环算子时，请调用 `gru.enable_po2(method=..., tolerance=...)` 或 `lstm.enable_po2(method=..., tolerance=...)`。只覆盖显式传入的参数，省略的参数沿用实例当前的设置。

对原生层重复应用同一策略不会改变编码。更换策略时，工具会根据保留的原始校准数据重新计算编码。如果参数已锁定或缺少所需的数据，工具会在转换前拒绝请求。

公共编译器编码不保存校准统计或策略来源。如果导入的编码无法提供新策略所需的原始范围，请重新校准。原生独立参数文件和 pickle 保留策略配置。

比较整网的不同策略时，每次都要从同一份 Po2 转换前的校准状态开始，或用相同数据重新校准。普通量化器在转换时会覆盖当前网格。连续在已转换的模型上改参数，后一次实验就会受到前一次转换的影响。

自定义策略要求匹配的 GRU / LSTM 算子包。旧包若不能应用这些参数，工作流会明确
报错；升级 LSTM 时需要同时更新 Python 包和原生扩展，不能只替换 Python 文件。

缺少校准结果、scale 无效或参数锁阻止转换时，工具会抛出异常。FX 图中明确为非 Tensor 常量的输入无需校准。

在 Torch 的 `report["po2"]["verification"]` 中，`generic` 记录普通量化器数量，`native` 记录原生模块数量和编码验证结果。每个分支的 `status` 为 `verified` 或 `not_applicable`。

**判断模型是否实际经过验证，请看总状态。** 如果没有启用任何量化目标，总状态为 `not_applicable`。为了保持兼容，`all_power_of_2` 此时仍返回 `True`。

原生模块还会记录当前的 `po2_method` 和 `po2_tolerance`。这两个值无法说明导入的编码最初采用什么策略。实际 scale 是否为 2 的幂，由独立的编码校验确定。

</details>

<details>
<summary>Conv 和 Linear 的 bias 位宽与溢出检查</summary>

整数 bias 对齐默认开启，要求输入和权重都已经按整数网格校准。输入 scale 必须是标量。权重和 bias 可以各用一个 scale，或按输出通道一一对应。关闭 bias 量化的层会跳过对齐。

PyTorch 的 `align_bias_scale(sim.model)` 按 `Sb = Sx * Sw` 逐通道检查当前 bias 的整数码。指定的有符号位宽不足、32 位仍溢出、scale 低于量化器下限或通道布局不兼容时，会抛出 `ValueError`。输入或权重量化关闭、非整数网格、缺少校准结果等问题会在改写 bias 前报告。

重复对齐不会改变已对齐的网格。QAT 更新参数后仍须检查饱和。后端必须支持所选位宽。单独调用普通层的对齐函数不会修改原生循环层，详见 [Bias 编码差异](../explanation/quantization.md#bias-编码差异)。

</details>

## 普通算子分组

`op_group` 控制普通算子的量化开关。TE 包含普通卷积、MatMul、Gemm 等，VE 包含深度卷积和其他已识别的普通算子。**分组不代表编译器实际分配的硬件。** 原生 GRU、LSTM 由各自的配置控制。

- `true` 允许量化，保留默认关闭的端口和参数。
- `false` 默认关闭本组所有可量化的数据输入、输出和参数。只修改位宽不会重新开启量化，请在类型或节点规则中显式打开需要的端口。
- `null` 或省略沿用上一级。

<details>
<summary>只启用 TE，再为 Sigmoid 单独开启量化</summary>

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

</details>

<details>
<summary>查看分组判定、融合、bias 对齐和循环层的边界</summary>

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

关闭分组后，组内 bias 默认不参与校准和对齐。如果重新开启整数 bias 且需要对齐，还须开启输入和权重量化。无 bias 的 MatMul 不参与对齐。在节点报告的 `op_group` 和 `sources` 中可以看到分组和设置来源，例如 `op_group.VE.is_quantized`。

**循环层边界**

循环层输入和输出属于激活，沿用 `defaults.activations`。线性分支、门控和乘积的内部网格属性继续从对应 `op_type` 继承。TE、VE 开关不改变这些内部点的启停和原生 bias 重缩放。内部量化点的启停和 Linear 输入限制见[循环层字段](#quantgru-和-quantlstm)。

</details>

### 用 JSON2 调整未知节点

`UNKNOWN` 不受 TE 和 VE 开关控制。即使两组都关闭，未知节点仍可能继承全局设置。在 `run.log` 中查看告警给出的节点名和 JSON2 示例。

<details>
<summary>按名称关闭未知节点或其中一个参数</summary>

自定义模块可能无法归类。拼错的算子名则会触发配置错误。FX 展开模块后，持有参数的对象可能只剩 `Module` 类型，请按实际参数角色配置。

工具会为每个 `UNKNOWN` 节点列出实际节点名、可单独配置的参数名，并给出 JSON2 示例。请用本次运行提示的节点名，不能用类型名或参数的完整路径替代。Torch 使用模型准备后的模块路径，ONNX 使用图规范化后的节点名，两者可能不同。

例如告警给出的节点名为 `encoder.norm`，要关闭整个节点，可将下面的规则合并到现有 JSON2 的 `layer_name_config` 里。

```json
{
  "layer_name_config": {
    "encoder.norm": {"is_quantized": false}
  }
}
```

如果只想关闭这个节点的 `bias1`，把同一节点的规则改成 `{"params": {"bias1": {"is_quantized": false}}}`。同一节点只能写一个键。精确名称优先于通配符，因此原先由通配规则提供、现在仍要保留的设置，也要写进这条规则。

校准前可在 `run.json` 的 `config_check.unknown_nodes` 查询节点名、`json2_key` 和参数列表。校准后可在 `quantization_report.json` 的 `operators` 下核对该节点的 `match`、`status` 和 `params`。名字含字面星号时请使用示例给出的转义键。节点覆盖只改变启停或网格配置，分组仍为 `UNKNOWN`。

</details>

## QuantGRU 和 QuantLSTM

整数 QuantSim 默认启用原生循环层。**关闭整层用 `quantization_config.is_quantized`，改内部量化点用 `operator_config`。** 只改一个实例时，把规则写进 JSON2 的 `layer_name_config.<节点名>`，节点的 `is_quantized` 可控制整个实例。

| 想改什么 | 设置 |
| --- | --- |
| 调整某层 LSTM 的细胞状态位宽 | 在该实例设置 `operator_config.cell_state.bitwidth`。`op_type.LSTM.output_bitwidth` 只影响隐藏输出 |
| 保留浮点输出 | 设 `operator_config.output.is_quantized=false`。循环 Linear 仍会量化自己使用的隐藏状态副本 |
| 让输入也走浮点计算 | 关闭整个循环层的量化。整层启用时，`Linear_ih` 始终要求量化输入 |
| 选择权重粒度 | 用 `weight_ih` 和 `weight_hh` 的 `granularity` 分别设置。两路 bias 使用同一个 `bias` 配置 |

### 量化点属性

**可以改位宽的点不一定能单独关闭。** 对 JSON1 和 JSON2 的 `operator_config`，开关限制如下。

| 量化点 | 能否设置 `is_quantized` |
| --- | --- |
| `output`、各门的输入和输出、LSTM 的 `cell_state` 和 `cell_tanh_output` | 可以。关闭可选点会使用混合前向 |
| `input` | 接受设置，但整层量化时保留输入网格。请求关闭后，报告中 `requested_is_quantized=false`、实际 `is_quantized=true` |
| `weight_ih`、`weight_hh`、`bias`、`weight_ih_linear`、`weight_hh_linear`、GRU 的三个 `mul_*` | 不接受此字段，填写会报错。要禁用整个实例，请用节点开关 |

<details>
<summary>查位宽范围、对称性、符号和逐门粒度</summary>

| 属性 | 作用和范围 |
| --- | --- |
| `bitwidth` | 指定该点的整数位宽，随包配置的激活和权重默认使用 `8` 位，节点例外与 bias 对齐另算。GRU 接受 1 到 32 位配置，组合及可表示范围由原生算子校验。LSTM 的有符号点支持 1 到 32 位，无符号点支持 1 到 31 位，有符号对称点及权重、bias 从 2 位起。 |
| `is_symmetric` | `true` 使用对称标定，`false` 使用非对称标定。随仓配置的原生激活点采用对称标定。GRU 的权重和 bias 要求 `true`。LSTM 的参数固定为有符号对称，只提供位宽和粒度属性。 |
| `signed` | `true` 使用 INT，`false` 使用 UINT。旧 `is_unsigned` 按相反含义兼容读取。两个字段同时填写时必须互为反值。 |
| `granularity`（GRU 和 LSTM） | 用于 `weight_ih`、`weight_hh`、`bias`。`per_tensor` 为每个物理参数共用一个 scale，`per_gate` 为每个门一个 scale，`per_channel` 为每个输出通道一个 scale。GRU 仍接受 `quantization_granularity` 和对应大写值。 |

每个方向的 `per_gate` 分组分别有 3 个（GRU）或 4 个（LSTM）scale。`per_channel` 按门展开到每组的隐藏输出通道。原生激活点使用逐张量网格。

</details>

<details>
<summary>查 GRU 和 LSTM 的量化点名称与张量含义</summary>

**GRU 和 LSTM 共用的量化点**

| 字段 | 对应的张量 |
| --- | --- |
| `input` | 当前时间步所用的输入序列数据。 |
| `output` | 每个时间步输出的隐藏状态。 |
| `weight_ih` | 输入线性分支的权重。 |
| `weight_hh` | 隐藏状态线性分支的循环权重。 |
| `bias` | 两路线性分支共用的偏置配置。对齐开启时，以 `defaults.bias_alignment` 为准。 |
| `weight_ih_linear` | 输入序列经过输入权重的线性分支输出。 |
| `weight_hh_linear` | 上一时刻隐藏状态经过循环权重的线性分支输出。 |

**GRU 专用量化点**

| 字段 | 对应的张量 |
| --- | --- |
| `reset_gate_input`、`reset_gate_output` | 重置门的 sigmoid 输入和输出。 |
| `update_gate_input`、`update_gate_output` | 更新门的 sigmoid 输入和输出。 |
| `new_gate_input`、`new_gate_output` | 候选隐藏状态的 tanh 输入和输出。 |
| `mul_reset_hidden` | 重置门与隐藏线性分支结果的乘积。 |
| `mul_old_contribution` | 更新门与上一时刻隐藏状态的乘积。 |
| `mul_new_contribution` | 候选隐藏状态对新隐藏状态的贡献，即 `(1 - 更新门) × 候选隐藏状态`。 |

**LSTM 专用量化点**

| 字段 | 对应的张量 |
| --- | --- |
| `input_gate_input`、`input_gate_output` | 输入门的 sigmoid 输入和输出。 |
| `forget_gate_input`、`forget_gate_output` | 遗忘门的 sigmoid 输入和输出。 |
| `cell_gate_input`、`cell_gate_output` | 候选细胞状态的 tanh 输入和输出。 |
| `output_gate_input`、`output_gate_output` | 输出门的 sigmoid 输入和输出。 |
| `cell_state` | 每个时间步更新后的细胞状态。 |
| `cell_tanh_output` | 细胞状态的 tanh 输出，用于与输出门相乘。 |

</details>

<details>
<summary>查循环层如何继承 Gemm、门控和状态的配置</summary>

同一属性按 `defaults`、匹配的 `op_type`、JSON1 原生类型规则、JSON2 实例规则依次覆盖。即使整个 `GRU_config` 或 `LSTM_config` 省略，仍会继承匹配的设置。没有上级设置的字段保留原生初值。旧配方若依赖省略字段来保留原值，请显式写出要固定的值。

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

激活点的 `bitwidth`、`signed`、`is_symmetric` 对应端口的 `*_bitwidth`、`*_signed`、`*_symmetric`。单输入激活取列表第 0 项。例如，`op_type.Sigmoid.output_signed=false` 会让采用该规则的门输出使用 UINT。普通算子的分组开关和激活逐通道设置不控制内部点的启停或粒度。

校准会跳过框架默认补零的初始隐藏状态和 LSTM 初始细胞状态。显式传入的初始状态即使全为零，也和各时间步产生的状态一起参与统计。`cell_state` 独立统计 scale 和零点。

</details>

<details>
<summary>设置整层开关和原生 Po2 策略</summary>

| `quantization_config` 字段 | 作用 |
| --- | --- |
| `is_quantized` | 控制整层量化。旧名 `use_quantization` 与它同时出现时必须同值，Python 对象仍使用 `use_quantization` |
| `power_of_2.enabled` | `null` 跟随整网。显式开启时在原生校准中使用 Po2，关闭时保留仿射网格 |
| `power_of_2.method` | `cover_range` 或 `round`，默认继承全局策略 |
| `power_of_2.tolerance` | 继承全局容差，须为有限非负数，仅 `cover_range` 使用 |

整网调用通常只需修改 `defaults.power_of_2`。原生层单独指定的策略作用于校准阶段。开启整网转换后，仍按全局策略转换所有已启用的层。直接调用原生模块的 `load_bitwidth_config` 时没有后续整网步骤，继承的 Po2 在原生校准时生效。

</details>

<details>
<summary>完整示例：只量化 Conv 和 GRU，关闭 Add 和 LSTM</summary>

例如，模型包含 Conv、Add、GRU 和 LSTM。要让 Conv 和 GRU 量化、Add 和 LSTM 保留浮点，可以使用以下 JSON1。先关闭 TE 和 VE，再显式启用 Conv 的端口与参数。原生循环层不属于这两个组，因此要单独关闭 LSTM。

```json
{
  "op_group": {
    "TE": {"is_quantized": false},
    "VE": {"is_quantized": false}
  },
  "op_type": {
    "Conv": {
      "is_input_quantized": true,
      "is_output_quantized": true,
      "params": {
        "weight": {"is_quantized": true},
        "bias": {"is_quantized": true}
      }
    }
  },
  "GRU_config": {"quantization_config": {"is_quantized": true}},
  "LSTM_config": {"quantization_config": {"is_quantized": false}}
}
```

在没有 JSON2 覆盖的情况下，检查报告中的 Conv 端口以及 GRU 和 LSTM 的整层开关。若还有 `UNKNOWN` 分组，请[逐个确认这些节点](#用-json2-调整未知节点)，两组开关对它们无效。

</details>

<details>
<summary>两路 bias 共用位宽和粒度时如何对齐或独立校准</summary>

开启 `defaults.bias_alignment.enabled` 时，原生 GRU/LSTM 仍会收集 bias 统计信息。两路 bias 最终都采用 `defaults.bias_alignment.bitwidth` 指定的有符号位宽（默认 INT32），零点为 0。

每个方向都按通道计算 `Sb_ih[c] = Sx * Sw_ih[c]` 和 `Sb_hh[c] = Sh * Sw_hh[c]`。关闭 output 时，Sh 取自 `linear_hh_input`。如果 Po2 转换或相邻网格共享改变了输入或权重的 scale，工具会重新计算相应的乘积。当前 bias 码超出配置范围时，校准会报错。QAT 使用固定编码，训练期间仍需监测饱和情况。

关闭 `defaults.bias_alignment.enabled` 后，两路 bias 共用 `operator_config.bias` 指定的位宽和粒度，但各自根据统计结果计算 scale。字段优先级从高到低依次为 JSON2 中指定的节点、循环层类型、`op_type.Gemm.params.bias` 和 `defaults.params.bias`。下例将两路 bias 都设为 16 位逐门校准，两路权重仍可分别配置。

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

</details>

关闭输出后的网格归属、状态反馈和 bias 推导见[循环层的量化边界](../explanation/quantization.md#循环层的量化边界)。

<details>
<summary>保存和恢复混合编码</summary>

加载阶段编码前，先恢复保存时的量化点开关。直接调用 `load_bitwidth_config` 或通过 QuantSim 都可以设置这些开关。加载器会校验门、状态和 Linear 的网格，并检查两个方向的参数数量和输入输出摘要。缺少某个门的编码不会自动关闭该门。

带偏置的 GRU/LSTM 在 Torch 阶段编码和编译器 JSON 中都使用单条 `<模块名>.bias`。
每个方向按输入偏置、循环偏置的顺序拼接。临时拆分为 `.bias_ih` 和 `.bias_hh` 的文件
无法直接加载，请用原始模型和统一配置重新生成。原生参数包仍保存两个物理偏置。

混合阶段编码默认锁定。以 `allow_overwrite=True` 恢复后可执行 Po2 转换。
转换依据保存的 affine 网格覆盖范围。独立 bias 的 scale 向上取整到二次幂，对齐 bias 使用转换后的乘积。
若要依据原始数据重新估计范围，请先重置并重新校准。

</details>

## 高级设置

[共享张量](#共享张量与融合) · [静态 MatMul](#静态-matmul-的角色配置) · [分阶段量化](#分阶段量化) · [旧版迁移](#从-112-升级)

### 输入、输出和参数

普通激活设置作用于实际存在的浮点数据端口。整数、布尔张量和控制端口保持原类型，例如 Gather 的索引、Reshape 的形状和 Clip 的上下界。若要单独量化融合内部的连接，请先核对[量化边界](#共享张量与融合)。

PyTorch 和 ONNX 按端口用途区分控制输入和数据输入。开启 VE、覆盖单个节点或设置未量化端口的浮点精度时，控制输入仍保留原值。编译器 JSON 省略控制输入的量化编码，其余输入沿用原始 ONNX 端口编号。一个张量同时用于控制和数据时，数据分支仍可独立量化。

| ONNX 算子 | 保留原值的输入 |
|---|---|
| Resize | roi、scales、sizes。opset 10 的 scales 是输入 1，opset 11 起为输入 2 |
| Reshape、Expand、Tile、TopK | shape、shape、repeats、K |
| Gather、GatherElements、GatherND | indices |
| Slice、Split | Slice 的 starts、ends、axes、steps 和 Split 的 split |
| Squeeze、Unsqueeze、Reduce 系列 | 作为输入传入的 axes |
| Clip、Pad | Clip 的 min、max 和 Pad 的 pads、axes。Pad 的 constant_value 是数据 |
| Where | 输入 0 的 condition，数据分支仍用编号 1、2 |

例如，`Resize` 的输入 0 可以使用 INT8，缩放因子 `[1, 1, 2, 2]` 始终保持原值。更新前若已为这些控制端口导出量化编码，请重新校准并配套导出 ONNX 和 JSON。

<details>
<summary>PyTorch 与 ONNX 的参数角色及合并节点的命名</summary>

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

ONNX 将 MatMul 和 Add 合并为 Linear 后，仍按原节点名匹配 JSON2。用原 MatMul 名可以配置输入、参数和输出，用原 Add 名只能配置最终输出。若对原 Add 设置 `is_quantized: false`，还须对原 MatMul 做相同设置。两个名称对同一输出的设置互相冲突时，工具会报错。具体规则见 `aimet_onnx/rx_ptq/rules.py`。

</details>

### 共享张量与融合

直接连接的两端各有量化开关。新建模型时，ReduceMax 等保持网格的算子默认关闭输出量化，Sub 等计算算子默认开启数据输入量化。重载旧文件时保留原有的上游网格绑定。

| 上游输出 | 下游输入 | 前向行为 |
|---|---|---|
| 关 | 关 | 不执行整数 QDQ，仍按各端口的浮点格式舍入 |
| 开 | 关 | 下游收到上游量化后的值，入口不再量化 |
| 关 | 开 | 只在下游入口量化，其他分支可读取浮点值 |
| 开 | 开 | 兼容时可复用上游网格，格式不同则保留两次量化 |

**上游的舍入会影响所有分支。** 关闭下游输入量化无法撤销上游的舍入。上游关闭输出量化、下游仍开启输入量化时，ONNX 会为下游分配独立网格。不同分支可以采用不同精度，例如 Add 按 BF16 舍入，Conv 使用 A16。[网格共享算例](../explanation/quantization.md#相邻端口何时共享网格)展示同一个值经过两次舍入的结果，另见 [ONNX 共享输入](../explanation/onnx.md#共享输入与复合算子)。

<details>
<summary>Concat、融合内部端口和相邻端口的舍入条件</summary>

- Concat 的各路输入联合校准。上游保留各自的输出网格，分支之间不通过 Concat 同步 scale。
- `supergroups` 命中的组合内部不能再指定独立整数网格，包括用 `null` 继承的类型级位宽请求。外部端口仍可配置。
- 排查同一连接上的冲突时，对照 `debug.log`、编码文件和报告里的 `sources`、`shared_with`。校准和导出也会检查必需的独立输入网格。

两个直接相连的普通整数端口必须都使用不超过 16 位的逐张量最近舍入，且格式、scale、零点、范围和冻结状态完全相同。即使推理只舍入一次，两端仍可各自保留量化器，校准时分别统计，导出时保留两份编码，重载后重新判断。这项优化不跨越 Concat、GRU、LSTM 或 Cast，也不影响 Torch QAT。

</details>

<details>
<summary>归一化后出现 NaN 或 Inf，检查 Sqrt 和 Div</summary>

如果 `Div` 输出 NaN 或 Inf，先用同一输入比较浮点与量化模型中 `Sqrt` 的输入、输出及 `Div` 的第二个输入。量化可能使 `sqrt(方差 + epsilon)` 中的 epsilon 丢失，也可能把开方后的小正数舍入为零。工具不会自动抬高分母。

PyTorch 和 ONNX 共用同一套除零检查。整模型 PTQ 在校准完成后逐批检查分母，启用 Po2 时还会在转换后再次检查。PyTorch 检查 `Divide` 模块和建图时识别为 `Div` 的函数式除法，ONNX 检查主图的 `Div` 节点。

使用局部校准时，PyTorch 的 `with aimet_torch.v2.nn.compute_encodings(sim.model)` 和 ONNX 的 `sim.compute_encodings(feeds)` 都会在校准结束时检查本次输入。PyTorch 需要保留模拟器实例并通过 `sim.model(...)` 执行前向。使用独立验证集时，在 PyTorch 的 `on_stage_end` 回调内调用 `current.model(...)`，或在 ONNX 端调用 `evaluate_onnx_dataset` 并传入模拟器。普通推理时直接运行模型不会自动启动检查。

若某个位置的浮点分母非零、量化后变成零，即使后续 `Where` 或 `Clip` 让最终输出恢复为有限值，也会抛出 `ValueError` 并阻止导出。错误中的 `new_denominator_zeros` 表示新增零值数，`denominator_zeros` 表示该分母的全部零值数。浮点分母原本为零的位置不计入新增零值。最终输出的 NaN 或 Inf 检查仍然生效。

如果量化后分母为零的位置在浮点模型中也都为零，工具会记录 `WARNING` 并允许继续量化和导出。一次量化中每个 `Div` 节点只提醒一次，计数对应首次触发警告的批次。后续批次或 Po2 阶段出现新增零值仍会报错。

检查会回放校准样本，含 `Div` 的模型会产生额外推理和存储开销。样本快照超过 64 MiB 时使用临时文件。PyTorch 在发现零值时创建浮点模型副本进行对照。请按报错节点检查分母上游的量化规则，调整配置后重新校准。

若后端支持 VE 浮点计算，可以只对出错的节点在 JSON2 设置 `is_quantized: false`。也可在 JSON1 关闭整类算子的端口量化，保留 VE 组的其他设置。

```json
{
  "op_type": {
    "Sqrt": {"is_input_quantized": false, "is_output_quantized": false},
    "Div": {"is_input_quantized": false, "is_output_quantized": false}
  }
}
```

检查 JSON2 是否重新开启了部分节点，再校准并复测。确认原来非零的分母仍非零，且输出均为有限值。

</details>

### 图规则与可选约束

<details>
<summary>supergroups、模型 I/O、编码边界与候选内核</summary>

| JSON1 字段 | 用途 |
| --- | --- |
| `supergroups` | 填写组合列表。每组的 `op_list` 给出至少两个算子类型，按生产者到消费者的顺序匹配数据流。命中时关闭组合内边的独立量化点。示例 `[{"op_list":["Conv","Relu"]}]`。省略、空列表及 `op_list: null` 均可用于留空。 |
| `model_input.is_input_quantized` | 设为 `true` 以请求整张模型的输入边界量化。省略子字段或将子字段设为 `null` 时沿用图默认处理。外层 `model_input` 可省略或写 `{}`。子字段显式写 `false` 会报错。 |
| `model_output.is_output_quantized` | 设为 `true` 以请求整张模型的输出边界量化。省略子字段或将子字段设为 `null` 时沿用图默认处理。外层 `model_output` 可省略或写 `{}`。子字段显式写 `false` 会报错。 |
| `supergroup_pass_list` | 在 ONNX PTQ 中按名称启用已注册的图处理，值为字符串列表，例如 `["LayerNormalization"]`。ONNX 遇到未知名称时告警并跳过该项。Torch 对所填名称告警并跳过。 |
| `op_type.<类型>.encoding_constraints` | 固定该类型输出的编码边界。填写对象时 `min` 给出有限下界，`max` 可选，给出时须为大于 `min` 的有限数值，省略时由校准确定上界。示例 `{"min":0.0,"max":1.0}`。 |
| `defaults.supported_kernels`、`op_type.<类型>.supported_kernels` | 声明供校验或自动混合精度搜索使用的候选组合。每项的 `activation` 描述激活，`param` 描述参数。全局候选需要两者，类型候选可以省略 `param`。手工 PTQ 的生效位宽由实际量化规则决定。 |

每个内核候选里的 `activation` 或 `param` 都包含 `bitwidth` 和 `dtype`。前者从 `4`、`8`、`16`、`32` 取值，后者用 `"int"` 或 `"float"`。例如 A8W8 整数候选可写为 `{"activation":{"bitwidth":8,"dtype":"int"},"param":{"bitwidth":8,"dtype":"int"}}`。这些可选约束省略时沿用前端处理。

</details>

### 静态 MatMul 的角色配置

JSON1 的 `op_type` 使用归一化后的算子类型。Torch 静态 MatMul 转成 Linear 后用
`op_type.Gemm`。ONNX 保留 MatMul 时用 `op_type.MatMul`，转成 Gemm 时用 `op_type.Gemm`。识别出的静态权重由 `params.weight` 的生效规则控制。

<details>
<summary>ONNX 左侧常量的端口顺序、通道轴和编码</summary>

在 ONNX 的 `MatMul(W, X)` 中，如果 `W` 是直接连接的静态矩阵 initializer，`X` 是动态输入，原图仍按 `W @ X` 计算。左侧权重按倒数第二轴做逐通道量化，每个通道对应输出的一行。

JSON2 仍按原图的端口顺序读取列表。`input_bitwidth: [8, 16]` 将端口 0 的权重设为 W8，将端口 1 的激活设为 A16。`input_signed` 也按这个顺序填写。显式指定的 `weight_bitwidth`、`weight_signed` 优先于端口 0 的对应设置。

启用权重和输入量化后，工具把 W8 编码写入编译器 JSON 的 `param_encodings[W]`，把右侧的 A16 编码写入节点的激活输入 1。

启用权重量化时，工具从原始浮点权重计算编码，已有锁定编码则直接复用。
校准前向使用量化再反量化（QDQ）后的权重收集激活范围。
关闭权重量化时，校准和评估都使用原始浮点权重。

</details>

### 分阶段量化

按算子类型逐轮启用量化时，可只用 JSON1，见[分阶段量化训练](../guides/pytorch.md#8-分阶段量化训练)。

<details>
<summary>阶段文件路径、网格锁定与手动校准</summary>

请根据模型结构和精度评估结果划分阶段，分别保存各阶段的配置、校准数据、权重和评估结果。

使用 `StagedQuantizationManager` 时，可在每个阶段用 `node_override_config_file` 指定 JSON2。这里的相对路径从**阶段配置文件所在目录**解析。调用 `prepare_stage(..., apply_node_overrides=False)` 可以跳过本阶段的节点覆盖。

进入新阶段后，调用 `load_quantizer_encodings(..., allow_overwrite=False)` 可以锁定已确认的编码，防止后续校准覆盖它们。保存、筛选和恢复原网格的方法见[分阶段编码保存与恢复](export.md#分阶段编码保存与恢复)。

分阶段加载 Torch 编码时，本次加载的网格必须与同组中已冻结的相邻网格一致。如有冲突，工具会在写回前报错。`allow_overwrite=True` 和 `None` 都会应用本次加载的值。前者允许之后重新校准，后者保留原来的锁定状态。

单层、局部或分阶段流程仍可使用 Torch 的 `aimet_torch.v2.nn.compute_encodings(sim.model)` 上下文或 ONNX 的 `sim.compute_encodings(feeds)`。这些接口只校准。所有目标量化器准备好后，调用方可以手动执行 `apply_power_of_2_workflow` 和 bias 对齐。已使用上述整模型入口时无需重复调用。

</details>

## PyTorch 普通算子

下表基于 1.2.0 的 CPU、cu118、cu126 和 cu130 发布环境。加载其他版本、适配器或自定义类后，以[实际节点类型](#在模型中核对)为准。`nn` 表示 `torch.nn`，`custom` 表示模型准备时使用的自定义模块。

<details>
<summary>展开 PyTorch 模块与 op_type 键对照表（237 个模块类，214 个键）</summary>

QuantSim 先查主注册表，再查旧版伪量化注册表。只在后者匹配的类标为“回退”。普通 `nn.Identity` 和可合并的变换会跳过包装。Transformers 的映射以相应依赖的默认注册为准。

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

</details>

## ONNX 类型名

按规范化后的 `op_type` 填写，区分大小写。原生 GRU、LSTM 使用[循环层专用规则](#quantgru-和-quantlstm)，静态 MatMul 先查[参数角色](#静态-matmul-的角色配置)。

<details>
<summary>展开 ONNX 1.17.0 注册的 216 个类型名</summary>

类型表包括形状、索引和控制流算子。实际量化取决于主图中匹配的浮点数据端口和参数。`Constant` 从消费端口或参数角色查起。能否执行还取决于 opset、数据类型、provider 和算子包。部署前请核对[后端限制](../guides/onnx.md#运行前提)。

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

</details>

## 从 1.1.2 升级

从 1.1.2 或采用旧格式的内部测试版升级时，用 `base_config.json` 替换旧示例 `mrnn_quantsim_config_custom_mixed_precision_v2.json`，用 `node_override_config.json` 替换 `quick_start_full_quant.json`。迁移自定义配方时，以旧规则实际生效的值为准。 [当前示例文件](#使用随包示例)

旧配方按精确名称、类型、通配规则的顺序选中一整条规则。迁移后，先应用 JSON1 的类型规则，再按字段应用 JSON2 的节点例外。请逐项检查过去同时命中多种规则的节点。如果旧版只写输入位宽就能启用某一路量化器，迁移时还要显式打开这一路的输入量化开关。

<details>
<summary>迁移 JSON 字段、循环层配置和接口名称</summary>

**旧版 JSON1 和 JSON2 字段对照**

迁移旧配置时，工具仍可读取 `defaults.calibration.percentile`，在运行报告中统一写作 `percentile_value`。旧版顶层的 `calibration.scheme`、`calibration.percentile_value` 以及 Po2 和 bias 配置按字段迁移。新旧设置冲突时，请删除重复项或统一取值。原 Torch v2 构造器的默认校准方法为 `min_max`，旧 ONNX PTQ 构造器默认使用 99.99 百分位。

| 旧写法 | 当前写法 |
| --- | --- |
| `config_file="default"` 或 `htp_v*` 等预设别名 | 使用文件路径。若想沿用内置初值，请将 `{}` 保存为 JSON1，显式指定 `base_config_file`。 |
| JSON1 `defaults.ops`、激活的 `is_symmetric` | 激活默认值移入 `defaults.activations`，共同对称开关拆成 `input_symmetric` 和 `output_symmetric`。 |
| JSON1 顶层 `params`、旧 `defaults.params` 的公共属性 | 将实际生效的属性分别移入 `defaults.params.<角色>`。默认或类型层的 `per_channel_quantization` 也移到各参数角色下。 |
| JSON1 `defaults.unsigned_symmetric` | 旧值为 `true` 时，对受影响的端口和角色设置 `input_signed`、`output_signed` 或参数的 `signed` 为 `false`。对称性使用对应的对称字段单独设置。 |
| JSON1 `defaults.strict_symmetric`、`defaults.hw_version` | 删除旧入口。按需要在实际端口或参数角色指定符号、对称性和位宽。普通有符号对称 INT8 使用 `[-128, 127]`。已有 ONNX 严格对称编码可随制品恢复。 |
| 普通 JSON2 `default_bitwidth.output`、`default_bitwidth.weight` | 若要沿用旧 `output` 作为全网默认值，请在 JSON1 中同时设置输入和输出激活位宽，并将旧 `weight` 迁入 `defaults.params.weight.bitwidth`。核对旧节点例外中未指定的输入和输出位宽。 |
| JSON2 节点的旧 `disable_quantization` | 原值为 `true` 时改成 `is_quantized: false`。原值为 `false` 时省略该字段即可保留原有继承行为。新旧开关同时填写时必须互为反值。 |
| 普通 JSON2 `default_config.signed`、`default_config.disable_quantization` | 按旧范围将符号迁入 JSON1 的输入、输出和参数角色。旧配方默认关闭时，显式关闭对应端口和角色，再为实际需要量化的类型或节点开启。 |
| 普通 JSON2 顶层 `layer_type_config` | 类型设置迁到 JSON1 的 `op_type`，例如 `QuantizedConv2d` 改为 `Conv`，`QuantizedLinear` 改为 `Gemm`。将参数属性放入对应类型的 `params.<角色>`。旧 `param_bitwidth`、`param_signed`、`param_symmetric` 对应权重和 bias 之外的角色，分别写为该角色的 `bitwidth`、`signed`、`is_symmetric`。 |
| `input_bitwidths`、`input_signeds` | 将实际生效的列表写入 `input_bitwidth`、`input_signed`。旧版单值字段和列表字段同时存在时，以旧列表为起点，核对 `null` 或未列下标原本继承的值。新列表的 `null` 从上一级继承。 |
| GRU `default_config`、LSTM `use_quantization` 和 `quant_config` | 整层启停和 Po2 策略写入 `quantization_config`，量化点写入 `operator_config`。新配方在 JSON1 顶层设置原生类型规则。 |

对于会规范化为 Gemm 的 ONNX `MatMul + Add`，若旧的 `input_bitwidths: [8, 16]` 生效为 A8W16，当前 JSON2 对应字段为 `input_bitwidth: 8` 和 `weight_bitwidth: 16`。旧第二项的符号迁到 `weight_signed`。已有显式权重设置时，以实际生效的权重规则为准。迁移后对照带名称的生效报告，核对启停、位宽和参数角色。

**旧版 GRU / LSTM 配置、别名和 Po2 字段**

工具仍能读取旧 JSON2 顶层的原生类型块。它按字段合并两份文件中显式指定的类型规则。同一字段的值不一致时，工具会在应用前报错。类型规则通过检查后，再应用按名称指定的节点例外。

读取旧 GRU 的 `default_config` 或旧 LSTM 的 `use_quantization`、`quant_config` 时，工具会提示迁移。LSTM 的旧 `quant_config` 可以是内嵌对象、JSON 字符串或文件路径，相对路径从当前工作目录解析。独立使用原生模块时，可以调用各自的 `load_bitwidth_config` 加载配置。

| 旧字段 | 兼容含义 |
| --- | --- |
| GRU `default_config.disable_quantization` | 取反后等于 `quantization_config.is_quantized`。 |
| GRU `default_config.use_po2_scale`、`default_config.use_pot2_scale` | 迁到 `quantization_config.power_of_2.enabled`。两个旧别名同时出现时须一致。旧 `po2_method`、`po2_tolerance` 迁到同一块的 `method`、`tolerance`。 |
| GRU 点位 `W`、`R`、`x`、`h` | 依次对应 `weight_ih`、`weight_hh`、`input`、`output`。如果多个别名指向同一字段却给出不同的值，工具会报错。 |
| 已移除的 `bias_ih`、`bias_hh`、`bw`、`br` | 请只填写 `operator_config.bias`。即使两路配置相同，旧键也会报错。 |
| LSTM 块内的旧 `use_quantization` | 移到 `quantization_config.is_quantized`。 |
| LSTM `quant_config.schema_version`、`quant_config.operators` | 兼容对象中的可选版本字段接受 `1`，量化点写在旧 `operators` 对象里。迁移时将点位移到 `operator_config`，将缩放与 Po2 字段移到 `quantization_config`。新结构由原生接口处理 schema 版本。 |

旧字段 `scale_mode` 的 `affine` 和 `pot2` 分别对应 `enabled=false` 和 `enabled=true`。将旧版的 `po2_method`、`po2_tolerance` 分别迁移到新配置块的 `method`、`tolerance`。新旧值冲突时，请删除旧字段或统一取值。

**Python 参数和示例命令行选项对照**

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

</details>
