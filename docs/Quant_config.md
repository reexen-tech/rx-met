# rx-met 量化配置

rx-met 通过 Python API 提供量化功能。PyTorch v2 和 ONNX PTQ 使用同一套配置规则。JSON1 管整网默认值和算子类型，JSON2 管指定节点的例外。

配置算子时，先按 PyTorch 模块类或 ONNX 节点类型查找 `op_type` 键，再按实际模块名或节点名填写例外。 [算子配置索引](Quant_operators.md#查找配置键) · [类型规则和节点例外示例](Quant_operators.md#设置类型规则和节点例外)

| 文件 | 主要配置 |
| --- | --- |
| JSON1 | `defaults.activations` 设置激活，`defaults.params` 按角色设置参数，`op_type` 覆盖指定类型。原生 GRU、LSTM 的类型规则写在顶层。 [base_config.json](../examples/config/base_config.json) |
| JSON2 | `layer_name_config` 按完整名称设置单个节点，或用通配规则设置一组节点。 [node_override_config.json](../examples/config/node_override_config.json) |

PyTorch 在创建 `QuantizationSimModel(..., config_file=...)` 时加载 JSON1，通过 `apply_node_override_config(sim.model, node_override_config_file=...)` 应用 JSON2。ONNX 的 `create_onnx_ptq_sim()` 和 `run_onnx_ptq()` 均以 `base_config_file` 接收 JSON1，以 `node_override_config_file` 接收 JSON2。省略 JSON1 路径或传 `None` 会使用 RX 内置基础规则。省略 JSON2 或传入空规则会沿用基础配置。相对路径以当前工作目录为准。 [Python 调用示例](#节点覆盖配置)

两个示例默认使用上表的两份配置，在校准前展示节点级量化覆盖。所有节点采用基础规则时，可省略源码中的覆盖步骤。已有的 `--base-config` 和 `--node-override-config` 分别用于指定其他 JSON1 和 JSON2 文件。 [示例流程](../examples/README.md)

普通量化按字段继承，优先级从低到高依次是前端初值、JSON1 的 `defaults`、JSON1 的 `op_type`、JSON2 命中的规则。省略字段或写 `null` 时，保留该字段的上一级值。普通参数在同一角色内继承。显式位宽会覆盖构造初值，例如示例 JSON1 中的 A8W8 会覆盖构造时指定的 A16W8。希望位宽跟随构造参数时，省略对应位宽或设为 `null`。

直接使用内置规则时，PyTorch 可用 `default_output_bw=16` 和 `default_param_bw=8` 设置 A16W8 初值，ONNX 对应 `activation_type="int16"` 和 `param_type="int8"`。

两份文件都可在文件或具体规则对象中写说明字段。`description` 描述用途，`comment` 补充配置说明，`examples` 存放供人查看的示例。读取规则时会跳过这些说明。

## 校准与转换设置

在 [base_config.json](../examples/config/base_config.json) 的顶层填写校准、Po2 和对齐选项。显式传给 API 的参数优先，字段省略时使用各 API 原有的默认值。

| JSON1 字段 | 读取时机与用途 |
| --- | --- |
| `calibration.scheme` | 创建 QuantSim 时选择校准方案。可用 `percentile`、`min_max`、`tf` 和 `tf_enhanced`，其中 `tf` 是 `min_max` 的别名。 |
| `calibration.percentile_value` | Percentile 校准的百分位，范围为 50 到 100。 |
| `power_of_2.method`、`power_of_2.tolerance` | 调用 Po2 转换时使用的方法和近幂次容差。方法可选 `cover_range` 或 `round`，容差为非负有限数值。 |
| `bias_alignment.bitwidth` | 调用累加器 bias 对齐时使用的有符号位宽，范围为 2 到 32，默认 32。校准时的 bias 位宽仍由普通参数规则设置。 |

示例源码展示调用 Po2 转换和累加器对齐的顺序。根据后端要求选用这些步骤，JSON1 提供执行时使用的值。
旧 JSON1 省略这些字段时，Torch 默认使用 `min_max`，ONNX PTQ 默认使用 `percentile` 和 99.99。
两端的 Po2 默认使用 `cover_range` 和 0.02 容差，bias 对齐默认使用 32 位。

## QuantSim 基础配置

### 普通激活字段

字段可写在 `defaults.activations`，也可直接写在 `op_type.<类型键>` 下。JSON2 的普通节点规则同样接受表中的整数字段。 [算子配置索引](Quant_operators.md)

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

### JSON1 类型规则示例

这份 JSON1 先关闭常见普通量化点，再为 Conv 启用 A16W8 和 bias 量化。未整数量化的输入使用 BF16 评估，输出使用缺省的 FP32。原生 GRU 单独设置为 16 位输入和输出、8 位权重，其余内部点采用实例初值。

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
    "quantization_config": {"use_quantization": true},
    "operator_config": {
      "input": {"bitwidth": 16},
      "output": {"bitwidth": 16},
      "weight_ih": {"bitwidth": 8},
      "weight_hh": {"bitwidth": 8}
    }
  }
}
```

已启用的普通 bias 按 JSON 中的位宽、符号和对称性校准。目标后端要求累加器 bias 网格时，在校准后调用对齐接口，位宽取自 `bias_alignment.bitwidth`，默认采用有符号对称 INT32。对齐需要有效的输入和权重整数 scale。权重有多个通道 scale 时，bias 网格须能容纳对应的通道 scale，通常设置为逐通道。缺少量化器或校准结果时，Torch 和 ONNX 会在写入编码前报告受影响的节点及原因。要为 Conv 保留浮点 bias，将 JSON1 的 `op_type.Conv.params.bias.is_quantized` 设为 `false`，并检查 JSON2 是否对对应节点另有设置。

### 普通激活粒度

输入和输出默认逐张量。对应端口启用整数量化且逐通道开关为 `true` 时，按该端口的轴分别校准 scale。轴从 0 开始编号，支持负轴，缺省为 `-1`（末轴）。NCHW 输入按通道量化时指定轴 `1`。

逐通道校准和评估要求已知秩及固定、正数的通道维度。Torch 从构造时的样例输入捕获端口形状，ONNX 从图和形状推断获取固定通道数。评估可改变其他维度，例如批大小，前提是模型接受该形状。原生 GRU/LSTM 的内部点仍用各自的配置。

逐通道普通激活可用于 Torch 和 ONNX 的 QuantSim 评估。测试这类配置时，在校准后的 QuantSim 上运行验证数据。标准导出和重载使用配套的 ONNX 和编译器 JSON，旧 AIMET 编码文件可以忽略。 [导出与恢复](Export_and_reload.md)

需要 RX 编译器制品时，将普通激活设为逐张量。两端导出发现逐通道普通激活时会报错。rx-mlir 中 Conv 和 MatMul 等算子的降低路径需要一个激活 scale。普通 bias 的累加器对齐也要求一个输入 scale。

### 未量化端口的浮点评估

`unquantized_input_dtype` 和 `unquantized_output_dtype` 只在 JSON1 的 `defaults.activations` 和 `op_type.<类型>` 中设置，分别接受 `"float32"`、`"float16"`、`"bfloat16"`，默认 `"float32"`。在 JSON1、JSON2 的整数量化开关生效后，未启用整数量化的浮点端口按设定格式做标准 cast，再转回原数据类型参与评估。算子内部使用原计算精度。

例如，在 `defaults.activations` 设 `"unquantized_input_dtype": "bfloat16"`，再在 `op_type.Add` 将同一字段设为 `"float32"`，即可让 Add 的浮点输入使用 FP32 规则，其余浮点输入继承 BF16。

Conv 仅启用 W8 权重时，在 `op_type.Conv` 关闭输入、输出的整数量化，并设置 `params.bias.is_quantized: false` 以保留浮点 bias。浮点端口可分别设为 BF16 输入和 FP32 输出。ONNX 的往返 cast 位于模拟评估图，导出的 ONNX 元数据记录舍入方式以供二文件重载。 [导出与恢复](Export_and_reload.md)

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
| `disable_quantization` | `true` 关闭该节点自身的普通输入、输出和参数量化。在同一规则里显式开启其中任一项会报冲突。`false` 与省略等效。 |
| `params.<角色>.is_quantized` | 单独开启或关闭指定参数角色。 |
| `weight_bitwidth`、`bias_bitwidth`、`param_bitwidth` | 分别覆盖权重、偏置和其他参数角色的整数位宽，取值与 JSON1 的参数 `bitwidth` 相同。 |
| `weight_signed`、`bias_signed`、`param_signed` | 分别覆盖权重、偏置和其他参数角色的符号，`true` 对应 INT，`false` 对应 UINT。 |
| `weight_symmetric`、`bias_symmetric`、`param_symmetric` | 分别设置权重、偏置和其他参数角色的标定方式，`true` 为对称，`false` 为非对称。 |
| `per_channel_quantization` | 覆盖权重粒度，`true` 为逐通道，`false` 为逐张量。偏置粒度可在 JSON1 对应类型或默认角色中设置。 |

下面的 JSON2 可与前面的 JSON1 示例配合使用。节点名按实际模型填写。

```json
{
  "layer_name_config": {
    "conv0": {"output_bitwidth": 8},
    "conv1": {"params": {"bias": {"is_quantized": false}}},
    "conv2": {"disable_quantization": true},
    "gru0": {"operator_config": {"output": {"bitwidth": 8}}}
  }
}
```

应用后，`conv0` 的输出为 8 位，输入和权重分别继承 16 位和 8 位。`conv1` 保持 A16W8，bias 使用浮点。`conv2` 的浮点输入使用 BF16 舍入，输出沿用 FP32。`gru0` 的输出点改为 8 位，其他 GRU 的输出点为 16 位。

在 Torch 中用 `sim.model.named_modules()` 查询完整模块名。校准前应用 JSON2，再检查目标模块的 `input_quantizers`、`output_quantizers` 和 `param_quantizers` 中与例外规则对应的量化器。

以下库调用使用源码仓库根目录下的示例配置。`model`、`dummy_input` 由 PyTorch 调用方提供。

```python
from aimet_torch.utils_rx import apply_node_override_config
from aimet_torch.v2.quantsim import QuantizationSimModel

sim = QuantizationSimModel(model, dummy_input, config_file="examples/config/base_config.json")
apply_node_override_config(sim.model, node_override_config_file="examples/config/node_override_config.json")
```

ONNX 的步骤相同。用已加载的 `onnx_model` 和按输入名组织的 NumPy 样本创建 QuantSim，需要节点例外时再应用 JSON2。

```python
from aimet_onnx.rx_ptq import apply_node_override_config, create_onnx_ptq_sim

sim = create_onnx_ptq_sim(
    onnx_model,
    dummy_input,
    base_config_file="examples/config/base_config.json",
)
apply_node_override_config(sim, node_override_config_file="examples/config/node_override_config.json")
```

`create_onnx_ptq_sim()` 和 `run_onnx_ptq()` 也可通过可选的 `node_override_config_file` 接收 JSON2。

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

`encoder.0.relu` 命中精确名称，输出为 4 位。`encoder.1.relu` 命中先写的 `encoder.*`，输出为 16 位。`head.relu` 命中 `*`，输出为 8 位。三者的输出量化开关均由 JSON1 提供。 [核对命中的规则](Quant_operators.md#在模型中核对)

ONNX 将 MatMul 和 Add 规范化为 Linear 后，会分别按两个原节点名匹配。通配规则命中原 Add 名时，仍需使用该名称允许的字段，设置输入或参数会报错。 [规范化 Linear 的节点规则](Quant_operators.md#输入输出和参数)

### 共享张量与融合

在 ONNX 图中，关闭一个消费者的输入量化只影响该消费者的端口。上游输出的舍入会反映在所有消费者收到的值里。需要不同网格的有效分支可以使用各自的输入量化点，例如同一张量分给做 BF16 输入舍入的 Add 和使用 A16 输入的 Conv。 [ONNX 共享输入](ONNX_PTQ_COMPILER.md#共享输入与复合算子)

在 `supergroups` 命中的组合中，类型规则或节点规则对融合内端口提出的独立整数网格请求会报错。例如 JSON2 列表用 `null` 继承的类型级位宽请求也会被检查。组合外部的输入和输出可继续按对应端口配置。

## QuantGRU 和 QuantLSTM

JSON1 顶层的 `GRU_config`、`LSTM_config` 分别配置该类型的所有原生实例。块内的 `quantization_config` 设置整层行为，`operator_config` 为各量化点分别设置属性。

JSON2 的 `layer_name_config` 可沿用这两个内部块设置命名实例，例如为指定 GRU 写 `operator_config.output.bitwidth`，为指定 LSTM 写 `operator_config.cell_state.bitwidth`。未给出的字段继承类型设置，再回退到该实例的原生初值。省略整层开关时采用运行入口建立的状态，独立模块构造默认关闭，Torch 整数 QuantSim 和 ONNX 原生 PTQ 默认开启。需要各入口一致时，在 JSON1 显式指定。

原生 `quantization_config` 和 `operator_config` 中通过省略属性来继承。显式的 `null` 会触发字段类型校验错误。

### 整层字段

| `quantization_config` 字段 | 作用和取值 | 随仓 `base_config.json` 的值 |
| --- | --- | --- |
| `use_quantization` | `true` 启用原生算子的内部整数量化，`false` 走浮点路径。 | `true` |
| `scale_mode` | `"affine"` 保留仿射 scale，`"pot2"` 使用 2 的整数次幂作为 scale。 | `"affine"` |
| `po2_method` | `"cover_range"` 根据覆盖范围和容差取整，`"round"` 取最接近的 2 的幂。Po2 校准或转换时使用。 | `"cover_range"` |
| `po2_tolerance` | `"cover_range"` 判定是否足够接近最近幂次的相对容差，须为有限非负数。`0` 关闭接近幂次分支。 | `0.02` |

### 量化点属性

`operator_config` 以量化点名称为键。普通层的 A16W8 位宽设置作用于普通网格。原生层用下列量化点分别设置内部激活、权重和 bias。

| 属性 | 作用和范围 |
| --- | --- |
| `bitwidth` | 指定该点的整数位宽，随仓 `base_config.json` 的原生点均为 `8`。GRU 接受 1 到 32 位配置，组合及可表示范围由原生算子校验。LSTM 的有符号点支持 1 到 32 位，无符号点支持 1 到 31 位，有符号对称点及权重、bias 从 2 位起。 |
| `is_symmetric` | `true` 使用对称标定，`false` 使用非对称标定。随仓模板的原生激活点均为 `true`。GRU 的权重和 bias 要求 `true`。LSTM 的参数固定为有符号对称，只提供位宽和粒度属性。 |
| `is_unsigned` | `true` 使用 UINT，`false` 使用 INT。随仓模板中两类原生算子的 sigmoid 门输出为 `true`，其余显式配置该属性的量化点为 `false`。 |
| `quantization_granularity`（GRU） | 用于 `weight_ih`、`weight_hh`、`bias_ih`、`bias_hh`。取 `"PER_TENSOR"`、`"PER_GATE"` 或 `"PER_CHANNEL"`，分别为整个参数、每个门或各门的每个输出通道使用一个 scale。随仓模板为 `"PER_CHANNEL"`。 |
| `granularity`（LSTM） | 用于同样四个参数点。同一组粒度用小写值 `"per_tensor"`、`"per_gate"` 或 `"per_channel"`，随仓模板为 `"per_channel"`。 |

每个方向的 `per_gate` 分组分别有 3 个（GRU）或 4 个（LSTM）scale。`per_channel` 按门展开到每组的隐藏输出通道。原生激活点使用逐张量网格。 [GRU 参数粒度](../operators/quant-gru/pytorch/config/README.md) · [LSTM 位宽与粒度](../operators/quant-lstm/docs/configuration.md)

### GRU 和 LSTM 共用的量化点

| 字段 | 对应的张量 |
| --- | --- |
| `input` | 当前时间步所用的输入序列数据。 |
| `output` | 每个时间步输出的隐藏状态。 |
| `weight_ih` | 输入线性分支的权重。 |
| `weight_hh` | 隐藏状态线性分支的循环权重。 |
| `bias_ih` | 输入线性分支的偏置。 |
| `bias_hh` | 隐藏状态线性分支的偏置。 |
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
| GRU `default_config.disable_quantization` | 取反后等于 `quantization_config.use_quantization`。 |
| GRU `default_config.use_po2_scale`、`default_config.use_pot2_scale` | `true` 对应 `scale_mode: "pot2"`，`false` 对应 `"affine"`。两个旧别名同时出现时须一致。旧 `po2_method`、`po2_tolerance` 迁到 `quantization_config`。 |
| GRU 点位 `W`、`R`、`bw`、`br`、`x`、`h` | 依次对应 `weight_ih`、`weight_hh`、`bias_ih`、`bias_hh`、`input`、`output`。别名归一后的同字段异值会报冲突。 |
| LSTM 块内的旧 `use_quantization` | 移到 `quantization_config.use_quantization`。 |
| LSTM `quant_config.schema_version`、`quant_config.operators` | 兼容对象中的可选版本字段接受 `1`，量化点写在旧 `operators` 对象里。迁移时将点位移到 `operator_config`，将缩放与 Po2 字段移到 `quantization_config`。新结构由原生接口处理 schema 版本。 |

### 仅量化选定类型和 GRU

只量化指定类型及原生 GRU 时，可先在 JSON1 关闭普通激活的输入、输出开关，并关闭目标模型中需要保持浮点的普通参数角色。再在 `op_type` 中为选定类型开启所需端口和参数，用 `GRU_config` 启用并配置原生 GRU。图中若有需要保持浮点的 LSTM，将 `LSTM_config.quantization_config.use_quantization` 设为 `false`。对于 TE/VE 配方，类型清单按目标编译器和模型实际算子划分填写。

## 静态 MatMul 的角色配置

JSON1 的 `op_type` 使用归一化后的算子类型。Torch 静态 MatMul 转成 Linear 后用
`op_type.Gemm`。ONNX 保留 MatMul 时用 `op_type.MatMul`，转成 Gemm 时用
`op_type.Gemm`。识别出的静态权重由 `params.weight` 的生效规则控制。

对于 ONNX 的 `MatMul(W, X)`，当 `W` 是直接连接的静态矩阵 initializer、`X` 是动态输入时，原图仍执行 `W @ X`。左权重的逐通道轴是倒数第二轴，对应输出行。JSON2 的 `input_bitwidth: [8, 16]` 可按原图端口 0、1 分别设置 W8、A16。`input_signed` 列表同样按原图端口映射。显式 `weight_bitwidth`、`weight_signed` 优先于端口 0 的同类设置。启用对应权重和输入量化后，W8 写入编译器 JSON 的 `param_encodings[W]`，右侧 A16 写入节点的激活输入 1。

启用权重量化时，工具从原始浮点权重计算编码，已有锁定编码则直接复用。
校准前向使用量化再反量化（QDQ）后的权重收集激活范围。
关闭权重量化时，校准和评估都使用原始浮点权重。

## 从 1.1.2 升级

从 1.1.2 或采用旧格式的内部测试版升级时，用 `base_config.json` 替换旧示例 `mrnn_quantsim_config_custom_mixed_precision_v2.json`，用 `node_override_config.json` 替换 `quick_start_full_quant.json`。迁移自定义配方时，以旧规则实际生效的值为准。 [当前示例文件](../examples/config/README.md)

| 旧写法 | 当前写法 |
| --- | --- |
| `config_file="default"` 或 `htp_v*` 等预设别名 | 使用文件路径。采用 RX 内置默认值时，省略该参数或传入 `None`。 |
| JSON1 `defaults.ops`、激活的 `is_symmetric` | 激活默认值移入 `defaults.activations`，共同对称开关拆成 `input_symmetric` 和 `output_symmetric`。 |
| JSON1 顶层 `params`、旧 `defaults.params` 的公共属性 | 将实际生效的属性分别移入 `defaults.params.<角色>`。默认或类型层的 `per_channel_quantization` 也移到各参数角色下。 |
| JSON1 `defaults.unsigned_symmetric` | 旧值为 `true` 时，对受影响的端口和角色设置 `input_signed`、`output_signed` 或参数的 `signed` 为 `false`。对称性使用对应的对称字段单独设置。 |
| JSON1 `defaults.strict_symmetric`、`defaults.hw_version` | 删除旧入口。按需要在实际端口或参数角色指定符号、对称性和位宽。普通有符号对称 INT8 使用 `[-128, 127]`。已有 ONNX 严格对称编码可随制品恢复。 |
| 普通 JSON2 `default_bitwidth.output`、`default_bitwidth.weight` | 将拟用作全局基线的旧 `output` 迁入 JSON1 两侧激活位宽，将旧 `weight` 迁入 `defaults.params.weight.bitwidth`。核对旧节点例外中未指定的输入和输出位宽。 |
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

## 配置校验与生效记录

开关使用 JSON 布尔值 `true`、`false`，JSON1 的普通开关也支持旧字符串 `"True"`、`"False"`。

读取 JSON1 和 JSON2 时会检查已识别字段的结构和取值。无效的浮点端口 dtype、布尔值、位宽、候选内核 dtype 和循环量化策略枚举会报错，异常指出配置来源、字段路径和错误值。JSON2 的普通覆盖、循环层通用策略和量化点的通用取值在匹配节点前校验。依赖 GRU 或 LSTM 类型的量化点约束在匹配时校验。

普通字段省略或设为 `null` 时继承上一级。未知字段、未匹配的有效规则及不适用的输入下标会报告 Warning，其他有效设置继续生效。JSON 语法错误、重复键、非有限 JSON 数值和无法同时满足的有效网格请求会报错。

标准流程在 `run.json` 记录配置来源和快照，应用 JSON2 时可在 `run.log` 查看节点命中及生效配置。ONNX PTQ 的 `.meta.json` 可查看 `quantization_report` 和 `config_warnings`。`run_onnx_ptq()` 的普通 bias 报告区分请求设置和对齐后的实际格式。 [校准前核对实例名、端口和生效设置](Quant_operators.md#在模型中核对)

## 校准和 Power-of-2

校准必须使用能代表实际输入分布的数据：

```python
import torch
import aimet_torch.v2 as aimet

sim.model.eval()
with torch.no_grad(), aimet.nn.compute_encodings(sim.model):
    for index, (inputs, _) in enumerate(calib_loader):
        if index >= 100:
            break
        sim.model(inputs.to(device))
```

目标后端需要累加器网格时，在校准后调用 `align_bias_scale(sim.model)`，
以 `Sb = Sx * Sw` 计算普通层 bias 的编码，位宽取自 `bias_alignment.bitwidth`，默认 32。传入 ONNX QuantSim 时，该函数会调用
`align_onnx_bias_scale()`。随后用验证集评估 PTQ。

Power-of-2 是按目标后端要求选用的阶段，PTQ 和 QAT 本身不要求执行此转换。
需要 Po2 时，用以下接口调整 scale。若此前已执行 bias 累加器对齐，转换后再次调用对齐函数，
使 bias 使用新的输入和权重 scale。KWS 和 ONNX 示例都展示了独立的 Po2 转换步骤。

```python
from aimet_torch.utils_rx import apply_power_of_2_workflow

apply_power_of_2_workflow(
    sim.model,
    align_bias_scale=False,
    verbose=True,
)
```

选择了目标后端所需的转换后，即可评估、按需做 QAT 并导出。底层
`apply_power_of_2_workflow(..., align_bias_scale=True)` 也支持转换后对齐 bias。

`apply_power_of_2_workflow()` 的 `method`、`tolerance` 同时传给普通量化器和原生
QuantGRU / QuantLSTM，默认分别为 `"cover_range"`、`0.02`。这两个参数控制
Po2 转换，不改变此前选择的 MinMax、SQNR 或 Percentile 校准方法。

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
已选用累加器 bias 网格时，转换后重新对齐，再评估或导出。

返回值保留原有统计字段，并增加 `verification`：`generic` 记录普通量化器数量，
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

该对齐不覆盖原生 QuantGRU/QuantLSTM 内部 bias。循环算子当前保留独立配置的
bias 编码，再重缩放到乘积 scale 的累加域；它与 INT32、`Sb = Sx * Sw` 的直接
累加方案存在设计差异，详见 [Bias 编码差异](QuantLSTM_integration.md#bias-编码差异)。

## QAT 和重新加载

进入 QAT 前应冻结量化参数，并在训练模式下保持 BatchNorm 统计量冻结：

```python
from aimet_torch.utils_rx import freeze_quantizer_parameters
from aimet_torch.utils_rx import set_train_mode_freeze_bn

freeze_quantizer_parameters(sim.model, freeze_bn_affine=True)
set_train_mode_freeze_bn(sim.model)
```

冻结和创建训练 optimizer 应在校准及所选的 bias 对齐和 Po2 转换后执行。
恢复已有编码时，在编码加载完成后执行。CPU 只支持校准
和 PTQ；浮点训练与 QAT 使用 CUDA。

恢复顺序取决于权重的保存形式。KWS 保存的是主权重，先严格加载到对应模型，再创建
QuantSim、应用相同配置并加载编码；完整 QuantSim `state_dict` 则要求匹配的量化模型。
保存方式、代码片段和输出对照见
[权重和编码恢复](Export_and_reload.md#权重和编码恢复)。

## 分阶段量化

每个模型根据自身结构与精度评估维护阶段划分、配置、校准数据、权重和评估结果。
使用 `StagedQuantizationManager` 时，在各阶段的 `node_override_config_file` 指定 JSON2。
该路径相对于阶段配置文件所在目录。调用 `prepare_stage(..., apply_node_overrides=False)`
可跳过该阶段的节点覆盖。
新阶段可通过 `load_quantizer_encodings(..., allow_overwrite=False)` 锁定已确认的编码，
避免后续校准覆盖。保存、筛选和精确网格恢复规则见
[分阶段编码保存与恢复](Export_and_reload.md#分阶段编码保存与恢复)。

## 检查清单

- 指定基础配置时，ONNX PTQ 的 `base_config_file` 或 PyTorch QuantSim 的 `config_file` 指向实际存在的 JSON1 文件。
- 基础配置在创建 QuantSim 时加载。节点覆盖配置在校准前应用。
- 百分位参数在 `compute_encodings` 前设置。
- 校准数据与部署输入的名称、形状、类型和分布一致。
- 校准包含所有启用的 bias。目标要求累加器编码时，在校准和 Po2 转换后按当前输入与权重 scale 对齐 bias。
- QuantGRU / QuantLSTM 配置在校准前加载，并使用共享校准过程。
- QAT 前冻结量化参数和 BatchNorm。
- 重建模型使用与训练侧相同的模型预处理和量化配置。
- 性能或精度结论包含模型版本、数据集、配置和复现命令。
