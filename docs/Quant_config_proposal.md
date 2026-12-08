# rx-met 量化配置规整方案

**状态为首轮实施基线，本文简称的 b2 指 rx-met 1.1.3b2。** 本方案覆盖 PyTorch v2 和 ONNX PTQ。字段、解析规则及示例以本版为准，后续调整依据第 7 节的验证结果。

**JSON1 管通用规则，JSON2 管特定节点的例外。** 普通量化器的全模型设置集中在 JSON1 的 `defaults`。`defaults.activations` 配置输入输出激活，`defaults.params.weight` 和 `defaults.params.bias` 分别配置权重和偏置。算子类型在 `op_type` 中只写差异。原生 GRU/LSTM 在 JSON1 顶层用 `GRU_config`、`LSTM_config` 设置各自的整类规则。JSON2 在 `layer_name_config` 中按名称逐字段覆盖。未命中的节点沿用 JSON1。

为兼容 b2，JSON2 顶层也接受 `GRU_config`、`LSTM_config`。两份用户显式提供的整类声明在互补字段处合并，同字段同值接受、异值报冲突。运行入口自动提供的内置默认值按缺省来源处理。仅显式给出旧 JSON2 原生块时，它能覆盖内置值。类型声明一致后，节点例外可以使用不同值。省略 JSON2 与传入空对象等效。

输入、输出、权重和 bias 分别决定是否量化。QuantSim、评估和导出共用同一份生效结果。TE/GRU 选择是配置用例，设备与引擎名称由具体项目解释。

## 1. 配置入口

| 入口 | 规整后的职责 | 相对 b2 |
| --- | --- | --- |
| JSON1 基础配置 | `defaults` 给出激活和各参数角色的默认值，`op_type.<类型>` 逐字段覆盖。算子组合、模型 I/O 和顶层 `GRU_config`、`LSTM_config` 也在这里声明。ONNX 示例用 `--config-file`，QuantSim 构造和标准 PTQ 函数用 `config_file`。 | 移除顶层 `params`，激活默认块改名为 `activations`，参数粒度归入对应角色。迁移见第 3.3 节 |
| JSON2 节点例外 | `layer_name_config` 按名称给普通和原生节点设置例外。ONNX 示例用 `--quant-config`，`run_onnx_ptq()` 用 `bitwidth_config_file`。Torch 和 ONNX 的混合精度应用函数都用 `config_file` 读取这份文件。 | 拟移除普通层的三个顶层字段。保留两个原生类型兼容入口，见第 3 节 |
| 运行参数 | ONNX 的 `activation_type`、`param_type` 提供初始类型与位宽。校准方法 `quant_scheme`、`percentile_value`、整图 `enable_po2`、`po2_method`、`po2_tolerance`、普通 bias 的 `bias_bitwidth`、provider、校准与验证数据由运行入口提供。 | 沿用。原生层的局部 Po2 策略由原生配置解释 |
| 制品与恢复 | clean ONNX 与编译器 JSON 配套。AIMET encodings 用于恢复量化网格，运行元数据记录评估策略和结果。 | 保留制品职责，修正共享端口的归属，记录浮点评估格式 |

库的 JSON1 参数 `config_file` 使用文件路径。省略或传入 `None` 时，PyTorch v2、直接创建 ONNX QuantSim 和标准 ONNX PTQ 都使用 RX 内置基础规则。字符串按路径解析，缺失路径会报错。旧 AIMET 预设调用的迁移见[量化配置参考](Quant_config.md)。ONNX 制品含规则快照时按快照重建，缺少快照的旧制品可通过 `config_file` 提供 JSON1 路径。

例如，普通层的初值可以在 ONNX 入口设为 `activation_type="int16"`、`param_type="int8"`。若 JSON1 明确指定 Conv 的输出为 8 位，该类型的输出取 8 位。b2 的 `run_onnx_ptq()` 在省略 JSON2 时会加载示例位宽文件。新规则将省略 JSON2 和传入内容为 `{}` 的文件都解释为“无节点例外”。使用示例配方时显式传入对应文件。[量化配置参考](Quant_config.md) · [ONNX PTQ 入口](../src/aimet_onnx/rx_ptq/pipeline.py)

## 2. JSON1 通用规则

填写普通量化规则时先看 `defaults`。对卷积 `Y = Conv(X, W, B)`，在 `activations` 里设置 `X` 和 `Y`，在 `params.weight` 里设置 `W`，在 `params.bias` 里设置 `B`。JSON1 中出现的 `params` 统一按角色组织，每个角色内部才填写量化属性。第 6.1 节给出完整示例。

| 位置 | 字段与目标行为 |
| --- | --- |
| `defaults.activations` | 分别控制输入和输出的整数量化开关、位宽、符号和对称性。每侧还可独立设置逐通道开关和轴，默认逐张量。全局设置针对每一侧给出单值。[激活粒度字段与限制](Quant_config.md#普通激活粒度) |
| `defaults.params.weight`、`defaults.params.bias` | 每个角色均可明确填写五项属性。`is_quantized` 管启停，`bitwidth` 管位宽，`signed` 管整数符号，`is_symmetric` 管对称性，`per_channel_quantization` 管本参数的逐通道粒度。权重与 bias 独立设置。普通 bias 的对齐规则见第 5 节。 |
| `defaults.params.<其他角色>` | 按前端实际识别的角色名填写，例如 ONNX BatchNormalization 的 `running_mean`、`running_var`。每个角色可使用上面同一组属性。 |
| `defaults.supported_kernels` | 可选字段，声明供检查或混合精度搜索使用的候选精度组合。 |
| `op_type.<ONNX 类型>` | 用 `Add`、`Conv`、`Gemm` 等类型名覆盖通用规则。激活端口字段直接写在类型内。`input_bitwidth`、`input_signed`、`input_per_channel_quantization`、`input_channel_axis` 各自可填写一个值或按输入编号排列的列表。`encoding_constraints` 限定输出编码范围，`supported_kernels` 声明候选核组合。参数写入 `op_type.<类型>.params.<角色>`，角色名和属性与 `defaults.params` 相同。 |
| 顶层 `GRU_config`、`LSTM_config` | 分别声明所有原生 GRU、所有原生 LSTM 的设置。两种算子均用 `quantization_config` 设置整层量化，用 `operator_config` 设置各量化点。省略的原生字段由算子解析。 |
| `defaults.activations` 和 `op_type.<类型>` | 平铺字段 `unquantized_input_dtype`、`unquantized_output_dtype` 分别设置未整数量化的输入和输出格式。类型例外可直接写 `op_type.Add.unquantized_input_dtype`。生效条件见第 4 节。 |
| `supergroups`、`supergroup_pass_list` | 沿用算子组合和已有图处理。融合后消除的内部端口、原生层内部量化点按对应实现管理。 |
| `model_input`、`model_output` | 两个字段继续按 b2 使用，留空表示沿用现有模型 I/O 默认处理。独立外部网格的配置暂缓讨论。 |

JSON1 和 JSON2 的开关使用 JSON 布尔值 `true`、`false`。旧版 JSON1 普通层的 `"True"`、`"False"` 仍可读取。普通可选字段取 `null` 表示未设置。两个前端先识别键名和位置，再处理继承。只含默认占位的类型规则不形成覆盖。第 6.1 节给出高级选项的填写示例。整项已知叶字段均为 `null` 时默认未启用。明确选用的内核或范围必须能通过对应格式校验。拼写导致的无法识别项如何告警、缺少必填项时怎样处理，见第 7.1 节。逐端口列表中的 `null` 保留下标。原生有效字段再交给原生接口校验。[b2 JSON1 schema](../src/aimet_common/quantsim_config/quantsim_config_schema.py) · [b2 语义校验](../src/aimet_common/quantsim_config/json_config_importer.py)

**逐字段继承。** 普通激活依次读取前端初值、`defaults.activations`、`op_type.<类型>` 的端口字段、匹配的 JSON2 节点字段。普通参数只读取同一角色，顺序如下。启停字段的 `false` 表示关闭，字段省略或普通可选字段取 `null` 表示沿用前级。

| 参数字段的读取顺序 | 范围 |
| --- | --- |
| 1. 前端初值 | 对应标准基础设置与调用入口在当前图为该角色建立的值。以适用参数完成默认配置后的状态为基线，内部初始化期间暂时关闭量化器的中间值不参与继承。 |
| 2. `defaults.params.<角色>` | 该角色在全模型的默认值 |
| 3. `op_type.<类型>.params.<角色>` | 该算子类型对同一角色明确填写的字段 |
| 4. JSON2 匹配到的节点规则 | 该节点明确配置的字段 |

例如，Conv 只写 `op_type.Conv.params.weight.bitwidth` 时，位宽取类型规则，权重开关和粒度沿用 `defaults.params.weight` 对应字段。bias 仍读取自己的规则。未列出的其他角色沿用其前端初值，启停状态可以在生效报告中核查。b2 通过 `defaults.params` 里的普通字段给参数设置共同值。此前审核稿提出的参数角色 `"*"` 没有 b2 通配语义，本方案移除该写法。JSON1 的 `defaults.params` 和 `op_type.<类型>.params` 只接受具体角色，JSON2 的节点名称模式继续按第 3 节匹配。[b2 配置格式](../src/aimet_common/quantsim_config/quantsim_config_schema.py)

**参数粒度与 bias 对齐。** 每个参数可按其角色选择逐张量或逐通道，具体通道轴受算子、张量形状及前端能力约束。bias 关闭时可以独立调整权重。若启用普通 bias 对齐，权重有多个输出通道 scale 时，bias 网格也要能容纳各通道的 `Sx × Sw[c]`。只给整个 bias 分配一个 scale 会导致对齐报错。JSON2 的普通节点字段 `per_channel_quantization` 保留 b2 的权重粒度含义。[Torch 对齐检查](../src/aimet_torch/utils_rx.py) · [ONNX 对齐检查](../src/aimet_onnx/rx_ptq/po2.py)

**单值与逐输入设置。** JSON1 的 `op_type.<类型>` 和 JSON2 的普通节点规则各保留一项 `input_bitwidth` 和一项 `input_signed`。单值作用于所有适用的数据输入，列表按模型输入端口编号对应。`null` 或未列出的下标保留进入本级前该端口的值。例如两个 Add 输入原先均为 INT8，`"input_bitwidth": 16` 得到 INT16 / INT16，`"input_bitwidth": [16, null]` 得到 INT16 / INT8。`input_signed` 遵循相同规则，两份文件中都可写 `"input_signed": [false, null]`。位宽和符号都不会自行开启端口量化。参数、索引和控制输入保持各自角色，端口号不因跳过这些输入而重排。标量广播只访问适用的数据输入。列表若对实际存在的参数、索引或控制端口明确给值，按第 7.1 节发 Warning、指出端口角色并跳过该项。

标量 `output_bitwidth` 对各个适用的浮点数据输出生效。例如返回 `(values, indices)` 时只影响 `values`。b2 JSON2 的 Torch 入口只处理第 0 路输出，ONNX 遍历有效输出。迁移多输出 Torch 配方时，应核对其他浮点输出的有效位宽。[Torch 当前实现](../src/aimet_torch/utils_rx.py) · [ONNX 当前实现](../src/aimet_onnx/rx_ptq/mixed_precision.py)

**整数符号与对称性。** `input_signed`、`output_signed`、参数的 `signed` 选择有符号或无符号码域。完整 INT8 是 `[-128, 127]`，完整 UINT8 是 `[0, 255]`。`input_symmetric`、`output_symmetric` 和参数的 `is_symmetric` 决定相应量化器是否做对称标定。无符号对称网格使用零点 0，负值会截到 0。

普通有符号对称 INT8 使用完整码域 `[-128, 127]`。例如权重设置 `"is_symmetric": true` 时执行对称标定。b2 的 ONNX 严格对称模式使用 `[-127, 127]`。旧 `strict_symmetric` 写法的处理见第 3.3 节。[整数码域](../src/aimet_common/quantization_grid.py)

**输入和输出对称性。** 普通激活只写 `input_symmetric` 和 `output_symmetric`。两个方向在标准整数 PTQ 初始基线中都为 `true`。例如 Conv 只写 `"input_symmetric": false`，输出仍继承对称设置。参数或原生内部点已经定位到一个量化对象，继续使用该对象自己的 `is_symmetric`。

### 2.1 字段来源与取舍

下表对照 b2 仓库随附的 AIMET QuantSim 基础 JSON1、rx-met 混合精度 JSON2 和原生接口。“Torch v2”指执行前端，字段归属以实际读取器及仓库历史为准。[基础 JSON1 schema](../src/aimet_common/quantsim_config/quantsim_config_schema.py) · [rx-met JSON2 读取器](../src/aimet_common/mixed_precision.py)

| 配置项 | 来源和实际差异 | 本方案采用的写法 |
| --- | --- | --- |
| `input_bitwidth` / `input_bitwidths`，`input_signed` / `input_signeds` | 两组均来自 rx-met JSON2。仓库历史 `d7ac2df` 在已有单值位宽上增加逐输入列表，`cd4cae5` 在同一混合精度层增加整数符号及其列表。b2 的基础 JSON1 算子 schema 没有这四个字段。 | 普通类型规则和节点例外统一用单数键，值可以是标量或数组。默认模板只列单数。 |
| 普通激活 `is_symmetric` / `input_symmetric` / `output_symmetric`，参数的 `is_symmetric` | b2 基础 JSON1 的激活共同设置可作用于输入和输出，rx-met JSON2 已能分别设置两侧。前一版稿允许这三项在同一激活规则里层叠。参数的同名字段只控制相应参数。 | 激活共同开关退出新格式。保留两侧独立字段、参数及原生字段。 |
| 量化开关、`bitwidth`、`signed`、`unquantized_*_dtype` | 基础 JSON1 已有端口开关。普通位宽和独立 INT/UINT 来自 rx-met 混合精度设置，本次扩展到 JSON1。未量化浮点端口舍入是本提案新增。 | 分别控制启停、整数码宽、码域符号和浮点评估精度。旧 `unsigned_symmetric`、`strict_symmetric` 按第 3.3 节处理。 |
| `supported_kernels` 内的 `bitwidth/dtype`、`encoding_constraints` | 均为 b2 基础 JSON1 配置。前者描述允许的精度组合，后者在两个前端均落到输出激活编码范围。 | 两项独立可选，模板默认均不施加限制。 |
| `supergroups` / `supergroup_pass_list`，`model_input/model_output` / 逐算子端口开关 | 基础 JSON1 的前两项分别描述有序图模式和按名称选择的图处理。后两组作用域分别是整图边界和节点数据端口。b2 的 ONNX 基础配置器读取 `supergroup_pass_list`，随附的 Torch 基础配置器没有对应命名 pass 的消费入口。 | 保留各自入口。当前前端未识别的显式处理名称按第 7.1 节提示。 |
| 全局、类型与命名节点的同名量化字段，`per_channel_quantization`，普通 bias 位宽 | 全局和类型分别给全模型和一类算子赋值。b2 的 JSON1 粒度按适用参数传播，普通 JSON2 的同名字段只改节点权重。普通 bias 的 JSON 位宽是预设，运行参数 `bias_bitwidth` 决定累加器对齐后的位宽。 | 按对象和层级继承。JSON1 粒度归入参数角色，JSON2 保留原有的节点权重粒度入口。 |
| GRU/LSTM 内部的符号、粒度、Po2 和两份文件中的同名类型块 | 原生包拥有内部量化点。旧 GRU 使用 `use_po2_scale` 或 `use_pot2_scale`，旧 LSTM 使用 `quant_config.scale_mode`。GRU 权重与 bias 的 `is_symmetric: true` 是校准约束。 | 两种算子共用整层设置 `quantization_config` 和量化点设置 `operator_config`。旧字段归一化和冲突检查见第 3.2 节。 |

**固定范围与对称性有一处实际耦合。** b2 的 Torch v2 和 ONNX 在发现固定范围两端近似互为相反数时，会将输出量化器设为对称。例如同时请求 `"output_symmetric": false` 和 `"encoding_constraints": {"min": -1, "max": 1}` 时，前端有可能覆盖显式开关。本方案要求按生效的输出对称性和范围共同设置量化器。若前端无法同时兑现两项有效请求，校准前报出具体节点和两个字段。该情形不属于拼写 Warning。[Torch v2 范围处理](../src/aimet_torch/v2/_builder.py) · [ONNX 范围处理](../src/aimet_onnx/quantsim_config/quantsim_config.py)

**候选核在哪一步生效。** 例如 `defaults.supported_kernels` 列出 A8W8、A16W8，`op_type.Conv.supported_kernels` 只列 A8W8。Torch QuantSim 构造时会对有候选表的模块检查当时的激活与权重格式。如果该 Conv 当时是 A16W8，b2 默认记一条不在候选表内的 Warning。强制用目标精度改写量化器的开关默认关闭。

ONNX QuantSim 会记录候选表。若调用自动混合精度搜索，调用方也给出 A8W8、A16W8 两个候选，则在默认的 `use_all_amp_candidates=False` 下，Conv 组只保留 A8W8。没有类型专用候选的组可使用上述全局候选表。`use_all_amp_candidates=True` 时跳过这项限制。手工固定 A16W8 的标准 PTQ 流程不启动搜索，实际位宽由量化器配置决定。[Torch 构造期检查](../src/aimet_torch/_base/quantsim.py) · [默认强制开关](../src/aimet_common/quantsim_config/quantsim_config.py) · [ONNX 混合精度候选筛选](../src/aimet_onnx/amp/mixed_precision_algo.py)

其余字段的消费位置及候选核目标约束开关见基线代码。[公共核配置](../src/aimet_common/quantsim_config/quantsim_config.py) · [Torch 基础配置](../src/aimet_torch/quantsim_config/quantsim_config.py) · [ONNX 基础配置](../src/aimet_onnx/quantsim_config/quantsim_config.py) · [Torch JSON2](../src/aimet_torch/utils_rx.py) · [ONNX JSON2](../src/aimet_onnx/rx_ptq/mixed_precision.py)

## 3. JSON2 节点例外与旧字段迁移

| 位置 | 字段与目标行为 |
| --- | --- |
| `layer_name_config` | 用精确名称或含 `*` 的通配符指定节点例外。Torch 使用准备后的模块名，ONNX 使用节点名以及工具支持的规范化别名。 |
| 普通层的开关和位宽 | `disable_quantization: true` 表示整节点关闭。节点规则用 `is_input_quantized`、`is_output_quantized`、`params.<角色>.is_quantized` 明确启停。`input_bitwidth` 接受单值或逐输入列表，`output_bitwidth`、`weight_bitwidth`、`bias_bitwidth`、`param_bitwidth` 各控制对应对象。普通层位宽范围为 2 到 32，执行能力由前端和算子校验。 |
| 普通层的符号、对称性和粒度 | `input/output/weight/bias/param` 可设置 `*_signed` 和 `*_symmetric`。`per_channel_quantization` 控制权重。`input_per_channel_quantization`、`output_per_channel_quantization` 控制普通激活，可配合 `input_channel_axis`、`output_channel_axis`。输入的符号、逐通道开关和轴可为单值或逐端口列表。`param_*` 用于其他参数角色。 |
| 原生节点例外 | 在 `layer_name_config["<实际名称>"]` 中使用 `quantization_config` 和 `operator_config`。例如 GRU 节点写 `operator_config.output.bitwidth`，LSTM 节点写 `operator_config.cell_state.bitwidth`。 |
| 顶层 `GRU_config`、`LSTM_config` | b2 原生类型配置的兼容入口，每块对该类型的所有原生节点生效。新配方将这两块放在 JSON1。 |

原生字段在两份文件中都沿用原生类型，例如 `use_quantization` 用 JSON 布尔值，GRU 的 `quantization_granularity` 用 `"PER_CHANNEL"`，LSTM 的 `granularity` 用 `"per_channel"`。

### 3.1 普通节点的解析顺序

1. 按第 2 节的继承顺序解析 JSON1，得到每个节点、端口和参数的基线。融合、控制端口和原生层归属参与合法性校验。
2. 对可适用的普通节点规则忽略未知字段。若规则中没有有效设置，则跳过它，再做匹配。含有效字段的精确名称优先，否则取文件中首条有有效设置的匹配通配符。仅把选中规则明确写出的字段覆盖到 JSON1 基线上。没有命中时沿用第 1 步的完整结果。第 7.1 节规定须报告的零命中情形。
3. 开关和位宽独立解析。单写位宽、符号、对称性或粒度只改变对应设置。JSON1 中的浮点 dtype 也仅影响未启用整数量化的数据端口。例如，某节点在 JSON1 中关闭输入量化，在 JSON2 中只写 `input_bitwidth: 16` 时，其输入仍为浮点。要开启该输入，应在节点规则中明确写 `is_input_quantized: true`。
4. `disable_quantization: true` 屏蔽该节点自身负责的普通输入、输出和参数量化。`false` 与省略此字段等价，各开关沿用 JSON1，只有该节点明确写出的单项例外生效。若同时写整层关闭和单项显式开启，校验指出同一规则中的冲突字段。下游节点的开关按下游自己的配置处理。

### 3.2 GRU/LSTM 的类型规则与节点规则

两种原生算子均使用 `quantization_config` 设置整层开关 `use_quantization`、`scale_mode`、`po2_method` 和 `po2_tolerance`。`scale_mode` 取 `"affine"` 或 `"pot2"`。`operator_config` 按量化点名称设置属性。

| 用户填写的位置 | 作用范围 | GRU 的写法 | LSTM 的写法 |
| --- | --- | --- | --- |
| JSON1 顶层 | 整类，推荐入口 | `GRU_config.operator_config.output.bitwidth` | `LSTM_config.operator_config.cell_state.bitwidth` |
| 旧 JSON2 顶层 | 整类，兼容 b2 | 同 JSON1 | 同 JSON1 |
| JSON2 的 `layer_name_config["<节点名>"]` 内 | 匹配的原生实例 | `operator_config.output.bitwidth` | `operator_config.cell_state.bitwidth` |

1. **确定类型规则。** 按原生字段名比较两份文件中显式给出的配置项，包括同一内部量化点的各个属性。只出现一次的字段取该值，两处同值合并。若同一字段在两处显式取值不同，校准前报错并列出两份文件、字段路径和两个值。提示将整类规则统一到 JSON1，或将只属于某节点的值移到 JSON2 的 `layer_name_config["<节点名>"]`。两个显式类型块在匹配实例前就要核对，当前图缺少该类型或存在节点例外时也能发现冲突。沿用的原生字段别名先规范为同一字段，说明性的 `comment` 不参与取值冲突判断。
2. **按名称选择例外。** Torch 使用准备后模型的完整模块名，ONNX 使用原生适配器对应的 `node.name`。可从生效报告核对。名称写在 `layer_name_config` 下，点号等字符是名称的一部分。先按本实例的原生类型清理候选规则，跳过清理后没有有效字段的项。再选有有效字段的精确名称，否则取文件中首条有效的匹配通配规则。例如对 LSTM 填写 GRU 的 `update_gate_input` 时，该量化点告警并跳过，合法的 LSTM 设置继续生效。
3. **按字段得到实例配置。** 每个字段优先取命名规则的显式值，其次取整类规则的显式值，其余按原生接口的缺省语义解析。只改位宽会保留从类型规则继承的符号、粒度和其他量化点。两个类型块和节点例外都省略时，沿用当前实例已有的原生配置。普通量化器的 A16W8 只设定普通网格，原生 A16 激活与 W8 权重按各自内部点配置，原生 bias 有独立网格。[QuantGRU 配置](../operators/quant-gru/pytorch/config/README.md) · [QuantLSTM 配置](../operators/quant-lstm/docs/configuration.md)

**省略整层开关的结果。** 两种算子均读取 `quantization_config.use_quantization`。类型和节点都省略开关时，采用入口已建立的启停状态。独立构造两种模块时默认关闭，Torch 整数 QuantSim 初始化时开启，Torch 浮点 QuantSim 保留原状态，ONNX 原生适配器创建模块时显式开启。要让各入口得到相同的开关，可在 JSON1 显式填写。[Torch 初始化](../src/aimet_torch/native_recurrent.py) · [ONNX GRU 适配器](../operators/quant-gru/pytorch/quant_gru_onnx.py) · [ONNX LSTM 适配器](../operators/quant-lstm/pytorch/quant_lstm_onnx.py)

**原生接口的职责。** RX 读取两份 JSON、归一化旧字段并合并类型与节点规则。Torch 和 ONNX 将合并后的配置字典与节点名传给原生 `prepare_rx_config`，由算子预检并应用。原生模块可独立通过 `load_bitwidth_config` 加载同一结构，完成校准和推理。RX 流程遇到不支持新结构的旧原生包时会提示安装匹配的版本。[RX 合并](../src/aimet_common/rx_recurrent_config.py) · [GRU 加载](../operators/quant-gru/pytorch/quant_gru.py) · [LSTM 加载](../operators/quant-lstm/pytorch/lstm_aimet.py)

**旧 LSTM 的配置来源。** 旧 `quant_config` 兼容内嵌对象、JSON 字符串和原生配置文件路径。相对路径以运行进程的当前工作目录为准。RX 展开引用后比较显式字段，保存 ONNX 规则快照时内嵌引用内容。新结构由 LSTM 内部提供 `schema_version`。独立使用 `load_quant_config` 时按原生 override schema 填写。[引用展开](../src/aimet_common/rx_recurrent_config.py) · [原生 override schema](../operators/quant-lstm/schemas/lstm_quant_override.schema.json)

### 3.3 b2 迁移范围

1.1.2 和内部测试版的旧配方均可按下表迁移同名字段，迁移时以旧配方实际生效的值为准。新格式只执行本稿保留的普通配置键。对已移除的普通键记 Warning，列出原路径和适用的迁移提示，跳过旧项。旧原生字段兼容读取并提示迁移，归一到第 3.2 节的统一结构。

| b2 的写法或行为 | 迁移到新方案 |
| --- | --- |
| GRU 的 `default_config` | 整层启停改用 `quantization_config.use_quantization`，取 `disable_quantization` 的反值。旧 `use_po2_scale` 或 `use_pot2_scale` 为 `true` 时使用 `"scale_mode": "pot2"`，为 `false` 时使用 `"affine"`。Po2 策略字段移到 `quantization_config`。 |
| LSTM 的顶层 `use_quantization` 和 `quant_config` | 启停、缩放模式与 Po2 策略移到 `quantization_config`，`quant_config.operators` 的点位移到 `operator_config`。原生 `schema_version` 由 LSTM 接口提供。 |
| JSON1 的 `defaults.hw_version` | 删除。该键是 AIMET 的旧硬件版本入口，会触发 HTP 特定规则，与 rx-met 自研芯片的 TE/VE 配置没有对应关系。若读到旧键则按第 7.1 节发 Warning 并忽略，适配器不向底层传入它。需要保留旧配方某个算子的位宽或对称性时，在该类型或节点显式填写。[b2 MatMul 版本分支](../src/aimet_onnx/quantsim.py) |
| JSON1 的 `defaults.strict_symmetric` | 删除。读到该键时发 Warning 并忽略。重新校准按各量化点的符号和对称性设置执行，有符号对称 INT8 使用 `[-128, 127]`。已有的 ONNX 严格对称编码可随制品恢复。 |
| JSON1 的 `defaults.ops` | 将端口开关迁到 `defaults.activations`。旧激活 `is_symmetric` 的显式值同时迁到 `input_symmetric` 和 `output_symmetric`。旧类型层的共同开关同样展开，其余类型端口字段仍写在 `op_type.<类型>`。参数角色的 `is_symmetric` 保留原义。 |
| JSON1 的 `defaults.params` 直接包含 `is_quantized`、`is_symmetric` 等属性 | 按旧前端和目标模型列出原配置实际影响的参数角色，将这些值分别写到 `defaults.params.<角色>`，然后合并旧的角色例外。跨模型配方取目标模型角色的并集，新增模型时核对其新增角色。 |
| JSON1 顶层 `params.<角色>` | 将在旧前端实际生效的字段并入 `defaults.params.<角色>`。旧的空对象 `"params": {}` 直接删除。`op_type.<类型>.params.<角色>` 继续作为类型覆盖。若仍有顶层 `params`，记 Warning 并跳过该旧块，提示新的角色路径。 |
| JSON1 的 `defaults.per_channel_quantization` 和 `op_type.<类型>.per_channel_quantization` 对算子的参数量化器生效 | 在对应范围对每个实际受影响的角色分别写 `per_channel_quantization`，例如全局的 `defaults.params.weight`、`defaults.params.bias`，或类型内的 `op_type.Conv.params.weight`、`op_type.Conv.params.bias`。其他实际受影响的角色也要展开。旧 JSON2 类型规则的同名字段只迁到 `op_type.<对应类型>.params.weight`。 |
| JSON1 的 `defaults.unsigned_symmetric` 全局改变普通整数网格的符号 | 将旧 `"True"` 映射为 `defaults.activations.input_signed`、`defaults.activations.output_signed` 及各受影响 `defaults.params.<角色>.signed` 的 `false`，旧 `"False"` 对应有符号默认。保留旧配置中实际生效的局部符号、对称性。 |
| `default_config.disable_quantization: true` 会屏蔽未匹配的普通层 | 在 `defaults.activations` 关闭两侧开关，并在每一个实际受影响的参数角色中写 `"is_quantized": false`。逐项核对类型的显式开启，避免在原本被屏蔽的节点恢复量化。按旧规则实际放行的类型或实例再在 `op_type` 或 JSON2 中开启所需端口和参数。旧值 `false` 不施加默认屏蔽。 |
| `default_bitwidth` 为未匹配的普通层设置位宽，`default_config.signed` 独立提供符号回退 | 拟作为全局基线的旧 `output` 填入 JSON1 的 `defaults.activations.input_bitwidth`、`defaults.activations.output_bitwidth`，旧 `weight` 填入 `defaults.params.weight.bitwidth`。核对已命中旧例外而未填写相应位宽的端口。旧 `signed` 按原覆盖范围迁到激活的 `input_signed`、`output_signed` 和参数的 `signed`。 |
| `layer_type_config` 用 `Quantized*` 类型名配置整类算子 | 等价的通用字段迁到 JSON1 的 `op_type` 与对应参数角色。b2 中精确名称整条优先于类型，类型优先于通配符。迁移后，名称或通配符只覆盖 JSON1 类型基线中的指定字段。迁移报告须列出这些规则重叠的节点。若 Conv 维数、静态权重或双动态输入 MatMul 等旧条件无法等价映射，逐实例写例外或明确接受范围变化。 |
| b2 JSON2 的 `input_bitwidths`、`input_signeds`，以及前一版稿在 JSON1 类型层的这两种拼写 | 迁移时将列表写入相同范围的 `input_bitwidth`、`input_signed`，移除复数键。两种拼写曾在同级并存时，b2 对已存在输入槽优先使用列表，列表中的 `null` 和未列下标保留原端口值，不自动取同级标量。按此生成一个列表。 |
| JSON2 类型规则中的 `param_bitwidth`、`param_signed`、`param_symmetric` 仅作用于 weight、bias 以外的参数 | 按模型上实际命中的其他角色，分别写入 `op_type.<类型>.params.<角色>` 的 `bitwidth`、`signed` 或 `is_symmetric`，保留 weight 和 bias 的配置。 |
| 整模型 JSON2 顶层的 `GRU_config`、`LSTM_config` 对同类原生层生效 | **保持兼容。** 可原样保留或按相同键名移入 JSON1 顶层，内部格式一致。两处同时填写时按 3.2 合并并检查冲突。实例差异写入 JSON2 的对应名称。 |
| 仅设置激活位宽可能隐式开启已关闭的点 | 想开启就补显式开关，只想预设位宽就保留关闭状态。迁移时逐端口比对有效开关和位宽。 |

旧文件里若同时写 `input_bitwidth: 8` 和 `input_bitwidths: [16, null]`，迁移后的文件应只写 `input_bitwidth: [16, null]`。直接加载未迁移文件时，复数键告警并跳过，已有单数 8 生效，两个输入都可能变为 8。Torch b2 给原本空缺的第 0 路新建量化器时，旧 `input_signeds` 的空项还可能回到同级 `input_signed`。遇到这类配方，迁移时把该路实际生效的符号写进新列表，并按需补显式启停。

ONNX 将静态 MatMul + Add 规整为 Gemm 后，b2 对原 MatMul 的名称或通配规则有专门映射。旧规则只写 `input_bitwidths: [8, 16]` 时，实际请求 A8、W16。新 JSON2 在对应节点写 `input_bitwidth: 8` 和 `weight_bitwidth: 16` 才能表达这个结果。原第二输入的符号相应迁为 `weight_signed`，实际映射到权重的对称性迁为 `weight_symmetric`。若旧规则已有 `weight_bitwidth`、`weight_signed`、`weight_symmetric` 中任一显式值，b2 会跳过这条从输入推导权重的映射，应按原有效权重设置迁移。两个动态输入的普通 MatMul 或 Add 仍可直接使用单数键的列表。[Torch 输入槽创建](../src/aimet_torch/utils_rx.py) · [ONNX Linear 映射](../src/aimet_onnx/rx_ptq/mixed_precision.py)

迁移其他角色时按实际前端核对。b2 的 Torch JSON1 角色映射识别 `weight`、`bias`，并把模块参数名 `sp_conv_3d.bias` 映射到 `bias`。旧文件中写了 `alpha` 不代表它生效。新方案拟在 Torch 继续使用已知别名，并对其余普通参数使用模块实际暴露的量化器键名。迁移报告单列旧前端未命中的角色；需要保持旧结果时，只迁移已生效的项。ONNX 按图中识别的参数角色核对。[Torch b2 角色映射](../src/aimet_torch/quantsim_config/quantsim_config.py) · [ONNX 图中参数角色](../src/aimet_onnx/meta/connectedgraph.py)

例如，入口激活为 A16，旧 `default_bitwidth.output` 为 8，旧 `conv0` 规则只写 `output_bitwidth: 8`。b2 中 `conv0` 已匹配，输入沿用 A16。若新 JSON1 把普通输入统一设为 A8，`conv0` 的输入也变成 A8。需要保留原结果时，在 JSON2 的 `conv0` 例外补写 `input_bitwidth: 16`。

## 4. 未整数量化的浮点数据端口

`unquantized_input_dtype` 和 `unquantized_output_dtype` 的取值分别为 `"float32"`、`"float16"`、`"bfloat16"`。每个方向独立按 `op_type.<类型>.<字段>` → `defaults.activations.<字段>` → `"float32"` 解析。先得到 JSON1、JSON2 共同决定的**端口有效整数开关**，再选择该端口的评估行为。权重开关独立于这两个判断。

| 输入整数量化 | 输出整数量化 | 输入评估 | 输出评估 |
| --- | --- | --- | --- |
| 开 | 开 | 输入整数网格 | 输出整数网格 |
| 开 | 关 | 输入整数网格 | 按 `unquantized_output_dtype` 舍入 |
| 关 | 开 | 按 `unquantized_input_dtype` 舍入 | 输出整数网格 |
| 关 | 关 | 按 `unquantized_input_dtype` 舍入 | 按 `unquantized_output_dtype` 舍入 |

浮点端口用标准 cast 做就近舍入，中点取偶。对浮点数据 `x` 执行 `x.to(端口格式).to(x.dtype)`，算子内部继续使用原计算精度。多输入、多输出分别处理各浮点数据端口。shape、索引、布尔控制量按原类型传递，权重和 bias 沿用参数规则。按**端口用途**保留受保护的数学字面量。例如完整 GELU 公式中的 `0.044715` 在数学端口读取原值，同一张量的普通数据消费者仍按自身端口取值。若声明的独立舍入位置被图融合消去，适配器须保留等价的舍入位置，无法表达时报告原节点和端口。[ONNX 输入角色](ONNX_PTQ_COMPILER.md#共享输入与复合算子)

- 全局只设 `unquantized_input_dtype: "bfloat16"`，再给 `op_type.Add` 的同名字段设 `"float32"`。普通浮点输入按 BF16 舍入，Add 浮点输入按 FP32，浮点输出都默认 FP32。
- 全局省略两项，只给 `op_type.Add` 的两项都设 `"bfloat16"`。只有 Add 的浮点输入和输出按 BF16 舍入。
- 仅权重量化的 Conv 可使用 W8 权重、BF16 输入舍入、FP32 输出和浮点 bias。输入先做 BF16 往返 cast，卷积使用量化再还原的权重和原计算精度。若启用普通 INT32 bias 乘积对齐，需要同时有有效的输入与权重整数 scale。

本期浮点舍入用于 PTQ 推理评估及重载评估。比较不同浮点端口格式时固定验证输入和已校准的整数编码，原始浮点模型作为精度基线。运行元数据记录生效的端口格式，浮点舍入不产生 scale 或 zero point。

## 5. 共享张量、校准与制品

- **输入按消费者处理。** 同一浮点张量送给 BF16 输入的 Add 和 A16 输入的 Conv，分别在两条分支执行 BF16 往返 cast 和 A16 量化。关闭上游 Add 的整数量化后，下游 Conv 的显式 A16 输入仍能生效。
- **输出由生产者负责。** 上游输出已舍入时，所有消费者都收到舍入后的值，下游 FP32 输入也保留这次误差。两端明确共用同一网格时只舍入一次。不同网格需要独立端口，遇到当前制品无法表达的组合时报告生产者、消费者及端口号。
- **校准与对齐。** 整数开关、位宽和粒度在校准前确定。标准 PTQ 为已启用的普通 Conv、Gemm 等 bias 按 `Sb = Sx × Sw` 对齐，最终采用有符号对称网格。对齐位宽取运行参数 `bias_bitwidth`，默认 INT32。显式关闭的 bias 保持浮点。请求 bias 对齐但关闭输入或权重量化时，预检指出节点及缺少的网格。已开启但校准后无有效 scale 时，对齐阶段报错。整图校准方法、百分位、Po2 开关、方法和容差继续由运行入口控制。执行 Po2 后再次对齐普通 bias。运行元数据记录这些参数，生效报告同时列出 bias 的请求值及对齐后的位宽、符号、对称性。[b2 对齐检查](../src/aimet_onnx/rx_ptq/po2.py)
- **导出与恢复。** 由最终量化点及其归属生成禁用点、`excluded_layers`、各节点的端口编码与参数编码。一个节点关闭自身量化时，下游的有效输入编码仍可导出。评估用的往返 cast 仅进入临时评估图，clean ONNX 保留原浮点计算。拟由标准工作流的 `.meta.json` 按稳定节点标识、输入或输出方向及端口号保存有效浮点舍入格式。重载评估从同一对 JSON 或运行时快照重新解析，核对 metadata 后在新建评估图逐端口插入一次。旧制品缺少此项时沿用原评估行为。目标设备的可部署性由对应编译器验证。[现有导出与恢复](Export_and_reload.md)

## 6. 配置示例与交付要求

### 6.1 JSON1 默认配方与字段参考

`base_config.json` 提供下方的完整 A8W8 示例，展开普通层默认值、类型覆盖和原生内部点。取值以两端入口均使用默认参数、尚未应用 JSON2 为基准。普通激活和参数的初始位宽均为 8，普通参数与输出激活的开关、对称性和粒度参照 b2 标准基础配置，未整数量化的浮点端口按 FP32。[现行基础配置](../examples/config/base_config.json) · [Torch 示例入口](../examples/quick_start_kws.py) · [ONNX PTQ 入口](../src/aimet_onnx/rx_ptq/pipeline.py)

字段参考中的具体值取标准整数 PTQ 的默认设置。`null` 表示沿用前级、由前端按图决定或该可选项未启用。例如普通输入端口是否量化由前端按图判定，输入和输出的对称性在 `defaults.activations` 分别列出。

**BN 的均值和方差。** 推理时，BatchNormalization 按通道计算 `y = gamma × (x - running_mean) / sqrt(running_var + epsilon) + beta`。这两组统计量由模型提供。示例在 `op_type.BatchNormalization.params` 下列出这两个角色，可为独立的 ONNX BN 按角色覆盖。各字段为 `null` 时沿用前端默认参数设置，显式设置 `"is_quantized": false` 可保留浮点统计量。可按原图 initializer 名称在 `*.aimet.encodings` 的 `param_encodings` 中核对编码。Torch 原生 BatchNorm 通常把这两项存为 buffer。[ONNX 角色识别](../src/aimet_onnx/meta/connectedgraph.py) · [ONNX 参数配置](../src/aimet_onnx/quantsim_config/quantsim_config.py)

BN 已折叠进 Conv 时，均值、方差的作用已体现在折叠后的权重和偏置中。标准 ONNX PTQ 在图中保留两个节点且识别到符合条件的独占 Conv→BN（推理模式、常量参数等）时，会关闭 BN 的四个参数量化器，统计量沿用浮点值。示例在 `defaults.params.weight` 和 `defaults.params.bias` 显式请求逐通道 INT8。[RX Conv→BN 处理](../src/aimet_onnx/rx_ptq/conv_bn.py) · [标准 PTQ 调用](../src/aimet_onnx/rx_ptq/pipeline.py)

对卷积 `Y = Conv(X, W, B)`，在 `op_type.Conv` 直接设置输入激活 `X` 和输出激活 `Y`，在其 `params.weight`、`params.bias` 下分别设置静态权重 `W` 和偏置 `B`。下方字段参考中 Conv 的激活字段为 `null`，每个方向沿用 `defaults.activations` 对应的值。要对所有 Conv 开启 A16 输入，可在 `op_type.Conv` 填写 `"is_input_quantized": true` 和 `"input_bitwidth": 16`。

```json
{
  "description": "标准整数 PTQ 的基础配置，包含全局默认值、算子类型规则以及 GRU 和 LSTM 的原生量化设置。",
  "defaults": {
    "comment": "全局默认值、算子类型规则和节点例外按字段依次覆盖。null 表示继承前一级规则。",
    "activations": {
      "comment": "输入和输出独立控制。未整数量化的浮点端口按指定格式舍入，再转回原数据类型参与评估。",
      "is_input_quantized": null,
      "is_output_quantized": true,
      "input_bitwidth": 8,
      "output_bitwidth": 8,
      "input_signed": true,
      "output_signed": true,
      "input_symmetric": true,
      "output_symmetric": true,
      "input_per_channel_quantization": false,
      "output_per_channel_quantization": false,
      "input_channel_axis": -1,
      "output_channel_axis": -1,
      "unquantized_input_dtype": "float32",
      "unquantized_output_dtype": "float32"
    },
    "params": {
      "weight": {
        "is_quantized": true,
        "bitwidth": 8,
        "signed": true,
        "is_symmetric": true,
        "per_channel_quantization": true
      },
      "bias": {
        "comment": "已启用且具备输入和权重 scale 的普通 bias 在标准流程中对齐到累加器网格，默认使用 INT32。",
        "is_quantized": true,
        "bitwidth": 8,
        "signed": true,
        "is_symmetric": true,
        "per_channel_quantization": true
      }
    }
  },
  "op_type": {
    "Add": {
      "comment": "输入位宽、符号、逐通道开关和通道轴可以按端口写成列表，null 保留该端口的继承值。普通激活逐通道用于模拟评估。",
      "is_input_quantized": null,
      "is_output_quantized": null,
      "input_bitwidth": null,
      "output_bitwidth": null,
      "input_signed": null,
      "output_signed": null,
      "input_symmetric": null,
      "output_symmetric": null,
      "input_per_channel_quantization": null,
      "output_per_channel_quantization": null,
      "input_channel_axis": null,
      "output_channel_axis": null,
      "unquantized_input_dtype": null,
      "unquantized_output_dtype": null
    },
    "Conv": {
      "is_input_quantized": null,
      "is_output_quantized": null,
      "input_bitwidth": null,
      "output_bitwidth": null,
      "input_signed": null,
      "output_signed": null,
      "input_symmetric": null,
      "output_symmetric": null,
      "input_per_channel_quantization": null,
      "output_per_channel_quantization": null,
      "input_channel_axis": null,
      "output_channel_axis": null,
      "unquantized_input_dtype": null,
      "unquantized_output_dtype": null,
      "params": {
        "weight": {
          "is_quantized": null,
          "bitwidth": null,
          "signed": null,
          "is_symmetric": null,
          "per_channel_quantization": null
        },
        "bias": {
          "is_quantized": null,
          "bitwidth": null,
          "signed": null,
          "is_symmetric": null,
          "per_channel_quantization": null
        }
      }
    },
    "BatchNormalization": {
      "comment": "这两个角色用于仍保留独立统计量网格的 ONNX BatchNormalization。null 继承同角色的全局设置，缺省时由前端决定。",
      "params": {
        "running_mean": {
          "is_quantized": null,
          "bitwidth": null,
          "signed": null,
          "is_symmetric": null,
          "per_channel_quantization": null
        },
        "running_var": {
          "is_quantized": null,
          "bitwidth": null,
          "signed": null,
          "is_symmetric": null,
          "per_channel_quantization": null
        }
      }
    }
  },
  "GRU_config": {
    "comment": "应用于所有 GRU 实例。quantization_config 设置整层启停和缩放策略，operator_config 设置各量化点。",
    "quantization_config": {
      "use_quantization": true,
      "scale_mode": "affine",
      "po2_method": "cover_range",
      "po2_tolerance": 0.02
    },
    "operator_config": {
      "input": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "output": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "weight_ih": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false,
        "quantization_granularity": "PER_CHANNEL"
      },
      "weight_hh": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false,
        "quantization_granularity": "PER_CHANNEL"
      },
      "bias_ih": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false,
        "quantization_granularity": "PER_CHANNEL"
      },
      "bias_hh": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false,
        "quantization_granularity": "PER_CHANNEL"
      },
      "weight_ih_linear": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "weight_hh_linear": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "update_gate_input": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "update_gate_output": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": true
      },
      "reset_gate_input": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "reset_gate_output": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": true
      },
      "new_gate_input": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "new_gate_output": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "mul_reset_hidden": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "mul_old_contribution": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      },
      "mul_new_contribution": {
        "bitwidth": 8,
        "is_symmetric": true,
        "is_unsigned": false
      }
    }
  },
  "LSTM_config": {
    "comment": "应用于所有 LSTM 实例。cell_state 是原生内部状态，可在 operator_config 中单独设置位宽。",
    "quantization_config": {
      "use_quantization": true,
      "scale_mode": "affine",
      "po2_method": "cover_range",
      "po2_tolerance": 0.02
    },
    "operator_config": {
      "input": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "output": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "cell_state": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "weight_ih": {
        "bitwidth": 8,
        "granularity": "per_channel"
      },
      "weight_hh": {
        "bitwidth": 8,
        "granularity": "per_channel"
      },
      "bias_ih": {
        "bitwidth": 8,
        "granularity": "per_channel"
      },
      "bias_hh": {
        "bitwidth": 8,
        "granularity": "per_channel"
      },
      "weight_ih_linear": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "weight_hh_linear": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "input_gate_input": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "forget_gate_input": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "cell_gate_input": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "output_gate_input": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "input_gate_output": {
        "bitwidth": 8,
        "is_unsigned": true,
        "is_symmetric": true
      },
      "forget_gate_output": {
        "bitwidth": 8,
        "is_unsigned": true,
        "is_symmetric": true
      },
      "cell_gate_output": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      },
      "output_gate_output": {
        "bitwidth": 8,
        "is_unsigned": true,
        "is_symmetric": true
      },
      "cell_tanh_output": {
        "bitwidth": 8,
        "is_unsigned": false,
        "is_symmetric": true
      }
    }
  },
  "supergroups": [
    {
      "comment": "按图连线依次填写算子类型。命中后关闭组内相连端口的量化点，组边界按各端口规则处理。null 表示未设置模式。",
      "op_list": null
    }
  ]
}
```

**普通 bias。** 模板中 `defaults.params.bias.bitwidth = 8` 是对齐前的默认配置。标准流程对已启用、适用的普通 Conv、Gemm 等 bias 按 `Sb = Sx × Sw` 对齐，最终位宽由运行参数 `bias_bitwidth` 决定，默认为有符号对称 INT32。该参数可设为 16，前提是网格能表示 bias 值。显式关闭 bias 时保持浮点。b2 JSON1 已支持配置 bias 的开关和对称性，b2 JSON2 可写 `bias_bitwidth`、`bias_symmetric`。[普通 bias 对齐](../src/aimet_onnx/rx_ptq/po2.py)

**原生默认值。** 示例列出 GRU 的 17 个和 LSTM 的 18 个内部量化点。内部点未填写的属性沿用原生实例的规则。独立模块构造及 Torch 浮点 QuantSim 的缺省开关见第 3.2 节。两种算子的原生 bias 各用自己的网格。GRU 校准要求权重和 bias 对称，LSTM 的两组权重和 bias 固定有符号对称，只接受位宽和粒度属性。GRU 的 `weight_ih_linear`、`weight_hh_linear` 以及 LSTM 的同名点均为线性分支的输出激活。[GRU 内置位宽、符号和 Po2](../operators/quant-gru/include/quantize_bitwidth_config.h) · [GRU 校准约束](../operators/quant-gru/include/gru_calibration_helpers.h) · [LSTM 原生默认配置](../operators/quant-lstm/config/defaults/lstm_quant_default_v1.json)

示例用 `op_list: null` 展示融合模式的位置。内核候选、固定编码范围、ONNX 图处理和整图输入输出属于可选设置，按需在 JSON1 中填写。

| JSON1 字段 | 要启用或覆盖时怎样填 |
| --- | --- |
| `defaults.supported_kernels`、`op_type.<类型>.supported_kernels` | 例如 `[{"activation":{"bitwidth":8,"dtype":"int"},"param":{"bitwidth":8,"dtype":"int"}}]`。全局项含 `activation`、`param`，类型项按已有 schema 可省略 `param`。 |
| `op_type.<类型>.encoding_constraints` | 例如 `{"min":0.0,"max":1.0}`，对需要固定编码范围的该类算子生效。 |
| `op_type.<类型>.input_bitwidth`、`input_signed` | Add 的两路都用 A16 时写 `"input_bitwidth": 16`。需要区分两路时写 `"input_bitwidth": [8, null]`、`"input_signed": [false, null]`，第一路预设 UINT8，第二路继承。 |
| `supergroups`、`supergroup_pass_list` | 例如 `[{"op_list":["Conv","Relu"]}]` 按数据流匹配算子组合。图处理列表按前端已注册名称填写，例如 ONNX 的 `["LayerNormalization"]`。 |
| `model_input`、`model_output` | 按 b2 的模型边界约束，分别显式写 `{"is_input_quantized": true}`、`{"is_output_quantized": true}` 可要求量化整图输入、输出。省略时由前端按图处理。 |

标准配方可直接作为流程的 JSON1。显式填写的位宽会覆盖运行入口的初值。例如希望激活始终用 16 位，修改 `defaults.activations.input_bitwidth` 和 `output_bitwidth`。希望跟随库调用的 `activation_type`，则把对应字段设为 `null` 或省略。JSON1 与旧 JSON2 同时写原生类型规则时，按第 3.2 节比较显式声明。旧 JSON2 单独管理整类设置时，可省略 JSON1 中对应的原生块。

### 6.2 从默认模板核算一份定制配方

下面单独核算 A16W8 混合精度例子。示意图含两个 Add、三个普通 Conv、两个 GRU 和两个 LSTM。以 [base_config.json](../examples/config/base_config.json) 的运行配方为起点，填写以下差异，再叠加所示 JSON2。`bitwidth` 只设位宽，启停由相应开关控制。

| 修改位置 | 本配方写入的差异 |
| --- | --- |
| `defaults.activations` | 输入和输出整数量化开关都设 `false`，两侧 `bitwidth` 都设 16，`unquantized_input_dtype` 设 `"bfloat16"`。输出浮点格式沿用默认的 `"float32"`。 |
| `defaults.params.weight`、`defaults.params.bias` | 两个角色的 `is_quantized` 都设 `false`，权重保留 8 位，bias 预设 16 位。本图的普通卷积只有这两个参数角色。 |
| `op_type.Add` | `is_input_quantized`、`is_output_quantized` 都设 `true`，`unquantized_input_dtype` 设 `"float32"`。 |
| `op_type.Conv` | `is_input_quantized`、`is_output_quantized` 都设 `true`。`input_signed`、`input_symmetric` 均设 `false` 得到非对称 UINT16 输入。`params.weight.is_quantized` 设 `true`，采用默认逐通道对称 W8。 |
| `GRU_config`、`LSTM_config` | 在 `operator_config` 下将各内部激活点的 `bitwidth` 逐点设为 16，包括输入、输出、门、GRU 的三个乘积和 LSTM 的 cell state。两组权重和两组 bias 都保持 8 位。`GRU_config.operator_config.weight_ih.quantization_granularity` 改为 `"PER_GATE"`。 |

**JSON2 节点例外**（`node_override_config.json`）

```json
{
  "layer_name_config": {
    "add0": {"disable_quantization": true},
    "conv0": {"disable_quantization": true},
    "conv2": {"output_bitwidth": 8},
    "gru0": {"operator_config": {"output": {"bitwidth": 8}}},
    "lstm0": {"operator_config": {"cell_state": {"bitwidth": 8}}}
  }
}
```

| 节点 | 命中的 JSON2 例外 | 输入 | 输出 | 权重 | bias |
| --- | --- | --- | --- | --- | --- |
| `conv0` | 显式关闭整层量化 | BF16 端口舍入 | FP32 | 浮点 | 浮点 |
| `conv1` | 无，完整继承 JSON1 的 Conv 设置 | UINT16，非对称 | INT16，对称 | INT8，对称 | 浮点 |
| `conv2` | 只改输出位宽 | UINT16，非对称 | INT8，对称 | INT8，对称 | 浮点 |

JSON2 省略 `conv1` 后，`conv1` 仍得到与 JSON1 单独运行时一致的配置。`add0` 的浮点输入、输出均为 FP32，另一个 Add 使用对称 INT16 输入和输出。即使 `conv1` 消费 `add0` 的结果，它自己的 UINT16 输入规则仍生效。

| 原生节点 | 命中的 JSON2 例外 | 可核对的有效值 |
| --- | --- | --- |
| `gru0` / `gru1` | 只有 `gru0` 改隐藏状态输出位宽 | 输出分别为 8 / 16 位。两者输入都是 16 位，输入权重都是 W8、`PER_GATE`，循环权重都是 W8、`PER_CHANNEL`。 |
| `lstm0` / `lstm1` | 只有 `lstm0` 改 cell state 位宽 | cell state 分别为 8 / 16 位。两者的隐藏状态输出都是 16 位，权重都是 W8、`per_channel`。 |

**兼容配方如何核算。** 把上例的整个 `GRU_config` 从 JSON1 原样移到 JSON2 顶层，两个 GRU 的有效结果相同。如果两份文件都提供它，只要一份显式写 `output.bitwidth=16`、另一份显式写 `output.bitwidth=8`，就会一起报出 `JSON1.GRU_config.operator_config.output.bitwidth` 和 `JSON2.GRU_config.operator_config.output.bitwidth`。上例已展示只让 `gru0` 使用 8 位时的正确位置。LSTM 的类型字段遵循同一约定。

**只开启 TE 和 GRU 的配方。** 在全局关闭普通激活的两侧开关，分别关闭模型中需保留浮点的各个普通参数角色，再按该项目的 TE 类型在 `op_type` 中开启输入、输出及所需的权重。根据模型实际参数清单检查其他角色，例如 BatchNormalization 的运行统计量。按需设置 `GRU_config`，对还含原生 LSTM 的模型设置 `LSTM_config.quantization_config.use_quantization=false`。VE 类型可分别指定未量化浮点输入和输出格式。节点特例才写 JSON2。第 6.2 节启用 Add 仅用于演示类型覆盖，TE 清单由实际模型和编译器的算子划分确定。

### 6.3 标准示例随实现交付

PyTorch 和 ONNX 标准示例默认加载 `examples/config/` 中的两份文件。直接调用库接口时，可分别传入配置文件路径，省略 `config_file` 则使用 RX 内置基础规则。第 6.2 节使用示意节点名，随包示例使用实际模型中的名称。[PyTorch 示例](../examples/quick_start_kws.py) · [ONNX 示例](../examples/quick_start_onnx_ptq.py)

| 当前文件名 | b2 示例文件名 | 用途 |
| --- | --- | --- |
| `base_config.json`（JSON1） | `mrnn_quantsim_config_custom_mixed_precision_v2.json` | 第 6.1 节的完整 A8W8 示例。普通设置和原生内部点列出默认值，类型覆盖默认继承。高级选项按第 6.1 节的填写表添加。 |
| `node_override_config.json`（JSON2） | `quick_start_full_quant.json` | 按实际节点名展示位宽例外，包括普通层端口、GRU 输出和 LSTM 的 cell state。 |

直接引用 b2 随包示例的脚本按上表替换路径，已有配方的内容按第 3.3 节迁移。ONNX PTQ 的 wheel 资源目录为 `aimet_onnx/rx_ptq/config/`，发布校验按当前文件名核对两份 JSON。[ONNX PTQ 入口](../src/aimet_onnx/rx_ptq/pipeline.py) · [wheel 资源打包](../setup.py) · [发布包校验](../scripts/release/verify_bundle.sh)

旧 JSON2 的整类写法保留在迁移说明和兼容测试。标准配方的全部整类设置集中在 JSON1。同一 JSON2 随两个 KWS 变体使用时，只含 GRU 的图可列出 LSTM 例外为零命中，反之亦然。两种变体均须能完成标准工作流。

## 7. 校验、迁移和验收

### 7.1 读取、回退与 Warning

该规则是本次拟新增的读取契约，适用于 Torch 和 ONNX 通过 rx-met 加载的 JSON1、JSON2，包括交给 GRU/LSTM 的原生块和 LSTM 引用的配置来源。b2 的基础 JSON1 使用 schema 和语义校验，普通 JSON2 的共享校验器对节点规则的未知字段会抛出 `ValueError`，有些未消费的顶层键却可能跳过。两个前端目前不能保证“未知项可见并继续”。[b2 JSON1 读取器](../src/aimet_common/quantsim_config/json_config_importer.py) · [b2 JSON2 读取器](../src/aimet_common/mixed_precision.py)

| 读取时遇到的情况 | 诊断和运行结果 |
| --- | --- |
| JSON 可解析，但键名、字段位置、参数角色、原生内部点或字符串选项无法识别 | 发 **Warning**。只忽略这一项，保留同一对象内的合法字段。普通规则按第 2 节逐字段回退，原生规则依次取命名项、类型值及原生初值。即使错误键的值是 `null` 也告警。只豁免相应格式已登记的说明性字段，如原生 `comment`。可提示相近拼写，读取器不会替用户自动改字。 |
| 显式算子类型、参数角色、图处理名、节点精确名或通配规则在本次模型/前端零匹配 | 发 **Warning**，标出规则和命中数 0，跳过它。其他节点继续按自己的匹配结果量化。普通列表中超出本实例端口数的非空下标也按零匹配处理。在 Gather 等节点显式指定索引、控制或归入参数角色的输入时，告警给出端口号和角色，仅跳过该项。已匹配的数据端口继续生效。仅加载内置默认项、或已知类型下只有全空模板占位时，没有用户要求命中的例外。未知类型或键仍按拼写问题报告。 |
| 普通旧键已移除，或遇到未知字符串值，例如 `unquantized_input_dtype: "bflaot16"`、JSON1 布尔选项写成 `"Ture"` | 发 **Warning**，给出准确路径及可用写法。已移除键按第 3.3 节提示迁移，忽略该项。逐端口列表里单个无法识别的字符串只让该下标继承，保留下标位置。 |
| 可选复合项里出现拼写错误 | 优先保留完整且可执行的部分。例如某个内核候选的必填 `dtype` 写为 `dytpe`，告警并跳过受影响的候选，其他完整候选继续参与。若该层已没有有效候选，沿用上一层。若实际开始填写且单纯缺少必填字段，按不完整配置报错。先检查同一候选中所有已识别的具体值。若还存在本身非法的有效字段，例如 `dytpe` 与 `bitwidth: 0` 同时出现，记录拼写 Warning，并以非法位宽 Error 停止。拼写告警不能掩盖独立错误。 |
| JSON 语法或编码损坏、文件不可读，或有效设置本身不合法 | 报 **Error**，在应用配置前停止。例如漏逗号或未加引号的裸字使 JSON 无法解析，同一对象重复填写同名键导致来源含糊，已识别的普通位宽 0 超出支持范围，同一原生类型字段的两个显式取值冲突，或者目标共享网格无法同时满足两项有效请求。它们没有可据以继续执行的合法请求或确定结果。 |

**执行顺序。** 解码并检查结构 → 识别各字段，收集拼写 Warning 及有效字段自身的错误 → 核对两份显式原生类型声明 → 按图匹配、选择有效规则 → 合并、核对网格冲突 → 一次应用。原生接口先展开引用。两份类型块在有效字段上的显式冲突即使该类型在图中零命中，也先报 Error。类型声明一致后，才对缺席的实例发零匹配 Warning 并跳过应用。对普通与原生的命名例外，清理后为空的精确规则或通配规则均跳过，不会遮住下一条有效规则。原生空项也不触发重新加载缺省值。

**可见性。** Warning 在读取/图匹配阶段输出到控制台。有运行日志时同步保存。`verbose=False` 也应可见。每条包含配置文件、完整 JSON 路径（含节点、角色或下标）、原键/值、忽略原因和处理结果。能确定回退来源和值时一并显示。未命中任何节点时报告命中数。按来源、路径和原因汇总，不在每个推理批次重复输出。

输入、输出位宽可以同时设为 16。`op_type.Add` 正确填写 `input_bitwidth: 16` 和 `output_bitwidth: 16` 时，两项均有效。下例故意把输入字段中的 `width` 拼成了 `wdith`。按拟议规则，只有这个拼错的键触发 Warning。若全局输入位宽为 8，则输入继承 8 位，拼写正确的输出设置仍取 16 位。

```text
WARNING base_config.json $.op_type.Add.input_bitwdith = 16：未知字段，可能想写 input_bitwidth。该项已忽略。输入继承 defaults.activations.input_bitwidth = 8。
```

另一种情况是 JSON2 的节点名没有匹配到模型中的节点。

```text
WARNING node_override_config.json $.layer_name_config["encoder.ad0"]：节点名匹配 0 次。已跳过该节点规则。
```

### 7.2 验收条件

| 项目 | 实施验收条件 |
| --- | --- |
| 字段与模型匹配 | 验证拼错键、未知算子/角色/原生内部点、拼错枚举和按输入列表里的未知文本均产生可见 Warning。核对合法兄弟字段保留、未知键取 `null` 也提示、有效模板占位不刷屏。已知但图中缺席的显式类型、精确名称或模式零命中时告警并继续。模型状态和独立节点结果按有效规则确定。 |
| 去重及回退 | 在 Torch 和 ONNX 分别验证 Add 的单值 `16`、列表 `[8, 16]`、`[16, null]`、短列表、超出范围的非空下标、独立输入符号。保留端口位置。输入和输出可分别对称，参数的对称性单独继承。对 `[-1, 1]` 固定范围和显式非对称输出，核对结果或可定位的冲突诊断。旧复数键 Warning 并忽略，人工迁移后与预期旧行为逐端口比对，包括 Torch 新建输入槽及 ONNX Linear 的端口归属。 |
| Warning 的执行结果 | 用同一模型比较「含拼错字段的配置」与「删除该字段后按规则清理的配置」，检查最终开关、整数编码、浮点舍入和评估结果一致。覆盖 `verbose=False`、文件路径、近似拼写提示、可确定的回退来源及零命中计数。检查 Gather 的索引槽有值、GRU 无效精确名与有效通配并存、无实例时原生类型块仍冲突，以及内核的未知键与非法数值并存。单独确认无法解析的 JSON、已知不合法位宽及原生显式冲突仍失败。 |
| 生效报告 | 每个数据端口和参数可查到命中的规则、最终开关和实际格式。整数量化点列出 signed、位宽、完整 dtype（如 UINT16）、对称性和粒度，浮点数据端口列出舍入格式。普通 bias 对齐结果及原生 GRU/LSTM 的实际位宽单独可查。 |
| JSON1 层次和迁移 | 两个前端直接接受仅在 `defaults` 配置全模型规则的文件。移除的顶层 `params`（含空对象）、旧 `defaults.ops`、直接写在 `defaults.params` 下的标量属性、旧的两处算子级粒度和 `defaults.unsigned_symmetric` 均须发 Warning、忽略旧项并给出新路径。旧硬件版本键和 `defaults.strict_symmetric` 告警后跳过。分别核对版本特例退出、各量化点的符号和对称设置，以及有符号对称 INT8 使用 `[-128, 127]`。另验证已有 ONNX 严格对称编码可以恢复。核对迁移前后的开关、位宽、符号、对称性和粒度，覆盖权重、已启用及已关闭的 bias、其他参数角色，以及 JSON2 单独覆盖权重粒度的情况。 |
| BN 参数的生效范围 | 在保留独立参数量化器的 ONNX BN 上分别开启、关闭两组统计量，按 initializer 名核对参数编码。另核对 RX 保护的独占 Conv→BN 和已折叠的图，二者均应没有单独的 BN 统计量编码。 |
| 稀疏覆盖 | 验证只写 weight、只写 bias、两者都省略及只改某个已有角色的一项。另一个角色和未写字段沿用各自前级。JSON1 在两个参数表中发现 `"*"` 时发 Warning、跳过并提示改用实际角色名，JSON2 的节点名模式继续命中。 |
| b2 JSON2 迁移 | 普通层的旧顶层 `default_config`、`default_bitwidth`、`layer_type_config` 产生附迁移位置的 Warning，合法的原生块继续加载。用其他参数角色回归全层关闭的旧配方和 `param_*` 类型例外，核对实际放行集合及 weight、bias 的有效值。旧前端忽略的角色单列。原生的两个顶层兼容块分别可用，二者也可在旧 JSON2 中并存。仅在 JSON1 或仅在 JSON2 放入同一原生块时，各实例解析结果与 b2 的对应单文件配方一致。 |
| 原生合并与校验 | GRU 和 LSTM 各验证两份类型块互补、重合且同值、重合但异值。异值时在写入任何实例或开始校准前报出两处路径、取值和迁移建议，覆盖命名例外存在及图中缺少该类型两种情况。验证仅命名、两个同类节点只改一个、同一点只改一项、显式启停及非法跨类型字段。旧 JSON2 引用 LSTM 外部文件或内嵌 JSON 字符串时，与直接填写相同对象得到相同的类型合并、冲突诊断和节点覆盖结果。 |
| 原生初值与状态 | 在独立模块、Torch 整数和浮点 QuantSim、ONNX 适配器中，对照完全缺省和仅命名改位宽两种情况，确认开关沿用入口建立的状态。核对原生独立单文件入口以及已有编码的校准或锁定约束。 |
| 前端一致性 | 两个前端均须验证省略 JSON2 与空 JSON2 等效。核对第 6 节中 `conv1` 完整继承 JSON1、`conv2` 只改输出位宽，并检查多数据输出、数据与索引混合输出和输入列表 `null` 的结果。验证共享分叉的独立端口。对两个同类原生节点只覆盖其中一个，另一节点及被覆盖节点的其余字段都应继承 JSON1。 |
| 浮点评估 | 覆盖四种输入/输出开关组合、两种 Add 类型覆盖、仅权重量化的 Conv、共享分支和整数控制端口。用恰在舍入中点及两侧的 FP32 输入校验 FP16/BF16 cast，比较图优化前后的结果。 |
| 标准示例与端到端 | 按第 6.1 节的字段参考检查公开字段的合法位置和可选结构。两端在默认入参、无 JSON2 时比较标准配方与内置默认设置，包括实际输入端口决策、参数网格、ONNX 图中存在的 BN 统计量、两侧 FP32 及原生点。验证普通字段 `null` 与省略等效、全空可选结构默认未启用、已知字段部分填写且缺必填项时报错、拼错导致的无效条目按第 7.1 节跳过、未知字段即便值为 `null` 也发 Warning，以及全空类型规则能继承修改后的全局值。按第 6.3 节交付的两份实际文件另走标准示例、校准、导出、重载及 RMSE 对照。覆盖 `Concat → Gemm` 共享边、原生 GRU A16W8、BF16 输入与 FP16 输出，核对 clean ONNX 中没有评估用 cast。 |

第 6.1 节列出字段及默认值，第 6.2 节给出定制配方的预期结果。b2 的显式量化覆盖设计见[显式量化覆盖 ADR](adr/0009-explicit-quantization-overrides.md)。
