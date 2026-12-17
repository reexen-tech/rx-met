# 相邻量化网格自动统一与 GRU/LSTM 点位量化方案

## 实施范围

建议分两个开发阶段交付。第一阶段解决同一张量在不同算子、不同校准轮次间如何保持相同的量化参数。第二阶段增加循环层内部开关，复用第一阶段的网格管理和锁定规则。目标是量化评估、参数生成和 QAT，无需与芯片逐位一致。

| 开发阶段 | 交付内容 | 验收重点 |
| --- | --- | --- |
| 第一阶段 | Torch、ONNX 自动统一相邻端口网格，支持分轮导入、锁定、增量校准和累计导出 | 用现有 GRU、Conv、Add 完成三轮往返，无需显式同步，旧网格保持不变 |
| 第二阶段 | GRU/LSTM 点位配置、三条前向路径、QAT 和编码重载 | 真实点位开关生效，Linear 约束在校准前检查，混合模型通过第一阶段的往返测试 |

**开发阶段与量化轮次分开计数。** 先开启 GRU，再增加 Conv，最后增加 Add 是一次分阶段量化的三轮操作。用户可以按模型需要安排轮次。第一阶段使用已有整层量化能力即可独立验收。

第一阶段已接入 Torch 和 ONNX 的量化流程，Torch 的单向 GRU、LSTM 已验证三轮累计导出和重载。第二阶段仍是设计方案。

## 第一阶段　相邻网格自动统一与分阶段量化

沿用现有循环层的外部端口和整层开关。普通量化器与原生 GRU/LSTM 通过端口交换有效网格、锁定状态及来源。第一阶段不改变循环层内部算术或增加点位字段。

### 相邻端口何时共享网格

同一份量化张量直接传递、没有中间转换时，生产端和消费端必须按同一网格解释码值。位宽相同不足以证明网格一致，还要核对整数范围、scale、zero point 及通道映射。

- [ONNX 端口规则](../src/aimet_onnx/rx_ptq/rules.py) 对直接连接的普通端口优先复用可用的上游网格。上游关闭、格式不同、某些布局变化或已有独立输入等情形可使用消费端局部网格。共享同一对象时才天然共用校准参数。
- [Torch 规则](../src/aimet_torch/rx_rules.py) 按端口设置量化器。不同对象即使观察相同数据也可能得到相同编码，不能据此假定始终绑定。[分阶段同步工具](../src/aimet_torch/staged_quantization_utils.py) 的 `sync_adjacent_quantizers` 能将已初始化端的编码 min/max 复制给邻接量化器，默认跳过已初始化目标。复制范围不保证不同格式得到同一网格。标准流程通过[共享量化器和原生网格](../src/aimet_torch/rx_grids.py)自动统一，不依赖这个手动同步函数。
- **本期要求**。直接相连的 A 输出和 B 输入均开启整数量化且格式相同，必须自动使用同一套 scale 和 zero point。即使校准结果不同，也不能因此认定两端要求独立网格。整网、分阶段及重载路径均由框架内部完成，无需用户调用同步函数。

### 自动统一与分阶段校准

同一条数据边上，先比较位宽、符号、整数上下界、对称性、粒度、轴及通道映射。scale 和 zero point 是待统一的结果，不用作判断是否应统一的条件。直接连接的同格式端口共用一份有效网格，包括同一输出的多个兼容消费者。Add 的两个输入分别追踪各自来源，不因同属一个 Add 而互相绑定。双向循环层逐方向处理，不能把不同方向的状态网格硬合成一个。

只跨越确认保持值且能正确映射轴的视图。浮点中间算子、Clip、Add、激活和低精度舍入均可改变数值，即使关闭量化也不能直接穿透。格式不同保留显式转换，单侧关闭不补开另一侧。

| 同一份数据的网格状态 | 自动处理 |
| --- | --- |
| 两端均未锁定 | 优先复用生产端的量化器，按同一份观察值校准一次。若已各自校准且不同，建议以生产端的最终有效网格为准，更新消费端并记录原差异 |
| 一端已从上一轮导入并锁定 | 锁定端优先，无论位于上游或下游。新端引用该网格，不再独立更新 |
| 多个锁定端一致 | 复用并验证，保留全部锁定状态 |
| 多个锁定端不同 | 在改写任何参数前报错，给出连接、端口、来源、首个冲突通道及对应参数。不得取平均或以遍历顺序决定 |

min/max 适合相同格式下初始化新量化器。优先共享对象或引用同一个最终编码。跨原生和普通量化器无法共享对象时，按统一符号约定传递完整编码，优先复用原始 scale 和 zero point。若只能通过 `set_range` 赋值，使用最终网格的可表示范围，回读校验每个通道。不能精确还原则报错。不能重新使用原始观测极值代替已经截断或 Po2 转换后的网格。QAT 中共享同一组可学习参数或共同冻结，防止训练后再次分叉。

在 `rx-quant-env-build:202610-cpu` 中用两个 FX 相邻模块和 AIMET `QuantizeDequantize` 验证了现有工具。8 位非对称量化，已初始化端范围为 [-1, 2]，另一端未初始化时双向复制均得到相同 scale（约 0.01176471）和 AIMET offset（43）。若另一端已初始化为 [-1, 5]，默认跳过，保留 scale 0.02352941。强制 `overwrite_initialized=True` 时，即使后者已调用 `allow_overwrite(False)`，仍可被改写为 0.01176471。因此不能简单地在流程末尾强制运行现有工具。

### GRU、Conv、Add 分三次启用

以下假设实际数据流为 `Conv → GRU → Add.input[0]`，各端口同格式且开启。启用顺序独立于图的拓扑顺序。

| 量化轮次 | 导入与启用 | 校准与导出 |
| --- | --- | --- |
| 1 | 只启用 GRU | 校准 GRU，导出其有效编码 |
| 2 | 导入并锁定 GRU，新增 Conv | Conv 输出继承锁定的 GRU 输入。校准其余新点，导出 GRU 和 Conv |
| 3 | 导入并锁定 GRU 和 Conv，新增 Add | Add 输入 0 继承 GRU 输出。输入 1 根据另一条边独立处理。导出三者，核对前两轮锁定值未变化 |

每次导出包含当前所有启用节点。新增节点若位于旧节点上游，输入分布可能变化，报告锁定网格饱和情况，不能为降低饱和率自动改写旧值。用户显式选择重新校准时才允许重算旧网格。

### 内部执行顺序

1. 配置合并后按真实图建立端口关系。加载上一轮编码并保留锁定来源，绑定普通量化器及原生 GRU/LSTM 已开启的外部端口。校验端口格式和锁定冲突。仅分阶段续用的旧编码默认保留，普通可重校准加载仍遵循其原有策略。
2. 校准新点。导入的锁定端按已生效的量化值参与前向，避免重复 Q/DQ。校准完成后自动统一有效网格，在 PTQ 评估和临时 bias 对齐前完成校验。
3. Po2 按共享网格转换一次，已锁定且符合策略的网格不重复转换。校验共享结果后，再用最终输入及权重 scale 计算新 bias 和原生执行参数。若旧参数与新 Po2 或 bias 策略不兼容，报错并回滚。
4. 导出、重载及 QAT 结束时自动校验网格一致性。导出校验失败应阻止写出不一致的文件，不能只在 JSON 中修数值。发生冲突时保留上一轮可用结果。

接入位置包括[阶段加载](../src/aimet_torch/staged_quantization_utils.py)、[公共工作流](../src/aimet_common/rx_workflow.py)、[Torch 校验](../src/aimet_torch/rx_quant.py)及 ONNX 端口规则。分轮调用 `load_quantizer_encodings` 默认锁定已有编码。指定 `allow_overwrite=True` 可重新校准，`None` 沿用调用前的锁定策略。重新计算时对冻结的 Po2 和 bias 网格做兼容性检查。Torch 逐轮用 `save_quantizer_encodings` 生成下一轮的输入。ONNX 的[端口同步](../src/aimet_onnx/rx_ptq/shared_grids.py)覆盖独立输入、单向原生状态及导出校验。

### 相邻端口如何转换

假设 A 的输出直接接 B 的输入。用 `Q` 表示舍入、加零点和饱和，`DQ` 表示按相应网格还原实值。下表先假设浮点端口使用 FP32，v 是 A 在其输出量化前的实值。

| A 输出 | B 输入 | B 消费的数值 |
| --- | --- | --- |
| 关 | 关 | v |
| 开 | 关 | `DQ_A(Q_A(v))`，B 不再量化，A 已引入的误差保留 |
| 关 | 开 | `Q_B(v)`，浮点模拟计算读取 `DQ_B(Q_B(v))` |
| 开 | 开 | 相同网格且无中间变换时可复用码值。不同网格用 `Q_B(DQ_A(Q_A(v)))` 或等价的重缩放 |

若两端共享 scale=0.1、零点 0，v=0.37 在两端都开启时得到 0.4。以下仅演示两端格式不同、需要独立网格的情形。仍取 v=0.37，零点均为 0，A 的 scale=0.1，B 的 scale=0.25。以上四种组合按实值分别得到 0.37、0.4、0.25、0.5。若浮点侧指定 FP16 或 BF16，在对应关闭的边界额外执行一次格式舍入。多个消费者共享 A 的输出舍入，各自的输入规则只作用于自己的分支。参见[共享张量与融合](Quant_config.md#共享张量与融合)。融合内边仍遵守原有约束。

### 第一阶段验收

[回归用例](../tests/integration/test_rx_quant.py)在 rx-quant-env 中用 Conv1d、单向 GRU 或 LSTM、Add 测试两种启用顺序，覆盖 affine 和 Po2。各轮使用不同幅度的输入，检查旧编码不变，并在最终重载后逐元素比较输出。双向层保留正反向各自的网格，不用正向摘要代替整个双向输出。ONNX 使用单向 GRU，逐轮导出并重载 ONNX 与 JSON，验证 Conv、GRU、Add 的累计编码。CPU 和 CUDA 12.6 已跑通第一阶段专项与扩大回归，CPU 跳过 4 项 CUDA 专属测试。复现命令、测试范围与限制见[独立验收交接](phase1_acceptance.md)。

| 测试 | 通过条件 |
| --- | --- |
| 整网校准 | 同格式端口即使独立校准结果不同，最终 scale 和 zero point 也逐通道一致。用户无须调用同步函数 |
| 三轮量化 | 每轮重载累计导出文件并核对全部已启用点。旧网格不变，新增算子在上游和下游都能继承锁定网格 |
| 分支与冲突 | 不穿透改变数值的算子。不同格式允许独立网格，多个锁定值冲突时拒绝更新并保留上一轮结果 |
| Po2、bias 与 QAT | 共享网格只转换一次，bias 按最终网格对齐。训练和重载后兼容端口仍一致 |

## 第二阶段　GRU/LSTM 内部点位与混合量化

第一阶段负责跨算子的外部网格。第二阶段由循环层决定内部点位、状态反馈和 Linear 入口的网格归属。对外点关闭时，第一阶段不得将内部临时入口当作外部量化点，也不得为了同步而重新开启外部端口。

### 配置阶段决定前向

先按节点合并字段，保留每个值的来源，再检查 Linear 约束。校准、推理、训练和导出共用解析结果。配置错误必须在校准前终止，禁止警告后改跑浮点。

| 有效请求 | 处理方式 |
| --- | --- |
| 整个实例关闭，或没有量化请求 | 纯浮点，不要求量化参数 |
| 显式关闭任一适用的原生 Linear 点 | 配置错误。关闭整个实例请用节点开关 |
| 要求量化，但 TE=false 或任一必需 Linear 点继承为关闭 | 配置错误。即使 GRU/LSTM 总开关为 true 也不能覆盖 |
| Linear 完整开启，部分真实点关闭 | 新增混合前向 |
| 所有适用真实点开启 | 原有 FP32 载体定点前向，真实激活，保留定点融合和舍入 |

无 bias 模型不计不存在的 bias。历史乘积记录、别名和临时入口不重复计数。校准独立执行浮点统计。显式非法的 Linear 点声明按匹配到的算子类型检查，即使本节点关闭也提示修正。整层浮点本身不等于给每个 Linear 点写 false。

### JSON1 管类型，JSON2 管实例

当前 [节点示例](../examples/config/node_override_config.json) 和[原生解析器](../src/aimet_common/rx_recurrent_config.py) 已支持 JSON2 的 `layer_name_config.<节点名>.is_quantized`。一个 GRU/LSTM 实例就是一个节点。JSON2 中关闭这个节点不会关闭其他同类型实例。保留已有能力即可，无需在 JSON2 新增全类型开关。

建议按以下顺序处理。

1. 逐点读取 `defaults`、分组和 `op_type`。普通组 false 默认关闭，true 或 null 继承。整数配方未给出相应规则时沿用原生量化默认值。直接构造且未加载配方的浮点模块保留浮点初值。
2. JSON1 的 `GRU_config` 或 `LSTM_config` 中，`quantization_config.is_quantized` 作为类型默认值。省略或 null 逐点继承。false 默认关闭，仍可用 `operator_config` 单独开启。true 默认开启，不能解除 Linear 限制。
3. JSON2 匹配一个实例的规则，按现有精确名和通配顺序处理。`is_quantized=false` 关闭该实例，屏蔽继承来的开启点。若同一条 JSON2 规则又显式开启点位，建议报错，要求去掉节点关闭或去掉点位开启。仅有位宽等设置不冲突。true 允许该实例参与量化，沿用类型点位例外并接受节点点位覆盖。若类型默认关闭，节点 true 重新启用该实例，未单独声明的点恢复第 1 步值。省略或 null 逐字段继承，不改其他节点。
4. 保留 JSON2 同一节点下旧 `quantization_config.is_quantized` 作为节点开关别名，与简写异值时报错。JSON2 顶层旧类型块仅作兼容，不建议新写。同类型同字段冲突沿用现有校验。仅改格式不改变开关。继续兼容旧整层别名和 Po2 配置。

例如 JSON1 为所有 GRU 设置默认关闭，仅开启更新门输出。

```json
{
  "GRU_config": {
    "quantization_config": {"is_quantized": false},
    "operator_config": {"update_gate_output": {"is_quantized": true}}
  }
}
```

JSON2 排除一个实例。

```json
{
  "layer_name_config": {
    "grus.0": {"is_quantized": false}
  }
}
```

在 TE 和所需参数开启时，`grus.0` 纯浮点，其他 GRU 仅量化必要 Linear 和更新门输出。若 TE=false，其余请求量化的 GRU 在配置阶段报错。

### 点位与约束检查

| 对象 | 默认来源及分组 | 点位 |
| --- | --- | --- |
| 对外激活 | `defaults.activations` 分别取输入和输出侧，再由 `op_type.GRU` 或 `op_type.LSTM` 相应端口覆盖。不归 TE/VE | `input`、`output` |
| 两路 Linear | TE，参数取 `defaults.params.weight/bias`，输出格式沿用默认输出侧及 Gemm，启停独立检查 | `weight_ih`、`weight_hh`、`bias_ih`、`bias_hh`、`weight_ih_linear`、`weight_hh_linear` |
| GRU 门 | VE，按默认激活的对应侧和 Sigmoid、Tanh 对应端口继承 | reset、update 对应 sigmoid，new 对应 tanh，各有 `*_gate_input` 和 `*_gate_output` |
| LSTM 门 | VE，按默认激活的对应侧和 Sigmoid、Tanh 对应端口继承 | input、forget、output 对应 sigmoid，cell 对应 tanh，各有 `*_gate_input` 和 `*_gate_output` |
| LSTM 状态 | VE，分别取默认输出侧和 Tanh 输出侧 | `cell_state` 控制 c0、每步 c 和 c_n，`cell_tanh_output` 只控制 tanh(c) |

`output` 同时控制 h0、每步 h、序列输出及最终隐藏状态。GRU 有 8 个自由开关，LSTM 有 12 个。两者都额外提供表中 6 个 Linear 开关，有 bias 时共 14 和 18 个真实点。GRU 的三个 `mul_*` 和 LSTM 的中间乘积没有独立开关。旧位宽字段兼容读取。保留旧整层别名、同级冲突校验及 Po2 配置。

本期将全局激活的格式继承与强制定点 Linear 的启停分开。全局 `defaults.activations.is_output_quantized=false` 关闭对外输出和继承该字段的可选点，保留内部 Linear 输出网格。两路 Linear 只要参与量化就必须同时具备入口、权重、存在的 bias 和输出网格。显式关闭原生 Linear 点，或量化实例遇到 TE=false、有效参数规则关闭、Gemm 明确关闭必需端口，都应在配置校验时列出节点名、点名与来源。例如“grus.0 当前只支持 Linear 量化，op_group.TE.is_quantized=false 禁用了两路 Linear。请开启 TE 或关闭整个实例。”

建议仅在需要量化时检查继承到的 Linear 限制。TE=false、VE=true 且有有效门点请求时必须报错。若 TE、VE 都关但外部 I/O 仍请求量化，同样报错。用户明确关闭整个节点时不要求 TE 开启。

### Linear 使用哪个类型配置

| 计算 | 现有配置映射 |
| --- | --- |
| 标准 PyTorch `nn.Linear` | [Torch 类型解析](../src/aimet_torch/rx_rules.py) 取[映射列表](../src/aimet_torch/onnx_utils.py)的第一项 Gemm。无需另设 `op_type.Linear` |
| ONNX Gemm | `op_type.Gemm` |
| ONNX MatMul 加常量 bias | [归一化](../src/aimet_onnx/rx_ptq/linear.py)成功后使用 Gemm。典型条件包括静态 FP32 输入、二维常量右权重、一维常量 bias、形状匹配、MatMul 结果仅被 Add 消费且不是图输出。残留的 MatMul 加常量 bias 候选会被标准 PTQ 的编译器导出校验拒绝。其他独立的 MatMul 和 Add 分别按自身类型处理 |
| 原生 GRU/LSTM | [两路 Linear](../src/aimet_common/rx_recurrent_config.py) 的权重、bias 和输出已经取 Gemm 对应格式，启停继承是本期新增约束 |

[JSON1 解析器](../src/aimet_common/rx_config.py) 不接受 `op_type.Gemm.is_quantized`。对需要量化的循环层，拟在校准前检查以下显式 Gemm 规则。缺省或 null 不代表关闭。

| `op_type.Gemm` 下的字段 | false 的影响 |
| --- | --- |
| `is_input_quantized` | 两个定点 Linear 入口不可用，报错 |
| `is_output_quantized` | 两个 Linear 输出网格不可用，报错 |
| `params.weight.is_quantized` | 两组权重不可用，报错 |
| `params.bias.is_quantized` | 有 bias 的循环层报错 |

建议这些显式关闭与 TE=false 一样，不允许用原生 true 静默覆盖。只想关闭某个普通 Linear 时，用 JSON2 指定该节点，不会影响其他循环层。全局激活开关仅控制外部 I/O 及继承它的可选点，不能将它展开成显式 Gemm 关闭。检查时保留来源。

### 浮点输入输出怎样连接定点 Linear

建议为两路 Linear 分别定义逻辑入口 `linear_ih_input` 和 `linear_hh_input`。首版不新增用户必填字段。入口复用 `input`、`output` 对应的统计和格式设置。只有对应外部点关闭时，入口才单独拥有量化参数。网格归属必须写入编码。

| 外部点 | 开启 | 关闭 |
| --- | --- | --- |
| `input` | x 量化一次，输入 Linear 直接读相同码值 | 保留端口指定精度的 x，输入 Linear 读取临时量化副本，参数属于 `linear_ih_input` |
| `output` | h0 和 h_t 按 output 量化，下一步循环 Linear 复用码值，其余实值消费者读反量化值 | 保留端口指定精度的 h0 和各步 h_t，循环 Linear 读取临时量化副本，参数属于 `linear_hh_input` |

这里的副本可以在读入时生成，不要求每步复制完整张量。相同网格只执行一次舍入。对外返回的张量均可用 FP32 表示，开启时返回反量化后的值。隐藏状态不得被 Linear 的临时码值原地覆盖。

```text
input=false，output=false，总开关开启

x_t 浮点    → Q_ih → 定点 Linear_ih → DQ → 实值门计算
h_prev 浮点 → Q_hh → 定点 Linear_hh → DQ → 实值门计算
h_prev 浮点 → GRU 的 u * h_prev 分支
h_t 浮点    → 序列输出、最终状态、下一步的 h_prev
```

例如在 FP32 下 `h_prev=0.37`，`S_hh=0.1`，零点为 0。循环 Linear 读码值 4，对应 0.4。关闭 output 时 GRU 直接分支仍读 0.37。若更新门为 0.5，该分支贡献为 0.185。开启 output 且网格相同时，直接分支读 0.4，贡献为 0.2，随后还要对新 h 执行输出量化。

**预期的数值差异**。x 只被第一路 Linear 消费。外部为 FP32 且同一网格下移动量化位置通常不改变算子内部结果，主要改变端口编码和与相邻层的连接。LSTM 的 h 反馈只进入循环 Linear，同一网格下其反馈码值也可能相同，但对外 h 的精度有差异。GRU 另有直接分支，差异可逐步积累。若目标是让 Linear 真正使用任意精度的原始 x，就必须放宽定点 Linear 约束。

### Linear 与 bias

定点 Linear 先得到累加器，实值尺度为输入和权重 scale 的乘积。它可以直接按此尺度还原实值，也可以先重缩放并截断到目标输出网格再反量化，两者的误差不同。本期选择后者以保持 Linear 既有算术。后续实值加法用各路反量化结果，只有后续操作直接消费相同网格时才复用码值。门输入是两路相加后的新量化点，不能直接拿某一路的码值作为门输入。

保留定点 GEMM、零点修正、原生 bias 量化、累加器对齐和 Linear 输出量化。两个累加器 scale 分别为 `S_ih_in * S_W[k]` 和 `S_hh_in * S_R[k]`，取自实际入口网格，禁止引用已关闭点的 scale。有 bias 时先按独立网格量化，再用现有 rescale 对齐累加器。普通层 `defaults.bias_alignment` 不改变这一流程。见 [GRU 前向](../operators/quant-gru/src/gru_forward_gpu_quant_fp.cu) 和 [LSTM 执行参数](../operators/quant-lstm/src/lstm/lstm_execution_params.cc)。

原实现把部分 Linear 输出处理与门计算放在同一 kernel 中。复用现有算术可能需要提取公共函数或调整入参。保留 Linear 数值规则不等于绑定和 kernel 可以原样调用。

Linear 计算完成后的反量化使用 `weight_ih_linear` 和 `weight_hh_linear` 自己的输出网格，跟外部 `output` 开关无关。即使端口关闭，也要保留对应的格式配置供内部入口派生网格。若要从同一份已有统计生成独立入口参数，无需新增校准轮次。

### 各前向的计算规则

#### 全开路径

GRU CUDA 复用 `forward_quant_float_storage`。当前 [CMake](../operators/quant-gru/CMakeLists.txt) 的 `USE_REAL_ACTIVATION` 默认 OFF，[Python 扩展](../operators/quant-gru/pytorch/setup.py) 和 [wheel 脚本](../scripts/internal/build_quant_gru_wheel.sh) 默认 `RX_MET_USE_REAL_ACTIVATION=0`。目标构建统一改为 ON 和 1，保证宏已定义。代码使用 `#ifdef`，不可用宏值 0 表示未定义。同步检查旧缓存、共享库、扩展、发布包和[构建测试](../tests/release/test_gru_build_config.py)。发布构建不能选择 LUT，旧代码仅作历史参考。LSTM 沿用 [FP32 载体量化入口](../operators/quant-lstm/pytorch/lstm_autograd.py) 和原有真实激活。

两者均保留旧定点重缩放、融合顺序和配套 QAT。GRU 既有全开格式若要求三个乘积的兼容记录，继续生成，不引入独立开关。旧 LUT 模型切换真实激活后需要重新评估。

#### 浮点精度

支持 `float32`、`bfloat16`、`float16`。只模拟边界精度，沿用普通端口的精度模拟语义。未量化输入和输出分别继承 `unquantized_input_dtype` 与 `unquantized_output_dtype`，内部关闭点沿用对应侧的格式，建议允许点位通过 `unquantized_dtype` 单独覆盖。参数统计、scale、定点码值载体及梯度累加保留 FP32。

混合路径中，实值运算用 FP32，在关闭的点按目标格式舍入，再用 FP32 承载。FP16 和 BF16 的精度效果需保留到后续运算及递归状态中。开启点按整数网格处理，不再额外套用关闭点的浮点舍入。sigmoid、tanh 均用真实函数。此方案模拟边界精度，不能代表每个乘加都用原生低精度计算。

纯浮点且全为 FP32 时直接调用原函数。若只有独立输入 x 指定低精度，可在调用前转换。若 output 为 FP16 或 BF16，必须对 h0 和每步 h_t 在反馈前舍入，序列输出和最终隐藏状态读取同一份舍入结果。Cell 同理处理 c0 和每步 c_t。内部状态或门要求低精度时，需要扩展原浮点函数或采用支持相应舍入的无整数量化实现。

#### 混合路径

保留 Linear 内部既有定点计算。Linear 之后统一用实值做加法、乘法和真实激活。只在开启的真实边界执行 Q/DQ。允许 CUDA 在同一个 kernel 中完成多个步骤，但必须保留约定的运算顺序和舍入位置。

设 `Q_p(v) = clamp(RNE(v / S_p) + Z_p, qmin_p, qmax_p)`，`DQ_p(q) = (q - Z_p) * S_p`。下式用 `B_p(v)` 表示开启时 `DQ_p(Q_p(v))`，关闭时返回按所选浮点格式舍入后的 v。开启时缓存保存 FP32 承载的整数码，读取实值时才反量化。关闭时缓存用 FP32 保存经过相应浮点格式舍入的实值。RNE 为最近偶数舍入。FP32 只能连续精确表示绝对值不超过 2^24 的整数，需保留原有数值安全检查。

两路 Linear 输出先按各自网格反量化为 A 和 R，均已包含各自的 bias。下标标识门。所有门遵循同一规则。

```text
gate(p, a, f) = B_{p_gate_output}(f(B_{p_gate_input}(a)))

GRU
r = gate(reset,  A_r + R_r, sigmoid)
u = gate(update, A_u + R_u, sigmoid)
n = gate(new,    A_n + r * R_n, tanh)
h = B_output(u * h_prev + (1 - u) * n)

LSTM
i = gate(input,  A_i + R_i, sigmoid)
f = gate(forget, A_f + R_f, sigmoid)
g = gate(cell,   A_g + R_g, tanh)
o = gate(output, A_o + R_o, sigmoid)
c = B_cell_state(f * c_prev + i * g)
t = B_cell_tanh_output(tanh(c))
h = B_output(o * t)
```

`h_prev` 初值为 `B_output(h0)`，`c_prev` 初值为 `B_cell_state(c0)`，后续直接读取上一步结果。门输入点开启时，先量化再反量化，再调用真实激活。门输出点独立决定是否量化激活结果。tanh(c) 直接读已处理的 c，不额外量化其输入。

- 去掉两路各自对齐到门输入网格再求和的舍入。以 FP32 为例，A、R 实值均为 0.06，目标 scale 为 0.1、零点为 0。旧式分别舍入得到 0.2，新式先求和得到 0.12，门输入开启时得到 0.1，关闭时保持 0.12。
- GRU 不再量化常数 1、预对齐候选值到 h 网格或把 reset 乘积单独对齐门输入。LSTM 不再使用 Cell 的定点双比例重缩放。乘积均无额外 Q/DQ。
两条量化路径的误差来源不同。做单点敏感性分析时，建议额外提供仅测试使用的混合公式全开参考。先测原定点全开与混合公式全开的差异，再在同一混合公式下逐点关闭。正常全开仍走既有定点路径。

#### 已运行的测试专用基线

在仓库根目录执行 `python3 -B tests/recurrent/compare_point_quantization.py`。[脚本](../tests/recurrent/compare_point_quantization.py) 用 PyTorch 2.9.1 CPU 独立计算公式，固定种子 42，32 步、批量 4、隐藏维度 8，INT8/UINT8、零点 0、固定二次幂 scale。每组复用输入、初始状态、权重和网格。比较整段 1024 个隐藏状态元素的平均绝对差。

| 对比 | GRU | LSTM |
| --- | ---: | ---: |
| 定点公式全开与混合公式全开 | 0.00640106 | 0.00484467 |
| 混合公式全开与混合公式关一个门输入 | 0.00231171 | 0.00138092 |
| 定点公式全开与混合公式关一个门输入 | 0.00646973 | 0.00512695 |

GRU 关闭更新门输入，LSTM 关闭遗忘门输入。两种全开参考的差别限定为门输入逐支舍入与求和后舍入，使用真实激活。该组样本中切换公式引起的差异大于关闭一个点的差异，直接跨路径比较无法归因到单点。三行 MAE 不能相加或相减来分解误差。实验未调用原生扩展，未验证原生算术的全部细节、真实模型精度或训练效果。

### 校准生命周期

1. 浮点校准仍观测所有原有点，含关闭点。整层关闭时也可显式收集统计，正常浮点推理无需校准。双向共享开关，各方向统计和网格独立。建议输入入口复用 x 统计，循环入口使用覆盖 h0 和所有 h_t 的同一统计范围，检查各后端是否包含非零初态。复用同一统计时不要重复计入直方图。
2. 按实际路径生成参数。纯浮点不生成内部量化参数。量化路径只为有效点和必需的 Linear 网格生成参数。关闭的外部点没有编码参数，独立的入口网格负责供给 Linear。保留 Po2 原有流程，按实际网格转换一次，再更新累加器和 bias 的重缩放参数。
3. 切换开关时使关联参数、绑定、设备缓存和导出记录失效。统计仍在且适用时重新生成，重载后缺少统计或参数则明确要求补齐。锁定中拒绝改变开关。浮点统计不保证覆盖混合执行下的长期递归漂移。

### QAT

全开路径使用原有 STE 和反向，纯浮点路径沿用浮点梯度。以下为混合路径约定。

每次 forward 保存当时的开关、网格归属、入口码、激活实值及所需 mask。开启点用现有饱和 STE，关闭点无该点截断。真实激活按实际输入计算导数，缓存量化前的真实激活结果或在反向重算。避免误用量化后的门输出求导。沿用 [GRU](../operators/quant-gru/pytorch/quant_gru.py) 和 [LSTM](../operators/quant-lstm/pytorch/lstm_autograd.py) 各自的 mask 极性。

`output=false` 时，只在循环 Linear 的输入梯度上应用临时入口的截断 mask，再与 GRU 直接反馈分支及外部梯度相加。若 `output=true` 且复用码值，先合并共享边界下游的梯度，再应用一次输出 mask。x 的临时量化同理。关闭 Cell 后不能套用旧的 c0 或 Cell 截断。原量化 backward 依赖全套量化缓存，必须配套新增或适配反向。

### 编码和重载

[现有编译器校验](../src/aimet_common/compiler_graph_validation.py) 要求固定的内部点名集合和输出记录。建议新格式记录执行方案版本、实际前向类型、点位状态及浮点精度、两个入口的网格归属及各方向参数。外部浮点点位用无 scale、zero point 的状态记录，入口另存网格或引用已开启点。不能通过是否有 Linear 入口参数反推外部状态。整层浮点走浮点导出并保留低精度声明。缺失的必需网格应报错，重载时不能直接从总开关推断路径。

同步调整原生 schema、AIMET 转换、Torch 和 ONNX 导出、运行桥接及重载。检查 GRU 的 `add_final_hidden` 跟随 output，混合路径下 `sub_one_minus_update` 和三个乘积仅表示内部实值运算，全开路径保留旧兼容记录。LSTM 的 Y、Y_h、Y_c 分别匹配隐藏状态和 Cell 语义。外部上下游可独立配置自己的量化点。标准 ONNX 循环节点本身不能表达内部策略，消费方无法表达实际精度或运算时明确报告不支持。

### 第二阶段验收

| 范围 | 验证内容 |
| --- | --- |
| 配置 | 四组 TE/VE 组合、总开关缺省和显式覆盖、类型与节点、旧别名、独立加载。校准前报告实际来源、被屏蔽点和强制 Linear |
| 前向 | FP32 浮点对照原路径。固定 Linear 开启后枚举 GRU 256 和 LSTM 4096 种可选组合。全开对照原真实激活定点函数，其余对照混合公式。另测 Linear 关闭配置错误和三种浮点格式 |
| 状态与入口 | 比较非零初态、同网格复用、关闭输入和输出、双向、长序列和分段执行。验证没有重复舍入、没有原地改写、两路 bias 正确对齐 |
| 跨阶段回归 | 用混合 GRU 和 LSTM 分别复跑第一阶段三轮测试。覆盖外部端口关闭而内部入口量化的情况，核对网格归属、锁定和重载 |
| 训练 | 以可微参考比对输入、初态、参数梯度。特意让临时入口饱和，验证 GRU 直接分支梯度仍在。覆盖多次前向后反向 |
| 导出 | 旧文件识别和迁移，新格式往返。关闭点无参数，复用引用有效，开启点缺参报错。GRU 无 bias 沿用前向零占位和 Torch 导出 ONNX 拒绝行为，LSTM 覆盖无 bias 往返 |

覆盖 affine、Po2、非零零点及不同参数粒度。测量新前向、训练的延迟和显存，单独评估真实激活与转换成本。

## 第二阶段待确认事项

- **节点内冲突**。建议 JSON2 显式关闭实例可屏蔽 JSON1 的继承值，同条 JSON2 再开点则报错。另一种兼容方式是让同条点位优先，但会改变“关闭此节点”的含义。
- **验证范围**。首版建议先做 CUDA FP32 载体及 QAT。CPU PTQ、显式 int32 和部署消费方的支持范围仍待确定。独立参考已有结果，原生路径与真实模型仍需在实现后对照。
