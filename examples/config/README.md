# 示例量化配置

从终端运行 `quick_start_kws.py` 或 `quick_start_onnx_ptq.py` 时，示例脚本默认加载本目录的两份文件。要使用模型目录中的配置，向脚本分别传入 `--base-config <模型目录>/config/base_config.json` 和 `--node-override-config <模型目录>/config/node_override_config.json`。需要跳过 JSON2 覆盖时，将脚本的 `--node-override-config` 指向内容为 `{}` 的 JSON 文件。 [示例运行方式](../README.md)

通过 Python 调用时，PyTorch QuantSim 用 `config_file` 接收 JSON1，再用 `apply_node_override_config()` 应用 JSON2。ONNX PTQ 用 `base_config_file` 接收 JSON1，用 `node_override_config_file` 接收 JSON2。省略基础配置时使用 RX 内置规则。

| 文件 | 作用 |
| --- | --- |
| [base_config.json](base_config.json) | JSON1。标准整数 PTQ 的完整示例。`defaults.activations` 管输入、输出，`defaults.params` 按角色设置参数。`op_type` 展示类型覆盖的字段。`GRU_config`、`LSTM_config` 列出相应原生层的启用开关和各内部点的默认设置。 |
| [node_override_config.json](node_override_config.json) | JSON2。`layer_name_config` 按准备后的 Torch 模块名或 ONNX 节点名覆盖指定字段。精确名称优先，再取首个有效的匹配通配规则。 |

`description` 说明文件用途，`comment` 解释具体规则。解析量化配置时会忽略这两种说明字段。

开关使用 JSON 布尔值 `true` 和 `false`。例如要开启所有 Conv 的 A16 输入，在 `op_type.Conv` 直接写 `"is_input_quantized": true` 和 `"input_bitwidth": 16`。对于两个数据输入的 Add，`"input_bitwidth": [8, null]` 只改第一路。仅填写位宽会保留该端口的启停状态。未整数量化的端口分别使用 `unquantized_input_dtype` 和 `unquantized_output_dtype` 做标准 cast 往返，可选 `float32`、`float16`、`bfloat16`。

普通输入量化开关的 `null` 表示由前端按图决定，类型覆盖中的 `null` 表示继承。需要融合边界时，可在 `supergroups` 填写 `[{"op_list":["Conv","Relu"]}]`。高级选项按需填写，BN 统计量可在 `op_type.BatchNormalization.params` 按角色覆盖。未知字段和零匹配规则会发 Warning 并继续执行合法设置。完整字段表见源码仓库的 `docs/Quant_config.md`。 [随包升级说明](../../CHANGELOG.md)

KWS 示例脚本的 `--rnn-type gru` 和 `--rnn-type lstm` 分别选择对应原生类型。两个算子用 `quantization_config` 设置整层启停和缩放策略，用 `operator_config` 设置点位。旧 JSON2 顶层类型规则仍可读取，旧字段会提示迁移。同一原生类型字段归一化后取值不同时会报冲突，需将类型设置统一到 JSON1，或将实例差异移入对应节点名。普通 Conv、Linear 的 bias 校准后按运行参数对齐到 `Sb = Sx × Sw`，默认 INT32。GRU/LSTM 的 bias 使用原生网格。

## Po2 策略

校准后整网转换使用 `apply_power_of_2_workflow(model, method="cover_range", tolerance=0.02)`，
同一组参数控制普通量化器、GRU 和 LSTM。`tolerance=0.0` 关闭近幂次容差分支；
`method="round"` 改为就近取整，内部 bias 仍遵循算子的安全范围规则。

示例先校准 affine 网格，再通过上述接口按需执行 Po2。参数约束、旧算子包兼容要求及
消融实验的起始状态见[校准和 Power-of-2](../../docs/Quant_config.md#校准和-power-of-2)。

## MFCC 前处理与 Log 量化边界

当前 KWS 示例在分类网络外以浮点计算 MFCC；QuantSim 校准和导出的 ONNX 接收
`[1,49,20]` 特征，不包含 MFCC 中的 Clamp/Log。将 MFCC 移入量化图后，可按实际出现的
ONNX 类型添加所需规则。恢复或部署时仍需使用检查点保存的前处理参数。

若将 MFCC 放回量化图，Log 前的低位宽 QDQ 可能把 epsilon 和弱信号舍入为零；
Log 输出量化又可能将负无穷截为有限值，因此最终输出有限不能证明内部定义域和
小信号保真正确。外置浮点前处理不证明整数 MFCC 满足这一约束，量化前处理需要
单独验证其数值行为和任务精度。
