# 示例量化配置

一般只需修改 [base_config.json](base_config.json)。两个示例还会在校准前调用 [node_override_config.json](node_override_config.json)，演示如何给个别节点设置例外。

| 想改什么 | 修改位置 |
| --- | --- |
| 全局位宽、符号、校准、Po2 和 bias 对齐（含 GRU/LSTM 两路 Linear） | JSON1 的 `defaults` |
| 普通算子分组的量化开关 | JSON1 的 `op_group.TE.is_quantized` 和 `op_group.VE.is_quantized` |
| 某类算子，如 Conv 或 Sigmoid | JSON1 的 `op_type` |
| 原生循环层的内部量化点例外 | JSON1 顶层的 `GRU_config.operator_config`、`LSTM_config.operator_config`。两路权重分别使用 `weight_ih`、`weight_hh`，偏置只使用 `bias`。 |
| 指定模块或节点 | JSON2 的 `layer_name_config` |

普通算子按字段从前端初值、`defaults`、`op_group`、`op_type` 到 JSON2 依次覆盖。省略或填写 `null` 会保留上一级的值。只改位宽不会重新开启已关闭的量化点。原生循环层独立启停，内部量化点的显式设置优先于继承的算子类型规则。

示例脚本用 `--base-config` 和 `--node-override-config` 指定配置路径。自己编写脚本时，将 JSON1 路径传给 `QuantizationSimModel(..., base_config_file=...)`。需要节点例外时，再调用 `apply_node_override_config(sim, node_override_config_file=...)`。省略 JSON1 路径时使用内置规则。

校准前检查终端的“配置检查”汇总。算子类型或字段拼写错误会停止加载，并提示相近名称。合法算子、节点名或通配符未匹配时会告警并继续。详细规则见[配置校验与生效记录](../../docs/Quant_config.md#配置校验与生效记录)。

整数 QuantSim 默认启用原生循环层。LSTM 的 `cell_state` 继承全局输出激活格式，单独统计 scale 和零点。随附 JSON2 将 `lstms.0` 的状态覆盖到 16 位。在 `run.log` 搜索节点名查看量化格式。在 `quantization_report.json` 的 `operators` 中查看每个节点的配置来源和实际编码。

[九种算子的 JSON 示例](../../docs/Quant_config.md#常用算子填写示例) · [字段与取值](../../docs/Quant_config.md) · [算子名称索引](../../docs/Quant_operators.md) · [示例运行方式](../README.md)

## MFCC 前处理与 Log 量化边界

当前 KWS 示例在分类网络外以浮点计算 MFCC；QuantSim 校准和导出的 ONNX 接收
`[1,49,20]` 特征，不包含 MFCC 中的 Clamp/Log。将 MFCC 移入量化图后，可按实际出现的
ONNX 类型添加所需规则。恢复或部署时仍需使用检查点保存的前处理参数。

若将 MFCC 放回量化图，Log 前的低位宽 QDQ 可能把 epsilon 和弱信号舍入为零；
Log 输出量化又可能将负无穷截为有限值，因此最终输出有限不能证明内部定义域和
小信号保真正确。外置浮点前处理不证明整数 MFCC 满足这一约束，量化前处理需要
单独验证其数值行为和任务精度。
