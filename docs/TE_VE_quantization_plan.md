# TE 和 VE 普通算子量化开关

Torch、ONNX 共用 JSON1 的 `op_group`。这是量化配置的分组规则，不代表编译器实际分配的执行设备。

## 仅开启 TE，额外量化 Sigmoid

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

## 分组判定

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

## 未知分组

TE 或 VE 的开关只作用在已识别的分组上。即使两组都关闭，`UNKNOWN` 节点仍可能按 `defaults` 或前端初值启用量化。请核对 `run.log` 中的未知分组告警和节点表。实际图中存在的自定义模块可能没有可靠的硬件分组，配置里拼错的算子名仍会触发校验错误。

例如 PyTorch FX 将模块展开后，保存其参数的对象可能只剩 `Module` 这一类型。参数按实际角色名配置，消费者的量化开关不改写参数持有者的规则。详见[普通参数字段](Quant_config.md#普通参数字段)。

### 用 JSON2 调整未知节点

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

## 对齐与报告

`defaults.bias_alignment.enabled` 控制普通层的 bias 对齐。分组关闭时，相应 bias 默认不参与校准和对齐。如重新启用整数 bias 并要求对齐，还需开启输入和权重量化。未启用对齐时，整数 bias 沿用独立网格。无 bias 的 MatMul 不参与对齐。

普通节点的 `_rx_quantization_report` 包含 `op_group` 和 `sources`。例如某个端口因分组关闭时，可从来源路径看到 `op_group.VE.is_quantized`。ONNX 的 `run_onnx_ptq` 将该报告写入运行元数据。

## 循环层边界

循环层输入和输出属于激活，沿用 `defaults.activations`。线性分支、门控和乘积的内部网格属性继续从对应 `op_type` 继承。TE、VE 开关不改变这些内部点的启停和原生 bias 重缩放。内部独立开关留到第二阶段。
