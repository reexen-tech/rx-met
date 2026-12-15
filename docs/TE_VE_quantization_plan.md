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
- `null` 或省略沿用上一级。示例基础配置的两个分组均为 `null`。

## 分组判定

| 对象 | 分组 | 处理方式 |
| --- | --- | --- |
| Conv、ConvTranspose | TE | 深度卷积除外。一般分组卷积仍属 TE |
| 深度卷积 | VE | 分组数大于 1 且等于输入通道数，支持输出通道倍增 |
| MatMul、Gemm、Linear | TE | 规范化后按实际算子类型读取规则 |
| 其余普通算子 | VE | 包括 Sigmoid、Tanh、Mul、Add、ReLU 等 |
| 原生 GRU、LSTM | 不参与分组 | 整数 QuantSim 自动启用，内部点按算子类型和全局配置继承 |

Torch 从卷积模块读取分组数和输入通道数。ONNX 从 `group` 属性、权重形状和输入形状判断。单通道且分组数为 1 时视作普通卷积。无法证明为深度卷积时按普通卷积处理。

能安全融合的 MatMul 加常量 bias 会规范化为 Gemm，整组按 TE 处理一次。其他未融合的 Add 仍按 VE 处理。相邻算子的输入和输出可以分别启用或关闭；控制输入和融合内部端口沿用原有保护规则。

## 对齐与报告

`defaults.bias_alignment.enabled` 控制普通层的 bias 对齐。分组关闭时，相应 bias 默认不参与校准和对齐。如重新启用整数 bias 并要求对齐，还需开启输入和权重量化。未启用对齐时，整数 bias 沿用独立网格。无 bias 的 MatMul 不参与对齐。

普通节点的 `_rx_quantization_report` 包含 `op_group` 和 `sources`。例如某个端口因分组关闭时，可从来源路径看到 `op_group.VE.is_quantized`。ONNX 的 `run_onnx_ptq` 将该报告写入运行元数据。

## 循环层边界

循环层输入和输出属于激活，沿用 `defaults.activations`。线性分支、门控和乘积的内部网格属性继续从对应 `op_type` 继承。TE、VE 开关不改变这些内部点的启停和原生 bias 重缩放。内部独立开关留到第二阶段。
