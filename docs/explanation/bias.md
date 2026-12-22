# 普通层与循环层的 bias 编码

## Bias 编码差异

整网校准默认开启 `defaults.bias_alignment.enabled`。普通层与原生 GRU/LSTM 采用同一种对齐策略。循环层的两路 Linear 各有自己的输入和权重网格，分别按方向和通道计算 scale 的乘积。即使关闭 output 量化，循环分支的 Linear 仍会使用隐藏状态副本的输入网格。

### 乘积 scale 与独立 bias scale

| 属性 | 开启对齐 | 关闭对齐 |
| --- | --- | --- |
| bias 位宽 | `defaults.bias_alignment.bitwidth`，默认 INT32 | `operator_config.bias` 统一配置，未设置时继承 Gemm 和全局 bias 配置 |
| bias scale | 各路入口与权重最终 scale 的乘积 | 按各自统计独立计算 |
| 加入累加器前 | 同一尺度，重缩放比例为 1 | 从独立网格重缩放至累加域 |
| Po2 | 使用转换后的输入与权重重算乘积 | 独立 bias scale 向上取整 |

原生循环层在生成参数时完成对齐。单独调用 `align_bias_scale()` 或 `align_onnx_bias_scale()` 只会处理普通算子。如果独立使用原生算子且没有加载 RX 基础配置，算子仍会单独校准 bias。

原生循环层有输入和循环两条线性分支，概念关系为：

```text
Sacc_ih[c] = Sx * Sw_ih[c]
Sacc_hh[c] = Sh * Sw_hh[c]

q_bias_ih = Quantize(bias_ih, Sb_ih, bias_bitwidth)
bias_acc_ih[c] = Rescale(q_bias_ih[c], Sb_ih[c] -> Sacc_ih[c])
linear_ih = Rescale(acc_ih + bias_acc_ih, Sacc_ih -> Slinear_ih)
```

循环分支也会先把 bias_hh 换算到 Sacc_hh 的尺度。独立校准决定 bias 用哪个网格存储。与累加器相加之前，算子仍需把它换算到累加器的尺度。具体实现可以用尺度比值相乘、M+shift 或 Po2 移位。

在 CUDA 回归测试中，如果两套网格表示的 bias 值相同，独立网格经过重缩放后，输出和最终状态都与乘积网格一致。导出再重载后，结果仍然一致。这项测试不能说明任意两套网格的量化误差都相同。

还要区分编码位宽、存储类型和累加器宽度。把低位宽整数码存入 int32 或 FP32 不会提高量化精度。低位宽 bias 在第一次量化时就可能损失信息，之后即使换算到更宽的累加器也无法恢复。

### 固定 bias 网格的训练余量

关闭对齐时，两种原生算子对新校准的 `bias_ih` 和 `bias_hh` 在各自量化组内采用下式。

```text
M = max(abs(bias_min), abs(bias_max))
Sb = max(2 * M, 0.01) / qmax
```

在 Po2 模式下，工具还会将该 scale 严格向上取为 2 的幂。这样会扩大独立 bias 网格能表示的范围，实际浮点 bias 不变。固定网格后，QAT 更新 bias 时就有了更多余量，代价是量化步长变大。

CPU 校准和 PTQ 也采用这项策略，但 CPU 仍不支持训练。工具不会自动扩大已导入或锁定的编码范围，QAT 期间也不会持续扩大范围。

MinMax、Percentile 和 SQNR 都采用上述规则。bias 不使用直方图裁剪，也不靠增加常数 bin 来扩展范围。校准会将观测范围至少扩大一倍。即使 bias 为零，也会预留至少 ±0.01 的可训练区间。

以 8 位为例，最小 affine 步长约为 7.87e-5，Po2 步长约为 1.22e-4，可以表示 1e-4 量级的更新。位宽、对称零点和部署时的计算方法不变。

预留范围仍可能在较大学习率或长时间训练下用尽。训练时请同时检查偏置是否饱和、梯度是否正常以及任务指标的变化。需要其他范围策略时，可以加载已独立验证的显式编码。

如果后端直接按 INT32 累加，并要求 `Sb = Sx * Sw`，请先核对当前网格能否表示实际 bias。按 bias 观测值单独计算 scale 并为低位宽编码预留训练余量，不能替代这项检查。即使算子数值测试通过，也只能说明算子按指定网格执行了计算。是否允许使用独立 bias scale，还要看目标后端的部署规范。

### 部署检查

导出前请确认目标后端支持所选 bias 位宽。INT32 指量化编码范围，FP32 载体
无法逐个精确表示绝对值大于 2²⁴ 的所有整数码。
