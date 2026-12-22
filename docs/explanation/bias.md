# 普通层与循环层的 bias 编码

## Bias 编码差异

整网校准默认启用 `defaults.bias_alignment.enabled`。普通层和原生 GRU/LSTM
共用对齐策略。两路 Linear 保留各自的输入和权重网格，按方向、通道计算乘积。
即使 output 关闭，循环 Linear 仍以隐藏状态副本的网格作为入口。

### 乘积 scale 与独立 bias scale

| 属性 | 开启对齐 | 关闭对齐 |
| --- | --- | --- |
| bias 位宽 | `defaults.bias_alignment.bitwidth`，默认 INT32 | `operator_config.bias` 统一配置，未设置时继承 Gemm 和全局 bias 配置 |
| bias scale | 各路入口与权重最终 scale 的乘积 | 按各自统计独立计算 |
| 加入累加器前 | 同一尺度，重缩放比例为 1 | 从独立网格重缩放至累加域 |
| Po2 | 使用转换后的输入与权重重算乘积 | 独立 bias scale 向上取整 |

原生层在生成参数时执行对齐。底层普通层工具 `align_bias_scale()`、`align_onnx_bias_scale()`
仍只处理普通算子。单独使用原生算子且未加载 RX 基础配置时，沿用原生独立校准。

原生循环层有输入和循环两条线性分支，概念关系为：

```text
Sacc_ih[c] = Sx * Sw_ih[c]
Sacc_hh[c] = Sh * Sw_hh[c]

q_bias_ih = Quantize(bias_ih, Sb_ih, bias_bitwidth)
bias_acc_ih[c] = Rescale(q_bias_ih[c], Sb_ih[c] -> Sacc_ih[c])
linear_ih = Rescale(acc_ih + bias_acc_ih, Sacc_ih -> Slinear_ih)
```

循环分支同样先把 `bias_hh` 转换到 `Sacc_hh`。进入累加器前的重缩放按具体计算路径使用
尺度比值乘法、M+shift 或 Po2 移位，因此独立 bias scale 不表示 bias 未与相加域对齐。
CUDA 回归中的等值 bias 网格样例验证了：独立网格经重缩放后，输出和最终状态与乘积网格一致，
编码导出与重载保留结果。这不表示任意两组网格的量化误差相同。
bias 编码位宽、物理存储载体和累加器宽度是不同概念；
用 int32/FP32 容器保存低位宽整数码不会增加其量化精度。独立低位宽 bias
可能先丢失信息，随后重缩放到更宽的累加域不能恢复这些信息。

### 固定 bias 网格的训练余量

关闭对齐时，两种原生算子对新校准的 `bias_ih` 和 `bias_hh` 在各自量化组内采用下式。

```text
M = max(abs(bias_min), abs(bias_max))
Sb = max(2 * M, 0.01) / qmax
```

Po2 模式再将该 scale 严格向上取为 2 的幂。此策略扩大的是独立 bias 编码范围，
不会放大实际浮点 bias；目的是为固定网格下的 QAT 更新预留空间，代价是步长变粗。
新 CPU 校准/PTQ 也复用该策略，但 CPU 不因此支持训练。已导入或锁定的编码
不会被自动扩张，QAT 期间也不会持续扩大范围。

该规则适用于 MinMax、Percentile 和 SQNR；bias 不使用直方图裁剪或常数 bin 扩展范围。
观测范围至少扩大一倍，零 bias 获得至少 ±0.01 的可训练区间。8 位下最小 affine
步长约为 7.87e-5，Po2 步长约为 1.22e-4，可表示 1e-4 量级的更新。位宽、对称
零点和部署算术保持原有约定。余量不能保证任意学习率或训练时长下都不饱和，应同时
检查偏置饱和、梯度和任务指标；如需其他范围策略，可加载经过独立验证的显式编码。

若采用 INT32 且 `Sb = Sx * Sw` 的直接累加方案，通常应检查该网格下的 bias
可表示范围，而不是另按 bias 观测值推导独立 scale。低位宽独立 bias 加训练余量
并不等价于该方案。算子数值测试验证的是所配置网格下的执行结果，不能证明目标
部署规范接受独立 bias scale。

### 部署检查

导出前请确认目标后端支持所选 bias 位宽。INT32 指量化编码范围，FP32 载体
无法逐个精确表示绝对值大于 2²⁴ 的所有整数码。
