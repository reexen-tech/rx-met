# GRU 独立 carrier 与统一激活开关

状态：接受。替代 [0005 中的共享整数前向决策](0005-gru-shared-integer-forward.md)，
保留其中参数锁定、网格恢复和 zero-point 修复。

本篇讨论 **GRU 量化点全开时的前向计算**。当前版本关闭部分可选点后会进入[混合前向](../reference/quant_config.md#quantgru-和-quantlstm)，门函数使用真实 sigmoid/tanh，不受下述载体和激活开关控制。

## 量化码载体

在 CUDA 上，`quant_storage_dtype` 同时决定量化码的存储类型和计算实现。此前，FP32 入口调用整数核心，再将缓存转为 FP32，切换选项只能改变缓存类型。

恢复独立实现后，默认的 `float32` 路径由 `quantGRUForwardFP()` 调用 `ForwardPassQuantFP`，使用 FP32 量化码、SGEMM 和浮点重缩放，并显式舍入和截断。`int32` 走独立的整数路径。两条路径都执行量化计算。

CPU 包的全开量化前向仍使用整数核心，选择 `float32` 只改变返回的码值缓存类型。

所有量化边界都使用 `clamp(round_to_nearest_even(x / scale) + zero_point)`。先舍入再加零点，才能保证零点为奇数时，落在半格上的输入仍按最近偶数规则取整。

调用方只需使用 `quantize()` 或 `quantize_f()`。这两个接口依次完成舍入、零点平移、饱和处理和安全的存储类型转换，并记录训练所需的 mask。重载编码 scale 时，解码后也调用这两个完整接口。计算未截断码值的逻辑留在 `quant_gru_detail` 内部，无需调用方自行组合。

## 激活算法

两条 CUDA 路径的三个门共用编译开关 `USE_REAL_ACTIVATION`。选择量化码载体不会改变激活算法。

- 定义宏时，以实际量化 scale 反量化、计算标准 sigmoid/tanh、再量化。
- 未定义宏时，使用相同分段规则生成的 16 段 PWL；两条路径分别使用浮点或整数载体求值。

真实激活构建不需要 LUT，因而不包含 LUT 字段，也不执行 LUT 生成、初始化、复制和
设备参数传递。训练和推理不自行切换激活算法。标准 STE 反向继续使用前向门值与截断
mask，不改为 PWL 的分段斜率。

共享库、Python 扩展和 wheel 构建都读取环境变量 `RX_MET_USE_REAL_ACTIVATION=0/1`，对应 CMake 选项 `USE_REAL_ACTIVATION=OFF/ON`。默认关闭，只有开启时才定义 C++ 宏。

环境变量只为首次配置提供默认值。显式 CMake 选项和已有缓存的优先级更高。切换模式后，须用同一设置重新编译共享库和扩展，不能混用不同模式的二进制文件。

## 验证与限制

验证覆盖两种载体、两种激活构建模式、affine/Po2、截断边界、非零 zero-point、QAT 和
编码重载，分别对照各自参考。独立执行允许浮点有效精度和乘移近似带来的数值差异，
不要求跨 carrier 输出、mask 和梯度逐位相同，也不据此推断任务精度提升或硬件加速。
FP32 对超过 `2^24` 的整数、乘积或累加不能保证精确；独立 NPU 对齐仍需目标端验证。
