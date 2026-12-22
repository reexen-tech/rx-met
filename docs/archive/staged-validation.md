# 分阶段校准历史验收记录

这次验收检查了相邻端口能否自动统一量化网格，以及分阶段校准和重载能否保留已有编码。以下结果只适用于当时使用的镜像、模型和测试范围。

## 验收对象

对照基线为 `50b9159adc4b63405016906c1c5b1491b9923ce4`，当时的工作区包含尚未提交的实现。

| 入口 | 核对内容 |
| --- | --- |
| [第一阶段设计](recurrent-design.md) | 自动统一规则、分轮启用策略和验收条件 |
| [Torch 端口追踪](../../src/aimet_torch/rx_rules.py)、[网格共享](../../src/aimet_torch/rx_grids.py) | 直接连接、视图、分支、锁定优先级、校准和 QAT |
| [原生网格更新](../../src/aimet_common/rx_native_grids.py)、[分轮加载](../../src/aimet_torch/staged_quantization_utils.py) | GRU/LSTM 输入输出、精确重载、旧编码默认锁定 |
| [Torch 流程](../../src/aimet_torch/rx_quant.py)、[ONNX 流程](../../src/aimet_onnx/rx_quant.py)、[ONNX 网格](../../src/aimet_onnx/rx_ptq/shared_grids.py) | 校准、Po2、bias、编译器导出前检查 |
| [集成测试](../../tests/integration/test_rx_quant.py)、[验收脚本](../../scripts/internal/verify_phase1.sh) | 查看断言和实际执行清单。专项与回归存在重叠，不累加测试数 |

## 建议独立构造的场景

- 将同一个输出送给两个格式兼容的下游算子，再分别导入互相冲突的锁定编码。对比报错前后的原生参数、普通参数和锁定状态，确认没有只写入部分参数。
- 分别测试直接连接、转置、切片、浮点 ReLU 和不同的通道轴。对于格式兼容的端口，除 min/max 外，还要比较实际的 scale、zero point 和整数范围。
- 第一轮只启用 GRU，第二轮增加 Conv，第三轮再增加 Add。逐轮改变输入幅度，检查累计导出的编码。交换前两轮顺序，再用 LSTM 替换 GRU 复测。分别覆盖默认锁定和显式 `allow_overwrite=True`，并检查 affine、Po2 和 bias 对齐。
- 单独检查双向循环层和多输入分支，确认没有把正向摘要套用到其他方向或分支。验证 CUDA 时，还要检查运行时是否回退，并核对重载结果。provider 列表只能说明会话配置，要确认每个节点实际在哪台设备上执行，需查看 ONNX Runtime 的性能分析记录。

## 2026-12-17 修复后复验

复验使用了相同的 rx-quant-env 镜像和本地 wheel。CPU 和 CUDA 各通过 57 项专项测试，扩大回归时各运行 164 项。CPU 跳过了 4 项 CUDA 专属测试，CUDA 全部通过。专项测试与扩大回归有重叠，不能把两者相加作为独立用例总数。

[新增回归](../../tests/torch/test_grid_groups.py)检查了部分编码导入时的冲突，以及加载失败后原参数和输出是否保留。测试还覆盖单个锁定分支、隐藏状态与细胞状态、双向公共输入、逐通道转置、QAT 更新和显式解锁。双向输出仍按方向保留独立网格。

原有测试显式启用了所需的 Add 或 Mul 端口。FX 浮点重建测试仍使用原来的默认配置。

额外探针在 CPU 和 CUDA 上合计检查了 Torch 的 72 个轮次和 ONNX 的 48 个轮次。每轮重载前后，输出的最大绝对差均为 0。

在抽查的 CUDA 重载样本中，ORT 使用 CPU provider 调度 NativeGRU 和 NativeLSTM，期间发生了主机与设备之间的数据拷贝。原生模块的输入、权重和输出都位于 cuda:0，profiler 也记录到了对应的 CUDA 内核。此次检查只覆盖有代表性的前向计算，没有逐节点检查整个回归集。
