# 分阶段校准历史验收记录

本记录针对相邻网格自动统一与分阶段量化。历史数据仅适用于当时的镜像、模型和测试范围。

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

- 同一输出分给两个兼容消费者，分别导入相互冲突的锁定编码。检查冲突前后的原生和普通参数以及锁定状态，防止部分写入。
- 分别对直接连接、转置、切片、浮点 ReLU 和不同通道轴做测试。兼容时比较实际 scale、zero point 和整数范围，不能只比较 min/max。
- 按 GRU → 增加 Conv → 增加 Add 逐轮变换输入幅度，检查累计导出。交换前两轮并换 LSTM。覆盖默认锁定和显式 `allow_overwrite=True`，以及 affine、Po2 和 bias 对齐。
- 对双向循环层和多输入分支单独取证。确认不会套用正向摘要。CUDA 验证中另查运行时回退和重载结果。用 ONNX Runtime profiling 判断节点级执行位置，提供程序列表只能证明会话配置。

## 2026-12-17 修复后复验

在相同 rx-quant-env 镜像与本地 wheel 上复跑工作区。两端专项各 57 项通过，扩大回归各运行 164 项。CPU 跳过 4 项 CUDA 专属测试，CUDA 全部通过。专项和扩大回归有重叠。

[新增回归](../../tests/torch/test_grid_groups.py)覆盖部分导入冲突、失败后参数和输出保留、单个锁定分支、隐藏状态与 Cell、双向公共输入、逐通道转置、QAT 更新和显式解锁。双向输出仍保留独立方向网格。原测试显式启用需要的 Add 或 Mul 端口，FX 浮点重建测试保留原有默认配置。

额外探针在 CPU、CUDA 合计检查 Torch 72 个轮次和 ONNX 48 个轮次，逐轮重载输出最大绝对差为 0。CUDA 重载样本中 ORT 用 CPU provider 调度 NativeGRU 和 NativeLSTM，存在主机和设备之间的拷贝。原生模块输入、权重和输出均在 cuda:0，profiler 记录到相应的 CUDA 内核。该检查覆盖代表性前向，未逐节点检查整个回归集。
