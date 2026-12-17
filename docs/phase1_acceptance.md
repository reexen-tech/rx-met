# 第一阶段独立验收交接

## 可直接使用的提示词

```text
请在 /home/chengxing.zou.srv/projects/rx-met 验收当前未提交的第一阶段实现。先读 docs/GRU_LSTM_point_quantization_plan.md 的第一阶段和验收条件，检查 git status、git diff 及未跟踪的新模块。范围是相邻网格自动统一和分阶段量化，不含第二阶段的循环层内部点位开关。

请独立审查生产代码、补充边界测试并实际运行 CPU、CUDA。只用 rx-quant-env。使用 docs/phase1_acceptance.md 的复现命令，先记录独立观察，再看该文件末尾的开发侧结果。确认 CUDA 张量、原生 GRU/LSTM 和 ONNX Runtime 执行设备，报告跳过项，不能把 CPU 回退当作 GPU 验证。

重点复核同格式强制统一、不同格式隔离、冻结端优先、冲突不污染旧状态、Po2 与 bias 顺序、三轮导出重载、QAT 和分支。自行构造至少一个现有测试未覆盖的反例。对回归失败逐项在相同环境对比 50b9159adc4b63405016906c1c5b1491b9923ce4，区分新增问题与基线问题。

保持工作区现有修改，不提交或修改生产代码。临时测试和日志放在 /tmp。输出通过、有条件通过或不通过，列明证据、失败的最小复现、文件行号、预期与实际、严重度和未覆盖项。遇到真实缺陷先报告，不通过修改断言消除失败。
```

## 验收对象

分支为 `zcx`，本次对照基线为 `50b9159adc4b63405016906c1c5b1491b9923ce4`。请打开同一工作区。仅检出该提交会遗漏未提交改动。记录验收时的 Git 状态，若工作区已经变化请注明。

| 入口 | 核对内容 |
| --- | --- |
| [第一阶段设计](GRU_LSTM_point_quantization_plan.md) | 自动统一规则、三轮启用顺序和验收条件 |
| [Torch 端口追踪](../src/aimet_torch/rx_rules.py)、[网格共享](../src/aimet_torch/rx_grids.py) | 直接连接、视图、分支、锁定优先级、校准和 QAT |
| [原生网格更新](../src/aimet_common/rx_native_grids.py)、[分轮加载](../src/aimet_torch/staged_quantization_utils.py) | GRU/LSTM 输入输出、精确重载、旧编码默认锁定 |
| [Torch 流程](../src/aimet_torch/rx_quant.py)、[ONNX 流程](../src/aimet_onnx/rx_quant.py)、[ONNX 网格](../src/aimet_onnx/rx_ptq/shared_grids.py) | 校准、Po2、bias、编译器导出前检查 |
| [集成测试](../tests/integration/test_rx_quant.py)、[验收脚本](../scripts/internal/verify_phase1.sh) | 查看断言和实际执行清单。专项与回归存在重叠，不累加测试数 |

## 复现命令

在仓库根目录分别运行各条命令。回归可能返回非零退出码，仍需运行其余命令。脚本使用当前主机本地的 `rx-quant-env-build:202610-cpu` 和 `rx-quant-env-build:202610-cu126`，只读挂载工作区，禁用网络。在容器临时目录解包 `.release/wheels/1.2.0/202610/<变体>/wheels` 的三个本地 wheel，再覆盖为被测版本的 Python 源码。原生二进制来自 wheel，未重新编译。CUDA 默认使用 GPU 0，可用 `RX_GPU` 选择设备。

```bash
bash scripts/internal/verify_phase1.sh cpu focus
bash scripts/internal/verify_phase1.sh cu126 focus
bash scripts/internal/verify_phase1.sh cpu regression
bash scripts/internal/verify_phase1.sh cu126 regression
bash scripts/internal/verify_phase1.sh cpu regression 50b9159adc4b63405016906c1c5b1491b9923ce4
bash scripts/internal/verify_phase1.sh cu126 regression 50b9159adc4b63405016906c1c5b1491b9923ce4
```

指定提交时，脚本将该版本的源码和测试归档给临时容器，工作区保持原样。专项包含新增测试，仅在工作区执行。保留每条命令的标准输出、标准错误及退出码。对比失败时按方法、子测试参数及异常原因核对。

## 建议独立构造的场景

- 同一输出分给两个兼容消费者，分别导入相互冲突的锁定编码。检查冲突前后的原生和普通参数以及锁定状态，防止部分写入。
- 分别对直接连接、转置、切片、浮点 ReLU 和不同通道轴做测试。兼容时比较实际 scale、zero point 和整数范围，不能只比较 min/max。
- 按 GRU → 增加 Conv → 增加 Add 逐轮变换输入幅度，检查累计导出。交换前两轮并换 LSTM。覆盖默认锁定和显式 `allow_overwrite=True`，以及 affine、Po2 和 bias 对齐。
- 对双向循环层和多输入分支单独取证。确认不会套用正向摘要。CUDA 验证中另查运行时回退和重载结果。用 ONNX Runtime profiling 判断节点级执行位置，提供程序列表只能证明会话配置。

## 2026-12-17 修复后复验

在相同 rx-quant-env 镜像与本地 wheel 上复跑工作区。两端专项各 57 项通过，扩大回归各运行 164 项。CPU 跳过 4 项 CUDA 专属测试，CUDA 全部通过。专项和扩大回归有重叠。

[新增回归](../tests/torch/test_grid_groups.py)覆盖部分导入冲突、失败后参数和输出保留、单个锁定分支、隐藏状态与 Cell、双向公共输入、逐通道转置、QAT 更新和显式解锁。双向输出仍保留独立方向网格。原测试显式启用需要的 Add 或 Mul 端口，FX 浮点重建测试保留原有默认配置。

额外探针在 CPU、CUDA 合计检查 Torch 72 个轮次和 ONNX 48 个轮次，逐轮重载输出最大绝对差为 0。CUDA 重载样本中 ORT 用 CPU provider 调度 NativeGRU 和 NativeLSTM，存在主机和设备之间的拷贝。原生模块输入、权重和输出均在 cuda:0，profiler 记录到相应的 CUDA 内核。该检查覆盖代表性前向，未逐节点检查整个回归集。

## 修复前的开发侧对照结果

2026-12-16 在本机运行，CUDA 设备为 NVIDIA H200 NVL，Torch 分别为 2.9.1+cpu 和 2.8.0+cu126。脚本种子为 42。

| 环境 | 工作区专项 | 工作区扩大回归 | 基线扩大回归 |
| --- | --- | --- | --- |
| CPU | 51 项全部通过 | 158 项，2 条失败、6 条错误、4 项跳过 | 151 项，2 条失败、6 条错误、4 项跳过 |
| CUDA 12.6 | 51 项全部通过 | 158 项，2 条失败、5 条错误，无跳过 | 151 项，2 条失败、5 条错误，无跳过 |

失败、错误按 unittest 子测试记录计，不能直接从测试方法总数扣减。本轮工作区与基线的失败名称和子测试参数一致。扩大回归未全绿。

- `test_native_defaults_reach_both_frontends` 与 `test_native_rollback_and_repeated_calibration` 涉及双向循环层网格的导出校验。前者 CPU 的 GRU 和 LSTM 都报错，CUDA 仅 LSTM 报错。后者两端均为 GRU 和 LSTM 报错。
- `test_export_preserves_parameter_encodings_and_reload`、`test_float_checkpoint_and_stage_reload_preserve_semantics` 涉及 FX 参数导出与重载。
- `test_literal_scalar_slots_do_not_hide_uncalibrated_tensor_inputs` 在 ScalarFirst 与 KeywordScalarFirst 上均未触发预期异常。

专项测试补充了模型和输入的设备选择、原生重载后张量设备断言及 ONNX 会话首选 provider 断言。尚未逐节点核验 ONNX GPU 执行位置，也未覆盖第二阶段混合公式。
