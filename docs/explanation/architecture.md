# rx-met 系统架构

rx-met 从 PyTorch 模型或已有的 ONNX 模型开始量化。下文沿这两条路径说明各模块如何传递模型、配置和编码，再介绍原生库、运行环境和应用包的构建关系。安装与运行见[用户指南](../getting-started.md)，配置字段见[量化配置](../reference/configuration.md)，设计取舍见[架构决策](../adr/)。

## 1. 目标与范围

rx-met 面向 Linux x86_64 CPU 和 NVIDIA GPU 上的小模型量化，目标包括：

- 为 PyTorch 模型提供 PTQ、QAT、混合精度、Power-of-2 和 ONNX 导出流程。
- 为已有 ONNX 模型提供直接 PTQ 和编译器制品导出流程。
- 通过 QuantGRU / QuantLSTM 提供可校准、可训练的量化循环算子。
- 复用共享量化算法和配置，保持 PyTorch、ONNX 与部署制品的一致性。
- 通过版本化 Docker 镜像提供可复现的构建和运行环境。

发布变体包括 `cpu`、`cu118`、`cu126` 和 `cu130`。CPU 支持校准与 PTQ，浮点训练和
QAT 使用 CUDA。大模型量化由其他项目负责。

## 2. 系统上下文

```mermaid
flowchart LR
    TorchModel[PyTorch 模型] --> TorchFlow[aimet_torch 模块]
    OnnxModel[ONNX 模型] --> OnnxFlow[aimet_onnx 模块]
    Calibration[代表性校准数据] --> TorchFlow
    Calibration --> OnnxFlow

    Common[aimet_common 共享模块] --> TorchFlow
    Common --> OnnxFlow
    Native[AIMET 原生适配器] --> Common
    Recurrent[QuantGRU / QuantLSTM 适配器] --> TorchFlow
    Recurrent --> OnnxFlow

    TorchFlow --> TorchArtifacts[ONNX 和编译器 JSON]
    TorchFlow --> Checkpoints[训练检查点]
    OnnxFlow --> OnnxArtifacts[Clean ONNX 和编译器 JSON]
    OnnxFlow --> Reports[运行报告]

    Build[Docker 构建与发布模块] --> Runtime[版本化运行镜像]
    Runtime --> TorchFlow
    Runtime --> OnnxFlow
```

PyTorch 和 ONNX 各有独立的量化入口。两者共用 `aimet_common` 中的算法和 `native` 中的 C++/CUDA 实现。在 PyTorch 模型中，QuantGRU 和 QuantLSTM 替换原有的循环层。ONNX PTQ 则通过适配器调用这两个算子，复用它们的校准和量化前向计算。

## 3. 模块划分

| 模块 | 主要接口 | 职责 |
| --- | --- | --- |
| `aimet_common` | QuantSim 公共定义、配置规则、Power-of-2 数值函数 | 框架无关的量化算法、图规则和原生库加载 |
| `aimet_torch` | `QuantizationSimModel`、`align_bias_scale()`、混合精度与 QAT 工具、`export_onnx_json()` | PyTorch 图准备、量化器管理、普通 bias 对齐、QuantGRU / QuantLSTM 协作和导出后处理 |
| `aimet_onnx` | ONNX QuantSim、`align_onnx_bias_scale()`、`run_onnx_ptq()`、`CompilerEncodingConverter` | ONNX Runtime 会话、校准、普通 bias 对齐、可选 Po2 转换和节点与编码的映射 |
| `native` | 安装到 `aimet_common` 的 Python 扩展和 ONNX Runtime custom op | AIMET C++/CUDA 量化内核与 Python 绑定 |
| `quant_gru` / `quant_lstm` | `QuantGRU` / `QuantLSTM`、`GRU_config` / `LSTM_config`、量化参数导入导出 | CPU/CUDA 循环层、校准器、激活实现、量化前向和 CUDA 反向传播 |
| 构建与发布 | `scripts/environment/*.sh`、`scripts/release/*.sh` | 依赖锁、环境镜像、项目 wheel、验收和归档 |

`aimet_onnx.rx_ptq` 读取模型、配置和校准样本，创建 QuantSim 后执行校准和 PTQ 评估。如果需要 Po2 转换或 bias 对齐，它会在相应的评估阶段使用对齐后的网格。完成量化后，工具导出模型和编码，再重载并验证结果。

发布脚本根据所选 CPU 或 CUDA 变体查找匹配的环境，构建 wheel、组装应用包，最后执行离线安装自检。

## 4. PyTorch 量化流程

标准入口位于 [`examples/quick_start_kws.py`](../../examples/quick_start_kws.py)。
下图表示模型接入时的阶段选择；当前 KWS 示例演示执行 Po2，实际项目按目标后端要求选用。

```mermaid
flowchart LR
    FP[浮点 PyTorch 模型] --> Prepare[prepare_model]
    Prepare --> Sim[QuantizationSimModel]
    Base[QuantSim 基础配置] --> Sim
    Mixed[节点级量化覆盖] -->|可选| Sim
    Sim --> Calibrate[compute_encodings 校准]
    Calibrate -->|按需| Bias[INT32 bias 对齐]
    Bias --> PTQEval[PTQ 评估]
    Calibrate --> PTQEval
    PTQEval -->|可选| Po2[Power-of-2 转换]
    PTQEval -->|保留 affine 网格| Ready[选定量化网格]
    Po2 --> ReAlign[按需重新对齐 bias，再评估]
    ReAlign --> Ready
    Ready -->|仅 PTQ| Quantized[量化模型]
    Ready -->|CUDA QAT| QAT[冻结量化参数并微调]
    QAT --> Quantized
    Quantized --> Export[export_onnx_json]
    Quantized --> State[KWS 显式保存主权重检查点]
    Export --> ONNX[部署 ONNX]
    Export --> Enc[编译器 encodings]
```

流程接口遵循以下约束：

1. `prepare_model` 在 QuantSim 创建前完成模型图规范化。
2. 创建 QuantSim 时显式指定 JSON1，并按需传入 JSON2，合并后校验。已有模拟器仍可在校准前动态应用节点规则。
3. `compute_encodings` 使用代表性数据收集激活范围，参数编码从模型权重和偏置计算。
4. 目标后端需要累加器编码时，启用 bias 对齐。整网接口会自动完成对齐，无需再手动调用 `align_bias_scale()`。普通 Conv/Linear 的 bias 默认使用 INT32，scale 按 `Sb = Sx * Sw` 计算。
5. Power-of-2 按目标后端要求选用。转换后按需重新对齐 bias，再评估。省略转换时沿用 affine PTQ 网格。
6. KWS 的 QAT 阶段冻结最终选定的量化参数和 BatchNorm 状态；只做 PTQ 时直接导出。
7. KWS 在导出前将 QuantSim 模型切换到 CPU 和 eval 模式，导出器以 CPU 上的浮点模型生成 ONNX 图。
8. 重载流程使用相同的模型准备参数、配置文件、默认位宽和量化方案。

KWS 的 `--ptq-only` 模式从浮点检查点开始，跳过浮点训练和 QAT，支持 CPU 和 CUDA。`export_onnx_json()` 只返回 ONNX 和编码的路径，KWS 示例另行保存主权重。

主权重检查点不含 QuantSim 的内部状态。重载时，先加载主权重，再创建 QuantSim 并加载编译器编码。PTQ-only 模式会将重载结果与导出前保存在内存中的最终输出比较，把评估指标和恢复误差写入元数据。

QuantGRU 和 QuantLSTM 与普通层在同一次 `compute_encodings` 调用中校准。循环层按 `GRU_config` 或 `LSTM_config` 中的位宽和粒度设置，自行收集内部算子的取值范围。

整网默认启用 bias 对齐。原生循环层会为两路线性分支分别计算输入和权重 scale 的乘积。关闭对齐时，内部 bias 保留独立网格，再通过 `bias_to_accumulator` 重缩放到各分支的累加器尺度。单独调用普通层的对齐函数不会改变原生算子的位宽、网格或训练余量。

## 5. ONNX PTQ 流程

[ONNX 示例](../../examples/quick_start_onnx_ptq.py)和 [ONNX PTQ 库](../../src/aimet_onnx/rx_ptq/)共用校准与导出逻辑。示例默认在 `output/quick_start_kws/<gru|lstm>/` 下查找最近一次成功导出的 ONNX 文件。`--rnn-type` 默认为 `gru`。也可以用 `--model` 指定模型，用 `--calib-dir` 指定预处理好的样本。省略校准目录时，标准 KWS 模型可以直接从 Speech Commands 抽样并提取 MFCC。

KWS 示例从 `examples/common/kws_model.py` 加载模型、图准备和检查点定义。输入维度、类别数、数据加载和 MFCC 前处理由 `examples/common/kws_data.py` 提供。ONNX 示例直接复用这个数据模块，两个示例分别组织自己的量化步骤。

CPU 和 CUDA 验证脚本会调用量化库，保存各阶段的输出。ONNX 验证脚本通过 `run_onnx_ptq(on_evaluation=...)` 获取这些结果。

下图展示示例和 `run_onnx_ptq()` 的执行顺序。校准后，普通层 bias 对齐和 Po2 转换可以分别开关。示例在 `compute_encodings()` 中读取配置并执行转换。关闭 Po2 的方法见 [ONNX PTQ](../guides/onnx.md)。两种调用方式都支持导出与恢复。

```mermaid
flowchart LR
    Model[已有 ONNX] --> Inputs[读取输入契约]
    Data[NPY / NPZ 校准样本] --> Inputs
    Inputs --> Sim[创建 ONNX QuantSim]
    BaseConfig[QuantSim 基础配置] --> Sim
    MixedConfig[节点级量化覆盖] -->|可选| Sim
    Sim --> Calibration
    Calibration -->|按需| Bias[INT32 bias 对齐]
    Bias --> PTQEval[PTQ 评估]
    Calibration --> PTQEval
    PTQEval -->|可选| Po2[Power-of-2 转换]
    Po2 --> ReAlign[按需重新对齐 bias，再评估]
    PTQEval -->|保留 affine 网格| Final[最终量化状态]
    ReAlign --> Final
    Final --> Clean[Clean ONNX]
    Final --> Compiler[编译器 JSON]
    Clean -->|读取图和端口归属| Restore[重建 QuantSim 并评估]
    Compiler -->|恢复量化网格| Restore
    Restore --> Meta[评估报告]
```

`run_onnx_ptq()` 提供端到端接口，先校准启用的 bias，默认随后执行累加器对齐。目标后端采用独立
bias 网格时传入 `align_bias_scale=False`，需要 affine PTQ 时传入 `enable_po2=False`。
metadata 只记录实际执行的评估阶段，恢复验证比较导出前最终量化状态的输出。

`CompilerEncodingConverter` 将每个启用的量化器映射到节点输入、输出或参数，生成 `schema_version: 4` 的编码。所有算子都用 `real = scale * (q - zero_point)` 还原实数。导出时，工具既检查是否漏掉了量化器，也检查编码中有没有找不到对应图对象的键。

部署时需要同一次导出的 Clean ONNX 和编译器编码。重载时，加载器从 ONNX 读取模拟器的端口归属和浮点舍入方式，从 JSON 读取量化网格。重建 QuantSim 后再核对编码。`run_onnx_ptq()` 比较导出前后的输出，ONNX PTQ 示例则运行重载后的模型并记录验证指标。

独立 ONNX 适配器的设计理由见
[ADR 0001](../adr/0001-direct-onnx-ptq-compiler-adapter.md)，encoding 与 Po2 决策见
[ADR 0002](../adr/0002-compiler-native-encodings-and-po2.md)。

## 6. QuantGRU / QuantLSTM 集成

QuantGRU 位于 [`operators/quant-gru`](../../operators/quant-gru/)，通过
`quant_gru.QuantGRU` 提供 PyTorch 模块接口；QuantLSTM 位于
[`operators/quant-lstm`](../../operators/quant-lstm/)，接口为 `quant_lstm.QuantLSTM`。两者支持：

- `num_layers=1`。
- `dropout=0`。
- 单向和双向循环层。
- CPU/CUDA 浮点、校准和 PTQ 前向，以及 CUDA 训练与 QAT。CPU 原生前向使用 `eval()`。
- MinMax、SQNR 和 Percentile 校准。
- per-tensor、per-gate 和 per-channel 权重、偏置量化。

QuantGRU 的 CUDA `quant_storage_dtype` 选择独立的 FP32 或 INT32 载体计算路径；CPU
目前仍使用整数核心。激活采用真实函数还是 PWL 由构建开关 `USE_REAL_ACTIVATION` 决定，
与载体选择分开。执行边界与替代旧共享前向方案的理由见
[GRU 独立 carrier 决策](../adr/0007-gru-independent-carriers-and-activation.md)。

`GRU_config` 和 `LSTM_config` 在 JSON1 中定义类型规则。构造器按 JSON2 的 `layer_name_config` 覆盖指定实例，并把合并后的配置交给对应算子。Python 接口调用原生扩展，扩展再
调用 CPU/CUDA 实现。量化参数导出与整模型导出通过 `src/aimet_torch/rx_export`
汇合。

整模型调用顺序与接入点对照见[循环算子接入](../guides/recurrent.md)，h/c 状态和参数回读的
完整协议见[算子编码参考](../../operators/quant-lstm/docs/aimet_integration.md#编码与-onnx)。

## 7. AIMET 原生适配器

[`native`](../../native/) 保存 `aimet_common` 和 `aimet_onnx` 所需的 C++/CUDA 实现：

| 路径 | 职责 |
| --- | --- |
| `native/common` | 通用量化核心和 `_libpymo` binding |
| `native/onnx` | `libquant_info` 和 ONNX Runtime custom op |
| `docker/environment/third_party/onnxruntime` | 固定版本的 ONNX Runtime 头文件与许可证 |
| `native/tests` | CPU/CUDA Execution Provider 冒烟测试 |

原生构建向 `src/aimet_common` 安装 `_libpymo`、`libquant_info` 和
`libaimet_onnxrt_ops.so`。Python wheel 构建会检查这些文件的完整性。源码来源、ABI
和构建命令见 [AIMET ONNX 原生运行库](../development/native.md)。

## 8. 配置接口

两个示例脚本都要求 `--base-config`，`--node-override-config` 可选。下表中的 JSON 是供用户选择的模板。新建 RX 量化任务必须显式传入 `base_config_file`。配置文件可以省略个别字段，具体初值由库提供。

| 配置 | 配置文件 | 使用方式 |
| --- | --- | --- |
| Python 兼容范围与包依赖 | `pyproject.toml` | Python 构建模块 |
| CPU/CUDA 变体与精确依赖 | `docker/variants.json` | 依赖工具和 Docker 构建模块 |
| QuantSim 基础配置模板 | `examples/config/base_config.json` | PyTorch 与 ONNX QuantSim |
| 节点例外模板 | `examples/config/node_override_config.json` | PyTorch 与 ONNX 按名称逐字段覆盖，整类原生配置见 JSON1 |

`scripts/dependencies.py lock` 根据 `docker/variants.json` 生成
`docker/docker-bake.hcl` 和 `docker/requirements/*.lock`。生成文件由一致性测试校验。

普通算子先继承前端初值，再按 JSON1 的全局默认值、分组规则和类型规则逐字段覆盖。应用 JSON2 时，先检查精确名称。如果没有适用的设置，就按文件顺序选择第一条有效的通配规则。选中的规则只覆盖写明的字段。已注册的类型在当前模型中没有匹配节点时，工具会告警并跳过该项。未知类型会导致配置加载失败。

## 9. 构建与发布架构

```mermaid
flowchart LR
    Matrix[docker/variants.json] --> Lock[scripts/dependencies.py]
    Lock --> Bake[Bake 配置和依赖锁]
    Matrix --> EnvDocker[独立构建上下文和 Dockerfile.environment]
    EnvDocker --> BuildEnv[build-env]
    EnvDocker --> RuntimeEnv[runtime-env]
    Bake --> ProjectBuilder
    BuildEnv --> ProjectBuilder[Dockerfile project-builder]
    Source[当前源码] --> ProjectBuilder
    ProjectBuilder --> Wheels[rx-met / QuantGRU / QuantLSTM wheels]
    Wheels --> Bundle[应用包 / install.sh / manifest / SHA256SUMS]
    RuntimeEnv -->|按需导出| Images[runtime 镜像归档]
    Bundle --> Install[离线安装到版本目录]
    RuntimeEnv -->|复用本地镜像| Install
    Images -->|加载归档| Install
    Install --> Verify[纯 runtime 挂载只读安装目录进行验收]
```

环境镜像和应用包使用独立版本；公共环境名和版本由 `docker/variants.json` 定义，
环境定义由本仓库维护，并通过环境版本标签复用兼容镜像：

- 环境版本随 CUDA、Python、Torch、ONNX Runtime 或构建工具链变化。
- 项目版本随 AIMET Python、原生实现、QuantGRU / QuantLSTM、示例或产品行为变化。
- 项目构建复用匹配的 build-env 和 runtime-env。

用 `scripts/release/build.sh` 构建应用包，用 `scripts/release/verify_bundle.sh` 验收安装结果。产品目录保存应用归档及各自的 `.sha256` 文件，包内包含示例源码和应用文件校验清单。公共环境单独交付，目录中有镜像归档、每个镜像的 `.sha256` 和 `.json` 文件以及 README。具体步骤见 [Docker 构建与发布](../development/release.md)。

## 10. 制品关系

| 制品 | 生产模块 | 主要用途 |
| --- | --- | --- |
| rx-met wheel | 项目 builder | 安装 `aimet_common`、`aimet_torch` 和 `aimet_onnx` |
| QuantGRU wheel | QuantGRU builder | 安装 `quant_gru` 和对应 CPU/CUDA 原生扩展 |
| build-env / runtime-env | 环境构建模块 | 固化编译环境与运行依赖 |
| 应用包 | 发布构建模块 | `install.sh` 在匹配的 runtime 中安装项目包；README 说明 Docker 运行方式 |
| runtime 镜像归档 | 环境导出入口或发布命令的 `--with-env` | 将匹配的 runtime 交付给没有本地镜像的机器 |
| QuantLSTM wheel | QuantLSTM builder | 安装 `quant_lstm`、对应 CPU/CUDA 原生扩展和默认配置 |
| PyTorch 检查点 | KWS 示例 | 主权重、网络类型和外置 MFCC 状态；量化编码单独保存 |
| 部署 ONNX + encodings | PyTorch 导出流程 | PyTorch 模型部署 |
| Clean ONNX + compiler encodings | ONNX PTQ 流程 | 已有 ONNX 模型部署 |
| metadata | ONNX PTQ 流程 | 输入、校准、bias 对齐、已执行的可选 Po2、覆盖率和数值对比记录 |

模型文件必须与同一次导出的 encodings 配套使用。交付时，归档旁的同名 `.sha256` 文件用于校验整个归档。解压后，查看 `manifest.json` 可了解安装内容，使用 `SHA256SUMS` 可逐一校验包内的应用文件。

## 11. 验证策略

| 验证层级 | 入口 | 覆盖内容 |
| --- | --- | --- |
| 依赖配置 | `tests/release/test_dependencies.py` | 版本范围、变体矩阵、Bake 配置和 lock 一致性 |
| AIMET 原生库 | `native/tests/smoke_onnx_runtime.py` | Python 扩展和 ONNX Runtime custom op |
| QuantGRU | `operators/quant-gru/tests/` | 浮点、量化、校准、训练和导出行为 |
| QuantLSTM | `operators/quant-lstm/tests/` | 浮点、量化、校准、CUDA 训练和导出行为 |
| 应用安装目录 | `scripts/release/verify_bundle.sh` | 包版本、原生依赖、AIMET、QuantGRU / QuantLSTM；CPU PTQ 或显式启用的 GPU 冒烟流程 |
| KWS 示例 | `scripts/release/verify_kws_example.sh` | PyTorch PTQ、Po2、QAT、导出和重载 |
| ONNX PTQ 示例 | `scripts/release/verify_onnx_ptq_example.sh` | ONNX 校准、Po2 转换演示、制品导出和重载 |
| CPU/GPU PTQ 对照 | `scripts/validation/verify_examples_cpu_gpu.py` | 独立调用量化库，在同一检查点、固定样本下比较 Torch/ONNX PTQ 制品和逐阶段输出 |

正式发布应完成静态验收和对应设备的示例验证；CUDA 变体还需目标 GPU 验收。

## 12. 约束与风险

- 原生 AIMET 基线固定在 2.17.0。升级需要同时验证 Python 行为、原生 ABI、构建和
  encoding 格式。
- PyTorch 和 ONNX 流程共享配置与 Power-of-2 算法。共享实现集中在
  `aimet_common`，保持两条路径的行为一致。
- 编译器 encoding schema 是部署接口。schema 变化需要版本说明、兼容性策略和回归
  测试。
- 量化结果依赖模型、校准数据和配置。性能与精度结论需要记录完整复现条件。
- CUDA 变体声明需要在目标 GPU 和驱动环境验证，最低驱动兼容性需要在对应版本验收。
- runtime 与应用包的版本关系记录在 manifest 中，发布和回滚通过选择应用安装目录及
  其匹配的 runtime、启动新容器完成。

## 13. 架构决策

- [ADR 0001：使用独立的 ONNX PTQ 编译器适配器](../adr/0001-direct-onnx-ptq-compiler-adapter.md)
- [ADR 0002：输出使用真实 Power-of-2 scale 的编译器 encodings](../adr/0002-compiler-native-encodings-and-po2.md)
- [独立 runtime 与应用 bundle](../adr/0003-runtime-and-application-bundles.md)
- [统一编译器编码处理与导出入口名称](../adr/0003-shared-compiler-encodings.md)
- [ONNX 全连接的单一输出量化边界](../adr/0004-onnx-linear-quantization-boundary.md)
- [GRU carrier 共用整数目标前向（已被 0007 替代）](../adr/0005-gru-shared-integer-forward.md)
- [FX 展开模块的参数量化归属](../adr/0006-fx-parameter-quantization.md)
- [GRU 独立 carrier 与统一激活开关](../adr/0007-gru-independent-carriers-and-activation.md)
- [ONNX 输入与复合表达式的量化域归属](../adr/0008-onnx-quantization-domain-ownership.md)
- [显式量化配置与旧编码的有效状态](../adr/0009-explicit-quantization-overrides.md)
- [静态 MatMul 的权重角色与内部规范化](../adr/0010-static-matmul-weight-roles.md)

新增模块或改变公开接口时，应同步更新本文档。非显然的设计取舍通过新 ADR 记录。
