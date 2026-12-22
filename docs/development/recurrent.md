# 维护 GRU 和 LSTM 接口

整模型调用顺序见[循环层接入](../guides/recurrent.md)，单独使用算子见[算子导航](../../operators/README.md)。

## 框架接入点（维护者）

| 模块 | GRU 接入 | LSTM 接入 |
| --- | --- | --- |
| `operators/` | 独立的 C++/CUDA 核心和 Python 绑定 | `quant-lstm/`，保留自身配置及数值语义 |
| `model_preparer.py` | FX 把 QuantGRU 视为叶节点 | 同样保留 QuantLSTM，不展开原生执行 |
| `utils.py`、`onnx_utils.py` | 现有 GRU 图分析与映射 | 注册 LSTM 为 ConnectedGraph 叶节点及 ONNX LSTM 类型，保留三个输出间的关系 |
| `v2/nn/modules/custom.py` | `QuantizedQuantGRU` 透传包装 | `QuantizedQuantLSTM`，关闭通用输入、输出及权重量化器 |
| `aimet_common/quantsim_config/compute_ops.py` | 跳过 GRU 的通用量化默认值 | 同时跳过 LSTM，防止二次量化 |
| `utils_rx.py` | `GRU_config`、Po2、统计 | 从同一入口接收配置和 Po2 策略，由算子执行并单独计数 |
| `v2/quantsim/quantsim.py` | 整数 QuantSim 默认启用原生量化，并配置 QuantScheme 和 Percentile | 同样默认启用；TF→MinMax、TF Enhanced→SQNR、Percentile 数值传入原生收集器 |
| `v2/nn.compute_encodings` | 同次前向收集 GRU 与普通层数据 | 同次收集 LSTM 两个方向，跳过已锁定参数，异常时恢复校准标志 |
| `staged_quantization_utils.py` | GRU AIMET encodings 加载 | LSTM 参数保存、加载、筛选、锁定；普通层输入编码也保存，保证阶段恢复完整 |
| `rx_export/export_onnx_json.py` | 标准 GRU 节点、编码回填 | 统一调用原生导出接口；算子负责 h/c、门与双向参数重排 |
| 构建与发布 | GRU wheel、镜像导入及 GPU 冒烟测试 | LSTM wheel、CUDA 变体版本、镜像导入及 QuantSim 校准与 QAT 冒烟测试 |
| ONNX 直量化 | 标准 GRU 通过原生适配器读取 `GRU_config` 并校准内部量化点 | 标准 LSTM 同样读取 `LSTM_config`，复用原生校准、Po2、编码和恢复接口 |

## 实现归属与统一接入

rx-met 从 `operators/quant-lstm/` 构建 LSTM 算子包。独立导入算子无需安装 AIMET。
使用含 `defaults` 或 `op_type` 的整网配置，或用 `is_quantized` 控制内部量化点时，
`load_bitwidth_config()` 需要 `aimet_common`。

LSTM 与框架的接口集中在 [lstm_aimet.py](../../operators/quant-lstm/pytorch/lstm_aimet.py)。

- `load_bitwidth_config()` 解析 `LSTM_config`，与 GRU 使用同名配置入口。
- `calibration_context()` 管理收集、完成校准、锁定及异常恢复。
- `validate_po2()` 预检策略和当前状态；`enable_po2()` 负责本算子的 scale 转换与数值审计。
- `export_quant_params_to_aimet_format()` 和 `load_quant_params_from_aimet_format()`
  负责导出和恢复编码。
- `normalize_quant_lstm_onnx()` 负责节点及参数命名，共享 initializer 安全复制。

GRU 和 LSTM 在 [native_recurrent.py](../../src/aimet_torch/native_recurrent.py) 注册。
模型准备、ConnectedGraph、QuantSim 包装、配置、校准、Po2 转换、阶段参数管理和导出共用注册信息或算子接口。
常规调用由注册模块分发，算子处理 h/c 状态、内部量化点和门顺序。
关闭部分量化点时，[混合前向](../../src/aimet_common/rx_mixed_recurrent.py)也会解析内部编码、处理状态并重排门参数。

GRU 通过 `calibration_context()` 管理校准，通过 `enable_po2()` 转换 scale。`aimet_configure()` 专用于定点执行，PTQ 流程不调用它。原生算子用 `owns_quantization=True` 声明自己负责量化，通用配置会跳过这些模块，避免重复量化。

QuantLSTM 的 `load_quant_config()`、`percentile_value`、量化参数锁和模型复制逻辑都在 `operators/quant-lstm/` 中实现。复制模型时会保留已生成的参数 JSON 和 Po2 转换所需的校准范围，但不会复制 C++ 校准收集器。校准期间禁止复制模型。接口详情见[算子集成文档](../../operators/quant-lstm/docs/aimet_integration.md)。

## 编码与升级

若新旧算子库对编码的解释不同，单独替换 JSON 无法保证结果一致。
升级源码或迁移旧版 LSTM 窄范围编码前，先查 [LSTM 升级说明](../../operators/quant-lstm/docs/installation.md#21-升级已有安装)，
再按[循环算子编码接口](../../operators/quant-lstm/docs/aimet_integration.md#编码与-onnx)核对端口编码、双向参数排列、h/c 状态网格、bias 合并和原生格式差异。

相关实现见 [普通层 bias 对齐](../../src/aimet_torch/utils_rx.py)、
[ONNX bias 对齐](../../src/aimet_onnx/rx_ptq/po2.py)、
[GRU 整数线性计算](../../operators/quant-gru/src/gru_forward_cpu_quant.cc)、
[LSTM 执行参数](../../operators/quant-lstm/src/lstm/lstm_execution_params.cc) 和
[LSTM bias 校准](../../operators/quant-lstm/src/lstm/quant_params.cc)。

## 验证

在源码仓库根目录、匹配的 rx-met Python 环境中运行：

```bash
python3 -m tests release -k dependencies -v
python3 -m tests recurrent examples -v
```

GPU 测试使用真实的 QuantSim、CUDA 算子和 ONNX Runtime。测试检查 FX 是否保留循环层叶节点、通用量化器是否与原生算子隔离，并验证混合精度、单向和双向 PTQ/QAT、h/c 梯度、Percentile、Po2、失败清理、参数锁、阶段恢复和 ONNX 回读。还会在同一模型中校准并导出 GRU 和 LSTM。

共享回归测试还覆盖初始关闭量化、校准后关闭量化、混合启用两种算子以及严格加载时缺少参数的情况，并对比 GRU 非对称 Po2 和直接 Po2 校准的结果。

独立验证 LSTM 的 CPU C++ 包时，按 [CPU-only reference package](../../operators/quant-lstm/docs/installation.md#4-安装-cpu-only-reference-package)
准备 CMake 和 C++ 工具链，再从源码仓库根目录运行下列命令。它在指定目录中编译、测试、安装并运行一个外部消费者：

```bash
bash operators/quant-lstm/tools/run_cpu_only_package_check.sh /tmp/quant-lstm-cpu
```

## 混合前向性能验证

测试混合前向前，需要重新构建 QuantGRU 和 QuantLSTM 的 CUDA 扩展，并在构建时包含 `operators/common`。安装后，在仓库根目录运行 `python3 scripts/internal/benchmark_mixed_recurrent.py --shape 8 32 32`。

脚本在同一块 GPU 上交替测试两种配置，一种开启全部量化点，另一种只关闭 output。它分别测量推理和前反向耗时。可多次传入 `--shape B T H`，其中输入维度等于 H。若指定 `--max-ratio`，脚本会用混合前向的耗时中位数除以全部开启时的耗时中位数。任一形状的比值超过阈值，脚本就会返回非零退出码。

## ONNX Runtime 桥接构建

桥接扩展注册时，请求的是编译所用头文件指定的 ORT API 版本。应用包构建会自动选择当前变体的头文件。单独运行算子 wheel 构建脚本时，可以设置 `RX_MET_ONNXRUNTIME_ROOT`，指向与目标运行时匹配的头文件。目录结构和各算子的设置方法见 [GRU 安装说明](../../operators/quant-gru/README.md#onnx-输入校准)和 [LSTM 安装说明](../../operators/quant-lstm/docs/installation.md#22-onnx-runtime-ptq-bridge)。
