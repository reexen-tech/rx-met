# 维护 GRU 和 LSTM 接口

整模型调用顺序见[循环层接入](../guides/recurrent.md)，单独使用算子见[算子导航](../../operators/README.md)。

## 框架接入点（维护者）

| 模块 | GRU 接入 | LSTM 接入 |
| --- | --- | --- |
| `operators/` | 独立 C++/CUDA 核心、Python binding | `quant-lstm/`，保留自身配置及数值语义 |
| `model_preparer.py` | FX 把 QuantGRU 视为叶节点 | 同样保留 QuantLSTM，不展开原生执行 |
| `utils.py`、`onnx_utils.py` | 现有 GRU 图分析与映射 | 注册 LSTM 为 ConnectedGraph 叶节点及 ONNX LSTM 类型，保留三个输出间的关系 |
| `v2/nn/modules/custom.py` | `QuantizedQuantGRU` 透传包装 | `QuantizedQuantLSTM`，关闭通用输入、输出及权重量化器 |
| `aimet_common/quantsim_config/compute_ops.py` | 跳过 GRU 的通用量化默认值 | 同时跳过 LSTM，防止二次量化 |
| `utils_rx.py` | `GRU_config`、Po2、统计 | 同一入口分发配置/Po2，算子负责处理；保留独立计数 |
| `v2/quantsim/quantsim.py` | 整数 QuantSim 默认启用原生量化，并配置 QuantScheme 和 Percentile | 同样默认启用；TF→MinMax、TF Enhanced→SQNR、Percentile 数值传入原生收集器 |
| `v2/nn.compute_encodings` | 同次前向收集 GRU 与普通层数据 | 同次收集 LSTM 两个方向，跳过已锁定参数，异常时恢复校准标志 |
| `staged_quantization_utils.py` | GRU AIMET encodings 加载 | LSTM 参数保存、加载、筛选、锁定；普通层输入编码也保存，保证阶段恢复完整 |
| `rx_export/export_onnx_json.py` | 标准 GRU 节点、编码回填 | 统一调用原生导出接口；算子负责 h/c、门与双向参数重排 |
| 构建与发布 | GRU wheel、镜像导入及 GPU 冒烟 | LSTM wheel、CUDA 变体版本、镜像导入及 QuantSim 校准/QAT 冒烟 |
| ONNX 直量化 | 标准 GRU 通过原生适配器读取 `GRU_config` 并校准内部量化点 | 标准 LSTM 同样读取 `LSTM_config`，复用原生校准、Po2、编码和恢复接口 |

## 实现归属与统一接入

rx-met 使用 `operators/quant-lstm/` 中的源码构建 LSTM 算子包。
框架适配的专属逻辑集中于其 `pytorch/lstm_aimet.py`，不依赖 AIMET：

- `load_bitwidth_config()` 解析 `LSTM_config`，与 GRU 使用同名配置入口。
- `calibration_context()` 管理收集、完成校准、锁定及异常恢复。
- `validate_po2()` 预检策略和当前状态；`enable_po2()` 负责本算子的 scale 转换与数值审计。
- `export_quant_params_to_aimet_format()` / `load_quant_params_from_aimet_format()`
  负责编码，工具包不解析 h/c 状态、内部算子和门顺序。
- `normalize_quant_lstm_onnx()` 负责节点及参数命名，共享 initializer 安全复制。

`src/aimet_torch/native_recurrent.py` 是 GRU/LSTM 的统一注册位置。模型准备、
ConnectedGraph、QuantSim 包装、配置/Po2、阶段参数、校准和导出调用该注册信息或
公共接口。新增同类算子无需在上述位置分别添加类型分支。

GRU 提供 `calibration_context()`、`enable_po2()` 和 `owns_quantization`，
与现有配置和编码接口协作。其定点执行专用 `aimet_configure()` 不用于 PTQ 生命周期。
原生算子的 `owns_quantization=True` 使通用量化配置跳过这些模块，避免二次量化。

QuantLSTM 的 `load_quant_config()`、`percentile_value`、量化参数锁和安全复制行为
均在 `operators/quant-lstm/` 实现；复制模型保留已生成的参数 JSON 及 Po2 转换所需的校准范围，
不复制 C++ 校准收集器，正在校准时禁止复制。接口详情见
[算子集成文档](../../operators/quant-lstm/docs/aimet_integration.md)。

## 编码与升级

循环层的端口编码、双向参数排列、h/c 状态网格、bias 合并和原生格式区别见
[循环算子编码接口](../../operators/quant-lstm/docs/aimet_integration.md#编码与-onnx)。

只替换 JSON 而继续使用语义不同的旧版
算子库不能保证等价；源码升级及旧版 LSTM 窄范围编码的迁移条件见
[LSTM 升级说明](../../operators/quant-lstm/docs/installation.md#21-升级已有安装)和
[编码兼容性](../../operators/quant-lstm/docs/aimet_integration.md#编码与-onnx)。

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

GPU 测试使用真实的 QuantSim、CUDA 算子和 ONNX Runtime，覆盖 FX 叶节点、通用
量化器隔离、混合精度、单/双向 PTQ/QAT、h/c 梯度、Percentile、Po2、失败清理、
参数锁、阶段恢复和 ONNX 回读，以及 GRU/LSTM 同模型校准与导出。共享回归还覆盖
关闭量化、校准后关闭量化、两种算子混合启用、严格加载缺失参数，以及 GRU 非对称
Po2 与直接 Po2 校准的对照。

独立验证 LSTM 的 CPU C++ 包时，按 [CPU-only reference package](../../operators/quant-lstm/docs/installation.md#4-安装-cpu-only-reference-package)
准备 CMake 和 C++ 工具链，再从源码仓库根目录运行下列命令。它在指定目录中编译、测试、安装并运行一个外部消费者：

```bash
bash operators/quant-lstm/tools/run_cpu_only_package_check.sh /tmp/quant-lstm-cpu
```

## 混合前向性能验证

混合 CUDA 需要重新构建对应的 QuantGRU、QuantLSTM 扩展，构建时包含
`operators/common`。安装后可在仓库根目录运行
`python3 scripts/internal/benchmark_mixed_recurrent.py --shape 8 32 32`，
在同一 GPU 上交替测试全开与仅关闭 output 的推理和前反向耗时。可多次指定
`--shape B T H`，其中输入维度等于 H。指定 `--max-ratio` 时，任一形状的混合耗时
中位数除以全开耗时中位数超过该值会返回非零退出码。

## ONNX Runtime 桥接构建

桥接扩展注册时请求构建头文件的 ORT API。应用包构建会使用当前变体的 ORT 头文件。
直接运行算子 wheel 构建脚本时，可设置 `RX_MET_ONNXRUNTIME_ROOT` 选择与目标运行时
匹配的头文件。目录结构和算子级覆盖项见
[GRU 安装说明](../../operators/quant-gru/README.md#onnx-输入校准)和
[LSTM 安装说明](../../operators/quant-lstm/docs/installation.md#22-onnx-runtime-ptq-bridge)。
