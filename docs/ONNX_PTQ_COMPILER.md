# ONNX PTQ 编译器产物

通过 `aimet_onnx` 可以直接校准已有 ONNX 模型、按需将量化 scale 对齐到 Power-of-2，
并导出供目标编译器配套使用的 clean ONNX 和 `<prefix>.json`。已有模型和预处理数据
可直接按下文量化，标准 KWS 模型也可使用[内置 MFCC 前处理](#复用-kws-onnx)。

Po2 是按目标后端要求选用的可选转换，PTQ 本身不要求 scale 必须为 2 的幂。
标准流程在校准后先对齐普通层 bias，再评估 PTQ；执行 Po2 后重新对齐 bias，再评估。
示例保留独立的 Po2 演示块，可整块注释后继续导出和恢复；`run_onnx_ptq()` 默认执行 Po2，
传入 `enable_po2=False` 使用 affine PTQ。示例日志将 Po2 标为“可选”阶段。
导出和恢复接口支持一般 affine 编码，不强制要求 Po2；Po2 工作流仍验证转换是否满足幂次约束。

## 术语

- **Clean ONNX**：移除 AIMET 仿真量化节点后的部署模型。模型保留原始输入输出
  契约，量化参数由外部 encodings 文件提供。
- **AIMET 原始 encodings**：由 `aimet_onnx` 导出的原生量化参数，用于调试和重载。
- **编译器 encodings**：目标编译器直接读取的节点级量化参数，包含节点输入、输出和
  参数映射。公共格式由 `src/aimet_common/compiler_encodings.py` 实现，各框架适配器
  负责源量化网格及节点映射。
- **数据清单**：ONNX 示例自动准备 KWS 数据时在 `manifest.json` 记录抽样和前处理信息，
  并将验证文件名与标签配对。使用自备数据校准时不要求提供该文件。
- **Po2 scale**：通过 `cover_range` 规则选择并实际写入量化器的 `1/2^n` scale。
- **Bias scale**：标准流程中普通 Conv/ConvTranspose、Gemm 和带 bias 的 MatMul 使用
  `Sb = Sx * Sw`，默认采用 INT32 位宽；bias 对齐不要求 scale 为 Po2。
- **编译器覆盖率**：所有已启用的量化器都映射到编译器 encodings 的节点输入、
  节点输出或参数条目，每个 encoding 键都对应模型图中的对象。

## 运行前提

- Linux x86_64，CPython 3.10（cpu/cu118/cu126）或 3.12（cu130）；
- 按[用户使用指南](User_guide.md#3-加载并启动镜像)准备匹配的 rx-met 应用和 runtime，
  并进入容器。应用自带 AIMET ONNX 原生库，源码构建见[原生运行库说明](AIMET_ONNX_NATIVE.md)。
- `quick_start_onnx_ptq.py` 默认选择 CUDA。CPU runtime 上指定 `--device cpu`。
  若模型包含 GRU/LSTM，另见[原生适配的运行时要求](#gru--lstm-原生适配)。
- 量化命令在可写目录执行。正式制品使用具有代表性的真实数据校准。

库接口 `create_onnx_ptq_sim()` / `run_onnx_ptq()` 的 `providers` 默认是
`("CPUExecutionProvider",)`。直接调用库进行 CUDA PTQ 时须显式传入 CUDA provider；
示例脚本的设备默认值不改变库接口的默认值。

## 量化自己的 ONNX 模型

通用入口接收已经完成前处理的模型输入，模型路径、校准目录和设备通过命令行明确指定。
先把模型和数据挂载到容器内（示例为 `/models` 和 `/datasets`），再在可写工作目录执行：

```bash
python3 /opt/rx-met/examples/quick_start_onnx_ptq.py \
  --model /models/model.onnx \
  --calib-dir /datasets/my_model/calib \
  --device cpu \
  --prefix my_model --output-dir output/my_model
```

CUDA runtime 将 `--device cpu` 改为 `--device cuda`。模型输入的每个维度必须为静态正整数，
每份样本包含一次前向所需的全部输入；如果模型声明了 batch 维度，shape 必须包含它。
模型专属的裁剪、归一化、
音频特征提取等由调用方完成。

单输入模型可每份样本保存一个 NPY，文件名不限；多输入模型推荐每份样本保存一个
NPZ，键必须与 ONNX 输入名完全一致，不得缺失或增加键。多输入 NPY 的配对依赖
加载器的文件名规则，例如输入 `input` / `audio_data` 对应同一前缀的
`00000_input_fp32.npy` / `00000_audio_data_fp32.npy`；任意输入名使用 NPZ 可避免
文件名匹配歧义。单文件样本按文件名排序，配对 NPY 按样本前缀排序；目录存在 NPZ 时只加载 NPZ。

加载器检查 shape 和有限数值，并按模型声明的 dtype 转换：只接受 NumPy
`same_kind` 转换，整数输入还检查取值范围。准备数据时应直接使用模型要求的 dtype，
避免转换导致精度变化或溢出；字符串、对象和非有限值不能作为校准输入。

需要自定义配置时，传入 `--config-file /workspace/config/base.json` 和
`--quant-config /workspace/config/bitwidth.json`。两份配置的职责与规则见
[量化配置参考](Quant_config.md)，默认配置见后文的配置说明。

脚本默认查找校准目录旁的 `val/`，可用 `--validation-dir /datasets/my_model/val`
指定其他目录。显式指定的目录必须存在且有效；默认目录不存在时，
脚本复用校准样本比较输出。验证目录使用与校准相同的文件格式。对分类模型，若在验证目录的
上一级提供 `manifest.json`，用 `val_files`（文件名）与 `val_labels`（每个文件中的样本标签，按
文件顺序排列）提供标签，脚本会用 `output[0]` 计算 Top-1；该输出必须为 `[batch, classes]`，
不会自动查找后续输出。未提供标签时只做数值比较。
清单按文件名配对，每个文件对应一个标签，因此此方式适用于 batch-1 的单输入 NPY
或每份样本一个 NPZ；配对的多输入 NPY 不适用这套标签清单。
正式精度评估应使用与校准数据分离的验证集及适合模型的任务指标。

命令完成后使用终端返回的 ONNX、JSON 和 metadata 路径，按[输出](#输出)核对制品。

## 复用 KWS ONNX

省略 `--model` 时，ONNX 示例从当前工作目录的 `output/quick_start_kws/gru/` 查找
`*/exports/att_mh_rnn_kws.onnx`，也支持关闭时间戳后的 `exports/att_mh_rnn_kws.onnx`。
候选模型所属运行的 `run.json` 须记录 `status=success`，按 `started_at` 选择最近运行，
时间相同时按模型文件修改时间选择。`--rnn-type lstm` 改为查找 `lstm/`。
找不到成功导出时，错误信息会提示用 `--model` 指定模型；显式传入该参数时直接使用所给路径。

ONNX 示例从 Speech Commands v0.02 抽样并提取 MFCC，数据集和前处理实现来自
`examples/common/kws_data.py`。无参数运行的工作目录、数据集准备和命令见
[ONNX PTQ 示例](../examples/README.md#onnx-ptq量化已有模型)。

数据默认读取 `/datasets/speech_commands_v0.02`，可用 `--data-dir` 覆盖。
自动准备分别从训练、验证划分固定抽取每类 20 个未增强样本，
使用标准 KWS 的固定浮点前端生成 `[1,49,20]` MFCC；`--samples-per-class` 可调整抽样数量。

未提供 `--calib-dir` 时使用这条 KWS 数据路径，
模型须满足标准输入 `input`、float32、
`[1,49,20]`。其他模型或采用自定义前端的 KWS 模型，按上文显式传入已经处理好的
`--calib-dir`，该路径不读取 Speech Commands，也不提取 MFCC。

输入名从 ONNX 图自动读取。多输入文件格式与命名规则见上文的输入要求。
示例与 `run_onnx_ptq` 的数据加载器要求模型输入具有静态的正整数维度；动态或缺失的
输入维度会在校准前报错。导出时可保留中间张量的符号维度。
默认输出根目录为当前运行目录下的 `output/quick_start_onnx_ptq/`，可用
`--output-dir` 覆盖。每次量化在该根目录下创建北京时间运行目录，
格式为 `YYYYMMDD_HHMMSS_ffffff`，例如 `20261027_105308_820401`。
产物写入其中的 `exports/`，日志和运行信息写入 `run.log`、`run.json`。
自动生成的校准与验证 MFCC 分别写入 `mfcc_feeds/calib/` 和 `mfcc_feeds/val/`，标签记录在 `mfcc_feeds/manifest.json`。

命令退出码为 0，日志输出“量化流程完成”及 metadata 路径，并生成下述配套文件，
即表示标准示例完成。`<prefix>.meta.json` 的 `evaluation` 记录各阶段的评估结果，
其中 `reloaded` 是重新加载后的结果；有分类标签时包含任务精度。
执行 Po2 后另记录 `all_power_of_2` 等转换结果。

## 输出

将同次导出的 `<prefix>.onnx` 与 `<prefix>.json` 一起交给目标编译器。调用代码应使用
导出接口返回的路径；目录中的 `.encodings` 和 `.aimet.encodings` 是 AIMET 原始编码。

示例的 `exports/` 包含：

- `<prefix>.onnx`：移除 AIMET `QcQuantizeOp` 后的 clean ONNX，保存中间张量的 shape 和 dtype；
- `<prefix>.json`：编译器的节点输入、输出和参数编码；
- `<prefix>.aimet.encodings`：用于重载的 AIMET 原始编码；
- `<prefix>.encodings`：底层 QuantSim 导出保留的 AIMET 原始编码；
- `<prefix>.meta.json`：输入 shape、校准数量、所选转换及各阶段的评估结果。

示例 metadata 记录实际执行的量化阶段及重新加载后的评估，不要求存在 Po2 阶段。

导出时自动补全 `graph.value_info`。中间张量可以保留符号维度，标量使用零维 shape；
无法推导 dtype、rank 或维度时会报错。重载检查使用磁盘中已有的标注。

ONNX 的 `aimet_onnx.rx_ptq.export_onnx_json()` 返回 `onnx`、`encodings`、`aimet_encodings`
路径及 `coverage`、`onnx_shapes` 报告；原入口 `export_onnx_compiler_artifacts()` 保留原参数与返回值。
将该返回字典、一份模型输入和相同量化配置传给 `load_onnx_ptq_artifacts()`，可得到
已加载编码、可直接推理的 QuantSim，无需再次校准。加载接口自动检查模型与编码的
完整性、图映射和量化网格一致性，调用方不需要读取内部规范化报告。

`run_onnx_ptq()` 则返回这三条路径和 `metadata` 路径，覆盖率与 shape 报告写入 metadata。
需要逐样本结果时，可传入 `on_evaluation(stage, batches)`。每个已执行的 `fp32`、`ptq`、
`po2` 阶段评估完成后调用一次，`batches` 按输入顺序保存每次前向的结果，每个结果列表按
ONNX 输出顺序包含 NumPy 数组。回调应只读使用这些数组，自行决定是否归档；回调抛出的异常
会传给调用方。CPU/CUDA 验证工具通过该接口保存自己的阶段输出，使用方式见
[制品对照说明](../scripts/README.md#cpu-与-gpu-制品对照)。
库函数未指定 `validation_dir` 时使用校准数据评估；它不会自动查找同级 `val/`。
`run_onnx_ptq(..., enable_po2=False)` 保留校准后的 bias 对齐，导出一般 affine 编码并正常恢复。
兼容参数 `align_bias_scale` 保留，但标准端到端流程要求它为 `True`；传入 `False` 会在读取
模型前抛出 `ValueError`。底层导出与恢复接口继续支持合法的 affine 网格。
PyTorch 同名导出入口及其元组返回值见[导出与重载](Export_and_reload.md)。

需要数值回归时，可使用 `verify_onnx_ptq_artifacts()` 比较重载输出与给定参考，或使用
[独立制品对照工具](../scripts/README.md#cpu-与-gpu-制品对照)。这些检查由测试与验证流程
承担；使用示例演示导出、加载和任务精度评估。

## 全连接量化边界

对于标准 ONNX `Gemm`，`create_onnx_ptq_sim()` 在创建量化器前将非单位系数折入
独占的 FP32 常量参数：`B′ = alpha × B`、`C′ = beta × C`，再将对应系数设为 1。
`alpha` 只折入右侧权重 B；转置属性和参数名保留。参数可来自 initializer 或标准
`Constant`。处理这类 Gemm 时，其 FP32 `Constant` 权重和偏置会转换为同名
initializer，包括系数保持为 1 的一侧。没有 C 输入时，`beta` 直接规范为 1。
原始输入文件及调用方提供的模型不变。

后续权重校准、激活校准、bias 对齐和可选 Po2 转换均使用规范图，导出也保存该图
及其编码，避免编译时再对使用旧网格的参数折叠系数。需要缩放的参数若为动态输入、
可被模型输入覆盖、非 FP32、含非有限值，或缩放后发生 FP32 溢出，会明确报错。
零、负系数可用于符合上述条件的独占参数；其他位宽、参数形状和 bias 网格约束
继续按现有量化配置与校验执行。

非单位系数涉及共享常量参数时暂不自动处理：矩阵输入的 `alpha != 1` 或偏置的
`beta != 1` 若涉及多个使用端口，会报错并列出参数名、系数及使用位置；参数同时
作为图输出也计入共享用途。该检查覆盖 initializer 和标准 `Constant` 的直接使用，
包括零、负系数和多个消费者使用相同非单位系数的情况，不自动复制共享参数。
单位系数的参数共享继续遵循原有位宽、通道轴和 bias 网格一致性检查。

编译器编码导出和 `load_onnx_ptq_artifacts()` 拒绝仍保留非单位 Gemm 系数的图；
`verify_onnx_ptq_artifacts()` 复用同一加载检查。
已有这类 ONNX 与编码时，应从原始浮点模型重新创建 QuantSim 并校准；不能在导出或
恢复时才折叠参数，也不能把旧编码套到规范图。

`create_onnx_ptq_sim()` 在建立量化器前将可证明等价的 `MatMul -> Add(bias)`
规范为完整全连接，只在 `xW+b` 后量化输出，与 PyTorch 标准 `nn.Linear` 一致。
二维输入生成 `Gemm`；高维静态输入生成 `Reshape -> Gemm -> Reshape`，两侧
Reshape 共享原来的输入和最终输出网格，不增加独立舍入。该规则不依赖 Po2；
两个输出的 Po2 scale 相同不能替代正确的单次输出量化。

首版处理标准 ONNX 域的 FP32、静态正维度输入、二维 initializer 权重 `[K,N]`
和一维 initializer bias `[N]`。MatMul 中间结果必须只有该 Add 一个消费者，且不能
作为模型输出。动态矩阵、未知维度、非通道 bias、旁路或特殊算子语义不自动融合；
若残留结构无法满足目标编译器的全连接约定，导出明确报错。

原始输入文件和模型输入输出契约保留，最终 Clean ONNX 的内部结构会改变。
Gemm 保留原 MatMul 节点名，原 Add 别名、形状与规范化映射保存于 ONNX metadata，
用于配置匹配和重载。识别后的组按 `QuantizedLinear` 应用配置，输出位宽作用于
最终量化器。按原 MatMul 名称或通配符配置时，`input_bitwidths[1]` 和
`input_signeds[1]` 映射到权重；标量 `input_bitwidth`、`input_signed` 和
`input_symmetric` 也覆盖原来的两个操作数。显式 `weight_*` 规则仍优先，
`QuantizedLinear` 类型规则继续区分激活和权重。会丢失的内部端口配置、冲突配置
和共享 bias 的不兼容累加器网格在修改前拒绝。显式关闭 bias 量化的配置继续保留。

创建 QuantSim 时先用 `dummy_input` 检查原始图与规范图的 FP32 输出；
`run_onnx_ptq()` 的内部验证还使用全部校准和验证输入检查，要求输出有限且满足
`atol=1e-6, rtol=1e-5`。该容差允许系数折叠改变浮点运算顺序产生的舍入差异；超限
失败，不自动放宽，也不用于放宽量化结果。该封装流程还要求规范图与导出 Clean ONNX
输出精确相同，并严格检查量化编码及重载输出。`run_onnx_ptq()` metadata 的
`linear_normalization` 记录映射、`gemm_coefficients` 系数折叠记录和浮点误差，
`clean_onnx_vs_fp32` 保留对原始图的真实比较，
`clean_onnx_vs_normalized_fp32` 记录导出精确检查。测试或独立验证工具可调用
`verify_onnx_normalization()` 复用浮点等价检查，获得规范图输出和比较报告。

模型结构变化后需重新生成配套 ONNX 和 JSON，不能把旧编码单独套到新模型。

## 共享输入与复合算子

原生 GRU/LSTM 的输入网格由算子维护。输入同时进入普通分支时，普通消费者使用
端口局部量化，避免一个分支的输入位宽或 scale 改变循环层接收到的数据。
Reshape/Transpose 等只移动数据的路径遵守同一规则；真正的上游计算输出量化仍
保留。原始输入同时作为模型输出时，输出量化与其他分支的输入网格分开。

完整标准 FP32 GELU 的 erf/tanh 展开式中，`sqrt(2)`、`0.044715` 等数学字面量
不建立额外 QDQ，匹配 Torch 的 Python 标量行为。识别要求完整拓扑和精确常量，
不按常量名字或标量形状一概关闭量化；普通 initializer 和 Tensor 常量仍按原规则
量化。ONNX 没有训练来源信息，同图同值的冻结可训练系数不能与数学字面量区分。

字面量被普通计算共享时，数学端口读取原值，数据端口保留自身量化。旧编译器的
全局参数网格不能表示两个用途需要不同常量值：若数据量化改变该字面量，编译器
JSON 导出会明确拒绝；若值本就在该网格上，可正常导出、重载。

对于常量统计量、eval 模式且没有中间旁路的普通 Conv1d/2d/3d→BatchNorm，
基础量化规则关闭 Conv 输出、BN 输入和 BN 参数量化，将输出网格放在 BN 之后。
Conv 权重和 bias 仍先量化，再执行浮点 BN；不通过预折叠原始浮点权重改变模拟
语义。与该融合边界冲突的显式内部端口配置在修改量化器前拒绝。

当前编译器前端可能把未折叠 BN 融进原始浮点 Conv 权重，不能保留上述源参数
量化域。因此，含已量化源参数的未折叠 Conv→BN 组暂不导出编译器 JSON，错误
信息会要求先在浮点模型中折叠 BN、再重新创建 QuantSim 和校准；全浮点组和
已经折叠的单 Conv 保持正常。不要把模拟器重载一致等同于下游编译器已支持该域。

以上规则改变量化边界，涉及的旧编码需从浮点模型重新校准，不应直接复用。

## 编码格式与验收

编译器 encodings 使用 `schema_version=4`，普通算子和原生 GRU/LSTM 均采用标准零点：
`real = scale * (q - zero_point)`，即实数 0 对应的整数码为 `zero_point`。
公共网格由 `aimet_common.quantization_grid.IntegerGrid` 表示，显式记录 dtype、
实际 qmin/qmax、scale 与标准零点，不按对称性选择整数符号。
Torch 原生量化器内部 offset 转为 `-offset`；原始 AIMET 文件和 ONNX 的
`TfEncoding.offset` 属于无符号索引域，转为 `qmin - offset`。
例如对称 INT8 的原始文件 `offset=-128` 与 `qmin=-128`
得到 `zero_point=0`，INT32 bias 同理。原生 GRU/LSTM 已使用标准零点，保持原值。
非对称量化保留实际零点，不能统一置零；无符号编码使用 `UINT8` 等明确 dtype。
当前编译器只支持对称量化，输入编译器的配置应保持对称；此修正不扩大编译器的量化支持范围。

旧文件（缺少 schema_version 或版本为 1/2/3）的普通算子使用加性零点，原生循环算子
已采用减性零点。公共规范化及 Torch 编码重载按版本迁移普通记录，重复处理 schema 4
不会再次取反。Torch 新的原始 legacy 记录通过 `offset_domain=unsigned_index`、
`signed` 和 qmin/qmax 标注索引域；旧 RX 目标域 offset 仍由兼容路径读取。
原始 Torch 编码重载使用保存的 scale/offset 精确恢复网格；无域标记的旧记录依据
保存的 scale、offset 与真实边界验证唯一解释，不一致或存在不同有效解释时拒绝。
ONNX 原始文件保存 `signed`，严格重载检查其与量化器配置一致；旧文件没有该字段时
保留本次显式配置的整数符号。编译器文件沿用 schema 4，只保留标准 zero_point；
非完整整数范围另保存 qmin/qmax，避免重载时扩大截断范围。
参数编码的通道字段统一为数组，单通道也保留数组结构。
普通算子和原生 GRU/LSTM 的整数记录均包含 `enc_type` 与 `n`，n 的形状与 scale 一致。
Po2 scale 满足 `scale = 2^(-n)`；非 Po2 scale 的 n 是舍入指数，实际网格以 scale 为准。
顶层 `input/output` 使用端口编号字典，如 `{"0": {...}}`。原生 GRU/LSTM 的
`internal_ops` 和 `internal_ops_reverse` 仍采用 `算子名 -> output -> [encoding]`，
其网格及字段由算子库生成，不由通用层重写。循环层加载接口兼容旧端口列表及缺少 n 的文件。

新产物验收直接读取保存的 schema v4 JSON，拒绝缺失字段、重复键、非法端口和
不符合整数网格公式的端点，不先迁移或补写。导出端使用公共
`finalize_compiler_encodings` 按 `IntegerGrid` 的 double 精度计算 real_min/max；
该函数不用于磁盘文件验收。旧文件加载仍使用兼容规范化接口。

在已配置 Python 依赖的源码仓库根目录运行：

```bash
python3 scripts/verify_compiler_artifacts.py \
  --onnx /path/to/model.onnx \
  --encodings /path/to/model.json
```

独立验收脚本默认要求 Po2 和完整计算输入覆盖，与示例演示转换后的产物对应。
验证一般 affine 产物时追加 `--allow-affine`。
有意只验证已声明编码时使用 `--allow-partial`，其结果不表示完整量化覆盖。
独立脚本没有 live 模型来源信息，遇到无法从最终图证明端口的虚拟容器会明确拒绝。
它验证文件契约和图映射，不代替下游编译器执行验证。

普通参数的逐通道数量按 Conv、ConvTranspose、Gemm、MatMul 的已知通道轴或一维
参数长度验证；无法确定轴及尚未支持的普通分块/逐门声明会明确拒绝，不通过维度猜测放行。
原生循环参数采用自身的方向和 gate 打包规则单独验证。

双向 GRU/LSTM 的 `output[0]` 是 forward 兼容摘要，完整方向网格保存在各自的内部记录。
两个方向不同的网格可随未重新量化的保形路径保留，不能把摘要传播为整张张量的标量网格。
独立的输出 QDQ 或普通计算输入 QDQ 会建立新的消费端网格；严格图验收会拒绝错误的标量声明。

`onnx_shapes` 报告记录张量数、中间张量数及符号维度数。

## 默认配置与校准行为

ONNX 示例与 `run_onnx_ptq()` 默认使用以下两份配置，与 KWS 示例共用源文件：

- [基础量化配置](../examples/config/mrnn_quantsim_config_custom_mixed_precision_v2.json)。
- [混合精度配置](../examples/config/quick_start_full_quant.json)。模型含标准 GRU/LSTM 时，`GRU_config` / `LSTM_config` 由对应原生算子处理；已知但图中不存在的类型配置会忽略。

调用 `create_onnx_ptq_sim()` 时由调用方传入 `config_file`。该接口创建仿真模型，
应用混合精度、校准、bias 对齐以及按需进行的 Po2 转换是后续步骤。基础配置也可选用
[`onnx_ptq_compiler_w8a8.json`](../src/aimet_common/quantsim_config/onnx_ptq_compiler_w8a8.json)。

示例的默认规则：

- 在 `compute_encodings` 前设置 `percentile=99.99`。Torch 和 ONNX 共用 `aimet_common.percentile` 的 2048 桶动态直方图、样本计数和百分位取点；后续批次超出范围时扩容并合并历史统计。设为 100 时保留完整观测范围。
- 激活和权重使用对称量化。校准后调用 `align_onnx_bias_scale()`，将已启用的普通层 bias 按 `Sb = Sx * Sw` 对齐，标准示例使用 INT32，然后评估 PTQ。Percentile 的 bias 统计不决定最终乘积 scale；旧统计路径暂时关闭的 bias 也在该步骤恢复对齐，显式禁用的 bias 保持禁用。
- 默认整数类型固定为 INT；可通过 JSON2 `*_signed=false` 选择 UINT。整数符号与 `*_symmetric` 独立，UINT 对称模式将负值截为零，不自动退回 INT。
- 启用 Power-of-2 时，使用与 `src/aimet_torch/power_of_2_quantization.py` 相同的 `cover_range`（容差 2%）。
- 标准流程调用 `apply_power_of_2_workflow(..., align_bias_scale=False)`，再独立调用 `align_onnx_bias_scale()`，按转换后的输入和权重 scale 更新 bias 后评估。底层 Po2 接口仍兼容原来的 `align_bias_scale=True` 合并调用方式。
- 权重默认 per-channel；Gemm 保持 per-channel；无 Conv+Relu supergroup

JSON2 的显式激活位宽设置同时要求该有效量化点启用，与 Torch 的行为一致。
因此基础配置或 supergroup 关闭输出后，显式 `output_bitwidth` 可以恢复普通算子
输出量化；`input_bitwidth` / 非空的 `input_bitwidths` 对有效激活输入同理。
默认回退、`null`、仅修改对称性或符号不会创建或恢复量化点，已显式禁用的参数
量化也不因设置参数位宽自动恢复。数学字面量、原生层所有权、Linear 生成视图和
Conv→BN 的内部边界保护继续生效，不会被普通配置重新打开。

显式 `disable_quantization=true`（包括未匹配层的默认禁用）优先于模型 I/O 的
默认量化规则；后续调用 `force_model_io_quantizers()` 不会静默重新启用这些点。
共享图输入的普通计算分支使用独立输入网格，关闭一个分支不会关闭另一个分支。
同一真实共享量化器收到不可同时满足的设置，仍在应用任何修改前拒绝。

原始 `.aimet.encodings` / `.encodings` 在需要时附加可选的
`rx_quantization_overrides`，记录版本 1 的禁用量化器名字和 generic 排除层；
编译器 JSON 仍使用已有的 `excluded_layers`，schema 版本保持 4。
重载先校验覆盖状态与实际编码、共享量化器及节点归属是否一致，再加载网格并
恢复最终启停状态。未知名字、禁用却仍有编码、共享别名相互矛盾均在加载前拒绝。
没有该字段的旧文件继续按原有编码加载规则处理；已被实际加载启用的点不会
遗留旧的禁用或排除声明。

InstanceNorm 类型设置根据该 ONNX 节点实际输入的空间维数选择 1d/2d/3d。
不能只看外部模型输入：无 batch 的 Torch 输入导出后可能先插入 Unsqueeze。
节点 rank 无法确定且多个别名配置不等价时，明确报错，不猜测精度。

上述普通 bias 的乘积 scale 对齐不覆盖原生 GRU/LSTM。循环层内部 bias 当前按
独立配置的 bias 网格量化并重缩放到累加器域，不能将其默认视为 INT32 乘积 scale
编码。两种方案的差异和待确认的部署约束见
[Bias 编码差异](QuantLSTM_integration.md#bias-编码差异)。

ONNX 适配器仅在校准期间使用临时 session 采集中间张量，并将公共模块计算出的网格
写回原生量化器。公共模块使用 Torch 张量运算，统计与范围计算跟随 CPU/CUDA provider，
避免跨设备标量运算的末位差异。观测值经主机缓冲区传输，增加校准阶段的传输和内存开销，
每批处理后释放观测值，不保存全部样本。
推理和导出仍使用原 session 与原图。支持 `session.run` 的迭代器、回调和校准上下文入口；
校准期间暂不支持 IO binding、OrtValue 或异步执行。原生 GRU/LSTM 内部分别调用
QuantGRU/QuantLSTM 自身的校准接口。

原生 CPU/CUDA QDQ 共用居中整数网格计算，nearest 使用 ties-to-even。
INT32 不经过 float32 的 `2^31` 平移，避免小整数码丢失。该行为由原生库实现，
从旧版源码安装升级时须同步重建原生库；匹配的应用包已经包含原生库。
原生 QDQ 与 Torch 显式量化共用除法约定：先将 `value / scale` 舍入到计算精度，再取最近偶数码。
旧版先对 `1 / scale` 舍入再乘，非 Po2 网格的半格附近可能相差一个码。两版的
scale、offset/zero_point 和保存格式相同。最小范围保护在公共 Percentile 模块按目标整数域应用一次。
CUDA provider 默认设置 `use_tf32=0`，使校准、评价和恢复使用完整 FP32 矩阵计算；
显式传入的 provider 选项保持优先。

输入经过 Transpose/Reshape 等数据搬运算子时，JSON2 输入设置作用于上游有效量化网格。
MatMul 及其规范化 Linear 的输入在已有上游计算输出之后使用独立网格，因此可保持
上游输出 INT16，同时将目标 MatMul 的两个输入设为 INT8；共享模型输入的分支也使用
各自的输入网格。按目标节点名设置 `"input_bitwidths": [8, 8]` 即指定左右两个
操作数，`[8, null]` 只覆盖左侧。未匹配的全局默认位宽和未选中的类型规则不会覆盖
该名称规则；缺省或 `null` 的输入保留当前位宽。这些端口网格只加入仿真图，导出及
恢复按原节点输入端口保存编码。
`QuantizedMatMul` 的 `input_bitwidth` / `input_bitwidths` 包括常量矩阵，默认使用逐张量
输入网格；常量仍存入 `param_encodings`。显式 `weight_*` 字段保留参数配置的优先级；
只使用 `QuantizedLinear` 映射 MatMul 时，权重仍与激活输入分开配置。共享网格收到
不兼容的显式请求时，在修改量化器前报错。

网格传播只覆盖浮点数据输入及浮点输出。Gather 的 indices、Reshape 的 shape、
TopK/MaxPool 的索引输出、Dropout mask 和 Pad 控制参数不继承数据网格；模型的整数、
布尔输入输出也不会被强制添加量化器。导出检查量化器对应张量和端口的真实 dtype，
发现非浮点编码时报错；恢复验证会拒绝被追加到索引端口的 sidecar 编码。

常量 MatMul 输入在统计校准期间透传，普通权重仍执行参数 QDQ；同一共享量化器不能
同时承担这两种校准角色。

Torch 的 FX 参数与普通参数复用同一套量化器创建规则。选择 Percentile 时，展开 BN
和自定义模块的 weight/bias 同样按所设百分位校准。ONNX PTQ 按本次调用指定的方案
校准，不通过 ONNX metadata 强制覆盖参数策略。

## AdaRound：可选 PTQ 优化

AdaRound 使用无标签校准样本优化权重的向上或向下取整选择，使量化层输出接近
浮点层输出。Torch 和 ONNX 都提供独立接口；当前两个 quick-start 示例及
`run_onnx_ptq()` 不调用 AdaRound，也没有启用它的命令行开关。自定义流程接入时，
需按以下接口和条件处理。

| 模型路径 | 接口与输入 | 结果 |
| --- | --- | --- |
| Torch | `aimet_torch.adaround.Adaround.apply_adaround(...)`；接收 `nn.Module`、`dummy_input`、包含校准 DataLoader 的 `AdaroundParameters` 及输出路径等参数 | 返回更新权重后的模型，另存权重量化编码，供后续 QuantSim 加载 |
| ONNX | `aimet_onnx.apply_adaround(sim, inputs, ...)`；接收 ONNX QuantSim 和 `{输入名: NumPy 数组}` 样本集合 | 原地更新 sim 中的权重并冻结对应编码，重建推理 session |

只有 ONNX 模型时也可使用 ONNX 接口；内部优化使用 PyTorch，不要求提供原始
Torch 模型。Torch 版本支持 `Conv2d`、`ConvTranspose2d`、`Linear`；ONNX 版本
支持带常量权重的二维 `Conv` / `ConvTranspose`、`Gemm` 和 `MatMul`。两者均不
优化原生 GRU/LSTM 内部权重，因此 KWS 中的循环层误差不能由该模块直接解决。

接入时须保持权重、量化网格和导出产物一致：

- **按最终权重网格优化。** 位宽、通道粒度、scale 和 offset 要与部署配置一致。
  Torch 接口的 `default_param_bw` 默认为 4，使用当前 W8 或混合位宽配置时须显式
  对齐。需要 Po2 时，应在最终 Po2 权重网格上做 AdaRound；优化后再改变权重
  scale，原有取整选择可能失效。Torch 顶层接口自行创建 QuantSim 并计算权重编码，
  不能假定它会自动沿用外部 sim 的 Po2 网格。
- **保存更新后的权重。** 后续激活校准、bias 对齐和评估应使用优化后的模型，并
  保留对应权重编码。当前 RX ONNX 导出从创建 sim 时保存的模型副本生成 clean
  ONNX，不会自动同步 AdaRound 修改的权重；自定义接入需先适配权重回写与导出，
  再用同一输入核对导出、重载后的量化输出，不能直接沿用当前导出步骤。
- **单独验证精度收益。** 可先在普通卷积、全连接权重量化误差明显的 PTQ-only
  模型上做对照。当前 ONNX 接口默认每层优化 10,000 次；Torch 默认在最低参数量化位宽
  不低于 8 时为 10,000 次，低于 8 时为 15,000 次，会增加离线处理时间。
  使用相同校准集、独立验证集和最终部署网格比较任务精度与耗时。
  KWS 完整流程中的 QAT 会继续更新权重，AdaRound 作为初始化是否有益也需实测，
  不保证两者叠加后精度更高。

## GRU / LSTM 原生适配

`create_onnx_ptq_sim` 自动识别标准 GRU 和 LSTM，分别调用 `quant_gru` / `quant_lstm`
算子包中的 ONNX 适配器，同一模型可同时包含两种循环层。门内统计、量化前向、Po2、
编码打包和恢复均由对应的原生算子负责；普通层继续使用 ONNX QuantSim。
循环层后的普通计算层保留自己的输入网格，用于混合精度和 bias 对齐。
这些输入在 Gather/Reshape 等操作之后采样，不在整个循环层输出上追加通用 QDQ；
普通计算分支后的 Concat 单独共享输入网格，保留各分支的输出网格。
运行时输入别名仅用于仿真和原始编码重载，编译器编码映射回原节点输入端口，clean ONNX 不增加节点。

GRU 运行时需要包含 `quant_gru_onnx` 和 `quant_gru_onnx_runtime` 的 QuantGRU wheel；
LSTM 需要包含 `quant_lstm_onnx` 和 `quant_lstm_onnx_runtime` 的 QuantLSTM wheel。
含这些循环层的模型还要求设备与算子 wheel 匹配：CPU PTQ 使用 CPU wheel，CUDA PTQ
使用 CUDA wheel；CUDA binding 不提供 CPU 回退。仅切换 `--device` 或 provider
不能替代安装匹配的算子。
桥接扩展还需使用运行时支持的 ORT API；当前 cu118 默认 LSTM 构建的头文件不匹配，
需按 [LSTM 安装说明](../operators/quant-lstm/docs/installation.md#22-onnx-runtime-ptq-bridge)
显式选择匹配头文件并重建。
桥接节点仅存在于仿真图；导出仍保存原标准 ONNX GRU/LSTM、权重及张量名称，并合并
`is_GRU` / `is_LSTM`、双向 `internal_ops` 和原生参数编码。原始 AIMET encodings 附加
`native_recurrent_encodings`，恢复时缺少门内信息、参数或方向信息会报错。

两种适配器均支持 CPU/CUDA float32、常量权重、单向前向或双向、layout 0/1，
以及可选初始状态。GRU 要求常量 W/R/B、`linear_before_reset=1` 和默认 Sigmoid/Tanh，
不支持无 bias。LSTM 要求常量 W/R、可选常量 B 和默认 Sigmoid/Tanh/Tanh，支持无 bias，
`initial_h` / `initial_c` 可以独立省略，cell state 使用自己的量化网格。
变长 `sequence_lens`、自定义激活及其参数、clip、反向单向、可覆盖或共享的权重均不支持；
LSTM 还不支持 peephole 和耦合输入遗忘门（`input_forget=1`）。这些情况在校准前报错。
桥接使用主机缓冲区与对应设备的原生算子交换数据，CUDA 路径会产生额外设备拷贝。

## 限制

- 该流程适用于 PTQ；QAT 使用 PyTorch 流程。
- 校准数据必须与模型输入名称、shape 和 dtype 一致。
- 编译器 encodings 是 rx-met 的部署格式，必须与同次导出的 Clean ONNX 配套使用。
- CPU 支持普通 ONNX 算子和原生 GRU/LSTM 的 PTQ；CPU 算子不提供训练或 QAT。
