# 量化已有 ONNX 模型

已有 ONNX 模型和预处理好的样本，就可以用 `aimet_onnx` 校准模型。导出后，将 clean ONNX 和同次生成的 `<prefix>.json` 一起交给编译器。若目标后端要求 scale 为 2 的幂，可以启用 Power-of-2 转换。标准 KWS 模型还可以使用[内置 MFCC 前处理](#复用-kws-onnx)。

PTQ 本身不要求 scale 为 2 的幂。工具先校准所有已启用的量化器，再按 `defaults.power_of_2.enabled` 决定是否将整数网格转换为 Po2。最后，工具根据 `defaults.bias_alignment.enabled` 决定是否用最终的输入和权重 scale 对齐普通层 bias。

如果后端接受一般的 affine 编码，可以给 `compute_encodings` 或 `run_onnx_ptq` 传入 `enable_po2=False`，跳过整网转换。导出和恢复都支持这种编码。启用 Po2 时，工具仍会检查转换后的 scale 是否满足幂次要求。

## 术语

- **Clean ONNX**：移除 AIMET 仿真量化节点后的部署模型。模型保留原始输入输出
  契约，量化参数由同次导出的编译器 JSON 提供。
- **编译器 encodings**：目标编译器直接读取的节点级量化参数，包含节点输入、输出和
  参数映射。公共格式由 `src/aimet_common/compiler_encodings.py` 实现，各框架适配器
  负责源量化网格及节点映射。
- **数据清单**：ONNX 示例自动准备 KWS 数据时在 `manifest.json` 记录抽样和前处理信息，
  并将验证文件名与标签配对。使用自备数据校准时不要求提供该文件。
- **Po2 scale**：通过 `cover_range` 规则选择并实际写入量化器的 `1/2^n` scale。
- **Bias scale**：普通 Conv/ConvTranspose、Gemm 和带 bias 的 MatMul 执行累加器对齐时使用
  `Sb = Sx * Sw`，默认采用 INT32 位宽，支持 affine 和 Po2 scale。
- **编译器覆盖率**：所有已启用的量化器都映射到编译器 encodings 的节点输入、
  节点输出或参数条目，每个 encoding 键都对应模型图中的对象。

## 运行前提

- Linux x86_64，CPython 3.10（cpu/cu118/cu126）或 3.12（cu130）；
- 按[用户使用指南](../getting-started.md#加载并启动镜像)准备匹配的 rx-met 应用和 runtime，
  并进入容器。应用自带 AIMET ONNX 原生库。
- `quick_start_onnx_ptq.py` 默认选择 CUDA。CPU runtime 上指定 `--device cpu`。
  若模型包含 GRU/LSTM，另见[原生适配的运行时要求](#gru--lstm-原生适配)。
- 量化命令在可写目录执行。正式制品使用具有代表性的真实数据校准。

**脚本默认用 CUDA，库函数默认用 CPU。** `create_onnx_ptq_sim()` 和 `run_onnx_ptq()` 的 `providers` 默认为 `("CPUExecutionProvider",)`。直接调用这两个函数做 CUDA PTQ 时，请显式传入 CUDA provider。

## 量化自己的 ONNX 模型

先在容器里挂载模型和已经预处理好的样本。下例将模型挂载到 `/models`，数据挂载到 `/datasets`。在可写工作目录中运行以下命令，指定模型路径、校准目录和设备。

```bash
python3 /opt/rx-met/examples/quick_start_onnx_ptq.py \
  --model /models/model.onnx \
  --calib-dir /datasets/my_model/calib \
  --device cpu \
  --prefix my_model --output-dir output/my_model
```

使用 CUDA 版时，将 `--device cpu` 换成 `--device cuda`。请先按模型要求完成裁剪、归一化或音频特征提取等前处理。每份样本都要包含一次前向计算所需的全部输入。模型输入的各维度必须是固定的正整数。如果模型声明了 batch 维，样本形状也必须包含这一维。

单输入模型可以把每份样本保存为一个 NPY 文件，文件名不限。多输入模型建议每份样本保存为一个 NPZ 文件。文件中的键必须与 ONNX 输入名一一对应，不能多也不能少。

如果用多个 NPY 文件保存一份样本，加载器要靠文件名配对。例如，输入 `input` 和 `audio_data` 对应的文件可以命名为 `00000_input_fp32.npy` 和 `00000_audio_data_fp32.npy`。两个文件共用前缀 `00000`。输入名容易引起歧义时请用 NPZ。

单文件样本按文件名排序，配对的 NPY 按样本前缀排序。**目录里只要有 NPZ 文件，加载器就只读取 NPZ。**

请直接按模型声明的 dtype 准备数据，以免转换时损失精度或溢出。加载器会核对样本形状，检查数值是否有限。需要转换类型时，只允许 NumPy 的 `same_kind` 转换，整数输入还要检查取值范围。字符串、对象和非有限值都不能用来校准。

需要自定义示例脚本的配置时，基础配置用 `--base-config /workspace/config/base_config.json`，节点例外用
`--node-override-config /workspace/config/node_override_config.json`。两个选项可以独立指定。两份配置的职责与规则见
[量化配置参考](../reference/configuration.md)，默认配置见后文的配置说明。

脚本默认在校准目录的同级目录 `val/` 中查找验证样本。如果找不到该目录，脚本会复用校准样本来比较输出。也可以用 `--validation-dir /datasets/my_model/val` 指定其他目录。显式指定的目录必须存在且有效，样本格式与校准数据相同。

对分类模型，如果要计算 Top-1，请在验证目录的上一级提供 `manifest.json`。用 `val_files` 列出文件名，用 `val_labels` 按相同顺序列出标签。清单按文件名配对，每个文件对应一个标签，因此只适用于 batch 为 1 的单输入 NPY 或每份样本一个 NPZ，不适用于多输入配对的 NPY 文件。

脚本只用 `output[0]` 计算 Top-1，要求它的形状为 `[batch, classes]`。脚本不会在后续输出中查找分类结果。没有标签时，脚本只比较数值。正式评估精度时，请使用独立于校准数据的验证集，并选择适合模型的任务指标。

命令完成后使用终端返回的 ONNX、JSON 和 metadata 路径，按[输出](#输出)核对制品。

## 复用 KWS ONNX

如果指定了 `--model`，脚本直接使用这个路径。省略时，脚本在当前工作目录的 `output/quick_start_kws/gru/` 下查找 `*/exports/att_mh_rnn_kws.onnx`。如果关闭了时间戳，也会查找 `exports/att_mh_rnn_kws.onnx`。传入 `--rnn-type lstm` 则改查 `lstm/`。

脚本只选取 `run.json` 中记录了 `status=success` 的运行。先按 `started_at` 选出最近一次运行。如果开始时间相同，再按模型文件的修改时间选择。没有成功记录时，脚本会提示用 `--model` 指定模型。

ONNX 示例从 Speech Commands v0.02 抽样并提取 MFCC，数据集和前处理实现来自
`examples/common/kws_data.py`。无参数运行的工作目录、数据集准备和命令见
[ONNX PTQ 示例](../../examples/README.md#onnx-ptq量化已有模型)。

脚本默认从 `/datasets/speech_commands_v0.02` 读取数据。可以用 `--data-dir` 指定其他位置。脚本分别从训练集和验证集的每个类别中固定抽取 20 个未经增强的样本，再用标准 KWS 的浮点前处理生成形状为 `[1,49,20]` 的 MFCC。要调整每类的样本数，请设置 `--samples-per-class`。

只有省略 `--calib-dir` 时，脚本才会读取 Speech Commands 并提取 MFCC。这时模型必须使用标准 KWS 输入，名称为 `input`，类型为 `float32`，形状为 `[1,49,20]`。其他模型（包括使用自定义前处理的 KWS 模型）请先准备好样本，再用 `--calib-dir` 指向样本目录。

加载器从 ONNX 图读取输入名。多输入样本的格式与命名规则见上文。示例和 `run_onnx_ptq` 都要求模型输入的每个维度是固定的正整数。输入维度缺失或为动态值时，工具会在校准前报错。这项限制只针对模型输入，导出时中间张量仍可保留符号维度。

默认输出根目录是当前工作目录下的 `output/quick_start_onnx_ptq/`，可用 `--output-dir` 更改。每次运行默认按北京时间新建一个子目录，格式为 `YYYYMMDD_HHMMSS_ffffff`，例如 `20261027_105308_820401`。

导出文件放在运行目录的 `exports/` 下。`run.log` 记录运行概况，`debug.log` 保存调试信息。要查运行状态和量化详情，请分别查看 `run.json` 和 `quantization_report.json`。自动生成的校准与验证 MFCC 分别放在 `mfcc_feeds/calib/` 和 `mfcc_feeds/val/` 下，标签保存在 `mfcc_feeds/manifest.json`。

命令退出码为 0，运行记录为 `success` 并生成下述配套文件，
即表示标准示例完成。`<prefix>.meta.json` 的 `evaluation` 记录各阶段的评估结果，
其中 `reloaded` 是重新加载后的结果；有分类标签时包含任务精度。
执行 Po2 后另记录 `all_power_of_2` 等转换结果。

## 输出

将同次导出的 `<prefix>.onnx` 与 `<prefix>.json` 一起交给目标编译器，或用这两份文件
恢复 ONNX QuantSim。调用代码使用导出接口返回的路径。旧目录中的 `.encodings` 和
`.aimet.encodings` 属于 AIMET 遗留文件，部署和重载时忽略。ONNX 使用外置权重时，随模型保留它引用的权重数据。

示例的 `exports/` 包含：

- `<prefix>.onnx` 保存 clean ONNX 图、权重、中间张量的 shape 和 dtype，以及模拟重载所需的状态，例如独立端口归属、浮点舍入和仅在仿真中使用的网格。
- `<prefix>.json` 保存编译器的节点输入、输出和参数编码。
- `<prefix>.meta.json` 是运行报告，记录输入 shape、校准数量、转换设置及各阶段的评估结果。

示例 metadata 记录实际执行的量化阶段及重新加载后的评估，不要求存在 Po2 阶段。

导出时自动补全 `graph.value_info`。中间张量可以保留符号维度，标量使用零维 shape；
无法推导 dtype、rank 或维度时会报错。重载检查使用磁盘中已有的标注。

`export_onnx_json()` 返回 `onnx`、`encodings` 路径以及供报告使用的覆盖率、shape 和
规则快照。`run_onnx_ptq()` 另返回 `metadata` 报告路径。
从磁盘重载时可以只提供正式制品路径和一份模型输入。

```python
from aimet_onnx.rx_ptq import load_onnx_ptq_artifacts

sim = load_onnx_ptq_artifacts(
    {"onnx": "model.onnx", "encodings": "model.json"},
    dummy_input,
)
```

加载器从 JSON 恢复量化网格，从 ONNX 读取模拟器状态，再核对图中的映射关系和恢复后的网格。校准方法和百分位分别按以下优先级确定。显式 API 参数优先，其次是 ONNX 中保存的生效值，仍缺少的字段依次从 JSON1 和 API 默认值补齐。

旧版 ONNX 缺少元数据时，加载器会用配套的 schema 4 编译器 JSON 重建能确定的网格。只有缺少内嵌规则时，才用 `base_config_file` 提供 JSON1。如果根据旧图和 JSON 仍无法确定端口归属或 BF16/FP16 的评估舍入方式，必须用支持内嵌状态的版本重新导出，才能精确恢复。

形状算子继承的编码可以省略，前提是能从恢复后的网格推导出来。文件中显式保存的编码仍须与恢复结果一致。两个前端的导出差异见[形状算子的继承编码](../reference/export.md#形状算子的继承编码)。

要获取每个样本的结果，可以传入回调 `on_evaluation(stage, batches)`。每个实际执行的阶段（`fp32`、`ptq`、`po2`）完成评估后，库会调用一次回调。`batches` 按输入顺序列出历次前向结果。每次的结果是一个 NumPy 数组列表，顺序与 ONNX 输出一致。回调可以保存这些数组，但不应修改它们。回调抛出的异常会传给调用方。

直接调用库函数时，如果省略 `validation_dir`，库会用校准数据评估，不会自动查找同级的 `val/`。

`run_onnx_ptq()` 先按配置校准已启用的 bias，默认再将其与累加器对齐。后端使用独立 bias 网格时，传入 `align_bias_scale=False`。如果还要保留校准得到的 affine 编码，传入 `enable_po2=False`。PyTorch 底层 `aimet_torch.rx_export` 的元组返回值见[导出与重载](../reference/export.md)。

需要数值回归时，可使用 `verify_onnx_ptq_artifacts()` 比较重载输出与给定参考。使用示例演示导出、加载和任务精度评估。

遇到共享输入、Gemm、MatMul 或复合算子时，请核对[图处理边界](../explanation/onnx.md)。
编译器接入与校验见[编码格式与验收](../reference/compiler.md)。

## 默认配置与校准行为

ONNX 和 KWS 示例默认使用同一份基础配置和节点例外配置。

- [基础量化配置](../../examples/config/base_config.json)。
- [节点例外配置](../../examples/config/node_override_config.json)用来演示可选的覆盖步骤。可通过 `--node-override-config` 指定其他 JSON2。`layer_name_config` 按名称覆盖普通与原生节点，整类 GRU/LSTM 的设置写在基础配置的 `GRU_config`、`LSTM_config`。规则零命中时会提示。

直接调用 `create_onnx_ptq_sim()` 或 `run_onnx_ptq()` 时，省略 `base_config_file` 或传入 `None` 都会使用 RX 内置规则。要使用自己的 JSON1，请传入文件路径。两个函数都能通过 `node_override_config_file` 接收节点例外。

如果分步执行 PTQ，可以先创建 QuantSim，再按需调用 `apply_node_override_config(sim, ...)`，最后调用 `aimet_onnx.rx_quant.compute_encodings(sim, feeds)` 完成校准和自动转换。字段说明见[配置参考](../reference/configuration.md)。

示例的默认规则：

- `defaults.calibration.method` 设为 `percentile` 时读取 `defaults.calibration.percentile_value`，缺省值为 99.99。Torch 和 ONNX 共用 `aimet_common.percentile` 的 2048 桶动态直方图、样本计数和百分位取点。后续批次超出范围时扩容并合并历史统计，百分位设为 100 时保留完整观测范围。
- 激活和权重使用对称量化。启用的 bias 参与校准。独立 bias 网格可通过 `defaults.bias_alignment.enabled=false` 保留。
- 默认整数类型固定为 INT；可通过 JSON2 `*_signed=false` 选择 UINT。整数符号与 `*_symmetric` 独立，UINT 对称模式将负值截为零，不自动退回 INT。
- `defaults.power_of_2.enabled` 控制整网转换，默认使用 `cover_range` 和 2% 容差。启用对齐时，工具用最终输入与权重 scale 的乘积计算 bias，位宽取自 `defaults.bias_alignment.bitwidth`。
- `load_onnx_ptq_artifacts` 优先使用显式恢复参数，再读取保存的生效配置。仅缺少规则快照的旧制品使用外部 JSON1。重载直接恢复网格。
- 权重默认 per-channel；Gemm 保持 per-channel；无 Conv+Relu supergroup

JSON2 的激活位宽和启停独立控制。例如 JSON1 关闭了某普通算子的独立输出量化点，
可以用 `is_output_quantized: true` 开启，再用 `output_bitwidth` 设置位宽。输入端口用
`is_input_quantized` 和 `input_bitwidth`。参数的启停由各角色的 `is_quantized` 控制。
数学字面量、原生层所有权、Linear 生成视图和 Conv→BN 的内部边界均保有各自的保护。

节点上显式设置的 `is_quantized: false` 优先于模型 I/O 默认规则。随后调用 `force_model_io_quantizers()` 也不会自动重新启用这些量化点。

共用模型输入的普通计算分支可以共享网格。格式或开关不同时，工具会分别应用各分支的配置。如果多个分支实际共用同一个量化器，且设置互相冲突，工具会在修改任何配置前报错。

编译器 JSON 用 `excluded_layers` 保存排除的节点，schema 版本为 4。导出的 ONNX
保存供模拟重载使用的端口禁用状态。加载器核对端口归属、共享量化器和实际编码是否
一致，并从正式 JSON 恢复最终网格。

选择 InstanceNorm 的 1d、2d 或 3d 规则时，工具依据的是 ONNX 节点实际收到的输入有几个空间维度。只看模型的外部输入可能会判断错误。例如，Torch 输入没有 batch 维时，导出的图可能先用 Unsqueeze 补上一维。若工具无法确定节点输入的秩，且不同别名下的配置不一致，就会报错。

整网校准时，原生 GRU/LSTM 和普通层默认都对齐 bias。原生循环层在生成参数时，分别用两路 Linear 的输入和权重 scale 计算乘积。单独调用普通层的对齐函数不会修改循环层。

如果关闭对齐，循环层会用独立网格量化 bias，再将其重缩放到累加器的网格。此时不能假定 bias 使用 INT32 乘积 scale 编码。两种方式的区别和部署约束见[Bias 编码差异](../explanation/bias.md#bias-编码差异)。

校准时，ONNX 适配器用临时 session 采集中间张量，再把公共模块算出的网格写回原生量化器。公共模块用 Torch 张量做统计和范围计算，计算设备与 CPU/CUDA provider 一致，避免跨设备标量运算造成末位差异。观测值经过主机缓冲区传输，会增加校准时的传输和内存开销。工具每处理完一批就释放这批观测值，无需保存全部样本。

可用 `session.run` 配合迭代器、回调或校准上下文执行校准。校准期间暂不支持 IO binding、OrtValue 和异步执行。原生 GRU/LSTM 分别调用 QuantGRU 和 QuantLSTM 自身的校准接口。推理和导出仍用原 session 和原图。

CPU 和 CUDA 的原生 QDQ 都在以零为中心的整数网格上计算。nearest 采用 ties-to-even，即遇到正好在两个整数中间的值时取偶数。INT32 不会先用 float32 平移 2^31，避免丢失较小的整数码。从旧版源码升级时，须同步重建实现这套运算的原生库。匹配的应用包已包含该库。

原生 QDQ 和 Torch 显式量化都先按计算精度对 `value / scale` 舍入，再按上述规则取整。旧版先对 `1 / scale` 舍入再乘，因此在非 Po2 网格的半格附近，结果可能相差一个码。两版的 scale、offset/zero_point 和保存格式相同。

公共 Percentile 模块按目标整数范围执行一次最小范围保护。CUDA provider 默认设置 `use_tf32=0`，让校准、评估和恢复都使用完整的 FP32 矩阵计算。显式传入的 provider 选项优先。

输入经过 Transpose/Reshape 等数据搬运算子时，JSON2 输入设置作用于上游有效量化网格。
MatMul 及其规范化 Linear 的输入在已有上游计算输出之后使用独立网格，因此可保持
上游输出 INT16，同时将目标 MatMul 的数据输入设为 INT8。对于两个动态操作数，在 JSON2
的节点规则中使用 `"input_bitwidth": [8, 8]` 分别指定两个输入，`[8, null]` 表示
第二个输入继承 JSON1。共享模型输入的分支也可以使用各自的网格。这些端口网格加入
仿真图，导出和恢复时按原节点输入端口保存编码。

识别为权重的常量矩阵按参数角色配置，编码写入 `param_encodings`。共享权重收到不兼容
的显式请求时，在修改量化器前报错。权重量化对校准前向的影响见
[静态 MatMul 配置](../reference/configuration.md#静态-matmul-的角色配置)。

网格传播只覆盖浮点数据输入及浮点输出。Gather 的 indices、Reshape 的 shape、
TopK/MaxPool 的索引输出、Dropout mask 和 Pad 控制参数不继承数据网格；模型的整数、
布尔输入输出也不会被强制添加量化器。导出检查量化器对应张量和端口的真实 dtype，
发现非浮点编码时报错；恢复验证会拒绝被追加到索引端口的 sidecar 编码。

Torch 的 FX 参数与普通参数复用同一套量化器创建规则。选择 Percentile 时，展开 BN
和自定义模块的 weight/bias 同样按所设百分位校准。ONNX PTQ 按本次调用指定的方案
校准，不通过 ONNX metadata 强制覆盖参数策略。

## AdaRound：可选 PTQ 优化

AdaRound 利用无标签校准样本，为每个权重选择向上还是向下取整，使量化层的输出尽量接近浮点层。Torch 和 ONNX 各有独立接口。两个 quick-start 示例和 `run_onnx_ptq()` 都不会调用 AdaRound，也没有对应的命令行开关。需要这项优化时，请在自己的流程中调用下表中的接口。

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
仿真会在运行时创建独立的输入量化点。编译器 JSON 将其编码映射到原节点输入端口，
clean ONNX 通过元数据保存恢复这些量化点所需的归属。

GRU 需要安装包含 `quant_gru_onnx` 和 `quant_gru_onnx_runtime` 的 QuantGRU wheel。LSTM 需要安装包含 `quant_lstm_onnx` 和 `quant_lstm_onnx_runtime` 的 QuantLSTM wheel。

算子包必须与设备匹配。CPU PTQ 使用 CPU wheel，CUDA PTQ 使用 CUDA wheel。CUDA 绑定不会回退到 CPU。如果安装的算子包与设备不匹配，单独切换 `--device` 或 provider 无法解决问题。

如果注册桥接扩展时出现 `Unsupported ONNX Runtime API version`，当前运行时不支持编译扩展所用头文件的 API 版本。请使用与应用包匹配的 runtime，避免混用不同变体的 wheel。自行编译扩展时，使用目标运行时对应的头文件重新构建。


桥接节点用于仿真。导出的 ONNX 保存标准 GRU/LSTM、权重和张量名称。编译器 JSON
包含 `is_GRU`、`is_LSTM`、门内和方向编码及原生参数编码。重载时从该 JSON
恢复原生状态，缺少必要的门内、参数或方向编码会报错。

两种适配器都支持 CPU 和 CUDA 上的 float32 计算。权重须为常量。可以使用单向前向或双向、layout 0 或 1，初始状态可选。

GRU 要求 W、R、B 都为常量，`linear_before_reset=1`，并使用默认的 Sigmoid/Tanh 激活。GRU 不能省略 bias。LSTM 要求 W 和 R 为常量，B 可以省略，提供时也须为常量。LSTM 使用默认的 Sigmoid/Tanh/Tanh 激活，`initial_h` 和 `initial_c` 可以分别省略，细胞状态使用独立网格。

如果模型显式传入 `sequence_lens`，使用自定义激活或其参数、clip、反向单向计算、可覆盖或共享的权重，工具会在校准前报错。LSTM 还不支持 peephole 和耦合输入遗忘门（`input_forget=1`）。

桥接层通过主机缓冲区与原生算子交换数据，因此使用 CUDA 时会产生额外的数据拷贝。

## 限制

- 该流程适用于 PTQ；QAT 使用 PyTorch 流程。
- 校准数据必须与模型输入名称、shape 和 dtype 一致。
- 编译器 encodings 是 rx-met 的部署格式，必须与同次导出的 Clean ONNX 配套使用。
- CPU 支持普通 ONNX 算子和原生 GRU/LSTM 的 PTQ；CPU 算子不提供训练或 QAT。
