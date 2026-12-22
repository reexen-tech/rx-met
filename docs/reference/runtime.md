# 运行目录与日志

rx-met 会自动记录每次运行，无需手动初始化日志或更改现有调用。传给 RX 导出接口的 `output_dir` 或 `export_dir` 是输出根目录。默认情况下，每次任务都在这个目录下新建一个独立的子目录。

```text
<output_root>/
  20261027_105308_820401/
    run.log
    debug.log
    run.json
    quantization_report.json
    config/
    exports/
      <prefix>.onnx
      <prefix>.json
    checkpoints/
    _work/
```

同一次运行中的校准、导出和恢复验证共用一个目录。再次启动完整流程时，工具会另建目录。`config/`、`exports/`、`checkpoints/` 和 `_work/` 都按需创建。是否生成编码副本和元数据，取决于所用的接口和示例。

执行 ID 使用北京时间（UTC+8），精确到微秒，格式为 `YYYYMMDD_HHMMSS_ffffff`。宿主机或容器的默认时区不会影响这个值。工具以原子方式创建目录，遇到重名时会依次追加 `-1`、`-2`，防止覆盖已有目录。

`run.json` 中的 `started_at` 和 `finished_at` 使用带时区的 ISO 8601 时间，例如 `2026-10-27T10:53:08.820401+08:00`。`run.log` 同样使用北京时间，标有 `+08:00`。

## 关闭时间戳目录

在创建 QuantSim 或开始量化任务前，通过公共运行模块配置一次：

```python
from aimet_common.run_context import configure_output

configure_output(timestamp_output=False)
```

更改设置后，新任务直接写入输出根目录。Torch 和 ONNX 的日志、检查点和导出文件都会使用下面的目录结构。

```text
<output_root>/
  run.log
  debug.log
  run.json
  quantization_report.json
  config/
  exports/
  checkpoints/
  _work/
```

- 默认值为 `True`；`configure_output(timestamp_output=True)` 或 `configure_output()` 恢复默认。
- 参数只接受 `bool`。配置是当前进程的默认值，任务创建时保存快照，已开始的任务不变。
- 固定目录模式重写 `run.log`、`debug.log`、`run.json`、`quantization_report.json`，覆盖同名产物和配置快照。其他文件保留。
- `run.json` 的 `output_config.timestamp_output` 记录实际策略，`outputs` 只记录本次产生或改写的产物。
- `models/`、`datasets/` 和用户其他文件保留。固定模式不保留逐次运行历史，失败也会覆盖同名日志和已写出的产物。
- 同一固定目录同时只允许一个任务写入，冲突时在覆盖日志前报错；不同目录的任务可以并行。

使用固定目录时，如果底层调用还没有确定最终输出目录，早期日志会暂存在系统临时目录中。导出时，工具将这些日志移到最终目录。如果任务没有导出，进程正常结束时会将日志移到默认输出根目录。

每次任务的中间文件都单独存放在 `_work/run-*/` 下。成功后只清理本次任务的工作目录，失败时保留中间文件。

关闭时间戳只改变目录命名。工具仍会记录执行 ID、日志时间和任务起止时间。这个开关不能通过环境变量设置，也不会改变导出接口的参数和返回类型。

## 步骤与耗时

工具自动记录创建模拟器、校准、导出和实际执行的 Po2 转换与 bias 对齐耗时。在构造器中传入 JSON2，合并规则的时间计入 `create_sim`。只有单独调用 `apply_node_override_config` 时，才会单列 `node_overrides` 步骤。

导出不会自动触发重载。调用恢复接口后，ONNX 会记录重载校验结果，Torch 的 `load_quantizer_encodings` 会记录加载和跳过的数量。

`run.json` 中的 `steps` 按执行顺序列出每一步的 `name`、`title`、`status` 和 `elapsed_s`。校准步骤的 `counts` 与 `compute_encodings` 返回的 `report["calibration"]` 一致。导出步骤的 `artifacts` 保存相对于运行目录的路径。

`operations` 统计底层 API 的累计耗时。嵌套调用的计时可能重叠，不能简单相加得到总耗时。总耗时还包括各阶段之外的准备、日志和校验时间。

- `batches` 按实际消费的模型输入计数，一次性迭代器只遍历一次。
- `samples` 假设输入以批次为首维。至少一个输入为二维或更高维、且各非标量输入首维一致时，逐批累加首维大小。纯标量、一维输入或首维不一致时报告 `null`。序列优先或无批次维的模型请以实际数据集为准。
- `on_stage_end` 的 PTQ、Po2 评估回调单独计时。所有耗时为主机经过时间，不额外执行 CUDA 同步。

如需将任务自己的耗时和指标记入同一目录，可参考两个 quick_start 示例，在 `with execution(output_dir) as run` 内用 `with run.step("evaluate_fp32", "浮点模型评估")` 包裹任务代码。库已经记录的核心步骤无需重复包裹。

## 追溯量化配置

1. 校准前核对终端或 `run.log` 的 JSON1 和 JSON2 来源。未使用节点例外时会显示“未使用”。摘要列出全局默认位宽和 TE/VE 开关，分组“继承”表示没有显式分组设置。
2. 查看 `run.json` 的 `config`。基础配置快照名为 `quantsim`，节点配置快照名为 `config_file`。每项的 `source` 是源文件路径，`path` 指向本次运行的副本，`sha256` 用于校验该副本。原文件后来有改动时，以快照为准。直接传入 JSON2 字典时，没有源文件路径。若同一次运行又应用了内容不同的 JSON2，第一份仍为 `config_file`，新快照名会附加内容摘要的前 12 位。
3. 查看 `quantization_report.json` 中的 `effective_config` 和[逐算子报告](#逐算子量化报告)。前者记录实际执行的校准、Po2 和 bias 策略，后者列出各节点最终生效的位宽和字段来源。

## 输出文件

| 路径 | 内容 |
| --- | --- |
| `run.log` | 执行进度、量化配置概览、节点表格、评估输出、告警汇总、错误原因和制品路径 |
| `debug.log` | 每次运行自动生成，保存 AIMET 诊断、节点规则命中、原生算子详情、全部告警和异常堆栈 |
| `quantization_report.json` | 最近一次逐算子配置、实际网格、校准与转换的数值变化和重载差异 |
| `run.json` | 输出策略、状态、开始结束时间、工具与依赖版本、构建来源、配置快照和产物校验值 |
| `config/` | JSON 配置快照；配置内容改变时保留另一份快照 |
| `exports/` | 最终模型、编码和配套的元数据 |
| `checkpoints/` | KWS 浮点、PTQ 和 QAT 主权重检查点 |
| `_work/` | 工具在本次运行中生成的中间文件 |

Torch 和 ONNX PTQ 都交付同一次导出的 `<prefix>.onnx` 和 `<prefix>.json`。ONNX PTQ 用这对文件恢复 QuantSim。PyTorch 的训练恢复示例则用 `load_quantizer_encodings()` 加载配套的编码 JSON。旧目录中的 `.encodings` 和 `.aimet.encodings` 可以忽略。`.meta.json` 用于核对运行结果。具体步骤见[导出与恢复](export.md)。

查 rx-met 的软件版本时，请看 `run.json` 中的 `tool`。编码文件里的 `version` 或 `schema_version` 表示编码格式版本。从源码运行且 Git 可用时，工具会记录提交和工作区修改状态。从发布包运行时，工具会记录包内清单提供的构建信息。

导出接口返回文件在 `exports/` 下的实际路径。重载时直接使用这些路径。运行示例时，也可以从终端输出中找到文件。

如果单独指定了某个文件的路径，工具会沿用该路径，例如阶段编码或 KWS 的 `--fp-checkpoint`。完整的 KWS 流程会在这个位置保存并读取浮点检查点。使用 `--ptq-only` 时，这个参数指定要读取的已有检查点。

## 默认位置

- KWS：`./output/quick_start_kws/<gru|lstm>/<execution-id>/`。
- ONNX PTQ 示例位于 `./output/quick_start_onnx_ptq/<execution-id>/`。
- 尚未知输出根目录的底层调用：`./output/<execution-id>/`，可用 `RX_MET_OUTPUT_DIR` 覆盖。

两个示例均可用 `--output-dir` 覆盖输出根目录，KWS 仍会追加 `gru/` 或 `lstm/`。
底层调用先产生的诊断日志会随第一次 RX 导出迁移到用户指定的根目录。
每次创建运行记录时终端显示日志位置，迁移时显示最终位置。
尚未指定根目录且当前目录不可写时，早期日志暂存在系统临时目录，导出时一并迁移；
绑定的输出目录不可写则报错。

ONNX PTQ 示例默认读取当前工作目录 `output/quick_start_kws/gru/` 下最近成功运行的
`exports/att_mh_rnn_kws.onnx`，可用 `--rnn-type lstm` 切换查找目录，或用 `--model` 指定路径。
使用内置语音前处理时，校准和验证 MFCC 写入
`mfcc_feeds/calib/` 和 `mfcc_feeds/val/`，标签记录在 `mfcc_feeds/manifest.json`。
传入 `--calib-dir` 时直接读取指定的预处理样本。示例的 `exports/<prefix>.meta.json`
记录评估指标和重载后的推理结果。库函数 `run_onnx_ptq()` 另记录导出前后输出的比较。

## 量化覆盖统计

`run.log` 的量化点统计和算子分组统计对应 `quantization_report.json` 的 `coverage`。统计依据是本轮模型中的有效量化点。计数会受模型准备和图规范化影响，两端节点数可能不同。

- `points` 按输入、输出、权重、bias、其他参数、原生 GRU 和 LSTM 分组。启用比例为启用数除以有效量化点总数。没有适用点时比例为 `null`。原生量化点按名称计一次，双向层的两个方向共用一个配置开关。
- `groups` 按 TE、VE、Native、UNKNOWN 统计节点。节点的 `status` 为 `FULL`、`PARTIAL`、`OFF` 或 `N/A`，分别表示全部开启、部分开启、全部关闭和没有适用量化点。
- `excluded` 记录被排除的端口，例如融合内部边界、控制输入和已经由参数量化器接管的端口。不存在的参数不计入关闭数。明细可查节点的 `excluded_ports`。
- 共享量化器按逻辑端口分别计数。`unique_enabled_quantizers` 是已启用普通量化器的去重实例数，`shared_references` 为额外引用数，`shared_with` 指向首次记录的位置。原生点单独计数。
- 启用但尚未生成编码的整数点属于 `uninitialized`，计入已开启，表中显示 `PENDING`。校准中断时尽可能保留当时的状态，重新完整校准后才能导出。
- 自定义参数在节点表的 `Other params` 列显示。未知分组告警包含可直接使用的 JSON2 示例。也可以从 `run.json` 的 `config_check.unknown_nodes` 或量化报告的 `operators.<节点名>.json2_key` 获取对应键。见[按节点覆盖](configuration.md#用-json2-调整未知节点)。

## 逐算子量化报告

在 `run.log` 中可以查看普通层输入、输出、权重和 bias 的类型，以及原生 GRU/LSTM 的内部量化点。首次打印时列出所有节点。后续导出或恢复时，只列出发生变化的节点和数量。仅仅改变配置来源文件的路径不会被计为网格变化。

`quantization_report.json` 从运行开始就存在。通过 `execution_id` 和 `status` 与 `run.json` 核对。没有完成量化的任务可能只有空的 `operators` 和 `events`。该文件用于诊断，部署和恢复仍使用 `exports/` 下的 ONNX 与配套编码。

| 字段 | 内容 |
| --- | --- |
| `base_config`、`node_config`、`effective_config` | 配置来源和最近一次生效的整网策略 |
| `operators` | 以节点名为键的最新量化配置。普通层查看 `inputs`、`outputs`、`params`，原生层查看 `operator_config` |
| `match`、`sources` | 节点命中的 JSON2 规则和各属性来源。JSON1、JSON2 路径前缀仅在报告头记录一次 |
| `bitwidth`、`requested_bitwidth` | 当前实际位宽，以及实际值不同时的原始请求位宽 |
| `scale`、`zero_point` | 已初始化整数网格的逐通道数值。双向循环层另有 `scale_reverse`、`zero_point_reverse` |
| `events` | 每次整网校准、导出或 ONNX 重载的阶段、节点数、变化节点和差异 |

报告记录的是变化前的值。要还原某次校准的状态，请从最新的 `operators` 开始，按时间倒序将该次校准之后每个事件的 `previous` 写回。到达目标校准事件后，先应用 `before_alignment`，再应用 `before_conversion`。

写回时，字典逐字段合并，数组整体替换，未出现的字段保持不变。没有执行的步骤不会产生差异记录。以下代码可在运行目录中查看单个节点。

```python
import json
from pathlib import Path

report = json.loads(Path("quantization_report.json").read_text(encoding="utf-8"))
print(report["effective_config"])
for event in report["events"]:
    print(event["stage"], event["changed_nodes"])
print(report["operators"].get("lstms.0"))
```

## 日志与失败处理

工具默认生成 `run.log`、`debug.log`、`run.json` 和 `quantization_report.json`。终端只显示关键进度和结果。即使设置 `verbose=False`，工具也会写入 `debug.log`。

任务失败时，先看 `run.log` 中的错误原因，再查 `debug.log` 中的异常堆栈。同一条告警只在主日志中首次出现时提示，结束时汇总重复次数。对于原因相同的配置告警，主日志会列出几个配置路径，调试日志保留全部位置。

日志不记录 Python 进度条的刷新字符。原生 C++/CUDA 直接写入操作系统文件描述符的内容也不经过 Python 日志系统。

任务结束后，全局历史索引不会长期保留任务对象。只要模型或显式上下文仍在使用，运行记录就会保留。对于没有显式结束的隐式任务，最后一个关联的模型和上下文释放后，工具才会写完记录并关闭日志。如果写入失败，Python 会按对象终结器的规则报告错误，工具仍会释放文件锁和目录锁。

任务对象释放后，如果还要导出元数据，工具会从 `run.json` 读取对应的运行记录，无需重新打开日志文件。写入前，工具先获取目录锁，再按执行 ID 重新读取记录，防止并发写入时丢失产物信息。

如果其他任务或元数据写入程序正占用目录，本次写入会报错，等对方完成后可重试。fork 子进程不会继承目录锁的所有权，asyncio 子任务也不能复用父任务的元数据锁。

任务启动时，工具写入 `status=running`。任务成功后，工具记录产物路径、大小和 SHA-256，并清理本次任务的 `_work/`。

单独调用导出接口时，`status=success` 只说明导出成功。你在导出后自行执行的重载、评估和文件写入都不属于这次任务。KWS 和 ONNX PTQ 示例则把恢复验证也包含在同一次任务中。

任务失败时，工具写入 `status=failed`，保留日志、运行记录和中间文件，并继续抛出原异常。默认的时间戳模式会保留历史任务，失败的运行不会替换先前的成功结果。固定目录模式会覆盖同名文件，上一次成功导出的文件可能被替换。

仅导入包不会创建运行目录。直接使用独立 GRU/LSTM wheel 而未安装 RX-MET 时，
算子保持原有终端行为，不增加对 AIMET 的强制依赖。
