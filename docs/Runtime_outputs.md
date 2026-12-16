# 运行目录与日志

RX-MET 在库内部自动创建运行记录，用户无需初始化 logger 或修改现有调用参数。
传给 RX 导出接口的 `output_dir` / `export_dir` 表示输出根目录，默认每次任务使用独立子目录：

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

`config/`、`exports/`、`checkpoints/` 和 `_work/` 按需创建；编码副本和 metadata
取决于使用的接口与示例。
执行 ID 使用北京时间（UTC+8）微秒时间戳，格式为 `YYYYMMDD_HHMMSS_ffffff`，
不依赖宿主机或容器的默认时区。冲突时追加 `-1`、`-2`，通过原子创建目录防止覆盖。
同一次完整流程中的校准、导出和恢复验证复用运行目录；重复调用完整流程会创建新目录。
`run.json` 的 `started_at`、`finished_at` 保留带时区的完整 ISO 8601 时间，
例如 `2026-10-27T10:53:08.820401+08:00`；`run.log` 也使用北京时间并标注 `+08:00`。

## 关闭时间戳目录

在创建 QuantSim 或开始量化任务前，通过公共运行模块配置一次：

```python
from aimet_common.run_context import configure_output

configure_output(timestamp_output=False)
```

后续新建任务直接使用输出根目录，Torch、ONNX 的日志、检查点和导出路径统一生效：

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

底层调用尚未绑定最终目录时，固定模式的早期日志独立暂存在系统临时目录；
导出时一并迁移，未导出的任务在进程正常结束时归入默认输出根目录。
固定模式的中间文件使用 `_work/run-*/` 独立暂存，成功后仅清理本次工作目录，失败时保留。
时间戳仅从目录结构中移除，执行 ID、日志时间和运行开始结束时间继续记录。
此开关不提供环境变量入口，现有导出接口的参数及返回类型不变。

## 步骤与耗时

直接调用 `rx_quant` 的四个核心 API 即可自动记录创建 QuantSim、可选节点覆盖、整模型校准、已执行的 Po2 和 bias 对齐、导出路径和各步耗时。调用恢复接口时，ONNX 记录重载校验结果，Torch 的 `load_quantizer_encodings` 记录加载和跳过的数量。导出本身不会额外执行重载。

`run.json` 的 `steps` 是有序列表，每项包含 `name`、`title`、`status` 和 `elapsed_s`。校准步骤的 `counts` 与 `compute_encodings` 返回的 `report["calibration"]` 一致。导出步骤的 `artifacts` 保存相对于运行目录的路径。`operations` 仍然记录底层 API 的累计时间，嵌套调用可能重叠。总耗时包含阶段之外的准备、日志和校验开销。

- `batches` 按实际消费的模型输入计数，一次性迭代器只遍历一次。
- `samples` 假设输入以批次为首维。至少一个输入为二维或更高维、且各非标量输入首维一致时，逐批累加首维大小。纯标量、一维输入或首维不一致时报告 `null`。序列优先或无批次维的模型请以实际数据集为准。
- `on_stage_end` 的 PTQ、Po2 评估回调单独计时。所有耗时为主机经过时间，不额外执行 CUDA 同步。

如需将任务自己的耗时和指标记入同一目录，可参考两个 quick_start 示例，在 `with execution(output_dir) as run` 内用 `with run.step("evaluate_fp32", "浮点模型评估")` 包裹任务代码。库已经记录的核心步骤无需重复包裹。

## 输出文件

| 路径 | 内容 |
| --- | --- |
| `run.log` | 执行进度、量化配置概览、节点表格、评估输出、告警汇总、错误原因和制品路径 |
| `debug.log` | 每次运行自动生成，保存 AIMET 诊断、节点规则命中、原生算子详情、全部告警和异常堆栈 |
| `quantization_report.json` | 最近一次逐算子配置、实际网格、校准与转换的数值变化和重载差异 |
| `run.json` | 输出策略、状态、开始结束时间、工具与依赖版本、构建来源、配置快照和产物校验值 |
| `config/` | JSON 配置快照；配置内容改变时保留另一份快照 |
| `exports/` | 最终模型、编码及配套产物 metadata |
| `checkpoints/` | KWS 浮点、PTQ 和 QAT 主权重检查点 |
| `_work/` | 本次流程由工具创建的中间文件 |

Torch 与 ONNX PTQ 的正式制品均为同次导出的 `<prefix>.onnx` 和 `<prefix>.json`。
ONNX PTQ 从这两份文件恢复 QuantSim。PyTorch 训练恢复示例用
`load_quantizer_encodings()` 加载配套的编码 JSON。旧目录中的 `.encodings` 和
`.aimet.encodings` 可以忽略。`.meta.json` 供检查运行结果。 [导出与恢复](Export_and_reload.md)
工具版本记录在 `run.json` 的 `tool` 中；编码文件中的 `version` / `schema_version`
仍表示编码格式版本，不作为 RX-MET 软件版本。
源码运行在 Git 可用时记录提交和修改状态，发布包运行记录包内清单的构建信息。

导出接口返回实际的 `exports/` 文件路径。加载时使用返回路径，示例产物位置见终端输出。
显式指定的单个保存文件路径仍被尊重，例如阶段编码或 KWS 的 `--fp-checkpoint`。
完整 KWS 流程使用该参数指定浮点检查点的保存与读取路径；`--ptq-only` 使用它指定输入检查点。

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
- 自定义参数在节点表的 `Other params` 列显示。未知分组告警包含可直接使用的 JSON2 示例。也可以从 `run.json` 的 `config_check.unknown_nodes` 或量化报告的 `operators.<节点名>.json2_key` 获取对应键。见[按节点覆盖](TE_VE_quantization_plan.md#用-json2-调整未知节点)。

## 逐算子量化报告

从 `run.log` 查看普通层的输入、输出、权重、bias 类型和原生 GRU/LSTM 的内部点表格。第一次展示全部节点，后续导出和恢复只打印变化数量和发生变化的节点。来源文件路径改变不算量化网格变化。

`quantization_report.json` 从运行开始就存在。通过 `execution_id` 和 `status` 与 `run.json` 核对。没有完成量化的任务可能只有空的 `operators` 和 `events`。该文件用于诊断，部署和恢复仍使用 `exports/` 下的 ONNX 与配套编码。

| 字段 | 内容 |
| --- | --- |
| `base_config`、`node_config`、`effective_config` | 配置来源和最近一次生效的整网策略 |
| `operators` | 以节点名为键的最新量化配置。普通层查看 `inputs`、`outputs`、`params`，原生层查看 `operator_config` |
| `match`、`sources` | 节点命中的 JSON2 规则和各属性来源。JSON1、JSON2 路径前缀仅在报告头记录一次 |
| `bitwidth`、`requested_bitwidth` | 当前实际位宽，以及实际值不同时的原始请求位宽 |
| `scale`、`zero_point` | 已初始化整数网格的逐通道数值。双向循环层另有 `scale_reverse`、`zero_point_reverse` |
| `events` | 每次整网校准、导出或 ONNX 重载的阶段、节点数、变化节点和差异 |

变化以旧值保存。要还原校准状态，先从最新的 `operators` 开始，逆序应用后续事件中 `previous` 的旧值，再在目标校准事件内依次应用 `before_alignment`、`before_conversion`。字典按字段合并，数组整体替换，未出现的字段保持不变。未执行的步骤没有对应差异。可在运行目录用 Python 查看单个节点。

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

四个文件无需额外参数。终端显示关键进度和结果，`verbose=False` 不会关闭 `debug.log`。同一告警在主日志中首次出现时提示，重复次数在结束时汇总。相同原因的配置告警还会列出涉及的配置路径样例，全部位置保存在调试日志。失败时先看 `run.log` 中的错误原因，再查看 `debug.log` 的堆栈。Python 进度条的刷新字符不写入日志。
原生 C++/CUDA 直接写入操作系统文件描述符的文本不经过 Python 日志通路。

已结束的任务不由全局历史索引长期持有；仍存活的模型或显式上下文继续保留其运行记录。
未显式结束的隐式任务在最后一个所属模型和上下文释放后完成记录并关闭日志；
若持久化失败，错误按 Python 对象终结器规则报告，同时释放文件和目录锁。
任务对象释放后，后续导出 metadata 通过 `run.json` 恢复所属记录，不重新打开日志文件。
已结束任务的 metadata 写入先获取目录锁，在锁内重读同一执行 ID 的记录，避免并发写入丢失产物。
目录正在被其他任务或 metadata 写者占用时会报错，调用者可在其完成后重试。
fork 子进程不继承目录锁的所有权，asyncio 子任务也不能复用父任务的 metadata 锁。

任务开始即写入 `status=running`。成功后记录产物路径、大小和 SHA-256，清理本次 `_work/`。
单独调用导出接口时，`status=success` 只覆盖导出任务；自行在导出之后进行的重载、
评估或写文件不属于该记录。KWS 和 ONNX PTQ 示例在同一任务中执行各自的恢复验证。
失败时保留日志、运行记录和中间文件，记录 `status=failed`，继续抛出原来的异常；
默认时间戳模式下，已有成功运行不被失败任务替换，历史任务不会自动删除。
固定模式覆盖同名文件，不保证保留上次成功产物。

仅导入包不会创建运行目录。直接使用独立 GRU/LSTM wheel 而未安装 RX-MET 时，
算子保持原有终端行为，不增加对 AIMET 的强制依赖。
