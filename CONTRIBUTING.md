# 参与贡献

安装现成应用包请看[安装与首次运行](docs/getting-started.md)。本地开发时，构建并测试本次修改涉及的模块。完整运行环境由固定版本的 runtime 和配套应用包提供。

## 开发与发布

| 任务 | 参考 |
| --- | --- |
| 了解各模块怎样传递模型和量化参数 | [架构](docs/explanation/architecture.md) · [架构决策](docs/explanation/architecture.md#13-架构决策) · [Python 包](src/README.md) |
| 构建公共环境和原生库 | [环境版本与复用](docs/development/environment.md) · [AIMET 原生库](docs/development/native.md) |
| 修改 GRU 或 LSTM 的实现 | [集成与验证](docs/development/recurrent.md) · [独立算子](operators/README.md) · [LSTM 执行规格](operators/quant-lstm/docs/README.md) |
| 核对导出文件，运行回归测试 | [脚本与 CPU/GPU 对照](scripts/README.md) · [测试入口](tests/README.md) |
| 构建并交付应用包 | [发布流程](docs/development/release.md) · [安装模板维护约定](packaging/README.md) · [版本记录](CHANGELOG.md) |

## 开发环境

- 项目 wheel 支持 Linux x86_64 上的 CPython 3.10 至 3.12，具体变体使用的版本见
  [`docker/variants.json`](docker/variants.json)。
- 本地构建原生扩展时，按 [AIMET](docs/development/native.md)、
  [QuantGRU](operators/quant-gru/README.md)、[QuantLSTM](operators/quant-lstm/docs/installation.md)
  的说明准备 C++、Python 和 ORT 构建依赖；编译 CUDA 变体还需匹配的 CUDA 工具链。
- 完整 GPU 验证要求 NVIDIA Driver、NVIDIA Container Toolkit 和与目标变体兼容的
  GPU。
- 依赖配置和文档修改可以在没有 GPU 的环境中检查。

项目使用 PEP 517 构建入口。本地构建 rx-met wheel 前，先按
[AIMET 原生构建说明](docs/development/native.md) 生成当前 Python ABI 对应的原生库，
再执行 `python3 -m pip wheel . --no-deps`。wheel 构建会检查原生库是否齐全，
不会自动编译缺失的 AIMET 库；完整发布构建通过发布脚本完成三个项目 wheel 的编译和组装。

## 修改范围

- 每个提交保持单一职责，包含同一目标的代码、测试和文档。
- 公共 Python 包继续位于 `src/`，原生 AIMET 位于 `native/`，替换算子位于
  `operators/`。
- 模型、数据集、校准样本、运行输出、动态库和本地调研文档保留在工作区或外部存储。
- 公开提交使用脱敏路径和日志；第三方代码及数据包含明确的授权和许可证信息。

## 双路径量化变更

新增配置、改变计算或修复量化问题时，先明确 PyTorch 和 ONNX 在同一输入下应有的行为。从两个框架的 `rx_quant.py` 追踪到实际执行处，再按以下分工实现。

| 需要判断的内容 | 首先检查 |
| --- | --- |
| 配置字段、默认值、优先级和冲突 | [公共配置](src/aimet_common/rx_config.py) |
| 校准顺序、Po2、bias 对齐、失败回滚和导出条件 | [公共整模型流程](src/aimet_common/rx_workflow.py) |
| 数值检查、告警与报错条件 | [公共除零检查](src/aimet_common/rx_division.py) 中的逐位置比较和告警去重示例 |
| 访问模块、图端口和设备张量 | [PyTorch 适配](src/aimet_torch/) 与 [ONNX 适配](src/aimet_onnx/) |

跨框架的规则在公共模块实现一次。修改一个框架的适配层时，也要确认另一个框架能触发同一规则。按改动范围检查整模型入口之外的调用方式，例如直接校准、仅在验证集触发的错误，或不经示例脚本直接导出。

在 `tests/integration/` 复用同一份配置与输入，分别调用两端公开接口，断言实际输出、告警或异常以及后续能否导出。每端都要和预期比较，避免两端同时偏离预期。可参考[分母检查对照](tests/integration/test_division_parity.py)。准备好两个框架及原生依赖后，从仓库根目录运行该用例。

```bash
python3 -m unittest -v tests.integration.test_division_parity
```

提交说明列出两端各自验证过的入口和结果。对框架专有能力或明确的支持限制，说明差异的原因。CPU 和 CUDA 是设备维度，不能用同一框架的两种设备测试替代跨框架对照。

## 依赖变更

Python 兼容范围和依赖声明位于 `pyproject.toml`，发布变体位于
`docker/variants.json`。修改其中任一文件后，应重新生成并检查派生产物：

```bash
python3 scripts/dependencies.py lock
python3 scripts/dependencies.py check
python3 -m tests release -k dependencies -v
```

`scripts/dependencies.py lock` 是 `docker/docker-bake.hcl` 和
`docker/requirements/*.lock` 的唯一维护入口。

## 构建和测试

所有修改至少执行：

```bash
git diff --check
python3 -m tests common release
```

根据修改范围补充以下验证：

| 修改范围 | 验证入口 |
| --- | --- |
| AIMET 原生运行库 | `docs/development/native.md` 中的构建和冒烟测试 |
| QuantGRU | `operators/quant-gru/README.md` 和 `operators/quant-gru/script/run_all_test.sh` |
| QuantLSTM 集成 | `python3 -m tests recurrent -v`（CUDA 环境） |
| 依赖矩阵或锁文件 | `python3 scripts/dependencies.py check` |
| Docker 构建或发布脚本 | `./scripts/release/build.sh <变体>` |
| 应用包 GPU 行为 | `./scripts/release/verify_bundle.sh --gpu --gpu-device 0 <变体>` |
| KWS 或 ONNX PTQ 示例 | `scripts/release/verify_*_example.sh` 对应的真实数据验证 |

提交说明记录受 GPU、模型或数据集条件限制的测试项及原因。

## 文档和版本记录

- 用户可见行为变化时，更新 `README.md` 或 `docs/` 中对应的用户文档。
- 每项用户任务指定一个主入口，写全前提、操作、结果和验证方法。读者无需打开其他页面即可完成主流程。相关原理、可选分支和其他任务可用链接补充。
- 整模型调用或返回值变化时，更新 [Python API](docs/reference/api.md) 与[最小示例](docs/getting-started.md#运行最小示例)。
- 字段、优先级、算子类型映射和示例写在同一篇 [JSON 配置](docs/reference/quant_config.md)中。同步核对 `examples/config/` 的两份 JSON。
- 新增随包页面时，更新[用户索引](docs/README.md)及 `scripts/release/artifacts.py` 的 `BUNDLE_DOCS`，确保离线用户能打开所有相对链接。维护者文档从本页的[开发与发布](#开发与发布)进入。
- 构建、依赖或发布流程变化时，更新 `docs/development/release.md`。
- 非显然的架构决策使用 `docs/adr/` 记录背景、决策、影响和备选方案。
- 面向下一个版本的重要变化写入根目录 `CHANGELOG.md` 的 `[Unreleased]`（不存在时新建）。QuantGRU、QuantLSTM 的集成变更也统一记录在这里，算子目录不维护独立版本日志。
- 发布前将已纳入本次产物的 Unreleased 条目并入 `VERSION` 对应的版本，按最终行为合并重复或已被替代的记录；发布脚本从根目录 CHANGELOG 提取当前版本内容，应用包不包含其他版本或 Unreleased。

文档中的命令、路径和版本以当前提交中的文件为依据。

## 公共环境与应用包

公共环境和产品使用独立版本。环境定义修改、镜像兼容性及复用规则统一见
[公共环境的版本与复用](docs/development/environment.md#版本与复用)，头文件来源见
[构建材料](docs/development/environment.md#构建材料)。业务原生源码按产品职责维护。
发布相关修改需验证安装器、环境类型检查、归档完整性和当前版本日志，并执行真实离线安装与只读挂载验收。
完整构建、验收和交付顺序见[应用包发布](docs/development/release.md)。

## 提交说明

提交或 Pull Request 应包含：

- 变更目的和行为影响。
- 兼容性、依赖或发布制品变化。
- 已执行的测试及结果。
- 未执行的验证和剩余风险。
- 对应的文档和 Changelog 更新。

问题报告应包含 rx-met 版本、CUDA 变体、GPU 和驱动版本、最小复现步骤及完整错误
信息。提交的日志和复现材料完成敏感信息脱敏，并使用公开地址和示例路径。
