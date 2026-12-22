# 开发与发布

要构建、修改或发布 rx-met，请先阅读[贡献说明](../../CONTRIBUTING.md)，再按任务选择下表中的文档。如果只需安装已有的应用包，请看[用户文档](../README.md)。

| 任务 | 参考 |
| --- | --- |
| 了解各模块怎样传递模型和量化参数 | [架构](../explanation/architecture.md) · [架构决策](../explanation/architecture.md#13-架构决策) · [Python 包](../../src/README.md) |
| 构建公共环境和原生库 | [环境版本与复用](environment.md) · [AIMET 原生库](native.md) |
| 修改 GRU 或 LSTM 的实现 | [集成与验证](recurrent.md) · [独立算子](../../operators/README.md) · [LSTM 执行规格](../../operators/quant-lstm/docs/README.md) |
| 核对导出文件，运行回归测试 | [脚本与 CPU/GPU 对照](../../scripts/README.md) · [测试入口](../../tests/README.md) |
| 构建并交付应用包 | [发布流程](release.md) · [安装模板维护约定](../../packaging/README.md) · [版本记录](../../CHANGELOG.md) |

## 专题与历史

- [网格统一与循环层混合量化的设计背景](../archive/recurrent-design.md)记录了当时的推导和备选方案。要确认当前版本支持哪些设置，请查[量化配置](../reference/configuration.md)。
- [分阶段校准验收记录](../archive/staged-validation.md)列出了当时的测试条件和结果。验证当前版本时，请按上表中的测试说明运行回归测试。
