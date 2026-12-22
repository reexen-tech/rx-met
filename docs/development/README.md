# 开发与发布

使用应用包请看[用户文档](../README.md)。修改源码前阅读[贡献说明](../../CONTRIBUTING.md)。

| 任务 | 参考 |
| --- | --- |
| 理解模块与数据流 | [架构](../explanation/architecture.md) · [架构决策](../explanation/architecture.md#13-架构决策) · [Python 包](../../src/README.md) |
| 构建公共环境和原生库 | [环境版本与复用](environment.md) · [AIMET 原生库](native.md) |
| 修改循环层 | [集成与验证](recurrent.md) · [独立算子](../../operators/README.md) · [LSTM 执行规格](../../operators/quant-lstm/docs/README.md) |
| 验证制品和运行回归 | [脚本与 CPU/GPU 对照](../../scripts/README.md) · [测试入口](../../tests/README.md) |
| 构建与交付 | [发布流程](release.md) · [安装模板维护约定](../../packaging/README.md) · [版本记录](../../CHANGELOG.md) |

## 专题与历史

- [网格统一与循环层混合量化的设计背景](../archive/recurrent-design.md)保留推导与备选设计。当前行为见[量化配置](../reference/configuration.md)。
- [分阶段校准验收记录](../archive/staged-validation.md)保留当时的验证条件与结果。当前回归请按测试入口执行。
