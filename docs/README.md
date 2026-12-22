# rx-met 用户文档

| 我想做什么 | 对应文档 |
| --- | --- |
| 安装 CPU 或 CUDA 版，启动容器并检查首次导出的文件 | [安装与首次运行](getting-started.md) |
| 查 PyTorch 和 ONNX 接口的调用顺序、参数和返回值 | [Python API](reference/api.md) |
| 查算子名和字段，编写或迁移 JSON 配置，核对实际位宽 | [量化 JSON 配置](reference/configuration.md) |
| 准备数据，运行随包的 KWS 或 ONNX 示例并评估精度 | [运行示例](../examples/README.md) |
| 在自己的 PyTorch 项目中做 PTQ、QAT 或分阶段训练 | [PyTorch 模型量化](guides/pytorch.md) |
| 替换模型中的 GRU 或 LSTM，加载已有权重 | [循环层接入](guides/recurrent.md) |
| 用校准样本量化已有的 ONNX 模型并验证结果 | [用 Python API 配置、校准、导出和重载](guides/onnx.md) |
| 查日志、输出目录、配置快照和诊断报告 | [运行记录](reference/runtime.md) |
| 准备部署文件，或从检查点恢复量化状态并继续训练 | [导出与恢复](reference/export.md) |
| 在编译器里解析和校验编码 JSON | [编译器编码规范](reference/compiler.md) |

## 理解计算规则

- [ONNX 图处理](explanation/onnx.md)说明全连接层在哪一步量化，以及多个算子共用输入时如何确定各自的量化参数。
- [Bias 编码](explanation/bias.md)解释普通层和循环层如何量化偏置、训练时为什么要为偏置预留取值范围，以及部署前要检查哪些条件。
