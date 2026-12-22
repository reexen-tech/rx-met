# rx-met 用户文档

| 要做的事 | 打开这篇 |
| --- | --- |
| 选择 CPU 或 CUDA 包，安装、启动并验证第一次导出 | [安装与首次运行](getting-started.md) |
| 查 PyTorch 和 ONNX 的函数签名、输入、返回值和调用顺序 | [Python API](reference/api.md) |
| 编写或迁移 JSON，查字段与算子名，核对位宽是否生效 | [量化 JSON 配置](reference/configuration.md) |
| 用随包脚本运行 KWS 或 ONNX 示例，准备数据并评估精度 | [运行示例](../examples/README.md) |
| 在自己的 PyTorch 项目中做 PTQ、QAT 或分阶段训练 | [PyTorch 模型量化](guides/pytorch.md) |
| 替换模型中的 GRU 或 LSTM，加载已有权重 | [循环层接入](guides/recurrent.md) |
| 量化已有 ONNX，准备校准样本并验证结果 | [ONNX PTQ](guides/onnx.md) |
| 查日志、输出目录、配置快照和诊断报告 | [运行记录](reference/runtime.md) |
| 交付部署文件、保存训练检查点或重载量化状态 | [导出与恢复](reference/export.md) |
| 在编译器里解析和校验编码 JSON | [编译器编码规范](reference/compiler.md) |

## 理解计算规则

- [ONNX 图处理](explanation/onnx.md)说明全连接量化边界、共享输入和复合算子的处理。
- [Bias 编码](explanation/bias.md)解释普通层和循环层的差异、训练余量和部署检查。
