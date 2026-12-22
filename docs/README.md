# rx-met 用户文档

**[安装并导出第一个模型](getting-started.md)** · **[Python API](reference/api.md)** · **[量化 JSON 配置](reference/quant_config.md)** · [目录结构](#目录结构)

已进入容器？用[最小示例](getting-started.md#运行最小示例)检查环境，无需下载模型或数据。想调整位宽，可以直接运行[配置示例](reference/quant_config.md#基础配置)，核对哪条规则生效。

## 接入模型

| 手头的模型或数据 | 阅读入口 |
| --- | --- |
| Speech Commands 数据、KWS 检查点或随包示例 | [运行示例](../examples/README.md) |
| PyTorch 模型和浮点权重 | [校准、PTQ、QAT 和分阶段训练](guides/pytorch.md) |
| 含 GRU 或 LSTM 的 PyTorch 模型 | [替换循环层并加载权重](guides/recurrent.md) |
| 已有 ONNX 和校准样本 | [用 Python API 配置、校准、导出和重载](guides/onnx.md) |

## 核对结果

| 要解决的问题 | 阅读入口 |
| --- | --- |
| 配置生效了吗？哪里能查到报错？ | [运行目录与逐算子报告](reference/runtime.md) |
| 部署要交付哪些文件？怎样从检查点恢复训练？ | [导出与恢复](reference/export.md) |
| 编译器怎么读取和校验量化参数？ | [编译器编码规范](reference/compiler.md) |
| 为什么全连接层只量化一次输出？分支怎样共享输入？ | [ONNX 图处理](explanation/onnx.md) |
| 相邻层如何共享量化网格？循环层如何处理状态与偏置？ | [量化原理](explanation/quantization.md) |

## 目录结构

```text
docs/
├── README.md          按任务查找文档
├── getting-started.md 安装、首次运行和常见问题
├── guides/            接入 PyTorch、ONNX 模型，替换 GRU 和 LSTM
├── reference/         查 Python API、JSON 配置、运行记录、导出与编码格式
├── explanation/       理解量化原理、ONNX 图处理和系统架构
├── development/       构建环境与原生库、维护循环层、发布应用包
└── adr/               查阅架构决策、备选方案和取舍依据
```

应用包包含本页、安装指南、`guides/`、`reference/` 以及 `explanation/` 中的量化原理和 ONNX 图处理说明。系统架构（`explanation/architecture.md`）、`development/` 和 `adr/` 仅在源码仓库中提供，开发入口见仓库根目录的 `CONTRIBUTING.md`。
