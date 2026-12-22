# rx-met

rx-met 是面向 Linux x86_64 CPU 和 NVIDIA GPU 的小模型量化工具包，提供定制 AIMET、
QuantGRU、QuantLSTM 和可复现的 CPU / 多 CUDA 运行环境。CPU 支持校准与 PTQ；浮点训练和 QAT 使用 GPU。

**[Python API](docs/reference/api.md) · [JSON 配置与算子查询](docs/reference/configuration.md) · [用户文档](docs/README.md)**

## 快速开始

首次使用请打开[安装与首次运行](docs/getting-started.md)。用 CPU 或 CUDA 应用包即可导出一对 `demo.onnx` 和 `demo.json`，无需下载训练数据。

## 接入自己的模型

| 任务 | 文档 |
| --- | --- |
| PyTorch 浮点模型校准、PTQ、CUDA QAT | [PyTorch 接入](docs/guides/pytorch.md) · [替换 GRU 和 LSTM](docs/guides/recurrent.md) |
| 已有 ONNX 和校准样本 | [ONNX PTQ](docs/guides/onnx.md) |
| 查看输出、交付编译器或恢复训练 | [运行报告](docs/reference/runtime.md) · [导出与恢复](docs/reference/export.md) |
| 跑完整模型、评估精度 | [KWS 与 ONNX 示例](examples/README.md) |

源码构建、测试、架构和发布见[开发文档](docs/development/README.md)。

## 仓库结构

| 目录 | 职责 |
| --- | --- |
| [`src/`](src/README.md) | `aimet_common`、`aimet_onnx` 和 `aimet_torch` Python 包 |
| [`native/`](native/README.md) | AIMET C++/CUDA 原生运行库和 ONNX Runtime custom op |
| [`operators/`](operators/README.md) | QuantGRU、QuantLSTM 量化替换算子 |
| [`examples/`](examples/README.md) | PyTorch KWS 和 ONNX PTQ 示例 |
| [`docker/`](docker/README.md)、[`scripts/`](scripts/README.md) | 环境镜像、依赖锁、构建和发布命令 |
| [`docs/`](docs/README.md) | 用户指南、API 和配置参考 |
| [`tests/`](tests/README.md) | 项目回归测试与真实数据验收入口 |

## 贡献与反馈

- 开发环境、测试和提交要求见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- 公开版本和兼容性变化记录在 [CHANGELOG.md](CHANGELOG.md)。

## 许可证

[BSD-3-Clause](LICENSE)

Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
