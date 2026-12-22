# 使用独立的 ONNX PTQ 编译器适配器

- 状态：已接受
- 日期：2026-09-01

## 背景

`src/aimet_torch/rx_export` 原本为 `aimet_torch` QuantSim、单输入模型和特定的 GRU 导出规则设计。已有 ONNX 模型可以直接从图中读取节点和张量。如果沿用 PyTorch 导出流程，ONNX PTQ 就必须同时处理 PyTorch 的节点命名和 GRU 专用规则。

当时的 ONNX PTQ 流程还要求保留原模型的输入输出约定，并同时生成 Clean ONNX、AIMET 原始编码和编译器编码。

## 决策

为已有的 ONNX 模型单独实现适配器 `src/aimet_onnx/rx_ptq`。它直接读取 ONNX 图，负责校准、Power-of-2 对齐、转换编译器编码格式和导出文件。

## 理由与取舍

相比扩展 PyTorch 导出器，独立适配器可以直接按原图映射张量、节点端口和参数，保留模型的输入输出约定。两个前端各自处理图语义，复用相同的量化配置和 `aimet_common` 中的 Power-of-2 算法。

当时沿用 AIMET 2.17 的原生运行库。升级 AIMET 会同时影响 Python 与原生库之间的 ABI、构建流程和编码行为，需要另行决策。

## 影响与限制

- PyTorch 导出和 ONNX PTQ 是两个公开入口，需要分别测试。
- ONNX 流程适用于 PTQ；QAT 使用 PyTorch 流程。
- 适配器输出必须通过 Clean ONNX 重载、编译器覆盖率和孤立键检查。

当前导出的文件及用途见 [ONNX PTQ 输出](../guides/onnx.md#输出)。
