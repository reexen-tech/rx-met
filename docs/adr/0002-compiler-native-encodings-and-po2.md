# 输出使用真实 Power-of-2 scale 的编译器 encodings

- 状态：已接受
- 日期：2026-09-01

## 背景

AIMET 原始 encodings 曾用于调试和重载量化模拟器。目标编译器则按节点输入、节点输出和参数组织编码。部署时，量化器实际使用的 scale 必须与 JSON 中的指数 n 一致，即 scale 等于 `1/2^n`。

为了让定点计算中偏置与累加结果使用相同的尺度，Conv、Gemm 和 MatMul 的 bias scale 需满足 `Sb = Sx * Sw`。

## 决策

最终的 `.json` 采用公共编译器格式。`src/aimet_common/compiler_encodings.py` 统一规范和校验字段，各框架负责转换源网格并将编码映射到图中的节点。分工详见[统一编码导出接口](0003-shared-compiler-encodings.md)。

当前标准流程用同次导出的 ONNX 和编译器 JSON 恢复模型，忽略旧 AIMET 编码文件。模拟器重载所需的端口归属信息保存在 ONNX 中。详见[制品说明](../guides/onnx.md#输出)。

Power-of-2 对齐先修改量化器实际使用的 scale，再根据新值计算 `n`。ONNX 默认采用与项目 PyTorch 导出流程相同的 `cover_range` 规则。其他量化器校准完成后，项目的对齐流程会将 Conv、Gemm 和 MatMul 的 bias scale 设为 `Sb = Sx * Sw`。

## 理由

- 编译器和 ONNX 模拟重载共享节点级编码。
- 模拟、导出和部署使用相同的真实 scale，JSON 与实际推理行为保持一致。
- bias scale 从输入和权重 scale 推导，可以明确验证定点计算关系。

## 考虑过的方案

- 直接输出 AIMET 1.0.0/2.0.0 格式，编译器就必须增加对 AIMET 格式的支持，还要扩展节点级规则。
- 如果只在编码里增加 `n`，保留原来的 scale，两者可能表示不同的网格。
- 如果把 Po2 留作可选的后处理步骤，发布的文件可能不满足当时部署端的定点计算要求。

## 影响与限制

- Clean ONNX 和编译器 encodings 必须作为一组制品使用。
- 编译器格式是项目接口；字段或 schema 版本变化需要兼容性说明和回归测试。
- Power-of-2 和 bias 对齐可能改变量化误差，发布验证必须比较 FP32、PTQ、Po2 和
  Clean ONNX 输出。
- 任一量化器缺少节点输入、节点输出或参数映射时，导出立即失败。

使用方法和字段说明见 [`docs/guides/onnx.md`](../guides/onnx.md)。
