# 输出使用真实 Power-of-2 scale 的编译器 encodings

- 状态：已接受
- 日期：2026-09-01

## 背景

AIMET 原始 encodings 曾用于调试和重载量化模拟器。当时的目标编译器按节点输入、节点输出和参数组织编码，要求量化器实际使用的 scale 与 JSON 中的指数 `n` 满足 `scale = 2^(-n)`。

为了让定点计算中偏置与累加结果使用相同的尺度，Conv、Gemm 和 MatMul 的 bias scale 需满足 `Sb = Sx * Sw`。

## 决策

最终的 `.json` 采用公共编译器格式。`src/aimet_common/compiler_encodings.py` 统一规范和校验字段，各框架负责转换源网格并将编码映射到图中的节点。分工详见[统一编码导出接口](0011-shared-compiler-encodings.md)。

Power-of-2 对齐先修改量化器实际使用的 scale，再根据新值计算 `n`。ONNX 与 PyTorch 默认都采用 `cover_range`。最后用输入和权重的最终 scale 计算 bias scale。

## 理由

- 编译器和 ONNX 模拟重载共享节点级编码。
- 模拟、导出和部署使用相同的真实 scale，JSON 与实际推理行为保持一致。
- bias scale 从输入和权重 scale 推导，可以明确验证定点计算关系。

## 考虑过的方案

- 直接输出 AIMET 1.0.0/2.0.0 格式，编译器就必须增加对 AIMET 格式的支持，还要扩展节点级规则。
- 如果只在编码里增加 `n`，保留原来的 scale，两者可能表示不同的网格。
- 如果把 Po2 留作可选的后处理步骤，发布的文件可能不满足当时部署端的定点计算要求。

## 当时的发布要求

- Clean ONNX 和编译器 encodings 必须作为一组制品使用。
- 编译器格式是项目接口；字段或 schema 版本变化需要兼容性说明和回归测试。
- Power-of-2 和 bias 对齐可能改变量化误差，发布验证必须比较 FP32、PTQ、Po2 和
  Clean ONNX 输出。
- 已启用的量化器缺少节点输入、节点输出或参数映射时，导出失败。

## 现行 ONNX PTQ

`run_onnx_ptq()` 可分别关闭两项对齐。部署前需确认目标编译器支持所选网格。

- `enable_po2=False` 保留仿射网格。非 Po2 编码的 `n` 只是舍入后的指数，实际网格以 [`scale`](../reference/compiler.md) 为准。
- `align_bias_scale=False` 保留独立的 bias 网格。启用对齐时，即使关闭 Po2，仍按 `Sb = Sx * Sw` 计算。

重载使用[同次导出的 ONNX 和编译器 JSON](../guides/onnx.md#输出)。端口归属保存在 ONNX 中，旧 AIMET 编码文件不参与重载。
