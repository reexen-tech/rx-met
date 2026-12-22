# 0011 统一编译器编码处理与导出入口名称

- 状态：已接受
- 日期：2026-10-20

## 背景

当时，Torch 的 legacy 导出直接写入自身的加性 offset，ONNX 的 legacy 编码却仍使用无符号索引域的 TfEncoding.offset。两者的数值含义不同。如果只复制数值并改字段名，对称 INT8 参数在编译器 JSON 中就会错误地得到 zero_point=-128。两个前端还各自维护了一套处理 dtype、指数和数组的逻辑。

## 决策

两个前端的导出函数统一命名为 `export_onnx_json`，保留各自的调用约定。

- `aimet_torch.rx_export` 沿用原参数和默认值，仍返回两个字符串路径组成的元组。
- `aimet_onnx.rx_ptq` 返回包含 `onnx`、`encodings` 和 `coverage` 的字典。旧接口 `export_onnx_compiler_artifacts` 保留原参数，仍返回字典。

`aimet_common.compiler_encodings` 负责公共编码格式和纯数据校验，不导入 Torch 或 ONNX Runtime。两个前端分别负责导出模型、映射节点和转换各自的量化网格，共用的部分调用公共实现。当时只有 Torch 路径处理 GRU/LSTM 的特殊规则。

两条导出路径交付配套的 ONNX 和编译器 JSON。ONNX 模拟重载所需的端口归属和
评估状态随模型保存，已校准网格从编译器 JSON 读取。

以上记录该决策形成时的接口和分工。后续 ONNX PTQ 已支持独立的 GRU/LSTM 原生适配，
导出接口也加入了 `onnx_shapes` 报告；当前行为见 [ONNX PTQ 编译器产物](../guides/onnx.md)。

## 2026-10-21 零点约定与旧文件迁移

新导出的编译器文件统一采用 `schema_version=4`。普通算子不再沿用旧的加性约定，所有记录都按 `real=scale*(q-zero_point)` 解释零点。

Torch 原生量化器的内部 offset 取反。原始 AIMET 编码使用索引域，按目标整数下界计算 `qmin-offset`。原生 GRU/LSTM 已使用标准零点，保留原值。转换只改变编码的表示方式，实际 scale、整数网格和量化计算都不变。

目标编译器仍要求对称量化。工具保留非对称量化点的实际零点，不会强制归零。格式更新也没有扩大编译器的支持范围。

公共模块根据 schema 版本读取旧文件。文件没有版本号或使用 schema 1/2/3 时，只对普通算子的 `zero_point` 取反，原生 GRU/LSTM 的值保持不变。对 schema 4 重复执行规范化不会改变结果。遇到未知版本时，工具会拒绝加载。

Torch 先规范化编译器编码，再恢复内部网格。原始阶段文件的 additive offset 保持不变。公共模块统一校验普通算子和原生算子的 dtype、数值、数组、整数域及实数范围。循环算子的专用字段和容器仍由算子库维护，独立阶段文件继续使用 schema 3。

## 整数符号与原始编码

支持 INT 和 UINT 后，`aimet_common.quantization_grid.IntegerGrid` 会显式记录 dtype、整数范围、scale 和标准零点。各框架分别记录符号，默认使用 INT。选择对称量化不会改变符号。

公共模块负责转换源 offset 和校验网格，前端负责读写原生量化器。重载普通算子的编译器编码时，工具按 dtype 和实际范围恢复整数域，不从 `is_symmetric` 推断。遇到尚不支持的模式会报错。

Torch 原始 legacy 格式恢复官方的 offset_internal+qmin，携带 offset_domain、signed
和整数范围，INT32 平移使用 int64。普通 RX 导出由显式源元数据转换，旧 RX 目标域
offset 继续保留兼容。ONNX 原始文件保存 signed，严格重载先检查符号冲突。
JSON2 的 `*_signed` 配置与 `*_symmetric` 分别应用，共享量化器的冲突在修改前检测。

## 2026-10-21 端口结构与指数

普通层记录保留源量化器的 `enc_type`。原生算子接口为全部整数记录生成 `n`，将顶层 `input` 和 `output` 统一为端口编号字典。内部量化点的 `output` 继续使用单元素列表。加载端兼容旧列表及缺少 `n` 的文件。

`n` 沿用已有的舍入指数规则，不改变 scale 或实际整数网格。ONNX Po2 工作流要求 scale 和 `n` 严格匹配。Torch 导出仍允许仿射网格，以兼容已有调用。

## 验证

- 等价的 Torch 与 ONNX 网格生成相同的编译器数值字段。
- 覆盖 INT8/16/32、非对称、无符号、单通道和多通道，以及嵌套循环层编码。
- 通过真实 QuantSim 导出检查 clean ONNX、参数零点及新旧入口兼容性。
- 继续执行 PyTorch 图覆盖、量化器缺失及 GRU/LSTM 导出回归。
- 非零零点覆盖全部 UINT8 整数码的实数等价、signed/unsigned 及多位宽网格，
  并验证真实 Torch 导出、新旧版本重载、重复规范化和错误符号拒绝。

非对称和无符号用例只验证本库如何解释网格和编码。部署前还须核对目标编译器的量化限制，并在目标端完成验证。
