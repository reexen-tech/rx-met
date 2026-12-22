# 编译器编码规范

[部署文件和外置权重](../guides/onnx.md#输出) · [图处理边界](../explanation/onnx.md) · [PyTorch 与 ONNX 的继承差异](export.md#形状算子的继承编码)

## 编码格式与验收

编译器编码使用 `schema_version=4`。普通算子和原生 GRU/LSTM 都按 `real = scale * (q - zero_point)` 还原实数。因此，`zero_point` 就是实数 0 对应的整数码。公共网格 `aimet_common.quantization_grid.IntegerGrid` 分别记录 dtype、实际的 qmin/qmax、scale 和标准零点。整数是否带符号由 dtype 指定，不能从对称性推断。

将 offset 换算为标准零点时，先确认编码来源。Torch 原生量化器的内部 offset 取反即可，即 `-offset`。原始 AIMET 文件和 ONNX 的 `TfEncoding.offset` 使用无符号索引，需计算 `qmin - offset`。例如，对称 INT8 的原始文件中 `offset=-128`、`qmin=-128`，所以 `zero_point=0`。INT32 bias 的换算方法相同。原生 GRU/LSTM 已使用标准零点，无需转换。

非对称量化须保留实际零点，不能一律置零。无符号编码要明确写出 UINT8 等 dtype。编码格式可以表达这些设置，但当前编译器仍只支持对称量化。交给编译器的配置应保持对称。

schema 4 使用减性 `zero_point`。用 ONNX 和配套 JSON 重载模型时，加载器根据 JSON 中的 `dtype`、`scale` 和 `zero_point` 恢复量化网格。如果只用到了整数范围的一部分，`qmin` 和 `qmax` 记录实际截断范围，重载时仍沿用这个范围。Torch 加载阶段编码时，可以按版本迁移旧 schema 1/2/3 的记录。

参数编码的通道字段始终是数组，单通道也不例外。普通算子和原生 GRU/LSTM 的整数记录都包含 `enc_type` 与 `n`。`n` 和 scale 的形状相同。Po2 网格满足 `scale = 2^(-n)`。对于非 Po2 网格，`n` 只是舍入后的指数，应以 scale 确定实际网格。

顶层 `input/output` 是以端口编号为键的字典，如 `{"0": {...}}`。原生 GRU/LSTM 的 `internal_ops` 和 `internal_ops_reverse` 仍采用 `算子名 -> output -> [encoding]`。算子库负责生成网格和字段，通用层不会改写它们。循环层加载接口仍能读取旧端口列表和缺少 n 的文件。

导出时，公共函数 `finalize_compiler_encodings` 按 `IntegerGrid` 的 double 精度计算 real_min/max。ONNX 重载和静态验收都直接读取磁盘上的 JSON，要求文件已经符合 schema 4。验收程序不会先迁移或补写字段。缺失字段、重复键、非法端口或不符合整数网格公式的端点都会导致验收失败。

在已配置 Python 依赖的源码仓库根目录运行：

```bash
python3 scripts/verify_compiler_artifacts.py \
  --onnx /path/to/model.onnx \
  --encodings /path/to/model.json
```

独立验收脚本默认要求 Po2，并根据 ONNX 元数据检查已启用的量化器是否都有对应编码。复验早期 ONNX PTQ 模型时，脚本会使用已有的量化器绑定。如果旧文件没有这些记录，脚本仍按计算节点的输入检查覆盖情况。

验证一般的 affine 编码时，请加上 `--allow-affine`。如果只需检查已有编码的格式及其在图中的归属，请使用 `--allow-partial`。

脚本只读取导出文件，无法访问运行中模型的来源信息。如果仅凭最终图无法确认虚拟容器的端口，脚本会拒绝该记录。通过这项检查只能说明文件格式和图映射符合要求，仍需在下游编译器中验证实际执行结果。

对于普通参数，脚本根据 Conv、ConvTranspose、Gemm、MatMul 的已知通道轴或一维参数的长度，核对逐通道编码的数量。无法确定通道轴，或普通参数声明了尚不支持的分块或逐门编码时，检查会失败。原生循环层的参数则按方向和门的打包规则单独校验。

双向 GRU/LSTM 的 `output[0]` 只保留正向网格的兼容摘要。两个方向的完整网格分别保存在内部记录中。如果后续操作保持形状且没有重新量化，就可以继续保留两个不同的网格。不能把正向摘要当成整个张量共用的标量网格。

独立的输出 QDQ 或普通计算节点的输入 QDQ 会为消费端建立新网格。严格校验图时，错误的标量声明会被拒绝。

`onnx_shapes` 报告记录张量数、中间张量数及符号维度数。
