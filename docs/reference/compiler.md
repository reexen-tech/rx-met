# 编译器编码规范

编译器读取同一次导出的 `.onnx` 和 `.json`（`schema_version=4`）。如果模型引用外置权重，请一并交付并保留相对路径。当前编译器只支持对称量化，普通激活使用逐张量网格，权重可以逐通道量化。

## 编码格式与验收

### 在 JSON 中查找编码

| 查找对象 | JSON 路径 |
| --- | --- |
| 节点的输入或输出 | `activation_encodings.<节点名>.input.<编号>` 或 `activation_encodings.<节点名>.output.<编号>` |
| 权重、bias 等参数 | `param_encodings.<参数名>` |
| 原生 GRU/LSTM 的门内输出 | `activation_encodings.<节点名>.internal_ops.<算子名>.output[0]`，反向用 `internal_ops_reverse` |

节点的端口编号是从 0 开始的十进制字符串。例如，`doc["activation_encodings"]["fc"]["input"]["0"]` 取出 `fc` 的第一个输入编码。节点名或参数名本身可以包含点号，请按完整名称查找。原生循环层内部的 `output` 是只含一条编码的数组。

### 读取整数网格

普通算子和原生循环层都按 `real = scale * (q - zero_point)` 还原实数。读取整数记录时须保留下列字段。

| 字段 | 含义和要求 |
| --- | --- |
| `bitwidth`、`dtype` | 整数位宽及带位宽的类型，如 `INT8`、`UINT8`。符号由类型决定 |
| `is_symmetric` | 字符串 `"True"` 或 `"False"`。对称网格的零点为 0，非对称网格保留实际零点 |
| `enc_type` | 量化粒度，如 `PER_TENSOR`、`PER_CHANNEL`。仅在对应算子支持时使用逐门或分块编码 |
| `scale`、`zero_point` | 有限正数步长和实数 0 对应的整数码 |
| `n` | 整数指数。Po2 网格满足 `scale = 2^(-n)`。其他网格的指数经过舍入，计算时直接使用 `scale` |
| `real_min`、`real_max` | 将实际整数下限、上限分别代入还原公式得到的端点 |

`scale`、`zero_point`、`n`、`real_min` 和 `real_max` 形状相同。参数编码的这五个字段始终是数组，单通道也不例外。整数范围默认取 dtype 的完整范围，截断时另存 `qmin` 和 `qmax`。ONNX 重载会沿用这一范围。

将 offset 换算为标准零点时，先确认编码来源。Torch 原生量化器的内部 offset 取反即可，即 `-offset`。原始 AIMET 文件和 ONNX 的 `TfEncoding.offset` 使用无符号索引，需计算 `qmin - offset`。例如，对称 INT8 的原始文件中 `offset=-128`、`qmin=-128`，所以 `zero_point=0`。INT32 bias 的换算方法相同。原生 GRU/LSTM 已使用标准零点，无需转换。

原生算子生成量化网格。公共导出函数 `finalize_compiler_encodings` 将循环层端口列表转成按编号索引的字典，规范参数数组，补齐 `n`，并通过 `IntegerGrid` 以双精度计算两个端点。Torch 阶段加载器可迁移旧 schema 1/2/3 记录，循环层加载接口也兼容旧端口列表和缺少 `n` 的文件。ONNX 制品重载和独立验收直接检查磁盘上的 schema 4 文件，不会先补写或迁移字段。

### 独立验收

请在已配置 Python 依赖的源码仓库根目录运行，替换两条制品路径。

```bash
python3 scripts/verify_compiler_artifacts.py \
  --onnx /path/to/model.onnx \
  --encodings /path/to/model.json
```

退出码为 0 且 JSON 报告中 `status="passed"` 表示静态验收通过。`onnx_shapes` 记录张量数、中间张量数和符号维度数。验证失败时退出码为 1，查看 `error` 定位原因。加 `--report check.json` 可保存报告。

独立验收脚本默认要求 Po2，并根据 ONNX 元数据检查已启用的量化器是否都有对应编码。复验早期 ONNX PTQ 模型时，脚本会使用已有的量化器绑定。如果旧文件没有这些记录，脚本仍按计算节点的输入检查覆盖情况。

- `--allow-affine` 允许一般的 affine scale，仍检查 `n` 与 scale 是否相符。
- `--allow-partial` 跳过完整覆盖检查，仍检查已有记录的格式和图映射。若还要允许非 Po2 scale，同时传入两个选项。

验收会拒绝缺失必填字段、重复键、非法端口和与整数网格不符的端点。仅凭最终图无法确认虚拟容器端口时，脚本也会拒绝该记录。静态验收通过后仍须在下游编译器验证执行结果。

对于普通参数，脚本根据 Conv、ConvTranspose、Gemm、MatMul 的已知通道轴或一维参数的长度，核对逐通道编码的数量。无法确定通道轴，或普通参数声明了尚不支持的分块或逐门编码时，检查会失败。原生循环层的参数则按方向和门的打包规则单独校验。

### 双向循环层和继承编码

双向 GRU/LSTM 的 `output["0"]` 只保留正向网格的兼容摘要。两个方向的完整网格分别保存在内部记录中。如果后续操作保持形状且没有重新量化，就可以继续保留两个不同的网格。不能把正向摘要当成整个张量共用的标量网格。

独立的输出 QDQ 或普通计算节点的输入 QDQ 会为消费端建立新网格。严格校验图时，错误的标量声明会被拒绝。 [图处理边界](../explanation/onnx.md)和[形状算子的继承编码](export.md#形状算子的继承编码)说明哪些端口可以沿用上游网格。
