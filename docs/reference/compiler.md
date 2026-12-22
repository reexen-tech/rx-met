# 编译器编码规范

[部署文件和外置权重](../guides/onnx.md#输出) · [图处理边界](../explanation/onnx.md) · [PyTorch 与 ONNX 的继承差异](export.md#形状算子的继承编码)

## 编码格式与验收

编译器 encodings 使用 `schema_version=4`，普通算子和原生 GRU/LSTM 均采用标准零点：
`real = scale * (q - zero_point)`，即实数 0 对应的整数码为 `zero_point`。
公共网格由 `aimet_common.quantization_grid.IntegerGrid` 表示，显式记录 dtype、
实际 qmin/qmax、scale 与标准零点，不按对称性选择整数符号。
Torch 原生量化器内部 offset 转为 `-offset`；原始 AIMET 文件和 ONNX 的
`TfEncoding.offset` 属于无符号索引域，转为 `qmin - offset`。
例如对称 INT8 的原始文件 `offset=-128` 与 `qmin=-128`
得到 `zero_point=0`，INT32 bias 同理。原生 GRU/LSTM 已使用标准零点，保持原值。
非对称量化保留实际零点，不能统一置零；无符号编码使用 `UINT8` 等明确 dtype。
当前编译器只支持对称量化，输入编译器的配置应保持对称；此修正不扩大编译器的量化支持范围。

schema 4 使用减性 `zero_point`。ONNX 二文件重载根据正式 JSON 的 `dtype`、
`scale` 和 `zero_point` 恢复网格。非完整整数范围由 `qmin`、`qmax` 保存，
重载时沿用实际截断范围。Torch 的阶段编码加载可按版本迁移旧 schema 1/2/3 的记录。
参数编码的通道字段统一为数组，单通道也保留数组结构。
普通算子和原生 GRU/LSTM 的整数记录均包含 `enc_type` 与 `n`，n 的形状与 scale 一致。
Po2 scale 满足 `scale = 2^(-n)`；非 Po2 scale 的 n 是舍入指数，实际网格以 scale 为准。
顶层 `input/output` 使用端口编号字典，如 `{"0": {...}}`。原生 GRU/LSTM 的
`internal_ops` 和 `internal_ops_reverse` 仍采用 `算子名 -> output -> [encoding]`，
其网格及字段由算子库生成，不由通用层重写。循环层加载接口兼容旧端口列表及缺少 n 的文件。

新产物验收直接读取保存的 schema v4 JSON，拒绝缺失字段、重复键、非法端口和
不符合整数网格公式的端点，不先迁移或补写。导出端使用公共
`finalize_compiler_encodings` 按 `IntegerGrid` 的 double 精度计算 real_min/max；
该函数用于导出。ONNX 重载和静态验收都要求磁盘上的 JSON 已符合 schema 4。

在已配置 Python 依赖的源码仓库根目录运行：

```bash
python3 scripts/verify_compiler_artifacts.py \
  --onnx /path/to/model.onnx \
  --encodings /path/to/model.json
```

独立验收脚本默认要求 Po2，并按 ONNX metadata 核对已启用编码的覆盖。早期 ONNX PTQ
制品可用已有的量化器绑定复验。缺少这些记录的历史制品沿用计算输入覆盖检查。
验证一般 affine 产物时追加 `--allow-affine`。
仅验证现有编码记录的 schema 和图归属时使用 `--allow-partial`。
独立脚本没有 live 模型来源信息，遇到无法从最终图证明端口的虚拟容器会明确拒绝。
它验证文件契约和图映射，不代替下游编译器执行验证。

普通参数的逐通道数量按 Conv、ConvTranspose、Gemm、MatMul 的已知通道轴或一维
参数长度验证；无法确定轴及尚未支持的普通分块/逐门声明会明确拒绝，不通过维度猜测放行。
原生循环参数采用自身的方向和 gate 打包规则单独验证。

双向 GRU/LSTM 的 `output[0]` 是 forward 兼容摘要，完整方向网格保存在各自的内部记录。
两个方向不同的网格可随未重新量化的保形路径保留，不能把摘要传播为整张张量的标量网格。
独立的输出 QDQ 或普通计算输入 QDQ 会建立新的消费端网格；严格图验收会拒绝错误的标量声明。

`onnx_shapes` 报告记录张量数、中间张量数及符号维度数。
