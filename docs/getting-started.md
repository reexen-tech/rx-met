# 安装并运行第一次量化

使用与运行设备匹配的应用包和 runtime。安装完成后直接[运行第一个模型](#运行最小示例)，或查[用户文档](README.md)。

## 支持平台与版本要求

runtime 提供一个 CPU 变体和三个 CUDA 变体，均面向 Linux x86_64。
CPU 支持校准与 PTQ；浮点训练和 QAT 使用 CUDA。各变体的依赖如下：

| 镜像变体 | 系统 / Python | CUDA | PyTorch | ONNX Runtime | 严格最低 NVIDIA Driver |
|------|------|------|------|------|------|
| `cpu` | Ubuntu 22.04 / 3.10 | 无 | 2.9.1 CPU | 1.23.2 CPU | 无 |
| `cu118` | Ubuntu 22.04 / 3.10 | 11.8 | 2.7.1 | 1.20.1 | 520.61.05 |
| `cu126` | Ubuntu 22.04 / 3.10 | 12.6 | 2.8.0 | 1.23.2 | 560.35.05 |
| `cu130` | Ubuntu 24.04 / 3.12 | 13.0 | 2.10.0 | 1.27.0 | 580.126.20 |

宿主机需要 Bash、GNU coreutils、GNU findutils、`flock`（util-linux），以及通过 Unix socket
访问本机 daemon 的 Docker CLI；安装器不支持远程 Docker context 或 TCP/SSH
`DOCKER_HOST`。加载 runtime 归档时还需要 `gzip`，在线下载归档时另需 `curl`。
离线安装不需要宿主机 Python 或编译器。
CUDA 变体还需要 NVIDIA Driver 和 NVIDIA Container Toolkit。
CUDA 镜像已经包含对应版本的 CUDA 运行环境，变体由宿主机驱动版本和 GPU 计算能力共同决定；宿主机
`nvcc --version` 显示本地 CUDA Toolkit 版本。`cu130` 包含 `sm_120` 目标；
实验性 ExportedProgram API 适用于 `cu126` 和 `cu130`，与本指南所用的 legacy ONNX
导出接口不同；普通量化流程无需使用它。

CPU runtime 安装 `onnxruntime`，CUDA runtime 安装 `onnxruntime-gpu`；QuantGRU 和
QuantLSTM 来自挂载的应用安装目录。ONNX PTQ 示例默认要求 `CUDAExecutionProvider`，
使用 CPU 时显式指定 `--device cpu`。
应用包的 `manifest.json` 记录当前变体的依赖与 GPU 架构。
含 GRU 或 LSTM 的 ONNX 模型需要匹配的算子和 ONNX Runtime，见
[原生循环层运行时要求](guides/onnx.md#gru--lstm-原生适配)。

---

## 加载并启动镜像

在宿主机解压所选应用包，进入解压目录后执行 `install.sh`。本机 Docker 已有匹配镜像时，
安装器会复用它。首次离线安装且缺少镜像时，将 `rx-quant-env-<环境版本>/` 公共运行环境
目录与存放应用包的 `rx-met-v<版本>/` 产品目录平级放置，或通过 `--runtime-image FILE`
指定镜像归档。

```bash
./install.sh
```

安装器打印应用目录和公共环境版本标签。先在宿主机创建可写工作目录，再将实际路径和镜像标签填入以下命令。
只跑[最小示例](#运行最小示例)时，删去挂载 `/models` 和 `/datasets` 的两行。使用 CPU 包时还需去掉 `--gpus device=0`。

```bash
RUNTIME_IMAGE='替换为安装器启动命令中的镜像版本标签'
docker run --gpus device=0 --rm -it --pull=never \
  --shm-size=2g \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e USER="$(id -un)" \
  -e LOGNAME="$(id -un)" \
  -e PYTHONPATH=/opt/rx-met/python \
  -v /path/to/installed-version:/opt/rx-met:ro \
  -v /path/to/workspace:/workspace \
  -v /path/to/models:/models:ro \
  -v /path/to/datasets:/datasets:ro \
  -w /workspace \
  "$RUNTIME_IMAGE" bash
```

模型和数据以 `:ro` 挂载；应用目录也保持只读，工作目录用于保存代码和输出。
容器身份由 `--user` 指定，`USER` 和 `LOGNAME` 用于初始化 PyTorch 缓存目录。
若 CIFS/NFS 数据需要额外的组权限，可在同一条 Docker 命令中加入
`--group-add "$(stat -c '%g' /path/to/datasets)"`，让非 root 容器继承数据目录的组权限。

验证环境：

```bash
python3 -c "import torch, aimet_torch, aimet_onnx, quant_gru, quant_lstm; print(torch.__version__, torch.version.cuda)"
```

命令退出码为 0，并打印与所选镜像匹配的 PyTorch 和 CUDA 版本，即表示基础环境可用；
CPU runtime 的 CUDA 版本打印为 `None`。runtime 提供第三方依赖，应用挂载提供项目包。

## 运行最小示例

在容器的可写目录 `/workspace` 里运行。下面的 PyTorch 例子直接创建一个线性层，在 CPU 上校准，不需要模型文件、训练或下载数据。
随机输入只用于验证接口。正式校准请使用与部署前处理一致的代表性数据。

```bash
python3 - <<'PY'
import torch
from aimet_torch import rx_quant as rx

torch.manual_seed(7)
model = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval()
samples = [torch.randn(1, 4) for _ in range(8)]
sim = rx.QuantizationSimModel(model, samples[0])
sim.model.eval()
report = rx.compute_encodings(sim, samples)
print(report["calibration"], report["stages"])

sim.model.cpu().eval()
files = rx.export_onnx_json(sim, output_dir="output", filename_prefix="demo")
for key in ("onnx", "encodings"):
    path = files[key]
    assert path.is_file() and path.stat().st_size > 0
    print(key, path)
PY
```

若导入 `rx_quant` 时报错，先确认容器挂载了与本文档同版本的应用目录，并检查 `PYTHONPATH` 是否包含 `/opt/rx-met/python`。

### 怎样判断成功

校准报告应显示 8 个批次。最后两行给出 `demo.onnx` 与 `demo.json` 的实际路径。
将同一次导出的两个文件一起交给编译器。需要重载或继续训练时，另看[权重与编码恢复](reference/export.md#权重和编码恢复)。

## 运行完整示例

在容器内将示例复制到可写工作目录；已按发布包 README 在宿主机复制过示例时，直接进入
`/workspace`。以下路径与[示例说明](../examples/README.md)一致：

```bash
cp -a /opt/rx-met/examples /workspace/
cd /workspace
```

| 任务 | 输入与运行说明 |
| --- | --- |
| CUDA 上运行完整 KWS GRU/LSTM 流程 | [KWS 示例](../examples/README.md#kwsgru--lstm)，需要 Speech Commands v0.02 |
| CPU/CUDA 上只做 KWS 校准与 PTQ | [固定检查点 PTQ](../examples/README.md#从浮点检查点运行-ptq)，需要同类型浮点检查点及数据 |
| 对已有模型运行 ONNX PTQ | [量化已有 ONNX 模型](../examples/README.md#onnx-ptq量化已有模型)，准备静态 ONNX 和匹配的校准样本 |

KWS 默认浮点训练和 QAT 各 1 epoch，用于学习流程，不能据此推断充分训练后的精度。
示例重载产物并运行验证数据。KWS 示例还比较恢复前后的输出。 [运行目录与日志](reference/runtime.md)

## 常见问题（FAQ）

以下条目适用于当前应用包与其匹配的公共 runtime。

### 镜像和运行环境

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `import quant_gru` 失败 | 应用挂载或 Python 搜索路径不正确 | 按应用包 README 检查只读挂载与 PYTHONPATH，并运行 install.sh 自检 |
| `libpymo` 或 QuantGRU 报 CUDA 动态库缺失 | 镜像归档损坏，或容器中的 Torch/CUDA 包被替换 | 执行 `python3 -m pip check`，使用应用包指定的公共 runtime 并保留其固定 Torch/CUDA 依赖 |
| CUDA runtime 中 `torch.cuda.is_available()` 为 `False` | 容器缺少 GPU 映射，或宿主机驱动、Container Toolkit 异常 | 检查 `--gpus all`、宿主机 `nvidia-smi` 和 Container Toolkit，再确认镜像变体满足驱动要求；CPU runtime 返回 `False` 为正常情况 |

### PyTorch 量化和重载

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 重载后精度与训练侧差异大 | 重建 QuantSim 使用了不同的模型预处理或量化配置 | 使用与训练侧相同的 `prepare_model` 参数、配置、默认位宽和量化方案 |
| `load_state_dict` 报缺失或多余键 | 模型结构、准备方式或检查点类型不匹配 | KWS 检查点保存主权重；先用相同网络类型和准备方式严格加载，再创建 QuantSim 并加载 encodings。不要用 `strict=False` 隐藏结构差异 |
| 报量化参数未初始化 | 校准未覆盖已启用量化器，或加载时名称未匹配 | 检查校准数据路径和前向覆盖范围，并核对模型结构与配置文件 |

### ONNX PTQ

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 找不到 `CUDAExecutionProvider` | 选用了 CPU runtime，或 CUDA 运行环境不兼容 | CPU PTQ 使用 `--device cpu`；CUDA PTQ 检查匹配的 runtime 和宿主机驱动 |
| 校准样本无法加载 | NPY/NPZ 的输入名、shape、dtype 或数值不符合模型要求 | 按 [ONNX 输入要求](guides/onnx.md#量化自己的-onnx-模型)生成数据；多输入推荐每份样本保存一个以完整输入名为键的 NPZ |

---

## 卸载与回滚

应用安装到独立版本目录。升级时挂载新目录并使用 manifest 指定的 runtime 启动新容器；
回滚时恢复旧目录与其匹配的 runtime。保留仍被容器使用的版本目录。
工作目录、数据和输出通过独立挂载保存。
