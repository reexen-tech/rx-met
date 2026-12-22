# 安装并运行第一次量化

首次安装时，请根据设备选择应用包和配套的运行环境（runtime）。如果已经进入装有 rx-met 的容器，可以直接[运行最小示例](#运行最小示例)。其他任务见[用户文档](README.md)。

## 支持平台与版本要求

rx-met 支持 Linux x86_64。只做校准和训练后量化（PTQ）可以选 CPU 版。要训练浮点模型或做量化感知训练（QAT），请选择与 GPU 和驱动匹配的 CUDA 版。

| 镜像变体 | 系统 / Python | CUDA | PyTorch | ONNX Runtime | 最低 NVIDIA 驱动版本 |
|------|------|------|------|------|------|
| `cpu` | Ubuntu 22.04 / 3.10 | 无 | 2.9.1 CPU | 1.23.2 CPU | 无 |
| `cu118` | Ubuntu 22.04 / 3.10 | 11.8 | 2.7.1 | 1.20.1 | 520.61.05 |
| `cu126` | Ubuntu 22.04 / 3.10 | 12.6 | 2.8.0 | 1.23.2 | 560.35.05 |
| `cu130` | Ubuntu 24.04 / 3.12 | 13.0 | 2.10.0 | 1.27.0 | 580.126.20 |

宿主机需要 Bash、GNU coreutils、GNU findutils、`flock`（util-linux）和 Docker CLI。安装器通过 Unix socket 连接本机 Docker 服务，不支持远程 Docker context，也不支持通过 TCP 或 SSH 设置的 `DOCKER_HOST`。

加载 runtime 归档需要 `gzip`。如果要在线下载归档，还需要 `curl`。离线安装无需在宿主机上安装 Python 或编译器。

使用 CUDA 版时，宿主机还需安装 NVIDIA 驱动和 NVIDIA Container Toolkit。镜像已包含 CUDA 运行环境，因此选镜像时要核对宿主机的驱动版本和 GPU 计算能力。`nvcc --version` 只能告诉你本地 CUDA Toolkit 的版本。`cu130` 包含 `sm_120` 目标。

本指南使用传统的 ONNX 导出接口。`cu126` 和 `cu130` 还提供实验性的 ExportedProgram API，普通量化流程无需使用它。

CPU 镜像提供 `onnxruntime`，CUDA 镜像提供 `onnxruntime-gpu`。QuantGRU 和 QuantLSTM 则从挂载的应用目录加载。应用包中的 `manifest.json` 列出了依赖版本和支持的 GPU 架构。

ONNX PTQ 示例默认使用 `CUDAExecutionProvider`。在 CPU 上运行时，请加上 `--device cpu`。如果模型含有 GRU 或 LSTM，算子还须与 ONNX Runtime 匹配，详见[原生循环层运行时要求](guides/onnx.md#gru--lstm-原生适配)。

---

## 加载并启动镜像

在宿主机上解压应用包，进入解压目录。安装器会优先复用本机 Docker 中已有的匹配镜像。

如果本机没有匹配镜像，又要离线安装，请把公共运行环境目录 `rx-quant-env-<环境版本>/` 与产品目录 `rx-met-v<版本>/` 放在同一父目录下。也可以在下面的安装命令后加上 `--runtime-image FILE`，直接指定镜像归档。

```bash
./install.sh
```

安装完成后，记下安装器打印的应用目录和镜像标签。在宿主机上创建一个可写的工作目录，将下面命令中的示例路径和镜像标签换成实际值。

如果只运行[最小示例](#运行最小示例)，可以删去挂载 `/models` 和 `/datasets` 的两行。使用 CPU 包时还需去掉 `--gpus device=0`。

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

应用、模型和数据目录都以 `:ro` 只读挂载。请把代码和输出放在可写的工作目录中。`--user` 指定容器内的用户身份，PyTorch 使用 `USER` 和 `LOGNAME` 初始化缓存目录。

如果访问 CIFS 或 NFS 上的数据需要额外的用户组权限，可在同一条 Docker 命令中加入 `--group-add "$(stat -c '%g' /path/to/datasets)"`，让容器内的非 root 用户也能以数据目录所属组的身份访问文件。

进入容器后，用下面的命令检查 Python 能否加载项目包和依赖。

```bash
python3 -c "import torch, aimet_torch, aimet_onnx, quant_gru, quant_lstm; print(torch.__version__, torch.version.cuda)"
```

命令正常退出且输出的版本与所选镜像一致，说明基础环境可用。CPU 版的 CUDA 版本显示为 `None`。如果导入失败，请分别检查提供第三方依赖的 runtime 和挂载到容器的应用目录。

## 运行最小示例

在容器的 `/workspace` 目录运行以下命令。示例创建一个 PyTorch 线性层，在 CPU 上用随机输入校准并导出模型，无需训练或下载数据。

随机输入只能用来检查接口。正式校准时，请选用能代表实际输入分布的样本，并按部署时的方式预处理。

```bash
python3 - <<'PY'
import torch
from aimet_torch import rx_quant as rx

torch.manual_seed(7)
model = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval()
samples = [torch.randn(1, 4) for _ in range(8)]
sim = rx.QuantizationSimModel(
    model, samples[0], base_config_file="/opt/rx-met/examples/config/base_config.json",
)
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

校准报告应显示 8 个批次。最后两行会打印 `demo.onnx` 和 `demo.json` 的实际路径。部署时，请把这次导出的两个文件一起交给编译器。要重载模型或继续训练，请看[权重与编码恢复](reference/export.md#权重和编码恢复)。

## 运行完整示例

上面的 Python 示例只传入了 JSON1。下面的 KWS 和 ONNX 脚本都要求显式传入 `--base-config`。只有需要节点例外时才传 `--node-override-config`。见[如何选择配置文件](reference/configuration.md#使用随包示例)。

如果已按发布包 README 在宿主机复制了示例，进入容器后直接切换到 `/workspace` 即可。否则请执行以下命令，把示例复制到可写目录。这里的路径与[示例说明](../examples/README.md)一致。

```bash
cp -a /opt/rx-met/examples /workspace/
cd /workspace
```

| 任务 | 输入与运行说明 |
| --- | --- |
| CUDA 上运行完整 KWS GRU/LSTM 流程 | [KWS 示例](../examples/README.md#kwsgru--lstm)，需要 Speech Commands v0.02 |
| CPU/CUDA 上只做 KWS 校准与 PTQ | [固定检查点 PTQ](../examples/README.md#从浮点检查点运行-ptq)，需要与 GRU 或 LSTM 类型匹配的浮点检查点和数据 |
| 对已有 ONNX 模型做 PTQ | [量化已有 ONNX 模型](../examples/README.md#onnx-ptq量化已有模型)，准备静态 ONNX 和匹配的校准样本 |

完整的 KWS 示例默认先训练浮点模型 1 个 epoch，再做 1 个 epoch 的 QAT。这个设置用于演示流程，无法据此判断充分训练后的精度。

示例会重新加载导出的模型，用验证数据运行推理。KWS 还会比较重载前后的输出。要查找这些结果，请看[运行目录与日志](reference/runtime.md)。

## 常见问题（FAQ）

以下条目适用于当前应用包与其匹配的公共 runtime。

### 镜像和运行环境

| 现象 | 可能的原因 | 排查方法 |
| --- | --- | --- |
| `import quant_gru` 失败 | 应用挂载或 Python 搜索路径不正确 | 按应用包 README 检查只读挂载与 PYTHONPATH，并运行 install.sh 自检 |
| `libpymo` 或 QuantGRU 报 CUDA 动态库缺失 | 镜像归档损坏，或容器中的 Torch/CUDA 包被替换 | 执行 `python3 -m pip check`，使用应用包指定的公共 runtime 并保留其固定 Torch/CUDA 依赖 |
| CUDA runtime 中 `torch.cuda.is_available()` 为 `False` | 容器缺少 GPU 映射，或宿主机驱动、Container Toolkit 异常 | 检查 Docker 的 GPU 参数（如 `--gpus all`）、宿主机的 `nvidia-smi` 输出和 Container Toolkit，再核对驱动版本是否满足镜像要求。CPU 版返回 `False` 属于正常情况 |

### PyTorch 量化和重载

| 现象 | 可能的原因 | 排查方法 |
| --- | --- | --- |
| 重载后的精度与训练时相差较大 | 重建 QuantSim 使用了不同的模型预处理或量化配置 | 使用与训练侧相同的 `prepare_model` 参数、配置、默认位宽和量化方案 |
| `load_state_dict` 报缺失或多余键 | 模型结构、准备方式或检查点类型不匹配 | KWS 检查点保存的是主权重。用相同的网络类型和准备方式重建模型，严格加载权重，再创建 QuantSim 并加载编码。不要用 `strict=False` 忽略结构差异 |
| 报量化参数未初始化 | 校准未覆盖已启用量化器，或加载时名称未匹配 | 检查校准数据路径和前向覆盖范围，并核对模型结构与配置文件 |

### ONNX PTQ

| 现象 | 可能的原因 | 排查方法 |
| --- | --- | --- |
| 找不到 `CUDAExecutionProvider` | 选用了 CPU runtime，或 CUDA 运行环境不兼容 | 在 CPU 上使用 `--device cpu`。在 GPU 上检查 runtime 与宿主机驱动是否兼容 |
| 校准样本无法加载 | NPY/NPZ 的输入名、shape、dtype 或数值不符合模型要求 | 按 [ONNX 输入要求](guides/onnx.md#量化自己的-onnx-模型)生成数据。多输入模型建议每份样本保存为一个 NPZ 文件，用完整输入名作键 |

---

## 卸载与回滚

每个版本都安装在独立目录中。升级时，挂载新版本的目录，按该版本的 manifest 选择 runtime 并启动新容器。回滚时，换回旧目录和与之匹配的 runtime。

卸载前先确认没有容器仍在使用该版本的目录。工作目录、数据和输出通过独立挂载保存。
