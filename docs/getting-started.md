# 安装并运行第一次量化

**目标是在容器里导出 `demo.onnx` 和 `demo.json`。** 只需要 Linux x86_64 主机、Docker 和匹配的 rx-met 应用包与运行环境（runtime）。已经进入容器可直接[运行最小示例](#运行最小示例)。

## 支持平台与版本要求

只做校准和训练后量化（PTQ），可以选 CPU 版。浮点训练和量化感知训练（QAT）需要 CUDA 版。选 CUDA 镜像时核对宿主机驱动版本和 GPU 架构，支持的架构见包内 `manifest.json`。

| 镜像变体 | 系统 / Python | CUDA | PyTorch | ONNX Runtime | 最低 NVIDIA 驱动版本 |
|------|------|------|------|------|------|
| `cpu` | Ubuntu 22.04 / 3.10 | 无 | 2.9.1 CPU | 1.23.2 CPU | 无 |
| `cu118` | Ubuntu 22.04 / 3.10 | 11.8 | 2.7.1 | 1.20.1 | 520.61.05 |
| `cu126` | Ubuntu 22.04 / 3.10 | 12.6 | 2.8.0 | 1.23.2 | 560.35.05 |
| `cu130` | Ubuntu 24.04 / 3.12 | 13.0 | 2.10.0 | 1.27.0 | 580.126.20 |

宿主机需有 Bash、GNU coreutils、GNU findutils、`flock` 和能通过 Unix socket 连接本机服务的 Docker CLI。不支持远程 Docker context 或通过 TCP、SSH 设置的 `DOCKER_HOST`。CUDA 版还需 NVIDIA 驱动和 NVIDIA Container Toolkit，镜像内已包含 CUDA 运行环境。

## 加载并启动镜像

**1. 在宿主机安装。** 在产品目录 `rx-met-v<版本>/` 内解压所选应用包，进入含 `install.sh` 的目录。若本机没有匹配的镜像，离线安装前先把 `rx-quant-env-<环境版本>/` 放在产品目录旁。

```bash
./install.sh
```

默认复用本机匹配的镜像。没有时，安装器查找随附的归档和缓存。加载归档需要 `gzip`，离线安装不需要宿主机 Python 或编译器。

- 要指定归档，使用 `./install.sh --runtime-image /实际路径/runtime.docker.tar.gz`。即使已有匹配镜像，安装器也会加载该文件。
- 禁止下载时加 `--offline`。只有发布方配置了 HTTPS 地址且本地没有匹配镜像或归档时，安装器才会尝试用 `curl` 下载。

**2. 启动容器。** 安装器会打印安装目录和适用于该变体的 `docker run` 命令。在宿主机创建工作目录，再按下表替换命令中的路径，执行修改后的命令。

```bash
mkdir -p "$HOME/rx-met-user"
```

| 命令中的挂载项 | 首次运行怎样填 |
| --- | --- |
| `/workspace` | 把 `/path/to/workspace` 换成 `$HOME/rx-met-user`，保留双引号和写权限。代码和输出都保存在这里。 |
| `/models`、`/datasets` | 最小示例可以删除这两行。运行自己的模型时，换成宿主机上对应的目录，保留 `:ro`。 |
| `/opt/rx-met` | 使用安装器填好的应用目录，保持只读。保留 `PYTHONPATH=/opt/rx-met/python`。 |

CUDA 命令默认使用 `--gpus device=0`，CPU 命令不带该参数。保留 `--user`、`USER` 和 `LOGNAME`。容器启动后应位于 `/workspace`。

## 运行最小示例

在容器中执行下面的命令。这里显式选择应用包中的 `base_config.json`，在 CPU 上用 8 批随机数据校准一个线性层。正式校准请换成有代表性的样本，并使用与部署时相同的前处理。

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

### 怎样判断成功

校准报告显示 8 个批次，脚本检查两个文件都非空，并打印它们的路径。示例生成的 `demo.onnx` 和 `demo.json` 要配套使用。这个检查只验证接口和导出流程，不评估模型精度。

接入自己的模型可查 [Python API](reference/api.md)。要修改位宽并验证覆盖效果，请看 [JSON 配置](reference/quant_config.md)。

## 运行完整示例

上面的 Python 示例只传入了 JSON1。下面的 KWS 和 ONNX 脚本都要求显式传入 `--base-config`。只有需要节点例外时才传 `--node-override-config`。见[如何选择配置文件](reference/quant_config.md#使用随包示例)。

如果尚未复制示例，请在容器内执行以下命令。已复制的用户直接进入 `/workspace`。

```bash
cp -a /opt/rx-met/examples /workspace/
cd /workspace
```

| 任务 | 输入与运行说明 |
| --- | --- |
| CUDA 上运行完整 KWS GRU/LSTM 流程 | [KWS 示例](../examples/README.md#kwsgru--lstm)，需要 Speech Commands v0.02 |
| CPU/CUDA 上只做 KWS 校准与 PTQ | [固定检查点 PTQ](../examples/README.md#从浮点检查点运行-ptq)，需要与 GRU 或 LSTM 类型匹配的浮点检查点和数据 |
| 对已有 ONNX 模型做 PTQ | [量化已有 ONNX 模型](../examples/README.md#onnx-ptq量化已有模型)，准备静态 ONNX 和匹配的校准样本 |

完整 KWS 示例默认先训练浮点模型 1 个 epoch，再做 1 个 epoch 的 QAT。示例会重载模型并评估分类精度。PTQ-only 有标签时才报告各阶段的精度。**重载成功不保证输出逐元素一致。** 要做数值回归，需保留同一批输入的参考输出并[显式比较](guides/pytorch.md#7-严格恢复并比较结果)。

## 常见问题（FAQ）

### 镜像和运行环境

导入失败时，先核对挂载的应用版本和 `PYTHONPATH`，再在容器中检查依赖。命令应打印与所选镜像匹配的 PyTorch 和 CUDA 版本，CPU 版的 CUDA 版本显示为 `None`。

```bash
python3 -c "import torch, aimet_torch, aimet_onnx, quant_gru, quant_lstm; print(torch.__version__, torch.version.cuda)"
```

| 现象 | 可能的原因 | 排查方法 |
| --- | --- | --- |
| `import quant_gru` 失败 | 应用挂载或 Python 搜索路径不正确 | 按应用包 README 检查只读挂载与 PYTHONPATH，并运行 install.sh 自检 |
| `libpymo` 或 QuantGRU 报 CUDA 动态库缺失 | 镜像归档损坏，或容器中的 Torch/CUDA 包被替换 | 执行 `python3 -m pip check`，使用应用包指定的公共 runtime 并保留其固定 Torch/CUDA 依赖 |
| CUDA runtime 中 `torch.cuda.is_available()` 为 `False` | 容器缺少 GPU 映射，或宿主机驱动、Container Toolkit 异常 | 检查 Docker 的 GPU 参数（如 `--gpus all`）、宿主机的 `nvidia-smi` 输出和 Container Toolkit，再核对驱动版本是否满足镜像要求。CPU 版返回 `False` 属于正常情况 |

CIFS/NFS 目录需要额外组权限时，在启动命令中加入 `--group-add "$(stat -c '%g' /path/to/datasets)"`，使用实际数据目录的路径。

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

## 卸载与回滚

应用默认安装在 `$HOME/.local/share/rx-met/` 下，各版本各有一个目录。使用 `--prefix` 时，以安装器打印的路径为准。

- **回滚**时，重新挂载旧版本目录，使用该版本 `manifest.json` 指定的 runtime 启动新容器。
- **卸载**时，先确认没有容器在使用该版本，再移除对应的安装目录。其余版本、挂载的工作目录和数据可以保留。其他应用可能仍在使用公共 runtime 镜像。
