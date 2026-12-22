# AIMET ONNX 原生运行库

rx-met 的发布脚本会从本仓库源码编译 `aimet_common` 和 `aimet_onnx` 所需的原生运行库。wheel 中的 AIMET 动态库全部来自这次编译。

## 构建产物

原生构建会向 `aimet_common` 安装三个运行文件：

- `_libpymo<EXT_SUFFIX>`；
- `libquant_info<EXT_SUFFIX>`；
- `libaimet_onnxrt_ops.so`。

可以在 Linux x86_64 上用 CPython 3.10、3.11 或 3.12 从源码构建。发布用的 wheel 采用哪个 Python 版本，由 [docker/variants.json](../../docker/variants.json) 指定。

构建需要 C++17 编译器、CMake 3.19 或更新版本、Ninja、Eigen3、pybind11、所用 Python 的开发头文件和匹配的 ONNX Runtime 头文件。构建 CUDA 版还需要与目标环境匹配的 CUDA Toolkit，并确保编译器能找到 cuDNN 头文件。

## 构建与冒烟测试

在仓库根目录执行以下命令。冒烟测试会导入 `aimet_onnx` 并运行 QuantSim，因此还需要安装 PyTorch、NumPy、ONNX 和 ONNX Runtime。各变体的完整依赖见 [docker/requirements/](../../docker/requirements/)。

CPU 版使用 `onnxruntime`。CUDA 版使用与目标 CUDA 和 cuDNN 兼容的 `onnxruntime-gpu`，测试时还需要可用的 GPU。

以下命令将新库安装到默认目录 `src/aimet_common`，冒烟测试会从源码树加载它们。如果用 `RX_MET_PYTHON` 指定了解释器，请用同一个解释器运行 `smoke_onnx_runtime.py`。

本地构建时，按目标运行时选择匹配的 ORT 头文件。仓库已提供以下离线材料。

| 变体 | ORT 版本 | 头文件根目录（相对 `docker/environment/third_party/`） |
| --- | --- | --- |
| `cpu`、`cu126` | 1.23.2 | `onnxruntime`（默认） |
| `cu118` | 1.20.1 | `onnxruntime-prepared/1.20.1` |
| `cu130` | 1.27.0 | `onnxruntime-prepared/1.27.0` |

CMake 会缓存头文件路径。切换变体或 ORT 版本时，给 `RX_MET_AIMET_BUILD_DIR` 指定独立目录。
默认构建目录只区分 CPU 和 CUDA，检查头文件版本号不会清除旧缓存。

CPU：

```bash
RX_MET_ENABLE_CUDA=0 ./scripts/build_aimet_native.sh
python3 native/tests/smoke_onnx_runtime.py \
  --provider CPUExecutionProvider
```

CUDA（cu126）：

```bash
RX_MET_ENABLE_CUDA=1 \
RX_MET_AIMET_BUILD_DIR="$PWD/.release/build/aimet-cu126" \
RX_MET_CUDA_ARCHITECTURES='80;90' \
./scripts/build_aimet_native.sh
python3 native/tests/smoke_onnx_runtime.py \
  --provider CUDAExecutionProvider
```

cu118 和 cu130 需另用 `RX_MET_ONNXRUNTIME_ROOT` 指定头文件根目录。
`RX_MET_ONNXRUNTIME_VERSION` 用于检查该目录的 `VERSION_NUMBER`。以下以 cu118 为例。

```bash
RX_MET_ENABLE_CUDA=1 \
RX_MET_AIMET_BUILD_DIR="$PWD/.release/build/aimet-cu118" \
RX_MET_ONNXRUNTIME_ROOT="$PWD/docker/environment/third_party/onnxruntime-prepared/1.20.1" \
RX_MET_ONNXRUNTIME_VERSION=1.20.1 \
./scripts/build_aimet_native.sh
python3 native/tests/smoke_onnx_runtime.py \
  --provider CUDAExecutionProvider
```

冒烟测试用 MatMul + Relu 检查库加载、校准、输出形状和有限性。
成功时打印 `AIMET ONNX native smoke passed`，并列出请求的 provider、自定义算子域和实际加载的库。
脚本检查 provider 是否可用，但不检查会话实际采用的 provider，单凭这行输出无法确认 GPU 执行。

Docker 构建由 `scripts/internal/prepare_onnxruntime_headers.sh` 自动选择并校验离线头文件。
各版本随附许可证、第三方声明、版本信息和 SHA256SUMS。需要从官方源码归档准备其他版本时，先校验指定的 SHA-256。

支持的环境变量：

- `RX_MET_ENABLE_CUDA`：`0` 表示 CPU（默认），`1` 表示 CUDA；
- `RX_MET_AIMET_BUILD_DIR`：CMake 构建目录，默认 `.release/build/aimet-cpu` 或 `.release/build/aimet-cuda`；
- `RX_MET_AIMET_INSTALL_DIR`：安装目录，默认是仓库中的 `src/aimet_common`；
- `RX_MET_PYTHON`：Python 解释器，默认 `python3`；
- `RX_MET_CUDA_ARCHITECTURES`：CMake CUDA 架构列表；
- `RX_MET_ONNXRUNTIME_ROOT`：指定 ONNX Runtime 头文件根目录；
- `RX_MET_ONNXRUNTIME_VERSION`：要求头文件匹配的 ONNX Runtime 版本。

`scripts/internal/build_wheels_in_container.sh` 会先执行该原生构建，再构建 rx-met
wheel。产物按目标环境分别是 `cp310-cp310-linux_x86_64` 或
`cp312-cp312-linux_x86_64`；缺少任何原生文件都会使 wheel 构建失败。

## 源码归属与基线

rx-met 维护 `native` 下的实现。最初导入的 C++/CUDA 源码来自 Qualcomm AIMET [2.17.0](https://github.com/qualcomm/aimet/tree/0e679b705818df7f408971e34693b8098f0971a9) 标签，对应提交 `0e679b705818df7f408971e34693b8098f0971a9`，与当前 Python 代码使用同一基线。导入时未改动源码。对应的 BSD-3-Clause 许可证保存在 `native/LICENSE`。

初始源码映射如下：

- `ModelOptimizations/DlQuantization` -> `native/common`；
- `ModelOptimizations/PyModelOptimizations` ->
  `native/common/bindings/python`；
- `TrainingExtensions/onnx/src` -> `native/onnx/src`。

该映射记录初始源码来源。后续实现按 rx-met 的运行职责组织，所有变更由 Git 记录。
