# AIMET 原生运行库

本目录保存 rx-met 维护的 AIMET C++ 和 CUDA 实现。源码最初来自 Qualcomm AIMET
[`2.17.0`](https://github.com/qualcomm/aimet/tree/0e679b705818df7f408971e34693b8098f0971a9)
tag，对应 commit `0e679b705818df7f408971e34693b8098f0971a9`。

## 目录说明

- `common/` 保存公共量化实现和 `_libpymo` Python binding。
- `onnx/` 保存 `libquant_info` 和 ONNX Runtime custom op。
- ORT 头文件与许可证统一保存在 `../docker/environment/third_party/onnxruntime/`，本地编译默认读取该目录。
- `tests/` 保存已安装原生运行接口的冒烟测试。

## 文件说明

- `CMakeLists.txt` 统一编排 common 和 ONNX 原生库构建。
- `LICENSE` 保留上游 AIMET 许可证。

构建结果会安装到 `src/aimet_common/`，包括 `_libpymo`、
`libquant_info` 和 `libaimet_onnxrt_ops.so`。准备好编译依赖后，在仓库根目录执行以下命令构建 CPU 版本：

```bash
./scripts/build_aimet_native.sh
```

编译依赖、CUDA 构建选项、ABI 和验证说明见
[`docs/development/native.md`](../docs/development/native.md)。
