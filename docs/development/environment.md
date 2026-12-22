# 公共 CPU/GPU 环境

维护公共 build 和 runtime 环境时，先确定环境版本和变体，再构建或复用镜像。镜像通过环境验收后，可按需导出归档，接着验证产品能否在该环境中运行。以下命令均在仓库根目录执行。

本仓库维护环境定义和构建脚本。环境版本与产品 VERSION 分开管理。组装应用包请看[应用包发布](release.md)，安装现成应用请看[安装指南](../getting-started.md)。

## 版本与复用

公共环境 `rx-quant-env` 当前的版本是 `202610`，支持 `cpu`、`cu118`、`cu126` 和 `cu130`。版本号由 `docker/variants.json` 中的 `environment_version` 指定，用 `YYYYMM` 表示环境定义发布的月份。

即使跨月重新构建，或单独升级产品和算子，环境版本也保持不变。调整基础镜像、Python、CUDA、PyTorch 或 ORT 等环境定义后，才将版本改为调整当月的年月。

公共 CPU 环境使用 PyTorch `2.9.1+cpu`、torchvision `0.24.1+cpu`、torchaudio `2.9.1+cpu` 和 ONNX Runtime `1.23.2`。请在匹配的环境中从源码构建三个项目 wheel，安装后验证 CPU PTQ 和 ONNX 流程。切换 Torch 版本后必须重新编译原生扩展，不能沿用旧版 Torch 构建的 wheel。

容器可以直接使用宿主机的数值 UID/GID，无需在镜像的 passwd 中逐一添加用户。镜像默认设置 `HOME=/tmp`、`USER=rx-quant` 和 `LOGNAME=rx-quant`。可以覆盖这些环境变量或挂载其他用户目录和缓存目录。挂载数据的访问权限仍由实际 UID/GID 和补充组决定。

每个变体提供两个镜像标签。

- `rx-quant-env-build:202610-<变体>`：编译器、开发依赖和 ORT 构建头文件。
- `rx-quant-env-runtime:202610-<变体>`：运行依赖，供已安装的应用挂载运行。

`docker/variants.json` 指定 Python、CUDA、Torch、ONNX Runtime 和其他依赖的版本。构建脚本优先复用已有版本标签，只构建缺少的镜像。

使用镜像前，脚本会核对环境名称、版本、build 或 runtime 角色、CPU 或 CUDA 变体以及 `linux/amd64` 平台。验收时还会检查实际安装的包版本、模块导入和 `pip check` 结果，也可以验证 GPU 运算。

同一环境重新构建后，镜像 ID 可能会变。判断镜像能否复用时，脚本会检查环境版本、元数据、ABI、实际依赖和运行行为。镜像 ID 和构建来源摘要用于追溯，目录移动、文档或构建脚本调整不会使兼容镜像失效。

每个月份版本对应一套固定的环境定义。依赖、ABI 或工具链变化时，请使用新的环境版本，重新验收环境和应用包。环境版本不会根据当前时间自动生成。实际构建时间、来源提交、镜像 ID 和摘要另行记录。

环境版本冻结为交付基线前，须完成最终镜像、产品流程和离线归档验收；
正式交付后不再原地替换该基线，旧的 `v1` 等环境产物保留用于回退。

## 构建材料

ORT 离线头文件位于 `docker/environment/third_party/`：

- `onnxruntime/`：固定的 1.23.2 头文件。
- `onnxruntime-prepared/`：1.20.1 和 1.27.0 的已准备头文件。

每份材料保留来源、许可证、版本和 SHA256SUMS，准备时检查完整性。
rx-met 本地 AIMET 编译也使用这里的 1.23.2 头文件，支持通过
`RX_MET_ONNXRUNTIME_ROOT` 指定其他目录。
公共 build 镜像统一把所需头文件准备到 `/opt/rx-quant-env/onnxruntime`。

镜像构建使用 `.release/environment-context/<环境版本>/<变体>/` 下的独立上下文，
不把产品 VERSION、pyproject 或业务源码装入公共环境。
构建来源摘要可通过下面的命令查看，它不参与已有环境的兼容性判断：

```bash
python3 scripts/environment/common.py digest
```

## 构建与验收

构建宿主机需有 Python 3.10 或更新版本、Docker Buildx，并能运行 Linux amd64 容器。首次构建还需
获取基础镜像、系统包及缺少的 Python wheel；已有兼容镜像时可直接复用或复验。
使用 `--gpu` 验收的宿主机还需可用的 NVIDIA GPU、驱动和 Container Toolkit。

```bash
./scripts/environment/build.sh --gpu cu126
```

`build.sh` 无论构建新镜像还是复用现有镜像，都会自动验收该变体的 build 和 runtime 镜像。默认检查依赖、模块导入和生成源码的生命周期。要验证实际 CUDA 运算，须加上 `--gpu`。如果只想复验已有镜像，请执行下面的命令。

```bash
./scripts/environment/verify.sh --gpu cu126
```

未指定变体时仅处理 `cu118`、`cu126`、`cu130`。CPU 需显式指定：

```bash
./scripts/environment/build.sh cpu
```

`--wheelhouse-dir DIR` 可以指定本地依赖缓存，按 cpu/cu118/cu126/cu130 分目录。
缓存中的 wheel 必须与依赖定义匹配。build 不自动导出镜像。

依赖暂存时会对已核对源码应用补丁，环境验收还检查常量折叠和 FX 源码生命周期；
具体条件见[依赖补丁与专项验收](#依赖补丁与专项验收)。源码修改不会修补已有镜像，
复用的环境也须通过当前验收。

## 离线导出与加载

在有镜像的机器上导出 runtime。下面显式指定交付目录，使加载命令可以使用同一目录名：

```bash
./scripts/environment/export_runtime.sh --output-dir ./rx-quant-env-202610 cu126
```

将该目录复制到目标机器的仓库根目录后执行加载命令。目标机器需有 Docker 和 Python 3；
安装现成应用包时，可以直接由应用安装器加载归档。

```bash
./scripts/environment/load.sh --directory ./rx-quant-env-202610 cu126
```

归档目录放在其他位置时，将参数换成实际路径。
交付开发环境时，改用 `export.sh --role all` 导出 build 与 runtime，并在加载时同样传入
`--role all`。只交付 build 镜像时，两边均使用 `--role build`。

导出和加载省略变体时同样仅处理 CUDA；CPU 使用显式参数，例如
`./scripts/environment/export_runtime.sh cpu`。

默认导出目录为 `.release/runtime-images/202610/`，`--role` 默认为 `runtime`。Docker 归档按 `rx-quant-env-<角色>-202610-<变体>-linux-amd64.docker.tar.gz` 命名，例如 `rx-quant-env-build-202610-cu126-linux-amd64.docker.tar.gz`。后缀为 `.docker.tar.gz` 的文件用 `docker load` 加载。产品应用包则使用 `.tar.gz` 后缀。

每个归档都有独立的 `.sha256` 校验文件。配套的 `.json` 记录镜像来源、环境类型和归档校验值，还列出从镜像中读取的操作系统、架构、Python、CUDA、cuDNN、PyTorch、torchvision、torchaudio、ONNX、ONNX Runtime、NumPy 信息，以及完整的 Python 和系统依赖清单。目录中的 README 说明如何校验和加载这些文件。

再次导出时，脚本会清理旧版环境目录中的 `manifest.json` 和聚合清单 `SHA256SUMS`，保留已有归档和独立的 `.sha256` 文件。加载脚本仍能读取旧校验清单。上述构建输出不会写回仓库配置。

首次生成归档时，脚本还会留下隐藏文件 `.<归档文件名>.lock`，防止后续多个进程同时导出同一归档。该文件不参与校验，加载和安装也不需要它。

调用 `load.sh` 时必须指定 `--directory`。如果本机已有兼容的版本标签，脚本会直接复用镜像，不读取归档。

需要导入时，只提供镜像归档即可。脚本优先读取同名 `.sha256` 或旧版 `SHA256SUMS`，都不存在时可以用 `.json` 中的 SHA-256 校验。即使没有校验记录，Docker 仍能加载归档。导入后，脚本始终会检查实际镜像的环境元数据。对于没有标签的旧归档，脚本可以根据本次 docker load 返回的镜像引用进行验证，并补齐版本标签。

产品发布使用 `--with-env` 时，将 runtime 归档放入产品目录平级的
`<环境名>-<环境版本>/`，后续应用发布可以复用该目录。
内部构建还可以通过 `--build-env-dir DIR` 与 `--runtime-env-dir DIR` 导入环境。
用户通常直接运行应用包的 `install.sh`。应用包要求兼容的环境版本，归档的安装校验规则见
[环境标签与文件校验](release.md#环境标签与文件校验)。

导出脚本会先检查已有归档的完整性。校验通过后直接复用，发现损坏就报错，不会自动覆盖。重新导出的兼容环境仍可供同一应用包使用，归档校验值单独维护。

构建和导出都不会自动删除旧环境。清理旧镜像或归档前，请确认哪些容器仍在使用它们，并保留回退所需的文件，无需永久保存所有副本。发布新环境版本时，必须重新构建并导出，确保标签、镜像内的环境元数据和归档名一致。只给旧镜像换标签无法满足这一要求。完整交付命令见[应用包发布](release.md)。

## 产品验收

环境验证完成后，还需验收 rx-met 的 ONNX PTQ 和 GRU/LSTM 流程。
应用包验收需检查离线安装、非 root、只读挂载、重复安装、失败恢复和错误环境拒绝。

冻结基线前，记录本次实际验收的 build/runtime 镜像 ID，并在这些最终镜像中运行真实
GraphModule 生命周期检查、产品流程和重复运行检查。导出归档后还须重新加载并复验，
核对归档校验值与实际加载的镜像，避免把旧缓存归档作为新环境交付。
这些检查完成前不能仅凭环境标签、依赖版本或单元测试宣布基线验收通过。

## 依赖补丁与专项验收

以下机制由依赖暂存和环境验收工具执行。调整依赖或排查专项验收失败时，需要核对
补丁适用的源码版本与可观察行为。

### onnxsim 退出引用

暂存依赖时，`onnxsim==0.7.0` 的已核对源码会应用退出引用修复：将
`_model_executor` 的类型注解延迟为字符串，避免 `typing` 缓存间接保留原生 executor。
该修复由 `scripts/environment/patch_onnxsim_wheel.py` 检查源文件 SHA-256 后执行，
为 wheel 添加 `1rxmet` build tag，重写 `WHEEL` / `RECORD`，并更新依赖缓存校验清单；
包版本和原生扩展保持不变。未知源码会报错，不能静默套用补丁。

环境验收在独立进程中按 Torch、onnxsim 的顺序导入，执行三次真实常量折叠并检查
ONNX 和 ORT 输出。等待解释器正常退出后，还会检查完整 stderr 中的 nanobind 泄漏告警；
退出码为 0 不足以通过此项检查。

### Torch FX 源码生命周期

FX 缓存补丁适用于已经核对过源码的四个 Torch 变体。CPU 对应 2.9.1+cpu，cu118 对应 2.7.1+cu118，cu126 对应 2.8.0 或 2.8.0+cu126，cu130 对应 2.10.0 或 2.10.0+cu130。

编译生成的代码对象持有自动生成的唯一文件名。只有最后一个代码对象及其 traceback 都释放后，缓存才回收对应源码。仍在使用的函数、生成器和 traceback 因而能够继续查阅源码。显式文件名和 profiler 内容哈希仍遵循 Torch 原有的缓存规则。fork 子进程保留继承的源码快照，正常回收自己新编译的源码。这样无需在 fork 前协调多个组件的加锁顺序。

`scripts/environment/patch_torch_wheel.py` 校验源文件和修复模块的 SHA-256，添加 `1rxmet` build tag 并重写 wheel 元数据。脚本不会升级 Torch 或 CUDA，也不会修改原生库或 ABI。已审核版本的源文件若与记录不符，脚本会报错。遇到其他 Torch 版本时，脚本只发出警告，不自动修改源码，仍须通过实际的 FX 行为验收。补丁只管理 FX 自动生成的源码，不会清空 Torch 的其他缓存。

四个配置变体都必须检查真实 GraphModule 的函数输出、重复追踪后的 FX 缓存释放，
以及存活代码和 traceback 的源码可用性。验收不因 Torch 版本未知而 `SKIP`，
也不要求特定私有补丁模块或类型；上游实现满足这些行为即可通过此项检查。
受影响的旧镜像会在新增验收中报错。发布时须按环境版本规则构建并验收修复后的环境，
不能用产品运行时修改依赖私有状态代替。
