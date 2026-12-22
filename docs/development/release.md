# rx-met 应用包发布

本文面向构建和交付 rx-met 应用包的维护者，命令均在仓库根目录执行。
安装和运行现成应用包见[用户使用指南](../getting-started.md)。

先准备 build 和 runtime 环境，再构建应用包并完成离线安装自检。用目标设备和真实示例验证通过后，即可交付应用包。离线交付时，如果接收方本机没有匹配的 runtime 镜像，还需要提供 runtime 归档。

**构建主机**需要 Linux x86_64、Python 3.10 或更新版本、Docker 和 Buildx。宿主机的 Python 要能导入 `packaging`，可以复用 pip 内置的副本。Python 3.10 还会用 pip 内置的 `tomli` 解析 TOML。构建时要挂载本机目录来验收安装结果，因此需要通过 Unix socket 访问本机 Docker daemon。验证 GPU 还需匹配的 NVIDIA 驱动和 Container Toolkit。

**接收方主机**需要本机 Docker daemon、Bash、GNU coreutils、GNU findutils 和 `flock`，无需安装 Python。加载归档时需要 `gzip`，下载 runtime 时还需要 `curl`。远程 Docker context 无法挂载安装器需要的本机路径。

只升级软件包时，更新仓库根目录的 `VERSION` 和 `CHANGELOG.md` 即可。发布脚本读取 `VERSION` 构建软件包，继续使用 `docker/variants.json` 中 `environment_version` 指定的公共环境。环境定义、版本及镜像复用规则见[公共环境](environment.md#版本与复用)。

## 日常发布

先确认本机有版本标签匹配的 build 和 runtime 镜像，再选择要发布的变体。以下命令构建 `cu126`，并保留安装目录，供下一节验证使用。如果已有同名归档，必须显式加上 `--replace` 才能替换。

```bash
./scripts/release/build.sh cu126 --install-prefix .release/installed-validation
```

省略变体时，应用包构建默认选择 `cpu`、`cu118`、`cu126`、`cu130`。
可显式指定一个或多个变体，
例如 `./scripts/release/build.sh cu126 cpu`。

单独调用 Docker Bake 构建 wheel 时，从仓库根目录传入软件版本，例如
`VERSION=$(cat VERSION) docker buildx bake -f docker/docker-bake.hcl cu126`。

CPU 变体支持校准与 PTQ，不需要 NVIDIA Driver 或 Container Toolkit。
发布 CPU 时使用以下流程替代上面的 CUDA 构建：

```bash
./scripts/environment/build.sh cpu
./scripts/release/build.sh cpu --install-prefix .release/installed-validation
./scripts/release/verify_bundle.sh --install-prefix .release/installed-validation --no-gpu cpu
```

CPU 版的三个项目 wheel 都带 `+cpu` 版本后缀。构建原生库时设置 `RX_MET_ENABLE_CUDA=0`，算子扩展不会链接 CUDA。更新 Torch 后必须重新编译这三个 wheel，不能沿用旧环境的原生扩展。

在 CPU 上验证 KWS 时，请加载已有的浮点检查点并指定 `--ptq-only`。检查点用法见[示例说明](../../examples/README.md#从浮点检查点运行-ptq)。要用同一组输入比较两种设备的结果，请看[CPU 与 GPU 制品对照](../../scripts/README.md#cpu-与-gpu-制品对照)。

新构建机器可在构建命令中指定已归档的环境目录，替代上面的本地环境构建命令。
两个参数可以指向同一目录：

```bash
./scripts/release/build.sh cu126 \
  --build-env-dir /path/to/environment-images \
  --runtime-env-dir /path/to/environment-images \
  --install-prefix .release/installed-validation
```

脚本分别检查 build 和 runtime 镜像。如果本地已有兼容的版本标签，就复用对应镜像。缺少标签时，脚本从指定目录校验并加载归档。如果环境版本、角色、变体或平台不匹配，脚本会直接报错。

指定这两个目录不会触发镜像构建。只有加上 `--with-env`，发布命令才会自动导出缺少的 runtime 归档。

发布脚本先核对环境元数据、Python ABI 和实际运行依赖，再在对应的 build 环境中生成三个项目 wheel 并组装应用包。最后，脚本在只含运行依赖的 runtime 中断网安装并自检。

默认输出目录为 `.release/export/rx-met-v<VERSION>/`。默认构建不会生成公共环境交付目录，也不会执行 `docker save`。

省略 `--install-prefix` 时，每个应用包都在独立的临时目录中验收。无论成功还是失败，脚本都会清理这个目录，不影响已有安装。指定该参数后，脚本会保留安装结果。若目标目录已有不同内容，请改用新目录，脚本不会覆盖它。

从 1.1.1 起，脚本还会在产品目录中生成 `README.md`，列明已有变体、选择条件、文件用途以及环境准备、解压和安装步骤。追加变体时，脚本会更新这份说明，保留已有归档及其独立校验文件。

应用包包含安装器、README、当前版本的 CHANGELOG、manifest、SHA256SUMS、wheels、examples 和 docs。用户运行 `install.sh` 后，按 README 中的 Docker 命令启动容器。每个包只列出对应变体的启动命令，不提供 `run.sh`。安装器会核对环境元数据并准备可读的版本标签，无需用户填写完整的 SHA-256。

## 验证

使用日常发布命令保留的安装目录继续验证 CUDA 变体：

```bash
./scripts/release/verify_bundle.sh --install-prefix .release/installed-validation --gpu --gpu-device 0 cu126
```

构建自检在断网环境中运行，使用宿主机上调用者的 UID/GID，并以只读方式挂载应用。要验证非 root 用户能否安装和运行应用，请用非 root 用户执行构建或验收命令。

安装成功后，还需在目标 GPU 上运行真实数据示例。发布前请检查默认 runtime 的复用、归档导入、重复安装、失败恢复、目录迁移、升级和回滚。

以下命令复用已保留的安装目录。两个脚本都要求用 `--base-config` 指定宿主机上的基础配置，并将配置文件只读挂载到容器。KWS 验证还通过 `--node-override-config` 指定节点例外，ONNX 验证只用基础规则。

```bash
./scripts/release/verify_kws_example.sh --install-prefix .release/installed-validation \
  --base-config examples/config/base_config.json \
  --node-override-config examples/config/node_override_config.json \
  --dataset-dir /path/to/speech_commands_v0.02 cu126
./scripts/release/verify_onnx_ptq_example.sh --install-prefix .release/installed-validation \
  --base-config examples/config/base_config.json \
  --model /path/to/att_mh_rnn_kws.onnx --dataset-dir /path/to/mfcc-calibration-samples cu126
```

ONNX 验证入口读取与模型匹配的 `.npy` / `.npz` 校准样本目录。模型与样本准备、CPU 固定检查点
与校准数据验证见[示例说明](../../examples/README.md)。
涉及新环境基线时，还应完成[产品验收](environment.md#产品验收)。

## 首次离线交付

本机已有匹配的 build/runtime 镜像时，一条命令生成应用包及镜像附件：

```bash
./scripts/release/build.sh --with-env cu126 --install-prefix .release/installed-validation
```

如果本次交付需要附带 runtime，请用上面的命令代替日常构建命令，再执行前述验证。同名归档已存在时须加 `--replace`。若安装目录已有不同内容，请换用新目录。

省略变体时，发布脚本会构建配置矩阵中的全部变体，包括 CPU。`--with-env` 决定是否为所选变体附带 runtime 归档。只交付 CPU 包和对应环境时，运行 `./scripts/release/build.sh --with-env cpu`。

归档默认缓存在 `.release/runtime-images/<环境版本>/`。脚本会校验并复用完整归档，缺少归档时从本机带版本标签的镜像导出。删除 `.release` 不会删除 Docker 中的镜像和构建缓存。只要本机仍有匹配镜像，就能重新执行发布命令，无需手动导出。脚本不会重建已发布的环境。

需要复用共享盘归档时，加上 `--runtime-env-dir /path/to/public-runtime-archives`。
已有归档损坏时会报错，不会覆盖。目录尚不存在时，`--with-env` 可从本机已有的匹配 runtime
导出并创建目录；本机也没有 runtime 时，须先准备镜像，或指定已有归档的目录供构建脚本导入。
本机缺少 build 镜像时同理，可指定 `--build-env-dir` 加载已有归档。

交付目录布局如下，产品与公共环境独立，应用包内部不嵌入镜像：

```text
.release/export/
├── rx-met-v<VERSION>/
│   ├── README.md
│   ├── rx-met-v<VERSION>-cu126-linux-amd64.tar.gz
│   └── rx-met-v<VERSION>-cu126-linux-amd64.tar.gz.sha256
└── rx-quant-env-202610/              # 仅 --with-env 导出或复用
    ├── rx-quant-env-runtime-202610-cu126-linux-amd64.docker.tar.gz
    ├── rx-quant-env-runtime-202610-cu126-linux-amd64.docker.tar.gz.json
    ├── rx-quant-env-runtime-202610-cu126-linux-amd64.docker.tar.gz.sha256
    └── README.md
```

`--with-env` 只附带所选变体的公共运行环境，不附带构建环境镜像。
开发交付可另用 `./scripts/environment/export.sh --role build` 导出 build 镜像；
`--role all` 同时导出两种角色。
归档通过硬链接或复制放入产品目录平级的 `<环境名>-<环境版本>/`；已有环境校验复用、
按变体补齐，不覆盖其他变体或版本。不带此参数时已有环境目录保持原样。

首次离线交付时，请同时提供产品目录和对应的环境目录。用户已经安装相同环境后，再次交付只需提供产品目录。

在产品目录中解压所选应用包，运行包内的 `install.sh`。安装器会在产品目录旁查找环境目录。也可以把解压后的应用目录和环境目录放在同一父目录下，或用 `--runtime-image FILE` 直接指定归档。

产品目录包含通用 README、各变体的归档和对应的 `.sha256` 文件。外层不再生成 CHANGELOG、`release.json` 或聚合的 `SHA256SUMS`。每个包内的 `manifest.json` 列出版本、变体和环境要求。包内 README 列出完整的环境归档文件名和使用方法，CHANGELOG 记录当前版本的变化，`SHA256SUMS` 用于校验应用文件。

分发或解压前，在应用归档所在目录检查对应的独立校验文件，将 `<VERSION>` 替换为
本次产品版本：

```bash
sha256sum -c 'rx-met-v<VERSION>-cu126-linux-amd64.tar.gz.sha256'
```

公共环境目录保留 README、每个镜像的环境说明 `.json` 及独立 `.sha256`，不生成外层
`manifest.json` 和 `SHA256SUMS`。环境说明记录对应镜像的实际系统和主要组件版本，
以及完整的 Python、系统依赖清单。镜像归档、`.sha256` 和 `.json` 的用途见目录内 README；应用包内的
`SHA256SUMS` 保留，用于校验应用文件。

## 环境标签与文件校验

环境版本和兼容条件见[版本与复用](environment.md#版本与复用)。
本节说明应用安装器如何校验环境归档和应用文件。
应用包通过版本标签要求公共环境，不绑定本地镜像 ID、构建脚本摘要或归档文件的 SHA256。
镜像 ID 自动记录在构建资料中，供问题排查和编译缓存判断使用。

环境归档的 SHA256 保存在同名 `.sha256` 和 `.json` 文件中。两者都是辅助文件。应用安装器不读取归档的 `.json`，也不要求一定提供 `.sha256`。应用包自身的 manifest 和校验清单则必须完整保留。

安装器能读取同名 `.sha256` 中的一行 SHA256 或标准 `sha256sum` 记录，也能读取同目录旧版 `SHA256SUMS` 中该归档的记录。有校验记录时，归档必须通过校验。没有记录时，安装器先检查 gzip 完整性，再让 Docker 加载镜像并验证内容。应用文件和安装后的文件仍要分别校验。

安装器验证本次实际导入镜像的环境名称、版本、runtime 角色、CUDA/CPU 变体和平台，
再补齐公共版本标签。安装中的容器使用本次解析出的同一个本地镜像，避免标签变化影响单次安装。
宿主机无需 Python。相同环境版本下重新构建的兼容镜像可以复用，错误角色或变体会被拒绝。

配置 `--runtime-base-url` 后，安装器下载对应归档，并尝试下载 `<归档URL>.sha256`。
校验文件返回 404/410 时按无校验文件处理，网络错误、其他 HTTP 错误或校验失败停止安装。
下载通过加载和环境检查后才写入缓存。更新兼容环境的归档不要求重新生成应用包。

独立环境导出和加载采用相同的版本标签约定，命令与旧环境保留规则见
[公共环境归档](environment.md#离线导出与加载)。

## 参数与版本记录

- `--build-env-dir DIR`：缺少本地 build 镜像时，从该目录导入；未指定时要求镜像已在本机。
- `--runtime-env-dir DIR`：运行环境归档的导入、复用及自动导出缓存，默认 `.release/runtime-images/<环境版本>/`。
- `--with-env`：向产品目录平级的环境目录附带所选变体的运行环境镜像，缺少归档时自动导出；默认关闭。
- `--jobs N`：编译并行数，默认 8。
- `--output-dir DIR`：最终产品交付目录；环境附件放在其父目录下的 `<环境名>-<环境版本>/`。
- `--install-prefix DIR`：指定并保留安装验收目录；默认使用临时目录并自动清理。
- `--skip-build`：源码和 build/runtime 身份完全匹配时复用已有编译产物，重新组装交付文档。
- `--replace`：验收通过后，仅替换本次所选变体的同名应用归档及其 `.sha256`；保留未选择的归档、已解压应用目录及其他内容，不覆盖已有安装目录或公共环境。
- `--runtime-base-url https://...`：为应用包设置公共 runtime 归档的 HTTPS 下载地址。

`--runtime-base-url` 未指定时读取 `RX_MET_RUNTIME_BASE_URL`；两者均未设置时使用离线归档。

根 CHANGELOG 保留历史；打包前按 VERSION 校验并提取唯一且非空的当前版本，
应用包和安装目录内的 CHANGELOG 均只保留当前版本内容，产品外层不再放置 CHANGELOG。
已安装内容参与完整性校验。

## 追加、替换与失败恢复

产品交付目录可以存在，脚本只检查本次所选变体的目标应用归档是否已存在。
未指定 `--replace` 且任一目标归档重名时，在调用 Docker、编译或导出前一次性报告所有冲突。
不同变体可分批追加到同一产品目录。可以先构建 CPU 并附带环境，再显式指定三个 CUDA 包。

```bash
./scripts/release/build.sh cpu --with-env
./scripts/release/build.sh cu118 cu126 cu130
```

上述命令要求本机已准备好对应的 build/runtime 镜像。第二次构建保留 CPU 归档及其校验文件，
追加三个 CUDA 归档；未带 `--with-env` 不会补齐 CUDA 环境附件。

`--replace` 只替换本次选中的应用归档及其 `.sha256` 文件。脚本先在暂存区构建全部目标并验收安装结果，全部通过后才发布到产品目录。构建或发布失败时，脚本会保留或恢复原有产物。未选中的归档、已解压的应用目录、已有安装目录和公共环境都不受影响。

发布成功后，脚本会重新生成产品目录的 `README.md`，并清理该目录中旧版的 `CHANGELOG.md`、`release.json` 和聚合 `SHA256SUMS`。应用包和已解压目录中的同名文件都会保留。

如果已有归档缺少独立的 `.sha256`，脚本会补齐。旧聚合清单里已有校验值时，脚本会先核对再迁移。如果校验值不匹配，脚本会停止发布并保留原目录。

脚本在 `.release/staging/` 中组装应用包。省略 `--install-prefix` 时，也在这里验收安装结果，完成后自动清理。整批应用归档则暂存在产品输出目录的父目录中，发布成功后再替换产品目录。无论正常完成还是失败后恢复，脚本都会清理暂存文件。

发布产品目录和环境附件时，脚本在 `.release/locks/` 下按输出目录的规范绝对路径分别加锁。构建结束后自动释放锁，锁文件留待复用。使用自定义输出目录时，脚本优先复用上层的 `.release/locks/`，否则就在输出目录的父目录下创建它。如果路径中含有 `export/`，发布锁放在它的外层，嵌套的交付目录也不会包含发布锁文件。

导出镜像归档还有另一把锁。导出脚本在归档缓存目录中保留 `.<归档文件名>.lock`，防止并发生成同一归档。如果直接导出到交付目录，这个隐藏文件也会出现在其中。安装时无需提供它。

## Wheel 命名

三个项目的发行包名及 wheel 文件名前缀使用以下固定形式：

| 发行包名（METADATA Name） | Wheel 文件名前缀 |
| --- | --- |
| `rx-met` | `rx_met-` |
| `quant-gru` | `quant_gru-` |
| `quant-lstm` | `quant_lstm-` |

wheel 格式将发行包名中的连字符转为下划线，各字段之间使用连字符，例如
`quant_gru-<VERSION>+cpu-cp310-cp310-linux_x86_64.whl`，其中 `<VERSION>` 为产品版本。Python 导入继续使用
`quant_gru`、`quant_lstm` 等模块名。

发布校验同时检查包内发行名和标准 wheel 文件名。修改命名声明后，通过正常构建重新
生成 wheel 及应用包，使 METADATA、RECORD 和发布校验值对应同一份产物。
