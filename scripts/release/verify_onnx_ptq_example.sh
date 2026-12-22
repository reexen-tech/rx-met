#!/usr/bin/env bash
# 在纯 runtime + 只读应用挂载中使用指定 ONNX 模型和真实校准数据运行 ONNX PTQ 示例。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="$(tr -d '[:space:]' < "${ROOT}/VERSION")"
source "$ROOT/scripts/lib/installed_bundle.sh"
MODEL_PATH=""
DATASET_DIR=""
BASE_CONFIG=""
NODE_OVERRIDE_CONFIG=""
OUTPUT_ROOT="${RX_MET_ONNX_PTQ_VALIDATION_OUTPUT:-${ROOT}/.release/example-validation/v${VERSION}/onnx_ptq}"
GPU_DEVICE="${RX_MET_VERIFY_GPU_DEVICE:-0}"
TARGETS=()

log() { printf '[verify_onnx_ptq_example] %s\n' "$*"; }
die() { printf '[verify_onnx_ptq_example] ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<EOF
用法:
  ./scripts/release/verify_onnx_ptq_example.sh --model FILE --dataset-dir DIR --base-config FILE [选项] [cu118|cu126|cu130 ...]

必填参数:
  --model FILE           待量化的 ONNX 模型
  --dataset-dir DIR      含 *.npy 或 *.npz 的校准数据目录
  --base-config FILE     宿主机上的基础量化配置

可选参数:
  --node-override-config FILE  宿主机上的节点例外，省略时只用基础配置
  --install-prefix DIR  应用安装根目录（默认 .release/installed）
  --output-dir DIR       输出根目录
                         默认: ${OUTPUT_ROOT}
  --gpu-device ID        仅向容器开放指定 GPU，默认: ${GPU_DEVICE}
  -h, --help             显示帮助

不指定 CUDA 变体时依次验证 cu118、cu126、cu130。每个变体的产物和日志写入
输出根目录下对应的 cu118、cu126 或 cu130 子目录。该验证要求 NVIDIA GPU，
并使用 ONNX Runtime CUDAExecutionProvider 实际完成 PTQ 和推理。
EOF
}

require_value() {
    local option="$1"
    local value="${2:-}"
    [[ -n "${value}" ]] || die "${option} 缺少参数值"
    printf '%s' "${value}"
}

while (($#)); do
    case "$1" in
        --model|--model-path)
            MODEL_PATH="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        --dataset-dir|--calib-dir)
            DATASET_DIR="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        --base-config|--config-file)
            BASE_CONFIG="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        --node-override-config|--quant-config)
            NODE_OVERRIDE_CONFIG="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        --install-prefix)
            INSTALL_PREFIX="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        --output-dir)
            OUTPUT_ROOT="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        --gpu-device)
            GPU_DEVICE="$(require_value "$1" "${2:-}")"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        cu118|cu126|cu130)
            TARGETS+=("$1")
            shift
            ;;
        *) die "未知参数: $1" ;;
    esac
done

[[ -n "${MODEL_PATH}" ]] || die "必须传入 --model"
[[ -n "${DATASET_DIR}" ]] || die "必须传入 --dataset-dir"
rx_met_example_configs "$BASE_CONFIG" "$NODE_OVERRIDE_CONFIG"
[[ -n "${GPU_DEVICE}" ]] || die "--gpu-device 不能为空"
for command in docker python3 realpath stat tee; do
    command -v "${command}" >/dev/null 2>&1 || die "缺少命令: ${command}"
done

MODEL_PATH="$(realpath -e -- "${MODEL_PATH}")"
DATASET_DIR="$(realpath -e -- "${DATASET_DIR}")"
[[ -f "${MODEL_PATH}" ]] || die "模型文件不存在: ${MODEL_PATH}"
[[ -d "${DATASET_DIR}" ]] || die "校准数据目录不存在: ${DATASET_DIR}"
shopt -s nullglob
calibration_files=("${DATASET_DIR}"/*.npy "${DATASET_DIR}"/*.npz)
shopt -u nullglob
((${#calibration_files[@]} > 0)) \
    || die "校准目录中没有 *.npy 或 *.npz: ${DATASET_DIR}"
mkdir -p -- "${OUTPUT_ROOT}"
OUTPUT_ROOT="$(realpath -- "${OUTPUT_ROOT}")"
[[ -w "${OUTPUT_ROOT}" ]] || die "输出目录不可写: ${OUTPUT_ROOT}"

if ((${#TARGETS[@]} == 0)); then
    TARGETS=(cu118 cu126 cu130)
fi
declare -A seen_targets=()
for target in "${TARGETS[@]}"; do
    [[ -z "${seen_targets[${target}]:-}" ]] || die "目标重复: ${target}"
    seen_targets["${target}"]=1
done

user_id="$(id -u)"
group_id="$(id -g)"
model_dir="$(dirname "${MODEL_PATH}")"
model_name="$(basename "${MODEL_PATH}")"
model_group_id="$(stat -c '%g' "${MODEL_PATH}")"
dataset_group_id="$(stat -c '%g' "${DATASET_DIR}")"

for target in "${TARGETS[@]}"; do
    rx_met_resolve_installation "$target" || die "缺少已安装的应用或 runtime: $target"
    image="$RX_MET_RUNTIME_ID"

    target_output="${OUTPUT_ROOT}/${target}"
    mkdir -p -- "${target_output}"
    [[ -w "${target_output}" ]] || die "输出目录不可写: ${target_output}"
    log "运行 ${image}（ONNX Runtime CUDAExecutionProvider），GPU=${GPU_DEVICE}"
    log "输出目录: ${target_output}"

    docker run --rm --network none --read-only --tmpfs /tmp:rw,exec,nosuid,size=4g \
        --gpus "device=${GPU_DEVICE}" \
        --shm-size=2g \
        --user "${user_id}:${group_id}" \
        --group-add "${model_group_id}" \
        --group-add "${dataset_group_id}" \
        "${RX_MET_CONFIG_MOUNTS[@]}" \
        -e HOME=/tmp -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 \
            -e PYTHONPATH=/opt/rx-met/python \
            -e PYTHONDONTWRITEBYTECODE=1 \
            --mount "type=bind,src=$RX_MET_INSTALLED_DIR,dst=/opt/rx-met,readonly" \
        -e USER=rx-met-validator \
        -e LOGNAME=rx-met-validator \
        -v "${model_dir}:/model:ro" \
        -v "${DATASET_DIR}:/datasets/calib:ro" \
        -v "${target_output}:/output" \
        "${image}" \
        python3 /opt/rx-met/examples/quick_start_onnx_ptq.py \
        --model "/model/${model_name}" --calib-dir /datasets/calib \
        --output-dir /output --device cuda \
        "${RX_MET_CONFIG_ARGS[@]}" \
        2>&1 | tee "${target_output}/verify.log"
done

log "全部 ONNX PTQ example 验证通过: ${OUTPUT_ROOT}"
