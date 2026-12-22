#!/usr/bin/env bash
# Run the checkout's Python implementation with matching local native extensions.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
variant=${1:-cpu}
suite=${2:-focus}
revision=${3:-worktree}
gpu=()
case "$variant" in
    cpu) ;;
    cu126) gpu=(--gpus "device=${RX_GPU:-0}") ;;
    *) echo "Expected cpu or cu126" >&2; exit 2 ;;
esac
case_prefix=tests.integration.test_rx_quant.UnifiedTest
case "$suite" in
    focus) tests=(
        tests.torch.test_grid_groups
        $case_prefix.test_shared_grids_and_pending_status
        $case_prefix.test_locked_consumer_wins_and_conflicts_do_not_mutate_either_side
        $case_prefix.test_cumulative_native_stages
        $case_prefix.test_onnx_locked_local_consumer_controls_producer
        tests.torch.test_stage_encoding_grid
        tests.torch.test_stage_activation_ports
        tests.onnx.test_input_quantization
        tests.onnx.test_public_rule_boundaries
        $case_prefix.test_native_state_reaches_onnx_consumer
        $case_prefix.test_shared_stage_conflict_leaves_old_grids_intact
        $case_prefix.test_consumer_format_is_local_to_its_branch
        $case_prefix.test_onnx_cumulative_stages
    ) ;;
    regression) tests=(
        tests.integration.test_rx_quant
        tests.torch.test_stage_activation_ports
        tests.torch.test_stage_encoding_grid
        tests.integration.test_po2_workflow
        tests.onnx.test_input_quantization
        tests.onnx.test_public_rule_boundaries
        tests.onnx.test_graph_validation
        tests.onnx.test_linear_config
        tests.torch.test_fx_parameter_quantization
        tests.integration.test_run_logging
    ) ;;
    *) echo "Expected focus or regression" >&2; exit 2 ;;
esac
if [[ "$suite" == regression && "$revision" == worktree ]]; then
    tests+=(tests.torch.test_grid_groups)
fi

run_suite() {
    docker run --rm -i --network none "${gpu[@]}" --user "$(id -u)" --cap-drop ALL \
        --security-opt no-new-privileges --read-only --tmpfs /tmp:rw,exec \
        -e HOME=/tmp -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONHASHSEED=0 \
        -v "$PWD:/repo:ro" -w /tmp "rx-quant-env-build:202610-$variant" \
        python3 -B -c '
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import unittest
import zipfile

variant, revision = sys.argv[1:3]
root = Path("/repo")
if revision != "worktree":
    root = Path("/tmp/base")
    root.mkdir()
    subprocess.run(["tar", "-xf", "-", "-C", root], check=True)
modules = Path("/tmp/modules")
wheels = Path("/repo/.release/wheels/1.2.0/202610") / variant / "wheels"
for package in ("rx_met", "quant_gru", "quant_lstm"):
    wheel = wheels / f"{package}-1.2.0+{variant}-cp310-cp310-linux_x86_64.whl"
    with zipfile.ZipFile(wheel) as archive:
        archive.extractall(modules)
for package in ("aimet_common", "aimet_torch", "aimet_onnx"):
    shutil.copytree(root / "src" / package, modules / package, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
for source in root.glob("operators/quant-*/pytorch/*.py"):
    if (modules / source.name).is_file():
        shutil.copy2(source, modules / source.name)
paths = [str(modules), str(root / "src"), str(root)]
sys.path[:0] = paths
os.environ["PYTHONPATH"] = os.pathsep.join(paths)

import numpy as np
import onnxruntime as ort
import torch

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
print(variant, revision, torch.__version__, ort.get_available_providers(), flush=True)
if variant != "cpu":
    if not torch.cuda.is_available() or "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("CUDA unavailable in Torch or ONNX Runtime")
    print(torch.cuda.get_device_name(), flush=True)
unittest.main(module=None, argv=["phase1", "-v", *sys.argv[3:]])
' "$variant" "$revision" "${tests[@]}"
}

if [[ "$revision" == worktree ]]; then
    run_suite </dev/null
else
    revision=$(git rev-parse --verify --end-of-options "$revision^{commit}")
    git archive "$revision" src tests operators examples docs | run_suite
fi
