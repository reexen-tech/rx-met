"""Check release verification commands without a Docker daemon."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


from tests.support.paths import REPO_ROOT as ROOT


class BundleVerifierTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="rx-met-bundle-verifier-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tools = self.root / "tools"
        self.tools.mkdir()
        self.log = self.root / "docker.jsonl"
        self.env = os.environ.copy()
        self.env["PATH"] = str(self.tools) + os.pathsep + self.env["PATH"]
        self.env["RX_MET_INSTALL_PREFIX"] = str(self.root / "installed")
        self.env["FAKE_DOCKER_LOG"] = str(self.log)
        self.env["FAKE_VERIFY_CODE"] = str(self.root / "verify.py")
        docker = self.tools / "docker"
        docker.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with open(os.environ["FAKE_DOCKER_LOG"], "a") as stream:
    stream.write(json.dumps(args) + "\\n")
if args[:2] == ["image", "inspect"]:
    print("sha256:runtime")
elif args[0] == "run":
    code = sys.stdin.read()
    if code:
        compile(code, "bundle-verification", "exec")
        Path(os.environ["FAKE_VERIFY_CODE"]).write_text(code)
else:
    raise SystemExit("unexpected docker arguments")
''')
        docker.chmod(0o755)

    def installed(self, variant):
        version = (ROOT / "VERSION").read_text().strip()
        path = Path(self.env["RX_MET_INSTALL_PREFIX"]) / f"rx-met-v{version}-{variant}-linux-amd64"
        path.mkdir(parents=True)
        cpu = variant == "cpu"
        manifest = {
            "variant": variant,
            "runtime": {"image_tag": "runtime:" + variant},
            "compatibility": {
                "cuda_version": None if cpu else "12.6",
                "python_version": "3.10",
                "packages": {
                    "torch": "2.8.0+cpu" if cpu else "2.8.0+cu126",
                    "torchvision": "0.23.0+cpu" if cpu else "0.23.0+cu126",
                    "torchaudio": "2.8.0+cpu" if cpu else "2.8.0+cu126",
                    "onnxruntime" if cpu else "onnxruntime-gpu": "1.23.2",
                },
            },
        }
        (path / "manifest.json").write_text(json.dumps(manifest))

    def verify(self, *arguments, script="verify_bundle.sh"):
        result = subprocess.run([str(ROOT / "scripts/release" / script), *arguments],
                                env=self.env, input="", text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def test_cpu_manifest_uses_cpu_ort_and_never_requests_gpu(self):
        self.installed("cpu")
        commands = self.verify("--gpu", "cpu")
        runs = [command for command in commands if command[0] == "run"]
        self.assertEqual(len(runs), 2)
        for command in runs:
            self.assertNotIn("--gpus", command)
            self.assertIn("VERIFY_GPU=0", command)
            self.assertIn("EXPECTED_CUDA=none", command)
            self.assertIn("EXPECTED_ONNXRUNTIME=1.23.2", command)
            self.assertIn("EXPECTED_PYTHON=3.10", command)
        self.assertIn("CPU calibration/PTQ OK", Path(self.env["FAKE_VERIFY_CODE"]).read_text())

    def test_cuda_bundle_preserves_gpu_device_selection(self):
        self.installed("cu126")
        commands = self.verify("--gpu", "--gpu-device", "2", "cu126")
        runs = [command for command in commands if command[0] == "run"]
        for command in runs:
            self.assertEqual(command[command.index("--gpus") + 1], "device=2")
            self.assertIn("VERIFY_GPU=1", command)
            self.assertIn("EXPECTED_CUDA=12.6", command)

    def test_onnx_example_passes_inputs_and_output_through_cli(self):
        self.installed("cu126")
        model = self.root / "models" / "sample model.onnx"
        model.parent.mkdir()
        model.write_bytes(b"model")
        calibration = self.root / "calibration samples"
        calibration.mkdir()
        (calibration / "sample.npy").write_bytes(b"sample")
        output = self.root / "onnx output"
        base = self.root / "base config.json"
        base.write_text("{}")
        commands = self.verify(
            "--model", str(model), "--dataset-dir", str(calibration),
            "--base-config", str(base),
            "--output-dir", str(output), "--gpu-device", "2", "cu126",
            script="verify_onnx_ptq_example.sh",
        )
        run, = [command for command in commands if command[0] == "run"]
        self.assertEqual(run[run.index("python3") + 1:], [
            "/opt/rx-met/examples/quick_start_onnx_ptq.py",
            "--model", "/model/sample model.onnx", "--calib-dir", "/datasets/calib",
            "--output-dir", "/output", "--device", "cuda",
            "--base-config", "/config/base_config.json",
        ])
        self.assertIn(str(base) + ":/config/base_config.json:ro", run)
        self.assertFalse(any("node_override_config" in arg for arg in run))
        self.assertIn("--read-only", run)
        self.assertIn(str(calibration) + ":/datasets/calib:ro", run)
        self.assertIn(str(output / "cu126") + ":/output", run)
        self.assertEqual(run[run.index("--gpus") + 1], "device=2")

    def test_kws_example_mounts_both_explicit_configs_read_only(self):
        self.installed("cu126")
        (self.root / "_background_noise_").mkdir()
        base = self.root / "base config.json"
        overrides = self.root / "node overrides.json"
        base.write_text("{}")
        overrides.write_text("{}")
        commands = self.verify(
            "--dataset-dir", str(self.root), "--output-dir", str(self.root / "kws output"),
            "--base-config", str(base), "--node-override-config", str(overrides),
            "--rnn-type", "lstm", "cu126", script="verify_kws_example.sh",
        )
        run, = [command for command in commands if command[0] == "run"]
        self.assertIn(str(base) + ":/config/base_config.json:ro", run)
        self.assertIn(str(overrides) + ":/config/node_override_config.json:ro", run)
        self.assertEqual(run[run.index("python3") + 1:], [
            "-", "lstm", "--base-config", "/config/base_config.json",
            "--node-override-config", "/config/node_override_config.json",
        ])

    def test_examples_require_a_base_config_before_starting_docker(self):
        for script, options in (("verify_kws_example.sh", []),
                                ("verify_onnx_ptq_example.sh", ["--model", "model.onnx"])):
            with self.subTest(script=script):
                result = subprocess.run(
                    [str(ROOT / "scripts/release" / script), "--dataset-dir", str(self.root), *options],
                    env=self.env, text=True, capture_output=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--base-config", result.stderr)
                self.assertFalse(self.log.exists())

    def test_missing_override_file_is_not_silently_skipped(self):
        base = self.root / "base.json"
        base.write_text("{}")
        result = subprocess.run(
            [str(ROOT / "scripts/release/verify_kws_example.sh"), "--dataset-dir", str(self.root),
             "--config-file", str(base), "--quant-config", str(self.root / "missing.json")],
            env=self.env, text=True, capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--node-override-config", result.stderr)
        self.assertIn("missing.json", result.stderr)
        self.assertFalse(self.log.exists())


if __name__ == "__main__":
    unittest.main()
