"""Data port numbers must survive Torch export and ONNX recalibration."""

import json
import tempfile
import unittest
from pathlib import Path

import onnx
import torch
from torch import nn

from aimet_onnx import rx_quant as onnx_ptq
from aimet_torch import rx_quant as torch_ptq
from aimet_torch._base.nn.modules import custom


class _SelectAndResize(nn.Module):
    def __init__(self):
        super().__init__()
        self.select = custom.Where()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x, other):
        return self.up(self.select(x > 0, x, other))


class ControlPortParityTest(unittest.TestCase):
    def test_torch_export_and_onnx_recalibration_keep_original_data_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base.json"
            base.write_text(json.dumps({"op_group": {"VE": {"is_quantized": True}}}))
            x = torch.linspace(-1, 1, 64).reshape(1, 1, 8, 8)
            inputs = (x, -x)
            sim = torch_ptq.QuantizationSimModel(_SelectAndResize().eval(), inputs, base_config_file=base)
            torch_ptq.compute_encodings(sim, [inputs])
            first = torch_ptq.export_onnx_json(sim, root, "torch_model")
            model = onnx.load(first["onnx"])
            self.assertEqual(len(model.graph.input), 2)
            feed = {v.name: t.numpy() for v, t in zip(model.graph.input, inputs)}
            sim = onnx_ptq.QuantizationSimModel(model, feed, base_config_file=base,
                                               providers=("CPUExecutionProvider",))
            onnx_ptq.compute_encodings(sim, [feed])
            second = onnx_ptq.export_onnx_json(sim, root, "onnx_model")
            for artifacts in (first, second):
                with self.subTest(model=artifacts["onnx"]):
                    graph = onnx.load(artifacts["onnx"]).graph
                    grids = json.loads(Path(artifacts["encodings"]).read_text())["activation_encodings"]
                    for op, slots in (("Where", {"1", "2"}), ("Resize", {"0"})):
                        node, = [n for n in graph.node if n.op_type == op]
                        self.assertEqual(set(grids[node.name]["input"]), slots)
