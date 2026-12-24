"""Torch controls keep their values and the ONNX data-port numbering."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from aimet_torch._base.nn.modules import custom
from aimet_torch.rx_quant import (
    QuantizationSimModel, apply_node_override_config, compute_encodings, export_onnx_json,
)
from aimet_torch.rx_rules import _is_control_input


class _Branches(nn.Module):
    def __init__(self):
        super().__init__()
        self.choose = custom.Where()
        self.resize = nn.Upsample(scale_factor=2., mode="nearest")

    def forward(self, x, other):
        return self.resize(self.choose(x > 0, x, other))


class TorchControlPortsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps({
            "op_group": {"VE": {"is_quantized": True}},
            "defaults": {"activations": {
                "is_input_quantized": True, "unquantized_input_dtype": "float16",
            }},
        }))
        x = torch.tensor([[[[-1., 2.], [3., -4.]]]])
        self.inputs = (x, -x)

    def test_overrides_do_not_enable_a_condition_when_dtype_metadata_is_absent(self):
        sim = QuantizationSimModel(_Branches().eval(), self.inputs, base_config_file=self.config)
        sim.model._rx_port_roles.pop("choose")
        apply_node_override_config(sim, {"layer_name_config": {"choose": {
            "is_input_quantized": True, "input_bitwidth": 16}}})
        layer = sim.model.choose
        self.assertIsNone(layer.input_quantizers[0])
        self.assertEqual([q.bitwidth for q in layer.input_quantizers[1:]], [16, 16])
        self.assertIsNone(layer._rx_fp_ports[0][0])
        apply_node_override_config(sim, {"layer_name_config": {"choose": {
            "is_input_quantized": False}}})
        self.assertEqual(list(layer._rx_fp_ports[0]), [None, "float16", "float16"])

    def test_export_preserves_where_and_resize_data_slots(self):
        sim = QuantizationSimModel(_Branches().eval(), self.inputs, base_config_file=self.config)
        compute_encodings(sim, [self.inputs])
        artifacts = export_onnx_json(sim, self.root, "model")
        acts = json.loads(artifacts["encodings"].read_text())["activation_encodings"]
        self.assertEqual(set(acts["choose"]["input"]), {"1", "2"})
        self.assertEqual(set(acts["resize"]["input"]), {"0"})

    def test_torch_call_arguments_map_to_onnx_ports(self):
        self.assertTrue(_is_control_input(custom.Interpolate(), "Interpolate", 2))
        self.assertTrue(_is_control_input(custom.IndexSelect(), "Gather", 2))
        self.assertTrue(_is_control_input(nn.Embedding(2, 3), "Gather", 0))
        self.assertFalse(_is_control_input(custom.Pad(), "Pad", 3))

    def test_elementwise_max_min_keep_both_data_inputs(self):
        class Pairwise(nn.Module):
            def __init__(self):
                super().__init__()
                self.max = custom.Max()
                self.min = custom.Min()

            def forward(self, x, y):
                return self.min(self.max(x, y), y)

        sim = QuantizationSimModel(Pairwise().eval(), self.inputs, base_config_file=self.config)
        for layer in (sim.model.max, sim.model.min):
            self.assertEqual(len(layer.input_quantizers), 2)
            self.assertTrue(all(q is not None for q in layer.input_quantizers))
