"""Exercise the public recipe through both standard PTQ frontends."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, TensorProto
import torch
from torch import nn

from aimet_onnx.rx_ptq.pipeline import (
    create_onnx_ptq_sim,
    export_onnx_json,
    load_onnx_ptq_artifacts,
)
from aimet_onnx.quantsim import load_encodings_to_sim
from aimet_torch.rx_export.export_onnx_json import export_onnx_json as export_torch_compiler
from aimet_torch.utils_rx import apply_mixed_precision_bitwidth
from aimet_torch.v2.nn import compute_encodings
from aimet_torch.v2.quantsim import QuantizationSimModel


class PortPolicyTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array(
            [[[-1.1, 0.3, 1.3, 0.71, 0.001, 0.997, 1.32, -0.2, 0]]], dtype=np.float32
        )
        self.feed = {"x": self.x}
        rules = {
            "defaults": {
                "activations": {
                    "is_input_quantized": False,
                    "is_output_quantized": False,
                    "unquantized_input_dtype": "bfloat16",
                    "unquantized_output_dtype": "float16",
                },
                "params": {
                    "weight": {"is_quantized": True, "bitwidth": 8},
                    "bias": {"is_quantized": False},
                },
            },
            "op_type": {"Conv": {"is_input_quantized": True, "input_bitwidth": 16}},
        }
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config_file = Path(directory.name) / "base_config.json"
        self.config_file.write_text(json.dumps(rules))

    def test_torch_explicit_switch_and_floating_ports(self):
        model = nn.Sequential(nn.ReLU(), nn.Conv1d(1, 1, 1)).eval()
        x = torch.from_numpy(self.x)
        sim = QuantizationSimModel(model, x, config_file=self.config_file, quant_scheme="tf")
        with self.assertRaisesRegex(ValueError, "output_bitwdith.*output_bitwidth"):
            apply_mixed_precision_bitwidth(
                sim.model,
                {
                    "layer_name_config": {
                        "0": {"input_bitwidth": 16, "output_bitwdith": 4}
                    }
                },
            )
        self.assertIsNone(sim.model[0].input_quantizers[0])
        self.assertEqual(sim.model[1].input_quantizers[0].bitwidth, 16)
        self.assertIsNone(sim.model[1].param_quantizers["bias"])
        sim.compute_encodings(lambda m: m(x))
        calibrated = sim.model[1].input_quantizers[0]
        apply_mixed_precision_bitwidth(sim.model, {"layer_name_config":{"0":{"input_bitwidth":16}}})
        self.assertIs(calibrated, sim.model[1].input_quantizers[0])
        expected = x.to(torch.bfloat16).float().relu().to(torch.float16).float()
        torch.testing.assert_close(sim.model[0](x), expected, atol=0, rtol=0)

    def test_torch_calibration_pauses_float_rounding_for_both_entry_points(self):
        x = torch.tensor([[-0.213, 0.42331, 1.12345]])

        def calibrate(dtype, use_sim_method):
            self.config_file.write_text(json.dumps({
                "defaults": {"activations": {
                    "is_input_quantized": False,
                    "is_output_quantized": False,
                }},
                "op_type": {
                    "Relu": {"unquantized_output_dtype": dtype},
                    "Sigmoid": {"is_input_quantized": True, "is_output_quantized": True},
                },
            }))
            model = nn.Sequential(nn.ReLU(), nn.Sigmoid()).eval()
            sim = QuantizationSimModel(
                model, x, config_file=self.config_file, quant_scheme="tf", default_output_bw=16
            )
            if use_sim_method:
                sim.compute_encodings(lambda module: module(x))
            else:
                with torch.no_grad(), compute_encodings(sim.model):
                    sim.model(x)
            sigmoid = sim.model[1]
            encodings = (
                sigmoid.export_input_encodings("0.6.1"),
                sigmoid.export_output_encodings("0.6.1"),
            )
            with torch.no_grad():
                evaluated = sim.model[0](x)
            return encodings, evaluated

        baseline, unrounded = calibrate("float32", use_sim_method=True)
        self.assertTrue(all(ports[0] for ports in baseline))
        expected = unrounded.bfloat16().float()
        self.assertFalse(torch.equal(expected, unrounded))
        for use_sim_method in (True, False):
            with self.subTest(use_sim_method=use_sim_method):
                encodings, evaluated = calibrate("bfloat16", use_sim_method)
                self.assertEqual(encodings, baseline)
                torch.testing.assert_close(evaluated, expected, rtol=0, atol=0)

    def test_onnx_local_grid_clean_graph_and_restored_precision(self):
        graph = helper.make_graph(
            [
                helper.make_node("Relu", ["x"], ["r"], name="relu"),
                helper.make_node("Conv", ["r", "W"], ["y"], name="conv"),
                helper.make_node("Identity", ["r"], ["z"], name="other"),
            ],
            "fork",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 9])],
            [
                helper.make_tensor_value_info(n, TensorProto.FLOAT, [1, 1, 9])
                for n in ("y", "z")
            ],
            [onnx.numpy_helper.from_array(np.array([[[1.234]]], np.float32), "W")],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
        )
        sim = create_onnx_ptq_sim(
            model, self.feed, config_file=self.config_file, quant_scheme="min_max"
        )
        alias = sim._rx_input_quantizers["conv", 0]
        self.assertTrue(sim.qc_quantize_op_dict[alias].enabled)
        self.assertEqual(sim.qc_quantize_op_dict[alias].bitwidth, 16)
        sim.compute_encodings([self.feed])
        before = sim.session.run(None, self.feed)
        expected = (
            torch.from_numpy(self.x)
            .to(torch.bfloat16)
            .float()
            .relu()
            .half()
            .float()
            .numpy()
        )
        np.testing.assert_array_equal(before[1], expected)
        with tempfile.TemporaryDirectory() as tmp:
            artifacts = export_onnx_json(sim, model, Path(tmp), "fork")
            clean = onnx.load(artifacts["onnx"])
            self.assertEqual(
                [n.op_type for n in clean.graph.node], ["Relu", "Conv", "Identity"]
            )
            self.config_file.unlink()
            pair = {key: artifacts[key] for key in ("onnx", "encodings")}
            restored = load_onnx_ptq_artifacts(pair, self.feed)
            for a, b in zip(before, restored.session.run(None, self.feed)):
                np.testing.assert_array_equal(a, b)

    def test_activation_granularity_is_independent_and_calibrates_per_channel(self):
        x = torch.tensor([[.01, .1, 1.], [.03, 2., 20.]])
        feed = {"x": x.numpy()}
        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"], name="0")], "relu",
            [helper.make_tensor_value_info(port, TensorProto.FLOAT, ["batch", 3])
             for port in ("x",)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3])])
        source = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        base = {
            "defaults": {"activations": {
                "is_input_quantized": True, "is_output_quantized": True,
                "input_bitwidth": 12, "output_bitwidth": 13,
                "output_per_channel_quantization": True,
            }},
            "op_type": {"Relu": {"input_per_channel_quantization": True}},
        }
        config = self.config_file
        config.write_text(json.dumps(base))
        empty_base = config.with_name("empty.json")
        empty_base.write_text("{}")
        for per_channel_input in (True, False):
            with self.subTest(per_channel_input=per_channel_input):
                override = {"layer_name_config": {"0": {
                    "input_per_channel_quantization": per_channel_input,
                    "output_per_channel_quantization": not per_channel_input,
                    **({"input_channel_axis": [1]} if per_channel_input else {}),
                }}}
                ts = QuantizationSimModel(nn.Sequential(nn.ReLU()).eval(), x, config_file=config,
                                          quant_scheme="tf")
                apply_mixed_precision_bitwidth(ts.model, override, verbose=False)
                ts.compute_encodings(lambda m: m(x))
                tq = (ts.model[0].input_quantizers[0], ts.model[0].output_quantizers[0])
                os = create_onnx_ptq_sim(source, feed, config_file=config, bitwidth_config_file=override,
                                         quant_scheme="min_max")
                os.compute_encodings([feed])
                oq = (os.qc_quantize_op_dict["x"], os.qc_quantize_op_dict["y"])
                per_channel_index = 0 if per_channel_input else 1
                for i, dims in enumerate(((1, 3), ()) if per_channel_input else ((), (1, 3))):
                    self.assertEqual(tuple(tq[i].shape), dims)
                    self.assertEqual((tq[i].bitwidth, oq[i].bitwidth), (12 + i, 12 + i))
                    self.assertEqual(len(oq[i].get_encodings()), 3 if dims else 1)
                self.assertEqual(oq[per_channel_index].quant_info.channelAxis, 1)
                self.assertEqual(len(set(tq[per_channel_index].get_scale().flatten().tolist())), 3)
                self.assertEqual(len({e.delta for e in oq[per_channel_index].get_encodings()}), 3)
                x_eval = x[:1] * .72
                with torch.no_grad():
                    expected = ts.model(x_eval).numpy()
                actual = os.session.run(None, {"x": x_eval.numpy()})[0]
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)
                raw = config.with_name("activation.encodings")
                os._export_encodings(str(raw))
                restored = create_onnx_ptq_sim(source, feed, base_config_file=empty_base, quant_scheme="min_max")
                load_encodings_to_sim(restored, str(raw), strict=False)
                np.testing.assert_array_equal(restored.session.run(None, {"x": x_eval.numpy()})[0], actual)
                with self.assertRaisesRegex(ValueError, "compiler.*per-channel activation"):
                    export_onnx_json(os, source, config.parent / "onnx", "relu")
                with self.assertRaisesRegex(ValueError, "compiler.*per-channel activation"):
                    export_torch_compiler(ts, str(config.parent / "torch"), "relu", x)

        invalid = {"layer_name_config": {"0": {"input_channel_axis": -3}}}
        with self.assertRaisesRegex(ValueError, r"input\[0\].*axis"):
            create_onnx_ptq_sim(source, feed, config_file=config, bitwidth_config_file=invalid)
        with self.assertRaisesRegex(ValueError, r"input\[0\].*axis"):
            apply_mixed_precision_bitwidth(ts.model, {"layer_name_config": {"0": {
                "input_channel_axis": -3,
            }}}, verbose=False)
