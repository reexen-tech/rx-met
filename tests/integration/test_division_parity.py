"""Keep the public Torch and ONNX calibration paths on the same Div policy."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from onnx import TensorProto, helper, numpy_helper

from aimet_onnx import rx_quant as onnx_ptq
from aimet_onnx.quantsim import compute_encodings as onnx_calibration
from aimet_onnx.rx_ptq import evaluate_onnx_dataset
from aimet_torch import rx_quant as torch_ptq
from aimet_torch._base.nn.modules import custom
from aimet_torch.v2 import nn as quant_nn


class _MaskedDivide(torch.nn.Module):
    def __init__(self, keep):
        super().__init__()
        self.divide = custom.Divide()
        self.mask = custom.Where()
        self.register_buffer("keep", torch.from_numpy(keep))

    def forward(self, x, denominator):
        return self.mask(self.keep, self.divide(x, denominator), torch.zeros_like(x))


def _onnx_model(keep):
    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, keep.shape)

    graph = helper.make_graph([
        helper.make_node("Div", ["x", "denominator"], ["ratio"], name="divide"),
        helper.make_node("Where", ["keep", "ratio", "zeros"], ["y"], name="mask"),
    ], "masked", [tensor("x"), tensor("denominator")], [tensor("y")],
        [numpy_helper.from_array(keep, "keep"),
         numpy_helper.from_array(np.zeros(keep.shape, np.float32), "zeros")])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)


class DivisionParityTest(unittest.TestCase):
    def test_masked_division_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "base.json"
            config.write_text(json.dumps({
                "op_group": {"VE": {"is_quantized": False}},
                "op_type": {"Div": {"is_input_quantized": True}},
            }))
            keep = np.array([[True, False, False]])
            x = np.ones(keep.shape, np.float32)
            for name, api in (("torch", torch_ptq), ("onnx", onnx_ptq)):
                with self.subTest(frontend=name):
                    def feed(middle, last):
                        d = np.array([[1., middle, last]], np.float32)
                        if api is torch_ptq:
                            return torch.from_numpy(x), torch.from_numpy(d)
                        return {"x": x, "denominator": d}

                    model = _MaskedDivide(keep).eval() if api is torch_ptq else _onnx_model(keep)
                    safe = feed(.5, .25)
                    sim = api.QuantizationSimModel(model, safe, base_config_file=config)
                    logger = f"rx-met.{name}.division"
                    with self.assertNoLogs(logger, level="WARNING"):
                        api.compute_encodings(sim, [safe])
                    with self.assertLogs(logger, level="WARNING") as logs:
                        api.compute_encodings(sim, [feed(.5, 0.), feed(.5, 0.)])
                    self.assertEqual(len(logs.records), 1)
                    self.assertIn("new_denominator_zeros=0", logs.records[0].getMessage())
                    with self.assertRaisesRegex(ValueError, "batch=1.*divide.*new_denominator_zeros=1"):
                        api.compute_encodings(sim, [safe, feed(1e-5, .25)])
                    with self.assertRaisesRegex(RuntimeError, "校准未完成"):
                        api.export_onnx_json(sim, folder, "unsafe")

                    def validate(stage, current):
                        # The bad feed only appears in the validation set. Both
                        # final outputs would still be finite due to Where.
                        if api is torch_ptq:
                            current.model(*safe)
                            current.model(*feed(1e-5, .25))
                        else:
                            evaluate_onnx_dataset(current, [safe, feed(1e-5, .25)])

                    with self.assertRaisesRegex(ValueError, "stage=evaluation, batch=1.*divide"):
                        api.compute_encodings(sim, [safe], on_stage_end=validate)
                    with self.assertRaisesRegex(RuntimeError, "校准未完成"):
                        api.export_onnx_json(sim, folder, "unsafe_validation")

                    with self.assertRaisesRegex(ValueError, "divide.*new_denominator_zeros=1"):
                        if api is torch_ptq:
                            with quant_nn.compute_encodings(sim.model):
                                sim.model(*feed(1e-5, .25))
                        else:
                            with onnx_calibration(sim):
                                sim.session.run(None, feed(1e-5, .25))
                    with self.assertRaisesRegex(RuntimeError, "校准未完成"):
                        api.export_onnx_json(sim, folder, "unsafe_local")
