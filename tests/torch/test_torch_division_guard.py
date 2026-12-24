"""Quantized PyTorch Div denominators must be checked before downstream masking."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from aimet_torch._base.nn.modules import custom
from aimet_torch.rx_export.export_onnx_json import export_onnx_json as export_artifacts
from aimet_torch.rx_quant import QuantizationSimModel, compute_encodings, export_onnx_json
from aimet_torch.v2 import nn as quant_nn


class _MaskedDivision(nn.Module):
    def __init__(self):
        super().__init__()
        self.divide_features = custom.Divide()
        self.mask = custom.Where()
        self.register_buffer("keep", torch.tensor([[True, False, False]]))

    def forward(self, numerator, denominator):
        ratio = self.divide_features(numerator, denominator)
        return self.mask(self.keep, ratio, torch.zeros_like(numerator))


class _UpstreamDivision(_MaskedDivision):
    def __init__(self):
        super().__init__()
        self.upstream = nn.ReLU()

    def forward(self, numerator, denominator):
        return super().forward(numerator, self.upstream(denominator))


class _FunctionalDivision(nn.Module):
    def __init__(self):
        super().__init__()
        self.upstream = nn.ReLU()

    def forward(self, numerator, denominator):
        return torch.nan_to_num(numerator / self.upstream(denominator))


class _RepeatedDivision(_MaskedDivision):
    def forward(self, numerator, denominator):
        first = self.divide_features(numerator, torch.ones_like(numerator))
        return super().forward(first, denominator)


def _inputs(middle=.5, last=0.):
    return torch.ones(1, 3), torch.tensor([[1., middle, last]])


class TorchDivisionGuardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)


    def _sim(self, model=None, rules=None):
        config = self.root / "config.json"
        config.write_text(json.dumps({
            "op_group": {"VE": {"is_quantized": False}},
            "op_type": rules or {"Div": {"is_input_quantized": True}},
        }))
        return QuantizationSimModel((model or _MaskedDivision()).eval(), _inputs(), base_config_file=config)

    def test_existing_masked_zero_warns_once(self):
        sim = self._sim()
        with self.assertLogs("rx-met.torch.division", level="WARNING") as warnings:
            compute_encodings(sim, [_inputs(), _inputs()])
        self.assertEqual(len(warnings.records), 1)
        message = warnings.records[0].getMessage()
        self.assertIn("divide_features", message)
        self.assertIn("denominator_zeros=1", message)
        self.assertIn("new_denominator_zeros=0", message)
        torch.testing.assert_close(sim.model(*_inputs()), torch.tensor([[1., 0., 0.]]),
                                   atol=.01, rtol=0)

    def test_nonzero_denominators_are_silent(self):
        sim = self._sim()
        with self.assertNoLogs("rx-met.torch.division", level="WARNING"):
            compute_encodings(sim, [_inputs(last=.25)])

    def test_failure_restores_training_state_and_removes_temporary_hooks(self):
        sim = self._sim()
        sim.model.train()
        sim.model.mask.eval()

        def snapshot():
            return [(m.training, tuple(m._forward_pre_hooks), tuple(m._forward_hooks))
                    for m in sim.model.modules()]

        previous = snapshot()
        with self.assertRaisesRegex(ValueError, "divide_features"):
            compute_encodings(sim, [_inputs(1e-5)])
        self.assertEqual(snapshot(), previous)

    def test_upstream_rounding_is_detected_even_with_float_divide(self):
        sim = self._sim(_UpstreamDivision(), {"Relu": {"is_output_quantized": True}})
        with self.assertRaisesRegex(ValueError, "divide_features.*new_denominator_zeros=1"):
            compute_encodings(sim, [_inputs(1e-5, .25)])

    def test_functional_division_after_quantized_relu(self):
        sim = self._sim(_FunctionalDivision(), {"Relu": {"is_output_quantized": True}})
        with self.assertRaisesRegex(ValueError, "Div.*new_denominator_zeros=1"):
            compute_encodings(sim, [_inputs(1e-5, .25)])

    def test_shared_module_checks_each_invocation(self):
        sim = self._sim(_RepeatedDivision())
        with self.assertRaisesRegex(ValueError, "divide_features.*new_denominator_zeros=1"):
            compute_encodings(sim, [_inputs(1e-5, .25)])

    def test_direct_callback_calibration_cannot_export_after_new_zero(self):
        sim = self._sim()
        with self.assertRaisesRegex(ValueError, "divide_features.*new_denominator_zeros=1"):
            sim.compute_encodings(lambda model: model(*_inputs(1e-5, .25)))
        with self.assertRaises(RuntimeError):
            sim.export(str(self.root), "unsafe", _inputs())
        with self.assertRaisesRegex(RuntimeError, "校准未完成"):
            export_artifacts(sim, str(self.root), "unsafe", _inputs())

    def test_local_calibration_checks_functional_division_and_can_retry(self):
        sim = self._sim(_FunctionalDivision(), {"Relu": {"is_output_quantized": True}})
        with self.assertRaisesRegex(ValueError, "Div.*new_denominator_zeros=1"):
            with quant_nn.compute_encodings(sim.model):
                sim.model(*_inputs(1e-5, .25))
        with self.assertRaisesRegex(RuntimeError, "校准未完成"):
            export_onnx_json(sim, self.root, "unsafe")
        with quant_nn.compute_encodings(sim.model):
            sim.model(*_inputs(.5, .25))
        self.assertFalse(sim._rx_calibration_incomplete)

    def test_validation_callback_checks_kwargs_and_removes_hooks(self):
        sim = self._sim()
        safe = _inputs(.5, .25)
        hooks = tuple(sim.model._forward_pre_hooks), tuple(sim.model._forward_hooks)

        def validate(stage, current):
            if stage == "po2":
                current.model(numerator=safe[0], denominator=_inputs(1e-5, .25)[1])

        with self.assertRaisesRegex(ValueError, "stage=evaluation.*divide_features"):
            compute_encodings(sim, [safe], on_stage_end=validate)
        self.assertEqual((tuple(sim.model._forward_pre_hooks), tuple(sim.model._forward_hooks)), hooks)
        compute_encodings(sim, [safe], on_stage_end=lambda stage, current: current.model(*safe))
        self.assertFalse(sim._rx_calibration_incomplete)

    def test_po2_introduces_a_zero_after_ptq(self):
        sim = self._sim()
        sample = _inputs(.006, .25)
        sample[1][0, 0] = 1.3
        stages = []
        with self.assertRaisesRegex(ValueError, "stage=po2"):
            compute_encodings(sim, [sample], on_stage_end=lambda stage, _: stages.append(stage))
        self.assertEqual(stages, ["ptq"])

    def test_new_masked_zero_blocks_export_until_recalibration(self):
        sim = self._sim()

        def batches():
            args = _inputs()
            for middle in (.5, 1e-5, .5):
                args[1][0, 1] = middle
                yield args

        with self.assertLogs("rx-met.torch.division", level="WARNING") as warnings:
            with self.assertRaisesRegex(ValueError, r"batch=1.*divide_features.*new_denominator_zeros=1"):
                compute_encodings(sim, batches())
        self.assertEqual(len(warnings.records), 1)
        with self.assertRaises(RuntimeError):
            export_onnx_json(sim, self.root, "unsafe")
        compute_encodings(sim, [_inputs(last=.25)])
        artifacts = export_onnx_json(sim, self.root, "safe")
        self.assertTrue(artifacts["onnx"].is_file())
