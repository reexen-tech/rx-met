"""A masked final output must not hide a new zero in a Div denominator."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aimet_onnx.rx_quant import QuantizationSimModel, compute_encodings, export_onnx_json
from aimet_onnx.rx_ptq import evaluate_onnx_dataset
from aimet_onnx.rx_ptq.division import DivisionGuard


def _feed(middle):
    return {"denominator": np.array([1., middle, 0.], dtype=np.float32)}


class DivisionGuardTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        graph = helper.make_graph([
            helper.make_node("Div", ["ones", "denominator"], ["ratio"], name="divide_features"),
            helper.make_node("Where", ["keep", "ratio", "zeros"], ["y"], name="mask"),
        ], "masked_division",
            [helper.make_tensor_value_info("denominator", TensorProto.FLOAT, [3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3])],
            [numpy_helper.from_array(np.ones(3, np.float32), "ones"),
             numpy_helper.from_array(np.zeros(3, np.float32), "zeros"),
             numpy_helper.from_array(np.array([True, False, False]), "keep")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        config = self.root / "config.json"
        # Keep the masked infinity out of output calibration statistics.
        config.write_text(json.dumps({
            "op_group": {"VE": {"is_quantized": False}},
            "op_type": {"Div": {"is_input_quantized": True}},
        }))
        self.sim = QuantizationSimModel(model, _feed(.5), base_config_file=config,
                                        providers=("CPUExecutionProvider",))

    def test_original_masked_zero_warns_once_per_node_and_allows_export(self):
        feed = _feed(.5)
        with self.assertLogs("rx-met.onnx.division", level="WARNING") as warnings:
            compute_encodings(self.sim, [feed, feed])
        self.assertEqual(len(warnings.records), 1)
        message = warnings.records[0].getMessage()
        self.assertIn("node=divide_features", message)
        self.assertIn("denominator_zeros=1", message)
        self.assertIn("new_denominator_zeros=0", message)
        output, = self.sim.session.run(None, feed)
        np.testing.assert_allclose(output, [1., 0., 0.], atol=.01)
        artifacts = export_onnx_json(self.sim, self.root, "masked")
        self.assertTrue(Path(artifacts["onnx"]).is_file())

    def test_no_warning_when_denominators_are_nonzero(self):
        with self.assertNoLogs("rx-met.onnx.division", level="WARNING"):
            compute_encodings(self.sim, [{"denominator": np.ones(3, np.float32)}])

    def test_separate_validation_feed_blocks_export(self):
        compute_encodings(self.sim, [_feed(.5)])
        with self.assertRaisesRegex(ValueError, "divide_features"):
            evaluate_onnx_dataset(self.sim, [_feed(1e-5)])
        with self.assertRaises(RuntimeError):
            self.sim.export(str(self.root), "unsafe")

    def test_callback_reuses_only_unchanged_samples_within_each_stage(self):
        feed = _feed(.5)
        calls = []
        check = DivisionGuard.check

        def count(guard, sample, batch, stage):
            calls.append(stage)
            check(guard, sample, batch, stage)

        def evaluate(stage, sim):
            evaluate_onnx_dataset(sim, [feed])
            if stage == "po2":
                feed["denominator"][1] = 1e-5
                evaluate_onnx_dataset(sim, [feed])

        with patch.object(DivisionGuard, "check", count):
            with self.assertRaisesRegex(ValueError, "stage=evaluation"):
                compute_encodings(self.sim, [feed], on_stage_end=evaluate)
        self.assertEqual(calls, ["ptq", "po2", "evaluation"])

    def test_direct_calibration_catches_masked_division_and_can_retry(self):
        with self.assertRaisesRegex(ValueError, "divide_features"):
            self.sim.compute_encodings([_feed(1e-5)])
        with self.assertRaises(RuntimeError):
            self.sim.export(str(self.root), "unsafe")
        self.sim.compute_encodings([_feed(.5)])
        self.sim.export(str(self.root), "safe")

    def test_callback_calibration_catches_masked_division(self):
        with self.assertRaisesRegex(ValueError, "divide_features"):
            self.sim.compute_encodings(lambda session: session.run(None, _feed(1e-5)))

    def test_po2_can_introduce_a_zero_after_ptq(self):
        feed = _feed(.006)
        feed["denominator"][0] = 1.3
        seen = []
        with self.assertRaisesRegex(ValueError, "stage=po2"):
            compute_encodings(self.sim, [feed], on_stage_end=lambda name, sim: seen.append(name))
        self.assertEqual(seen, ["ptq"])

    def test_new_zero_in_later_feed_blocks_export_until_recalibration(self):
        # Reusing an input buffer is legal for a streaming calibration loader.
        def batches():
            feed = _feed(.5)
            for middle in (.5, 1e-5, .5):
                feed["denominator"][1] = middle
                yield feed

        with self.assertLogs("rx-met.onnx.division", level="WARNING") as warnings:
            with self.assertRaisesRegex(ValueError, r"batch=1.*divide_features.*new_denominator_zeros=1"):
                compute_encodings(self.sim, batches())
        self.assertEqual(len(warnings.records), 1)
        with self.assertRaises(RuntimeError):
            export_onnx_json(self.sim, self.root, "unsafe")
        compute_encodings(self.sim, [_feed(.5)])
        artifacts = export_onnx_json(self.sim, self.root, "safe")
        self.assertTrue(Path(artifacts["onnx"]).is_file())
