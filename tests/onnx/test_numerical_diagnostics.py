"""Regression checks for nonfinite calibration and evaluation inputs."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, TensorProto

from aimet_onnx.rx_ptq.evaluation import evaluate_onnx_dataset
from aimet_onnx.numerical_diagnostics import describe
from aimet_onnx.percentile import _CalibrationSession
from aimet_common.rx_native_grids import prepare_boundary_update


class NumericalDiagnosticsTest(unittest.TestCase):
    def test_replay_binds_only_failed_branch_to_cpu_and_preserves_scalar_inputs(self):
        import onnxruntime as ort

        def scalar(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [])

        model = helper.make_model(helper.make_graph([
            helper.make_node("Identity", ["a"], ["other"]),
            helper.make_node("Div", ["a", "b"], ["ratio"], name="divide"),
            helper.make_node("Identity", ["ratio"], ["y"]),
        ], "ratio", [scalar("a"), scalar("b")], [scalar("other"), scalar("y")]),
            opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "scalar.onnx"
            onnx.save(model, path)
            feed = {"a": np.array(1, np.float32), "b": np.array(0, np.float32)}
            bound = []
            bind = ort.IOBinding.bind_output

            def capture(binding, name, device_type="cpu", **kwargs):
                bound.append((name, device_type))
                return bind(binding, name, device_type, **kwargs)

            with patch.object(ort.IOBinding, "bind_output", capture):
                with self.assertRaisesRegex(ValueError, "divide .*denominator_zeros=1"):
                    evaluate_onnx_dataset(path, [feed])
            self.assertIn(("ratio", "cpu"), bound)
            self.assertNotIn(("other", "cpu"), bound)
            with patch("aimet_onnx.numerical_diagnostics._REPLAY_BATCH_SIZE", 1):
                with self.assertRaisesRegex(ValueError, "divide .*denominator_zeros=1"):
                    evaluate_onnx_dataset(path, [feed])
            with patch.object(ort.InferenceSession, "run_with_iobinding", side_effect=RuntimeError("probe")):
                with self.assertRaisesRegex(ValueError, "Output 1 contains NaN or Inf .*diagnostic replay failed: probe"):
                    evaluate_onnx_dataset(path, [feed])

    def test_division_reports_first_bad_tensor_and_preserves_valid_path(self):
        def info(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [2])
        model = helper.make_model(helper.make_graph([
            helper.make_node("Div", ["a", "b"], ["ratio"], name="normalize"),
            helper.make_node("Identity", ["ratio"], ["y"], name="next"),
        ], "ratio", [info("a"), info("b")], [info("y")]),
            opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "norm.onnx"
            onnx.save(model, path)
            feed = {"a": np.array([0, 1], np.float32), "b": np.ones(2, np.float32)}
            with patch("aimet_onnx.numerical_diagnostics.trace_nonfinite") as replay:
                evaluate_onnx_dataset(path, [feed])
                replay.assert_not_called()
            feed["b"][:] = 0
            with self.assertRaisesRegex(ValueError, r"normalize .*tensor=ratio.*NaN=1.*denominator_zeros=2") as err:
                evaluate_onnx_dataset(path, [feed])
            self.assertIn("分母 normalize.input[1]", str(err.exception))
            self.assertIn("浮点模型", str(err.exception))
            self.assertNotIn("layer_name_config", str(err.exception))

    def test_division_suggests_only_related_nodes_and_reports_actual_rounding(self):
        model = helper.make_model(helper.make_graph([
            helper.make_node("Sqrt", ["a"], ["root"], name="sqrt"),
            helper.make_node("QcQuantizeOp", ["root"], ["q"], name="internal", domain="aimet"),
            helper.make_node("Div", ["x", "q"], ["y"], name="divide"),
        ], "norm", [], []))
        values = {"q": np.zeros(2), "root": np.array([.001, 0.])}
        result = describe(model, "y", np.array([np.inf, np.nan]), values=values)
        self.assertIn("其中 1 个值在该量化步骤由非零变为零", result)
        rules = json.loads(result.splitlines()[-1])["layer_name_config"]
        self.assertEqual(rules, {"sqrt": {"is_quantized": False}, "divide": {"is_quantized": False}})
        values["root"][:] = 0.
        result = describe(model, "y", np.array([np.inf, np.nan]), values=values)
        self.assertIn("量化前已为零", result)
        self.assertNotIn("由非零变为零", result)

    def test_histogram_diagnostic_identifies_mask_port(self):
        model = helper.make_model(helper.make_graph([
            helper.make_node("Constant", [], ["mask"], name="mask_constant", value_float=float("-inf")),
            helper.make_node("Where", ["cond", "mask", "x"], ["y"], name="masked_fill"),
        ], "mask", [], []))
        from unittest.mock import Mock
        collector, quantizer = Mock(), Mock()
        collector.run.return_value = [np.array(-np.inf, np.float32)]
        quantizer.update_encoding_stats.side_effect = RuntimeError("No finite observation")
        session = _CalibrationSession(None, collector, {"mask": quantizer}, set(), model)
        with self.assertRaisesRegex(RuntimeError, r"mask_constant.*-Inf=1.*masked_fill.input\[1\]") as err:
            session.run(["mask"], {})
        self.assertEqual(json.loads(str(err.exception).splitlines()[-1]),
                         {"layer_name_config": {"masked_fill": {"is_input_quantized": False}}})

    def test_native_boundary_update_preserves_both_directions(self):
        class Native:
            _quant_params_locked = False
            def export_quant_params_to_aimet_format(self, *args, **kwargs):
                return {"activation_encodings": {"gru": {}}}

            def load_quant_params_from_aimet_format(self, *args, **kwargs):
                for field in fields:
                    setattr(self, field, None)
                return True

        fields = ["quant_ranges", "quant_ranges_reverse", "hist_collectors", "hist_collectors_reverse"]
        native = Native()
        for key in fields:
            setattr(native, key, object())
        state = prepare_boundary_update(native, "gru", {})
        for key in fields:
            self.assertIs(state[key], getattr(native, key))
