"""Resize geometry must stay exact while feature and shared data uses quantize."""

import json
import unittest

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from aimet_onnx.rx_ptq import load_onnx_ptq_artifacts
from aimet_onnx.rx_ptq.input_quantization import input_quantizer
from aimet_onnx.rx_quant import QuantizationSimModel, compute_encodings, export_onnx_json
from tests.support.onnx import OnnxFixture


def _resize_model(*, use_sizes=False, shared=False):
    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    scales = np.array([] if use_sizes else [1, 1, 2, 2], np.float32)
    params = [numpy_helper.from_array(np.empty(0, np.float32), "roi"),
              numpy_helper.from_array(scales, "scales")]
    resize_inputs = ["x", "roi", "scales"]
    if use_sizes:
        params.append(numpy_helper.from_array(np.array([1, 1, 16, 16], np.int64), "sizes"))
        resize_inputs.append("sizes")
    nodes = [helper.make_node("Resize", resize_inputs, ["y"], name="up", mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor")]
    inputs = [info("x", [1, 1, 8, 8])]
    outputs = [info("y", [1, 1, 16, 16])]
    if shared:
        inputs.append(info("v", [4]))
        outputs.append(info("z", [4]))
        nodes.append(helper.make_node("Add", ["v", "scales"], ["z"], name="add"))
    return helper.make_model(helper.make_graph(nodes, "resize", inputs, outputs, params),
                             opset_imports=[helper.make_opsetid("", 12)], ir_version=8)


class ResizeControlTest(unittest.TestCase):
    def _roundtrip(self, *, use_sizes=False, shared=False, override_add=False):
        fixture = OnnxFixture(self)
        model = _resize_model(use_sizes=use_sizes, shared=shared)
        feed = {"x": np.linspace(-1, 1, 64, dtype=np.float32).reshape(1, 1, 8, 8)}
        if shared:
            feed["v"] = np.linspace(0, 1, 4, dtype=np.float32)
        config = fixture.path / "base.json"
        config.write_text(json.dumps({
            "op_group": {"VE": {"is_quantized": True}},
            "defaults": {"power_of_2": {"enabled": True}},
        }))
        overrides = {"up": {"is_input_quantized": True}}
        if override_add:
            overrides["add"] = {"is_input_quantized": True, "input_bitwidth": [8, 4]}
        sim = QuantizationSimModel(
            model, feed, base_config_file=config, providers=("CPUExecutionProvider",),
            node_override_config_file={"layer_name_config": overrides},
        )

        def check_ports(current):
            ops = current.connected_graph.get_all_ops()
            up = next(n for n in current.model.model.graph.node if n.name == "up")
            self.assertEqual(list(up.input[1:]), list(model.graph.node[0].input[1:]))
            for index in range(1, len(up.input)):
                self.assertIsNone(input_quantizer(current, ops["up"], index))
            self.assertTrue(input_quantizer(current, ops["up"], 0).enabled)
            if shared:
                data = input_quantizer(current, ops["add"], 1)
                self.assertTrue(data.enabled)
                self.assertEqual(data.bitwidth, 4 if override_add else 8)

        # An empty ROI must never reach a QDQ kernel during calibration.
        check_ports(sim)
        stages = []

        def check_shape(stage, current):
            stages.append(stage)
            self.assertEqual(current.session.run(None, feed)[0].shape, (1, 1, 16, 16))

        compute_encodings(sim, [feed], on_stage_end=check_shape)
        self.assertEqual(stages, ["ptq", "po2"])
        artifacts = export_onnx_json(sim, fixture.path, "resize")
        stored = onnx.load(artifacts["onnx"])
        tensors = {t.name: numpy_helper.to_array(t) for t in stored.graph.initializer}
        for param in model.graph.initializer:
            np.testing.assert_array_equal(tensors[param.name], numpy_helper.to_array(param))
        encodings = json.loads(artifacts["encodings"].read_text())
        activations = encodings["activation_encodings"]
        self.assertEqual(set(activations["up"]["input"]), {"0"})
        self.assertTrue({"roi", "scales", "sizes"}.isdisjoint(encodings["param_encodings"]))
        if shared:
            self.assertIn("1", activations["add"]["input"])
        restored = load_onnx_ptq_artifacts(artifacts, feed, providers=("CPUExecutionProvider",))
        check_ports(restored)
        for before, after in zip(sim.session.run(None, feed), restored.session.run(None, feed)):
            np.testing.assert_array_equal(before, after)

    def test_empty_roi_and_exact_scales(self):
        self._roundtrip()

    def test_empty_scales_with_sizes(self):
        self._roundtrip(use_sizes=True)

    def test_shared_scales_quantize_on_add_only(self):
        self._roundtrip(shared=True)

    def test_shared_scales_use_add_override_only_on_data_port(self):
        self._roundtrip(shared=True, override_add=True)
