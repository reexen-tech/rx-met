"""Regression tests for TopK fed by a gathered vector length."""

import unittest

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from aimet_onnx.rx_ptq.topk import normalize_topk_length


def _model(dims, index=(-1,), axis=0, **shape_attrs):
    return helper.make_model(helper.make_graph([
        helper.make_node("Identity", ["x"], ["data"]),
        helper.make_node("Shape", ["data"], ["shape"], **shape_attrs),
        helper.make_node("Gather", ["shape", "idx"], ["k"], axis=axis),
        helper.make_node("TopK", ["data", "k"], ["y", "indices"]),
    ], "length", [helper.make_tensor_value_info("x", TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, dims)],
        [numpy_helper.from_array(np.asarray(index, np.int64), "idx")]),
        opset_imports=[helper.make_opsetid("", 15)], ir_version=8)


class TopKLengthTest(unittest.TestCase):
    def test_static_export_removes_only_unreferenced_lookup(self):
        model = _model([4])
        model = onnx.shape_inference.infer_shapes(model)
        normalized = normalize_topk_length(model)
        self.assertNotIn("Gather", [n.op_type for n in normalized.graph.node])
        self.assertFalse(normalized.graph.initializer)
        self.assertNotIn("k", [v.name for v in normalized.graph.value_info])
        onnx.checker.check_model(normalized, full_check=True)
        self.assertIs(normalize_topk_length(normalized), normalized)

    def test_length_remains_dynamic_and_other_consumers_are_preserved(self):
        for idx, axis in [(-1, 0), (0, -1)]:
            model = _model(["N"], [idx], axis)
            model.graph.output.append(helper.make_tensor_value_info("k", TensorProto.INT64, [1]))
            original = model.SerializeToString()
            normalized = normalize_topk_length(model)
            self.assertEqual(model.SerializeToString(), original)
            self.assertEqual(normalized.graph.node[-1].input[1], "shape")
            session = ort.InferenceSession(normalized.SerializeToString(), providers=["CPUExecutionProvider"])
            for size in (2, 7):
                x = np.arange(size, dtype=np.float32)
                y, k = session.run(None, {"x": x})
                np.testing.assert_array_equal(y, x[::-1])
                np.testing.assert_array_equal(k, [size])

    def test_ambiguous_patterns_are_unchanged(self):
        dynamic = _model([4])
        dynamic.graph.input.append(helper.make_tensor_value_info("idx", TensorProto.INT64, [1]))
        for model in (dynamic, _model([2, 3]), _model([4], 0), _model([4], [0, 0]),
                      _model([4], [1]), _model([4], start=1), _model([4], end=0)):
            before = model.SerializeToString()
            self.assertEqual(normalize_topk_length(model).SerializeToString(), before)
