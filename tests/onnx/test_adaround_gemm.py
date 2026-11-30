"""AdaRound's local reconstruction must match ONNX Gemm coefficients."""

from types import SimpleNamespace
import unittest

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper, numpy_helper

from aimet_common import libpymo
from aimet_onnx.adaround.adaround_optimizer import AdaroundOptimizer
from aimet_onnx.adaround.adaround_tensor_quantizer import AdaroundTensorQuantizer
from aimet_onnx.adaround.utils import ModuleInfo


class AdaroundGemmTest(unittest.TestCase):
    def case(self, *, alpha=None, beta=None, trans_b=False, bias_shape=(3,)):
        inputs = torch.tensor([[.7, -.4, .2, .9], [-.3, .8, .6, -.5]])
        weights = torch.tensor([[.17, -.31, .43], [.29, .53, -.67],
                                [-.47, .61, .73], [.83, -.97, .19]])
        if trans_b:
            weights = weights.t().contiguous()
        attributes = {"transB": int(trans_b)}
        if alpha is not None:
            attributes["alpha"] = float(alpha)
        if beta is not None:
            attributes["beta"] = float(beta)
        names = ["x", "w"]
        module = ModuleInfo()
        module.type = "Gemm"
        module.transposed_params = trans_b
        if bias_shape is not None:
            bias = np.linspace(-.37, .41, num=int(np.prod(bias_shape)),
                               dtype=np.float32).reshape(bias_shape)
            module.params["bias"] = SimpleNamespace(tensor=numpy_helper.from_array(bias, "b"))
            names.append("b")
        node = helper.make_node("Gemm", names, ["y"], name="fc", **attributes)
        module.attributes = node.attribute
        encodings = []
        for scale in (.125, .25, .5):
            encoding = libpymo.TfEncoding()
            encoding.bw, encoding.delta, encoding.offset = 8, scale, -128
            encoding.min, encoding.max = -128 * scale, 127 * scale
            encodings.append(encoding)
        quantizer = AdaroundTensorQuantizer(8, True, encodings, 0 if trans_b else 1)
        return inputs, weights, module, node, quantizer

    @staticmethod
    def reference(inputs, weights, module, node):
        initializers = [numpy_helper.from_array(weights.detach().numpy(), "w")]
        if "bias" in module.params:
            initializers.append(module.params["bias"].tensor)
        graph = helper.make_graph([node], "adaround-gemm",
            [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, list(inputs.shape))],
            [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 3])], initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(model.SerializeToString(), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        return session.run(None, {"x": inputs.numpy()})[0]

    def check_output(self, *, soft, **kwargs):
        inputs, weights, module, node, quantizer = self.case(**kwargs)
        rounded = quantizer.adaround_weights(weights, soft)
        expected = self.reference(inputs, rounded, module, node)
        actual = AdaroundOptimizer._compute_output_with_adarounded_weights(
            weights, module, inputs, quantizer, soft)
        np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-6, atol=2e-7)

    def test_default_coefficients_match_onnx(self):
        for trans_b in (False, True):
            with self.subTest(trans_b=trans_b):
                self.check_output(soft=False, trans_b=trans_b)

    def test_scaled_product_and_bias_match_onnx(self):
        for alpha, beta in ((2., 1.), (1., .25), (-.5, 1.75), (0., 2.), (2., 0.)):
            for trans_b in (False, True):
                for soft in (False, True):
                    with self.subTest(alpha=alpha, beta=beta, trans_b=trans_b, soft=soft):
                        self.check_output(alpha=alpha, beta=beta, trans_b=trans_b, soft=soft)

    def test_optional_and_broadcast_bias_match_onnx(self):
        for bias_shape in (None, (), (1, 3), (2, 1), (2, 3)):
            with self.subTest(bias_shape=bias_shape):
                self.check_output(alpha=.25, beta=-2., bias_shape=bias_shape, soft=False)

    def test_rounding_gradient_matches_onnx_finite_difference(self):
        inputs, weights, module, node, quantizer = self.case(alpha=-.5, beta=1.75)
        actual = AdaroundOptimizer._compute_output_with_adarounded_weights(
            weights, module, inputs, quantizer, True)
        gradient, = torch.autograd.grad(actual.square().mean(), quantizer.alpha)
        index, epsilon = (1, 1), .002
        losses = []
        for direction in (1, -1):
            with torch.no_grad():
                quantizer.alpha[index] += direction * epsilon
            rounded = quantizer.adaround_weights(weights, True)
            reference = self.reference(inputs, rounded, module, node)
            losses.append(float(np.mean(reference.astype(np.float64) ** 2)))
            with torch.no_grad():
                quantizer.alpha[index] -= direction * epsilon
        expected = (losses[0] - losses[1]) / (2 * epsilon)
        self.assertGreater(abs(expected), 1e-4)
        self.assertAlmostEqual(float(gradient[index]), expected, delta=2e-5)
