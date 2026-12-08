"""Gemm coefficients are folded into exclusive parameters before calibration."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
from onnx.reference import ReferenceEvaluator


_DIRECTORY = Path(__file__).resolve().parents[2] / 'src/aimet_onnx/rx_ptq'
_PACKAGE = ModuleType('_rx_gemm_normalization_tests')
_PACKAGE.__path__ = [str(_DIRECTORY)]
sys.modules[_PACKAGE.__name__] = _PACKAGE
_SPEC = importlib.util.spec_from_file_location(_PACKAGE.__name__ + '.gemm', _DIRECTORY / 'gemm.py')
gemm = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = gemm
_SPEC.loader.exec_module(gemm)


def model_for(*, alpha=1., beta=1., trans_a=False, trans_b=False, bias_shape=(3,)):
    inputs = np.array([[.5, -.25, .75, 1.], [-.5, .25, 1., -.75]], dtype=np.float32)
    weights = np.array([[.25, -.5, 1.], [.5, 1., -.25],
                        [-.25, .75, .5], [1., -.5, .25]], dtype=np.float32)
    if trans_a:
        inputs = inputs.T.copy()
    if trans_b:
        weights = weights.T.copy()
    names = ['x', 'w']
    initializers = [numpy_helper.from_array(weights, 'w')]
    if bias_shape is not None:
        bias = (np.arange(int(np.prod(bias_shape)), dtype=np.float32).reshape(bias_shape)
                * np.float32(.125) + np.float32(.25)).astype(np.float32)
        initializers.append(numpy_helper.from_array(bias, 'b'))
        names.append('b')
    node = helper.make_node('Gemm', names, ['y'], name='fc', alpha=float(alpha), beta=float(beta),
                            transA=int(trans_a), transB=int(trans_b))
    graph = helper.make_graph([node], 'gemm-normalization',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, list(inputs.shape))],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [2, 3])], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    return model, {'x': inputs}


class GemmNormalizationTest(unittest.TestCase):
    def test_coefficients_preserve_float_outputs_layout_and_source(self):
        for alpha, beta in ((2., .25), (-.5, 3.), (0., 2.), (2., 0.)):
            for trans_a, trans_b in ((False, False), (True, False), (False, True), (True, True)):
                with self.subTest(alpha=alpha, beta=beta, trans_a=trans_a, trans_b=trans_b):
                    model, feed = model_for(alpha=alpha, beta=beta, trans_a=trans_a, trans_b=trans_b)
                    original = model.SerializeToString()
                    normalized, changes = gemm.normalize_gemm_coefficients(model)
                    self.assertEqual(model.SerializeToString(), original)
                    self.assertEqual(len(changes), 1)
                    self.assertEqual(changes[0]['name'], 'fc')
                    node, = normalized.graph.node
                    self.assertEqual(list(node.input), list(model.graph.node[0].input))
                    self.assertEqual(node.name, 'fc')
                    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
                    self.assertEqual(attrs, {'alpha': 1., 'beta': 1.,
                                             'transA': int(trans_a), 'transB': int(trans_b)})
                    for source, actual, coefficient in zip(model.graph.initializer,
                                                            normalized.graph.initializer, (alpha, beta)):
                        self.assertEqual(actual.name, source.name)
                        np.testing.assert_array_equal(numpy_helper.to_array(actual),
                                                      coefficient * numpy_helper.to_array(source))
                    np.testing.assert_allclose(ReferenceEvaluator(normalized).run(None, feed)[0],
                                               ReferenceEvaluator(model).run(None, feed)[0], rtol=1e-6, atol=1e-6)
                    onnx.checker.check_model(normalized, full_check=True)
                    gemm.validate_gemm_coefficients(normalized)

    def test_omitted_and_broadcast_bias_preserve_outputs(self):
        for shape in (None, (), (1, 3), (2, 1), (2, 3)):
            with self.subTest(shape=shape):
                model, feed = model_for(alpha=.5, beta=-2., bias_shape=shape)
                normalized, _ = gemm.normalize_gemm_coefficients(model)
                np.testing.assert_allclose(ReferenceEvaluator(normalized).run(None, feed)[0],
                                           ReferenceEvaluator(model).run(None, feed)[0], rtol=1e-6, atol=1e-6)
                gemm.validate_gemm_coefficients(normalized)

    def test_constant_parameters_become_initializers_with_same_names(self):
        for alpha, beta in ((2., .5), (1., .5), (2., 1.)):
            with self.subTest(alpha=alpha, beta=beta):
                model, feed = model_for(alpha=alpha, beta=beta)
                weight, bias = model.graph.initializer
                model.graph.node.insert(0, helper.make_node('Constant', [], ['w'], name='weight', value=weight))
                model.graph.node.insert(1, helper.make_node('Constant', [], ['b'], name='bias',
                                                           value_floats=numpy_helper.to_array(bias).tolist()))
                model.graph.ClearField('initializer')
                original = model.SerializeToString()
                normalized, changes = gemm.normalize_gemm_coefficients(model)
                self.assertEqual(model.SerializeToString(), original)
                self.assertEqual(len(changes), 1)
                self.assertEqual([node.op_type for node in normalized.graph.node], ['Gemm'])
                self.assertEqual({tensor.name for tensor in normalized.graph.initializer}, {'w', 'b'})
                np.testing.assert_array_equal(ReferenceEvaluator(normalized).run(None, feed)[0],
                                              ReferenceEvaluator(model).run(None, feed)[0])
                onnx.checker.check_model(normalized, full_check=True)

    def test_shared_unscaled_constants_are_materialized_once(self):
        for role in ('weight', 'bias'):
            with self.subTest(role=role):
                model, feed = model_for(alpha=1. if role == 'weight' else 2.,
                                       beta=2. if role == 'weight' else 1.)
                index = 0 if role == 'weight' else 1
                shared = model.graph.initializer.pop(index)
                other = model.graph.initializer[0]
                other_copy = onnx.TensorProto()
                other_copy.CopyFrom(other)
                other_copy.name += '2'
                model.graph.initializer.append(other_copy)
                model.graph.node.insert(0, helper.make_node('Constant', [], [shared.name],
                                                           name=role, value=shared))
                second_inputs = ['x', 'w', 'b2'] if role == 'weight' else ['x', 'w2', 'b']
                model.graph.node.append(helper.make_node('Gemm', second_inputs, ['y2'], name='fc2',
                    alpha=1. if role == 'weight' else 3., beta=3. if role == 'weight' else 1.))
                model.graph.output.append(helper.make_tensor_value_info('y2', TensorProto.FLOAT, [2, 3]))
                original = model.SerializeToString()
                normalized, changes = gemm.normalize_gemm_coefficients(model)
                self.assertEqual(model.SerializeToString(), original)
                self.assertEqual(len(changes), 2)
                self.assertEqual(sum(t.name == shared.name for t in normalized.graph.initializer), 1)
                self.assertEqual([node.op_type for node in normalized.graph.node], ['Gemm', 'Gemm'])
                values = next(t for t in normalized.graph.initializer if t.name == shared.name)
                np.testing.assert_array_equal(numpy_helper.to_array(values), numpy_helper.to_array(shared))
                for actual, expected in zip(ReferenceEvaluator(normalized).run(None, feed),
                                             ReferenceEvaluator(model).run(None, feed)):
                    np.testing.assert_array_equal(actual, expected)
                second, changes = gemm.normalize_gemm_coefficients(normalized)
                self.assertEqual(second.SerializeToString(), normalized.SerializeToString())
                self.assertEqual(changes, [])
                onnx.checker.check_model(normalized, full_check=True)

    def test_all_constant_operands_scale_only_the_weight(self):
        model, feed = model_for(alpha=2., beta=.5)
        model.graph.initializer.append(numpy_helper.from_array(feed['x'], 'x'))
        model.graph.ClearField('input')
        normalized, _ = gemm.normalize_gemm_coefficients(model)
        actual = next(tensor for tensor in normalized.graph.initializer if tensor.name == 'x')
        np.testing.assert_array_equal(numpy_helper.to_array(actual), feed['x'])
        np.testing.assert_array_equal(ReferenceEvaluator(normalized).run(None, {})[0],
                                      ReferenceEvaluator(model).run(None, {})[0])

    def test_scalar_constant_bias_is_materialized(self):
        model, feed = model_for(beta=-2., bias_shape=())
        del model.graph.initializer[1]
        model.graph.node.insert(0, helper.make_node('Constant', [], ['b'], name='bias', value_float=.25))
        normalized, _ = gemm.normalize_gemm_coefficients(model)
        bias = next(tensor for tensor in normalized.graph.initializer if tensor.name == 'b')
        self.assertEqual(list(bias.dims), [])
        self.assertEqual(numpy_helper.to_array(bias).item(), -.5)
        np.testing.assert_array_equal(ReferenceEvaluator(normalized).run(None, feed)[0],
                                      ReferenceEvaluator(model).run(None, feed)[0])

    def test_unit_coefficients_and_second_normalization_are_noops(self):
        model, _ = model_for()
        model.graph.node[0].ClearField('attribute')
        normalized, changes = gemm.normalize_gemm_coefficients(model)
        self.assertEqual(normalized.SerializeToString(), model.SerializeToString())
        self.assertEqual(changes, [])
        scaled, _ = model_for(alpha=-2., beta=.5)
        first, _ = gemm.normalize_gemm_coefficients(scaled)
        second, changes = gemm.normalize_gemm_coefficients(first)
        self.assertEqual(second.SerializeToString(), first.SerializeToString())
        self.assertEqual(changes, [])

    def test_shared_parameter_is_rejected_without_modifying_source(self):
        model, _ = model_for(alpha=2.)
        model.graph.node.append(helper.make_node('Gemm', ['x', 'w'], ['y2'], name='gemm2', alpha=3.))
        original = model.SerializeToString()
        with self.assertRaisesRegex(ValueError, 'Shared Gemm parameter.*w'):
            gemm.normalize_gemm_coefficients(model)
        self.assertEqual(model.SerializeToString(), original)

    def test_subgraph_capture_is_shared_but_local_shadowing_is_not(self):
        for shadowed in (False, True):
            with self.subTest(shadowed=shadowed):
                model, _ = model_for(alpha=2.)
                local = ([numpy_helper.from_array(np.ones((4, 3), dtype=np.float32), 'w')]
                         if shadowed else [])
                branch = helper.make_graph([helper.make_node('Identity', ['w'], ['branch_w'])],
                    'branch', [], [helper.make_tensor_value_info('branch_w', TensorProto.FLOAT, [4, 3])], local)
                model.graph.initializer.append(numpy_helper.from_array(np.array(True), 'condition'))
                model.graph.node.append(helper.make_node('If', ['condition'], ['side'], name='conditional',
                                                          then_branch=branch, else_branch=branch))
                model.graph.output.append(helper.make_tensor_value_info('side', TensorProto.FLOAT, [4, 3]))
                onnx.checker.check_model(model)
                if shadowed:
                    normalized, _ = gemm.normalize_gemm_coefficients(model)
                    gemm.validate_gemm_coefficients(normalized)
                else:
                    with self.assertRaisesRegex(ValueError, 'Shared Gemm parameter.*subgraph'):
                        gemm.normalize_gemm_coefficients(model)

    def test_dynamic_or_overridable_parameters_are_rejected(self):
        for parameter, index in (('w', 0), ('b', 1)):
            for dynamic in (False, True):
                with self.subTest(parameter=parameter, dynamic=dynamic):
                    model, _ = model_for(alpha=2., beta=2.)
                    tensor = model.graph.initializer[index]
                    model.graph.input.append(helper.make_tensor_value_info(parameter, tensor.data_type, tensor.dims))
                    if dynamic:
                        del model.graph.initializer[index]
                    original = model.SerializeToString()
                    with self.assertRaisesRegex(ValueError, 'constant|overridable'):
                        gemm.normalize_gemm_coefficients(model)
                    self.assertEqual(model.SerializeToString(), original)

    def test_nonfinite_coefficients_values_and_overflow_are_rejected(self):
        for bad in ('alpha', 'beta', 'weight', 'bias', 'overflow'):
            with self.subTest(bad=bad):
                model, _ = model_for(alpha=2., beta=2.)
                if bad in ('alpha', 'beta'):
                    attribute = next(a for a in model.graph.node[0].attribute if a.name == bad)
                    attribute.f = float('nan')
                else:
                    index = 1 if bad == 'bias' else 0
                    tensor = model.graph.initializer[index]
                    values = numpy_helper.to_array(tensor).copy()
                    values.flat[0] = np.finfo(np.float32).max if bad == 'overflow' else float('inf')
                    tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
                with self.assertRaisesRegex(ValueError, 'finite|overflow'):
                    gemm.normalize_gemm_coefficients(model)

    def test_non_fp32_parameters_fail_explicitly(self):
        model, _ = model_for(alpha=2.)
        tensor = model.graph.initializer[0]
        tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float16), 'w'))
        with self.assertRaisesRegex(ValueError, 'FP32'):
            gemm.normalize_gemm_coefficients(model)

    def test_export_validation_rejects_unnormalized_legacy_graph(self):
        model, _ = model_for(alpha=2., beta=.5)
        with self.assertRaisesRegex(ValueError, 'recalibrat'):
            gemm.validate_gemm_coefficients(model)

    def test_custom_gemm_domain_is_unchanged(self):
        model, _ = model_for(alpha=2., beta=3.)
        model.graph.node[0].domain = 'custom'
        normalized, changes = gemm.normalize_gemm_coefficients(model)
        self.assertEqual(normalized.SerializeToString(), model.SerializeToString())
        self.assertEqual(changes, [])
        gemm.validate_gemm_coefficients(normalized)
