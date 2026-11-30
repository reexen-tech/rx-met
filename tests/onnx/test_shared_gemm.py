"""Scaled Gemm parameters with multiple consumers fail before PTQ or export."""

import copy
import unittest
from unittest import mock

from onnx import helper

from aimet_onnx.quantsim import QuantizationSimModel
from aimet_onnx.rx_ptq import pipeline
from aimet_onnx.rx_ptq.linear import validate_shared_gemm_parameters
from tests.support import onnx as fixtures


def shared_gemm(*, alphas=(None, None), betas=(None, None),
                shared_weight=True, shared_bias=False):
    model = fixtures.make_graph()
    model.graph.node[0].name = 'gemm1'
    second = helper.make_node('Gemm', ['x', 'w', 'b'], ['y2'], name='gemm2', transB=1)
    for index, shared in ((1, shared_weight), (2, shared_bias)):
        if not shared:
            tensor = copy.deepcopy(model.graph.initializer[index - 1])
            tensor.name += '2'
            model.graph.initializer.append(tensor)
            second.input[index] = tensor.name
    model.graph.node.append(second)
    model.graph.output.append(helper.make_tensor_value_info('y2', 1, [1, 2]))
    for node, alpha, beta in zip(model.graph.node, alphas, betas):
        for name, value in (('alpha', alpha), ('beta', beta)):
            if value is not None:
                node.attribute.append(helper.make_attribute(name, float(value)))
    return model


class SharedGemmPreflightTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OnnxFixture(self)

    def create(self, model):
        return pipeline.create_onnx_ptq_sim(model, self.fixture.feed,
            config_file=str(self.fixture.config), quant_scheme='tf',
            work_dir=self.fixture.path / 'sim')

    def reject_before_sim(self, model, parameter, coefficient):
        original = model.SerializeToString()
        with mock.patch('aimet_onnx.rx_ptq.input_quantization.InputQuantizationSim') as constructor:
            with self.assertRaisesRegex(ValueError, 'Shared Gemm parameter') as raised:
                self.create(model)
            constructor.assert_not_called()
        message = str(raised.exception)
        for expected in (parameter, coefficient, 'gemm1', 'gemm2'):
            self.assertIn(expected, message)
        self.assertEqual(model.SerializeToString(), original)

    def test_scaled_shared_weight_is_rejected_before_sim_creation(self):
        for alphas in ((2, 3), (2, 1), (1, 3), (-1, .5), (0, 1), (2, 2)):
            with self.subTest(alphas=alphas):
                self.reject_before_sim(shared_gemm(alphas=alphas), 'w', 'alpha')

    def test_scaled_shared_bias_is_rejected_before_sim_creation(self):
        for betas in ((2, 3), (0, 1), (-1, 1)):
            with self.subTest(betas=betas):
                self.reject_before_sim(shared_gemm(betas=betas, shared_weight=False,
                                                   shared_bias=True), 'b', 'beta')

    def test_constant_node_and_non_gemm_consumer_are_detected(self):
        model = shared_gemm(alphas=(2, 1))
        weight = model.graph.initializer.pop(0)
        model.graph.node.insert(0, helper.make_node('Constant', [], ['w'],
                                                    name='weight', value=weight))
        model.graph.node[-1].CopyFrom(helper.make_node('Identity', ['w'], ['y2'], name='gemm2'))
        model.graph.output[-1].CopyFrom(helper.make_tensor_value_info('y2', 1, [2, 4]))
        self.reject_before_sim(model, 'w', 'alpha')

    def test_default_coefficients_and_unscaled_shared_roles_are_accepted(self):
        cases = [shared_gemm(shared_bias=True),
                 shared_gemm(alphas=(1, 1), betas=(1, 1), shared_bias=True),
                 shared_gemm(alphas=(2, 3), shared_weight=False, shared_bias=True),
                 shared_gemm(betas=(2, 3)),
                 shared_gemm(alphas=(2, 3), betas=(.5, 2), shared_weight=False)]
        for index, model in enumerate(cases):
            with self.subTest(index=index):
                self.create(model)

    def test_uses_are_distinct_even_when_node_names_are_missing_or_repeated(self):
        for name in ('', 'same'):
            model = shared_gemm(alphas=(2, 3))
            for node in model.graph.node:
                node.name = name
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Shared Gemm parameter') as raised:
                validate_shared_gemm_parameters(model)
            self.assertIn('[0].input[1]', str(raised.exception))
            self.assertIn('[1].input[1]', str(raised.exception))

    def test_reused_input_port_and_graph_output_are_counted(self):
        model = shared_gemm(alphas=(2, 1), shared_weight=False)
        model.graph.node[0].input[0] = 'w'
        with self.assertRaisesRegex(ValueError, r'input\[0\].*input\[1\]'):
            validate_shared_gemm_parameters(model)
        model.graph.node[0].input[0] = 'x'
        model.graph.output.append(helper.make_tensor_value_info('w', 1, [2, 4]))
        with self.assertRaisesRegex(ValueError, r'graph.output'):
            validate_shared_gemm_parameters(model)

    def test_constant_scalar_bias_is_detected(self):
        model = shared_gemm(betas=(2, 1), shared_weight=False, shared_bias=True)
        del model.graph.initializer[1]
        model.graph.node.insert(0, helper.make_node('Constant', [], ['b'],
                                                    name='bias', value_float=.25))
        with self.assertRaisesRegex(ValueError, 'Shared Gemm parameter.*b.*beta'):
            validate_shared_gemm_parameters(model)

    def test_export_rechecks_models_created_without_rx_preflight(self):
        model = shared_gemm(alphas=(2, 3))
        sim = QuantizationSimModel(copy.deepcopy(model), dummy_input=self.fixture.feed,
            config_file=str(self.fixture.config), quant_scheme='tf',
            providers=['CPUExecutionProvider'], path=str(self.fixture.path / 'plain-sim'))
        pipeline.force_model_io_quantizers(sim, model)
        sim.compute_encodings([self.fixture.feed])
        destination = self.fixture.path / 'export'
        with mock.patch.object(sim, 'export', wraps=sim.export) as export:
            with self.assertRaisesRegex(ValueError, 'Shared Gemm parameter.*w'):
                pipeline.export_onnx_json(sim, model, destination, 'model')
            export.assert_not_called()
        self.assertFalse((destination / 'model.onnx').exists())
        self.assertFalse((destination / 'model.json').exists())
