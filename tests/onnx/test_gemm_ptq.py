"""Gemm coefficient normalization calibrates and exports the same parameters."""

import copy
import json
import unittest
from unittest import mock

import numpy as np
import onnx
from onnx import helper, numpy_helper

from aimet_onnx.quantsim import QuantizationSimModel
from aimet_onnx.rx_ptq import pipeline
from aimet_onnx.rx_ptq.linear import normalize_linear_graph
from aimet_onnx.rx_ptq.po2 import align_onnx_bias_scale, apply_power_of_2_workflow
from tests.support import onnx as fixtures


def scaled_gemm(alpha=2., beta=.5, *, trans_b=True, constants=False):
    model = fixtures.make_graph()
    weight = np.array([[.17, -.31, .43, .29], [-.47, .61, .73, -.19]], np.float32)
    model.graph.initializer[0].CopyFrom(numpy_helper.from_array(weight if trans_b else weight.T, 'w'))
    node = model.graph.node[0]
    node.ClearField('attribute')
    node.attribute.extend([helper.make_attribute('transB', int(trans_b)),
                           helper.make_attribute('alpha', float(alpha)),
                           helper.make_attribute('beta', float(beta))])
    control = copy.deepcopy(model)
    for index, coefficient in enumerate((alpha, beta)):
        tensor = control.graph.initializer[index]
        tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor) * np.float32(coefficient),
                                               tensor.name))
    for attribute in control.graph.node[0].attribute:
        if attribute.name in ('alpha', 'beta'):
            attribute.f = 1.
    if constants:
        tensors = list(model.graph.initializer)
        model.graph.ClearField('initializer')
        for tensor in reversed(tensors):
            model.graph.node.insert(0, helper.make_node('Constant', [], [tensor.name],
                                                        name=tensor.name + '_constant', value=tensor))
    return model, control


class GemmPtqTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OnnxFixture(self)
        self.index = 0

    def sim(self, model):
        self.index += 1
        return pipeline.create_onnx_ptq_sim(model, self.fixture.feed,
            config_file=str(self.fixture.config), quant_scheme='tf',
            work_dir=self.fixture.path / f'sim{self.index}')

    def test_normalized_parameters_match_manual_model_through_export_and_reload(self):
        for alpha, beta in ((2., .5), (.3, -.7), (-1.5, 2.), (0., 1.), (2., 0.)):
            for trans_b in (False, True):
                with self.subTest(alpha=alpha, beta=beta, trans_b=trans_b):
                    source, control = scaled_gemm(alpha, beta, trans_b=trans_b)
                    original = source.SerializeToString()
                    sim, reference = self.sim(source), self.sim(control)
                    self.assertEqual(source.SerializeToString(), original)
                    for current in (sim, reference):
                        self.fixture.calibrate(current)
                        align_onnx_bias_scale(current)
                    for po2 in (False, True):
                        if po2:
                            for current in (sim, reference):
                                apply_power_of_2_workflow(current, verbose=False)
                        actual = pipeline.run_onnx_feed(sim, self.fixture.feed)
                        expected = pipeline.run_onnx_feed(reference, self.fixture.feed)
                        np.testing.assert_array_equal(actual[0], expected[0])
                        artifacts = pipeline.export_onnx_json(sim, source,
                            self.fixture.path / f'export{self.index}-{po2}', 'model')
                        exported = onnx.load(str(artifacts['onnx']))
                        attrs = {attr.name: helper.get_attribute_value(attr) for attr in exported.graph.node[0].attribute}
                        self.assertEqual((attrs['alpha'], attrs['beta']), (1., 1.))
                        for tensor, wanted in zip(exported.graph.initializer, control.graph.initializer):
                            np.testing.assert_array_equal(numpy_helper.to_array(tensor), numpy_helper.to_array(wanted))
                        payload = json.loads(artifacts['encodings'].read_text())
                        sx = payload['activation_encodings']['fc']['input']['0']['scale']
                        sw = payload['param_encodings']['w']['scale']
                        np.testing.assert_array_equal(payload['param_encodings']['b']['scale'], np.asarray(sw) * sx)
                        report = self.fixture.verify(artifacts, actual)
                        self.assertTrue(all(entry['max_abs'] == 0 for entry in report))

    def test_constant_parameters_become_exported_initializers(self):
        for alpha, beta in ((.3, -.7), (1., -.7), (.3, 1.)):
            with self.subTest(alpha=alpha, beta=beta):
                source, control = scaled_gemm(alpha, beta, constants=True)
                sim = self.sim(source)
                self.assertFalse(any(node.op_type == 'Constant' for node in sim._rx_normalized_model.graph.node))
                self.fixture.calibrate(sim)
                align_onnx_bias_scale(sim)
                expected = pipeline.run_onnx_feed(sim, self.fixture.feed)
                artifacts = pipeline.export_onnx_json(sim, source,
                    self.fixture.path / f'constants{self.index}', 'model')
                exported = onnx.load(str(artifacts['onnx']))
                actual = {tensor.name: numpy_helper.to_array(tensor) for tensor in exported.graph.initializer}
                for tensor in control.graph.initializer:
                    np.testing.assert_array_equal(actual[tensor.name], numpy_helper.to_array(tensor))
                self.assertTrue(all(entry['max_abs'] == 0 for entry in self.fixture.verify(artifacts, expected)))

    def test_normalization_validation_checks_later_feeds(self):
        source, _ = scaled_gemm()
        sim = self.sim(source)
        weight = sim._rx_normalized_model.graph.initializer[0]
        values = numpy_helper.to_array(weight).copy()
        values[0, 0] += .1
        weight.CopyFrom(numpy_helper.from_array(values, weight.name))
        feeds = [{'x': np.zeros((1, 4), np.float32)}, {'x': np.ones((1, 4), np.float32)}]
        with self.assertRaisesRegex(RuntimeError, 'batch 1'):
            pipeline.verify_onnx_normalization(sim, source, feeds)

    def test_stale_linear_aliases_are_rejected_before_coefficient_folding(self):
        source = normalize_linear_graph(fixtures.make_graph(matmul_add=True))
        for attribute in source.graph.node[0].attribute:
            if attribute.name == 'alpha':
                attribute.f = 2.
        with self.assertRaisesRegex(ValueError, 'Linear normalization.*unscaled'):
            self.sim(source)

    def test_gemm_coefficients_and_split_linear_are_normalized_together(self):
        source = fixtures.make_graph(matmul_add=True)
        branch, _ = scaled_gemm(.3, -.7)
        for tensor in branch.graph.initializer:
            tensor.name += '2'
            source.graph.initializer.append(tensor)
        node = branch.graph.node[0]
        node.name = 'scaled'
        node.input[1], node.input[2], node.output[0] = 'w2', 'b2', 'y2'
        source.graph.node.append(node)
        source.graph.output.append(helper.make_tensor_value_info('y2', 1, [1, 2]))
        sim = self.sim(source)
        self.assertEqual(set(sim._rx_linear_groups), {'fc'})
        self.assertEqual([entry['name'] for entry in sim._rx_gemm_normalization], ['scaled'])
        self.fixture.calibrate(sim)
        apply_power_of_2_workflow(sim, verbose=False)
        expected = pipeline.run_onnx_feed(sim, self.fixture.feed)
        artifacts = pipeline.export_onnx_json(sim, source, self.fixture.path / 'mixed', 'model')
        self.assertTrue(all(entry['max_abs'] == 0 for entry in self.fixture.verify(artifacts, expected)))

    def test_unscaled_export_and_legacy_reload_are_rejected_before_rewriting(self):
        source, _ = scaled_gemm()
        sim = QuantizationSimModel(copy.deepcopy(source), dummy_input=self.fixture.feed,
            config_file=str(self.fixture.config), quant_scheme='tf', providers=['CPUExecutionProvider'],
            path=str(self.fixture.path / 'plain'))
        pipeline.force_model_io_quantizers(sim, source)
        self.fixture.calibrate(sim)
        align_onnx_bias_scale(sim)
        with self.assertRaisesRegex(ValueError, '(Gemm|alpha).*(calibrat|normaliz)'):
            pipeline.export_onnx_json(sim, source, self.fixture.path / 'plain-export', 'model')
        path = self.fixture.path / 'legacy.onnx'
        onnx.save(source, path)
        with mock.patch.object(pipeline, 'create_onnx_ptq_sim') as create:
            with self.assertRaisesRegex(ValueError, '(Gemm|alpha).*(calibrat|normaliz)'):
                pipeline.verify_onnx_ptq_artifacts({'onnx': path}, self.fixture.feed, [],
                    config_file=str(self.fixture.config), quant_scheme='tf')
            create.assert_not_called()

    def test_pipeline_checks_and_records_gemm_normalization_for_affine_and_po2(self):
        source, _ = scaled_gemm(.3, -.7)
        path = self.fixture.path / 'source.onnx'
        onnx.save(source, path)
        calibration, validation = self.fixture.path / 'calib', self.fixture.path / 'val'
        calibration.mkdir()
        validation.mkdir()
        for index, multiplier in enumerate((1., 3.)):
            np.save(calibration / f'{index}.npy', self.fixture.feed['x'] * multiplier)
            np.save(validation / f'{index}.npy', self.fixture.feed['x'] * multiplier * .75)
        for po2 in (False, True):
            with self.subTest(po2=po2):
                result = pipeline.run_onnx_ptq(model_path=path, calibration_dir=calibration,
                    validation_dir=validation, output_dir=self.fixture.path / f'workflow-{po2}',
                    filename_prefix='model', config_file=str(self.fixture.config),
                    bitwidth_config_file='', quant_scheme='tf', enable_po2=po2)
                metadata = json.loads(result['metadata'].read_text())
                normalization = metadata['linear_normalization']
                self.assertEqual(len(normalization['gemm_coefficients']), 1)
                self.assertTrue(normalization['calibration'])
                self.assertTrue(normalization['evaluation'])
                self.assertEqual(metadata['clean_onnx_vs_normalized_fp32'][0]['max_abs'], 0.)
                self.assertEqual(metadata['restored_quantized_vs_pre_export'][0]['max_abs'], 0.)
        self.assertEqual(onnx.load(path).SerializeToString(), source.SerializeToString())
