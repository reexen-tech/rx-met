"""ONNX configuration planning, shared-edge conflicts and precision policy."""

import json
import unittest
import numpy as np
from onnx import TensorProto, helper, numpy_helper
from aimet_onnx.rx_ptq import apply_node_override_config, pipeline
from aimet_onnx.rx_ptq.input_quantization import input_quantizer
from aimet_onnx.rx_ptq.mixed_precision import apply_onnx_mixed_precision_bitwidth

from tests.support.paths import REPO_ROOT
from tests.support import onnx as fixtures


class OnnxConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OnnxFixture(self)
        self.path = self.fixture.path
        self.config = self.fixture.config
        self.feed = self.fixture.feed

    def activation_sim(self):
        graph = helper.make_graph([
            helper.make_node('Log', ['x'], ['logged'], name='log'),
            helper.make_node('Clip', ['logged'], ['clipped'], name='clip'),
            helper.make_node('Softmax', ['clipped'], ['y'], name='softmax', axis=1),
        ], 'activations', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 4])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 4])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
        return pipeline.create_onnx_ptq_sim(model, {'x': np.ones((1, 4), dtype=np.float32)},
            config_file=self.fixture.config, quant_scheme='tf', work_dir=self.path / 'activations')

    def test_ptq_entry_points_require_a_json1_file(self):
        model = fixtures.make_graph()
        for kwargs in ({}, {"base_config_file": None}, {"config_file": None},
                       {"node_override_config_file": {}}, {"base_config_file": {}}):
            with self.subTest(entry="create", kwargs=kwargs), self.assertRaisesRegex(TypeError, "base_config_file"):
                pipeline.create_onnx_ptq_sim(model, self.feed, **kwargs)
            with self.subTest(entry="run", kwargs=kwargs), self.assertRaisesRegex(TypeError, "base_config_file"):
                pipeline.run_onnx_ptq(
                    model_path=self.path / "model.onnx", calibration_dir=self.path / "calibration",
                    output_dir=self.path / "output", filename_prefix="model", **kwargs,
                )

    def test_named_config_arguments_and_legacy_aliases_create_the_same_grids(self):
        model = fixtures.make_graph()
        overrides = self.path / "node_override_config.json"
        overrides.write_text(json.dumps({"layer_name_config": {
            "fc": {"output_bitwidth": 16, "params": {"bias": {"is_quantized": False}}},
        }}))
        canonical = pipeline.create_onnx_ptq_sim(
            model, self.feed, base_config_file=self.config, node_override_config_file=overrides,
            quant_scheme="tf",
        )
        with self.assertWarnsRegex(DeprecationWarning, "deprecated"):
            legacy = pipeline.create_onnx_ptq_sim(
                model, self.feed, config_file=self.config, bitwidth_config_file=overrides,
                quant_scheme="tf",
            )
        for sim in (canonical, legacy):
            self.assertEqual(sim.qc_quantize_op_dict["y"].bitwidth, 16)
            self.assertFalse(sim.qc_quantize_op_dict["b"].enabled)

        for pair in (
            {"base_config_file": self.config, "config_file": self.config},
            {"base_config_file": self.config, "node_override_config_file": overrides,
             "bitwidth_config_file": overrides},
        ):
            with self.subTest(arguments=tuple(pair)), self.assertRaisesRegex(TypeError, "Specify only one"):
                pipeline.create_onnx_ptq_sim(model, self.feed, **pair)

        apply_node_override_config(canonical, node_override_config_file={}, verbose=False)
        with self.assertWarnsRegex(DeprecationWarning, "apply_node_override_config"):
            apply_onnx_mixed_precision_bitwidth(legacy, config_file={}, verbose=False)
        for sim in (canonical, legacy):
            self.assertEqual(sim.qc_quantize_op_dict["y"].bitwidth, 8)
            self.assertTrue(sim.qc_quantize_op_dict["b"].enabled)

    def test_input_settings_do_not_overwrite_parameters(self):
        for matmul_add in (False, True):
            with self.subTest(matmul_add=matmul_add):
                sim, _ = self.fixture.sim(matmul_add=matmul_add)
                self.fixture.apply_config(sim, {'layer_name_config': {'fc': {
                    'weight_bitwidth': 16, 'weight_symmetric': True,
                    'bias_bitwidth': 32, 'bias_symmetric': True,
                    'input_bitwidth': 8, 'input_symmetric': False,
                }}})
                quantizers = sim.qc_quantize_op_dict
                for name, bits, symmetric in [('x', 8, False), ('w', 16, True), ('b', 32, True)]:
                    self.assertEqual(quantizers[name].bitwidth, bits, name)
                    self.assertEqual(quantizers[name].use_symmetric_encodings, symmetric, name)

    def test_missing_activation_quantizer_preserves_input_slot_indices(self):
        inputs = [helper.make_tensor_value_info(name, dtype, [1, 4]) for name, dtype in (
            ('condition', TensorProto.BOOL), ('x', TensorProto.FLOAT), ('other', TensorProto.FLOAT))]
        graph = helper.make_graph([helper.make_node('Where', ['condition', 'x', 'other'], ['y'], name='where')],
            'ports', inputs, [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 4])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
        feed = {'condition': self.feed['x'] > 0, 'x': self.feed['x'], 'other': -self.feed['x']}
        sim = pipeline.create_onnx_ptq_sim(model, feed, config_file=str(self.config), quant_scheme='tf')
        with self.assertLogs('rx_met.config', level='WARNING') as logs:
            self.fixture.apply_config(sim, {'layer_name_config': {'where': {'input_bitwidth': [4, 16, 8]}}})
        self.assertIn('input_bitwidth[0]', '\n'.join(logs.output))
        op = sim.connected_graph.get_all_ops()['where']
        self.assertIsNone(input_quantizer(sim, op, 0))
        self.assertEqual([input_quantizer(sim, op, i).bitwidth for i in (1, 2)], [16, 8])

    def test_disabling_layer_still_disables_its_parameters(self):
        sim, _ = self.fixture.sim()
        self.fixture.apply_config(sim, {'layer_name_config': {'fc': {'disable_quantization': True}}})
        self.assertTrue(all(not q.enabled for q in sim.qc_quantize_op_dict.values()))

    def test_shared_edge_formats_are_independent_in_both_traversal_orders(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                sim, _ = self.fixture.sim(second_layer=True)
                if reverse:
                    ops = dict(reversed(list(sim.connected_graph.get_all_ops().items())))
                    sim.connected_graph.get_all_ops = lambda: ops
                self.fixture.apply_config(sim, {'layer_name_config': {
                    'fc': {'weight_bitwidth': 16, 'output_bitwidth': 16},
                    'fc2': {'input_bitwidth': 8},
                }})
                self.assertEqual(sim.qc_quantize_op_dict['w'].bitwidth, 16)
                self.assertEqual(sim.qc_quantize_op_dict['mid'].bitwidth, 16)
                self.assertEqual(input_quantizer(sim, sim.connected_graph.get_all_ops()['fc2'], 0).bitwidth, 8)

    def test_shared_edge_symmetry_can_differ_by_port(self):
        sim, _ = self.fixture.sim(second_layer=True)
        self.fixture.apply_config(sim, {'layer_name_config': {
            'fc': {'output_symmetric': True}, 'fc2': {'input_symmetric': False}}})
        self.assertTrue(sim.qc_quantize_op_dict['mid'].use_symmetric_encodings)
        self.assertFalse(input_quantizer(sim, sim.connected_graph.get_all_ops()['fc2'], 0).use_symmetric_encodings)

    def test_default_is_a_fallback_for_shared_edges(self):
        config = json.loads(self.config.read_text())
        config['defaults']['activations'].update(input_bitwidth=8, output_bitwidth=8)
        self.config.write_text(json.dumps(config))
        for settings, widths in [
                ({'fc': {'output_bitwidth': 16}}, (16, 8)),
                ({'fc2': {'input_bitwidth': 16}}, (8, 16)),
                ({'fc': {'output_bitwidth': 16}, 'fc2': {'input_bitwidth': 16}}, (16, 16))]:
            with self.subTest(settings=settings):
                sim, _ = self.fixture.sim(second_layer=True)
                self.fixture.apply_config(sim, {'layer_name_config': settings})
                self.assertEqual(sim.qc_quantize_op_dict['mid'].bitwidth, widths[0])
                self.assertEqual(input_quantizer(sim, sim.connected_graph.get_all_ops()['fc2'], 0).bitwidth, widths[1])

    def test_disabling_shared_edge_cannot_silently_disable_explicit_consumer(self):
        sim, _ = self.fixture.sim(second_layer=True)
        self.fixture.apply_config(sim, {'layer_name_config': {
            'fc': {'disable_quantization': True},
            'fc2': {'is_input_quantized': True, 'input_bitwidth': 8},
        }})
        self.assertFalse(sim.qc_quantize_op_dict['mid'].enabled)
        grid = input_quantizer(sim, sim.connected_graph.get_all_ops()['fc2'], 0)
        self.assertEqual((grid.enabled, grid.bitwidth), (True, 8))

    def test_matmul_configuration_is_independent_of_gemm_type_rule_order(self):
        baseline = json.loads(self.config.read_text())
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                entries = [('Gemm', {'output_bitwidth': 16}), ('MatMul', {'output_bitwidth': 4})]
                baseline['op_type'] = dict(reversed(entries) if reverse else entries)
                self.config.write_text(json.dumps(baseline))
                sim, _ = self.fixture.sim(bias=False)
                self.assertEqual(sim.qc_quantize_op_dict['y'].bitwidth, 4)

    def test_unknown_json2_field_rejects_all_changes_but_retired_alias_warns(self):
        sim, _ = self.fixture.sim()
        with self.assertRaisesRegex(ValueError, "fc.weigth_bitwidth.*weight_bitwidth"):
            self.fixture.apply_config(sim, {"layer_name_config": {
                "fc": {"weigth_bitwidth": 16, "output_bitwidth": 16}}})
        self.assertEqual(sim.qc_quantize_op_dict["y"].bitwidth, 8)
        self.assertEqual(sim.qc_quantize_op_dict["w"].bitwidth, 8)
        with self.assertLogs("rx_met.config", level="WARNING") as logs:
            self.fixture.apply_config(sim, {"layer_type_config": {"QuantizedLinaer": {"input_bitwidth": 8}},
                                            "layer_name_config": {"fc": {"output_bitwidth": 16}}})
        self.assertIn("layer_type_config", "\n".join(logs.output))
        self.assertEqual(sim.qc_quantize_op_dict["y"].bitwidth, 16)
        self.assertEqual(sim.qc_quantize_op_dict["w"].bitwidth, 8)

    def test_invalid_json2_values_are_rejected_before_applying_valid_siblings(self):
        sim, _ = self.fixture.sim()
        initial_width = sim.qc_quantize_op_dict['y'].bitwidth
        for field, value in (('weight_bitwidth', True), ('input_symmetric', 'False')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.fixture.apply_config(sim, {'layer_name_config': {
                    'fc': {field: value, 'output_bitwidth': 16},
                }})
            self.assertEqual(sim.qc_quantize_op_dict['y'].bitwidth, initial_width)

    def test_known_absent_types_and_integer_only_settings_can_be_reused(self):
        sim, _ = self.fixture.sim()
        self.fixture.apply_config(sim, {'layer_type_config': {
            'QuantizedSoftmax': {'output_bitwidth': 16},
            'QuantizedVar': {'input_bitwidth': 16},
            'QuantizedPad': {'disable_quantization': True}}})
        self.assertTrue(sim.qc_quantize_op_dict['x'].enabled)

    def test_repository_json2_can_be_applied_to_onnx(self):
        model = fixtures.make_graph()
        model.graph.node[0].name = 'convs.0.conv'
        sim = pipeline.create_onnx_ptq_sim(model, self.feed, config_file=str(self.config), quant_scheme='tf')
        config = REPO_ROOT / 'examples/config/node_override_config.json'
        with self.assertLogs('rx_met.config', level='WARNING') as logs:
            result = apply_onnx_mixed_precision_bitwidth(sim, str(config), verbose=False)
        self.assertEqual(sim.qc_quantize_op_dict['y'].bitwidth, 16)
        self.assertEqual(result['name_matched'], 1)
        self.assertIn('convs.0.act', '\n'.join(logs.output))

    def test_onnx_per_channel_setting_is_applied(self):
        sim, _ = self.fixture.sim()
        for enabled in (False, True):
            self.fixture.apply_config(sim, {'layer_name_config': {
                'fc': {'per_channel_quantization': enabled}}})
            self.assertEqual(sim.qc_quantize_op_dict['w'].quant_info.usePerChannelMode, enabled)

    def test_torch_per_channel_setting_preserves_percentile_configuration(self):
        import torch
        from torch import nn
        from aimet_torch.model_preparer import prepare_model
        from aimet_torch.v2.quantsim import QuantizationSimModel
        from aimet_torch.utils_rx import apply_mixed_precision_bitwidth
        model = nn.Sequential(nn.Linear(4, 2)).eval()
        sim = QuantizationSimModel(prepare_model(model), torch.ones(1, 4),
            config_file=str(self.fixture.config), quant_scheme='percentile')
        sim.set_percentile_value(99.9)
        config_path = self.path / 'torch-mixed.json'
        for enabled, shape in [(False, ()), (True, (2, 1))]:
            config_path.write_text(json.dumps({'layer_name_config': {
                '0': {'per_channel_quantization': enabled}}}))
            apply_mixed_precision_bitwidth(sim.model, str(config_path), verbose=False)
            q = sim.model.get_submodule('0').param_quantizers['weight']
            self.assertEqual(q.shape, shape)
            self.assertEqual(q.encoding_analyzer.percentile, 99.9)
        from aimet_torch.v2.nn import compute_encodings
        with torch.no_grad(), compute_encodings(sim.model):
            sim.model(torch.ones(1, 4))
            sim.model(torch.arange(4, dtype=torch.float32).reshape(1, 4))
        self.assertEqual(q.get_scale().shape, (2, 1))
        self.assertTrue(torch.all(torch.isfinite(sim.model(torch.ones(1, 4)))))

    def test_onnx_granularity_change_after_calibration_fails_before_writes(self):
        sim, _ = self.fixture.sim()
        self.fixture.calibrate(sim)
        with self.assertRaisesRegex(ValueError, 'before calibration'):
            self.fixture.apply_config(sim, {'layer_name_config': {'fc': {
                'per_channel_quantization': False, 'input_bitwidth': 4}}})
        self.assertEqual(sim.qc_quantize_op_dict['x'].bitwidth, 8)
        self.assertTrue(sim.qc_quantize_op_dict['w'].quant_info.usePerChannelMode)

    def test_log_clip_softmax_type_settings_accept_comments(self):
        config = json.loads(self.config.read_text())
        config['op_type'] = {
            'Log': {'input_bitwidth': 8, 'output_bitwidth': 16},
            'Clip': {'input_bitwidth': 16, 'output_bitwidth': 16, 'comment': 'Clip rule'},
            'Softmax': {'input_bitwidth': 16, 'output_bitwidth': 4},
        }
        self.config.write_text(json.dumps(config))
        sim = self.activation_sim()
        for name, bits in [('x', 8), ('logged', 16), ('clipped', 16), ('y', 4)]:
            self.assertEqual(sim.qc_quantize_op_dict[name].bitwidth, bits)

    def test_retired_aliases_warn_and_named_rule_applies(self):
        sim = self.activation_sim()
        config = {'layer_type_config': {
            'QuantizedClip': {'output_bitwidth': 8}, 'QuantizedClamp': {'output_bitwidth': 16}}}
        with self.assertLogs('rx_met.config', level='WARNING') as logs:
            self.fixture.apply_config(sim, config)
        self.assertIn('layer_type_config', '\n'.join(logs.output))
        self.assertEqual(sim.qc_quantize_op_dict['clipped'].bitwidth, 8)
        config['layer_name_config'] = {'clip': {'output_bitwidth': 4}}
        self.fixture.apply_config(sim, config)
        self.assertEqual(sim.qc_quantize_op_dict['clipped'].bitwidth, 4)

    def test_convolution_type_rule_applies_to_a_four_dimensional_weight(self):
        weight = numpy_helper.from_array(np.ones((2, 1, 1, 1), dtype=np.float32), 'w')
        graph = helper.make_graph([helper.make_node('Conv', ['x', 'w'], ['y'], name='conv')],
            'conv', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2])],
            [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2, 2, 2])], [weight])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
        config = json.loads(self.config.read_text())
        config['op_type']['Conv'] = {'output_bitwidth': 16}
        self.config.write_text(json.dumps(config))
        sim = pipeline.create_onnx_ptq_sim(model, {'x': np.ones((1, 1, 2, 2), dtype=np.float32)},
            config_file=str(self.fixture.config), quant_scheme='tf', work_dir=self.path / 'conv')
        self.assertEqual(sim.qc_quantize_op_dict['y'].bitwidth, 16)

    def test_batchnorm_generic_parameter_settings_are_applied(self):
        tensors = [numpy_helper.from_array(np.ones(2, dtype=np.float32), name)
                   for name in ['scale', 'bias', 'mean', 'variance']]
        graph = helper.make_graph([
            helper.make_node('BatchNormalization', ['x', 'scale', 'bias', 'mean', 'variance'], ['y'], name='bn')
        ], 'bn', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2, 2, 2])],
           [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2, 2, 2])], tensors)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
        sim = pipeline.create_onnx_ptq_sim(model, {'x': np.ones((1, 2, 2, 2), dtype=np.float32)},
            config_file=str(self.fixture.config), quant_scheme='tf', work_dir=self.path / 'bn')
        self.fixture.apply_config(sim, {'layer_name_config': {'bn': {
            'param_bitwidth': 16, 'param_symmetric': False}}})
        for name in ['mean', 'variance']:
            self.assertEqual(sim.qc_quantize_op_dict[name].bitwidth, 16)
            self.assertFalse(sim.qc_quantize_op_dict[name].use_symmetric_encodings)


if __name__ == "__main__":
    unittest.main()
