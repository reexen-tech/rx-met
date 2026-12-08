"""MatMul input overrides retain their meaning across ONNX graph layouts."""

import json
import unittest

import numpy as np
from onnx import helper

from aimet_onnx.rx_ptq import pipeline
from aimet_onnx.rx_ptq.input_quantization import input_quantizer
from tests.support import onnx as fixtures


class MatMulConfigurationParityTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OnnxGraphFixture(self)

    def test_static_left_weight_calibrates_exports_and_reloads_as_w8(self):
        weight = np.array([[[[.13, .44, -.83], [.84, -.25, .77]]]], np.float32)
        _, source, feed = self.fixture.model([
            helper.make_node("MatMul", ["w", "x"], ["y"], name="mm")
        ], {"x": [2, 4, 3, 2]}, {"y": [2, 4, 2, 2]}, {"w": weight})
        base = {"defaults": {"activations": {"is_input_quantized": False, "is_output_quantized": False},
                             "params": {"weight": {"is_quantized": False}}}}
        config = self.fixture.config
        config.write_text(json.dumps(base))
        for method, settings in (
            ("weight", {"weight_bitwidth": 8, "params": {"weight": {"is_quantized": True}}}),
            ("operand", {"input_bitwidth": [8, 16]}),
        ):
            with self.subTest(method=method):
                overrides = {"layer_name_config": {"mm": {
                    "is_input_quantized": True, "is_output_quantized": True,
                    "output_bitwidth": 16, **settings,
                }}}
                sim = pipeline.create_onnx_ptq_sim(
                    source, feed, config_file=config, bitwidth_config_file=overrides,
                    activation_type="int16", param_type="int8", quant_scheme="min_max")
                sim.compute_encodings([feed])
                op = sim.connected_graph.get_all_ops()["mm"]
                w = sim.qc_quantize_op_dict["w"]
                x = input_quantizer(sim, op, 1)
                y = sim.qc_quantize_op_dict["y"]
                self.assertIn("w", sim.param_names)
                self.assertEqual((w.enabled, w.bitwidth, x.bitwidth, y.bitwidth), (True, 8, 16, 16))
                self.assertEqual((w.quant_info.channelAxis, len(w.get_encodings())), (2, weight.shape[-2]))
                actual = sim.session.run(None, feed)[0]
                expected = y.quantize_dequantize(np.matmul(w.quantize_dequantize(weight),
                                                          x.quantize_dequantize(feed["x"])))
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-5)
                artifacts = pipeline.export_onnx_json(sim, source, self.fixture.path / method, "mm")
                encoding = json.loads(artifacts["encodings"].read_text())
                self.assertEqual(encoding["param_encodings"]["w"]["dtype"], "INT8")
                self.assertEqual(len(encoding["param_encodings"]["w"]["scale"]), weight.shape[-2])
                self.assertEqual(set(encoding["activation_encodings"]["mm"]["input"]), {"1"})
                restored = pipeline.load_onnx_ptq_artifacts(
                    artifacts, feed, activation_type="int16", param_type="int8", quant_scheme="min_max")
                np.testing.assert_array_equal(restored.session.run(None, feed)[0], actual)

    def test_input_list_overrides_global_activation_precision(self):
        for split_linear in (False, True):
            with self.subTest(split_linear=split_linear):
                sim, _ = self.fixture.sim(bias=split_linear, matmul_add=split_linear)
                self.fixture.apply_config(sim, {
                    'default_bitwidth': {'weight': 16, 'output': 16},
                    'layer_name_config': {'fc': {'input_bitwidth': [8, 8]}},
                })
                op = sim.connected_graph.get_all_ops()['fc']
                self.assertEqual(input_quantizer(sim, op, 0).bitwidth, 8)
                self.assertEqual(sim.qc_quantize_op_dict['w'].bitwidth, 8)

    def test_matmul_input_override_keeps_producer_output_precision(self):
        sim, _, _ = self.fixture.model([
            helper.make_node('Relu', ['x'], ['before'], name='producer'),
            helper.make_node('MatMul', ['before', 'w'], ['y'], name='matmul'),
        ], {'x': [1, 4]}, {'y': [1, 2]},
            {'w': np.ones((4, 2), dtype=np.float32)})
        self.fixture.apply_config(sim, {
            'default_bitwidth': {'weight': 16, 'output': 16},
            'layer_name_config': {
                'producer': {'output_bitwidth': 16},
                'matmul': {'input_bitwidth': [8, 8]},
            },
        })
        op = sim.connected_graph.get_all_ops()['matmul']
        self.assertEqual(sim.qc_quantize_op_dict['before'].bitwidth, 16)
        self.assertEqual(input_quantizer(sim, op, 0).bitwidth, 8)
        self.assertEqual(input_quantizer(sim, op, 1).bitwidth, 8)

    def test_dynamic_matmul_input_settings_match_torch(self):
        import torch
        from torch import nn
        from aimet_torch._base.nn.modules.custom import MatMul
        from aimet_torch.utils_rx import apply_mixed_precision_bitwidth
        from aimet_torch.v2.quantsim import QuantizationSimModel

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.producer = nn.ReLU()
                self.matmul = MatMul()

            def forward(self, x, right):
                return self.matmul(self.producer(x), right)

        base = json.loads(self.fixture.config.read_text())
        base['defaults']['activations'].update(input_bitwidth=16, output_bitwidth=16)
        self.fixture.config.write_text(json.dumps(base))
        for widths, expected in (([8, 8], [8, 8]), ([8, None], [8, 16])):
            with self.subTest(input_bitwidth=widths):
                config = {
                    'layer_name_config': {
                        'producer': {'output_bitwidth': 16},
                        'matmul': { 'input_bitwidth': widths},
                    },
                }
                torch_sim = QuantizationSimModel(Model().eval(),
                    (torch.ones(1, 4), torch.ones(4, 2)),
                    config_file=str(self.fixture.config), default_output_bw=16)
                config_path = self.fixture.path / 'torch-mixed.json'
                config_path.write_text(json.dumps(config))
                apply_mixed_precision_bitwidth(torch_sim.model, str(config_path), verbose=False)
                torch_inputs = [q.bitwidth for q in torch_sim.model.matmul.input_quantizers]
                self.assertEqual(torch_inputs, expected)
                self.assertEqual(torch_sim.model.producer.output_quantizers[0].bitwidth, 16)

                onnx_sim, _, _ = self.fixture.model([
                    helper.make_node('Relu', ['x'], ['before'], name='producer'),
                    helper.make_node('MatMul', ['before', 'right'], ['y'], name='matmul'),
                ], {'x': [1, 4], 'right': [4, 2]}, {'y': [1, 2]})
                self.fixture.apply_config(onnx_sim, config)
                op = onnx_sim.connected_graph.get_all_ops()['matmul']
                self.assertEqual(
                    [input_quantizer(onnx_sim, op, index).bitwidth for index in range(2)],
                    torch_inputs,
                )
                self.assertEqual(onnx_sim.qc_quantize_op_dict['before'].bitwidth,
                    torch_sim.model.producer.output_quantizers[0].bitwidth)

    def test_named_matmul_operand_settings_ignore_unrelated_linear_type_rule(self):
        for type_config in ({}, {'QuantizedLinear': {'output_bitwidth': 16}}):
            with self.subTest(layer_type_config=type_config):
                sim, _ = self.fixture.sim(bias=False)
                for quantizer in sim.qc_quantize_op_dict.values():
                    quantizer.set_bitwidth(16)
                self.fixture.apply_config(sim, {
                    'default_bitwidth': {'weight': 16, 'output': 16},
                    'layer_type_config': type_config,
                    'layer_name_config': {'fc': {'input_bitwidth': [8, 8]}},
                })
                op = sim.connected_graph.get_all_ops()['fc']
                self.assertEqual(input_quantizer(sim, op, 0).bitwidth, 8)
                self.assertEqual(input_quantizer(sim, op, 1).bitwidth, 8)

    def test_repeated_graph_input_has_independent_operand_grids(self):
        sim, _, _ = self.fixture.model([
            helper.make_node('MatMul', ['x', 'x'], ['y'], name='matmul'),
        ], {'x': [2, 2]}, {'y': [2, 2]})
        self.fixture.apply_config(sim, {
            'default_bitwidth': {'output': 16},
            'layer_name_config': {'matmul': {'input_bitwidth': [8, 16]}},
        })
        op = sim.connected_graph.get_all_ops()['matmul']
        left, right = [input_quantizer(sim, op, index) for index in range(2)]
        self.assertIsNot(left, right)
        self.assertEqual([left.bitwidth, right.bitwidth], [8, 16])
        self.assertFalse(sim.qc_quantize_op_dict['x'].enabled)

    def test_matmul_branches_keep_separate_input_precision(self):
        for transpose in (False, True):
            with self.subTest(transpose=transpose):
                nodes = [helper.make_node('Relu', ['x'], ['before'], name='producer')]
                left = 'before'
                if transpose:
                    nodes.append(helper.make_node('Transpose', ['before'], ['moved'],
                        name='transpose', perm=[1, 0]))
                    left = 'moved'
                nodes.extend([
                    helper.make_node('MatMul', [left, 'wa'], ['ya'], name='branch_a'),
                    helper.make_node('MatMul', ['before', 'wb'], ['yb'], name='branch_b'),
                ])
                sim, _, _ = self.fixture.model(nodes, {'x': [2, 2]},
                    {'ya': [2, 2], 'yb': [2, 2]},
                    {'wa': np.ones((2, 2), dtype=np.float32),
                     'wb': np.ones((2, 2), dtype=np.float32)})
                self.fixture.apply_config(sim, {
                    'layer_name_config': {
                        'producer': {'output_bitwidth': 16},
                        'branch_a': {'input_bitwidth': 8, 'weight_bitwidth': 8},
                        'branch_b': {'input_bitwidth': 16, 'weight_bitwidth': 16},
                    },
                })
                ops = sim.connected_graph.get_all_ops()
                for name, parameter, width in (('branch_a', 'wa', 8), ('branch_b', 'wb', 16)):
                    self.assertEqual(input_quantizer(sim, ops[name], 0).bitwidth, width)
                    self.assertEqual(sim.qc_quantize_op_dict[parameter].bitwidth, width)
                self.assertIsNot(input_quantizer(sim, ops['branch_a'], 0),
                    input_quantizer(sim, ops['branch_b'], 0))
                self.assertTrue(sim.qc_quantize_op_dict['before'].enabled)
                self.assertEqual(sim.qc_quantize_op_dict['before'].bitwidth, 16)

    def test_normalized_matmul_keeps_activations_and_weight_independent(self):
        base = json.loads(self.fixture.config.read_text())
        base['defaults']['activations'].update(input_bitwidth=16, output_bitwidth=16)
        base['defaults']['params']['weight']['bitwidth'] = 16
        self.fixture.config.write_text(json.dumps(base))
        cases = (
            ({'input_bitwidth': 8}, 16),
            ({'input_bitwidth': [8, None]}, 16),
            ({'input_bitwidth': 8, 'weight_bitwidth': 8}, 8),
            ({'input_bitwidth': [8], 'weight_bitwidth': 8}, 8),
        )
        for settings, weight_width in cases:
            with self.subTest(settings=settings):
                sim, _ = self.fixture.sim(matmul_add=True)
                self.fixture.apply_config(sim, {
                    'layer_name_config': {'fc': settings},
                })
                op = sim.connected_graph.get_all_ops()['fc']
                self.assertEqual(input_quantizer(sim, op, 0).bitwidth, 8)
                self.assertEqual(sim.qc_quantize_op_dict['w'].bitwidth, weight_width)

    def test_normalized_matmul_keeps_named_operand_signedness(self):
        sim, _ = self.fixture.sim(matmul_add=True)
        self.fixture.apply_config(sim, {
            'layer_name_config': {'fc': {
                'input_bitwidth': 8,
                'input_signed': True,
                'weight_signed': False,
            }},
        })
        op = sim.connected_graph.get_all_ops()['fc']
        self.assertTrue(input_quantizer(sim, op, 0).signed)
        self.assertFalse(sim.qc_quantize_op_dict['w'].signed)


if __name__ == '__main__':
    unittest.main()
