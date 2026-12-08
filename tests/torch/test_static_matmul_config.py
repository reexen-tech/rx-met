"""规范化后的算子按当前类型、激活端口及权重角色应用配置。"""

from collections import OrderedDict
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from aimet_common.run_context import execution
from aimet_common.rx_config import QuantizationRules
from aimet_torch.utils_rx import apply_mixed_precision_bitwidth
from aimet_torch.model_preparer import prepare_model
from aimet_torch.v2.quantsim import QuantizationSimModel
from tests.support.paths import REPO_ROOT
from aimet_torch.v2.nn import compute_encodings
from aimet_torch.v2.nn.modules.custom import QuantizedMatMul
from aimet_torch.v2.nn.true_quant import QuantizedLinear
from aimet_torch.v2.quantization.affine import QuantizeDequantize


class StaticMatMulConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='static-matmul-config-')
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    @staticmethod
    def linear(constant_operand=0, *, normalized=True):
        layer = QuantizedLinear(3, 2, bias=False)
        layer.param_quantizers['weight'] = QuantizeDequantize((2, 1), 8, True)
        layer.input_quantizers[0] = QuantizeDequantize((), 8, True)
        layer.output_quantizers[0] = QuantizeDequantize((), 8, True)
        if normalized:
            layer._rx_matmul_source = {
                'constant_operand': constant_operand,
                'source_name': 'matrix',
                'source_shape': (2, 3) if constant_operand == 0 else (3, 2),
            }
        return layer

    @staticmethod
    def matmul():
        layer = QuantizedMatMul()
        for index in range(2):
            layer.input_quantizers[index] = QuantizeDequantize((), 8, True)
        layer.output_quantizers[0] = QuantizeDequantize((), 8, True)
        return layer

    def apply(self, layer, settings=None, *, base=None, names=None):
        document = {}
        if settings is not None:
            document['layer_name_config'] = {'op': settings}
        if names is not None:
            document['layer_name_config'] = names
        original = copy.deepcopy(document)
        path = self.path / 'mixed.json'
        path.write_text(json.dumps(document))
        model = nn.Sequential(OrderedDict([('op', layer)]))
        model._rx_quantization_rules = QuantizationRules(base)
        with execution(self.path / 'runs', 'static_matmul_config'):
            stats = apply_mixed_precision_bitwidth(model, str(path), verbose=False)
        self.assertEqual(document, original)
        self.assertEqual(json.loads(path.read_text()), original)
        return model, stats

    def assert_bitwidths(self, layer, weight, activation, output=8):
        self.assertEqual(layer.param_quantizers['weight'].bitwidth, weight)
        self.assertEqual(layer.input_quantizers[0].bitwidth, activation)
        self.assertEqual(layer.output_quantizers[0].bitwidth, output)

    def test_user_model_uses_actual_linear_rule_after_conversion(self):
        class SourceModel(nn.Module):
            def __init__(self, side):
                super().__init__()
                self.side = side
                matrix = torch.tensor([[.25, .5, -.25], [1., -.5, .125]])
                self.register_buffer('matrix', matrix.reshape(1, 1, 2, 3)
                                     if side == 0 else matrix.T)

            def forward(self, x):
                return torch.matmul(self.matrix, x) if self.side == 0 else torch.matmul(x, self.matrix)

        config = json.loads((REPO_ROOT / 'examples/config/base_config.json').read_text())
        config['op_type']['Gemm'] = {'input_bitwidth': 16, 'output_bitwidth': 16,
                                     'params': {'weight': {'bitwidth': 8, 'per_channel_quantization': 'True'}}}
        config['op_type']['MatMul'] = {'input_bitwidth': [6, 12]}
        path = self.path / 'matmul-rules.json'
        path.write_text(json.dumps(config))
        for side in (0, 1):
            with self.subTest(constant_operand=side):
                source = SourceModel(side).eval()
                original = source.matrix.clone()
                shape = (2, 4, 3, 5) if side == 0 else (2, 4, 5, 3)
                x = torch.linspace(-1, 1, 120).reshape(shape)
                sim = QuantizationSimModel(prepare_model(source), x, quant_scheme='min_max',
                                          config_file=path)
                layer = sim.model.module_matmul
                self.assertEqual(layer._rx_matmul_source['constant_operand'], side)
                self.assertIsInstance(layer, QuantizedLinear)
                self.assert_bitwidths(layer, 8, 16, 16)
                with torch.no_grad(), compute_encodings(sim.model):
                    actual = sim.model(x)
                    weight_grid = layer.param_quantizers['weight']
                    weight = weight_grid(layer.weight).dequantize()
                expected = weight.reshape_as(original) @ x if side == 0 else x @ weight.T
                torch.testing.assert_close(actual, expected)
                self.assertFalse(torch.allclose(actual, source(x)))
                self.assertEqual(weight_grid.get_scale().numel(), 2)
                self.assertEqual(layer.input_quantizers[0].get_scale().numel(), 1)
                self.assertEqual(sim.model(x).shape, source(x).shape)
                self.assertTrue(torch.isfinite(sim.model(x)).all())
                self.assertFalse(layer.weight.requires_grad)
                self.assertEqual(list(source.named_parameters()), [])
                torch.testing.assert_close(source.matrix, original, rtol=0, atol=0)

    def test_original_side_does_not_change_current_role_settings(self):
        for normalized, side in ((False, 0), (True, 0), (True, 1)):
            with self.subTest(normalized=normalized, side=side):
                layer = self.linear(side, normalized=normalized)
                self.apply(layer, {'weight_bitwidth': 7, 'input_bitwidth': [12],
                                   'weight_signed': True, 'input_signed': [False],
                                   'weight_symmetric': True, 'input_symmetric': False,
                                   'output_bitwidth': 16})
                self.assert_bitwidths(layer, 7, 12, 16)
                self.assertTrue(layer.param_quantizers['weight'].signed)
                self.assertTrue(layer.param_quantizers['weight'].symmetric)
                self.assertFalse(layer.input_quantizers[0].signed)
                self.assertFalse(layer.input_quantizers[0].symmetric)

    def test_linear_type_baseline_is_overridden_field_by_field_by_wildcard(self):
        layer = self.linear()
        _, stats = self.apply(layer, base={'op_type': {
            'MatMul': {'input_bitwidth': [7, 12]},
            'Gemm': {'params': {'weight': {'bitwidth': 5}}, 'input_bitwidth': 10},
        }}, names={'op*': {'input_bitwidth': 6}})
        self.assert_bitwidths(layer, 5, 6)
        self.assertEqual(stats['name_matched_count'], 1)

    def test_exact_name_wins_over_actual_type(self):
        layer = self.linear()
        self.apply(layer, {'weight_bitwidth': 6, 'input_bitwidth': 14},
                   base={'op_type': {'Gemm': {'params': {'weight': {'bitwidth': 5}}, 'input_bitwidth': 10}}})
        self.assert_bitwidths(layer, 6, 14)

    def test_matmul_type_does_not_block_actual_name_wildcard(self):
        layer = self.linear()
        self.apply(layer,
            base={'op_type': {'MatMul': {'input_bitwidth': [7, 12]}}},
            names={'op*': {'weight_bitwidth': 6, 'input_bitwidth': 14}})
        self.assert_bitwidths(layer, 6, 14)

    def test_unmatched_linear_uses_defaults_not_old_matmul_type(self):
        layer = self.linear()
        _, stats = self.apply(layer, base={
            'defaults': {'activations': {'input_bitwidth': 16, 'output_bitwidth': 16},
                         'params': {'weight': {'bitwidth': 6}}},
            'op_type': {'MatMul': {'input_bitwidth': [7, 12]}},
        })
        self.assert_bitwidths(layer, 6, 16, 16)
        self.assertEqual(stats['default_count'], 1)

    def test_input_domain_does_not_modify_weight_domain(self):
        layer = self.linear()
        self.apply(layer, {'input_signed': False, 'input_symmetric': False})
        self.assertTrue(layer.param_quantizers['weight'].signed)
        self.assertTrue(layer.param_quantizers['weight'].symmetric)
        self.assertFalse(layer.input_quantizers[0].signed)
        self.assertFalse(layer.input_quantizers[0].symmetric)

    def test_extra_port_warns_and_first_port_applies_to_single_input_linear(self):
        for normalized, side in ((False, 0), (True, 0), (True, 1)):
            for field, values in (('input_bitwidth', [12, 16]), ('input_signed', [False, True])):
                with self.subTest(normalized=normalized, side=side, field=field):
                    layer = self.linear(side, normalized=normalized)
                    with self.assertLogs('rx_met.config', level='WARNING') as logs:
                        self.apply(layer, {field: values})
                    self.assertIn(f'{field}[1]', '\n'.join(logs.output))
                    self.assert_bitwidths(layer, 8, 12 if field == 'input_bitwidth' else 8)
                    self.assertTrue(layer.param_quantizers['weight'].signed)
                    self.assertEqual(layer.input_quantizers[0].signed, field != 'input_signed')

    def test_disable_still_applies_when_extra_port_warns(self):
        layer = self.linear()
        with self.assertLogs('rx_met.config', level='WARNING') as logs:
            self.apply(layer, {'disable_quantization': True, 'input_bitwidth': [8, 16]})
        self.assertIn('input_bitwidth[1]', '\n'.join(logs.output))
        self.assertIsNone(layer.param_quantizers['weight'])
        self.assertIsNone(layer.input_quantizers[0])
        self.assertIsNone(layer.output_quantizers[0])

    def test_invalid_later_layer_fails_before_any_layer_is_modified(self):
        first, second = self.linear(), self.linear(1)
        model = nn.Sequential(OrderedDict([('first', first), ('second', second)]))
        config = {
            'layer_name_config': {
                'first': {'weight_bitwidth': 4, 'input_bitwidth': 16},
                'second': {'weight_bitwidth': 0},
            },
        }
        path = self.path / 'invalid-later.json'
        path.write_text(json.dumps(config))
        with execution(self.path / 'atomic', 'static_matmul_config'):
            with self.assertRaisesRegex(ValueError, 'second.*weight_bitwidth'):
                apply_mixed_precision_bitwidth(model, str(path), verbose=False)
        for layer in (first, second):
            self.assert_bitwidths(layer, 8, 8)
            self.assertTrue(layer.param_quantizers['weight'].signed)
            self.assertTrue(layer.input_quantizers[0].signed)

    def test_dynamic_matmul_keeps_two_input_configuration(self):
        layer = self.matmul()
        self.apply(layer, {'input_bitwidth': [8, 16], 'input_signed': [False, True]})
        self.assertEqual([q.bitwidth for q in layer.input_quantizers], [8, 16])
        self.assertEqual([q.signed for q in layer.input_quantizers], [False, True])

    def test_extra_dynamic_matmul_ports_warn_and_valid_ports_apply(self):
        for field, values in (('input_bitwidth', [8, 16, 8]),
                              ('input_signed', [True, False, True])):
            with self.subTest(field=field):
                layer = self.matmul()
                with self.assertLogs('rx_met.config', level='WARNING') as logs:
                    self.apply(layer, {field: values})
                self.assertIn(f'{field}[2]', '\n'.join(logs.output))
                observed = ([q.bitwidth for q in layer.input_quantizers] if field == 'input_bitwidth'
                            else [q.signed for q in layer.input_quantizers])
                self.assertEqual(observed, values[:2])

    def test_short_and_null_lists_keep_current_port_semantics(self):
        for widths, signs, expected_widths, expected_signs in (
                ([12], [False], [12, 8], [False, True]),
                ([None, 12], [None, False], [8, 12], [True, False]),
                ([], [], [8, 8], [True, True])):
            with self.subTest(widths=widths, signs=signs):
                layer = self.matmul()
                self.apply(layer, { 'input_bitwidth': widths,
                                   'input_signed': signs})
                self.assertEqual([q.bitwidth for q in layer.input_quantizers], expected_widths)
                self.assertEqual([q.signed for q in layer.input_quantizers], expected_signs)

    def test_linear_single_input_list_and_weight_field_are_independent(self):
        layer = self.linear()
        self.apply(layer, {'weight_bitwidth': 6, 'input_bitwidth': [12]})
        self.assert_bitwidths(layer, 6, 12)

    def test_explicit_granularity_and_valid_disabled_rule_remain_effective(self):
        layer = self.linear()
        self.apply(layer, {'per_channel_quantization': False})
        self.assertEqual(tuple(layer.param_quantizers['weight'].shape), ())
        self.apply(layer, {'disable_quantization': True, 'input_bitwidth': [16]})
        self.assertIsNone(layer.param_quantizers['weight'])
        self.assertIsNone(layer.input_quantizers[0])
        self.assertIsNone(layer.output_quantizers[0])


if __name__ == '__main__':
    unittest.main()
