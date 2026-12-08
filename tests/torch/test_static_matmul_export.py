"""静态 MatMul 自动规范化后的图、权重通道轴和编码回载回归。"""
import copy
import json
from pathlib import Path
import unittest

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from aimet_common.compiler_graph_validation import validate_compiler_encoding_graph
from aimet_torch.model_preparer import prepare_model
from aimet_torch.staged_quantization_utils import load_quantizer_encodings
from aimet_torch.utils_rx import apply_mixed_precision_bitwidth, apply_power_of_2_workflow
from aimet_torch.v2.nn import compute_encodings
from aimet_torch.v2.quantsim import QuantizationSimModel
from tests.support.torch_export import CONFIG, TorchExportFixture, exporter


class StaticMatMul(nn.Module):
    def __init__(self, *, left, broadcast=False, square=False, trainable=False):
        super().__init__()
        self.left = left
        channels, inner = (4, 4) if square else (5, 4)
        # 每个输出通道具有不同范围，让逐通道轴错误不能被相同 scale 掩盖。
        values = (torch.arange(1, channels * inner + 1, dtype=torch.float32) + .173).reshape(channels, inner)
        values *= torch.linspace(.03, .71, channels)[:, None]
        values[::2, ::2].neg_()
        if not left:
            values = values.T.contiguous()
        if broadcast:
            values = values.reshape(1, 1, *values.shape)
        if trainable:
            self.matrix = nn.Parameter(values)
        else:
            self.register_buffer('matrix', values)

    def forward(self, x):
        return torch.matmul(self.matrix, x) if self.left else torch.matmul(x, self.matrix)


class StaticMatMulExportTest(unittest.TestCase):
    def setUp(self):
        self.fixture = TorchExportFixture(self)

    def sim(self, model, x, *, calibrate=True):
        prepared = prepare_model(model.eval())
        torch.testing.assert_close(prepared(x), model(x), rtol=1e-6, atol=1e-6)
        config = json.loads(CONFIG.read_text())
        config['defaults']['activations'].update(input_bitwidth=None, output_bitwidth=None)
        path = Path(self.fixture.tmp.name) / 'static-matmul.json'
        path.write_text(json.dumps(config))
        sim = QuantizationSimModel(prepared, x, quant_scheme='tf',
                                  default_param_bw=8, default_output_bw=16,
                                  config_file=path)
        if calibrate:
            with torch.no_grad(), compute_encodings(sim.model):
                sim.model(x)
                sim.model(x * .75)
        return sim

    def normalized_layer(self, sim):
        layers = [(name, module) for name, module in sim.model.named_modules()
                  if getattr(module, '_rx_matmul_source', None) is not None]
        self.assertEqual(len(layers), 1)
        name, module = layers[0]
        self.assertIsInstance(module, nn.Linear)
        self.assertIsNone(module.bias)
        return name, module

    def export(self, sim, x, prefix):
        return exporter.export_onnx_json(sim, self.fixture.tmp.name, prefix,
                                         dummy_input_shape=tuple(x.shape))

    def assert_state_equal(self, actual, expected):
        if isinstance(actual, torch.Tensor):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        elif isinstance(actual, dict):
            self.assertEqual(actual.keys(), expected.keys())
            for key, value in actual.items():
                self.assert_state_equal(value, expected[key])
        elif isinstance(actual, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for value, previous in zip(actual, expected):
                self.assert_state_equal(value, previous)
        else:
            self.assertEqual(actual, expected)

    def check_export(self, model, sim, x, prefix):
        name, layer = self.normalized_layer(sim)
        before = copy.deepcopy(sim.model.state_dict())
        quantized = sim.model(x).detach().clone()
        onnx_path, enc_path = self.export(sim, x, prefix)
        graph = onnx.load(onnx_path)
        onnx.checker.check_model(graph, full_check=True)
        document = json.loads(Path(enc_path).read_text())
        weights = {value.name: value for value in graph.graph.initializer}
        matmuls = [node for node in graph.graph.node if node.op_type == 'MatMul']
        self.assertEqual(len(matmuls), 1)
        compute = matmuls[0]
        key = f'{name}.weight'
        self.assertEqual(compute.name, name)
        self.assertEqual(compute.input[1], key)
        self.assertNotIn(compute.input[0], weights)
        self.assertEqual(tuple(weights[key].dims), tuple(layer.weight.T.shape))
        self.assertEqual(set(document['param_encodings']), {key})
        self.assertEqual(set(document['activation_encodings']), {name})
        self.assertEqual(set(document['activation_encodings'][name]['input']), {'0'})
        self.assertEqual(document['activation_encodings'][name]['input']['0']['bitwidth'], 16)
        self.assertEqual(document['activation_encodings'][name]['input']['0']['enc_type'], 'PER_TENSOR')
        record = document['param_encodings'][key]
        self.assertEqual(record['bitwidth'], 8)
        self.assertEqual(record['enc_type'], 'PER_CHANNEL')
        self.assertEqual(record['axis'], 1)
        self.assertEqual(len(record['scale']), layer.out_features)
        self.assertGreater(len(set(record['scale'])), 1)
        self.assertFalse(any(node.op_type in ('QuantizeLinear', 'DequantizeLinear') for node in graph.graph.node))
        self.assertFalse(any(node.domain not in ('', 'ai.onnx') for node in graph.graph.node))
        self.assertNotIn('matrix', weights)

        # 验证元素与量化网格的实际对应，不只比较 shape 和 scale 数量。
        exported_weight = onnx.numpy_helper.to_array(weights[key])
        np.testing.assert_array_equal(exported_weight, layer.weight.detach().cpu().numpy().T)
        scales = np.asarray(record['scale'], dtype=np.float64)[None, :]
        zero_points = np.asarray(record['zero_point'], dtype=np.int64)[None, :]
        quantizer = layer.param_quantizers['weight']
        codes = np.clip(np.rint(exported_weight / scales) + zero_points,
                        quantizer.qmin, quantizer.qmax)
        dequantized = (codes - zero_points) * scales
        expected_weight = quantizer(layer.weight).detach().as_subclass(torch.Tensor).cpu().numpy().T
        np.testing.assert_allclose(dequantized, expected_weight, rtol=1e-6, atol=1e-7)

        session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
        output = session.run(None, {session.get_inputs()[0].name: x.numpy()})[0]
        # ONNX 是浮点计算图，量化编码在 sidecar；这里与浮点模型比较。
        np.testing.assert_allclose(output, model(x).detach().numpy(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sim.model(x), quantized, rtol=0, atol=0)
        self.assert_state_equal(sim.model.state_dict(), before)
        return graph, document, enc_path

    def test_frozen_left_and_right_broadcast_export_and_reload(self):
        for left in (True, False):
            for broadcast in (False, True):
                with self.subTest(left=left, broadcast=broadcast):
                    model = StaticMatMul(left=left, broadcast=broadcast)
                    original = copy.deepcopy(model.state_dict())
                    shape = (4, 3) if left else (3, 4)
                    if broadcast:
                        shape = (2, 3, *shape)
                    x = torch.randn(*shape)
                    sim = self.sim(model, x)
                    _, layer = self.normalized_layer(sim)
                    self.assertFalse(layer.weight.requires_grad)
                    _, _, enc_path = self.check_export(model, sim, x, f'static_{left}_{broadcast}')
                    fresh = self.sim(model, x, calibrate=False)
                    load_quantizer_encodings(fresh.model, enc_path, skip_if_not_found=False,
                                             allow_overwrite=False, verbose=False)
                    torch.testing.assert_close(fresh.model(x), sim.model(x), rtol=1e-5, atol=1e-6)
                    for key, value in model.state_dict().items():
                        torch.testing.assert_close(value, original[key], rtol=0, atol=0)

    def test_square_matrix_keeps_column_axis_and_rejects_wrong_declaration(self):
        model = StaticMatMul(left=True, square=True)
        x = torch.randn(4, 3)
        sim = self.sim(model, x)
        graph, document, _ = self.check_export(model, sim, x, 'square')
        name, _ = self.normalized_layer(sim)
        for axis in (0, True, 2, -3):
            with self.subTest(axis=axis):
                invalid = copy.deepcopy(document)
                invalid['param_encodings'][f'{name}.weight']['axis'] = axis
                with self.assertRaisesRegex(ValueError, r'weight.axis.*axis 1'):
                    validate_compiler_encoding_graph(graph, invalid)

    def test_broadcast_constant_preserves_leading_dimensions_for_small_rank_input(self):
        # 去掉常量的前导 1 维后，原 MatMul 的广播输出形状仍必须保留。
        for left, shape in ((True, (4, 3)), (True, (4,)), (False, (4,))):
            with self.subTest(left=left, shape=shape):
                model = StaticMatMul(left=left, broadcast=True)
                x = torch.randn(*shape)
                sim = self.sim(model, x)
                self.assertEqual(sim.model(x).shape, model(x).shape)
                self.check_export(model, sim, x, f'broadcast_rank_{left}_{len(shape)}')

    def test_qat_weights_and_parameter_encodings_reload_together(self):
        model = StaticMatMul(left=True, trainable=True)
        x = torch.randn(4, 3)
        sim = self.sim(model, x)
        _, layer = self.normalized_layer(sim)
        self.assertTrue(layer.weight.requires_grad)
        for quantizer in (*layer.input_quantizers, *layer.output_quantizers,
                          *layer.param_quantizers.values()):
            if quantizer is not None:
                quantizer.requires_grad_(False)
        previous = layer.weight.detach().clone()
        optimizer = torch.optim.SGD([layer.weight], lr=.01)
        optimizer.zero_grad()
        sim.model(x).square().mean().backward()
        optimizer.step()
        self.assertFalse(torch.equal(layer.weight, previous))
        expected = sim.model(x).detach().clone()
        _, enc_path = self.export(sim, x, 'qat')
        fresh = self.sim(model, x, calibrate=False)
        fresh.model.load_state_dict(sim.model.state_dict(), strict=True)
        load_quantizer_encodings(fresh.model, enc_path, skip_if_not_found=False,
                                 allow_overwrite=False, verbose=False)
        torch.testing.assert_close(fresh.model(x), expected, rtol=1e-5, atol=1e-6)

    def test_master_weights_restore_through_normalized_template_after_po2_qat(self):
        for left in (True, False):
            with self.subTest(left=left):
                model = StaticMatMul(left=left, trainable=True)
                x = torch.randn(*(4, 3) if left else (3, 4))
                settings = Path(self.fixture.tmp.name) / f'master_config_{left}.json'
                settings.write_text(json.dumps({
                    'default_bitwidth': {'weight': 8, 'output': 16},
                    'layer_name_config': {'module_matmul': {
                        'weight_bitwidth': 8,
                        'input_bitwidth': 16,
                        'output_bitwidth': 16,
                        'per_channel_quantization': True,
                    }},
                }))
                kwargs = {'quant_scheme': 'tf', 'config_file': str(CONFIG)}
                sim = QuantizationSimModel(prepare_model(model.eval()), x, **kwargs)
                apply_mixed_precision_bitwidth(sim.model, str(settings), verbose=False)
                with torch.no_grad(), compute_encodings(sim.model):
                    sim.model(x)
                apply_power_of_2_workflow(sim.model, method='cover_range', verbose=False)
                _, layer = self.normalized_layer(sim)
                for quantizer in (*layer.input_quantizers, *layer.output_quantizers,
                                  *layer.param_quantizers.values()):
                    if quantizer is not None:
                        quantizer.requires_grad_(False)
                previous = layer.weight.detach().clone()
                optimizer = torch.optim.SGD([layer.weight], lr=.01)
                optimizer.zero_grad()
                sim.model(x).square().mean().backward()
                optimizer.step()
                self.assertFalse(torch.equal(layer.weight, previous))
                expected = sim.model(x).detach().clone()
                _, enc_path = self.export(sim, x, f'master_qat_{left}')
                checkpoint = Path(self.fixture.tmp.name) / f'master_{left}.pth'
                saved_master = sim.get_original_model(sim.model, qdq_weights=False)
                torch.save(saved_master.state_dict(), checkpoint)
                state = torch.load(checkpoint, map_location='cpu', weights_only=True)

                # 主权重的键已经属于规范化后的 Linear，先让同配置 QuantSim 提供
                # 该浮点拓扑，再严格加载；不能加载到仍带 matrix 的原始 MatMul 上。
                fresh = prepare_model(StaticMatMul(left=left, trainable=True).eval())
                template = QuantizationSimModel(fresh, x, **kwargs)
                master = template.get_original_model(template.model, qdq_weights=False)
                master.load_state_dict(state, strict=True)
                del template
                restored = QuantizationSimModel(master, x, **kwargs)
                self.assertEqual([(node.op, node.target) for node in master.graph.nodes],
                                 [(node.op, node.target) for node in restored.model.graph.nodes])
                apply_mixed_precision_bitwidth(restored.model, str(settings), verbose=False)
                load_quantizer_encodings(restored.model, enc_path, skip_if_not_found=False,
                                         allow_overwrite=False, verbose=False)
                _, restored_layer = self.normalized_layer(restored)
                self.assertTrue(restored_layer.weight.requires_grad)
                torch.testing.assert_close(restored_layer.weight, layer.weight, rtol=0, atol=0)
                torch.testing.assert_close(restored.model(x), expected, rtol=0, atol=0)
                for original, recovered in zip(
                        (*layer.input_quantizers, *layer.output_quantizers,
                         *layer.param_quantizers.values()),
                        (*restored_layer.input_quantizers, *restored_layer.output_quantizers,
                         *restored_layer.param_quantizers.values())):
                    if original is not None:
                        self.assertEqual(original.bitwidth, recovered.bitwidth)
                        self.assertEqual(original.shape, recovered.shape)
                        torch.testing.assert_close(original.get_scale(), recovered.get_scale(),
                                                   rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
