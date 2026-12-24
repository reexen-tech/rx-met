"""Customer KWS workflow regression checks; run in the rx-met CUDA environment."""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from aimet_common import run_context as runtime

import onnx
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from examples import quick_start_kws as kws
from aimet_torch.rx_quant import apply_node_override_config
from aimet_torch.v2.nn import QuantizationMixin
from aimet_torch.v2.quantization.affine import QuantizeDequantize
from aimet_torch.v2.quantization.base import QuantizerBase
from tests.examples import BASE_CONFIG_FILE, NODE_OVERRIDE_CONFIG_FILE
from tests.support.encodings import (
    assert_public_encoding_document, assert_recurrent_encoding_schema,
)


class KwsExampleConfigurationTest(unittest.TestCase):
    def test_nonfinite_scores_fail_before_top1(self):
        labels = torch.tensor([0])
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                loader = [(torch.tensor([[3., 1.]]), labels), (torch.tensor([[value, 1.]]), labels)]
                with self.assertRaisesRegex(ValueError, r"NaN .* Inf .*batch=1"):
                    kws.evaluate(torch.nn.Identity(), loader, "cpu")

    def test_base_config_is_required_even_with_node_overrides(self):
        with contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
            kws.parse_args(['--node-override-config', 'nodes.json'])
        self.assertIn('--base-config', errors.getvalue())

    def test_invalid_config_is_rejected_before_training_or_checkpoint_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = root / 'bad.json'
            invalid.write_text('{')
            for mode in ([], ['--device', 'cpu', '--ptq-only', '--fp-checkpoint', 'unused.pth']):
                for path, error in ((root / 'missing.json', FileNotFoundError), (invalid, ValueError)):
                    for configs in (['--base-config', str(path)],
                                    ['--base-config', str(BASE_CONFIG_FILE), '--node-override-config', str(path)]):
                        with self.subTest(mode=mode, configs=configs), self.assertRaisesRegex(error, path.name):
                            kws.main(['--output-dir', directory, *mode, *configs])

    def test_accuracy_summary_omits_skipped_po2(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            kws.print_accuracy_summary(.7, .6, None, .65, .65)
        self.assertNotIn('Power-of-2', output.getvalue())
        self.assertIn('60.00%', output.getvalue())

    def test_ptq_only_accepts_shared_checkpoint_and_cpu_feeds(self):
        args = kws.parse_args([
            '--base-config', 'base.json',
            '--device', 'cpu', '--ptq-only', '--fp-checkpoint', '/models/gru.pth',
            '--calib-dir', '/data/calib', '--validation-dir', '/data/val',
            '--calib-limit', '2', '--validation-limit', '3',
        ])
        self.assertEqual(args.device, 'cpu')
        self.assertTrue(args.ptq_only)
        self.assertIsNone(args.node_overrides)
        self.assertEqual(args.fp_checkpoint, Path('/models/gru.pth'))
        self.assertEqual(args.calib_dir, Path('/data/calib'))
        self.assertEqual(args.calib_limit, 2)
        self.assertEqual(args.validation_limit, 3)
        with self.assertRaises(SystemExit):
            kws.parse_args(['--device', 'cpu', '--base-config', 'base.json'])

    def test_defaults_and_cli_ignore_example_environment_variables(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            'RX_MET_SPEECH_COMMANDS_ROOT': '/ignored/data',
            'RX_MET_KWS_OUTPUT_DIR': '/ignored/output',
            'RX_MET_KWS_FP_MODEL': '/ignored/model.pth',
        }):
            root = Path(directory)
            original_cwd = Path.cwd()
            try:
                os.chdir(root)
                namespace = runpy.run_path(kws.__file__, run_name='kws_output_test')
                for rnn_type in ('gru', 'lstm'):
                    args = namespace['parse_args'](['--rnn_type', rnn_type, '--base-config', 'base.json'])
                    self.assertEqual(args.output_dir / args.rnn_type,
                                     root / 'output/quick_start_kws' / rnn_type)
                    self.assertEqual(args.data_dir, Path('/datasets/speech_commands_v0.02'))
                    self.assertIsNone(args.fp_checkpoint)
                args = namespace['parse_args']([
                    '--base-config', 'base.json',
                    '--data-dir', str(root / 'cli-data'),
                    '--output-dir', str(root / 'cli-output'),
                    '--fp-checkpoint', str(root / 'cli-model.pth'),
                ])
                self.assertEqual(args.data_dir, root / 'cli-data')
                self.assertEqual(args.output_dir, root / 'cli-output')
                self.assertEqual(args.fp_checkpoint, root / 'cli-model.pth')
                with self.assertRaises(SystemExit):
                    namespace['parse_args'](['--device', 'cpu', '--ptq-only', '--base-config', 'base.json'])
            finally:
                os.chdir(original_cwd)

    def test_example_uses_custom_batchnorm(self):
        from aimet_torch.quantizable_batchnorm import QuantizableBatchNorm2d
        block = kws.ConvActBN(1, 4, (5, 1))
        self.assertIsInstance(block.bn, QuantizableBatchNorm2d)
        self.assertFalse(any(isinstance(m, nn.modules.batchnorm._BatchNorm)
                             for m in block.modules()))

    def test_checkpoint_rejects_wrong_model_type(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.pth'
            original = nn.Linear(4, 2)
            kws.save_checkpoint(original, path, 'gru')
            restored = nn.Linear(4, 2)
            kws.load_checkpoint(restored, path, 'gru', 'cpu')
            torch.testing.assert_close(restored.weight, original.weight)
            with self.assertRaisesRegex(ValueError, 'rnn_type'):
                kws.load_checkpoint(restored, path, 'lstm', 'cpu')
            with self.assertRaisesRegex(ValueError, '模型类型'):
                kws.save_checkpoint(restored, path, 'lstm')
            self.assertEqual(torch.load(path, weights_only=True)['rnn_type'], 'gru')

    def test_calibration_uses_unaugmented_training_samples(self):
        class Dataset(TensorDataset):
            def __init__(self, root, split):
                values = {'train': 1., 'val': 2., 'test': 3.}
                super().__init__(torch.full((2, 4), values[split]), torch.zeros(2, dtype=torch.long))
                self.train_mode = split == 'train'
        with patch.object(kws, 'SpeechCommandsKWS', Dataset), patch.object(kws, 'NUM_WORKERS', 0):
            loaders = kws.build_dataloaders('unused')
        self.assertTrue(loaders['train'].dataset.train_mode)
        self.assertFalse(loaders['calib'].dataset.train_mode)
        self.assertTrue(torch.all(next(iter(loaders['calib']))[0] == 1))
        self.assertTrue(torch.all(next(iter(loaders['test']))[0] == 3))


class KwsConvPrecisionTest(unittest.TestCase):
    def test_conv_relu_intermediate_grid(self):
        def make():
            block = nn.Module()
            block.conv = QuantizationMixin.from_module(nn.Conv2d(1, 1, 1))
            block.act = QuantizationMixin.from_module(nn.ReLU())
            for module in (block.conv, block.act):
                module.input_quantizers[0] = QuantizeDequantize((), 8, True)
                module.output_quantizers[0] = QuantizeDequantize((), 8, True)
            block.conv.param_quantizers['weight'] = QuantizeDequantize((), 8, True)
            block.conv.param_quantizers['bias'] = QuantizeDequantize((), 16, True)
            block.conv.weight.data.fill_(1)
            block.conv.bias.data.zero_()
            model = nn.Module()
            model.convs = nn.ModuleList([block])
            return model, block

        model, block = make()
        apply_node_override_config(model, NODE_OVERRIDE_CONFIG_FILE, verbose=False)
        self.assertEqual(block.conv.param_quantizers['weight'].bitwidth, 8)
        self.assertEqual(block.conv.param_quantizers['bias'].bitwidth, 16)
        self.assertEqual(block.conv.output_quantizers[0].bitwidth, 16)
        self.assertEqual(block.act.input_quantizers[0].bitwidth, 16)
        self.assertEqual(block.act.output_quantizers[0].bitwidth, 8)
        block.conv.input_quantizers[0] = None
        block.conv.param_quantizers['weight'] = None
        block.conv.param_quantizers['bias'] = None
        for q in (block.conv.output_quantizers[0], block.act.input_quantizers[0]):
            q.set_range(torch.tensor(-512.), torch.tensor(508.))
        block.act.output_quantizers[0].set_range(torch.tensor(-256.), torch.tensor(254.))
        model.requires_grad_(False)
        x = torch.tensor([[[[2.]]]])
        actual = block.act(block.conv(x))
        torch.testing.assert_close(actual, x, rtol=0, atol=0)
        # The old 8-bit Po2 intermediate rounds 2 / 4 to the even code 0.
        for q in (block.conv.output_quantizers[0], block.act.input_quantizers[0]):
            q.bitwidth = 8
            q.set_range(torch.tensor(-512.), torch.tensor(508.))
        torch.testing.assert_close(block.act(block.conv(x)), torch.zeros_like(x))


class KwsPowerPrecisionTest(unittest.TestCase):
    def test_external_mfcc_preserves_small_spectral_components(self):
        torch.manual_seed(42)
        frontend = kws.make_speech_features().eval()
        waveform = torch.randn(2, kws.TARGET_LEN) * .001
        scale = .001
        with torch.no_grad():
            frames = frontend.windowing(frontend.data_frame(waveform * scale))
            mel = frontend.mag_rdft_mel(frames)
            self.assertGreater(float(mel.min()), frontend.log_max.log_epsilon)
            features = frontend(waveform)
            small_features = frontend(waveform * scale)
            self.assertTrue(torch.isfinite(small_features).all())
            expected_shift = torch.log(torch.tensor(scale)) * frontend.dct.dct.sum(dim=0)
            torch.testing.assert_close(small_features - features,
                                       expected_shift.expand_as(features),
                                       atol=2e-5, rtol=2e-5)
            self.assertTrue(torch.isfinite(frontend(torch.zeros_like(waveform))).all())
        self.assertFalse(any(isinstance(module, QuantizerBase) for module in frontend.modules()))


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA is required')
class KwsExampleWorkflowTest(unittest.TestCase):
    def test_gru_and_lstm_customer_workflow(self):
        self.check_workflow(timestamp_output=True)

    def test_gru_and_lstm_fixed_output_workflow(self):
        self.check_workflow(timestamp_output=False)

    def check_workflow(self, *, timestamp_output):
        runtime.configure_output(timestamp_output=timestamp_output)
        self.addCleanup(runtime.configure_output)
        # Run the actual entry point. Small dimensions and random waveforms keep
        # this regression independent of Speech Commands and training accuracy.
        torch.manual_seed(23)
        data = TensorDataset(torch.randn(2, kws.TARGET_LEN) * 0.02, torch.tensor([2, 3]))
        loaders = {name: DataLoader(data, batch_size=2) for name in ('train', 'val', 'test', 'calib')}
        def new_model(rnn_type):
            return kws.AttMHRNN(rnn_type=rnn_type, rnn_units=4, heads=1,
                                dense_units=(4,), dropout=0).cuda()
        with tempfile.TemporaryDirectory() as directory:
            gru_metadata = None
            for rnn_type in ('gru', 'lstm'):
                with self.subTest(rnn_type=rnn_type), \
                     patch.object(kws, 'build_dataloaders', return_value=loaders), \
                     patch.object(kws, '_new_model', side_effect=new_model), \
                     contextlib.redirect_stdout(io.StringIO()):
                    kws.main(['--rnn_type', rnn_type, '--output-dir', directory,
                              '--base-config', str(BASE_CONFIG_FILE),
                              '--node-override-config', str(NODE_OVERRIDE_CONFIG_FILE),
                              '--fp-checkpoint', str(Path(directory) / rnn_type / 'model_fp_kws.pth')])
                    root = Path(directory) / rnn_type
                    if timestamp_output:
                        record_path, = root.glob('*/run.json')
                        execution = record_path.parent
                    else:
                        execution = root
                    output = execution / 'exports'
                    checkpoint = torch.load(execution / 'checkpoints/att_mh_rnn_kws_qat.pth', weights_only=True)
                    self.assertEqual(checkpoint['rnn_type'], rnn_type)
                    self.assertEqual(json.loads((execution / 'run.json').read_text())['status'], 'success')
                    self.assertTrue((execution / 'run.log').is_file())
                    graph = onnx.load(output / 'att_mh_rnn_kws.onnx')
                    onnx.checker.check_model(graph)
                    self.assertEqual(
                        [dimension.dim_value for dimension in graph.graph.input[0].type.tensor_type.shape.dim],
                        [1, kws.N_FRAMES, kws.N_MFCC])
                    self.assertFalse(any(n.op_type in ('Log', 'Softmax', 'MatMul', 'Gemm')
                                         for n in graph.graph.node))
                    self.assertFalse(any(n.op_type == 'BatchNormalization' for n in graph.graph.node))
                    nodes = [node for node in graph.graph.node if node.op_type in ('GRU', 'LSTM')]
                    self.assertEqual([node.op_type for node in nodes], [rnn_type.upper()] * 2)
                    encodings = json.loads((output / 'att_mh_rnn_kws.json').read_text())
                    assert_public_encoding_document(self, encodings)
                    node_names = {n.name for n in graph.graph.node}
                    initializer_names = {t.name for t in graph.graph.initializer}
                    self.assertLessEqual(set(encodings['activation_encodings']), node_names)
                    self.assertLessEqual(set(encodings['param_encodings']), initializer_names)
                    for index in (0, 1):
                        for parameter in ('weight', 'bias'):
                            self.assertIn(f'convs.{index}.bn.{parameter}', encodings['param_encodings'])
                    for node in graph.graph.node:
                        if '.bn.' in node.name and node.op_type in ('Sub', 'Div', 'Mul', 'Add'):
                            inputs = set(encodings['activation_encodings'][node.name]['input'])
                            # BN affine parameters own their QDQ at get_attr.
                            expected = {'0'} if node.input[1] in encodings['param_encodings'] else {'0', '1'}
                            self.assertEqual(inputs, expected, node.name)
                    metadata = (set(encodings), encodings['version'], encodings['schema_version'])
                    if rnn_type == 'gru':
                        gru_metadata = metadata
                    else:
                        self.assertEqual(metadata, gru_metadata)
                    for node in nodes:
                        self.assertTrue(encodings['activation_encodings'][node.name]['is_' + rnn_type.upper()])
                        assert_recurrent_encoding_schema(self, encodings['activation_encodings'][node.name])
                        if rnn_type == 'lstm':
                            layer = encodings['activation_encodings'][node.name]
                            dtype = 'INT16' if node.name == 'lstms.0' else 'INT8'
                            self.assertEqual(layer['internal_ops']['cell_state']['output'][0]['dtype'], dtype)
                            for field in ('internal_ops', 'internal_ops_reverse'):
                                for item in layer[field].values():
                                    scales = torch.as_tensor(item['output'][0]['scale'])
                                    torch.testing.assert_close(scales.log2(), scales.log2().round())


if __name__ == '__main__':
    unittest.main()
