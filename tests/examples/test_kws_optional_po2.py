"""Exercise both KWS entry points with actual JSON1 workflow switches."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gru_interface_binding
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from aimet_common import run_context as runtime
from aimet_torch.native_recurrent import named_native_recurrent
from aimet_torch.v2.nn import QuantizationMixin
from examples import quick_start_kws as kws
from tests.examples import BASE_CONFIG_FILE, NODE_OVERRIDE_CONFIG_FILE



class KwsOptionalPo2Test(unittest.TestCase):
    def setUp(self):
        if gru_interface_binding.cpu_only:
            self.device = torch.device('cpu')
        elif torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.skipTest('The CUDA recurrent wheel requires a CUDA device')
        runtime.configure_output(timestamp_output=False)
        self.addCleanup(runtime.configure_output)
        torch.manual_seed(67)

    def assert_bias_grid(self, model, *, aligned, rtol=1e-6):
        count = 0
        for name, module in model.named_modules():
            if not isinstance(module, (nn.Conv2d, nn.Linear)) or not isinstance(module, QuantizationMixin):
                continue
            if module.bias is None:
                continue
            count += 1
            bias = module.param_quantizers['bias']
            self.assertEqual(bias.bitwidth, 32 if aligned else 8, name)
            self.assertTrue(bias.is_initialized(), name)
            if not aligned:
                continue
            self.assertTrue(bias.signed, name)
            self.assertTrue(bias.symmetric, name)
            expected = (module.input_quantizers[0].get_scale().reshape(())
                        * module.param_quantizers['weight'].get_scale().reshape(-1))
            # CPU transfer and JSON restore can change range-derived scales by FP32 ULPs.
            torch.testing.assert_close(bias.get_scale().reshape(-1), expected, rtol=rtol, atol=0,
                                       msg=lambda message: f'{name}: {message}')
        self.assertGreater(count, 0)

    def check_workflow(self, *, ptq_only, skip_po2=True, align_bias=True, overrides=None):
        if not ptq_only and self.device.type != 'cuda':
            self.skipTest('Floating-point training and QAT require the CUDA recurrent wheel')
        example = kws
        original_export = example.export_onnx_json
        original_evaluate = example.evaluate
        original_load = example.load_quantizer_encodings
        restored_models = set()
        waveforms = torch.randn(2, example.TARGET_LEN) * .02
        probe = torch.randn(2, *example.FEATURE_SHAPE)
        exported_outputs = []
        data = TensorDataset(waveforms, torch.tensor([2, 3]))
        loader = DataLoader(data, batch_size=2, shuffle=False, num_workers=0)
        loaders = {name: loader for name in ('train', 'val', 'test', 'calib')}

        def new_model(rnn_type):
            # Keep the second dense layer so the classifier does not directly
            # consume a potentially all-zero ReLU on the two calibration samples.
            return example.AttMHRNN(rnn_type=rnn_type, cnn_filters=(2, 1), rnn_layers=1,
                                     rnn_units=4, heads=1, dense_units=(4, 4), dropout=0.)\
                .to(self.device)

        def evaluate(model, *args, **kwargs):
            if any(isinstance(module, QuantizationMixin) for module in model.modules()):
                self.assert_bias_grid(model, aligned=align_bias,
                                      rtol=1e-6 if id(model) in restored_models else 0)
            return original_evaluate(model, *args, **kwargs)

        def load(model, *args, **kwargs):
            report = original_load(model, *args, **kwargs)
            restored_models.add(id(model))
            self.assert_bias_grid(model, aligned=align_bias)
            model.eval()
            with torch.no_grad():
                actual = model(probe.to(next(model.parameters()).device)).detach().cpu()
            torch.testing.assert_close(actual, exported_outputs[-1], atol=1e-5, rtol=1e-4)
            return report

        exported = []

        def export(sim, *args, **kwargs):
            self.assert_bias_grid(sim.model, aligned=align_bias)
            original_device = next(sim.model.parameters()).device
            try:
                sim.model.to(self.device)
                with torch.no_grad():
                    exported_outputs.append(sim.model(probe.to(self.device)).detach().cpu())
            finally:
                sim.model.to(original_device)
            for name, module, operator in named_native_recurrent(sim.model):
                if operator.onnx_type == 'GRU':
                    self.assertEqual(module.use_pot2_scale, not skip_po2)
                document = module.export_quant_params_to_aimet_format(
                    {}, module_name=name, for_onnx=False)
                scales = [np.asarray(record['scale']).reshape(-1)
                          for record in document['param_encodings'].values()
                          if not record['dtype'].startswith('FLOAT')]
                logarithms = np.log2(np.concatenate(scales))
                self.assertEqual(bool(np.any(np.abs(logarithms - np.rint(logarithms)) > 1e-4)),
                                 skip_po2, name)
            result = original_export(sim, *args, **kwargs)
            exported.append((result['onnx'], result['encodings']))
            return result

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config = json.loads(BASE_CONFIG_FILE.read_text())
            config["defaults"]["power_of_2"]["enabled"] = not skip_po2
            config["defaults"]["bias_alignment"]["enabled"] = align_bias
            base = directory / "base.json"
            base.write_text(json.dumps(config))
            calib, validation = directory / 'feeds/calib', directory / 'feeds/val'
            for folder in (calib, validation):
                folder.mkdir(parents=True)
                for index, waveform in enumerate(waveforms):
                    np.savez(folder / f'{index:05d}.npz', input=waveform.unsqueeze(0).numpy())
            (directory / 'feeds/manifest.json').write_text(json.dumps({
                f'{split}_{field}': value
                for split in ('calib', 'val')
                for field, value in (('files', ['00000.npz', '00001.npz']), ('labels', [2, 3]))
            }))
            for rnn_type in ('gru', 'lstm'):
                with self.subTest(rnn_type=rnn_type), contextlib.redirect_stdout(io.StringIO()) as output, \
                     patch.object(example, 'build_dataloaders', return_value=loaders), \
                     patch.object(example, '_new_model', side_effect=new_model), \
                     patch.object(example, 'QuantizationSimModel', wraps=example.QuantizationSimModel) as create_sim, \
                     patch.object(example, 'evaluate', side_effect=evaluate), \
                     patch.object(example, 'load_quantizer_encodings', side_effect=load), \
                     patch.object(example, 'export_onnx_json', side_effect=export):
                    arguments = ['--rnn_type', rnn_type, '--device', str(self.device),
                                 '--output-dir', str(directory / 'runs'), '--base-config', str(base)]
                    if overrides is not None:
                        arguments += ['--node-override-config', str(overrides)]
                    if ptq_only:
                        checkpoint = directory / f'{rnn_type}.pth'
                        example.save_checkpoint(new_model(rnn_type), checkpoint, rnn_type)
                        arguments += ['--ptq-only', '--fp-checkpoint', str(checkpoint),
                                      '--calib-dir', str(calib), '--validation-dir', str(validation)]
                    example.main(arguments)
                    configs = [(call.kwargs['base_config_file'], call.kwargs['node_override_config_file'])
                               for call in create_sim.call_args_list]
                    self.assertEqual(configs, [(base, overrides), (base, overrides)])
                    root = directory / 'runs' / rnn_type
                    self.assertEqual(json.loads((root / 'run.json').read_text())['status'], 'success')
                    self.assertEqual('Power-of-2' in output.getvalue(), not skip_po2)
                    self.assertTrue(Path(exported[-1][0]).is_file())
                    self.assertTrue(Path(exported[-1][1]).is_file())
                    if ptq_only:
                        metadata = json.loads((root / 'exports/att_mh_rnn_kws_ptq.metadata.json').read_text())
                        if skip_po2:
                            self.assertNotIn('all_power_of_2', metadata)
                        else:
                            self.assertTrue(metadata['all_power_of_2'])
                        expected_stages = {'fp32', 'ptq', 'restored'}
                        if not skip_po2:
                            expected_stages.add('po2')
                        self.assertEqual(set(metadata['accuracy']), expected_stages)
                        self.assertEqual(metadata['restored_quantized_vs_pre_export'][0]['sample_count'], 2)
                        self.assertNotIn('restore_max_abs', metadata)
                        self.assertNotIn('restore_atol', metadata)
                        self.assertNotIn('restore_rtol', metadata)
                        self.assertFalse((root / 'exports/outputs.npz').exists())
                    else:
                        self.assertTrue((root / 'checkpoints/att_mh_rnn_kws_qat.pth').is_file())

    def test_ptq_only_without_optional_po2_exports_and_restores(self):
        for align_bias in (False, True):
            with self.subTest(align_bias=align_bias):
                self.check_workflow(ptq_only=True, align_bias=align_bias)

    def test_qat_without_optional_po2_exports_and_restores(self):
        self.check_workflow(ptq_only=False)

    def test_zero_relu_output_can_overflow_aligned_int32_bias(self):
        layer = nn.Conv2d(4, 1, 1)
        with torch.no_grad():
            layer.weight.fill_(.2)
            layer.bias.fill_(-.43)
        model = nn.Sequential(nn.ReLU(), layer).eval().to(self.device)
        inputs = -torch.ones(2, 4, 1, 1, device=self.device)
        with tempfile.TemporaryDirectory() as directory:
            config = json.loads(BASE_CONFIG_FILE.read_text())
            config["defaults"]["power_of_2"]["enabled"] = False
            config["defaults"]["bias_alignment"].update(enabled=True, bitwidth=32)
            base = Path(directory) / "base.json"
            base.write_text(json.dumps(config))
            sim = kws.QuantizationSimModel(model, inputs, base_config_file=base)
            with self.assertRaisesRegex(ValueError, "bias.*32.*范围"):
                kws.compute_encodings(sim, [inputs])

    def test_ptq_only_with_optional_po2_exports_and_restores(self):
        for align_bias in (False, True):
            with self.subTest(align_bias=align_bias):
                self.check_workflow(ptq_only=True, skip_po2=False, align_bias=align_bias,
                                    overrides=NODE_OVERRIDE_CONFIG_FILE)


if __name__ == '__main__':
    unittest.main()
