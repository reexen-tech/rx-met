"""Detailed file output must not change quantization or console verbosity."""
import contextlib
import builtins
import io
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from aimet_common import run_context as runtime
from aimet_torch.model_preparer import prepare_model
from aimet_torch.v2.quantsim import QuantizationSimModel
from aimet_torch.v2.nn import compute_encodings
from aimet_torch.utils_rx import apply_mixed_precision_bitwidth, apply_power_of_2_workflow
from tests.support import onnx as fixtures
from tests.support.paths import REPO_ROOT


class RuntimeLoggingIntegrationTest(unittest.TestCase):
    def setUp(self):
        runtime.configure_output()
        self.addCleanup(runtime.configure_output)
        self.fixture = fixtures.OnnxFixture(self)
        self.addCleanup(runtime._finish_implicit)
        self.path = self.fixture.path
        self.empty_base = self.path / "empty.json"
        self.empty_base.write_text("{}")

    def torch_sim(self):
        torch.manual_seed(41)
        sim = QuantizationSimModel(prepare_model(nn.Sequential(nn.Linear(4, 2)).eval()),
                                   torch.ones(1, 4), config_file=str(self.fixture.config), quant_scheme='tf')
        with torch.no_grad(), compute_encodings(sim.model):
            sim.model(torch.ones(1, 4))
            sim.model(torch.tensor([[-2., 1., 3., -1.]]))
        return sim

    def assert_config_snapshots(self, root, sources):
        self.assertEqual({path.name for path in (root / 'config').glob('*.json')},
                         {f'{name}.json' for name in sources})
        record = json.loads((root / 'run.json').read_text())
        self.assertEqual(set(record['config']), set(sources))
        for name, source in sources.items():
            snapshot = root / 'config' / f'{name}.json'
            self.assertEqual(json.loads(snapshot.read_text()), json.loads(source.read_text()))
            self.assertEqual(record['config'][name]['source'], str(source.resolve()))
            self.assertEqual(record['config'][name]['path'], f'config/{name}.json')
            self.assertEqual(record['config'][name]['sha256'], runtime._sha256(snapshot))

    def assert_config_match(self, root, node, output_bitwidth):
        text = (root / 'debug.log').read_text()
        matches = [json.loads(line.split('quantization_config_match ', 1)[1])
                   for line in text.splitlines() if 'quantization_config_match ' in line]
        self.assertIn('quantization_config_applied ', text)
        self.assertNotIn('quantization_config_match ', (root / 'run.log').read_text())
        self.assertEqual(len(matches), 1)
        match = matches[0]
        self.assertEqual((match['node'], match['rule']), (node, node))
        self.assertEqual(match['effective']['outputs'][0]['bitwidth'], output_bitwidth)

    def test_onnx_details_are_written_when_verbose_is_false(self):
        from aimet_onnx.rx_ptq.mixed_precision import apply_onnx_mixed_precision_bitwidth
        config = self.path / 'mixed.json'
        config.write_text(json.dumps({'layer_name_config': {'fc': {'output_bitwidth': 16}}}))
        console = io.StringIO()
        with contextlib.redirect_stdout(console), runtime.execution(self.path / 'onnx') as run:
            sim, _ = self.fixture.sim()
            report = apply_onnx_mixed_precision_bitwidth(sim, str(config), verbose=False)
        self.assertNotIn('quantization_config_match', console.getvalue())
        self.assertEqual(sim.qc_quantize_op_dict['y'].bitwidth, 16)
        self.assertEqual(report['name_matched'], 1)
        self.assert_config_match(run.root, 'fc', 16)
        self.assert_config_snapshots(run.root, {'quantsim': self.fixture.config,
                                                'config_file': config})

    def config_sim(self, backend, **kwargs):
        from aimet_onnx.quantsim import QuantizationSimModel as OnnxQuantizationSimModel
        from aimet_onnx.rx_ptq.pipeline import create_onnx_ptq_sim

        if backend == 'torch':
            model = prepare_model(nn.Sequential(nn.Linear(4, 2)).eval())
            return QuantizationSimModel(model, torch.ones(1, 4), quant_scheme='tf',
                                        default_output_bw=16, **kwargs)
        if backend == 'onnx':
            return OnnxQuantizationSimModel(fixtures.make_graph(), dummy_input=self.fixture.feed,
                                            activation_type='int16', quant_scheme='tf', **kwargs)
        return create_onnx_ptq_sim(fixtures.make_graph(), self.fixture.feed, activation_type='int16',
                                   quant_scheme='tf', **kwargs)

    def test_four_public_calls_own_progress_and_output_paths(self):
        from aimet_torch import rx_quant as tq
        from aimet_onnx import rx_quant as oq

        x = torch.ones(1, 4)
        # Interleave two implicit sessions without wrapping them in execution().
        sims = {
            tq: tq.QuantizationSimModel(nn.Sequential(nn.Linear(4, 2)).eval(), x, base_config_file=self.empty_base),
            oq: oq.QuantizationSimModel(fixtures.make_graph(), self.fixture.feed, base_config_file=self.empty_base),
        }
        for api, sim in sims.items():
            with self.subTest(api=api.__name__):
                api.apply_node_override_config(sim, {"layer_name_config": {}}, verbose=False)
                batches = (x.repeat(n, 1) for n in (2, 3)) if api is tq else iter([self.fixture.feed] * 2)
                result = api.compute_encodings(sim, batches)
                artifacts = api.export_onnx_json(sim, self.path / api.__name__, "model")
                root = artifacts["onnx"].parent.parent
                record = self.read_run(root)
                steps = record["steps"]
                self.assertEqual([item["name"] for item in steps],
                                 ["create_sim", "node_overrides", "calibration", "power_of_2",
                                  "bias_alignment", "export"])
                self.assertTrue(all(item["status"] == "completed" and item["elapsed_s"] >= 0
                                    for item in steps))
                expected = {"batches": 2, "samples": 5 if api is tq else 2}
                self.assertEqual(result["calibration"], expected)
                self.assertEqual(steps[2]["counts"], expected)
                report = json.loads((root / "quantization_report.json").read_text())
                self.assertEqual(report["events"][0]["calibration"], expected)
                text = (root / "run.log").read_text()
                self.assertEqual(text.count("耗时汇总"), 1)
                for key in ("onnx", "encodings"):
                    self.assertEqual(root / steps[-1]["artifacts"][key], artifacts[key])
                    self.assertIn(str(artifacts[key]), text)

    def test_ambiguous_batch_size_and_calibration_failure(self):
        from aimet_common.rx_workflow import _batch_size
        from aimet_torch import rx_quant as tq

        self.assertEqual(_batch_size((torch.ones(3, 4), torch.ones(3, 1))), 3)
        self.assertIsNone(_batch_size({"x": np.ones((2, 4)), "state": np.ones((3, 4))}))
        self.assertIsNone(_batch_size(torch.ones(4)))
        x = torch.ones(1, 4)
        with self.assertRaisesRegex(RuntimeError, "input failed"), runtime.execution(self.path / "failure") as run:
            sim = tq.QuantizationSimModel(nn.Sequential(nn.Linear(4, 2)).eval(), x, base_config_file=self.empty_base)

            def samples():
                yield x
                raise RuntimeError("input failed")

            tq.compute_encodings(sim, samples())

        failed = self.read_run(run.root)["steps"][-1]
        self.assertEqual((failed["name"], failed["status"]), ("calibration", "failed"))
        self.assertEqual(failed["counts"], {"samples": 1, "batches": 1})

    @staticmethod
    def read_run(root):
        return json.loads((root / "run.json").read_text())

    def test_config_summary_before_first_sample(self):
        from aimet_torch import rx_quant as tq
        from aimet_onnx import rx_quant as oq

        for backend, api in (("torch", tq), ("onnx", oq)):
            with self.subTest(backend=backend):
                console = io.StringIO()
                base = self.path / "base.json"
                nodes = self.path / "nodes.json"
                base.write_text(json.dumps({"defaults": {"calibration": {"method": "min_max"},
                                                         "activations": {"input_bitwidth": 16}},
                                            "op_group": {"TE": {"is_quantized": True},
                                                         "VE": {"is_quantized": False}},
                                            "op_type": {"Add": {"output_bitwidth": 10},
                                                        "Gemm": {"input_bitwidth": 8}}}))
                nodes.write_text(json.dumps({"layer_name_config": {
                    "*": {"output_bitwidth": 8}, "absent": {"output_bitwidth": 16},
                    "missing*": {"weight_bitwidth": 8}}}))
                sample = torch.ones(1, 4) if api is tq else self.fixture.feed
                model = nn.Sequential(nn.Linear(4, 2)).eval() if api is tq else fixtures.make_graph()
                with contextlib.redirect_stdout(console), runtime.execution(self.path / backend) as run:
                    sim = api.QuantizationSimModel(model, sample, base_config_file=base)
                    api.apply_node_override_config(sim, nodes, verbose=False)

                    def samples():
                        output = console.getvalue()
                        self.assertIn("配置检查", output)
                        self.assertIn(f"JSON1: {base}", output)
                        self.assertIn(f"JSON2: {nodes}", output)
                        self.assertIn("激活输入 16 位 | 激活输出 8 位 | 权重 8 位", output)
                        self.assertIn("TE 开启 | VE 关闭", output)
                        self.assertIn("校准 min_max | Po2 关闭 | bias 对齐 关闭", output)
                        yield sample

                    api.compute_encodings(sim, samples(), enable_po2=False, align_bias_scale=False)
                summary = json.loads((run.root / "run.json").read_text())["config_check"]
                self.assertEqual(summary["op_type"], {"total": 2, "matched": 1})
                self.assertEqual(summary["layer_name_config"], {"total": 3, "matched": 1})
                self.assertEqual(summary["unmatched_types"], ["Add"])
                self.assertEqual(summary["unmatched_rules"], ["absent", "missing*"])
                self.assertEqual(summary["errors"], 0)
                self.assertEqual(console.getvalue().count("配置检查"), 1)
                for log in ("run.log", "debug.log"):
                    text = (run.root / log).read_text()
                    self.assertIn(str(base) + ".op_type.Add", text)
                    self.assertIn(str(nodes) + ".layer_name_config.absent", text)
                    self.assertIn("missing*", text)
                log = (run.root / "run.log").read_text()
                self.assertIn("配置检查", log)
                self.assertEqual(log.count("整网策略 |"), 1)
                self.assertIn(f"JSON2: {nodes}", log)
                self.assertIn("config_check ", (run.root / "debug.log").read_text())

    def test_constructor_snapshots_base_and_node_overrides(self):
        from aimet_torch import rx_quant as tq
        from aimet_onnx import rx_quant as oq

        nodes = self.path / "nodes.json"
        nodes.write_text(json.dumps({"layer_name_config": {"*": {"output_bitwidth": 16}}}))
        for api in (tq, oq):
            with self.subTest(api=api.__name__):
                sample = torch.ones(1, 4) if api is tq else self.fixture.feed
                model = nn.Sequential(nn.Linear(4, 2)).eval() if api is tq else fixtures.make_graph()
                with runtime.execution(self.path / api.__name__) as run:
                    sim = api.QuantizationSimModel(model, sample, base_config_file=self.fixture.config,
                                                  node_override_config_file=nodes)
                output = sim.model[0].output_quantizers[0] if api is tq else sim.qc_quantize_op_dict["y"]
                self.assertEqual(output.bitwidth, 16)
                self.assert_config_snapshots(run.root, {"quantsim": self.fixture.config, "config_file": nodes})

    def test_calibration_summary_with_empty_base_and_no_node_overrides(self):
        from aimet_torch import rx_quant as tq
        from aimet_onnx import rx_quant as oq

        for api in (tq, oq):
            with self.subTest(api=api.__name__):
                sample = torch.ones(1, 4) if api is tq else self.fixture.feed
                model = nn.Sequential(nn.Linear(4, 2)).eval() if api is tq else fixtures.make_graph()
                options = {"default_output_bw": 16} if api is tq else {"activation_type": "int16"}
                console = io.StringIO()
                with contextlib.redirect_stdout(console), runtime.execution(self.path / api.__name__):
                    sim = api.QuantizationSimModel(model, sample, base_config_file=self.empty_base, **options)
                    api.compute_encodings(sim, [sample])
                output = console.getvalue()
                self.assertIn(f"JSON1: {self.empty_base}", output)
                self.assertIn("JSON2: 未使用", output)
                self.assertIn("激活输入 16 位 | 激活输出 16 位 | 权重 8 位", output)
                self.assertIn("TE 继承 | VE 继承", output)
                self.assertIn("校准 percentile (99.99%) | Po2 开启 (cover_range) | bias 对齐 开启 (32 位)", output)

    def test_unknown_fields_and_operators_are_fatal_and_visible(self):
        from aimet_torch import rx_quant as tq
        from aimet_onnx import rx_quant as oq

        for backend, api in (("torch", tq), ("onnx", oq)):
            for field, hint in (("Ad1d", "Add"), ("output_bitwdith", "output_bitwidth"),
                                ("weight_bitwdith", "weight_bitwidth")):
                with self.subTest(backend=backend, field=field):
                    model = nn.Sequential(nn.Linear(4, 2)).eval() if api is tq else fixtures.make_graph()
                    sample = torch.ones(1, 4) if api is tq else self.fixture.feed
                    path = self.path / (field + ".json")
                    config = {"op_type": {field: {"output_bitwidth": 8}}}
                    if field.startswith("output"):
                        config = {"defaults": {"activations": {field: 8}}}
                    if field.startswith("weight"):
                        config = {"layer_name_config": {"missing": {field: 8}}}
                    path.write_text(json.dumps(config))
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors), self.assertRaises(ValueError), \
                            runtime.execution(self.path / backend) as run:
                        if "layer_name_config" in config:
                            sim = api.QuantizationSimModel(model, sample, base_config_file=self.empty_base)
                            api.apply_node_override_config(sim, path, verbose=False)
                        else:
                            api.QuantizationSimModel(model, sample, base_config_file=path)
                    for text in (errors.getvalue(), (run.root / "run.log").read_text(),
                                 (run.root / "debug.log").read_text()):
                        self.assertIn(str(path), text)
                        self.assertIn(field, text)
                        self.assertIn(hint, text)
                        self.assertIn("未知", text)
                    record = json.loads((run.root / "run.json").read_text())
                    self.assertEqual(record["status"], "failed")
                    self.assertEqual(record["config_check"]["errors"], 1)

    def test_quantsim_snapshots_path_and_native_defaults_once(self):
        for backend in ('torch', 'onnx', 'onnx_ptq'):
            for label, kwargs in (('path', {'config_file': self.fixture.config}),
                                  ('omitted', {}), ('none', {'config_file': None})):
                with self.subTest(backend=backend, mode=label):
                    if backend == 'onnx_ptq' and label != 'path':
                        with self.assertRaisesRegex(TypeError, 'base_config_file'):
                            self.config_sim(backend, **kwargs)
                        continue
                    with runtime.execution(self.path / f'{backend}-{label}') as run:
                        sim = self.config_sim(backend, **kwargs)
                    if backend == 'torch':
                        layer = sim.model.get_submodule('0')
                        self.assertEqual(layer.output_quantizers[0].bitwidth, 16)
                        self.assertEqual(layer.param_quantizers['weight'].bitwidth, 8)
                        self.assertEqual(tuple(layer.param_quantizers['weight'].shape), (2, 1))
                        self.assertIsNotNone(layer.param_quantizers['bias'])
                    else:
                        grids = sim.qc_quantize_op_dict
                        self.assertEqual(grids['y'].bitwidth, 16)
                        self.assertEqual(grids['w'].bitwidth, 8)
                        self.assertTrue(grids['w'].quant_info.usePerChannelMode)
                        self.assertTrue(grids['b'].enabled)
                    if label != 'path':
                        snapshot = run.root / 'config' / 'quantsim.json'
                        document = json.loads(snapshot.read_text())
                        self.assertEqual(document['graph_config']['params']['bias']['is_quantized'], 'True')
                        expected = ({'default_output_bw': 16, 'default_param_bw': 8, 'default_data_type': 'int'}
                                    if backend == 'torch' else {'activation_type': 'int16', 'param_type': 'int8'})
                        self.assertEqual(document['constructor'], expected)
                        self.assertEqual(set(run.record['config']), {'quantsim'})
                        self.assertIsNone(run.record['config']['quantsim']['source'])
                        self.assertEqual(run.record['config']['quantsim']['sha256'], runtime._sha256(snapshot))
                    else:
                        self.assert_config_snapshots(run.root, {'quantsim': self.fixture.config})

    def test_public_config_file_rejects_invalid_paths_and_dicts(self):
        for backend in ('torch', 'onnx', 'onnx_ptq'):
            for config, error in (('default', FileNotFoundError), ('htp_v81', FileNotFoundError),
                                  ('', FileNotFoundError), (self.path / 'missing.json', FileNotFoundError),
                                  ({}, TypeError)):
                with self.subTest(backend=backend, config=config), self.assertRaisesRegex(error, 'config_file'):
                    self.config_sim(backend, config_file=config)

    def test_torch_details_do_not_change_return_values_or_quantizer_settings(self):
        config = self.path / 'torch-mixed.json'
        config.write_text(json.dumps({'layer_name_config': {'0': {'weight_bitwidth': 16, 'output_bitwidth': 16}}}))
        observed = []
        for verbose in (False, True):
            console = io.StringIO()
            with contextlib.redirect_stdout(console), runtime.execution(self.path / 'torch') as run:
                sim = self.torch_sim()
                report = apply_mixed_precision_bitwidth(sim.model, str(config), verbose=verbose)
            layer = sim.model.get_submodule('0')
            observed.append((report, layer.param_quantizers['weight'].bitwidth,
                             layer.output_quantizers[0].bitwidth))
            self.assert_config_match(run.root, '0', 16)
            self.assert_config_snapshots(run.root, {'quantsim': self.fixture.config,
                                                    'config_file': config})
            self.assertEqual('quantization_config_match' in console.getvalue(), verbose)
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[0][1:], (16, 16))

    def test_po2_file_comparison_preserves_quiet_return_contract_and_model_output(self):
        outputs = []
        for verbose in (False, True):
            console = io.StringIO()
            with contextlib.redirect_stdout(console), runtime.execution(self.path / 'po2') as run:
                sim = self.torch_sim()
                report = apply_power_of_2_workflow(sim.model, verbose=verbose)
                outputs.append(sim.model(torch.ones(1, 4)).detach())
            if not verbose:
                self.assertEqual(report['issues'], [])
                self.assertNotIn('Power-of-2 转换前后对比', console.getvalue())
            self.assertIn('Power-of-2 转换前后对比', (run.root / 'debug.log').read_text())
            self.assertNotIn('Channel ', (run.root / 'run.log').read_text())
        torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)

    def test_operator_configuration_is_logged_without_console_details(self):
        from quant_gru import QuantGRU
        from quant_lstm import QuantLSTM
        config = REPO_ROOT / 'examples/config/base_config.json'
        for kind in (QuantGRU, QuantLSTM):
            console = io.StringIO()
            with contextlib.redirect_stdout(console), runtime.execution(self.path / kind.__name__) as run:
                operator = kind(4, 2, batch_first=True)
                operator.load_bitwidth_config(str(config), verbose=False)
            text = (run.root / 'debug.log').read_text()
            expected = 'GRU 量化配置' if kind is QuantGRU else '[QuantLSTM]'
            self.assertIn(expected, text)
            self.assertNotIn('configuration loaded', console.getvalue())
            self.assertNotIn('GRU 量化配置', console.getvalue())
            self.assert_config_snapshots(run.root, {'config_file': config})

    def test_complete_onnx_workflow_returns_grouped_outputs_and_format_versions(self):
        from aimet_onnx.rx_ptq.pipeline import run_onnx_ptq
        import onnx
        source = self.path / 'model.onnx'
        onnx.save(fixtures.make_graph(), source)
        calibration = self.path / 'calib'
        calibration.mkdir()
        np.save(calibration / 'sample.npy', self.fixture.feed['x'])
        mixed_config = self.path / 'workflow-mixed.json'
        mixed_config.write_text(json.dumps({'layer_name_config': {'fc': {'output_bitwidth': 16}}}))
        root = self.path / 'workflow'
        result = run_onnx_ptq(model_path=source, calibration_dir=calibration,
                              output_dir=root, filename_prefix='model',
                              config_file=str(self.fixture.config),
                              bitwidth_config_file=str(mixed_config), quant_scheme='tf')
        directory = result['onnx'].parent.parent
        self.assertEqual(set(root.iterdir()), {directory})
        self.assertTrue(all(path.parent == directory / 'exports' for path in result.values()))
        record = json.loads((directory / 'run.json').read_text())
        encoding = json.loads(result['encodings'].read_text())
        self.assertEqual(result['encodings'].name, 'model.json')
        self.assertEqual(record['outputs']['exports/model.json']['schema_version'], encoding['schema_version'])
        self.assertEqual(record['outputs']['exports/model.json']['sha256'], runtime._sha256(result['encodings']))
        for suffix in ('.encodings', '.aimet.encodings'):
            raw = result['encodings'].with_suffix(suffix)
            self.assertFalse(raw.exists())
            self.assertNotIn('exports/' + raw.name, record['outputs'])
        self.assertEqual(record['inputs']['model_path']['sha256'], runtime._sha256(source))
        self.assertEqual(record['status'], 'success')
        self.assertFalse((directory / '_work').exists())
        self.assert_config_snapshots(directory, {'quantsim': self.fixture.config,
                                                 'config_file': mixed_config})

    def test_fixed_onnx_workflow_repeats_without_removing_prepared_inputs(self):
        from aimet_onnx.rx_ptq.pipeline import run_onnx_ptq, write_onnx_ptq_metadata
        import onnx
        runtime.configure_output(timestamp_output=False)
        root = self.path / 'fixed-workflow'
        source = root / 'models/source.onnx'
        source.parent.mkdir(parents=True)
        onnx.save(fixtures.make_graph(), source)
        calibration = root / 'datasets/calib'
        calibration.mkdir(parents=True)
        sample = calibration / 'sample.npy'
        np.save(sample, self.fixture.feed['x'])
        source_hash, sample_hash = runtime._sha256(source), runtime._sha256(sample)
        ids = []
        for _ in range(2):
            result = run_onnx_ptq(model_path=source, calibration_dir=calibration,
                                  output_dir=root, filename_prefix='model',
                                  config_file=str(self.fixture.config), bitwidth_config_file='', quant_scheme='tf')
            self.assertTrue(all(path.parent == root / 'exports' for path in result.values()))
            record = json.loads((root / 'run.json').read_text())
            self.assertFalse(record['output_config']['timestamp_output'])
            self.assertEqual(record['status'], 'success')
            ids.append(record['execution_id'])
            self.assertFalse((root / record['execution_id']).exists())
            self.assertFalse((root / '_work').exists())
        self.assertNotEqual(ids[0], ids[1])
        self.assertEqual(runtime._sha256(source), source_hash)
        self.assertEqual(runtime._sha256(sample), sample_hash)
        self.assertIn('Po2 method=', (root / 'run.log').read_text())
        metadata = write_onnx_ptq_metadata(root, 'model', {'after_export': True})
        self.assertEqual(metadata, root / 'exports/model.meta.json')
        record = json.loads((root / 'run.json').read_text())
        self.assertEqual(record['outputs']['exports/model.meta.json']['sha256'], runtime._sha256(metadata))

    def test_fixed_torch_export_uses_the_same_root_for_logs_and_models(self):
        from aimet_torch.rx_export import export_onnx_json
        import onnx
        runtime.configure_output(timestamp_output=False)
        root = self.path / 'fixed-torch'
        sim = self.torch_sim()
        stage = runtime.get_run(sim).root
        with patch('aimet_torch._base.quantsim.save_json_yaml',
                   side_effect=AssertionError('RX export attempted to write historical encodings')):
            onnx_path, encodings_path = export_onnx_json(
                sim, str(root), 'model', dummy_input_shape=(1, 4))
        self.assertEqual(Path(onnx_path), root / 'exports/model.onnx')
        self.assertEqual(Path(encodings_path), root / 'exports/model.json')
        onnx.checker.check_model(onnx.load(onnx_path))
        record = json.loads((root / 'run.json').read_text())
        self.assertEqual(record['status'], 'success')
        self.assertFalse(record['output_config']['timestamp_output'])
        document = json.loads(Path(encodings_path).read_text())
        self.assertEqual(record['outputs']['exports/model.json']['schema_version'],
                         document['schema_version'])
        self.assertEqual(record['outputs']['exports/model.json']['sha256'],
                         runtime._sha256(Path(encodings_path)))
        self.assertEqual({file.name for file in (root / 'exports').iterdir()},
                         {'model.onnx', 'model.json'})
        self.assertNotIn('exports/model.encodings', record['outputs'])
        self.assertIn('model.json', (root / 'run.log').read_text())
        self.assertFalse(stage.exists())

    def test_standalone_gru_still_loads_without_aimet_logging(self):
        original = builtins.__import__

        def without_aimet(name, *args, **kwargs):
            if name.startswith('aimet_common'):
                raise ModuleNotFoundError(name='aimet_common')
            return original(name, *args, **kwargs)

        root = REPO_ROOT
        with patch('builtins.__import__', side_effect=without_aimet):
            module = runpy.run_path(str(root / 'operators/quant-gru/pytorch/quant_gru.py'))
        operator = module['QuantGRU'](4, 2, batch_first=True)
        console = io.StringIO()
        with contextlib.redirect_stdout(console):
            operator.load_bitwidth_config(str(root / 'examples/config/base_config.json'), verbose=False)
        self.assertEqual(console.getvalue(), '')
        self.assertTrue(operator.use_quantization)

    def test_standalone_lstm_integration_does_not_require_aimet(self):
        original = builtins.__import__

        def without_aimet(name, *args, **kwargs):
            if name.startswith('aimet_common'):
                raise ModuleNotFoundError(name='aimet_common')
            return original(name, *args, **kwargs)

        root = REPO_ROOT
        with patch('builtins.__import__', side_effect=without_aimet):
            module = runpy.run_path(str(root / 'operators/quant-lstm/pytorch/lstm_aimet.py'))

        class Operator(module['LSTMAimetIntegration']):
            use_quantization = False

        operator = Operator()
        console = io.StringIO()
        with patch('builtins.__import__', side_effect=without_aimet), contextlib.redirect_stdout(console):
            with self.assertWarns(FutureWarning):
                operator.load_bitwidth_config({'LSTM_config': {'use_quantization': True}}, verbose=False)
            self.assertTrue(operator.use_quantization)
            operator.load_bitwidth_config(
                {'LSTM_config': {'quantization_config': {'use_quantization': False}}}, verbose=False
            )
        self.assertEqual(console.getvalue(), '')
        self.assertFalse(operator.use_quantization)


if __name__ == '__main__':
    unittest.main()
