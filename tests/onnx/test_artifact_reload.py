"""ONNX export and strict restored-output validation."""

import gc
import json
from pathlib import Path
import unittest
import numpy as np
import onnx
from onnx import numpy_helper
from aimet_onnx.rx_ptq import load_onnx_ptq_artifacts, pipeline
from aimet_onnx.rx_ptq.po2 import apply_power_of_2_workflow
from aimet_onnx.rx_ptq.input_quantization import input_quantizer

from tests.support import onnx as fixtures
from tests.support.onnx import make_graph


class OnnxArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OnnxFixture(self)
        self.path = self.fixture.path
        self.config = self.fixture.config
        self.feed = self.fixture.feed

    def test_required_weight_cannot_be_disabled_after_po2(self):
        sim, model = self.fixture.sim(bias=False)
        self.fixture.calibrate(sim, bias=False)
        apply_power_of_2_workflow(sim, align_bias_scale=False, verbose=False)
        sim.qc_quantize_op_dict['w'].enabled = False
        with self.assertRaisesRegex(RuntimeError, 'Required quantizers.*w'):
            pipeline.export_onnx_json(sim, model, self.path / 'disabled', 'model')

    def test_artifacts_restore_quantized_outputs_and_compiler_grids(self):
        for matmul_add, mixed in [(False, False), (True, False), (False, True)]:
            with self.subTest(matmul_add=matmul_add, mixed=mixed):
                artifacts, expected = self.fixture.artifacts(matmul_add=matmul_add, mixed=mixed)
                report = self.fixture.verify(artifacts, expected)
                self.assertTrue(all(item['max_abs'] == 0 for item in report))

    def test_load_returns_ready_sim_with_owned_temporary_files(self):
        artifacts, expected = self.fixture.artifacts(mixed=True)
        restored = load_onnx_ptq_artifacts(artifacts, self.feed,
            config_file=str(self.config), quant_scheme='tf')
        gc.collect()
        self.assertTrue(Path(restored.session.model_dir).is_dir())
        actual = pipeline.run_onnx_feed(restored, self.feed)
        for left, right in zip(actual, expected):
            np.testing.assert_array_equal(left, right)

    def test_load_uses_requested_work_directory(self):
        artifacts, expected = self.fixture.artifacts()
        directory = self.path / 'reload-work'
        restored = load_onnx_ptq_artifacts(artifacts, self.feed,
            config_file=str(self.config), quant_scheme='tf', work_dir=directory)
        self.assertTrue((directory / 'model.onnx').is_file())
        np.testing.assert_array_equal(pipeline.run_onnx_feed(restored, self.feed)[0], expected[0])

    def test_matmul_input_precision_survives_export_and_reload(self):
        fixture = fixtures.OnnxGraphFixture(self)
        for normalized_linear in (False, True):
            with self.subTest(normalized_linear=normalized_linear):
                nodes = [
                    onnx.helper.make_node('Relu', ['x'], ['before'], name='producer'),
                    onnx.helper.make_node('MatMul', ['before', 'w'],
                        ['product' if normalized_linear else 'y'], name='matmul'),
                ]
                constants = {'w': np.array([[.02, -.01], [-.03, .02],
                                           [.01, -.02], [-.01, .03]], dtype=np.float32)}
                if normalized_linear:
                    constants['b'] = np.array([.01, -.02], dtype=np.float32)
                    nodes.append(onnx.helper.make_node('Add', ['product', 'b'], ['y'], name='add'))
                sim, model, feed = fixture.model(nodes, {'x': [1, 4]}, {'y': [1, 2]}, constants)
                fixture.apply_config(sim, {
                    'default_bitwidth': {'weight': 16, 'output': 16},
                    'layer_name_config': {
                        'producer': {'output_bitwidth': 16},
                        'matmul': {'input_bitwidth': [8, 8], 'output_bitwidth': 16},
                    },
                })
                sim.compute_encodings([feed, {'x': feed['x'] * 1.5}])
                apply_power_of_2_workflow(sim, align_bias_scale=normalized_linear, verbose=False)
                op = sim.connected_graph.get_all_ops()['matmul']
                self.assertEqual(input_quantizer(sim, op, 0).bitwidth, 8)
                expected = sim.session.run(None, feed)
                artifacts = pipeline.export_onnx_json(sim, model,
                    fixture.path / f'export-{normalized_linear}', 'model')
                payload = json.loads(artifacts['encodings'].read_text())
                activations = payload['activation_encodings']
                self.assertEqual(activations['producer']['output']['0']['bitwidth'], 16)
                self.assertEqual(activations['matmul']['input']['0']['bitwidth'], 8)
                self.assertEqual(payload['param_encodings']['w']['bitwidth'], 8)
                report = pipeline.verify_onnx_ptq_artifacts(artifacts, feed, expected,
                    config_file=str(fixture.config), quant_scheme='tf')
                self.assertTrue(all(item['max_abs'] == 0 for item in report))

    def test_pipeline_records_actual_quantized_reload_validation(self):
        model_path = self.path / 'input.onnx'
        onnx.save(make_graph(), model_path)
        calibration_dir = self.path / 'calib'
        calibration_dir.mkdir()
        np.save(calibration_dir / 'sample0.npy', self.feed['x'])
        np.save(calibration_dir / 'sample1.npy', self.feed['x'] + 1.0)
        for enable_po2 in (False, True):
            with self.subTest(enable_po2=enable_po2):
                stages = {}
                result = pipeline.run_onnx_ptq(model_path=model_path, calibration_dir=calibration_dir,
                    output_dir=self.path / f'pipeline-{enable_po2}', filename_prefix='model',
                    config_file=str(self.config), bitwidth_config_file='', quant_scheme='tf',
                    enable_po2=enable_po2, on_evaluation=lambda stage, batches: stages.update({stage: batches}))
                self.assertEqual(list(stages), ['fp32', 'ptq', 'po2'] if enable_po2 else ['fp32', 'ptq'])
                for batches in stages.values():
                    self.assertEqual(len(batches), 2)
                    self.assertEqual(len(batches[0]), 1)
                    self.assertEqual(batches[0][0].shape, (1, 2))
                metadata = json.loads(result['metadata'].read_text())
                comparison = pipeline.compare_output_batches(stages['fp32'], stages['ptq'])
                self.assertEqual(metadata['evaluation']['ptq']['comparison'], comparison)
                self.assertTrue(all(item['max_abs'] == 0 for item in
                    metadata['restored_quantized_vs_pre_export']))
                self.assertIn('b', metadata['coverage']['enabled_quantizer_names'])
                self.assertEqual(metadata['bias_align']['modified'], 1)
                self.assertEqual('po2' in metadata['evaluation'], enable_po2)
                self.assertEqual('all_power_of_2' in metadata, enable_po2)
                if enable_po2:
                    self.assertEqual(metadata['po2_bias_align']['modified'], 1)
                    self.assertTrue(metadata['all_power_of_2'])
                payload = json.loads(result['encodings'].read_text())
                bias, weight = (payload['param_encodings'][name] for name in ('b', 'w'))
                self.assertEqual(bias['bitwidth'], 32)
                sx = payload['activation_encodings']['fc']['input']['0']['scale']
                np.testing.assert_array_equal(bias['scale'], np.asarray(weight['scale']) * sx)
                restored = load_onnx_ptq_artifacts(result, self.feed,
                    config_file=str(self.config), quant_scheme='tf')
                final_stage = 'po2' if enable_po2 else 'ptq'
                np.testing.assert_array_equal(pipeline.run_onnx_feed(restored, self.feed)[0],
                                              stages[final_stage][0][0])

    def test_pipeline_calibrates_bias_without_requiring_accumulator_alignment(self):
        model = make_graph()
        model.graph.initializer[-1].CopyFrom(numpy_helper.from_array(
            np.array([0., .125], dtype=np.float32), 'b'))
        model_path = self.path / 'independent-bias.onnx'
        onnx.save(model, model_path)
        calibration_dir = self.path / 'independent-bias-feeds'
        calibration_dir.mkdir()
        np.save(calibration_dir / 'sample.npy', self.feed['x'])
        nodes = {'layer_name_config': {'fc': {
            'is_input_quantized': False, 'params': {'weight': {'is_quantized': False}},
        }}}
        for scheme in ('tf', 'percentile'):
            with self.subTest(scheme=scheme):
                result = pipeline.run_onnx_ptq(model_path=model_path, calibration_dir=calibration_dir,
                    output_dir=self.path / scheme, filename_prefix='model',
                    config_file=str(self.config), node_override_config_file=nodes,
                    quant_scheme=scheme, align_bias_scale=False, enable_po2=False)
                params = json.loads(result['encodings'].read_text())['param_encodings']
                self.assertEqual(set(params), {'b'})
                self.assertEqual(params['b']['bitwidth'], 8)
                scales = np.asarray(params['b']['scale'])
                self.assertTrue(np.isfinite(scales).all() and (scales > 0).all())
                metadata = json.loads(result['metadata'].read_text())
                self.assertFalse(metadata['align_bias_scale'])
                self.assertIsNone(metadata['bias_align'])
                self.assertTrue(all(item['max_abs'] == 0 for item in
                    metadata['restored_quantized_vs_pre_export']))

    def test_pipeline_preserves_explicitly_disabled_bias_with_or_without_po2(self):
        config = json.loads(self.config.read_text())
        config['defaults']['params']['bias']['is_quantized'] = 'False'
        self.config.write_text(json.dumps(config))
        model_path = self.path / 'disabled-bias.onnx'
        onnx.save(make_graph(), model_path)
        calibration_dir = self.path / 'disabled-calib'
        calibration_dir.mkdir()
        np.save(calibration_dir / 'sample.npy', self.feed['x'])
        for enable_po2 in (False, True):
            with self.subTest(enable_po2=enable_po2):
                result = pipeline.run_onnx_ptq(model_path=model_path, calibration_dir=calibration_dir,
                    output_dir=self.path / f'disabled-bias-{enable_po2}', filename_prefix='model',
                    config_file=str(self.config), bitwidth_config_file='', quant_scheme='tf',
                    enable_po2=enable_po2)
                payload = json.loads(result['encodings'].read_text())
                self.assertNotIn('b', payload['param_encodings'])
                metadata = json.loads(result['metadata'].read_text())
                self.assertEqual(metadata['bias_align']['modified'], 0)
                self.assertNotIn('b', metadata['coverage']['enabled_quantizer_names'])
                self.assertTrue(all(item['max_abs'] == 0 for item in
                    metadata['restored_quantized_vs_pre_export']))

    def test_missing_compiler_output_grid_is_rejected(self):
        artifacts, expected = self.fixture.artifacts()
        path = artifacts['encodings']
        payload = json.loads(path.read_text())
        del payload['activation_encodings']['fc']['output']
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(RuntimeError, 'compiler encodings?'):
            self.fixture.verify(artifacts, expected)

    def test_reload_recovers_effective_calibration_settings(self):
        config = json.loads(self.config.read_text())
        config['calibration'] = {'scheme': 'percentile', 'percentile_value': 93}
        self.config.write_text(json.dumps(config))
        source = make_graph()
        original = pipeline.create_onnx_ptq_sim(
            source, self.feed, base_config_file=self.config, percentile_value=96,
        )
        self.assertEqual(original._percentile_value, 96)
        original.compute_encodings([self.feed])
        artifacts = pipeline.export_onnx_json(original, source, self.path / 'calibration', 'model')
        restored = load_onnx_ptq_artifacts(artifacts, self.feed)
        self.assertEqual(restored._rx_calibration_scheme, 'percentile')
        self.assertEqual(restored._percentile_value, 96)
        np.testing.assert_array_equal(
            restored.session.run(None, self.feed)[0],
            original.session.run(None, self.feed)[0],
        )

    def _shape_artifacts(self):
        fixture = fixtures.OnnxGraphFixture(self)
        nodes = [
            onnx.helper.make_node('Relu', ['x'], ['activated'], name='relu'),
            onnx.helper.make_node('Flatten', ['activated'], ['flattened'], name='flatten'),
            onnx.helper.make_node('Sigmoid', ['flattened'], ['y'], name='sigmoid'),
        ]
        sim, model, feed = fixture.model(nodes, {'x': [1, 2, 2]}, {'y': [1, 4]})
        sim.compute_encodings([feed, {'x': feed['x'] * 1.5}])
        artifacts = pipeline.export_onnx_json(sim, model, fixture.path / 'export', 'model')
        self.assertIn('flattened', artifacts['coverage']['propagated_tensors'])
        return artifacts, feed, pipeline.run_onnx_feed(sim, feed)[0]

    def test_pair_loads_with_omitted_shape_records(self):
        for keep_metadata in (False, True):
            with self.subTest(keep_metadata=keep_metadata):
                artifacts, feed, expected = self._shape_artifacts()
                if not keep_metadata:
                    graph = onnx.load(artifacts['onnx'])
                    del graph.metadata_props[:]
                    onnx.save(graph, artifacts['onnx'])
                path = artifacts['encodings']
                payload = json.loads(path.read_text())
                if keep_metadata:
                    del payload['activation_encodings']['flatten']['output']
                else:
                    del payload['activation_encodings']['flatten']
                path.write_text(json.dumps(payload))

                restored = load_onnx_ptq_artifacts(artifacts, feed)

                quantizer = restored.qc_quantize_op_dict.get('flattened')
                self.assertFalse(quantizer is not None and quantizer.enabled)
                np.testing.assert_array_equal(pipeline.run_onnx_feed(restored, feed)[0], expected)

    def test_explicit_shape_record_with_conflicting_grid_is_rejected(self):
        artifacts, feed, _ = self._shape_artifacts()
        path = artifacts['encodings']
        payload = json.loads(path.read_text())
        activations = payload['activation_encodings']
        different_grid = activations['sigmoid']['output']['0']
        self.assertNotEqual(activations['flatten']['output']['0'], different_grid)
        activations['flatten']['output']['0'] = different_grid
        path.write_text(json.dumps(payload))

        with self.assertRaisesRegex(RuntimeError, 'Restored quantizers do not match'):
            load_onnx_ptq_artifacts(artifacts, feed)

    def test_inconsistent_compiler_scale_is_rejected(self):
        artifacts, expected = self.fixture.artifacts()
        path = artifacts['encodings']
        payload = json.loads(path.read_text())
        payload['param_encodings']['w']['scale'][0] *= 2
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(RuntimeError, 'compiler encodings'):
            self.fixture.verify(artifacts, expected)

    def test_model_and_compiler_json_are_sufficient_for_reload(self):
        artifacts, expected = self.fixture.artifacts()
        directory = self.path / 'deployment'
        directory.mkdir()
        pair = {key: directory / artifacts[key].name for key in ('onnx', 'encodings')}
        for key, path in pair.items():
            path.write_bytes(artifacts[key].read_bytes())
        self.assertEqual(sorted(path.suffix for path in directory.iterdir()), ['.json', '.onnx'])
        restored = load_onnx_ptq_artifacts(pair, self.feed)
        for before, after in zip(expected, pipeline.run_onnx_feed(restored, self.feed)):
            np.testing.assert_array_equal(before, after)

        model = onnx.load(pair['onnx'])
        del model.metadata_props[:]
        onnx.save(model, pair['onnx'])
        legacy = load_onnx_ptq_artifacts(pair, self.feed)
        for before, after in zip(expected, pipeline.run_onnx_feed(legacy, self.feed)):
            np.testing.assert_array_equal(before, after)

    def test_missing_compiler_weight_is_rejected(self):
        artifacts, expected = self.fixture.artifacts()
        path = artifacts['encodings']
        payload = json.loads(path.read_text())
        del payload['param_encodings']['w']
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(RuntimeError, 'compiler encodings'):
            self.fixture.verify(artifacts, expected)

    def test_changed_quantized_output_is_rejected(self):
        artifacts, expected = self.fixture.artifacts()
        with self.assertRaisesRegex(RuntimeError, 'quantized output'):
            self.fixture.verify(artifacts, [value + 1 for value in expected])

    def test_nonfinite_outputs_are_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            for reference, actual in [(0., value), (value, 0.)]:
                with self.subTest(reference=reference, actual=actual):
                    with self.assertRaisesRegex(ValueError, 'NaN.*Inf'):
                        pipeline.compare_outputs([np.array([reference])], [np.array([actual])])


if __name__ == "__main__":
    unittest.main()
