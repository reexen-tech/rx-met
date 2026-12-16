"""Exercise the two public PTQ frontends on equivalent single-convolution models."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import torch

from aimet_common.compiler_artifacts import validate_compiler_artifacts
from aimet_onnx import rx_quant as oq
from aimet_onnx.rx_ptq import load_onnx_ptq_artifacts, run_onnx_ptq
from aimet_onnx.rx_ptq.input_quantization import input_quantizer
from aimet_torch import rx_quant as tq


def convolution():
    arrays = {"w": np.array([[[.31]], [[-.43]]]), "b": np.array([.14, -.27])}
    graph = helper.make_graph(
        [helper.make_node("Conv", ["x", "w", "b"], ["y"], name="conv", kernel_shape=[1])],
        "test", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 4])],
        [numpy_helper.from_array(v.astype(np.float32), k) for k, v in arrays.items()],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)


def grids(sim):
    if hasattr(sim, "qc_quantize_op_dict"):
        return {name: [(e.bw, e.delta, e.offset) for e in q.get_encodings()]
                for name, q in sim.qc_quantize_op_dict.items() if q.enabled}
    return {name: (q.bitwidth, q.get_scale().tolist(), q.get_offset().tolist())
            for name, q in tq.named_generic_quantizers(sim.model)}


class UnifiedTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / "base.json"
        self.x = torch.tensor([[[.12, -.37, .49, .91]]])
        self.feed = {"x": self.x.numpy()}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]

    def create(self, api, flags=(True,) * 4, dtype="float32"):
        i, o, w, b = flags
        self.config.write_text(json.dumps({
            "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": o,
                                         "unquantized_input_dtype": dtype, "unquantized_output_dtype": dtype},
                         "params": {"weight": {"is_quantized": w, "per_channel_quantization": True},
                                    "bias": {"is_quantized": b, "bitwidth": 8, "per_channel_quantization": True}}},
            "op_type": {"Conv": {"is_input_quantized": None if i else False}},
        }))
        if api is tq:
            model = torch.nn.Sequential(torch.nn.Conv1d(1, 2, 1)).to(self.device).eval()
            sample = self.x.to(self.device)
            sim = api.QuantizationSimModel(model, sample, base_config_file=self.config)
        else:
            sample = self.feed
            sim = api.QuantizationSimModel(convolution(), sample, base_config_file=self.config, providers=self.providers)
        return sim, sample

    def test_linear_group_uses_normalized_type(self):
        from tests.support.onnx import make_graph

        for te in (False, True):
            self.config.write_text(json.dumps({
                "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": True},
                             "params": {k: {"is_quantized": True, "per_channel_quantization": True}
                                        for k in ("weight", "bias")}},
                "op_group": {"TE": {"is_quantized": te}, "VE": {"is_quantized": not te}},
            }))
            x = self.x.reshape(1, 4).to(self.device)
            layer = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval().to(self.device)
            sim = tq.QuantizationSimModel(layer, x, base_config_file=self.config)
            self.assertEqual(sim.model._rx_quantization_report["0"]["op_group"], "TE")
            tq.compute_encodings(sim, [x])
            self.assertEqual(sim.model[0].param_quantizers["bias"] is not None, te)
            if te:
                self.assertEqual(sim.model[0].param_quantizers["bias"].bitwidth, 32)
            feed = {"x": x.cpu().numpy()}
            for kwargs in ({"matmul_add": True}, {"bias": False}, {}):
                with self.subTest(te=te, kwargs=kwargs):
                    sim = oq.QuantizationSimModel(make_graph(**kwargs), feed, base_config_file=self.config,
                                                   providers=self.providers)
                    entry = sim._rx_quantization_report["fc"]
                    self.assertEqual(entry["op_group"], "TE")
                    self.assertEqual(entry["type"], "Gemm" if kwargs.get("bias", True) else "MatMul")
                    oq.compute_encodings(sim, [feed])
                    self.assertEqual(sim.qc_quantize_op_dict["w"].enabled, te)
                    if kwargs.get("bias", True):
                        bias = sim.qc_quantize_op_dict["b"]
                        self.assertEqual(bias.enabled, te)
                        if te:
                            self.assertEqual(bias.bitwidth, 32)

    def test_shared_grids_and_pending_status(self):
        from aimet_common.rx_report import operator_snapshot, _coverage

        sample = self.x.to(self.device)
        model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.ReLU()).to(self.device)
        self.config.write_text(json.dumps({"defaults": {"activations": {
            "is_input_quantized": True, "is_output_quantized": True}}}))
        sim = tq.QuantizationSimModel(model.eval(), sample, base_config_file=self.config)
        sim.model[1].input_quantizers[0] = sim.model[0].output_quantizers[0]
        pending = _coverage(operator_snapshot(sim))
        self.assertGreater(pending["points"]["total"]["uninitialized"], 0)
        tq.compute_encodings(sim, [sample])
        entries = operator_snapshot(sim)
        coverage = _coverage(entries)
        self.assertEqual(entries["1"]["inputs"][0]["shared_with"], "0.output.0")
        self.assertEqual(coverage["points"]["total"]["enabled"], 4)
        self.assertEqual(coverage["points"]["total"]["uninitialized"], 0)
        self.assertEqual(coverage["unique_enabled_quantizers"], 3)
        self.assertEqual(coverage["shared_references"], 1)

    def test_operator_groups(self):
        torch.manual_seed(32)
        x = torch.randn(1, 2, 4, 4)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(2, 4, 1), torch.nn.ReLU(),
            torch.nn.Conv2d(4, 8, 1, groups=4),
            torch.nn.Conv2d(8, 4, 1, groups=2),
        ).eval()
        path = self.root / "groups.onnx"
        torch.onnx.export(model, x, path, opset_version=18, dynamo=False, input_names=["x"])
        graph = onnx.load(path)
        for te, ve in itertools.product((True, False), repeat=2):
            self.config.write_text(json.dumps({
                "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": True},
                             "params": {k: {"is_quantized": True, "per_channel_quantization": True}
                                        for k in ("weight", "bias")}},
                "op_group": {"TE": {"is_quantized": te}, "VE": {"is_quantized": ve}},
            }))
            for api in (tq, oq):
                with self.subTest(te=te, ve=ve, api=api.__name__):
                    if api is tq:
                        sample = x.to(self.device)
                        sim = tq.QuantizationSimModel(model.to(self.device), sample, base_config_file=self.config)
                        report = sim.model._rx_quantization_report
                        names = ["0", "1", "2", "3"]
                    else:
                        sample = {"x": x.numpy()}
                        sim = oq.QuantizationSimModel(graph, sample, base_config_file=self.config, providers=self.providers)
                        report = sim._rx_quantization_report
                        names = [n.name for n in graph.graph.node]
                    self.assertEqual([report[k]["op_group"] for k in names], ["TE", "VE", "VE", "TE"])
                    expected = (te, ve, ve, te)
                    for name, enabled in zip(names, expected):
                        entry = report[name]
                        self.assertEqual(entry["inputs"][0]["is_quantized"], enabled)
                        self.assertEqual(entry["outputs"][0]["is_quantized"], enabled)
                    api.compute_encodings(sim, [sample])
                    from aimet_common.rx_report import operator_snapshot, _coverage
                    entries = operator_snapshot(sim)
                    totals = _coverage(entries)
                    self.assertEqual(totals["points"]["total"]["total"], 14)
                    self.assertEqual(totals["points"]["total"]["enabled"], 8 * te + 6 * ve)
                    self.assertEqual(totals["groups"]["TE"]["FULL" if te else "OFF"], 2)
                    self.assertEqual(totals["groups"]["VE"]["FULL" if ve else "OFF"], 2)
                    for i in (0, 2, 3):
                        if api is tq:
                            layer = sim.model[i]
                            weight, bias = (layer.param_quantizers[k] for k in ("weight", "bias"))
                        else:
                            weight, bias = (sim.qc_quantize_op_dict[k] for k in graph.graph.node[i].input[1:])
                        for q in (weight, bias):
                            self.assertEqual(q is not None and getattr(q, "enabled", True), expected[i])
                        if expected[i]:
                            self.assertEqual(bias.bitwidth, 32)
                    if api is tq:
                        sim.model.cpu()
                    artifacts = api.export_onnx_json(sim, self.root / "out", "groups")
                    validate_compiler_artifacts(artifacts["onnx"], artifacts["encodings"],
                                                require_po2=True, require_complete=True)
                    if api is oq:
                        restored = load_onnx_ptq_artifacts(artifacts, sample, providers=self.providers)
                        np.testing.assert_array_equal(sim.session.run(None, sample)[0],
                                                      restored.session.run(None, sample)[0])

    def test_ports_preflight_and_export(self):
        for api, dtype, flags in itertools.product(
            (tq, oq), ("float32", "float16", "bfloat16"),
            ((False, True, True, True), (True, False, True, True),
             (True, True, False, True), (True, True, True, False)),
        ):
            with self.subTest(api=api.__name__, dtype=dtype, flags=flags):
                sim, sample = self.create(api, flags, dtype)
                if not flags[0] or not flags[2]:
                    with self.assertRaisesRegex(ValueError, "输入|权重") as error:
                        api.compute_encodings(sim, iter(()))
                    self.assertIn(str(self.config), str(error.exception))
                    self.assertIn("defaults.bias_alignment.enabled", str(error.exception))
                api.compute_encodings(sim, iter([sample]), align_bias_scale=False)
                if api is tq:
                    layer = sim.model[0]
                    ports = (layer.input_quantizers[0], layer.output_quantizers[0],
                             layer.param_quantizers["weight"], layer.param_quantizers["bias"])
                    sim.model.cpu()
                else:
                    op = sim.connected_graph.get_all_ops()["conv"]
                    ports = (input_quantizer(sim, op, 0), *(sim.qc_quantize_op_dict.get(k) for k in ("y", "w", "b")))
                self.assertEqual(tuple(q is not None and getattr(q, "enabled", True) for q in ports), flags)
                art = api.export_onnx_json(sim, self.root / "out", "conv")
                validate_compiler_artifacts(art["onnx"], art["encodings"], require_po2=True, require_complete=True)
                if api is oq:
                    restored = load_onnx_ptq_artifacts(art, sample, providers=self.providers)
                    np.testing.assert_array_equal(sim.session.run(None, sample)[0], restored.session.run(None, sample)[0])

    def test_interruption_records_incomplete_grids(self):
        from aimet_common import run_context

        for api in (tq, oq):
            with self.subTest(api=api.__name__):
                sim, sample = self.create(api)
                with self.assertRaisesRegex(RuntimeError, "interrupted"), \
                        run_context.execution(self.root / api.__name__) as run:
                    def interrupted():
                        yield sample
                        raise RuntimeError("interrupted")
                    api.compute_encodings(sim, interrupted())
                report = json.loads((run.root / "quantization_report.json").read_text())
                self.assertEqual(report["events"][-1]["stage"], "calibration_failed")
                self.assertGreater(report["coverage"]["points"]["total"]["uninitialized"], 0)
                self.assertIn("PENDING", (run.root / "run.log").read_text())

    def test_rollback_recalibration_and_freezing(self):
        for api in (tq, oq):
            with self.subTest(api=api.__name__):
                sim, sample = self.create(api)
                def calibrate(**kwargs):
                    return api.compute_encodings(sim, iter([sample]), **kwargs)

                with self.assertRaisesRegex(ValueError, "为空"):
                    api.compute_encodings(sim, [])
                def interrupted():
                    yield sample
                    raise RuntimeError("interrupted")

                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    api.compute_encodings(sim, interrupted())
                with self.assertRaisesRegex(RuntimeError, "校准未完成"):
                    api.export_onnx_json(sim, self.root, "interrupted")
                calibrate(enable_po2=False, align_bias_scale=False)
                original = grids(sim)
                def fail(*args, **kwargs):
                    raise RuntimeError("injected")

                with self.assertRaisesRegex(RuntimeError, "injected"):
                    calibrate(on_stage_end=fail)
                self.assertEqual(grids(sim), original)
                target = tq.utils_rx if api is tq else oq.po2
                with patch.object(target, "align_bias_scale" if api is tq else "align_onnx_bias_scale", fail):
                    with self.assertRaisesRegex(RuntimeError, "injected"):
                        calibrate()
                self.assertEqual(grids(sim), original)
                stages = []
                report = calibrate(on_stage_end=lambda name, _: stages.append(name))
                self.assertEqual(stages, ["ptq", "po2"])
                self.assertIsNotNone(report["bias_align"])
                calibrate(enable_po2=False, align_bias_scale=False)
                self.assertEqual(grids(sim), original)
                if api is tq:
                    sim.model[0].param_quantizers["weight"].allow_overwrite(False)
                else:
                    sim.qc_quantize_op_dict["w"].freeze_encodings()
                with self.assertRaisesRegex(ValueError, "冻结"):
                    calibrate()
                self.assertEqual(grids(sim), original)

    def test_final_report_lists_all_nodes_and_actual_bias_once(self):
        import contextlib
        import io
        from aimet_common import run_context

        for api in (tq, oq):
            with self.subTest(api=api.__name__):
                console = io.StringIO()
                with contextlib.redirect_stdout(console), run_context.execution(self.root / api.__name__) as run:
                    sim, sample = self.create(api)
                    report = api.compute_encodings(sim, [sample])
                    if api is tq:
                        sim.model.cpu()
                    api.export_onnx_json(sim, run.exports, "conv")
                self.assertNotIn("quantization_operator ", console.getvalue())
                summary = (run.root / "run.log").read_text()
                self.assertEqual(summary.count("Node"), 1)
                self.assertIn("INT32", summary)
                header = json.loads((run.root / "quantization_report.json").read_text())
                self.assertEqual(header["effective_config"], report["effective_config"])
                self.assertEqual(header["coverage"]["points"]["total"]["enabled"], 4)
                self.assertEqual(header["events"][-1]["changed_nodes"], [])
                self.assertFalse(header["events"][-1]["previous"])
                node, = header["operators"].values()
                calibrated = header["events"][0]["before_conversion"][node["node"]]
                self.assertIn("scale", calibrated["params"]["weight"])
                self.assertEqual(header["events"][0]["before_alignment"][node["node"]]["params"]["bias"]["bitwidth"], 8)
                for role in ("weight", "bias"):
                    self.assertEqual(len(node["params"][role]["scale"]), 2)
                    self.assertEqual(node["params"][role]["zero_point"], [0, 0])
                self.assertEqual(node["op_group"], "TE")
                self.assertEqual(node["params"]["bias"]["requested_bitwidth"], 8)
                self.assertEqual(node["params"]["bias"]["dtype"], "INT32")
                self.assertIsNone(node["match"])

    def test_native_defaults_reach_both_frontends(self):
        from examples.common.kws_data import N_FRAMES, N_MFCC
        from examples.common.kws_model import AttMHRNN, prepare_model, configure_attention_quantizers
        from aimet_torch.native_recurrent import named_native_recurrent

        base = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        document = json.loads(base.read_text())
        defaults = document["defaults"]
        defaults["activations"].update(input_bitwidth=10, output_bitwidth=12)
        defaults["params"]["weight"].update(bitwidth=6, per_channel_quantization=False)
        defaults["params"]["bias"].update(bitwidth=16, per_channel_quantization=False)
        defaults["power_of_2"].update(enabled=True, method="round", tolerance=0)
        document["op_type"]["Gemm"] = {"output_bitwidth": 11}
        document["op_type"]["Sigmoid"].update(input_bitwidth=13, output_bitwidth=9)
        document["op_type"]["Tanh"] = {"output_bitwidth": 14}
        document["op_type"]["Mul"] = {"output_bitwidth": 15}
        self.assertTrue({"GRU_config", "LSTM_config"}.isdisjoint(document))
        self.config.write_text(json.dumps(document))

        for kind in ("gru", "lstm"):
            with self.subTest(kind=kind):
                def check(module, po2):
                    for role, bits in (("input", 10), ("output", 12), ("weight_ih", 6),
                                       ("weight_hh", 6), ("bias_ih", 16), ("bias_hh", 16)):
                        self.assertEqual(module.get_quant_config(role)["bitwidth"], bits, role)
                    gate = "reset" if kind == "gru" else "forget"
                    self.assertEqual(module.get_quant_config("weight_ih_linear")["bitwidth"], 11)
                    self.assertEqual(module.get_quant_config("weight_hh_linear")["bitwidth"], 11)
                    self.assertEqual(module.get_quant_config(gate + "_gate_input")["bitwidth"], 13)
                    self.assertEqual(module.get_quant_config(gate + "_gate_output")["bitwidth"], 9)
                    tanh = "new_gate_output" if kind == "gru" else "cell_tanh_output"
                    self.assertEqual(module.get_quant_config(tanh)["bitwidth"], 14)
                    if kind == "gru":
                        self.assertEqual(module.get_quant_config("mul_reset_hidden")["bitwidth"], 15)
                        self.assertEqual(module._bitwidth_config.W_granularity_, 0)
                        self.assertEqual(module.use_po2_scale, po2)
                    else:
                        self.assertEqual(module.get_quant_config("cell_state")["bitwidth"], 12)
                        self.assertEqual(module.get_quant_config("weight_ih")["granularity"], "per_tensor")
                        self.assertEqual(module.get_quant_config()["scale_mode"] == "pot2", po2)

                def calibrate(api, sim, sample, module):
                    from aimet_common import run_context
                    self.assertEqual((module.po2_method, module.po2_tolerance), ("round", 0))
                    with run_context.execution(self.root / kind / api.__name__) as run:
                        report = api.compute_encodings(
                            sim, [sample], on_stage_end=lambda stage, _: check(module, stage == "po2")
                        )
                    saved = json.loads((run.root / "quantization_report.json").read_text())
                    entries = saved["operators"].values()
                    expected = sim.model if api is tq else sim
                    self.assertEqual({item["node"] for item in entries}, set(expected._rx_quantization_report))
                    native, = [item for item in entries if item["type"] == kind.upper()]
                    self.assertTrue(native["power_of_2"]["enabled"])
                    self.assertEqual(native["status"], "FULL")
                    self.assertEqual(saved["coverage"]["points"][kind.upper()]["enabled"],
                                     17 if kind == "gru" else 18)
                    gate_name = "reset_gate_output" if kind == "gru" else "forget_gate_output"
                    self.assertFalse(native["operator_config"][gate_name]["signed"])
                    if kind == "lstm":
                        self.assertEqual(native["operator_config"]["cell_state"]["bitwidth"], 12)
                        self.assertEqual(native["sources"]["cell_state"]["bitwidth"],
                                         "defaults.activations.output_bitwidth")
                    self.assertTrue(report["po2"]["all_power_of_2"])
                    check(module, True)

                torch.manual_seed(128)
                x = torch.randn(1, N_FRAMES, N_MFCC, device=self.device)
                model = AttMHRNN(rnn_type=kind, cnn_filters=(2, 1), rnn_layers=1,
                                  rnn_units=4, heads=1, dense_units=(4,), dropout=0.).eval()
                sim = tq.QuantizationSimModel(prepare_model(model).to(self.device).eval(), x, base_config_file=self.config)
                configure_attention_quantizers(sim.model)
                module = next(named_native_recurrent(sim.model))[1]
                calibrate(tq, sim, x, module)
                sim.model.cpu()
                graph = onnx.load(str(tq.export_onnx_json(sim, self.root, kind)["onnx"]))
                feed = {graph.graph.input[0].name: x.cpu().numpy()}
                sim = oq.QuantizationSimModel(graph, feed, base_config_file=self.config, providers=self.providers)
                calibrate(oq, sim, feed, next(iter(sim._rx_native_recurrent.values())).module)
                art = oq.export_onnx_json(sim, self.root, kind + "_onnx")
                restored = load_onnx_ptq_artifacts(art, feed, providers=self.providers)
                check(next(iter(restored._rx_native_recurrent.values())).module, True)
                np.testing.assert_array_equal(sim.session.run(None, feed)[0], restored.session.run(None, feed)[0])

    def test_native_rollback_and_repeated_calibration(self):
        from examples.common.kws_data import N_FRAMES, N_MFCC
        from examples.common.kws_model import AttMHRNN, prepare_model, configure_attention_quantizers
        from aimet_torch.native_recurrent import named_native_recurrent

        def native(sim):
            if hasattr(sim, "qc_quantize_op_dict"):
                return [a.module for a in sim._rx_native_recurrent.values()]
            return [m for _, m, _ in named_native_recurrent(sim.model)]

        def encodings(sim):
            return [m.export_quant_params_to_aimet_format({}, module_name=str(i), for_onnx=False)
                    for i, m in enumerate(native(sim))]

        def check(api, sim, sample):
            def calibrate(**options):
                return api.compute_encodings(sim, iter([sample]), **options)

            calibrate(enable_po2=False, align_bias_scale=False)
            before = encodings(sim)
            self.assertTrue(before)
            ordinary = grids(sim)

            def fail(*args, **kwargs):
                self.assertNotEqual(encodings(sim), before)
                raise RuntimeError("after Po2")

            target = tq.utils_rx if api is tq else oq.po2
            with patch.object(target, "align_bias_scale" if api is tq else "align_onnx_bias_scale", fail):
                with self.assertRaisesRegex(RuntimeError, "after Po2"):
                    calibrate()
            self.assertEqual(encodings(sim), before)
            self.assertEqual(grids(sim), ordinary)
            calibrate()
            calibrate(enable_po2=False, align_bias_scale=False)
            self.assertEqual(encodings(sim), before)
            self.assertEqual(grids(sim), ordinary)

        base = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        for kind in ("gru", "lstm"):
            with self.subTest(kind=kind):
                torch.manual_seed(128)
                x = torch.randn(1, N_FRAMES, N_MFCC, device=self.device)
                model = AttMHRNN(rnn_type=kind, cnn_filters=(2, 1), rnn_layers=1,
                                  rnn_units=4, heads=1, dense_units=(4,), dropout=0.).eval()
                sim = tq.QuantizationSimModel(prepare_model(model).to(self.device).eval(), x, base_config_file=base)
                configure_attention_quantizers(sim.model)
                check(tq, sim, x)
                sim.model.cpu()
                art = tq.export_onnx_json(sim, self.root, kind)
                graph = onnx.load(str(art["onnx"]))
                feed = {graph.graph.input[0].name: x.cpu().numpy()}
                restored = oq.QuantizationSimModel(graph, feed, base_config_file=base, providers=self.providers)
                check(oq, restored, feed)

    def test_onnx_omitted_and_explicit_switches(self):
        model = self.root / "model.onnx"
        onnx.save(convolution(), model)
        samples = self.root / "feeds"
        samples.mkdir()
        np.save(samples / "input.npy", self.feed["x"])
        self.create(oq)
        doc = json.loads(self.config.read_text())
        doc["defaults"].update(power_of_2={"enabled": False}, bias_alignment={"enabled": False})
        self.config.write_text(json.dumps(doc))
        for p, b in itertools.product((None, True, False), repeat=2):
            kwargs = {key: val for key, val in (("enable_po2", p), ("align_bias_scale", b)) if val is not None}
            out = run_onnx_ptq(model_path=model, calibration_dir=samples, output_dir=self.root / f"{p}-{b}",
                               filename_prefix="conv", base_config_file=self.config, providers=self.providers, **kwargs)
            meta = json.loads(out["metadata"].read_text())
            self.assertEqual(set(meta["evaluation"]), {"fp32", "ptq"} | ({"po2"} if p else set()))
            self.assertTrue(all(result["feed_count"] == 1 for result in meta["evaluation"].values()))
            self.assertEqual(meta["bias_align"] is not None, bool(b))
            self.assertEqual("po2_bias_align" in meta, bool(p))
            if p:
                self.assertEqual(meta["po2_bias_align"] is not None, bool(b))
