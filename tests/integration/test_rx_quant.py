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

    def create(self, api, flags=(True,) * 4, dtype="float32", align=True):
        i, o, w, b = flags
        self.config.write_text(json.dumps({
            "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": o,
                                         "unquantized_input_dtype": dtype, "unquantized_output_dtype": dtype},
                         "bias_alignment": {"enabled": align},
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

    def test_frontends_require_a_base_config_path(self):
        for api in (tq, oq):
            model = torch.nn.Sequential(torch.nn.Conv1d(1, 2, 1)).eval() if api is tq else convolution()
            sample = self.x if api is tq else self.feed
            for kwargs in ({}, {"base_config_file": None}, {"base_config_file": {}},
                           {"node_override_config_file": {"layer_name_config": {}}}):
                with self.subTest(api=api.__name__, kwargs=kwargs), self.assertRaisesRegex(TypeError, "base_config_file"):
                    api.QuantizationSimModel(model, sample, **kwargs)
            with self.subTest(api=api.__name__), self.assertRaisesRegex(FileNotFoundError, "base_config_file"):
                api.QuantizationSimModel(model, sample, base_config_file=self.config)

    def test_torch_constructor_merges_node_overrides_before_bias_preflight(self):
        model = torch.nn.Sequential(torch.nn.Conv1d(1, 2, 1)).to(self.device).eval()
        sample = self.x.to(self.device)
        self.config.write_text(json.dumps({
            "defaults": {"bias_alignment": {"enabled": True},
                         "params": {"bias": {"is_quantized": True, "bitwidth": 8}}},
            "op_type": {"Conv": {"is_input_quantized": False, "output_bitwidth": 12}},
        }))
        with self.assertRaisesRegex(ValueError, r"输入量化已关闭 .*op_type\.Conv\.is_input_quantized"):
            tq.QuantizationSimModel(model, sample, base_config_file=self.config)

        nodes = {"layer_name_config": {"0": {"is_input_quantized": True, "input_bitwidth": 16}}}
        sim = tq.QuantizationSimModel(model, sample, base_config_file=self.config, node_override_config_file=nodes)
        self.assertEqual(sim.model[0].input_quantizers[0].bitwidth, 16)
        self.assertEqual(sim.model[0].output_quantizers[0].bitwidth, 12)
        self.assertEqual(sim.model[0].param_quantizers["bias"].bitwidth, 8)
        tq.compute_encodings(sim, [sample])
        self.assertEqual(sim.model[0].param_quantizers["bias"].bitwidth, 32)

    def test_constructor_and_stepwise_overrides_produce_identical_grids(self):
        self.config.write_text("{}")
        nodes = self.root / "nodes.json"
        nodes.write_text(json.dumps({"layer_name_config": {"*": {"output_bitwidth": 16}}}))
        for api in (tq, oq):
            with self.subTest(api=api.__name__):
                if api is tq:
                    model = torch.nn.Sequential(torch.nn.Conv1d(1, 2, 1)).to(self.device).eval()
                    sample = self.x.to(self.device)
                else:
                    model, sample = convolution(), self.feed
                combined = api.QuantizationSimModel(model, sample, base_config_file=self.config,
                                                    node_override_config_file=nodes)
                with self.assertWarns(DeprecationWarning):
                    staged = api.QuantizationSimModel(model, sample, config_file=self.config)
                api.apply_node_override_config(staged, nodes, verbose=False)
                for sim in (combined, staged):
                    api.compute_encodings(sim, [sample])
                self.assertEqual(grids(combined), grids(staged))

    def test_same_policy_override_refreshes_match_counts_without_changing_grids(self):
        for api, name, matched, default in ((tq, "0", "name_matched_count", "default_count"),
                                            (oq, "conv", "name_matched", "default_ops")):
            with self.subTest(api=api.__name__):
                sim, sample = self.create(api)
                api.compute_encodings(sim, [sample])
                previous = grids(sim)
                owner = sim.model if api is tq else sim
                for enabled in (True, False):
                    nodes = {name: {"is_input_quantized": True}} if enabled else {}
                    stats = api.apply_node_override_config(sim, {"layer_name_config": nodes}, verbose=False)
                    self.assertEqual(bool(owner._rx_quantization_report[name]["match"]), enabled)
                    self.assertEqual((stats[matched], stats[default]), (1, 0) if enabled else (0, 1))
                    self.assertEqual(grids(sim), previous)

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

    def test_locked_consumer_wins_and_conflicts_do_not_mutate_either_side(self):
        sample = self.x.to(self.device)
        self.config.write_text(json.dumps({"defaults": {"activations": {
            "is_input_quantized": True, "is_output_quantized": True}}}))
        model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.ReLU()).eval().to(self.device)
        for conflict in (True, False):
            sim = tq.QuantizationSimModel(model, sample, base_config_file=self.config)
            a, b = sim.model[0].output_quantizers[0], sim.model[1].input_quantizers[0]
            for q, limit in ((a, 2.), (b, 4.)):
                q.set_range(sample.new_tensor(-limit), sample.new_tensor(limit))
            b.allow_overwrite(False)
            original = b.get_scale().detach().clone()
            if conflict:
                a.allow_overwrite(False)
                with self.assertRaisesRegex(ValueError, "0.output.*1.input"):
                    tq.compute_encodings(sim, [sample], enable_po2=False)
                self.assertIs(sim.model[0].output_quantizers[0], a)
                self.assertIs(sim.model[1].input_quantizers[0], b)
            else:
                tq.compute_encodings(sim, [sample], enable_po2=False)
                self.assertIs(sim.model[0].output_quantizers[0], b)
            self.assertTrue(torch.equal(original, b.get_scale()))

    def test_cumulative_native_stages(self):
        from aimet_torch.staged_quantization_utils import load_quantizer_encodings, save_quantizer_encodings
        from aimet_torch._base.nn.modules.custom import Add
        from quant_gru import QuantGRU
        from quant_lstm import QuantLSTM

        class Network(torch.nn.Module):
            def __init__(self, cell):
                super().__init__()
                self.conv = torch.nn.Conv1d(2, 2, 1)
                self.rnn = cell(2, 2, batch_first=True)
                self.add = Add()

            def forward(self, x):
                h, _ = self.rnn(self.conv(x).transpose(1, 2))
                return self.add(h, x.transpose(1, 2))

        base = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        recipe = json.loads(base.read_text())
        recipe["op_group"]["VE"]["is_quantized"] = True
        self.config.write_text(json.dumps(recipe))
        nodes, stage = self.root / "nodes.json", self.root / "stage.json"
        x = torch.arange(16, device=self.device).reshape(2, 2, 4).float() / 8
        for cell, po2, conv_first in itertools.product((QuantGRU, QuantLSTM), (True, False), (False, True)):
            model = Network(cell).eval().to(self.device)
            old = {}
            first = "rnn" if conv_first else "conv"
            for disabled in ((first, "add"), ("add",), ()):
                sim = tq.QuantizationSimModel(model, x, base_config_file=self.config)
                nodes.write_text(json.dumps({"layer_name_config": {
                    k: {"is_quantized": False} for k in disabled}}))
                tq.apply_node_override_config(sim, nodes)
                if old:
                    load_quantizer_encodings(sim.model, str(stage))
                tq.compute_encodings(sim, [x * (0.01 if old else 1.)], enable_po2=po2)
                saved = save_quantizer_encodings(sim.model, str(stage))
                for k, value in old.items():
                    self.assertEqual(saved[k], value, k)
                if "rnn" in disabled:
                    old = saved
                    continue
                native = saved["activation_encodings"]["rnn"]
                for name, side in (("conv.output_quantizers.0", "input"),
                                   ("add.input_quantizers.0", "output")):
                    if name.split(".")[0] not in disabled:
                        self.assertEqual(saved[name]["scale"], native[side]["0"]["scale"])
                old = saved
            fresh = tq.QuantizationSimModel(model, x, base_config_file=self.config)
            load_quantizer_encodings(fresh.model, str(stage))
            with torch.no_grad():
                actual = fresh.model(x)
                self.assertEqual(actual.device.type, self.device)
                torch.testing.assert_close(actual, sim.model(x), rtol=0, atol=0)

    def test_onnx_cumulative_stages(self):
        from tests.support.recurrent import gru_graph

        model, feed = gru_graph(directions=1)
        graph = model.graph
        graph.initializer.append(numpy_helper.from_array(np.eye(2, dtype=np.float32)[:, :, None], "filter"))
        graph.node[0].input[0] = "features"
        graph.node.insert(0, helper.make_node("Conv", ["x", "filter"], ["features"],
                                              name="conv", kernel_shape=[1]))
        graph.node.append(helper.make_node("Add", ["y", "y"], ["sum"], name="add"))
        graph.output[0].name = "sum"
        base = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        recipe = json.loads(base.read_text())
        recipe["op_group"]["VE"]["is_quantized"] = True
        self.config.write_text(json.dumps(recipe))
        nodes = self.root / "nodes.json"
        sim = oq.QuantizationSimModel(model, feed, base_config_file=self.config, providers=self.providers)
        old = {}
        for stage, disabled in enumerate((("conv", "add"), ("add",), ())):
            nodes.write_text(json.dumps({"layer_name_config": {
                k: {"is_quantized": False} for k in disabled}}))
            oq.apply_node_override_config(sim, nodes)
            self.assertEqual(sim.session.get_providers()[0], self.providers[0])
            oq.compute_encodings(sim, [{k: v / (stage + 1) for k, v in feed.items()}])
            artifacts = oq.export_onnx_json(sim, self.root, f"stage{stage}")
            current = json.loads(artifacts["encodings"].read_text())
            for key in ("param_encodings", "activation_encodings"):
                for name, value in old.get(key, {}).items():
                    self.assertEqual(value, current[key][name], name)
            old = current
            sim = load_onnx_ptq_artifacts(artifacts, feed, providers=self.providers)
        self.assertTrue({"conv", "user/gru", "add"} <= set(old["activation_encodings"]))

    def test_native_state_reaches_onnx_consumer(self):
        from tests.support.recurrent import gru_graph

        model, feed = gru_graph(directions=1)
        model.graph.node.append(helper.make_node("Relu", ["state"], ["activated"], name="act"))
        shape = next(item for item in model.graph.output if item.name == "state")
        model.graph.output.add().CopyFrom(shape)
        model.graph.output[-1].name = "activated"
        base = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        recipe = json.loads(base.read_text())
        recipe["op_group"]["VE"]["is_quantized"] = True
        self.config.write_text(json.dumps(recipe))
        sim = oq.QuantizationSimModel(model, feed, base_config_file=self.config, providers=self.providers)
        oq.compute_encodings(sim, [feed], enable_po2=False)
        rec = sim._rx_native_grus["user/gru"].export_encodings()["activation_encodings"]["user/gru"]
        q = sim.qc_quantize_op_dict[sim._rx_input_quantizers["act", 0]]
        self.assertEqual(q.get_encodings()[0].delta, rec["output"]["0"]["scale"])
        q.freeze_encodings()
        oq.compute_encodings(sim, [{key: value * 0.01 for key, value in feed.items()}], enable_po2=False)
        restored = sim._rx_native_grus["user/gru"].export_encodings()["activation_encodings"]["user/gru"]
        self.assertEqual(restored["output"], rec["output"])

    def test_onnx_locked_local_consumer_controls_producer(self):
        nodes = [helper.make_node("Relu", ["x"], ["z"], name="relu"),
                 helper.make_node("MatMul", ["z", "w"], ["y"], name="mm")]
        graph = helper.make_graph(nodes, "local", [helper.make_tensor_value_info("x", 1, [1, 4])],
                                  [helper.make_tensor_value_info("y", 1, [1, 4])],
                                  [numpy_helper.from_array(np.eye(4, dtype=np.float32), "w")])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        self.config.write_text(json.dumps({"defaults": {"activations": {
            "is_input_quantized": True, "is_output_quantized": True}}}))
        feed = {"x": self.x.numpy().reshape(1, 4)}
        sim = oq.QuantizationSimModel(model, feed, base_config_file=self.config, providers=self.providers)
        oq.compute_encodings(sim, [feed])
        q = sim.qc_quantize_op_dict[sim._rx_input_quantizers["mm", 0]]
        q.freeze_encodings()
        saved = q.get_encodings()[0].delta
        oq.compute_encodings(sim, [{"x": feed["x"] * 8}])
        self.assertEqual(sim.qc_quantize_op_dict["z"].get_encodings()[0].delta, saved)
        self.assertEqual(q.get_encodings()[0].delta, saved)

    def test_consumer_format_is_local_to_its_branch(self):
        class Branches(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.source = torch.nn.ReLU()
                self.left = torch.nn.ReLU()
                self.right = torch.nn.ReLU()

            def forward(self, x):
                value = self.source(x)
                return self.left(value), self.right(value)

        sample = self.x.to(self.device)
        self.config.write_text(json.dumps({"defaults": {"activations": {
            "is_input_quantized": True, "is_output_quantized": True,
            "input_bitwidth": 8, "output_bitwidth": 8}}}))
        nodes = self.root / "branches.json"
        nodes.write_text(json.dumps({"layer_name_config": {"right": {"input_bitwidth": 16}}}))
        sim = tq.QuantizationSimModel(Branches().eval().to(self.device), sample, base_config_file=self.config)
        tq.apply_node_override_config(sim, nodes)
        tq.compute_encodings(sim, [sample])
        source = sim.model.source.output_quantizers[0]
        self.assertIs(sim.model.left.input_quantizers[0], source)
        self.assertEqual(source.bitwidth, 8)
        self.assertEqual(sim.model.right.input_quantizers[0].bitwidth, 16)

    def test_shared_grids_and_pending_status(self):
        from aimet_common.rx_report import operator_snapshot, _coverage

        sample = self.x.to(self.device)
        model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.ReLU()).to(self.device)
        self.config.write_text(json.dumps({"defaults": {"activations": {
            "is_input_quantized": True, "is_output_quantized": True}}}))
        sim = tq.QuantizationSimModel(model.eval(), sample, base_config_file=self.config)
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
        self.assertIs(sim.model[0].output_quantizers[0], sim.model[1].input_quantizers[0])
        with torch.enable_grad():
            value = sample.detach().requires_grad_(True)
            sim.model(value).sum().backward()
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_shared_stage_conflict_leaves_old_grids_intact(self):
        from aimet_torch.staged_quantization_utils import load_quantizer_encodings, save_quantizer_encodings

        sample = self.x.to(self.device)
        self.config.write_text(json.dumps({"defaults": {"activations": {
            "is_input_quantized": True, "is_output_quantized": True}}}))
        model = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.ReLU()).eval().to(self.device)
        sim = tq.QuantizationSimModel(model, sample, base_config_file=self.config)
        tq.compute_encodings(sim, [sample])
        stage = self.root / "shared.json"
        old = grids(sim)
        records = save_quantizer_encodings(sim.model, str(stage))
        for field in ("min", "max", "scale"):
            records["1.input_quantizers.0"][field] *= 2
        stage.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "0.output.*1.input"):
            load_quantizer_encodings(sim.model, str(stage), allow_overwrite=False)
        self.assertEqual(old, grids(sim))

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
                if not flags[0] or not flags[2]:
                    with self.assertRaisesRegex(ValueError, "输入|权重") as error:
                        self.create(api, flags, dtype)
                    self.assertIn(str(self.config), str(error.exception))
                    self.assertIn("defaults.bias_alignment.enabled", str(error.exception))
                sim, sample = self.create(api, flags, dtype, align=False)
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
        # The two recurrent directions can have different grids.
        document["op_type"]["Mul"] = {"output_bitwidth": 15, "is_input_quantized": True}
        self.assertTrue({"GRU_config", "LSTM_config"}.isdisjoint(document))
        self.config.write_text(json.dumps(document))

        for kind in ("gru", "lstm"):
            with self.subTest(kind=kind):
                def check(module, po2):
                    for role, bits in (("input", 10), ("output", 12), ("weight_ih", 6),
                                       ("weight_hh", 6), ("bias_ih", 32), ("bias_hh", 32)):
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
        document = json.loads(base.read_text())
        document["op_type"]["Mul"] = {"is_input_quantized": True}
        self.config.write_text(json.dumps(document))
        base = self.config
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
