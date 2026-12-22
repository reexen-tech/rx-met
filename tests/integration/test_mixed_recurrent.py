"""Mixed FP32 recurrent execution and sparse encoding round trips."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import onnx
import torch
from quant_gru import QuantGRU
from quant_lstm import QuantLSTM
from aimet_torch import rx_quant as tq
from aimet_torch.staged_quantization_utils import load_quantizer_encodings, save_quantizer_encodings
from aimet_onnx import rx_quant as oq
from aimet_onnx.rx_ptq import load_onnx_ptq_artifacts
from tests.support.paths import REPO_ROOT
from tests.support.recurrent import gru_graph, lstm_graph


class MixedTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if self.device == "cuda" else ["CPUExecutionProvider"]
        self.x = torch.linspace(-1.2, 1.3, 30, device=self.device).reshape(2, 5, 3)

    def config(self, kind, disabled, *, align=True):
        doc = json.loads((REPO_ROOT / "examples/config/base_config.json").read_text())
        doc["defaults"]["bias_alignment"]["enabled"] = align
        doc[kind + "_config"] = {"operator_config": {name: {"is_quantized": False} for name in disabled}}
        path = self.root / "base.json"
        path.write_text(json.dumps(doc))
        return path

    def test_quantized_linear_keeps_input(self):
        for kind, cell, graph in (("GRU", QuantGRU, gru_graph), ("LSTM", QuantLSTM, lstm_graph)):
            with self.subTest(kind=kind):
                config = self.config(kind, ["input"])
                model = torch.nn.Sequential(cell(3, 2, batch_first=True)).eval().to(self.device)
                s = tq.QuantizationSimModel(model, self.x, base_config_file=config)
                tq.compute_encodings(s, [self.x])
                from aimet_common.rx_report import operator_snapshot
                point = operator_snapshot(s)["0"]["operator_config"]["input"]
                self.assertTrue(point["is_quantized"])
                self.assertFalse(point["requested_is_quantized"])
                self.assertIn("0", save_quantizer_encodings(s.model, str(self.root / "input.json"))
                              ["activation_encodings"]["0"]["input"])
                net, feeds = graph(directions=1)
                s = oq.QuantizationSimModel(net, feeds, base_config_file=config, providers=self.providers)
                oq.compute_encodings(s, [feeds])
                self.assertTrue(operator_snapshot(s)["user/" + kind.lower()]["operator_config"]["input"]["is_quantized"])
                doc = json.loads(config.read_text())
                doc[kind + "_config"]["quantization_config"] = {"is_quantized": False}
                config.write_text(json.dumps(doc))
                sim = tq.QuantizationSimModel(model, self.x, base_config_file=config)
                self.assertFalse(sim.model[0].use_quantization)

    def test_initial_state_calibrates_feedback_grid(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            for method in ("minmax", "percentile"):
                with self.subTest(kind=kind, method=method), torch.no_grad():
                    model = torch.nn.Sequential(cell(3, 2, batch_first=True)).eval().to(self.device)
                    s = tq.QuantizationSimModel(model, self.x, base_config_file=self.config(kind, ["output"]))
                    m = s.model[0]
                    for p in m.parameters():
                        p.zero_()
                    h0 = self.x.new_full((1, 2, 2), 8.)
                    hx = h0 if kind == "GRU" else (h0, h0 * 2)
                    m.calibration_method = method
                    with m.calibration_context():
                        m(self.x, hx)
                    record = m.export_quant_params_to_aimet_format({}, module_name="cell")
                    entry = record["activation_encodings"]["cell"]
                    self.assertEqual(entry["output"], {})
                    ops = entry["internal_ops"]
                    self.assertGreater(ops["linear_hh_input"]["output"][0]["real_max"], 7.9)
                    if kind == "LSTM":
                        self.assertGreater(ops["cell_state"]["output"][0]["real_max"], 15.8)

    def test_torch(self):
        for cell, kind, gate in ((QuantGRU, "GRU", "update_gate_input"), (QuantLSTM, "LSTM", "forget_gate_output")):
            for bi, disabled in ((False, [gate]), (True, ["output", gate])):
                with self.subTest(kind=kind, bi=bi):
                    if bi and kind == "LSTM":
                        disabled.append("cell_state")
                    config = self.config(kind, disabled)
                    m = torch.nn.Sequential(cell(3, 2, batch_first=True, bidirectional=bi)).eval().to(self.device)
                    s = tq.QuantizationSimModel(m, self.x, base_config_file=config)
                    tq.compute_encodings(s, [self.x])
                    value = self.x.detach().requires_grad_()
                    y = s.model(value)[0]
                    self.assertEqual(y.device.type, self.device)
                    if self.device == "cuda":
                        y.sum().backward()
                        self.assertTrue(torch.isfinite(value.grad).all())
                        self.assertTrue(torch.isfinite(s.model[0].weight_ih_l0.grad).all())
                    path = self.root / "s.json"
                    doc = save_quantizer_encodings(s.model, str(path))
                    entry = doc["activation_encodings"]["0"]
                    self.assertNotIn("disabled_points", entry)
                    for key in ("internal_ops", "internal_ops_reverse"):
                        self.assertTrue(set(disabled).isdisjoint(entry.get(key, {})))
                    fresh = tq.QuantizationSimModel(m, self.x, base_config_file=config)
                    load_quantizer_encodings(fresh.model, str(path), skip_if_not_found=False)
                    torch.testing.assert_close(fresh.model(self.x)[0], y, atol=0, rtol=0)
                    tq.compute_encodings(fresh, [self.x * .1])
                    torch.testing.assert_close(fresh.model(self.x)[0], y, atol=0, rtol=0)
                    load_quantizer_encodings(fresh.model, str(path), allow_overwrite=True)
                    tq.compute_encodings(fresh, [self.x * .1])
                    self.assertIsNone(getattr(fresh.model[0], "_rx_mixed_loaded", None))
                    if not bi:
                        s.model.cpu()
                        a = tq.export_onnx_json(s, self.root, kind)
                        saved = json.loads(a["encodings"].read_text())["activation_encodings"]["0"]
                        self.assertNotIn("disabled_points", saved)
                        self.assertEqual([n.op_type for n in onnx.load(a["onnx"]).graph.node].count(kind), 1)
                        self.assertNotIn(gate, saved["internal_ops"])
                    key = "linear_hh_input" if bi else "weight_hh_linear"
                    del entry["internal_ops"][key]
                    path.write_text(json.dumps(doc))
                    with self.assertRaises(ValueError):
                        load_quantizer_encodings(fresh.model, str(path))

    def test_inheriting_locked_input_keeps_native_po2_calibration(self):
        for kind, cell, point in (("GRU", QuantGRU, "update_gate_input"),
                                  ("LSTM", QuantLSTM, "cell_gate_input")):
            with self.subTest(kind=kind):
                config = self.config(kind, [point])
                doc = json.loads(config.read_text())
                doc["op_group"]["VE"]["is_quantized"] = True
                doc["defaults"]["activations"]["is_input_quantized"] = False
                config.write_text(json.dumps(doc))
                model = torch.nn.Sequential(torch.nn.ReLU(), cell(3, 2, batch_first=True)).eval().to(self.device)
                s = tq.QuantizationSimModel(model, self.x, base_config_file=config)
                q = s.model[0].output_quantizers[0]
                q.set_range(self.x.new_tensor(-2.), self.x.new_tensor(127 / 64))
                q.allow_overwrite(False)
                tq.compute_encodings(s, [self.x], enable_po2=True)
                doc = save_quantizer_encodings(s.model, str(self.root / "locked.json"))
                entry = doc["activation_encodings"]["1"]
                self.assertEqual(entry["input"]["0"]["scale"], q.get_scale().item())
                self.check_bias_products(doc, "1")
                self.assertNotIn(point, entry["internal_ops"])

    def check_bias_products(self, doc, name="0", width=32):
        entry = doc["activation_encodings"][name]
        params = doc["param_encodings"]
        bias = params[name + ".bias"]
        self.assertEqual(bias["dtype"], f"INT{width}")
        self.assertEqual(bias["bitwidth"], width)
        self.assertTrue(np.all(np.asarray(bias["zero_point"]) == 0))
        directions = 2 if "internal_ops_reverse" in entry else 1
        expected = []
        for d in range(directions):
            ops = entry["internal_ops_reverse" if d else "internal_ops"]
            key = "add_final_hidden" if entry.get("is_GRU") else "output"
            feedback = ops[key if entry["output"] else "linear_hh_input"]["output"][0]
            for side, source in (("ih", entry["input"]["0"]), ("hh", feedback)):
                weight = params[f"{name}.weight_{side}.weight"]
                sw = np.asarray(weight["scale"], np.float32).reshape(directions, -1)[d]
                expected.extend(sw * np.float32(source["scale"]))
        np.testing.assert_array_equal(bias["scale"], expected)

    def test_bias_products_follow_final_grids(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            for disabled in ([], ["output"]):
                with self.subTest(kind=kind, disabled=disabled):
                    path = self.config(kind, disabled)
                    net = torch.nn.Sequential(cell(3, 2, batch_first=True, bidirectional=True)).to(self.device).eval()
                    sim = tq.QuantizationSimModel(net, self.x, base_config_file=path)
                    stage = str(self.root / "aligned.json")
                    seen = []

                    def check(label, current):
                        self.check_bias_products(save_quantizer_encodings(current.model, stage))
                        seen.append(label)

                    tq.compute_encodings(sim, [self.x], enable_po2=True, on_stage_end=check)
                    self.assertEqual(seen, ["ptq", "po2"])
                    fresh = tq.QuantizationSimModel(net, self.x, base_config_file=path)
                    load_quantizer_encodings(fresh.model, stage, skip_if_not_found=False)
                    self.check_bias_products(save_quantizer_encodings(fresh.model, stage))
                    torch.testing.assert_close(fresh.model(self.x), sim.model(self.x), atol=0, rtol=0)

    def test_bias_override_and_overflow_rollback(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                net = torch.nn.Sequential(cell(3, 2, batch_first=True)).to(self.device).eval()
                with torch.no_grad():
                    net[0].bias_ih_l0.fill_(.25)
                sim = tq.QuantizationSimModel(net, self.x, base_config_file=self.config(kind, ["output"]))
                stage = str(self.root / "override.json")
                tq.compute_encodings(sim, [self.x], align_bias_scale=False, enable_po2=False)
                before = save_quantizer_encodings(sim.model, stage)
                self.assertEqual(before["param_encodings"]["0.bias"]["dtype"], "INT8")
                with self.assertRaisesRegex(ValueError, "overflows INT2"):
                    tq.compute_encodings(sim, [self.x], bias_bitwidth=2, enable_po2=False)
                self.assertEqual(before, save_quantizer_encodings(sim.model, stage))
                tq.compute_encodings(sim, [self.x], bias_bitwidth=26, enable_po2=False)
                self.check_bias_products(save_quantizer_encodings(sim.model, stage), width=26)

    def test_nonzero_state_fp32_equations(self):
        # Use independent PyTorch fake quantization and packed ONNX gate order.
        def effective(scale):
            if not gru:
                return scale
            fraction, exponent = torch.frexp(scale)
            return torch.ldexp((fraction * 65536).round(), exponent - 16)

        def fake(tensor, rec, master=False):
            lo = -(1 << (rec["bitwidth"] - 1)) if rec["dtype"].startswith("INT") else 0
            hi = lo + (1 << rec["bitwidth"]) - 1
            scale = tensor.new_tensor(rec["scale"])
            zp = tensor.new_tensor(rec["zero_point"])
            if tensor.ndim == 2 and scale.ndim:
                scale, zp = scale[:, None], zp[:, None]
            if master:
                scale = effective(scale)
            normalized = tensor.double() / scale if not gru and master else tensor / scale
            code = normalized.round().float() + zp
            real = (code.clamp(lo, hi) - zp) * scale
            return real.detach() + (tensor - tensor.detach()) * ((code >= lo) & (code <= hi))

        for cell, kind, point, output_enabled in (
                (QuantGRU, "GRU", "update_gate_input", True), (QuantLSTM, "LSTM", "cell_gate_input", True),
                (QuantGRU, "GRU", "update_gate_input", False), (QuantLSTM, "LSTM", "cell_gate_input", False)):
            with self.subTest(kind=kind, output=output_enabled), torch.set_grad_enabled(self.device == "cuda"):
                model = torch.nn.Sequential(cell(3, 2, batch_first=True)).to(self.device).eval()
                config = self.config(kind, [point] if output_enabled else [point, "output"])
                s = tq.QuantizationSimModel(model, self.x, base_config_file=config)
                tq.compute_encodings(s, [self.x], enable_po2=False)
                m = s.model[0]
                doc = m.export_quant_params_to_aimet_format({}, module_name="0", for_onnx=False)
                act = doc["activation_encodings"]["0"]
                params = doc["param_encodings"]
                gru = kind == "GRU"
                order = (1, 0, 2) if gru else (0, 3, 1, 2)

                def packed(param):
                    gates = param.chunk(len(order), 0)
                    return torch.cat([gates[i] for i in order])

                def q(key, value):
                    if key == point:
                        return value
                    return fake(value, act["internal_ops"][key]["output"][0],
                                key == "linear_hh_input" and (gru or not expected))

                def project(side, value, weight, bias):
                    # Independent packed-order reference. Only the surrogate
                    # below contributes gradients, in dequantized units.
                    hidden = side == "hh"
                    if hidden:
                        source = act["output"]["0"] if output_enabled else act["internal_ops"]["linear_hh_input"]["output"][0]
                    else:
                        source = act["input"]["0"]
                    target = act["internal_ops"][f"weight_{side}_linear"]["output"][0]
                    sw = value.new_tensor(params[f"0.weight_{side}.weight"]["scale"])
                    sb = value.new_tensor(params["0.bias"]["scale"]).chunk(2)[int(hidden)]
                    sx = value.new_tensor(source["scale"])
                    acc = sw * sx
                    if not gru:
                        acc = acc.double()

                    def scaled(v, ratio):
                        if not gru:
                            frac, exponent = torch.frexp(ratio)
                            ratio = torch.ldexp((frac * 65536).round(), exponent - 16)
                        return (v * ratio.float()).round()

                    dot = (value / effective(sx)).round() @ (weight / effective(sw)[:, None]).round().T
                    torch.testing.assert_close(sb, acc.float(), rtol=0, atol=0)
                    aligned = (bias / sb).round()
                    code = scaled(dot + aligned, acc / target["scale"]) + target["zero_point"]
                    low = 0 if target["dtype"].startswith("U") else -(1 << (target["bitwidth"] - 1))
                    high = low + (1 << target["bitwidth"]) - 1
                    dq = (code.clamp(low, high) - target["zero_point"]) * target["scale"]
                    fp = value @ weight.T + bias
                    return dq.detach() + (fp - fp.detach()) * ((code >= low) & (code <= high))

                wi = fake(packed(m.weight_ih_l0), params["0.weight_ih.weight"], True)
                wh = fake(packed(m.weight_hh_l0), params["0.weight_hh.weight"], True)
                biases = torch.cat([packed(m.bias_ih_l0), packed(m.bias_hh_l0)])
                bi, bh = fake(biases, params["0.bias"], not gru).chunk(2)
                h0 = self.x.new_full((1, 2, 2), .125)
                c0 = self.x.new_full((1, 2, 2), -.25)
                x = self.x.detach().requires_grad_()
                h0.requires_grad_()
                c0.requires_grad_()
                y, state = m(x, h0 if gru else (h0, c0))
                h = fake(h0[0], act["output"]["0"], True) if output_enabled else h0[0]
                if not gru:
                    c = fake(c0[0], act["internal_ops"]["cell_state"]["output"][0], True)
                expected = []
                for xt in fake(x, act["input"]["0"], True).unbind(1):
                    a = project("ih", xt, wi, bi)
                    feedback = h if output_enabled else q("linear_hh_input", h)
                    b = project("hh", feedback, wh, bh)
                    if gru:
                        az, ar, an = a.chunk(3, -1)
                        bz, br, bn = b.chunk(3, -1)
                        z = q("update_gate_output", (az + bz).sigmoid())
                        r = q("reset_gate_output", q("reset_gate_input", ar + br).sigmoid())
                        n = q("new_gate_output", q("new_gate_input", an + r * bn).tanh())
                        h = z*h + (1-z)*n
                    else:
                        i, o, f, g = (a + b).chunk(4, -1)
                        i = q("input_gate_output", q("input_gate_input", i).sigmoid())
                        o = q("output_gate_output", q("output_gate_input", o).sigmoid())
                        f = q("forget_gate_output", q("forget_gate_input", f).sigmoid())
                        c = q("cell_state", f*c + i*q("cell_gate_output", g.tanh()))
                        h = o*q("cell_tanh_output", c.tanh())
                    if output_enabled:
                        h = fake(h, act["output"]["0"], gru)
                    expected.append(h)
                torch.testing.assert_close(y, torch.stack(expected, 1))
                torch.testing.assert_close(state, h[None] if gru else (h[None], c[None]))

                if self.device == "cuda":
                    actual = (y, state) if gru else (y, *state)
                    reference = (torch.stack(expected, 1), h[None]) + (() if gru else (c[None],))
                    inputs = [x, h0] + ([] if gru else [c0]) + list(m.parameters())
                    upstream = [torch.randn_like(v) for v in actual]
                    torch.testing.assert_close(
                        torch.autograd.grad(actual, inputs, upstream),
                        torch.autograd.grad(reference, inputs, upstream),
                        atol=1e-5, rtol=1e-5,
                    )

    def test_independent_bias_grids(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                path = self.config(kind, ["output"], align=False)
                doc = json.loads(path.read_text())
                doc[kind + "_config"]["operator_config"]["bias"] = {"bitwidth": 16}
                path.write_text(json.dumps(doc))
                model = torch.nn.Sequential(cell(3, 3, batch_first=True)).to(self.device).eval()
                m = tq.QuantizationSimModel(model, self.x, base_config_file=path).model[0]
                with torch.no_grad():
                    for p in m.parameters():
                        p.zero_()
                    m.bias_ih_l0.fill_(.01)
                    m.bias_hh_l0.fill_(.5)
                    with m.calibration_context():
                        m(self.x)
                bias = m.export_quant_params_to_aimet_format({}, module_name="0")["param_encodings"]["0.bias"]
                self.assertEqual(bias["bitwidth"], 16)
                ih, hh = np.split(np.asarray(bias["scale"]), 2)
                self.assertTrue(np.all(hh > ih))
                y = m(self.x)[0]
                self.assertGreater(y[0, -1, 0].item(), .25)
                if self.device == "cuda":
                    y.sum().backward()
                    self.assertGreater(m.bias_hh_l0.grad.abs().max().item(), 0.)

    @torch.no_grad()
    def test_lstm_master_and_accumulator_rounding(self):
        disabled = ["output", "cell_state", "cell_tanh_output"]
        disabled.extend(f"{gate}_gate_{side}" for gate in ("input", "forget", "cell", "output")
                        for side in ("input", "output"))
        x = self.x.new_ones(1, 1, 1)
        net = torch.nn.Sequential(QuantLSTM(1, 1, batch_first=True)).to(self.device).eval()
        m = tq.QuantizationSimModel(net, x, base_config_file=self.config("LSTM", disabled, align=False)).model[0]
        with m.calibration_context():
            m(x)
        doc = m.export_quant_params()
        for name, value in dict(input=.01, output=.1, weight_ih=.11, weight_hh=.125,
                                weight_ih_linear=.95, weight_hh_linear=.0125).items():
            record = doc["operators"][name]
            scale = float(np.float32(value))
            for field, v in dict(scale=scale, zero_point=0, real_min=-128*scale, real_max=127*scale).items():
                record[field] = [v] * len(record[field]) if isinstance(record[field], list) else v
        for param in m.parameters():
            param.zero_()
        m.weight_ih_l0[0] = 13.75
        m.weight_hh_l0[2] = .125
        m.load_quant_params(doc)
        y, (_, c) = m(x * .38, (x * .35, x * 0))
        # FP32 product then M=38853, shift=25 gives 6. Explicit h0 rounds to 3.
        expected = torch.sigmoid(x * (6 * .95)) * torch.tanh(x * (3 * .0125))
        torch.testing.assert_close(c, expected, atol=1e-7, rtol=0)
        torch.testing.assert_close(y, .5 * expected.tanh(), atol=1e-7, rtol=0)

    @torch.no_grad()
    def test_native_import_replaces_stage_grids(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                net = torch.nn.Sequential(cell(3, 2, batch_first=True)).to(self.device).eval()
                config = self.config(kind, ["output"])
                source, target = [tq.QuantizationSimModel(net, self.x, base_config_file=config).model
                                  for _ in range(2)]
                with source[0].calibration_context():
                    source(self.x)
                stage = str(self.root / "stage.json")
                save_quantizer_encodings(source, stage)
                load_quantizer_encodings(target, stage, allow_overwrite=True, skip_if_not_found=False)
                before = target(self.x)[0]
                source[0].reset_calibration()
                with source[0].calibration_context():
                    source(self.x * 17)
                native = str(self.root / "native.json")
                source[0].export_quant_params(native)
                target[0].load_quant_params(native)
                self.assertFalse(torch.equal(before, target(self.x)[0]))
                torch.testing.assert_close(target(self.x), source(self.x), atol=0, rtol=0)

    def test_removed_bias_keys(self):
        from aimet_common.rx_config import QuantizationRules

        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            for old in ("bias_ih", "bias_hh", "bw", "br"):
                with self.subTest(kind=kind, old=old):
                    path = self.config(kind, [])
                    point = {"operator_config": {old: {"bitwidth": 8}}}
                    doc = json.loads(path.read_text())
                    doc[kind + "_config"] = point
                    path.write_text(json.dumps(doc))
                    with self.assertRaisesRegex(ValueError, r"operator_config\.bias"):
                        QuantizationRules(path)
                    nodes = self.root / "nodes.json"
                    nodes.write_text(json.dumps({"layer_name_config": {"0": point}}))
                    with self.assertRaisesRegex(ValueError, r"operator_config\.bias"):
                        QuantizationRules(self.config(kind, []), nodes)
                    for standalone in ({kind + "_config": point}, doc):
                        path.write_text(json.dumps(standalone))
                        with self.assertRaisesRegex(ValueError, r"operator_config\.bias"):
                            cell(3, 2).load_bitwidth_config(str(path))

    def test_shared_bias_config_and_packed_reload(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            for disabled in ([], ["output"]):
                with self.subTest(kind=kind, disabled=disabled):
                    path = self.config(kind, disabled, align=False)
                    doc = json.loads(path.read_text())
                    doc[kind + "_config"]["operator_config"].update(
                        bias={"bitwidth": 16, "granularity": "per_gate"},
                        weight_ih={"bitwidth": 8}, weight_hh={"bitwidth": 16})
                    path.write_text(json.dumps(doc))
                    net = torch.nn.Sequential(cell(3, 2, batch_first=True, bidirectional=True)).to(self.device).eval()

                    def make():
                        return tq.QuantizationSimModel(net, self.x, base_config_file=path).model

                    model = make()
                    with model[0].calibration_context():
                        model(self.x)
                    saved = self.root / "packed.json"
                    stage = save_quantizer_encodings(model, str(saved))
                    params = stage["param_encodings"]
                    self.assertEqual(set(params), {"0.weight_ih.weight", "0.weight_hh.weight", "0.bias"})
                    self.assertEqual(params["0.bias"]["dtype"], "INT16")
                    self.assertEqual(params["0.weight_ih.weight"]["dtype"], "INT8")
                    self.assertEqual(params["0.weight_hh.weight"]["dtype"], "INT16")
                    fresh = make()
                    load_quantizer_encodings(fresh, str(saved), skip_if_not_found=False, allow_overwrite=True)
                    torch.testing.assert_close(fresh(self.x), model(self.x), atol=0, rtol=0)
                    exported = fresh[0].export_quant_params_to_aimet_format({}, module_name="0")
                    self.assertEqual(exported["param_encodings"], params)
                    if disabled:
                        fresh[0].enable_po2()
                        rec = save_quantizer_encodings(fresh, str(saved))["param_encodings"]
                        self.assertTrue(np.all(np.frexp(rec["0.bias"]["scale"])[0] == .5))
                    params["0.bias_ih"] = params.pop("0.bias")
                    with self.assertRaisesRegex(ValueError, "packed .bias"):
                        fresh[0].load_quant_params_from_aimet_format(stage, module_name="0")

    def test_shared_bias_override_and_standalone(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                path = self.config(kind, [], align=False)
                doc = json.loads(path.read_text())
                doc["op_type"]["Gemm"] = {"params": {"bias": {"bitwidth": 12}}}
                doc[kind + "_config"]["operator_config"]["bias"] = {"granularity": "per_gate"}
                path.write_text(json.dumps(doc))
                direct = cell(3, 2)
                direct.load_bitwidth_config(str(path))
                net = torch.nn.Sequential(cell(3, 2, batch_first=True)).to(self.device).eval()
                sim = tq.QuantizationSimModel(net, self.x, base_config_file=path)
                for role in ("bias_ih", "bias_hh"):
                    for m in (direct, sim.model[0]):
                        self.assertEqual(m.get_quant_config(role)["bitwidth"], 12)
                nodes = self.root / "override.json"
                nodes.write_text(json.dumps({"layer_name_config": {
                    "0": {"operator_config": {"bias": {"bitwidth": 16}}}}}))
                tq.apply_node_override_config(sim, nodes)
                for role in ("bias_ih", "bias_hh"):
                    self.assertEqual(sim.model[0].get_quant_config(role)["bitwidth"], 16)
                path.write_text(json.dumps({kind + "_config": {
                    "operator_config": {"bias": {"bitwidth": 14}}}}))
                direct.load_bitwidth_config(str(path))
                for role in ("bias_ih", "bias_hh"):
                    self.assertEqual(direct.get_quant_config(role)["bitwidth"], 14)

    def test_invalid_grids_do_not_replace_loaded_state(self):
        for kind, cell in (("GRU", QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                net = torch.nn.Sequential(cell(3, 2, batch_first=True)).to(self.device).eval()
                m = tq.QuantizationSimModel(net, self.x, base_config_file=self.config(
                    kind, ["new_gate_output" if kind == "GRU" else "cell_tanh_output"])).model[0]
                with m.calibration_context():
                    m(self.x)
                doc = m.export_quant_params_to_aimet_format({}, module_name="0", for_onnx=False)
                m.load_quant_params_from_aimet_format(doc, module_name="0")
                before = m(self.x)
                for corruption in ("summary", "channels", "missing"):
                    bad = json.loads(json.dumps(doc))
                    entry = bad["activation_encodings"]["0"]
                    if corruption == "summary":
                        entry["output"] = entry["input"]
                    elif corruption == "channels":
                        weight = bad["param_encodings"]["0.weight_ih.weight"]
                        for key in ("scale", "zero_point", "real_min", "real_max", "n"):
                            weight[key] = weight[key][:2]
                    else:
                        del entry["internal_ops"]["weight_hh_linear"]
                    with self.assertRaises(ValueError):
                        m.load_quant_params_from_aimet_format(bad, module_name="0")
                    torch.testing.assert_close(m(self.x), before, atol=0, rtol=0)

    def test_onnx(self):
        for graph, kind, gate in ((gru_graph, "GRU", "new_gate_input"), (lstm_graph, "LSTM", "cell_state"),
                                  (gru_graph, "GRU", "output"), (lstm_graph, "LSTM", "output")):
            with self.subTest(kind=kind, gate=gate):
                model, feeds = graph(directions=1)
                config = self.config(kind, [gate], align=False)
                doc = json.loads(config.read_text())
                doc[kind + "_config"]["operator_config"]["bias"] = {"bitwidth": 16}
                config.write_text(json.dumps(doc))
                s = oq.QuantizationSimModel(model, feeds, base_config_file=config, providers=self.providers)
                oq.compute_encodings(s, [feeds])
                expected = s.session.run(None, feeds)
                art = oq.export_onnx_json(s, self.root, kind)
                data = json.loads(art["encodings"].read_text())
                node = "user/" + kind.lower()
                record = data["activation_encodings"][node]
                exported = onnx.load(art["onnx"])
                recurrent, = [n for n in exported.graph.node if n.op_type == kind]
                self.assertEqual(set(data["param_encodings"]), set(recurrent.input[1:4]))
                self.assertEqual(data["param_encodings"][recurrent.input[3]]["dtype"], "INT16")
                self.assertNotIn("disabled_points", record)
                self.assertEqual([n.op_type for n in exported.graph.node].count(kind), 1)
                self.assertNotIn(gate, record["internal_ops"])
                if gate == "output":
                    self.assertEqual(record[gate], {})
                    self.assertIn("linear_hh_input", record["internal_ops"])
                    self.assertIn("weight_ih_linear", record["internal_ops"])
                    self.assertIn("weight_hh_linear", record["internal_ops"])
                fresh = load_onnx_ptq_artifacts(art, feeds, providers=self.providers)
                for a, b in zip(expected, fresh.session.run(None, feeds)):
                    np.testing.assert_array_equal(a, b)
