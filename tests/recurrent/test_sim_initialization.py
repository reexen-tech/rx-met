"""QuantSim initializes native recurrent quantization without a stage JSON."""

import builtins
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import onnx
import torch
from torch import nn
import quant_gru
import _quant_lstm
from quant_lstm import QuantLSTM

from aimet_common.defs import QuantizationDataType
from aimet_torch.model_preparer import prepare_model
from aimet_torch.rx_export.export_onnx_json import export_onnx_json
from aimet_torch.staged_quantization_utils import save_quantizer_encodings
from aimet_torch.utils_rx import apply_mixed_precision_bitwidth
from aimet_torch.v2.quantsim import QuantizationSimModel

from tests.support.paths import REPO_ROOT


CONFIG = REPO_ROOT / "examples/config/base_config.json"


class RecurrentModel(nn.Module):
    def __init__(self, operator_type, bidirectional=False, head_bias=True):
        super().__init__()
        self.rnn = operator_type(3, 4, batch_first=True, bidirectional=bidirectional)
        self.head = nn.Linear(8 if bidirectional else 4, 2, bias=head_bias)

    def forward(self, x):
        output, _ = self.rnn(x)
        return self.head(output)


class NativeRecurrentSimInitializationTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        temporary = tempfile.TemporaryDirectory(prefix="recurrent-sim-initialization-")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def fixture(self, kind, *, bidirectional=False, head_bias=True, config_file=str(CONFIG), **kwargs):
        if kind == "GRU":
            operator_type = quant_gru.QuantGRU
            cpu_only = quant_gru._CPU_ONLY
        else:
            operator_type = QuantLSTM
            cpu_only = not getattr(_quant_lstm, "supports_cuda", True)
        if not cpu_only and not torch.cuda.is_available():
            self.skipTest(f"{kind} execution requires a CPU wheel or CUDA")
        device = "cpu" if cpu_only else "cuda"
        x = torch.randn(2, 5, 3, device=device) * .3 + .15
        model = RecurrentModel(operator_type, bidirectional, head_bias).to(device).eval()
        self.assertFalse(model.rnn.use_quantization)
        prepared = prepare_model(model)
        self.assertFalse(prepared.rnn.use_quantization)
        with torch.no_grad():
            baseline = prepared(x)
        sim = QuantizationSimModel(
            prepared, x, quant_scheme="tf", config_file=config_file, **kwargs,
        )
        return sim, prepared, x, baseline

    def native_forward(self, kind):
        if kind == "GRU":
            owner, name = quant_gru.gru_ops, "forward_quant_float_storage"
        else:
            owner, name = _quant_lstm, "lstm_forward_quantized"
        return patch.object(owner, name, wraps=getattr(owner, name))

    def apply_config(self, sim, document):
        path = self.directory / "stage.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        apply_mixed_precision_bitwidth(sim.model, str(path), verbose=False)

    def test_native_switch_overrides_with_both_ordinary_groups_off(self):
        path = self.directory / "native-switch.json"
        for kind, operator in (("GRU", quant_gru.QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                path.write_text(json.dumps({
                    "op_group": {"TE": {"is_quantized": False}, "VE": {"is_quantized": False}},
                    kind + "_config": {"quantization_config": {"is_quantized": True}},
                }))
                module = operator(3, 4, batch_first=True)
                module.load_bitwidth_config(path)
                self.assertTrue(module.use_quantization)
                sim, _, x, _ = self.fixture(kind, config_file=path)
                self.assertTrue(sim.model.rnn.use_quantization)
                self.assertIsNone(sim.model.head.param_quantizers["weight"])
                self.apply_config(sim, {"layer_name_config": {"rnn": {"quantization_config": {"is_quantized": False}}}})
                self.assertFalse(sim.model.rnn.use_quantization)
                sim.compute_encodings(lambda model: model(x))
                self.assertTrue(torch.isfinite(sim.model(x)).all())

    def test_standalone_inherits_without_native_sections(self):
        path = self.directory / "defaults.json"
        path.write_text(json.dumps({
            "defaults": {"activations": {"input_bitwidth": 10, "output_bitwidth": 12},
                         "params": {"weight": {"bitwidth": 6}},
                         "power_of_2": {"enabled": True, "method": "round", "tolerance": 0}},
            "op_type": {"Gemm": {"output_bitwidth": 11}},
        }))
        for operator in (quant_gru.QuantGRU, QuantLSTM):
            module = operator(3, 4, batch_first=True)
            module.load_bitwidth_config(path)
            for point, bits in (("input", 10), ("output", 12), ("weight_ih", 6), ("weight_hh_linear", 11)):
                self.assertEqual(module.get_quant_config(point)["bitwidth"], bits)
            self.assertEqual((module.po2_method, module.po2_tolerance), ("round", 0))
            if operator is QuantLSTM:
                self.assertEqual(module.get_quant_config()["scale_mode"], "pot2")
            else:
                self.assertTrue(module.use_po2_scale)

    def test_standalone_native_power_of_2_switch(self):
        path = self.directory / "native.json"
        for kind, operator in (("GRU", quant_gru.QuantGRU), ("LSTM", QuantLSTM)):
            for enabled in (False, True):
                with self.subTest(kind=kind, enabled=enabled):
                    module = operator(3, 4, batch_first=True)
                    config = {"use_quantization": True, "power_of_2": {
                        "enabled": enabled, "method": "round", "tolerance": 0}}
                    path.write_text(json.dumps({kind + "_config": {"quantization_config": config}}))
                    module.load_bitwidth_config(path)
                    actual = module.use_po2_scale if kind == "GRU" else module.get_quant_config()["scale_mode"] == "pot2"
                    self.assertEqual(actual, enabled)
                    self.assertEqual((module.po2_method, module.po2_tolerance), ("round", 0))

    def test_standalone_loaders_accept_unified_and_legacy_configs(self):
        original_import = builtins.__import__

        def without_rx_met(name, *args, **kwargs):
            if name.split(".")[0] in {"aimet_common", "aimet_onnx", "aimet_torch"}:
                raise ModuleNotFoundError(name=name)
            return original_import(name, *args, **kwargs)

        for kind, operator in (("GRU", quant_gru.QuantGRU), ("LSTM", QuantLSTM)):
            with self.subTest(kind=kind):
                module = operator(3, 4, batch_first=True)
                path = self.directory / "native.json"
                section = {
                    "quantization_config": {"use_quantization": True, "scale_mode": "pot2",
                                            "po2_method": "round"},
                    "operator_config": {"output": {"bitwidth": 12}},
                }
                path.write_text(json.dumps({kind + "_config": section}))
                module.load_bitwidth_config(path)
                self.assertTrue(module.use_quantization)
                self.assertEqual(module.po2_method, "round")
                self.assertEqual(module.get_quant_config("output")["bitwidth"], 12)
                if kind == "GRU":
                    legacy = {"default_config": {"disable_quantization": False, "use_po2_scale": True,
                                                 "po2_method": "round"},
                              "operator_config": section["operator_config"]}
                    self.assertTrue(module.use_po2_scale)
                else:
                    legacy = {"use_quantization": True,
                              "quant_config": {"schema_version": 1, "scale_mode": "pot2", "po2_method": "round",
                                               "operators": section["operator_config"]}}
                    self.assertEqual(module.get_quant_config()["scale_mode"], "pot2")
                path.write_text(json.dumps({kind + "_config": legacy}))
                with self.assertWarns(FutureWarning):
                    module.load_bitwidth_config(path)
                self.assertTrue(module.use_quantization)
                self.assertEqual(module.get_quant_config("output")["bitwidth"], 12)
                path.write_text(json.dumps({kind + "_config": {
                    **legacy, "quantization_config": {"use_quantization": False},
                }}))
                with self.assertWarns(FutureWarning), self.assertRaisesRegex(ValueError, "Conflicting"):
                    module.load_bitwidth_config(path)
                self.assertTrue(module.use_quantization)
                self.assertEqual(module.get_quant_config("output")["bitwidth"], 12)

                with patch("builtins.__import__", side_effect=without_rx_met):
                    enabled, apply = module.prepare_rx_config({
                        "quantization_config": {"use_quantization": False},
                        "operator_config": {"output": {"bitwidth": 10}},
                    }, "rnn")
                    self.assertFalse(enabled)
                    self.assertTrue(module.use_quantization)
                    self.assertEqual(module.get_quant_config("output")["bitwidth"], 12)
                    apply()
                self.assertFalse(module.use_quantization)
                self.assertEqual(module.get_quant_config("output")["bitwidth"], 10)

    def test_standalone_gru_merges_point_aliases_before_applying_settings(self):
        original_import = builtins.__import__

        def without_rx(name, *args, **kwargs):
            if name.split(".")[0] in {"aimet_common", "aimet_onnx", "aimet_torch"}:
                raise ModuleNotFoundError(name=name)
            return original_import(name, *args, **kwargs)

        module = quant_gru.QuantGRU(3, 4, batch_first=True)
        path = self.directory / "aliases.json"
        section = {"default_config": {"disable_quantization": False}}
        original = module.use_quantization, dict(module.get_quant_config("weight_ih"))
        with patch("builtins.__import__", side_effect=without_rx):
            for alias_width, canonical, expected in (
                (8, {"bitwidth": 16}, None),
                (16, {"bitwidth": 16}, (16, 2)),
                (16, {"quantization_granularity": "PER_TENSOR"}, (16, 0)),
            ):
                with self.subTest(alias_width=alias_width, canonical=canonical):
                    section["operator_config"] = {"W": {"bitwidth": alias_width},
                                                  "weight_ih": canonical}
                    path.write_text(json.dumps({"GRU_config": section}))
                    with self.assertWarnsRegex(FutureWarning, "deprecated"):
                        if expected is None:
                            with self.assertRaisesRegex(ValueError, r"Conflicting.*weight_ih\.bitwidth"):
                                module.load_bitwidth_config(path)
                            self.assertEqual((module.use_quantization, module.get_quant_config("weight_ih")),
                                             original)
                        else:
                            module.load_bitwidth_config(path)
                            self.assertTrue(module.use_quantization)
                            self.assertEqual((module.get_quant_config("weight_ih")["bitwidth"],
                                              module._bitwidth_config.W_granularity_), expected)

    def test_json1_only_and_builtin_defaults_quantize_and_export_native_layers(self):
        cases = (
            ("builtin_default", None, False),
            ("json1", str(CONFIG), False),
            ("json1", str(CONFIG), True),
        )
        for kind in ("GRU", "LSTM"):
            for config_name, config_file, bidirectional in cases:
                with self.subTest(kind=kind, config=config_name, bidirectional=bidirectional):
                    sim, original, x, baseline = self.fixture(
                        # Built-in defaults leave ordinary bias unquantized;
                        # omit it from this compiler-export fixture.
                        kind, bidirectional=bidirectional, head_bias=config_file is not None,
                        config_file=config_file,
                    )
                    native = sim.model.rnn
                    self.assertTrue(native.use_quantization)
                    self.assertFalse(native.is_calibrated())
                    self.assertTrue(all(q is None for q in native.input_quantizers))
                    self.assertTrue(all(q is None for q in native.output_quantizers))
                    self.assertTrue(all(q is None for q in native.param_quantizers.values()))

                    sim.compute_encodings(lambda model: model(x))
                    self.assertTrue(native.is_calibrated())
                    self.assertFalse(native.calibrating)
                    self.assertTrue(sim.model.head.param_quantizers["weight"].is_initialized())
                    with torch.no_grad(), self.native_forward(kind) as forward:
                        result = sim.model(x)
                    self.assertEqual(forward.call_count, 2 if bidirectional else 1)
                    self.assertTrue(torch.isfinite(result).all())
                    self.assertFalse(original.rnn.use_quantization)
                    self.assertFalse(original.rnn.is_calibrated())
                    with torch.no_grad():
                        torch.testing.assert_close(original(x), baseline, rtol=0, atol=0)

                    prefix = f"{kind.lower()}_{config_name}_{'bi' if bidirectional else 'uni'}"
                    graph_path, encodings_path = export_onnx_json(
                        sim, str(self.directory), prefix, tuple(x.shape),
                    )
                    graph = onnx.load(graph_path)
                    onnx.checker.check_model(graph)
                    self.assertEqual(sum(node.op_type == kind for node in graph.graph.node), 1)
                    document = json.loads(Path(encodings_path).read_text(encoding="utf-8"))
                    self.assertNotIn("rnn", document.get("excluded_layers", []))
                    entry = document["activation_encodings"]["rnn"]
                    self.assertTrue(entry["internal_ops"])
                    self.assertEqual(bool(entry.get("internal_ops_reverse")), bidirectional)
                    self.assertTrue(any(name.startswith("rnn.") for name in document["param_encodings"]))

    def test_stage_overrides_and_sparse_configs_survive_recalibration(self):
        for kind in ("GRU", "LSTM"):
            for enabled in (True, False):
                with self.subTest(kind=kind, enabled=enabled):
                    path = self.directory / 'recurrent-rules.json'
                    path.write_text(json.dumps({
                        "GRU_config": {"quantization_config": {"use_quantization": enabled}},
                        "LSTM_config": {"quantization_config": {"use_quantization": enabled}},
                    }))
                    sim, _, x, _ = self.fixture(kind, config_file=path)
                    for document in (
                        {},
                        {"GRU_config": {}, "LSTM_config": {}},
                        {
                            "GRU_config": {"operator_config": {"input": {"bitwidth": 16}}},
                            "LSTM_config": {"quant_config": {
                                "schema_version": 1, "operators": {"input": {"bitwidth": 16}},
                            }},
                        },
                    ):
                        self.apply_config(sim, document)
                        self.assertEqual(sim.model.rnn.use_quantization, enabled)
                    for factor in (1.0, .7):
                        sim.compute_encodings(lambda model: model(x * factor))
                        self.assertEqual(sim.model.rnn.use_quantization, enabled)
                        with torch.no_grad(), self.native_forward(kind) as forward:
                            result = sim.model(x)
                        self.assertEqual(forward.call_count, int(enabled))
                        self.assertTrue(torch.isfinite(result).all())
                    document = save_quantizer_encodings(
                        sim.model, str(self.directory / "encodings.json"), verbose=False,
                    )
                    self.assertEqual("rnn" in document.get("activation_encodings", {}), enabled)

    def test_float_sim_does_not_enable_native_integer_quantization(self):
        for kind in ("GRU", "LSTM"):
            with self.subTest(kind=kind):
                sim, _, x, _ = self.fixture(
                    kind, config_file=None, default_data_type=QuantizationDataType.float,
                    default_output_bw=16, default_param_bw=16,
                )
                self.assertFalse(sim.model.rnn.use_quantization)
                sim.compute_encodings(lambda model: model(x))
                with torch.no_grad(), self.native_forward(kind) as forward:
                    result = sim.model(x)
                self.assertEqual(forward.call_count, 0)
                self.assertFalse(sim.model.rnn.use_quantization)
                self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
