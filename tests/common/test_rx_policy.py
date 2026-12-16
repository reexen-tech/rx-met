"""Shared whole-model configuration and migration rules."""

import json
import re
from pathlib import Path
import unittest

from aimet_common.rx_config import QuantizationRules, effective_config


class PolicyTest(unittest.TestCase):
    def test_documented_rules_load(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual({p.name for p in (root / "examples/config").glob("*.json")},
                         {"base_config.json", "node_override_config.json"})
        examples = set()
        for name in ("Quant_config.md", "Quant_operators.md", "TE_VE_quantization_plan.md"):
            guide = (root / "docs" / name).read_text(encoding="utf-8")
            for block in re.findall(r"```json\n(.*?)\n```", guide, re.DOTALL):
                with self.subTest(guide=name, block=block):
                    doc = json.loads(block)
                    if "layer_name_config" in doc:
                        rules = QuantizationRules({}, doc)
                    elif set(doc) == {"quantization_config"}:
                        rules = QuantizationRules({"GRU_config": doc, "LSTM_config": doc})
                    else:
                        rules = QuantizationRules(doc)
                        if set(doc) == {"op_type"}:
                            examples.update(doc["op_type"])
                        for kind in ("GRU", "LSTM"):
                            if kind + "_config" in doc:
                                rules.recurrent.for_node(kind, "example")
                                examples.add(kind)
                    self.assertEqual(rules.diagnostics.messages, [])
        self.assertTrue({"Conv", "Gemm", "MatMul", "Add", "Mul", "Sigmoid", "Tanh", "GRU", "LSTM"} <= examples)

    def test_public_config_matches_expanded_fixture(self):
        root = Path(__file__).resolve().parents[2] / "examples/config"
        fixture = Path(__file__).resolve().parents[1] / "fixtures/quantization/full_rules.json"
        for nodes in (None, root / "node_override_config.json"):
            short = QuantizationRules(root / "base_config.json", nodes)
            expanded = json.loads(fixture.read_text())
            # Compare sparse and expanded rules under the same user-selected policy.
            expanded["defaults"]["calibration"] = short.base["defaults"]["calibration"]
            expanded["op_group"] = short.base.get("op_group", {})
            full = QuantizationRules(expanded, nodes)
            self.assertEqual(effective_config(short), effective_config(full))
            self.assertEqual(short.backend, full.backend)
            self.assertEqual(short.op_groups, full.op_groups)
            for op in ("Conv", "Add", "BatchNormalization", "Gemm", "Sigmoid", "Tanh", "Mul"):
                roles = ("weight", "bias") if op in ("Conv", "Gemm") else ()
                a, b = [rules.resolve("op", op, ["data"], roles) for rules in (short, full)]
                self.assertEqual((a.inputs, a.output, a.params), (b.inputs, b.output, b.params))
            for kind in ("GRU", "LSTM"):
                for name in ("rnn", kind.lower() + "s.0"):
                    self.assertEqual(short.recurrent.for_node(kind, name), full.recurrent.for_node(kind, name))

    def test_native_missing_blocks_and_null_leaves_are_equivalent(self):
        base = {
            "defaults": {"activations": {"input_bitwidth": 7, "output_bitwidth": 11, "input_signed": False},
                         "params": {"weight": {"bitwidth": 6, "per_channel_quantization": False}},
                         "power_of_2": {"enabled": False, "method": "round", "tolerance": 0}},
            "op_type": {"common": "说明", "Gemm": {"params": {"weight": {"bitwidth": 5}}},
                        "Sigmoid": {"input_bitwidth": [13], "output_signed": False}},
        }
        nodes = {"layer_name_config": {"rnn": {"operator_config": {
            "weight_ih": {"bitwidth": 16}, "output": {"bitwidth": None}}}}}
        for kind in ("GRU", "LSTM"):
            key = kind + "_config"
            sections = [
                {}, {key: {}}, {key: {"operator_config": {"input": {}}}},
                {key: {"quantization_config": {"power_of_2": {"enabled": None, "tolerance": None}},
                       "operator_config": {"input": {"signed": None}, "weight_ih": {"granularity": None},
                                           "output": {"bitwidth": None}}}},
            ]
            expected = QuantizationRules(base, nodes).recurrent.for_node(kind, "rnn")
            for section in sections:
                rules = QuantizationRules({**base, **section}, nodes)
                self.assertEqual(rules.recurrent.for_node(kind, "rnn"), expected)
                snap = rules.recurrent.snapshot()
                restored = QuantizationRules(snap["base"], snap["nodes"])
                self.assertEqual(restored.recurrent.for_node(kind, "rnn"), expected)
            self.assertEqual(expected["quantization_config"],
                             {"scale_mode": "affine", "po2_method": "round", "po2_tolerance": 0})
            pts = expected["operator_config"]
            self.assertEqual(pts["input"], {"bitwidth": 7, "is_unsigned": True})
            self.assertEqual(pts["output"]["bitwidth"], 11)
            self.assertEqual(pts["weight_ih"]["bitwidth"], 16)
            self.assertEqual(pts["weight_hh"]["bitwidth"], 5)
            if kind == "LSTM":
                self.assertEqual(pts["cell_state"], {"bitwidth": 11})
            else:
                self.assertNotIn("cell_state", pts)
            gate = "reset" if kind == "GRU" else "forget"
            self.assertEqual(pts[gate + "_gate_input"]["bitwidth"], 13)
            self.assertTrue(pts[gate + "_gate_output"]["is_unsigned"])
            self.assertEqual(QuantizationRules().recurrent.for_node(kind, "rnn"), {})

    def test_cell_state_inherits_format_but_not_hidden_output_overrides(self):
        base = {"defaults": {"activations": {"output_bitwidth": 12, "output_signed": False,
                                             "output_symmetric": False}},
                "op_type": {"LSTM": {"output_bitwidth": 9}}}
        nodes = {"layer_name_config": {"lstm.*": {"operator_config": {"cell_state": {"bitwidth": 16}}}}}
        for point in (None, {"bitwidth": None, "signed": None, "is_symmetric": None}, {"signed": True}):
            if point:
                base["LSTM_config"] = {"operator_config": {"cell_state": point}}
            rules = QuantizationRules(base, nodes).recurrent
            pts = rules.for_node("LSTM", "other")["operator_config"]
            self.assertEqual(pts["output"]["bitwidth"], 9)
            self.assertEqual(pts["cell_state"], {"bitwidth": 12, "is_unsigned": not (point or {}).get("signed"),
                                                 "is_symmetric": False})
            self.assertEqual(rules.for_node("LSTM", "lstm.0")["operator_config"]["cell_state"]["bitwidth"], 16)
            self.assertEqual(rules.node_sources["other"]["cell_state"]["bitwidth"],
                             "defaults.activations.output_bitwidth")
            self.assertIn("JSON2.layer_name_config", rules.node_sources["lstm.0"]["cell_state"]["bitwidth"])

    def test_explicit_native_fields_take_precedence_over_inherited_values(self):
        rules = QuantizationRules({
            "defaults": {"params": {"weight": {"bitwidth": 8, "signed": True}}},
            "GRU_config": {"operator_config": {"W": {"bitwidth": 9, "is_unsigned": True}}},
        }, {"GRU_config": {"operator_config": {"weight_hh": {"bitwidth": 12}}}})
        points = rules.recurrent.for_node("GRU", "rnn")["operator_config"]
        self.assertEqual(points["weight_ih"], {"bitwidth": 9, "is_unsigned": True})
        self.assertEqual(points["weight_hh"], {"bitwidth": 12, "is_unsigned": False})

    def test_precedence_and_aliases(self):
        rules = QuantizationRules({
            "calibration": {"scheme": "tf", "percentile_value": 95},
            "defaults": {"calibration": {"method": "min_max", "percentile": None},
                         "power_of_2": {"enabled": False, "method": None, "tolerance": 0},
                         "bias_alignment": {"enabled": None}},
        })
        policy = effective_config(rules)
        self.assertEqual(policy["calibration"], {"method": "min_max", "percentile_value": 95})
        self.assertEqual(policy["power_of_2"], {"enabled": False, "method": "cover_range", "tolerance": 0})
        self.assertEqual(policy["bias_alignment"], {"enabled": True, "bitwidth": 32})
        explicit = effective_config(rules, enable_po2=True, align_bias_scale=False, quant_scheme="tf_enhanced")
        self.assertTrue(explicit["power_of_2"]["enabled"])
        self.assertFalse(explicit["bias_alignment"]["enabled"])
        self.assertEqual(explicit["calibration"]["method"], "tf_enhanced")

    def test_percentile_alias_and_conflict(self):
        for options in ({"percentile": 93}, {"percentile_value": 93},
                        {"percentile_value": None, "percentile": 93},
                        {"percentile_value": 93, "percentile": 93}):
            rules = QuantizationRules({"defaults": {"calibration": options}})
            self.assertEqual(effective_config(rules)["calibration"],
                             {"method": "percentile", "percentile_value": 93})
            self.assertEqual(effective_config(rules, percentile_value=98)["calibration"]["percentile_value"], 98)
        with self.assertRaisesRegex(ValueError, "percentile_value.*冲突"):
            QuantizationRules({"defaults": {"calibration": {"percentile_value": 93, "percentile": 95}}})

    def test_example_explanations_do_not_change_rules(self):
        path = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        rules = QuantizationRules(path, {"layer_name_config": {"common": {"input_bitwidth": 16}}})
        self.assertEqual(effective_config(QuantizationRules())["calibration"],
                         {"method": "percentile", "percentile_value": 99.99})
        calibration = json.loads(path.read_text())["defaults"]["calibration"]
        self.assertEqual(effective_config(rules)["calibration"],
                         {key: calibration[key] for key in ("method", "percentile_value")})
        self.assertIn("common", rules.names)
        self.assertEqual(rules.diagnostics.messages, [])

    def test_native_granularity_aliases(self):
        for value in ("per_tensor", "per_gate", "per_channel"):
            base = {"GRU_config": {"operator_config": {"weight_ih": {"granularity": value}}}}
            old = {"quantization_granularity": value.upper()}
            rules = QuantizationRules(base)
            self.assertEqual(rules.recurrent.for_node("GRU", "rnn")["operator_config"]["weight_ih"], old)
            nodes = {"layer_name_config": {"rnn": {"operator_config": {"weight_ih": {"granularity": value}}}}}
            rules = QuantizationRules({}, nodes)
            self.assertEqual(rules.recurrent.for_node("GRU", "rnn")["operator_config"]["weight_ih"], old)
            self.assertEqual(rules.recurrent.for_node("LSTM", "rnn")["operator_config"]["weight_ih"],
                             {"granularity": value})
        with self.assertRaisesRegex(ValueError, "weight_ih.*冲突"):
            QuantizationRules({"GRU_config": {"operator_config": {"weight_ih": {
                "granularity": "per_tensor", "quantization_granularity": "PER_CHANNEL"
            }}}})

    def test_native_power_of_2(self):
        for kind in ("GRU", "LSTM"):
            with self.subTest(kind=kind):
                policy = {"enabled": True, "method": "round", "tolerance": 0}
                settings = {"power_of_2": policy, "scale_mode": "pot2"}
                base = {kind + "_config": {"quantization_config": settings}}
                nodes = {"layer_name_config": {"layer": {"quantization_config": {
                    "power_of_2": {"enabled": False, "method": None}}}}}
                rules = QuantizationRules(base, nodes)
                self.assertEqual(rules.recurrent.for_node(kind, "layer")["quantization_config"],
                                 {"scale_mode": "affine", "po2_method": "round", "po2_tolerance": 0})
                self.assertEqual(rules.recurrent.for_node(kind, "other")["quantization_config"]["scale_mode"], "pot2")
                policy["enabled"] = False
                with self.assertRaisesRegex(ValueError, "power_of_2.enabled.*scale_mode.*冲突"):
                    QuantizationRules(base)
                del settings["scale_mode"]
                for key, value in (("method", "ceil"), ("tolerance", -1), ("enabled", "False")):
                    settings["power_of_2"] = {"enabled": False, key: value}
                    with self.assertRaisesRegex(ValueError, f"{kind}_config.quantization_config.power_of_2.{key}"):
                        QuantizationRules(base)

    def test_native_ports_inherit_their_computing_operator(self):
        path = Path(__file__).resolve().parents[2] / "examples/config/base_config.json"
        doc = json.loads(path.read_text())
        doc["defaults"]["activations"].update(input_bitwidth=11, output_bitwidth=12)
        types = doc["op_type"]
        types["Gemm"] = {"output_bitwidth": 13}
        types["Sigmoid"].update(input_bitwidth=[15], output_bitwidth=9)
        types["Tanh"] = {"input_bitwidth": 14, "output_signed": True}
        types["Mul"] = {"output_bitwidth": 7}
        rules = QuantizationRules(doc)
        for kind in ("GRU", "LSTM"):
            pts = rules.recurrent.for_node(kind, "rnn")["operator_config"]
            self.assertEqual(pts["input"]["bitwidth"], 11)
            self.assertEqual(pts["output"]["bitwidth"], 12)
            self.assertEqual(pts["weight_ih_linear"]["bitwidth"], 13)
            self.assertEqual(pts["weight_hh_linear"]["bitwidth"], 13)
            gate = "reset" if kind == "GRU" else "forget"
            self.assertEqual(pts[gate + "_gate_input"]["bitwidth"], 15)
            self.assertEqual(pts[gate + "_gate_output"]["bitwidth"], 9)
            self.assertTrue(pts[gate + "_gate_output"]["is_unsigned"])
            gate = "new" if kind == "GRU" else "cell"
            self.assertEqual(pts[gate + "_gate_input"]["bitwidth"], 14)
            self.assertFalse(pts[gate + "_gate_output"]["is_unsigned"])
            if kind == "GRU":
                self.assertEqual(pts["mul_old_contribution"]["bitwidth"], 7)
            else:
                self.assertEqual(pts["cell_tanh_output"]["bitwidth"], 12)
                self.assertEqual(pts["cell_state"]["bitwidth"], 12)

    def test_signed_alias_conflicts_and_node_precedence(self):
        point = {"signed": False, "is_unsigned": True}
        base = {"GRU_config": {"operator_config": {"output": point}}}
        node = {"signed": True}
        nodes = {"layer_name_config": {"gru": {"operator_config": {"output": node}}}}
        rules = QuantizationRules(base, nodes)
        self.assertFalse(rules.recurrent.for_node("GRU", "gru")["operator_config"]["output"]["is_unsigned"])
        self.assertTrue(rules.recurrent.for_node("GRU", "other")["operator_config"]["output"]["is_unsigned"])
        node["is_unsigned"] = True
        with self.assertRaisesRegex(ValueError, "gru.operator_config.output.signed.*冲突"):
            QuantizationRules(base, nodes)
        point["signed"] = True
        with self.assertRaisesRegex(ValueError, "GRU_config.operator_config.output.signed.*冲突"):
            QuantizationRules(base)

    def test_unknown_group_preserves_defaults_and_overrides(self):
        from aimet_common.rx_config import operator_group

        self.assertEqual(operator_group("Conv", groups=4), "UNKNOWN")
        self.assertEqual(operator_group("Conv", groups=4, in_channels=4), "VE")
        self.assertEqual(operator_group("Conv", groups=4, weight_shape=(16, 2, 1, 1)), "TE")
        self.assertEqual(operator_group("Add", domain="vendor"), "UNKNOWN")
        for te in (True, False):
            rules = QuantizationRules({
                "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": False},
                             "params": {"weight": {"is_quantized": False}}},
                "op_group": {"TE": {"is_quantized": te}, "VE": {"is_quantized": not te}},
                "op_type": {"CustomOp": {"output_bitwidth": 13}},
            }, {"layer_name_config": {"custom": {"is_output_quantized": True}}}, operator_types={"CustomOp"})
            with self.assertLogs("rx_met.config", "WARNING") as logs:
                rule = rules.resolve("custom", "CustomOp", ["data"], ["weight", "bias1"])
            self.assertEqual(rule.op_group, "UNKNOWN")
            self.assertTrue(rule.inputs[0]["is_quantized"])
            self.assertTrue(rule.output["is_quantized"])
            self.assertEqual(rule.output["bitwidth"], 13)
            self.assertFalse(rule.params["weight"]["is_quantized"])
            self.assertNotIn("is_quantized", rule.params["bias1"])
            self.assertIn("无法判断 TE/VE", "\n".join(logs.output))

    def test_unknown_node_hint_can_be_used_as_json2(self):
        for name in ('encoder.0.norm', '层/one."bias"', 'literal*?[1]', ''):
            with self.subTest(name=name):
                base = {"defaults": {"activations": {"is_output_quantized": True}}}
                rules = QuantizationRules(base)
                with self.assertLogs("rx_met.config", "WARNING") as logs:
                    rules.resolve(name, "VendorOp", ["data"], ["bias1"], domain="custom")
                hint = json.loads(logs.output[0].split("示例：", 1)[1])
                key = rules.unknown_nodes[name]["json2_key"]
                self.assertEqual(rules.unknown_nodes[name]["params"], ["bias1"])
                self.assertIn(key, hint["layer_name_config"])
                override = rules.with_nodes(hint)
                target = override.resolve(name, "VendorOp", ["data"], ["bias1"], domain="custom")
                self.assertEqual(target.match, key)
                self.assertTrue(target.disabled)
                self.assertFalse(target.params["bias1"]["is_quantized"])
                other = override.resolve("literalOther1", "VendorOp", ["data"], domain="custom")
                self.assertIsNone(other.match)
                self.assertTrue(other.output["is_quantized"])

    def test_node_switch_precedence_and_legacy_alias(self):
        base = {
            "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": True},
                         "params": {"weight": {"is_quantized": True}, "bias": {"is_quantized": False}}},
            "op_group": {"TE": {"is_quantized": False}},
        }

        def resolve(settings):
            rules = QuantizationRules(base, {"layer_name_config": {"fc": settings}})
            return rules.resolve("fc", "Gemm", ["data"], ["weight", "bias"])

        for inherited in ({"is_quantized": None}, {"disable_quantization": False}):
            self.assertEqual(resolve(inherited), resolve({}))
        enabled = resolve({"is_quantized": True, "is_output_quantized": False})
        self.assertTrue(enabled.inputs[0]["is_quantized"])
        self.assertFalse(enabled.output["is_quantized"])
        self.assertTrue(enabled.params["weight"]["is_quantized"])
        self.assertFalse(enabled.params["bias"]["is_quantized"])
        disabled = resolve({"is_quantized": False})
        self.assertTrue(disabled.disabled)
        self.assertTrue(disabled.sources["input"][0]["is_quantized"].endswith(".fc.is_quantized"))
        self.assertEqual(disabled, resolve({"disable_quantization": True}))
        self.assertEqual(disabled, resolve({"disable_quantization": True, "is_quantized": False}))
        for value in (True, False):
            with self.assertRaisesRegex(ValueError, "fc.is_quantized.*disable_quantization.*冲突"):
                resolve({"is_quantized": value, "disable_quantization": value})
        with self.assertRaisesRegex(ValueError, "fc.is_quantized"):
            resolve({"is_quantized": False, "params": {"bias": {"is_quantized": True}}})
        with self.assertRaisesRegex(ValueError, "fc.is_quantized"):
            resolve({"is_quantized": "False"})

    def test_native_node_switch_matches_nested_setting(self):
        for kind in ("GRU", "LSTM"):
            for flag in (False, True):
                config = {"is_quantized": flag}
                nodes = {"layer_name_config": {"rnn": config}}
                rules = QuantizationRules({}, nodes)
                actual = rules.recurrent.for_node(kind, "rnn")["quantization_config"]["use_quantization"]
                self.assertEqual(actual, flag)
                config["quantization_config"] = {"is_quantized": not flag}
                with self.assertRaisesRegex(ValueError, "rnn.is_quantized.*冲突"):
                    QuantizationRules({}, nodes)

    def test_group_precedence(self):
        base = {
            "defaults": {"activations": {"is_input_quantized": True, "is_output_quantized": True},
                         "params": {"weight": {"is_quantized": True}, "bias": {"is_quantized": False}}},
            "op_group": {"TE": {"is_quantized": False}, "VE": {"is_quantized": True}},
            "op_type": {"Gemm": {"is_output_quantized": True}},
        }
        nodes = {"layer_name_config": {"fc": {"params": {"weight": {"is_quantized": True}}}}}
        rules = QuantizationRules(base, nodes)
        fc = rules.resolve("fc", "Gemm", ["data"], ["weight", "bias"])
        self.assertFalse(fc.inputs[0]["is_quantized"])
        self.assertEqual(fc.sources["input"][0]["is_quantized"], "JSON1.op_group.TE.is_quantized")
        self.assertTrue(fc.output["is_quantized"])
        self.assertTrue(fc.params["weight"]["is_quantized"])
        self.assertFalse(fc.params["bias"]["is_quantized"])
        for op in ("Gemm", "Linear", "MatMul"):
            self.assertEqual(rules.resolve("n", op, ["data"]).op_group, "TE")
        for op in ("Sigmoid", "Add", "Mul", "Tanh"):
            self.assertEqual(rules.resolve("n", op, ["data"]).op_group, "VE")
        for flag in (True, None):
            base["op_group"]["TE"]["is_quantized"] = flag
            layer = QuantizationRules(base).resolve("n", "Conv", ["data"], ["bias"])
            self.assertFalse(layer.params["bias"]["is_quantized"])
            self.assertTrue(layer.inputs[0]["is_quantized"])
        for invalid in ({"GPU": {}}, {"TE": {"enabled": True}}, {"VE": {"is_quantized": 0}}):
            with self.assertRaisesRegex(ValueError, "op_group"):
                QuantizationRules({"op_group": invalid})

    def test_native_switch_is_independent_of_groups(self):
        for kind in ("GRU", "LSTM"):
            switch = {"is_quantized": True}
            base = {kind + "_config": {"quantization_config": switch},
                    "op_group": {k: {"is_quantized": False} for k in ("TE", "VE")}}
            nodes = {"layer_name_config": {"rnn": {"quantization_config": {"is_quantized": False}}}}
            rules = QuantizationRules(base, nodes)
            self.assertTrue(rules.recurrent.for_node(kind, "other")["quantization_config"]["use_quantization"])
            self.assertFalse(rules.recurrent.for_node(kind, "rnn")["quantization_config"]["use_quantization"])
            switch["use_quantization"] = False
            with self.assertRaisesRegex(ValueError, "is_quantized.*use_quantization.*冲突"):
                QuantizationRules(base)

    def test_invalid_and_misplaced_options(self):
        for section, key, value in (
            ("calibration", "method", "invalid"), ("calibration", "percentile", 49),
            ("calibration", "percentile_value", 101),
            ("power_of_2", "enabled", "False"), ("power_of_2", "tolerance", float("nan")),
            ("bias_alignment", "bitwidth", True), ("bias_alignment", "enabled", 1),
        ):
            with self.subTest(key=key):
                block = {} if section == "calibration" else {"enabled": False}
                block[key] = value
                with self.assertRaisesRegex(ValueError, f"defaults.{section}.{key}"):
                    QuantizationRules({"defaults": {section: block}})
        with self.assertRaisesRegex(ValueError, "calibration.scheme.*defaults.calibration.method"):
            QuantizationRules({"calibration": {"scheme": "tf"}, "defaults": {"calibration": {"method": "percentile"}}})
        with self.assertRaisesRegex(ValueError, "op_type.Conv.*defaults.bias_alignment"):
            QuantizationRules({"op_type": {"Conv": {"bias_alignment": {}}}})
        with self.assertRaisesRegex(ValueError, "layer_name_config.conv.*defaults.power_of_2"):
            QuantizationRules({}, {"layer_name_config": {"conv": {"power_of_2": {}}}})
