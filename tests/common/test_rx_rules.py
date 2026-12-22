"""Regression cases for the public JSON1/JSON2 contract, without a framework runtime."""

import json
import tempfile
import unittest
from pathlib import Path

from aimet_common.rx_config import QuantizationRules


class PublicRulesTest(unittest.TestCase):
    def test_named_rule_changes_only_its_fields_and_preserves_ports(self):
        base = {
            "defaults": {
                "activations": {"is_input_quantized": "False", "input_bitwidth": 8},
                "params": {
                    "weight": {"is_quantized": "True", "bitwidth": 8},
                    "bias": {"is_quantized": "False", "bitwidth": 16},
                },
            },
            "op_type": {"Add": {"input_bitwidth": [16, None]}},
        }
        rules = QuantizationRules(
            base,
            {
                "layer_name_config": {
                    "one": {"input_bitwidth": [None, 4], "input_signed": [False, None]}
                }
            },
        )
        one = rules.resolve("one", "Add", ["data", "data"], ["weight", "bias"])
        two = rules.resolve("two", "Add", ["data", "data"], ["weight", "bias"])
        self.assertEqual([v["bitwidth"] for v in one.inputs], [16, 4])
        self.assertEqual([v["bitwidth"] for v in two.inputs], [16, 8])
        self.assertFalse(one.inputs[0]["signed"])
        self.assertTrue(all(not v["is_quantized"] for v in one.inputs))
        self.assertEqual(one.params["bias"], {"is_quantized": False, "bitwidth": 16})

    def test_json1_flags_accept_json_booleans(self):
        rules = QuantizationRules({
            "defaults": {
                "activations": {"input_signed": True, "output_symmetric": False},
                "params": {"weight": {"is_quantized": True, "per_channel_quantization": False}},
            },
            "op_type": {"Add": {"is_input_quantized": True, "input_signed": [False, None]}},
            "model_input": {"is_input_quantized": True},
            "model_output": {"is_output_quantized": True},
        })
        node = rules.resolve("add", "Add", ["data", "data"], ["weight"])
        self.assertEqual([port["signed"] for port in node.inputs], [False, True])
        self.assertTrue(all(port["is_quantized"] for port in node.inputs))
        self.assertIs(node.output["is_symmetric"], False)
        self.assertEqual(node.params["weight"], {"is_quantized": True, "per_channel_quantization": False})
        self.assertEqual(rules.backend["model_input"], {"is_input_quantized": "True"})
        self.assertEqual(rules.backend["model_output"], {"is_output_quantized": "True"})

    def test_invalid_values_are_rejected_when_loading_json1(self):
        cases = (
            ({"defaults": {"activations": {"unquantized_input_dtype": "float8"}}},
             r"defaults\.activations\.unquantized_input_dtype.*float8"),
            ({"op_type": {"Conv": {"unquantized_output_dtype": "float8"}}},
             r"op_type\.Conv\.unquantized_output_dtype.*float8"),
            ({"defaults": {"activations": {"is_input_quantized": "enabled"}}},
             r"defaults\.activations\.is_input_quantized.*enabled"),
            ({"op_type": {"Add": {"input_bitwidth": [None, "8"]}}},
             r"op_type\.Add\.input_bitwidth\[1\].*'8'"),
            ({"defaults": {"params": {"weight": {"bitwidth": 33}}}},
             r"defaults\.params\.weight\.bitwidth.*33"),
            ({"defaults": {"activations": []}},
             r"defaults\.activations.*expected an object"),
            ({"model_input": {"is_input_quantized": False}},
             r"model_input\.is_input_quantized.*only true"),
            ({"op_type": {"Conv": {"encoding_constraints": {"min": 0, "max": 0}}}},
             r"op_type\.Conv\.encoding_constraints.*max must exceed min"),
            ({"defaults": {"supported_kernels": [
                {"activation": {"bitwidth": 8, "dtype": "float8"}},
            ]}}, r"defaults\.supported_kernels\[0\]\.activation\.dtype.*float8"),
            ({"GRU_config": {"quantization_config": {"scale_mode": "auto"}}},
             r"GRU_config\.quantization_config\.scale_mode.*auto"),
            ({"LSTM_config": {"operator_config": {"weight_ih": {"granularity": "auto"}}}},
             r"LSTM_config\.operator_config\.weight_ih\.granularity.*auto"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.json"
            for config, message in cases:
                with self.subTest(config=config):
                    path.write_text(json.dumps(config))
                    with self.assertRaisesRegex(ValueError, r"base\.json\." + message):
                        QuantizationRules(path)

    def test_graph_rule_lists_reject_falsy_nonlists_on_load(self):
        for key in ("supergroups", "supergroup_pass_list"):
            for value in ("", False, 0, {}):
                with self.subTest(field=key, value=value):
                    with self.assertRaisesRegex(ValueError, rf"JSON1\.{key}.*expected list"):
                        QuantizationRules({key: value})
            self.assertEqual(QuantizationRules({key: None}).backend[key], [])

    def test_invalid_named_overrides_are_rejected_without_a_graph(self):
        cases = (
            ({"input_bitwidth": [None, "8"]}, r"input_bitwidth\[1\].*'8'"),
            ({"is_output_quantized": "False"}, r"is_output_quantized.*'False'"),
            ({"disable_quantization": True, "params": {"weight": {"is_quantized": True}}},
             r"disable_quantization conflicts"),
            ({"quantization_config": {"po2_method": "nearest"}},
             r"quantization_config\.po2_method.*nearest"),
            ({"operator_config": []}, r"operator_config.*expected an object"),
            ({"operator_config": {"output": {"bitwidth": 0}}},
             r"operator_config\.output\.bitwidth.*0"),
            ({"operator_config": {"weight_hh": {"granularity": "auto"}}},
             r"operator_config\.weight_hh\.granularity.*auto"),
            ({"operator_config": {"output": {"is_unsigned": "False"}}},
             r"operator_config\.output\.is_unsigned.*'False'"),
        )
        for rule, message in cases:
            with self.subTest(rule=rule):
                with self.assertRaisesRegex(ValueError, r"JSON2\.layer_name_config\.unused.*" + message):
                    QuantizationRules(None, {"layer_name_config": {"unused": rule}})

    def test_workflow_options_validate_json_values(self):
        rules = QuantizationRules({
            "calibration": {"scheme": "percentile", "percentile_value": 97},
            "power_of_2": {"method": "round", "tolerance": 0.0},
            "bias_alignment": {"bitwidth": 24},
        })
        self.assertEqual(rules.calibration, {"scheme": "percentile", "percentile_value": 97})
        self.assertEqual(rules.power_of_2, {"method": "round", "tolerance": 0.0})
        self.assertEqual(rules.bias_alignment, {"bitwidth": 24})
        for section, field, value in (
            ("calibration", "scheme", "unknown"),
            ("calibration", "percentile_value", 42),
            ("power_of_2", "method", "unknown"),
            ("power_of_2", "tolerance", -0.1),
            ("bias_alignment", "bitwidth", 33),
        ):
            with self.subTest(section=section, field=field), self.assertRaisesRegex(
                    ValueError, rf"JSON1\.{section}\.{field}"):
                QuantizationRules({section: {field: value}})

    def test_null_floating_dtype_inherits_the_global_setting(self):
        rules = QuantizationRules({
            "defaults": {"activations": {"unquantized_input_dtype": "bfloat16"}},
            "op_type": {"Conv": {"unquantized_input_dtype": None}},
        })
        node = rules.resolve("conv", "Conv", ["data"])
        self.assertEqual(node.inputs[0]["unquantized_dtype"], "bfloat16")

    def test_typos_are_errors_and_empty_exact_rules_still_fall_back(self):
        base = {"defaults": {"activations": {"input_bitwidth": 8}},
                "op_type": {"Add": {"input_bitwdith": 13, "output_bitwidth": 16}}}
        with self.assertRaisesRegex(ValueError, "Add.input_bitwdith.*input_bitwidth"):
            QuantizationRules(base)
        del base["op_type"]["Add"]["input_bitwdith"]
        nodes = {"layer_name_config": {"add0": {"typo": None}, "add*": {"input_bitwidth": 4}}}
        with self.assertRaisesRegex(ValueError, "add0.typo"):
            QuantizationRules(base, nodes)
        nodes["layer_name_config"]["add0"] = {}
        rules = QuantizationRules(base, nodes)
        node = rules.resolve("add0", "Add", ["data", "data"])
        self.assertEqual(node.match, "add*")
        self.assertEqual([v["bitwidth"] for v in node.inputs], [4, 4])
        self.assertEqual(node.output["bitwidth"], 16)
        self.assertEqual(rules.resolve("other", "Add", ["data"]).inputs[0]["bitwidth"], 8)

    def test_null_templates_and_invalid_kernel_settings(self):
        rules = QuantizationRules(
            {
                "defaults": {
                    "supported_kernels": [
                        {
                            "activation": {"bitwidth": None, "dtype": None},
                            "param": {"bitwidth": None, "dtype": None},
                        }
                    ]
                },
                "supergroups": [{"op_list": None}],
            }
        )
        self.assertNotIn("supported_kernels", rules.backend["defaults"])
        self.assertEqual(rules.backend["supergroups"], [])
        for spec, error in (({"dytpe": "int", "bitwidth": 0}, "dytpe.*dtype"),
                            ({"dtype": "int", "bitwidth": 0}, "bitwidth")):
            with self.assertRaisesRegex(ValueError, error):
                QuantizationRules({"defaults": {"supported_kernels": [{"activation": spec}]}})


    def test_retired_strict_symmetric_warns_without_changing_the_grid(self):
        with self.assertLogs("rx_met.config", "WARNING") as log:
            rules = QuantizationRules({
                "defaults": {
                    "strict_symmetric": "True",
                    "activations": {"output_symmetric": "False", "output_bitwidth": 16},
                },
            })
        self.assertIn("JSON1.defaults.strict_symmetric", "\n".join(log.output))
        self.assertEqual(rules.backend["defaults"]["strict_symmetric"], "False")
        output = rules.resolve("fc", "Gemm", ["data"]).output
        self.assertEqual(output["bitwidth"], 16)
        self.assertFalse(output["is_symmetric"])

    def test_native_conflict_is_checked_even_without_instances(self):
        base = {
            "LSTM_config": {
                "quant_config": {"operators": {"cell_state": {"bitwidth": 8}}}
            }
        }
        nodes = {
            "LSTM_config": {
                "quant_config": {"operators": {"cell_state": {"bitwidth": 16}}}
            },
            "layer_name_config": {"rnn": {"use_quantization": False}},
        }
        with self.assertRaisesRegex(
            ValueError, r"Conflicting native settings.*cell_state.bitwidth"
        ):
            QuantizationRules(base, nodes)

    def test_native_sparse_rules_merge_by_leaf_and_expand_external_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "lstm.json"
            file.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "operators": {"weight_ih": {"granularity": "per_gate"}},
                    }
                )
            )
            rules = QuantizationRules(
                {"LSTM_config": {"quant_config": str(file)}},
                {
                    "LSTM_config": {
                        "operator_config": {"weight_ih": {"bitwidth": 8}}
                    },
                    "layer_name_config": {
                        "rnn0": {
                            "operator_config": {"weight_ih": {"bitwidth": 16}}
                        },
                        "rnn2": {"quant_config": str(file)},
                    },
                },
            )
            for name, width in (("rnn0", 16), ("rnn1", 8)):
                settings = rules.recurrent.for_node("LSTM", name)
                self.assertEqual(
                    settings["operator_config"]["weight_ih"],
                    {"granularity": "per_gate", "bitwidth": width},
                )
            referred = rules.recurrent.for_node("LSTM", "rnn2")
            snapshot = rules.recurrent.snapshot()
            file.unlink()
            restored = QuantizationRules(snapshot["base"], snapshot["nodes"])
            self.assertEqual(restored.recurrent.for_node("LSTM", "rnn2"), referred)

    def test_native_legacy_and_unified_settings_compare_after_normalizing(self):
        base = {
            "GRU_config": {
                "quantization_config": {"use_quantization": True, "scale_mode": "pot2"}
            },
            "LSTM_config": {
                "quantization_config": {"use_quantization": False},
                "operator_config": {"cell_state": {"bitwidth": 8}},
            },
        }
        legacy = {
            "GRU_config": {
                "default_config": {"disable_quantization": False, "use_pot2_scale": True}
            },
            "LSTM_config": {
                "use_quantization": False,
                "quant_config": {"schema_version": 1, "operators": {"cell_state": {"bitwidth": 8}}},
            },
        }
        with self.assertLogs("rx_met.config", "WARNING") as log:
            rules = QuantizationRules(base, legacy)
        self.assertIn("deprecated", "\n".join(log.output))
        for kind in ("GRU", "LSTM"):
            self.assertEqual(rules.recurrent.for_node(kind, "rnn"), base[kind + "_config"])
        legacy["GRU_config"]["default_config"]["use_pot2_scale"] = False
        with self.assertRaisesRegex(ValueError, r"Conflicting native settings.*scale_mode"):
            QuantizationRules(base, legacy)
        with self.assertRaisesRegex(ValueError, r"Conflicting native settings.*use_quantization"):
            QuantizationRules({"LSTM_config": {
                "use_quantization": True,
                "quantization_config": {"use_quantization": False},
            }})

    def test_native_unknown_field_rejected_before_matching(self):
        nodes = {"layer_name_config": {
            "rnn0": {"opertor_config": {}}, "rnn*": {"operator_config": {"h": {"bitwidth": 16}}}
        }}
        with self.assertRaisesRegex(ValueError, "opertor_config.*operator_config"):
            QuantizationRules(None, nodes)
        nodes["layer_name_config"]["rnn0"] = {"operator_config": {}}
        self.assertEqual(QuantizationRules(None, nodes).recurrent.for_node("GRU", "rnn0"),
                         {"operator_config": {"output": {"bitwidth": 16}}})

    def test_omitted_second_file_matches_empty_second_file(self):
        rules = QuantizationRules(
            {"defaults": {"activations": {"input_signed": "False"}}}
        )
        baseline = rules.resolve("x", "Add", ["data", "data"])
        self.assertEqual(
            baseline, rules.with_nodes({}).resolve("x", "Add", ["data", "data"])
        )

    def test_registered_types_and_custom_graph_types_are_recognized(self):
        rules = QuantizationRules({"op_type": {"VendorActivation": {"output_bitwidth": 12}}},
                                  operator_types={"VendorActivation"})
        self.assertEqual(rules.with_nodes({}).resolve("act", "VendorActivation", ["data"]).output["bitwidth"], 12)
        with self.assertRaisesRegex(ValueError, "op_type.Ad1d.*Add"):
            QuantizationRules({"op_type": {"Ad1d": {}}})

    def test_native_typos_fail_even_when_name_is_unmatched(self):
        for field, config in (("bitwdith", {"output": {"bitwdith": 8}}),
                              ("cell_stte", {"cell_stte": {"bitwidth": 16}})):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, f"missing.*{field}"):
                QuantizationRules(None, {"layer_name_config": {"missing": {"operator_config": config}}})

    def test_duplicate_keys_are_rejected_before_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"op_type": {}, "op_type": {}}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                QuantizationRules(path)

    def test_nonfinite_numbers_in_config_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invalid.json"
            for token in ("NaN", "Infinity", "-Infinity", "1e999"):
                with self.subTest(token=token):
                    path.write_text('{"defaults": {"activations": {"input_bitwidth": 8}}, "comment": ' + token + '}')
                    for config in ({"base_file": path}, {"node_file": path}):
                        with self.assertRaisesRegex(ValueError, r"invalid\.json.*Nonfinite JSON number"):
                            QuantizationRules(**config)
