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

    def test_warning_retains_sibling_and_skips_empty_exact(self):
        with self.assertLogs("rx_met.config", "WARNING") as log:
            rules = QuantizationRules(
                {
                    "defaults": {"activations": {"input_bitwidth": 8}},
                    "op_type": {"Add": {"input_bitwdith": 13, "output_bitwidth": 16}},
                },
                {
                    "layer_name_config": {
                        "add0": {"typo": None},
                        "add*": {"input_bitwidth": 4},
                    }
                },
            )
            node = rules.resolve("add0", "Add", ["data", "data"])
        self.assertEqual(node.match, "add*")
        self.assertEqual([v["bitwidth"] for v in node.inputs], [4, 4])
        self.assertEqual(node.output["bitwidth"], 16)
        self.assertIn("defaults.activations.input_bitwidth = 8", "\n".join(log.output))

    def test_null_templates_and_ignored_typo_do_not_hide_invalid_width(self):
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
        with (
            self.assertLogs("rx_met.config"),
            self.assertRaisesRegex(ValueError, "bitwidth"),
        ):
            QuantizationRules(
                {
                    "defaults": {
                        "supported_kernels": [
                            {"activation": {"dytpe": "int", "bitwidth": 0}}
                        ]
                    }
                }
            )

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

    def test_native_unknown_exact_falls_back_to_valid_pattern(self):
        with self.assertLogs("rx_met.config"):
            rules = QuantizationRules(
                None,
                {
                    "layer_name_config": {
                        "rnn0": {"opertor_config": {}},
                        "rnn*": {"operator_config": {"h": {"bitwidth": 16}}},
                    }
                },
            )
            self.assertEqual(
                rules.recurrent.for_node("GRU", "rnn0"),
                {"operator_config": {"output": {"bitwidth": 16}}},
            )

    def test_omitted_second_file_matches_empty_second_file(self):
        rules = QuantizationRules(
            {"defaults": {"activations": {"input_signed": "False"}}}
        )
        baseline = rules.resolve("x", "Add", ["data", "data"])
        self.assertEqual(
            baseline, rules.with_nodes({}).resolve("x", "Add", ["data", "data"])
        )

    def test_duplicate_keys_are_rejected_before_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.json"
            path.write_text('{"op_type": {}, "op_type": {}}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                QuantizationRules(path)
