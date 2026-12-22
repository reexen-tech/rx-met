"""Regression cases for logical port ownership across layout changes and encoding reload."""

from collections import OrderedDict
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

from aimet_common.rx_config import QuantizationRules
from aimet_common.libpymo import TensorQuantizerOpMode as OpMode
from aimet_common.rx_report import operator_snapshot
from aimet_common.run_context import execution
from aimet_onnx.quantsim import load_encodings_to_sim
from aimet_onnx.rx_quant import compute_encodings
from aimet_onnx.rx_ptq import pipeline
from aimet_onnx.rx_ptq.compiler_encodings import CompilerEncodingConverter
from aimet_onnx.rx_ptq.input_quantization import input_quantizer
from aimet_onnx.rx_ptq.mixed_precision import apply_onnx_mixed_precision_bitwidth
from aimet_torch._base.nn.modules.custom import Add
from aimet_torch.model_preparer import prepare_model
from aimet_torch.rx_rules import apply_rules as apply_torch_rules
from aimet_torch.utils_rx import apply_mixed_precision_bitwidth
from aimet_torch.v2.quantsim import QuantizationSimModel
from tests.support.onnx import make_graph


def value(name, shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)


def model(nodes, inputs, outputs, constants=()):
    graph = helper.make_graph(nodes, "ports", inputs, outputs, list(constants))
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8
    )


def grids(sim):
    return {
        name: (q.enabled, q.bitwidth, q.signed, q.use_symmetric_encodings)
        for name, q in sim.qc_quantize_op_dict.items()
    }


def activation_grid(sim, name):
    quantizer = sim.qc_quantize_op_dict[name]
    per_channel = quantizer.quant_info.usePerChannelMode
    return (
        per_channel,
        quantizer.quant_info.channelAxis if per_channel else None,
        quantizer.export_encodings("1.0.0"),
    )


class PublicRuleBoundaryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="rx-port-boundaries-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rng = np.random.default_rng(187)
        self.calibration = rng.uniform(-1, 1, (5, 2, 4)).astype(np.float32)
        self.x = rng.uniform(-0.98, 0.98, (2, 4)).astype(np.float32)

    def config_file(self, base):
        path = self.root / "rules.json"
        path.write_text(json.dumps(base))
        return path

    def sim(self, source, feed, base, overrides=None):
        return pipeline.create_onnx_ptq_sim(
            source,
            feed,
            base_config_file=self.config_file(base),
            node_override_config_file=overrides,
            quant_scheme="tf",
        )

    def test_direct_matmul_skips_only_redundant_eval_rounding(self):
        source = model([
            helper.make_node("Relu", ["x"], ["features"], name="a"),
            helper.make_node("MatMul", ["features", "w"], ["y"], name="b"),
        ], [value("x", [2, 4]), value("w", [4, 4])], [value("y", [2, 4])])
        feed = {"x": self.x, "w": np.eye(4, dtype=np.float32)}
        for bits in (8, 4):
            with self.subTest(bits=bits):
                overrides = {"layer_name_config": {
                    "a": {"is_input_quantized": False, "is_output_quantized": True},
                    "b": {"is_input_quantized": True, "input_bitwidth": [bits, 8],
                          "is_output_quantized": False},
                }}
                sim = self.sim(source, feed, base={}, overrides=overrides)
                compute_encodings(sim, [feed])
                # A new calibration must collect fresh input statistics, including
                # points that were pass-through in the previous inference.
                feed2 = {"x": self.x / 2, "w": feed["w"]}
                compute_encodings(sim, [feed2])
                compute_encodings(sim, [feed])
                artifacts = pipeline.export_onnx_json(sim, source, self.root, f"matmul{bits}")
                restored = pipeline.load_onnx_ptq_artifacts(artifacts, feed)
                for current in (sim, restored):
                    upstream = current.qc_quantize_op_dict["features"]
                    op = current.connected_graph.get_all_ops()["b"]
                    entry = input_quantizer(current, op, 0)
                    weights = input_quantizer(current, op, 1).quantize_dequantize(feed["w"])
                    self.assertIsNot(entry, upstream)
                    self.assertTrue(entry.enabled)
                    self.assertEqual(entry.op_mode, OpMode.passThrough if bits == 8 else OpMode.quantizeDequantize)
                    expected = entry.quantize_dequantize(upstream.quantize_dequantize(self.x.clip(min=0)))
                    np.testing.assert_array_equal(current.session.run(None, feed)[0], expected @ weights)
                    upstream.enabled = False
                    self.assertEqual(entry.op_mode, OpMode.quantizeDequantize)
                    np.testing.assert_array_equal(current.session.run(None, feed)[0],
                                                  entry.quantize_dequantize(self.x.clip(min=0)) @ weights)

    def test_independent_switches_match_forward_report_and_export(self):
        source = model([
            helper.make_node("Relu", ["x"], ["features"], name="a"),
            helper.make_node("Relu", ["features"], ["y"], name="b"),
        ], [value("x", [2, 4])], [value("y", [2, 4])])
        feed = {"x": self.x}
        raw = self.x.clip(min=0)
        scale = raw.max() / 127
        rounded = np.round(raw / scale) * scale
        self.assertFalse(np.array_equal(raw, rounded))
        for output_on, input_on in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(output_on=output_on, input_on=input_on):
                overrides = {"layer_name_config": {
                    "a": {"is_input_quantized": False, "is_output_quantized": output_on},
                    "b": {"is_input_quantized": input_on, "is_output_quantized": False},
                }}
                sim = self.sim(source, feed, base={}, overrides=overrides)
                sim.compute_encodings([feed])
                artifacts = pipeline.export_onnx_json(sim, source, self.root, "switches")
                enc = json.loads(artifacts["encodings"].read_text())["activation_encodings"]
                restored = pipeline.load_onnx_ptq_artifacts(artifacts, feed)
                for current in (sim, restored):
                    snap = operator_snapshot(current)
                    for name, side, enabled in (("a", "output", output_on), ("b", "input", input_on)):
                        point = snap[name][side + "s"][0]
                        self.assertEqual(point["is_quantized"], enabled)
                        ports = enc.get(name, {}).get(side, {})
                        self.assertEqual("0" in ports, enabled)
                        if enabled:
                            self.assertAlmostEqual(ports["0"]["scale"], scale)
                            self.assertEqual(ports["0"]["zero_point"], 0)
                    np.testing.assert_allclose(current.session.run(None, feed)[0],
                                               rounded if output_on or input_on else raw, atol=1e-7)

    def test_concat_input_grid_preserves_producer_scales_and_fanout(self):
        feed = {"x": np.array([[0.3, 1]], np.float32), "y": np.array([[30, 100]], np.float32)}
        base = {"defaults": {"activations": {"is_input_quantized": False, "is_output_quantized": True},
                             "power_of_2": {"enabled": False}}}
        overrides = {"layer_name_config": {
            "join": {"is_input_quantized": True, "is_output_quantized": False},
            "side": {"is_output_quantized": False},
        }}
        for order in (["small", "large"], ["large", "small"]):
            with self.subTest(order=order):
                source = model([
                    helper.make_node("Relu", ["x"], ["small"], name="a"),
                    helper.make_node("Relu", ["y"], ["large"], name="b"),
                    helper.make_node("Concat", order, ["joined"], name="join", axis=1),
                    helper.make_node("Relu", ["large"], ["branch"], name="side"),
                ], [value("x", [1, 2]), value("y", [1, 2])],
                   [value("joined", [1, 4]), value("branch", [1, 2])])
                sim = self.sim(source, feed, base=base, overrides=overrides)
                compute_encodings(sim, [feed])
                joined, branch = sim.session.run(None, feed)
                np.testing.assert_allclose(branch, [[38 * 100 / 127, 100]], rtol=1e-6)
                artifacts = pipeline.export_onnx_json(sim, source, self.root, order[0])
                enc = json.loads(artifacts["encodings"].read_text())["activation_encodings"]
                self.assertAlmostEqual(enc["a"]["output"]["0"]["scale"], 1 / 127)
                self.assertAlmostEqual(enc["b"]["output"]["0"]["scale"], 100 / 127)
                self.assertEqual(enc["join"]["input"]["0"], enc["join"]["input"]["1"])
                self.assertAlmostEqual(enc["join"]["input"]["0"]["scale"], 100 / 127)
                restored = pipeline.load_onnx_ptq_artifacts(artifacts, feed)
                for expected, actual in zip((joined, branch), restored.session.run(None, feed)):
                    np.testing.assert_array_equal(actual, expected)

    def test_sparse_shared_ports_inherit_separate_frontend_switches(self):
        source = model([
            helper.make_node("Sigmoid", ["x"], ["scores"], name="gate"),
            helper.make_node("ReduceMax", ["scores"], ["maximum"], name="peak", axes=[1]),
            helper.make_node("Sub", ["scores", "maximum"], ["y"], name="center"),
        ], [value("x", [2, 4])], [value("y", [2, 4])])
        feed = {"x": self.x}
        nodes = {
            "gate": {"is_input_quantized": False, "is_output_quantized": False},
            "peak": {"is_input_quantized": False},
            "center": {"is_output_quantized": False},
        }
        sim = self.sim(source, feed, base={}, overrides={"layer_name_config": nodes})
        self.assertFalse(operator_snapshot(sim)["peak"]["outputs"][0]["is_quantized"])
        for switch in (False, True, None):
            with self.subTest(switch=switch):
                nodes["center"]["is_input_quantized"] = switch
                apply_onnx_mixed_precision_bitwidth(sim, {"layer_name_config": nodes}, verbose=False)
                snap = operator_snapshot(sim)
                self.assertFalse(snap["peak"]["outputs"][0]["is_quantized"])
                self.assertEqual(snap["center"]["inputs"][1]["is_quantized"], switch is not False)
        sim.compute_encodings([feed])
        artifacts = pipeline.export_onnx_json(sim, source, self.root, "sparse")
        restored = pipeline.load_onnx_ptq_artifacts(artifacts, feed)
        self.assertEqual(operator_snapshot(restored), operator_snapshot(sim))
        np.testing.assert_array_equal(restored.session.run(None, feed)[0], sim.session.run(None, feed)[0])

    def test_inherited_input_grids_survive_disabled_producers(self):
        source = model([
            helper.make_node("Sigmoid", ["x"], ["scores"], name="gate"),
            helper.make_node("ReduceMax", ["scores"], ["maximum"], name="peak", axes=[1]),
            helper.make_node("Sub", ["scores", "maximum"], ["y"], name="center"),
        ], [value("x", [2, 4])], [value("y", [2, 4])])
        feed = {"x": self.x}
        off = {"is_input_quantized": False, "is_output_quantized": False}
        sim = self.sim(source, feed, base={}, overrides={"layer_name_config": {
            "gate": off, "peak": off, "center": {"is_output_quantized": False},
        }})
        sim.compute_encodings([feed])
        artifacts = pipeline.export_onnx_json(sim, source, self.root, "inherited")
        encodings = json.loads(artifacts["encodings"].read_text())["activation_encodings"]
        self.assertEqual(set(encodings), {"center"})
        inputs = encodings["center"]["input"]
        self.assertEqual(set(inputs), {"0", "1"})
        scores = 1 / (1 + np.exp(-self.x))
        scale = scores.max() / 127
        for grid in inputs.values():
            self.assertEqual(grid["dtype"], "INT8")
            self.assertEqual(grid["zero_point"], 0)
            self.assertAlmostEqual(grid["scale"], scale)
        quantized = np.round(scores / scale) * scale
        expected = quantized - quantized.max(axis=1, keepdims=True)
        restored = pipeline.load_onnx_ptq_artifacts(artifacts, feed)
        for current in (sim, restored):
            np.testing.assert_allclose(current.session.run(None, feed)[0], expected, atol=1e-7)

    def test_export_rejects_disabled_required_consumer_grid(self):
        source = model([
            helper.make_node("Sigmoid", ["x"], ["scores"], name="gate"),
            helper.make_node("Relu", ["scores"], ["y"], name="consumer"),
        ], [value("x", [2, 4])], [value("y", [2, 4])])
        feed = {"x": self.x}
        sim = self.sim(source, feed, base={}, overrides={"layer_name_config": {
            "gate": {"is_output_quantized": False},
            "consumer": {"is_input_quantized": True},
        }})
        sim.compute_encodings([feed])
        op = sim.connected_graph.get_all_ops()["consumer"]
        input_quantizer(sim, op, 0).enabled = False
        with self.assertRaisesRegex(RuntimeError, r"consumer\.input\[0\]"):
            pipeline.export_onnx_json(sim, source, self.root, "missing")

    def test_shared_tensor_diagnostic_explains_resolved_ve_policy(self):
        source = model([
            helper.make_node("ReduceMax", ["x"], ["maximum"], name="peak", axes=[1]),
            helper.make_node("Sub", ["x", "maximum"], ["y"], name="center"),
        ], [value("x", [2, 4])], [value("y", [2, 4])])
        with execution(self.root, "onnx_ptq") as run:
            self.sim(source, {"x": self.x}, base={"op_group": {"VE": {"is_quantized": False}}})
        logs = (run.root / "debug.log").read_text()
        message = next(line for line in logs.splitlines() if "共享张量 maximum" in line)
        for detail in ("peak.output[0]", "center.input[1]", "op_group.VE.is_quantized", "无需修改"):
            self.assertIn(detail, message)

    def test_transparent_layout_does_not_add_coarse_input_rounding(self):
        for kind in ("linear", "mul"):
            results = []
            for view in (False, True):
                with self.subTest(kind=kind, view=view):
                    if kind == "linear":
                        shape = [1, 2, 4] if view else [2, 4]
                        def transform(x):
                            return x.reshape(shape)
                        nodes = [
                            helper.make_node(
                                "MatMul", ["x", "w"], ["product"], name="fc"
                            ),
                            helper.make_node(
                                "Add", ["product", "b"], ["y"], name="add"
                            ),
                        ]
                        const = [
                            numpy_helper.from_array(np.eye(4, dtype=np.float32), "w"),
                            numpy_helper.from_array(np.zeros(4, np.float32), "b"),
                        ]
                        source = model(
                            nodes, [value("x", shape)], [value("y", shape)], const
                        )
                        typ, name = "Gemm", "fc"
                    else:
                        transform = (lambda x: x.T.copy()) if view else (lambda x: x)
                        nodes = (
                            [
                                helper.make_node(
                                    "Transpose",
                                    ["x"],
                                    ["moved"],
                                    name="view",
                                    perm=[1, 0],
                                )
                            ]
                            if view
                            else []
                        )
                        nodes.append(
                            helper.make_node(
                                "Mul",
                                ["moved" if view else "x", "gain"],
                                ["y"],
                                name="window",
                            )
                        )
                        source = model(
                            nodes,
                            [value("x", [4, 2] if view else [2, 4])],
                            [value("y", [2, 4])],
                            [
                                numpy_helper.from_array(
                                    np.ones((2, 4), np.float32), "gain"
                                )
                            ],
                        )
                        typ, name = "Mul", "window"
                    base = {
                        "defaults": {
                            "activations": {"is_output_quantized": "True"},
                            "params": {
                                role: {"is_quantized": "False"}
                                for role in ("weight", "bias")
                            },
                        },
                        "op_type": {
                            typ: {
                                "is_input_quantized": "True",
                                "input_bitwidth": 16,
                                "is_output_quantized": "False",
                            }
                        },
                    }
                    feed = {"x": transform(self.x)}
                    sim = self.sim(source, feed, base)
                    sim.compute_encodings(
                        [{"x": transform(x)} for x in self.calibration]
                    )
                    results.append(sim.session.run(None, feed)[0].reshape(2, 4))
                    port = input_quantizer(
                        sim, sim.connected_graph.get_all_ops()[name], 0
                    )
                    self.assertEqual(port.bitwidth, 16)
                    self.assertTrue(port.enabled)
                    external = sim.qc_quantize_op_dict["x"]
                    self.assertFalse(external.enabled and external.bitwidth == 8)
            with self.subTest(kind=kind, comparison="float-equivalent layouts"):
                np.testing.assert_array_equal(results[0], results[1])

    def test_staged_and_one_shot_rules_match_and_restore_after_transpose(self):
        source = model(
            [
                helper.make_node("Relu", ["x"], ["p"], name="producer"),
                helper.make_node("Transpose", ["p"], ["m"], name="view", perm=[1, 0]),
                helper.make_node("Relu", ["m"], ["y"], name="consumer"),
            ],
            [value("x", [2, 4])],
            [value("y", [4, 2])],
        )
        cfg = {
            "layer_name_config": {
                "producer": {"output_bitwidth": 16},
                "consumer": {"input_bitwidth": 8, "input_symmetric": False},
            }
        }
        base = {
            "defaults": {
                "activations": {
                    "is_output_quantized": "True",
                    "input_symmetric": "True",
                    "output_symmetric": "True",
                }
            }
        }
        feed = {"x": self.x}
        staged = self.sim(source, feed, base)
        apply_onnx_mixed_precision_bitwidth(staged, cfg, verbose=False)
        direct = self.sim(source, feed, base, cfg)
        self.assertEqual(staged._rx_input_quantizers, direct._rx_input_quantizers)
        self.assertEqual(grids(staged), grids(direct))
        expected = None
        for i, sim in enumerate((staged, direct)):
            op = sim.connected_graph.get_all_ops()["consumer"]
            q = input_quantizer(sim, op, 0)
            self.assertEqual(
                (q.enabled, q.bitwidth, q.use_symmetric_encodings), (True, 8, False)
            )
            sim.compute_encodings([{"x": x} for x in self.calibration])
            out = sim.session.run(None, feed)[0]
            if expected is not None:
                np.testing.assert_array_equal(out, expected)
            expected = out
            art = pipeline.export_onnx_json(sim, source, self.root / str(i), "view")
            restored = pipeline.load_onnx_ptq_artifacts(
                art, feed, quant_scheme="tf"
            )
            np.testing.assert_array_equal(restored.session.run(None, feed)[0], out)

    def test_model_input_and_explicit_float_layout_remain_boundaries(self):
        source = model(
            [
                helper.make_node("Transpose", ["x"], ["m"], name="view", perm=[1, 0]),
                helper.make_node("Relu", ["m"], ["y"], name="tail"),
            ],
            [value("x", [2, 4])],
            [value("y", [4, 2])],
        )
        rule = {
            "layer_name_config": {
                "tail": {"is_input_quantized": True, "input_bitwidth": 16}
            }
        }
        for base in (
            {"model_input": {"is_input_quantized": "True"}},
            {
                "op_type": {
                    "Transpose": {
                        "is_output_quantized": "False",
                        "unquantized_output_dtype": "float16",
                    }
                }
            },
        ):
            with self.subTest(base=base):
                sim = self.sim(source, {"x": self.x}, base, rule)
                tail = input_quantizer(
                    sim, sim.connected_graph.get_all_ops()["tail"], 0
                )
                self.assertTrue(tail.enabled)
                self.assertEqual(tail.bitwidth, 16)
                self.assertIsNot(tail, sim.qc_quantize_op_dict["x"])
                if "model_input" in base:
                    self.assertTrue(sim.qc_quantize_op_dict["x"].enabled)
                    self.assertEqual(sim.qc_quantize_op_dict["x"].bitwidth, 8)
                else:
                    self.assertTrue(
                        any(
                            p["node"] == "view" and p["dtype"] == "float16"
                            for p in sim._rx_float_ports
                        )
                    )

    def test_legacy_active_raw_clears_stale_consumer_and_producer_masks(self):
        source = model(
            [helper.make_node("Sigmoid", ["x"], ["gate_out"], name="gate")],
            [value("x", [2, 4])],
            [value("gate_out", [2, 4])],
        )
        feed = {"x": self.x}
        active = self.sim(source, feed, base={})
        active.compute_encodings([feed])
        raw = self.root / "legacy.encodings"
        active._export_encodings(str(raw))
        # A legacy active file contains generic encodings and no RX port state.
        document = json.loads(raw.read_text())
        document = {k: v for k, v in document.items() if not k.startswith("rx_")}
        raw.write_text(json.dumps(document))
        base = {
            "defaults": {
                "activations": {
                    "unquantized_input_dtype": "bfloat16",
                    "unquantized_output_dtype": "float16",
                }
            }
        }
        target = self.sim(
            source,
            feed,
            base=base,
            overrides={"layer_name_config": {"gate": {"disable_quantization": True}}},
        )
        self.assertIn(("gate", 0), target._rx_disabled_input_ports)
        self.assertTrue(target._rx_float_ports)
        load_encodings_to_sim(target, str(raw), strict=False)
        self.assertEqual(target._rx_disabled_input_ports, set())
        self.assertEqual(target._rx_disabled_output_ports, set())
        self.assertFalse(target._rx_float_ports)
        np.testing.assert_array_equal(
            target.session.run(None, feed)[0], active.session.run(None, feed)[0]
        )
        self.assertEqual(
            CompilerEncodingConverter(target, source).convert()[0],
            CompilerEncodingConverter(active, source).convert()[0],
        )
        artifacts = pipeline.export_onnx_json(
            target, source, self.root / "restored", "gate"
        )
        (self.root / "rules.json").unlink()
        reloaded = pipeline.load_onnx_ptq_artifacts(
            artifacts, feed, quant_scheme="tf"
        )
        self.assertFalse(reloaded._rx_float_ports)
        np.testing.assert_array_equal(
            reloaded.session.run(None, feed)[0], active.session.run(None, feed)[0]
        )

    def test_raw_roundtrip_retains_a_disabled_consumer_of_an_active_output(self):
        source = make_graph(second_layer=True)
        feed = {"x": self.x[:1]}
        sim = self.sim(
            source,
            feed,
            base={},
            overrides={
                "layer_name_config": {
                    "fc": {"output_bitwidth": 16},
                    "fc2": {"is_input_quantized": False},
                }
            },
        )
        sim.compute_encodings([feed])
        expected = CompilerEncodingConverter(sim, source).convert()[0]
        self.assertIn("0", expected["activation_encodings"]["fc"]["output"])
        self.assertNotIn("0", expected["activation_encodings"]["fc2"].get("input", {}))
        raw = self.root / "port.encodings"
        sim._export_encodings(str(raw))
        restored = self.sim(source, feed, base={})
        load_encodings_to_sim(restored, str(raw), strict=False)
        self.assertEqual(
            CompilerEncodingConverter(restored, source).convert()[0], expected
        )
        document = json.loads(raw.read_text())
        document["rx_port_exclusions"]["output"] = [["fc", 0]]
        raw.write_text(json.dumps(document))
        before = grids(restored)
        with self.assertRaisesRegex(ValueError, "also has an active encoding"):
            load_encodings_to_sim(restored, str(raw), strict=False)
        self.assertEqual(grids(restored), before)

    def test_returning_to_a_shared_grid_removes_only_the_old_optional_alias(self):
        source = make_graph(second_layer=True)
        feed = {"x": self.x[:1]}
        split = {
            "layer_name_config": {
                "fc": {"output_bitwidth": 16},
                "fc2": {"input_bitwidth": 8},
            }
        }
        staged = self.sim(source, feed, base={}, overrides=split)
        self.assertIn(("fc2", 0), staged._rx_input_quantizers)
        apply_onnx_mixed_precision_bitwidth(staged, {}, verbose=False)
        fresh = self.sim(source, feed, base={})
        self.assertEqual(staged._rx_input_quantizers, fresh._rx_input_quantizers)
        self.assertEqual(grids(staged), grids(fresh))
        for sim in (staged, fresh):
            sim.compute_encodings([feed])
        np.testing.assert_array_equal(
            staged.session.run(None, feed)[0], fresh.session.run(None, feed)[0]
        )

    def test_removing_json2_restores_activation_granularity_and_axis(self):
        source = model([helper.make_node("Sigmoid", ["x"], ["y"], name="gate")],
                       [value("x", [2, 3])], [value("y", [2, 3])])
        values = np.array([[-.3, -2., -4.5], [.9, 1., 10.]], dtype=np.float32)
        feed, evaluation = {"x": values}, {"x": values * np.float32(.73)}
        override = {"layer_name_config": {"gate": {
            "input_per_channel_quantization": True, "input_channel_axis": 1,
            "output_per_channel_quantization": True, "output_channel_axis": 1,
        }}}
        empty = {"layer_name_config": {}}
        base = {"defaults": {"activations": {
            "input_per_channel_quantization": True, "input_channel_axis": 0,
            "output_per_channel_quantization": True, "output_channel_axis": 0,
        }}}
        for base_config, axis, count in (({}, None, 1), (base, 0, 2)):
            with self.subTest(base_axis=axis):
                staged = self.sim(source, feed, base=base_config)
                apply_onnx_mixed_precision_bitwidth(staged, override, verbose=False)
                fresh_override = self.sim(source, feed, base=base_config, overrides=override)
                for name in ("x", "y"):
                    self.assertEqual(activation_grid(staged, name)[:2], (True, 1))
                    self.assertEqual(activation_grid(staged, name), activation_grid(fresh_override, name))

                apply_onnx_mixed_precision_bitwidth(staged, empty, verbose=False)
                fresh = self.sim(source, feed, base=base_config, overrides=empty)
                for sim in (staged, fresh):
                    sim.compute_encodings([feed])
                for name in ("x", "y"):
                    mode, actual_axis, encodings = activation_grid(staged, name)
                    self.assertEqual((mode, actual_axis), (axis is not None, axis))
                    self.assertEqual(len(encodings["scale"]), count)
                    self.assertEqual(activation_grid(staged, name), activation_grid(fresh, name))
                np.testing.assert_array_equal(
                    staged.session.run(None, evaluation)[0], fresh.session.run(None, evaluation)[0]
                )

    def test_linear_output_alias_conflicts_are_atomic(self):
        source = make_graph(matmul_add=True)
        feed = {"x": self.x[:1]}
        sim = self.sim(source, feed, base={})
        for first, second in (
            ({"output_bitwidth": 8}, {"output_bitwidth": 16}),
            ({"output_signed": True}, {"output_signed": False}),
            ({"output_symmetric": True}, {"output_symmetric": False}),
            ({"is_output_quantized": True}, {"is_output_quantized": False}),
        ):
            with self.subTest(field=next(iter(first))):
                before = grids(sim)
                rules = {
                    "layer_name_config": {
                        "fc": {"weight_bitwidth": 16, **first},
                        "add": second,
                    }
                }
                with self.assertRaisesRegex(ValueError, "Conflicting Linear.*fc.*add"):
                    apply_onnx_mixed_precision_bitwidth(sim, rules, verbose=False)
                self.assertEqual(grids(sim), before)
        apply_onnx_mixed_precision_bitwidth(
            sim,
            {
                "layer_name_config": {
                    "fc": {"output_bitwidth": 16},
                    "add": {"output_bitwidth": 16},
                }
            },
            verbose=False,
        )
        self.assertEqual(sim.qc_quantize_op_dict["y"].bitwidth, 16)

    def test_linear_output_aliases_merge_activation_granularity_and_axis(self):
        source = make_graph(matmul_add=True)
        feed = {"x": self.x[:1]}
        output = {"output_per_channel_quantization": True, "output_channel_axis": 1}
        canonical = self.sim(source, feed, base={}, overrides={"layer_name_config": {"fc": output}})
        canonical.compute_encodings([feed])
        expected = activation_grid(canonical, "y")
        self.assertEqual(expected[:2], (True, 1))
        self.assertEqual(len(expected[2]["scale"]), 2)
        expected_output = canonical.session.run(None, feed)[0]
        for names in ({"add": output}, {"fc": output, "add": output},
                      {"fc": output, "add": {**output, "output_channel_axis": -1}}):
            with self.subTest(names=names):
                sim = self.sim(source, feed, base={}, overrides={"layer_name_config": names})
                sim.compute_encodings([feed])
                self.assertEqual(activation_grid(sim, "y"), expected)
                np.testing.assert_array_equal(sim.session.run(None, feed)[0], expected_output)

        for field, first, second in (
            ("output_per_channel_quantization", {**output, "output_per_channel_quantization": False}, output),
            ("output_channel_axis", output, {**output, "output_channel_axis": 0}),
        ):
            with self.subTest(conflicting_field=field):
                rules = {"layer_name_config": {
                    "fc": {**first, "weight_bitwidth": 16}, "add": second,
                }}
                before = grids(canonical)
                session = canonical.session
                with self.assertRaisesRegex(ValueError, f"Conflicting Linear {field}: fc.*add"):
                    apply_onnx_mixed_precision_bitwidth(canonical, rules, verbose=False)
                self.assertIs(canonical.session, session)
                self.assertEqual(grids(canonical), before)
                self.assertEqual(activation_grid(canonical, "y"), expected)
                np.testing.assert_array_equal(canonical.session.run(None, feed)[0], expected_output)

    def test_supergroup_internal_requests_have_same_preflight_on_both_frontends(self):
        source = model(
            [
                helper.make_node("Relu", ["x"], ["mid"], name="op"),
                helper.make_node("Sigmoid", ["mid"], ["y"], name="tail"),
            ],
            [value("x", [2, 4])],
            [value("y", [2, 4])],
        )
        base = {"supergroups": [{"op_list": ["Relu", "Sigmoid"]}]}
        feed = {"x": self.x}
        torch_sim = QuantizationSimModel(
            prepare_model(
                nn.Sequential(
                    OrderedDict([("op", nn.ReLU()), ("tail", nn.Sigmoid())])
                ).eval()
            ),
            torch.from_numpy(self.x),
            config_file=self.config_file(base),
            quant_scheme="tf",
        )
        onnx_sim = self.sim(source, feed, base)
        for name, field in (
            ("op", "output_bitwidth"),
            ("tail", "input_bitwidth"),
            ("op", "output_signed"),
            ("tail", "input_symmetric"),
            ("op", "is_output_quantized"),
            ("tail", "is_input_quantized"),
        ):
            with self.subTest(name=name, field=field):
                cfg = {
                    "layer_name_config": {
                        name: {field: 16 if field.endswith("bitwidth") else True}
                    }
                }
                state = grids(onnx_sim)
                for f, target in (
                    (apply_onnx_mixed_precision_bitwidth, onnx_sim),
                    (apply_mixed_precision_bitwidth, torch_sim.model),
                ):
                    with self.assertRaisesRegex(ValueError, "fused internal port"):
                        f(target, cfg, verbose=False)
                self.assertEqual(grids(onnx_sim), state)
                self.assertIsNone(torch_sim.model.op.output_quantizers[0])
                self.assertIsNone(torch_sim.model.tail.input_quantizers[0])

    def test_supergroup_keeps_the_external_input_of_a_binary_tail(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.head = nn.ReLU()
                self.tail = Add()

            def forward(self, x, other):
                return self.tail(other, self.head(x))

        source = model(
            [
                helper.make_node("Relu", ["x"], ["mid"], name="head"),
                helper.make_node("Add", ["other", "mid"], ["y"], name="tail"),
            ],
            [value("x", [2, 4]), value("other", [2, 4])],
            [value("y", [2, 4])],
        )
        base = {"supergroups": [{"op_list": ["Relu", "Add"]}]}
        feed = {"x": self.x, "other": self.x}
        torch_sim = QuantizationSimModel(
            Net().eval(),
            tuple(torch.from_numpy(v) for v in feed.values()),
            config_file=self.config_file(base),
            quant_scheme="tf",
        )
        onnx_sim = self.sim(source, feed, base)
        for index in (0, 1):
            widths = [None, None]
            widths[index] = 16
            settings = {"layer_name_config": {"tail": {"input_bitwidth": widths}}}
            for apply, target in (
                (apply_onnx_mixed_precision_bitwidth, onnx_sim),
                (apply_mixed_precision_bitwidth, torch_sim.model),
            ):
                with self.subTest(index=index, frontend=apply.__module__):
                    if index == 1:
                        with self.assertRaisesRegex(ValueError, "fused internal port"):
                            apply(target, settings, verbose=False)
                    else:
                        apply(target, settings, verbose=False)
        self.assertEqual(torch_sim.model.tail.input_quantizers[0].bitwidth, 16)
        q = input_quantizer(onnx_sim, onnx_sim.connected_graph.get_all_ops()["tail"], 0)
        self.assertEqual((q.enabled, q.bitwidth), (True, 16))
        inherited = {**base, "op_type": {"Add": {"input_bitwidth": 16}}}
        overrides = {"layer_name_config": {"tail": {"input_bitwidth": [12, None]}}}
        with self.assertRaisesRegex(ValueError, r"tail\.input\[1\].*fused internal port"):
            self.sim(source, feed, inherited, overrides)
        with self.assertRaisesRegex(ValueError, r"tail\.input\[1\].*fused internal port"):
            apply_torch_rules(torch_sim.model, QuantizationRules(inherited, overrides))
        self.assertEqual(torch_sim.model.tail.input_quantizers[0].bitwidth, 16)
        self.assertIsNone(torch_sim.model.tail.input_quantizers[1])

    def test_failed_raw_load_preserves_encodings_ports_and_outputs(self):
        source = model([helper.make_node("Sigmoid", ["x"], ["y"], name="gate")],
                       [value("x", [2, 4])], [value("y", [2, 4])])
        feed = {"x": self.x}
        active = self.sim(source, feed, base={}, overrides={"layer_name_config": {
            "gate": {"is_input_quantized": False}}})
        donor = pipeline.create_onnx_ptq_sim(
            source, feed, base_config_file=self.config_file({}), activation_type="int16", quant_scheme="min_max")
        for sim in (active, donor):
            sim.compute_encodings([feed])
        raw = self.root / "raw.encodings"
        donor._export_encodings(str(raw))
        valid = json.loads(raw.read_text())
        output = active.session.run(None, feed)[0]
        original_grids = grids(active)
        original_ports = set(active._rx_disabled_input_ports)
        before_path = self.root / "before.encodings"
        active._export_encodings(str(before_path))
        for extension, error in (
            ({"native_recurrent_encodings": {"excluded_layers": ["missing"]}}, "native recurrent"),
            ({}, "scale"),
        ):
            with self.subTest(error=error):
                document = {**json.loads(json.dumps(valid)), **extension}
                if not extension:
                    next(record for record in document["activation_encodings"]
                         if record["name"] == "y").pop("scale")
                raw.write_text(json.dumps(document))
                with self.assertRaisesRegex((ValueError, KeyError), error):
                    load_encodings_to_sim(active, str(raw), strict=False, allow_overwrite=False)
                self.assertEqual(grids(active), original_grids)
                self.assertEqual(active._rx_disabled_input_ports, original_ports)
                np.testing.assert_array_equal(active.session.run(None, feed)[0], output)
                after_path = self.root / "after.encodings"
                active._export_encodings(str(after_path))
                self.assertEqual(json.loads(after_path.read_text()), json.loads(before_path.read_text()))

        valid.pop("rx_port_exclusions", None)
        raw.write_text(json.dumps(valid))
        load_encodings_to_sim(active, str(raw), strict=False)
        self.assertEqual(active.qc_quantize_op_dict["y"].bitwidth, 16)
        self.assertNotIn(("gate", 0), active._rx_disabled_input_ports)

    def test_strict_raw_load_compares_activation_axis_with_equal_scale_counts(self):
        source = model([helper.make_node("Sigmoid", ["x"], ["y"], name="gate")],
                       [value("x", [2, 2])], [value("y", [2, 2])])
        feed = {"x": np.array([[-1., .4], [.1, 1.2]], np.float32)}

        def sim(axis):
            return self.sim(source, feed, base={}, overrides={"layer_name_config": {"gate": {
                "output_per_channel_quantization": True, "output_channel_axis": axis,
            }}})

        donor, target = sim(0), sim(1)
        for item in (donor, target):
            item.compute_encodings([feed])
            self.assertEqual(len(activation_grid(item, "y")[2]["scale"]), 2)
        donor_path = self.root / "axis0.encodings"
        donor._export_encodings(str(donor_path))
        before = activation_grid(target, "y")
        output = target.session.run(None, feed)[0]
        with self.assertRaisesRegex(AssertionError, r"channel axis: 1, loaded encoding channel axis: 0"):
            load_encodings_to_sim(target, str(donor_path), strict=True)
        self.assertEqual(activation_grid(target, "y"), before)
        np.testing.assert_array_equal(target.session.run(None, feed)[0], output)

        same_axis_path = self.root / "axis1.encodings"
        target._export_encodings(str(same_axis_path))
        raw = json.loads(same_axis_path.read_text())
        next(enc for enc in raw["activation_encodings"] if enc["name"] == "y")["axis"] = -1
        same_axis_path.write_text(json.dumps(raw))
        same_axis = sim(1)
        self.assertEqual(load_encodings_to_sim(same_axis, str(same_axis_path), strict=True), [])
        self.assertEqual(activation_grid(same_axis, "y"), before)
        np.testing.assert_array_equal(same_axis.session.run(None, feed)[0], output)

        mismatches = load_encodings_to_sim(target, str(donor_path), strict=False)
        self.assertEqual([(item.quantizer_name, item.channel_axis_mismatch) for item in mismatches],
                         [("y", (1, 0))])
        self.assertEqual(activation_grid(target, "y"), activation_grid(donor, "y"))
        np.testing.assert_array_equal(target.session.run(None, feed)[0], donor.session.run(None, feed)[0])

    def test_raw_exclusions_reject_control_port_before_mutation(self):
        indices = helper.make_tensor_value_info("indices", TensorProto.INT64, [1])
        source = model([helper.make_node("Gather", ["x", "indices"], ["y"], name="gather")],
                       [value("x", [2, 4]), indices], [value("y", [1, 4])])
        feed = {"x": self.x, "indices": np.array([0], dtype=np.int64)}
        sim = self.sim(source, feed, base={})
        sim.compute_encodings([feed])
        expected = sim.session.run(None, feed)[0]
        before = grids(sim), set(sim._rx_disabled_input_ports), set(sim._rx_disabled_output_ports)
        raw = self.root / "gather.encodings"
        sim._export_encodings(str(raw))
        document = json.loads(raw.read_text())
        document["rx_port_exclusions"]["input"].append(["gather", 1])
        raw.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, r"control.*gather\.input\[1\]"):
            load_encodings_to_sim(sim, str(raw), strict=False)
        self.assertEqual((grids(sim), sim._rx_disabled_input_ports, sim._rx_disabled_output_ports), before)
        np.testing.assert_array_equal(sim.session.run(None, feed)[0], expected)
