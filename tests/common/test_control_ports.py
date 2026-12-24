"""Control slots use ONNX numbering, independent of quantizer settings."""

import unittest

from onnx import helper

from aimet_common.control_ports import control_inputs, control_roles, is_control_input


class ControlPortTest(unittest.TestCase):
    def test_control_and_data_slots(self):
        for ops, ports in [
            (("Resize",), {1, 2, 3}),
            (("Reshape", "Gather", "GatherElements", "GatherND", "Expand", "Tile",
              "TopK", "Split", "Squeeze", "Unsqueeze", "ReduceSum", "ReduceMean"), {1}),
            (("Clip",), {1, 2}),
            (("Pad",), {1, 3}),
            (("Slice",), {1, 2, 3, 4}),
            (("Where",), {0}),
            (("Transpose", "Add", "Max", "Concat", "Conv"), set()),
        ]:
            for op in ops:
                with self.subTest(op=op):
                    self.assertEqual({i for i in range(5) if is_control_input(op, i)}, ports)

    def test_optional_inputs_custom_domains_and_shared_sources(self):
        nodes = [
            helper.make_node("Identity", ["shared"], ["scale"], name="view"),
            helper.make_node("Resize", ["x", "", "scale"], ["y"], name="resize"),
            helper.make_node("Resize", ["x", "shared"], ["z"], name="custom", domain="other"),
        ]
        model = helper.make_model(helper.make_graph(nodes, "ports", [], []))
        controls = control_inputs(model)
        self.assertEqual(controls, {("resize", 2): "scale"})
        ports, exclusive = control_roles(model, controls)
        self.assertEqual(ports, {("resize", 2), ("view", 0)})
        self.assertEqual(exclusive, {"scale"})
