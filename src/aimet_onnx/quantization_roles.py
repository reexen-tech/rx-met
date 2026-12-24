"""Consumer-specific control paths that must not acquire data QDQ grids."""

import copy
import hashlib

from aimet_common.control_ports import TRANSPARENT_OPS, control_inputs, control_roles

from .math_scalar_constants import identify_math_scalar_constants, scalar_attribute_ports


class QuantizationInputRoles:
    """Protect control values and canonical mathematical literal ports.

    Transparent views used as controls read the pre-QDQ source, without changing
    other data consumers of the same tensor.
    """

    def __init__(self, model):
        self._inputs = {node.name: tuple(node.input) for node in model.graph.node}
        self._producers = {name: copy.deepcopy(node) for node in model.graph.node for name in node.output if name}
        self.attribute_ports = scalar_attribute_ports(model)
        self.math_scalar_ports = identify_math_scalar_constants(model, attributes=self.attribute_ports)
        self._raw_ports = {**control_inputs(model), **self.math_scalar_ports}
        self.control_ports, self.control_only = control_roles(model, self._raw_ports)

    def is_control_port(self, node_name, index):
        return (node_name, index) in self.control_ports

    def input_names(self, node_name):
        return self._inputs.get(node_name)

    def prepare_runtime_model(self, model):
        if not self._raw_ports:
            return
        runtime = {node.name: node for node in model.graph.node}
        occupied = {node.name for node in model.graph.node}
        occupied.update(name for node in model.graph.node for name in (*node.input, *node.output) if name)
        occupied.update(item.name for item in (*model.graph.input, *model.graph.output,
                                               *model.graph.initializer, *model.graph.value_info))
        raw_values, clones = {}, []

        def raw_value(name):
            if name in raw_values:
                return raw_values[name]
            producer = self._producers.get(name)
            if producer is None or producer.domain not in ("", "ai.onnx") or producer.op_type not in TRANSPARENT_OPS:
                return name
            source = raw_value(producer.input[0])
            original = runtime[producer.name]
            if name in self.control_only and original.input[0] == source:
                raw_values[name] = name
                return name
            identity = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
            output = f"__rx_control_{identity}"
            if output in occupied or output + "_view" in occupied:
                raise ValueError(f"Reserved control-path name is already used: {output}")
            clone = copy.deepcopy(producer)
            clone.name = output + "_view"
            clone.input[0] = source
            clone.output[0] = output
            clones.append(clone)
            occupied.update((output, clone.name))
            raw_values[name] = output
            return output

        for (node_name, index), source in self._raw_ports.items():
            runtime[node_name].input[index] = raw_value(source)
        model.graph.node.extend(clones)
