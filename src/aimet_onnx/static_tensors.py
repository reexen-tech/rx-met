"""Read immutable ONNX tensors without treating overridable inputs as constants."""

from __future__ import annotations

import onnx


def static_tensors(model: onnx.ModelProto) -> dict[str, onnx.TensorProto]:
    inputs = {v.name for v in model.graph.input}
    values = {t.name: t for t in model.graph.initializer if t.name not in inputs}
    # ONNX nodes are topologically sorted. Identity preserves dtype and shape.
    for node in model.graph.node:
        if node.domain not in ("", "ai.onnx") or len(node.output) != 1 or node.output[0] in inputs:
            continue
        if node.op_type == "Identity" and len(node.input) == 1 and node.input[0] in values:
            values[node.output[0]] = values[node.input[0]]
        elif node.op_type == "Constant" and len(node.attribute) == 1:
            attr = node.attribute[0]
            if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
                values[node.output[0]] = attr.t
            elif attr.name in ("value_float", "value_floats"):
                data = [attr.f] if attr.name == "value_float" else attr.floats
                dims = [] if attr.name == "value_float" else [len(data)]
                values[node.output[0]] = onnx.helper.make_tensor(node.output[0], onnx.TensorProto.FLOAT, dims, data)
    return values
