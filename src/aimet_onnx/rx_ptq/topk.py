"""Normalize a redundant vector-length lookup before binding quantizers."""

import copy

import onnx
from onnx import numpy_helper

from aimet_common.onnx_shapes import complete_onnx_shapes
from ..static_tensors import static_tensors


def _prune_lookups(graph, lookups):
    # A subgraph can capture an outer value without listing it as a node input.
    if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for node in graph.node for a in node.attribute):
        return
    outputs = {v.name for v in graph.output}
    for name in lookups:
        if name in outputs or any(name in n.input for n in graph.node):
            continue
        gather = next(n for n in graph.node if name in n.output)
        index = gather.input[1]
        graph.node.remove(gather)
        unused = {name}
        if index not in outputs and not any(index in n.input for n in graph.node):
            for n in list(graph.node):
                if n.op_type == "Constant" and index in n.output:
                    graph.node.remove(n)
                    unused.add(index)
            for t in list(graph.initializer):
                if t.name == index:
                    graph.initializer.remove(t)
                    unused.add(index)
        for v in list(graph.value_info):
            if v.name in unused:
                graph.value_info.remove(v)


def normalize_topk_length(model: onnx.ModelProto) -> onnx.ModelProto:
    """Bypass Gather(Shape(vector), [0] or [-1]) only on TopK's K port.

    ORT can reject this pattern after export adds intermediate shape metadata.
    Shape already returns the required one-element int64 vector, even when
    the length is dynamic.
    """
    nodes = model.graph.node
    candidates = [i for i, node in enumerate(nodes)
                  if node.op_type == "TopK" and not node.domain and len(node.input) == 2]
    if not candidates:
        return model

    producers = {key: node for node in nodes if not node.domain for key in node.output if key}
    constants = static_tensors(model)
    replacements = {}
    for i in candidates:
        gather = producers.get(nodes[i].input[1])
        if gather is None or gather.op_type != "Gather" or len(gather.input) != 2:
            continue
        if any(attr.name == "axis" and attr.i not in (0, -1) for attr in gather.attribute):
            continue
        shape = producers.get(gather.input[0])
        if shape is None or shape.op_type != "Shape" or shape.attribute:
            continue
        index = constants.get(gather.input[1])
        if (index is None or list(index.dims) != [1]
                or index.data_type not in (onnx.TensorProto.INT32, onnx.TensorProto.INT64)
                or numpy_helper.to_array(index).item() not in (0, -1)):
            continue
        replacements[i] = shape
    if not replacements:
        return model

    def ranks(graph):
        return {v.name: len(v.type.tensor_type.shape.dim)
                for v in (*graph.input, *graph.value_info, *graph.output)
                if v.type.tensor_type.HasField("shape")}

    known = ranks(model.graph)
    if any(shape.input[0] not in known for shape in replacements.values()):
        try:
            known.update(ranks(onnx.shape_inference.infer_shapes(model).graph))
            if any(shape.input[0] not in known for shape in replacements.values()):
                known.update(ranks(complete_onnx_shapes(model).graph))
        except (RuntimeError, onnx.shape_inference.InferenceError):
            # Incomplete metadata on a dynamic graph is not proof of rank one.
            pass
    changes = {i: shape for i, shape in replacements.items() if known.get(shape.input[0]) == 1}
    if not changes:
        return model
    result = copy.deepcopy(model)
    for i, shape in changes.items():
        result.graph.node[i].input[1] = shape.output[0]
    _prune_lookups(result.graph, {nodes[i].input[1] for i in changes})
    return result
