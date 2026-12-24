"""Control inputs by standard ONNX operator and original (zero-based) port."""

from collections import defaultdict


_CONTROL_INPUTS = {
    "Clip": (1, 2),
    "Resize": (1, 2, 3),  # scales in opset 10, roi/scales/sizes in 11+
    "Reshape": (1,),
    "Slice": (1, 2, 3, 4),
    "Gather": (1,),
    "GatherElements": (1,),
    "GatherND": (1,),
    "Expand": (1,),
    "Tile": (1,),
    "TopK": (1,),
    "Pad": (1, 3),  # constant_value at index 2 is data
    "Squeeze": (1,),
    "Unsqueeze": (1,),
    "Split": (1,),
    "Where": (0,),
    **{op: (1,) for op in (
        "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceMax",
        "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSum", "ReduceSumSquare",
    )},
}

TRANSPARENT_OPS = frozenset({"Identity", "Cast", "Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten"})


def is_control_input(op_type: str, index: int) -> bool:
    """Callers must map framework arguments to standard ONNX slots first."""
    return index in _CONTROL_INPUTS.get(op_type, ())


def control_inputs(model):
    """Map present control ports to sources, retaining optional input gaps."""
    return {(node.name, index): name for node in model.graph.node
            if node.domain in ("", "ai.onnx")
            for index, name in enumerate(node.input)
            if name and is_control_input(node.op_type, index)}


def control_roles(model, raw_ports):
    """Propagate only through views used exclusively by control consumers."""
    producers = {out: n for n in model.graph.node for out in n.output if out}
    consumers = defaultdict(set)
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            if name:
                consumers[name].add((node.name, index))
    ports = set(raw_ports)
    exclusive = set()
    outputs = {v.name for v in model.graph.output}
    pending = list(raw_ports.values())
    while pending:
        name = pending.pop()
        if name in exclusive or name in outputs or not consumers[name] <= ports:
            continue
        exclusive.add(name)
        node = producers.get(name)
        if node is not None and node.domain in ("", "ai.onnx") and node.op_type in TRANSPARENT_OPS:
            ports.add((node.name, 0))
            pending.append(node.input[0])
    return ports, exclusive
