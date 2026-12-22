"""Reconcile consumer-local ONNX grids with the producer of the same tensor."""
from collections import defaultdict

from aimet_common.defs import QuantizationDataType
from aimet_common.libpymo import TensorQuantizerOpMode as OpMode
from aimet_common.quantization_grid import IntegerGrid
from aimet_common.quantsim_config.compute_ops import is_grid_preserving_op
from aimet_common.rx_native_grids import locked, prepare_boundary_update, same_native_scale
from .po2 import _encoding_from_values


def _format(q):
    if q is None or not q.enabled or q.data_type != QuantizationDataType.int:
        return None
    axis = q.tensor_quantizer_params.channel_axis if q.quant_info.usePerChannelMode else None
    return q.bitwidth, q.signed, q.use_symmetric_encodings, q.use_strict_symmetric, axis


def _same_grid(left, right, *, native_boundary):
    return len(left) == len(right) and all(
        a.offset == b.offset and (
            same_native_scale(a.delta, b.delta) if native_boundary else a.delta == b.delta
        )
        for a, b in zip(left, right)
    )


def _native_ports(sim):
    for name, adapter in getattr(sim, "_rx_native_recurrent", {}).items():
        module = adapter.module
        if not module.use_quantization:
            continue
        record = adapter.export_encodings()["activation_encodings"][name]
        if record["input"]:
            yield (name, "input"), adapter.inputs[0], record["input"]["0"]
        if module.bidirectional:
            # A scalar summary cannot describe both output directions.
            continue
        for index, tensor in enumerate(adapter.outputs):
            if not tensor:
                continue
            if index == 2:
                if "cell_state" not in record["internal_ops"]:
                    continue
                yield (name, "cell_state"), tensor, record["internal_ops"]["cell_state"]["output"][0]
            elif record["output"]:
                yield (name, "output"), tensor, record["output"]["0"]


def _encoding(grid):
    return _encoding_from_values(dict(
        scale=grid.scale, offset=grid.additive_offset(index_domain=True),
        bitwidth=grid.bitwidth, real_min=grid.real_min, real_max=grid.real_max))


def bypass_redundant_qdq(sim):
    """Skip a second identical rounding on direct ordinary activation edges."""
    if not sim._rx_input_quantizers:
        return
    nodes = {n.name: n for n in sim._rx_normalized_model.graph.node}
    producers = {t: n for n in nodes.values() for t in n.output if t}
    grids = sim.qc_quantize_op_dict
    excluded = {"Concat", "GRU", "LSTM", "Cast"}
    for (name, index), alias in sim._rx_input_quantizers.items():
        target = grids[alias]
        node = nodes.get(name)
        if node is None or node.op_type in excluded or node.domain not in ("", "ai.onnx"):
            continue
        tensor = node.input[index]
        producer = producers.get(tensor)
        if producer is None or producer.op_type in excluded or producer.domain not in ("", "ai.onnx"):
            continue
        source = grids.get(tensor)
        fmt = _format(source)
        if not fmt or source is target or fmt != _format(target):
            continue
        # Keep per-channel and wide integer paths conservative. Both calibration
        # slots and their compiler bindings remain independent during inference.
        if fmt[-1] is not None or source.bitwidth > 16 or (name, index) in sim._rx_disabled_input_ports:
            continue
        if any(q.op_mode != OpMode.quantizeDequantize or q.rounding_mode != "nearest"
               or not q.is_initialized() for q in (source, target)):
            continue
        if source.is_encoding_frozen() != target.is_encoding_frozen():
            continue
        a, b = source.get_encodings()[0], target.get_encodings()[0]
        if (a.delta, a.offset, a.min, a.max) == (b.delta, b.offset, b.min, b.max):
            target._bypass_eval_qdq(source)


def sync_grids(sim, *, verify=False):
    graph = sim._rx_normalized_model.graph
    nodes = {n.name: n for n in graph.node}
    producers = {value: n for n in graph.node for value in n.output if value}
    grids = sim.qc_quantize_op_dict
    native = {}
    sources = {}
    inputs = []
    for port, tensor, record in _native_ports(sim):
        grid = IntegerGrid.from_compiler_record(record)
        symmetric = str(record["is_symmetric"]) == "True"
        native[port] = (grid.bitwidth, grid.signed, symmetric, False, None), [_encoding(grid)]
        if port[1] == "input":
            inputs.append((port, tensor))
        else:
            sources[tensor] = port

    def signature(q):
        return native[q][0] if q in native else _format(q)

    def values(q):
        return native[q][1] if q in native else q.get_encodings()

    def frozen(q):
        if q in native:
            return locked(sim._rx_native_recurrent[q[0]].module)
        return q.is_encoding_frozen()

    labels = {k: ".".join(k) for k in native}
    for (name, index), alias in sim._rx_input_quantizers.items():
        if name in nodes and (name, index) not in getattr(sim, "_rx_disabled_input_ports", ()):
            # Concat calibrates one input grid across branches. Linking it upstream
            # would also tie independent producer outputs and their other consumers.
            if nodes[name].op_type == "Concat":
                continue
            q = grids[alias]
            labels[q] = f"{name}.input.{index}"
            inputs.append((q, nodes[name].input[index]))

    # Local inputs can already share a quantizer.
    links = defaultdict(list)
    for target, tensor in inputs:
        fmt = signature(target)
        if not fmt:
            continue
        while tensor in producers and fmt[-1] is None and tensor not in sources:
            owner = producers[tensor]
            if _format(grids.get(tensor)) or not is_grid_preserving_op(owner.op_type):
                break
            tensor = owner.input[0]
        source = sources.get(tensor, grids.get(tensor))
        if tensor in producers and source != target and fmt == signature(source):
            labels.setdefault(source, tensor)
            links[source].append(target)
            links[target].append(source)

    changes, replacements = {}, defaultdict(dict)
    visited = set()
    for first in links:
        if first in visited:
            continue
        group, stack = [], [first]
        while stack:
            q = stack.pop()
            if q not in visited:
                visited.add(q)
                group.append(q)
                stack.extend(links[q])
        owner = next((q for q in group if frozen(q)), first)
        expected = values(owner)
        for q in group:
            if q == owner:
                continue
            # Synchronize writable grids exactly. Only compare a native readback
            # at its storage precision when no further update is possible.
            check_only = verify or frozen(q)
            if _same_grid(values(q), expected, native_boundary=check_only and (q in native or owner in native)):
                continue
            if check_only:
                raise ValueError(f"Inconsistent activation grids: {labels[owner]} and {labels[q]}")
            if q in native:
                enc = expected[0]
                replacements[q[0]][q[1]] = IntegerGrid.from_offset(
                    enc.delta, enc.offset, enc.bw, signature(q)[1], index_domain=True)
            else:
                changes[q] = expected

    prepared = {name: prepare_boundary_update(sim._rx_native_recurrent[name].module, name, updates)
                for name, updates in replacements.items()}
    for name, state in prepared.items():
        sim._rx_native_recurrent[name].module.__dict__.update(state)
    for q, encodings in changes.items():
        q.load_encodings(encodings)
    if not verify:
        bypass_redundant_qdq(sim)
