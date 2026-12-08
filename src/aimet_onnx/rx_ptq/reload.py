"""Restore ONNX simulation grids from the compiler JSON and its companion graph."""

from __future__ import annotations

import copy
import json

import numpy as np
from onnx import helper

from aimet_common import libpymo
from aimet_common.defs import QuantizationDataType
from aimet_common.quantization_grid import IntegerGrid, integer_bounds
from aimet_onnx.quantization_overrides import (
    PORTS_KEY, export_port_exclusions, export_quantization_overrides, validate_port_exclusions,
)
from .recurrent import load_compiler_native_encodings, native_recurrent
from .rules import _id, _local_input, reconcile_loaded_ports, set_float_rounding

SIMULATION_METADATA_PROPERTY = "rx_met.simulation"


def attach_simulation_metadata(model, sim, bindings, rules):
    """Keep port ownership and evaluation rounding with the clean graph."""
    overrides = export_quantization_overrides(sim) or {}
    metadata = {
        "version": 1,
        "bindings": bindings,
        "rules": rules,
        "param_type": str(sim._param_type),
        "activation_type": str(sim._activation_type),
        "port_exclusions": export_port_exclusions(sim),
        "disabled_quantizers": overrides.get("disabled_quantizers", []),
    }
    properties = {entry.key: entry.value for entry in model.metadata_props}
    properties[SIMULATION_METADATA_PROPERTY] = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"))
    helper.set_model_props(model, properties)


def read_simulation_metadata(model):
    entries = [entry.value for entry in model.metadata_props if entry.key == SIMULATION_METADATA_PROPERTY]
    if not entries:
        return None
    if len(entries) != 1:
        raise ValueError("Duplicate ONNX simulation metadata")
    metadata = json.loads(entries[0])
    if (not isinstance(metadata, dict) or metadata.get("version") != 1
            or not isinstance(metadata.get("bindings"), dict)
            or not isinstance(metadata.get("disabled_quantizers"), list)):
        raise ValueError("Invalid ONNX simulation metadata")
    return metadata


def _load_grid(name, quantizer, record):
    bits = record["bitwidth"]
    kind = record["enc_type"]
    quantizer.use_strict_symmetric = False
    quantizer.bitwidth = bits
    if record["dtype"] == f"FLOAT{bits}":
        quantizer.data_type = QuantizationDataType.float
        quantizer.op_mode = libpymo.TensorQuantizerOpMode.quantizeDequantize
    else:
        grid = IntegerGrid.from_compiler_record(record)
        symmetric = record["is_symmetric"] == "True"
        bounds = (grid.qmin, grid.qmax)
        strict = bounds != integer_bounds(bits, grid.signed)
        if strict and (not (grid.signed and symmetric)
                       or bounds != integer_bounds(bits, grid.signed, strict=True)):
            raise ValueError(f"{name}: unsupported simulator integer bounds {bounds}")
        quantizer.data_type = QuantizationDataType.int
        quantizer.signed = grid.signed
        quantizer.use_symmetric_encodings = symmetric
        quantizer.use_strict_symmetric = strict
        if kind not in ("PER_TENSOR", "PER_CHANNEL"):
            raise ValueError(f"{name}: unsupported simulator grid {kind}")
        if kind == "PER_CHANNEL":
            params = quantizer.tensor_quantizer_params
            if params is None or params.channel_axis is None:
                raise ValueError(f"{name}: no parameter channel axis for a per-channel grid")
            axis = record.get("axis", record.get("quantized_dimension"))
            if axis is not None:
                quantizer.tensor_quantizer_params = copy.copy(params)
                quantizer.tensor_quantizer_params.channel_axis = axis
        quantizer.enable_per_channel_quantization(kind == "PER_CHANNEL")

        scales, offsets = np.broadcast_arrays(grid.scale, grid.additive_offset(index_domain=True))
        encodings = []
        for scale, offset in zip(scales.flat, offsets.flat):
            encoding = libpymo.TfEncoding()
            encoding.bw = bits
            encoding.delta = float(scale)
            encoding.offset = int(offset)
            encoding.min = encoding.delta * encoding.offset
            encoding.max = encoding.delta * (grid.qmax - grid.qmin + encoding.offset)
            encodings.append(encoding)
        quantizer.load_encodings(encodings)
    quantizer.enabled = True
    quantizer.freeze_encodings()


def _resolve_record(name, binding, payload):
    if not isinstance(binding, dict) or ("record" in binding) == ("encoding" in binding):
        raise ValueError(f"{name}: invalid simulation grid binding")
    if "encoding" in binding:
        return binding["encoding"]
    reference = binding["record"]
    if (not isinstance(reference, list) or not all(isinstance(part, str) for part in reference)
            or not (len(reference) == 2 and reference[0] == "param_encodings"
                    or len(reference) == 4 and reference[0] == "activation_encodings"
                    and reference[2] in ("input", "output"))):
        raise ValueError(f"{name}: invalid compiler encoding reference {reference!r}")
    result = payload
    for key in reference:
        if not isinstance(result, dict) or key not in result:
            raise ValueError(f"{name}: missing compiler encoding {'.'.join(reference)}")
        result = result[key]
    return result


def _legacy_bindings(sim, payload):
    """Resolve compiler-only pairs written before port ownership was recorded."""
    bindings = {}
    activations = payload["activation_encodings"]
    graph = sim._rx_normalized_model.graph
    native = native_recurrent(sim)
    native_parameters = set().union(*(adapter.parameter_names for adapter in native.values()))
    for name in payload["param_encodings"].keys() - native_parameters:
        bindings[name] = {"record": ["param_encodings", name]}
    for node in graph.node:
        if node.name in native:
            continue
        for index, tensor in enumerate(node.output):
            if str(index) in activations.get(node.name, {}).get("output", {}):
                bindings[tensor] = {"record": ["activation_encodings", node.name, "output", str(index)]}
    graph_inputs = {value.name for value in graph.input}
    graph_outputs = {value.name for value in graph.output}
    disabled = []
    for node in graph.node:
        if node.name in native:
            continue
        for index, tensor in enumerate(node.input):
            if (not tensor or sim._input_roles.is_control_port(node.name, index)
                    or not sim._is_quantizable_dtype(tensor) or tensor in sim.param_names):
                continue
            record = activations.get(node.name, {}).get("input", {}).get(str(index))
            if record is None:
                disabled.append([node.name, index])
                continue
            binding = {"record": ["activation_encodings", node.name, "input", str(index)]}
            if tensor not in bindings and tensor in graph_inputs & graph_outputs:
                bindings[tensor] = binding
            if tensor in bindings and _resolve_record(tensor, bindings[tensor], payload) == record:
                continue
            alias = _id(node.name, "input", index)
            bindings[alias] = {**binding, "port": [node.name, index]}
    return bindings, {"version": 1, "input": disabled, "output": []}


def validate_restored_compiler_encodings(saved, restored, propagated_ports):
    """Allow omitted inheritance records while checking every saved record exactly."""
    if restored == saved:
        return

    saved_activations = saved["activation_encodings"]
    restored_activations = copy.deepcopy(restored["activation_encodings"])
    for name, direction, index in propagated_ports:
        if index in saved_activations.get(name, {}).get(direction, {}):
            continue
        node_encodings = restored_activations[name]
        direction_encodings = node_encodings[direction]
        del direction_encodings[index]
        if not direction_encodings:
            del node_encodings[direction]
        if not node_encodings:
            del restored_activations[name]

    if {**restored, "activation_encodings": restored_activations} != saved:
        raise RuntimeError("Restored quantizers do not match the saved compiler encodings")


def restore_compiler_grids(sim, payload, metadata):
    if metadata is None:
        bindings, exclusions = _legacy_bindings(sim, payload)
        disabled_quantizers = []
    else:
        bindings = metadata["bindings"]
        exclusions = metadata["port_exclusions"]
        disabled_quantizers = metadata["disabled_quantizers"]
    records = {name: _resolve_record(name, binding, payload) for name, binding in bindings.items()}

    set_float_rounding(sim, False)
    graph = sim.model.model.graph
    nodes = {node.name: node for node in sim._rx_normalized_model.graph.node}
    runtime = {node.name: node for node in graph.node}
    occupied = {name for node in graph.node for name in (*node.input, *node.output, node.name) if name}
    pending = []
    changed = False
    for name, binding in bindings.items():
        if "port" in binding:
            owner, index = binding["port"]
            node = nodes.get(owner)
            if (node is None or owner in native_recurrent(sim) or type(index) is not int
                    or not 0 <= index < len(node.input) or name != _id(owner, "input", index)
                    or sim._input_roles.is_control_port(owner, index)
                    or not sim._is_quantizable_dtype(node.input[index])):
                raise ValueError(f"{name}: invalid consumer port binding {binding['port']!r}")
            if name not in sim.qc_quantize_op_dict:
                _local_input(sim, node, index, None, runtime[owner], pending, occupied, {})
        elif name not in sim.qc_quantize_op_dict:
            if not sim._is_tensor_quantizable(name):
                raise ValueError(f"{name}: cannot insert quantizer for the saved compiler grid")
            is_param = name in payload["param_encodings"]
            sim._insert_quantizer(name, is_param=is_param)
            (sim.param_names if is_param else sim.activation_names).append(name)
            changed = True
    graph.node.extend(pending)

    active = {}
    for name, record in records.items():
        quantizer = sim.qc_quantize_op_dict[name]
        if quantizer in active and active[quantizer] != record:
            raise ValueError(f"{name}: conflicting compiler records for a shared simulator grid")
        active[quantizer] = record
    for quantizer in sim.qc_quantize_op_dict.values():
        quantizer.enabled = False
    for name, record in records.items():
        quantizer = sim.qc_quantize_op_dict[name]
        if not quantizer.enabled:
            _load_grid(name, quantizer, record)
    load_compiler_native_encodings(sim, payload, allow_overwrite=False)
    sim._excluded_layer_names = sorted(set(payload.get("excluded_layers", ())) - native_recurrent(sim).keys())
    ports = validate_port_exclusions(sim, {PORTS_KEY: exclusions, "encodings": records}) if exclusions is not None else None
    sim._rx_disabled_input_ports = ports["input"] if ports is not None else set()
    sim._rx_disabled_output_ports = ports["output"] if ports is not None else set()
    sim._rx_explicit_disabled_quantizers = {
        id(sim.qc_quantize_op_dict[name]) for name in disabled_quantizers
        if name in sim.qc_quantize_op_dict and not sim.qc_quantize_op_dict[name].enabled
    }
    sim._rx_expected_quantizers = frozenset(records)
    sim._rx_expected_native_recurrent = frozenset(
        name for name in native_recurrent(sim) if name in payload["activation_encodings"]
    )
    sim.quant_args = payload.get("quantizer_args", {})
    sim.__dict__.pop("_rx_last_effective", None)
    reconcile_loaded_ports(sim)

    if getattr(sim, "_rx_float_ports", ()):
        sim._rx_nodes_before_rounding = copy.deepcopy(list(graph.node))
        set_float_rounding(sim, True)
    elif changed or pending:
        sim._producers = {name: node for node in graph.node for name in node.output if name}
        sim._rebuild_session()
