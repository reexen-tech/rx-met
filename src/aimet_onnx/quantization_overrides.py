"""Persist effective RX exclusions alongside raw quantizer encodings."""

from collections import Counter

import numpy as np


OVERRIDES_KEY = 'rx_quantization_overrides'
PORTS_KEY = 'rx_port_exclusions'


def export_port_exclusions(sim):
    """Logical ports can be disabled independently of an active tensor-wide grid."""
    if not hasattr(sim, '_rx_disabled_input_ports') and not hasattr(sim, '_rx_disabled_output_ports'):
        return None
    ports = {side: sorted(getattr(sim, f'_rx_disabled_{side}_ports', ()))
             for side in ('input', 'output')}
    return {'version': 1, **ports}


def validate_port_exclusions(sim, document, legacy_snapshot=None):
    raw = document.get(PORTS_KEY, legacy_snapshot)
    if PORTS_KEY not in document and raw is None:
        return None
    if (not isinstance(raw, dict) or set(raw) != {'version', 'input', 'output'}
            or type(raw['version']) is not int or raw['version'] != 1):
        raise ValueError('Invalid RX port exclusion metadata')
    model = _source_model(sim)
    nodes = {node.name: node for node in model.graph.node}
    counts = Counter(node.name for node in model.graph.node)
    encoded = _encoding_names(document)
    result = {}
    for side in ('input', 'output'):
        ports = set()
        if not isinstance(raw[side], list):
            raise ValueError(f'Invalid RX {side} port exclusions')
        for item in raw[side]:
            if (not isinstance(item, (list, tuple)) or len(item) != 2
                    or not isinstance(item[0], str) or type(item[1]) is not int):
                raise ValueError(f'Invalid RX {side} port: {item!r}')
            name, i = port = tuple(item)
            if counts[name] != 1 or name in getattr(sim, '_rx_native_recurrent', {}):
                raise ValueError(f'Unknown or non-generic RX port owner {name!r}')
            tensors = getattr(nodes[name], side)
            if not 0 <= i < len(tensors) or not tensors[i] or port in ports:
                raise ValueError(f'Invalid or duplicated RX port {name}.{side}[{i}]')
            tensor = tensors[i]
            roles = sim._input_roles
            dtype = sim.activation_dtypes.get(tensor)
            if ((side == 'input' and roles.is_control_port(name, i))
                    or tensor in roles.control_only or dtype is None or np.dtype(dtype).kind != 'f'):
                raise ValueError(f'RX exclusion on a control or non-floating port: {name}.{side}[{i}]')
            if side == 'input':
                # An encoded producer may still feed this excluded consumer port.
                owned = getattr(sim, '_rx_input_quantizers', {}).get(port)
            else:
                group = getattr(sim, '_rx_linear_groups', {}).get(name)
                owned = group['output'] if group and i == 0 else tensors[i]
            if owned in encoded:
                raise ValueError(f'RX excluded port {name}.{side}[{i}] also has an active encoding')
            ports.add(port)
        result[side] = ports
    return result


def export_quantization_overrides(sim):
    disabled_ids = getattr(sim, '_rx_explicit_disabled_quantizers', set())
    disabled = sorted(name for name, quantizer in sim.qc_quantize_op_dict.items()
                      if id(quantizer) in disabled_ids and not quantizer.enabled)
    excluded = sorted(set(getattr(sim, '_excluded_layer_names', ())))
    if not disabled and not excluded:
        return None
    return {'schema_version': 1, 'disabled_quantizers': disabled, 'excluded_layers': excluded}


def _encoding_names(document):
    names = set()
    for section in ('activation_encodings', 'param_encodings', 'encodings'):
        entries = document.get(section, {})
        if isinstance(entries, dict):
            names.update(entries)
        elif isinstance(entries, list):
            names.update(entry['name'] for entry in entries
                         if isinstance(entry, dict) and isinstance(entry.get('name'), str))
    return names


def _source_model(sim):
    model = getattr(sim, '_rx_normalized_model', None)
    if model is None:
        model = getattr(sim, '_rx_original_onnx', None)
    return sim.model.model if model is None else model


def _owned_quantizer_names(sim, node):
    owned = set(node.output) | (set(node.input) & set(sim.param_names))
    group = getattr(sim, '_rx_linear_groups', {}).get(node.name)
    if group is not None:
        owned.add(group['output'])
    owned.update(alias for (owner, _), alias in getattr(sim, '_rx_input_quantizers', {}).items()
                 if owner == node.name)
    return owned


def validate_quantization_overrides(sim, document):
    """Validate exclusion declarations before any quantizer or native state loads."""
    state = document.get(OVERRIDES_KEY)
    if state is None:
        return None
    fields = {'schema_version', 'disabled_quantizers', 'excluded_layers'}
    if (not isinstance(state, dict) or set(state) != fields
            or type(state['schema_version']) is not int or state['schema_version'] != 1):
        raise ValueError('Invalid RX quantization override metadata')
    for field in ('disabled_quantizers', 'excluded_layers'):
        values = state[field]
        if (not isinstance(values, list) or any(not isinstance(name, str) or not name for name in values)
                or len(set(values)) != len(values)):
            raise ValueError(f'Invalid RX quantization override {field}')
    unknown = set(state['disabled_quantizers']) - sim.qc_quantize_op_dict.keys()
    if unknown:
        raise ValueError('RX overrides name unknown quantizers: ' + ', '.join(sorted(unknown)))
    encoded = _encoding_names(document)
    disabled_ids = {id(sim.qc_quantize_op_dict[name]) for name in state['disabled_quantizers']}
    encoded_ids = {id(sim.qc_quantize_op_dict[name]) for name in encoded
                   if name in sim.qc_quantize_op_dict}
    conflict = {name for name in encoded if name in sim.qc_quantize_op_dict
                and id(sim.qc_quantize_op_dict[name]) in disabled_ids}
    if conflict:
        raise ValueError('RX disabled or shared quantizers also have encodings: ' + ', '.join(sorted(conflict)))
    model = _source_model(sim)
    counts = Counter(node.name for node in model.graph.node)
    nodes = {node.name: node for node in model.graph.node}
    native = getattr(sim, '_rx_native_recurrent', {})
    for name in state['excluded_layers']:
        if counts[name] != 1 or name in native:
            raise ValueError(f'RX overrides name unknown or non-generic excluded layer: {name}')
        node = nodes[name]
        owned = _owned_quantizer_names(sim, node)
        owned_ids = {id(sim.qc_quantize_op_dict[tensor]) for tensor in owned
                     if tensor in sim.qc_quantize_op_dict}
        if owned & encoded or owned_ids & encoded_ids:
            raise ValueError(f'RX excluded layer {name} still has active owned encodings')
    return {field: list(state[field]) for field in ('disabled_quantizers', 'excluded_layers')}


def restore_quantization_overrides(sim, state, ports=None, *, loaded_names=(), partial=False):
    # A complete legacy file describes tensor grids and layer exclusions. It
    # cannot declare a per-port exception inherited from the *target* simulation.
    for side in ('input', 'output'):
        attribute = f'_rx_disabled_{side}_ports'
        if ports is not None:
            setattr(sim, attribute, set(ports[side]))
        elif not partial:
            setattr(sim, attribute, set())
        elif getattr(sim, attribute, None):
            nodes = {node.name: node for node in _source_model(sim).graph.node}
            remaining = set()
            for port in getattr(sim, attribute):
                name, i = port
                tensor = getattr(nodes[name], side)[i]
                if side == 'input':
                    tensor = getattr(sim, '_rx_input_quantizers', {}).get(port, tensor)
                elif i == 0 and name in getattr(sim, '_rx_linear_groups', {}):
                    tensor = sim._rx_linear_groups[name]['output']
                if tensor not in loaded_names:
                    remaining.add(port)
            setattr(sim, attribute, remaining)
    sim.__dict__.pop('_rx_last_effective', None)
    if state is None:
        disabled = getattr(sim, '_rx_explicit_disabled_quantizers', set())
        if disabled:
            inactive = {id(quantizer) for quantizer in sim.qc_quantize_op_dict.values()
                        if not quantizer.enabled}
            sim._rx_explicit_disabled_quantizers = disabled & inactive
        excluded = getattr(sim, '_excluded_layer_names', ())
        if excluded:
            nodes = {node.name: node for node in _source_model(sim).graph.node}
            sim._excluded_layer_names = [name for name in excluded if name not in nodes or not any(
                tensor in sim.qc_quantize_op_dict and sim.qc_quantize_op_dict[tensor].enabled
                for tensor in _owned_quantizer_names(sim, nodes[name]))]
        return
    for name in state['disabled_quantizers']:
        sim.qc_quantize_op_dict[name].enabled = False
    sim._rx_explicit_disabled_quantizers = {
        id(sim.qc_quantize_op_dict[name]) for name in state['disabled_quantizers']}
    sim._excluded_layer_names = list(state['excluded_layers'])
