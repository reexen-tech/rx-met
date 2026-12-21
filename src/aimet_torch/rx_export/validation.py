"""Validate the final export against encodings collected independently from QuantSim.

Validate the calibrated values and their ownership in the final ONNX graph.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
import inspect
import math

import onnx
import torch

from aimet_common.compiler_artifacts import load_compiler_encodings
from aimet_common.compiler_encoding_coverage import validate_live_encoding_coverage
from aimet_common.compiler_encodings import finalize_compiler_encodings
from aimet_common.compiler_graph_validation import validate_compiler_encoding_graph
from aimet_torch.native_recurrent import named_native_recurrent
from aimet_torch.v2.utils import flatten_nn_module_list
from .postprocess.encodings_ops import postprocess_encodings_inplace


def _fail(errors: list[str]) -> None:
    if errors:
        details = '\n'.join(f'  - {error}' for error in errors[:20])
        if len(errors) > 20:
            details += f'\n  ... {len(errors) - 20} more errors'
        raise RuntimeError(f'Export artifact validation failed:\n{details}')


@contextmanager
def observe_non_tensor_inputs(model):
    """Find input slots that never receive floating tensors in the export run.

    Inspect the unquantized copy so missing calibration cannot prevent this
    observation. Scalars such as Pow's exponent are not quantized by AIMET.
    An unobserved slot is never exempted from the calibration requirement.
    """
    floating_slots = set()
    scalar_slots = set()

    def has_float_tensor(value):
        if isinstance(value, torch.Tensor):
            return value.is_floating_point()
        if isinstance(value, (tuple, list)):
            return any(has_float_tensor(item) for item in value)
        if isinstance(value, dict):
            return any(has_float_tensor(item) for item in value.values())
        return False

    with ExitStack() as stack:
        for name, module in model.named_modules():
            signature = inspect.signature(module.forward)
            def observe(module, args, kwargs, name=name, signature=signature):
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                values = []
                for param, value in bound.arguments.items():
                    if signature.parameters[param].kind == inspect.Parameter.VAR_POSITIONAL:
                        values.extend(value)
                    elif signature.parameters[param].kind != inspect.Parameter.VAR_KEYWORD:
                        values.append(value)
                for index, value in enumerate(values):
                    key = (name, index)
                    if has_float_tensor(value):
                        floating_slots.add(key)
                        scalar_slots.discard(key)
                    elif key not in floating_slots:
                        scalar_slots.add(key)
            handle = module.register_forward_pre_hook(observe, with_kwargs=True)
            stack.callback(handle.remove)
        yield scalar_slots


def collect_expected_encodings(model, non_tensor_inputs=()) -> dict:
    """Snapshot every enabled quantizer independently of exporter-generated files.

    A None/disabled quantizer needs no encoding. An enabled but uninitialized
    quantizer is an error, including one never exercised during calibration.
    Native recurrent operators own their internal grids and packing protocol.
    """
    expected = {'activation_encodings': {}, 'param_encodings': {}}
    errors = []
    native = list(named_native_recurrent(model))
    native_names = {name for name, _, _ in native}

    def read_quantizer(quantizer, path):
        if quantizer is None or not getattr(quantizer, 'enabled', True):
            return None
        if not quantizer.is_initialized():
            errors.append(f'{path}: enabled quantizer is not calibrated')
            return None
        encoding = quantizer.get_encodings()
        if encoding is None:
            errors.append(f'{path}: missing quantization parameters')
            return None
        entries = encoding.to_qnn_encoding_dict('0.6.1')
        if not entries:
            errors.append(f'{path}: empty quantization parameters')
            return None
        return entries

    for name, module in model.named_modules():
        if any(name == prefix or name.startswith(prefix + '.') for prefix in native_names):
            continue
        activation = {}
        for kind in ('input', 'output'):
            quantizers = flatten_nn_module_list(getattr(module, f'{kind}_quantizers', []))
            slots = {}
            for index, quantizer in enumerate(quantizers):
                if kind == 'input' and (name, index) in non_tensor_inputs:
                    continue
                values = read_quantizer(quantizer, f'{name}.{kind}[{index}]')
                if values is not None:
                    # AIMET's module-boundary activation schema stores one record.
                    if len(values) != 1:
                        errors.append(f'{name}.{kind}[{index}]: unsupported multi-record activation encoding')
                    slots[str(index)] = values[0]
            if slots:
                export = getattr(module, f'export_{kind}_encodings', None)
                if export is not None:
                    for index, values in enumerate(export('0.6.1')):
                        if values is not None:
                            slots[str(index)] = values[0]
                activation[kind] = slots
        if activation:
            expected['activation_encodings'][name] = activation
        for param, quantizer in getattr(module, 'param_quantizers', {}).items():
            key = f'{name}.{param}'
            values = read_quantizer(quantizer, key)
            if values is not None:
                expected['param_encodings'][key] = values

    _fail(errors)
    # Use the same public schema transformations as export, including optimized
    # GRU internal-op grouping, bidirectional packing and per-channel compaction.
    postprocess_encodings_inplace(expected, verbose=False)
    for name, module, _ in native:
        if not module.use_quantization:
            continue
        if not module.is_calibrated():
            errors.append(f'{name}: enabled recurrent quantizer is not calibrated')
            continue
        module.export_quant_params_to_aimet_format(expected, module_name=name)
    _fail(errors)
    return finalize_compiler_encodings(expected)


def _compare(expected, actual, path: str, errors: list[str]) -> None:
    """Require every expected field, port and channel, with its calibrated value."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            errors.append(f'{path}: expected an encoding object')
            return
        for key, value in expected.items():
            if key not in actual:
                errors.append(f'{path}.{key}: missing quantization parameters')
            else:
                _compare(value, actual[key], f'{path}.{key}', errors)
        # The shared coverage check handles extra records in the top-level maps.
        if path not in ('encodings', 'encodings.activation_encodings', 'encodings.param_encodings'):
            for key in actual.keys() - expected.keys():
                errors.append(f'{path}.{key}: unexpected encoding field or port')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            errors.append(f'{path}: encoding channel/entry count mismatch (expected {len(expected)})')
            return
        for index, (left, right) in enumerate(zip(expected, actual)):
            _compare(left, right, f'{path}[{index}]', errors)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if (not isinstance(actual, (int, float)) or isinstance(actual, bool)
                or not math.isfinite(actual)
                or actual != expected):
            errors.append(f'{path}: encoding value differs from QuantSim ({actual!r}, expected {expected!r})')
    elif actual != expected:
        errors.append(f'{path}: encoding value differs from QuantSim ({actual!r}, expected {expected!r})')


def validate_exported_artifacts(onnx_path: str, encodings_path: str, expected: dict,
                                *, scalar_inputs=(), reference_graph=None,
                                disabled_recurrent=None, float_inputs=None) -> set:
    """Fail unless the final ONNX is valid and all required encodings survived.

    ``expected`` must come from collect_expected_encodings, never from an
    exporter-generated JSON file: that file may already have lost encodings.
    Also require exact encoding coverage for enabled quantizers and validate
    the ownership of the records against the final graph.
    ``disabled_recurrent`` maps module names to ONNX types, captured from
    QuantSim. Never derive these exemptions from the exported encodings file.
    """
    errors = []
    disabled_recurrent = dict(disabled_recurrent or {})
    for name, op_type in disabled_recurrent.items():
        if not isinstance(name, str) or not name or op_type not in ('GRU', 'LSTM'):
            errors.append(f'Invalid disabled recurrent declaration: {name!r}: {op_type!r}')
    _fail(errors)
    graph = None
    try:
        onnx.checker.check_model(onnx_path, full_check=True)
        graph = onnx.load(onnx_path)
        counts = Counter(node.name for node in graph.graph.node if node.name)
        for name, count in counts.items():
            if count > 1:
                errors.append(f'ONNX node {name}: duplicate name ({count})')
        for name, op_type in disabled_recurrent.items():
            matches = sum(node.name == name and node.op_type == op_type
                          and node.domain in ('', 'ai.onnx') for node in graph.graph.node)
            if matches != 1:
                errors.append(f'{name}: expected one ONNX {op_type} for disabled recurrent layer, found {matches}')
        # Recurrent entries are packed for a single, named ONNX operator.
        for name, entry in expected['activation_encodings'].items():
            for op_type in ('GRU', 'LSTM'):
                if entry.get(f'is_{op_type}'):
                    matches = sum(node.name == name and node.op_type == op_type
                                  for node in graph.graph.node)
                    if matches != 1:
                        errors.append(f'{name}: expected one ONNX {op_type}, found {matches}')
    except Exception as exc:
        errors.append(f'ONNX {onnx_path}: {exc}')
    try:
        actual = load_compiler_encodings(encodings_path)
        _compare(expected, actual, 'encodings', errors)
        if graph is not None and isinstance(actual, dict):
            excluded = actual.get('excluded_layers') or []
            if not isinstance(excluded, list) or any(not isinstance(name, str) for name in excluded):
                errors.append('encodings.excluded_layers: expected a list of module names')
                excluded = []
            for name, entry in expected['activation_encodings'].items():
                if name in excluded and any(entry.get(f'is_{kind}') for kind in ('GRU', 'LSTM')):
                    errors.append(f'{name}: enabled recurrent layer is listed in excluded_layers')
            for name in disabled_recurrent:
                if name not in excluded:
                    errors.append(f'{name}: disabled recurrent layer missing from excluded_layers')
                activations = actual.get('activation_encodings', {})
                params = actual.get('param_encodings', {})
                if ((isinstance(activations, dict) and name in activations)
                        or (isinstance(params, dict) and any(key.startswith(name + '.') for key in params))):
                    errors.append(f'{name}: disabled recurrent layer has quantization encodings')
            float_consumers = validate_compiler_encoding_graph(
                graph, actual, reference_graph=reference_graph, scalar_inputs=scalar_inputs,
                float_consumers=float_inputs,
            )
            validate_live_encoding_coverage(expected, actual)
    except (OSError, ValueError) as exc:
        errors.append(f'encodings {encodings_path}: {exc}')
    _fail(errors)
    return float_consumers
