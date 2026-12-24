"""Apply resolved rx-met rules to Torch's prepared module ports."""

from __future__ import annotations

import copy
import inspect
import weakref
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch.utils import _pytree
from aimet_common.control_ports import is_control_input
from aimet_common.rx_config import activation_channel_axis, validate_fused_port

from aimet_torch._base.nn.modules import custom
from aimet_torch.native_recurrent import named_native_recurrent
from aimet_torch.onnx_utils import map_torch_types_to_onnx
from aimet_torch.utils import get_param_channel_axis
from aimet_torch.v2.quantization.affine import QuantizeDequantize

_collecting = ContextVar("rx_collecting_encodings", default=False)


@contextmanager
def calibration():
    token = _collecting.set(True)
    try:
        yield
    finally:
        _collecting.reset(token)


def _floating(value):
    return any(
        isinstance(v, torch.Tensor) and v.is_floating_point()
        for v in _pytree.tree_leaves(value)
    )


def _arguments(mod, args, kwargs):
    if not kwargs:
        return list(args)
    return list(
        inspect.signature(mod.forward).bind_partial(*args, **kwargs).arguments.values()
    )


@contextmanager
def trace_ports(model):
    """Observe dtypes and tensor shapes during construction-time forwards."""
    traced, shapes, handles = {}, {}, []
    producers, edges, views = {}, set(), {}

    def base(value):
        # A full transpose/reshape preserves per-tensor values. Partial views
        # and in-place changes cannot inherit the originating grid.
        root = value._base
        if root is not None and root.numel() == value.numel() and root.dtype == value.dtype:
            return root
        return value

    def tensors(values):
        for i, value in enumerate(values):
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                yield i, value

    for name, mod in model.named_modules():
        if not (
            hasattr(mod, "input_quantizers") or getattr(mod, "owns_quantization", False)
        ):
            continue

        def capture(m, args, kwargs, output, name=name):
            outs = list(output) if isinstance(output, (tuple, list)) else [output]
            ins = _arguments(m, args, kwargs)
            if not torch.jit.is_tracing():
                # Track recurrent states separately from the public tuple's roles.
                if getattr(m, "owns_quantization", False):
                    if len(outs) == 2 and isinstance(outs[1], tuple):
                        outs = [outs[0], *outs[1]]
                    if len(ins) == 2 and isinstance(ins[1], tuple):
                        ins = [ins[0], *ins[1]]
                for i, value in tensors(ins):
                    root = base(value)
                    source = producers.get(id(root))
                    if source and source[0]() is root and (root.is_inference() or source[1] == root._version):
                        edge = (source[2], source[3], name, i)
                        edges.add(edge)
                        if source[4]() is not value:
                            # A shared per-channel QDQ needs the same broadcast
                            # shape and the same channel at each storage address.
                            shape, strides, offset = source[5]
                            axes = {axis for axis, (size, stride) in enumerate(zip(shape, strides))
                                    if len(shape) == value.ndim and size == value.size(axis)
                                    and stride == value.stride(axis) and offset == value.storage_offset()
                                    and sorted(zip(shape, strides)) == sorted(zip(value.shape, value.stride()))}
                            views.setdefault(edge, axes).intersection_update(axes)
                for i, value in tensors(outs):
                    root = base(value)
                    version = None if root.is_inference() else root._version
                    geometry = tuple(value.shape), value.stride(), value.storage_offset()
                    producers[id(root)] = weakref.ref(root), version, name, i, weakref.ref(value), geometry
            new = (
                [_floating(x) for x in ins],
                [_floating(x) for x in outs],
            )
            if not torch.jit.is_tracing():
                shapes[name] = tuple(
                    [(tuple(x.shape), x.device) if isinstance(x, torch.Tensor) and x.is_floating_point()
                     else (None, None) for x in values]
                    for values in (ins, outs)
                )
            if name not in traced:
                traced[name] = new
            else:
                from itertools import zip_longest

                traced[name] = tuple(
                    [a or b for a, b in zip_longest(old, seen, fillvalue=False)]
                    for old, seen in zip(traced[name], new)
                )

        handles.append(mod.register_forward_hook(capture, with_kwargs=True))
    try:
        yield traced, shapes, edges, views
    finally:
        for handle in handles:
            handle.remove()


def _cast(value, dtype):
    if dtype is None:
        return value
    target = getattr(torch, dtype)

    def cast_tensor(x):
        if isinstance(x, torch.Tensor) and x.is_floating_point() and x.dtype != target:
            return x.to(target).to(x.dtype)
        return x

    return _pytree.tree_map(cast_tensor, value)


def _rounding_enabled(mod):
    return not (
        mod.training
        or _collecting.get()
        or torch.onnx.is_in_onnx_export()
        or torch.jit.is_tracing()
    )


def _cast_inputs(mod, args, kwargs):
    if not _rounding_enabled(mod):
        return
    inputs, _ = mod._rx_fp_ports
    args = tuple(
        _cast(x, inputs[i]) if i < len(inputs) else x for i, x in enumerate(args)
    )
    if kwargs:
        names = list(inspect.signature(mod.forward).parameters)
        kwargs = {
            k: _cast(v, inputs[names.index(k)])
            if k in names and names.index(k) < len(inputs)
            else v
            for k, v in kwargs.items()
        }
    return args, kwargs


def _cast_outputs(mod, args, output):
    if not _rounding_enabled(mod):
        return
    _, outputs = mod._rx_fp_ports
    if len(outputs) == 1:
        return _cast(output, outputs[0])
    if isinstance(output, (tuple, list)):
        children, spec = _pytree.tree_flatten(output)
        converted = [
            _cast(x, outputs[i]) if i < len(outputs) else x
            for i, x in enumerate(children)
        ]
        return _pytree.tree_unflatten(converted, spec)
    return output


def registered_operator_types(*, builtins_only=False):
    from aimet_torch.v2.nn import QuantizationMixin
    from aimet_torch.v2.nn.fake_quant import _legacy_impl

    return {_operator_type(cls) for registry in (QuantizationMixin, _legacy_impl.FakeQuantizationMixin)
            for source, cls in registry.cls_to_qcls.items()
            if not builtins_only or source.__module__.startswith(("torch.nn.", "aimet_torch."))}


def _onnx_type(module):
    return _operator_type(type(module))


def _is_control_input(module, op_type, index):
    """Map Torch call arguments to ONNX ports without renumbering data grids."""
    if isinstance(module, (custom.Max, custom.Min)):
        # The tensor overload is elementwise. A dim argument is already
        # excluded by its non-floating type during tracing.
        return False
    if isinstance(module, custom.Where):
        op_type = "Where"
    elif isinstance(module, custom.Interpolate):
        # interpolate(X, size, scale_factor, ...) has no roi argument.
        op_type = "Resize"
        if index == 1:
            index = 3
    elif isinstance(module, torch.nn.Embedding):
        index = 1  # Gather's data input is the embedding weight.
    elif isinstance(module, (custom.Gather, custom.IndexSelect, custom.Select)) and index == 2:
        index = 1  # Torch passes dim before the index tensor.
    elif isinstance(module, custom.Pad) and index == 3:
        index = 2  # F.pad's fourth argument is constant_value, not axes.
    return is_control_input(op_type, index)


def _operator_type(module_type):
    for cls in module_type.__mro__:
        names = map_torch_types_to_onnx.get(cls)
        if names:
            return names[0]
    return module_type.__name__.removeprefix("Quantized")


def _make_grid(module, role, original, fields, default_bw, scheme=None, percentile=None,
               *, activation_shape=None, device=None):
    enabled = fields.get("is_quantized", original is not None)
    if not enabled:
        return None
    # A setting on a disabled port can only create a grid through an explicit enable.
    if original is None and not fields.get("is_quantized"):
        return None
    if original is not None and not hasattr(original, "signed"):
        # A float QuantSim owns floating parameter/port grids. Its constructor
        # determines their format; the ordinary integer recipe applies to integer sims.
        return original

    shape = tuple(original.shape) if original is not None else ()
    if activation_shape is not None:
        shape = activation_shape
    param = getattr(module, role, None) if role else None
    from aimet_torch.v2.nn import BaseQuantizationMixin

    if (
        role
        and "per_channel_quantization" in fields
        and isinstance(param, torch.Tensor)
        and isinstance(module, BaseQuantizationMixin)
    ):
        shape = ()
        if fields["per_channel_quantization"] and param.ndim:
            axis = get_param_channel_axis(module, role)
            if axis is None:
                raise ValueError(
                    f"{type(module).__name__}.{role}: no parameter channel axis"
                )
            shape = tuple(
                size if i == axis else 1 for i, size in enumerate(param.shape)
            )
    bw = fields.get(
        "bitwidth", original.bitwidth if original is not None else default_bw
    )
    sym = fields.get(
        "is_symmetric", original.symmetric if original is not None else True
    )
    signed = fields.get("signed", original.signed if original is not None else True)
    if (
        original is not None
        and tuple(original.shape) == shape
        and original.bitwidth == bw
        and original.symmetric == sym
        and original.signed == signed
    ):
        return original
    if original is not None and tuple(original.shape) == shape:
        grid = copy.deepcopy(original)
        grid.bitwidth = bw
        grid.signed = signed
        grid.symmetric = sym
        return grid
    analyzer = None
    if original is not None:
        if getattr(original, "block_size", None) is not None:
            raise ValueError(
                f"{role}: changing the granularity of a block quantizer is unsupported"
            )
        analyzer = copy.deepcopy(original.encoding_analyzer)
        analyzer.observer.shape = shape
        analyzer.observer.reset_stats()
    if original is None and scheme is not None:
        from aimet_common.defs import QuantizationDataType
        from aimet_torch.v2._builder import _V2LazyQuantizer
        factory = _V2LazyQuantizer(bw, "nearest", scheme, use_symmetric_encodings=sym,
                                   enabled_by_default=True, data_type=QuantizationDataType.int)
        analyzer = factory._get_v2_encoding_analyzer(shape)
        if percentile is not None and hasattr(analyzer, "set_percentile"):
            analyzer.set_percentile(percentile)
    options = {"encoding_analyzer": analyzer} if analyzer is not None else {}
    grid = QuantizeDequantize(
        shape=shape, bitwidth=bw, symmetric=sym, signed=signed, **options
    )
    reference = next(module.parameters(), None)
    if reference is not None:
        grid.to(
            device=reference.device,
            dtype=reference.dtype if reference.is_floating_point() else None,
        )
    elif device is not None:
        grid.to(device=device)
    return grid


def _check_activation_shape(port, shape, axis):
    def validate(_, values):
        x = values[0]
        if x.ndim != len(shape) or x.shape[axis] != shape[axis]:
            raise ValueError(f"{port}: expected rank {len(shape)} and {shape[axis]} channels at axis {axis}, got {tuple(x.shape)}")
    return validate


def apply_rules(model, rules, *, verbose=False):
    """Stage all port grids and native updates before publishing them together."""
    defaults = getattr(model, "_rx_constructor_widths", (8, 8))
    scheme = getattr(model, "_rx_quant_scheme", None)
    percentile = getattr(model, "_rx_percentile_value", None)
    traced = getattr(model, "_rx_port_roles", {})
    shapes = getattr(model, "_rx_port_shapes", {})
    native = {name: (mod, kind) for name, mod, kind in named_native_recurrent(model)}
    builtins = registered_operator_types(builtins_only=True)
    changes, native_updates, policies, report = [], [], [], {}
    bias_policies = []
    stats = dict(
        conv_count=0,
        linear_count=0,
        add_count=0,
        multiply_count=0,
        subtract_count=0,
        activation_count=0,
        disabled_count=0,
        name_matched_count=0,
        type_matched_count=0,
        default_count=0,
    )
    for name, mod in list(model.named_modules()):
        if name in native:
            _, kind = native[name]
            native_updates.append(rules.recurrent.prepare_node(kind.onnx_type, name, mod))
            stats[kind.package + "_count"] = stats.get(kind.package + "_count", 0) + 1
            continue
        if not any(
            hasattr(mod, k)
            for k in ("input_quantizers", "output_quantizers", "param_quantizers")
        ):
            continue
        ins = getattr(mod, "input_quantizers", ())
        outs = getattr(mod, "output_quantizers", ())
        params = getattr(mod, "param_quantizers", {})
        keys = [k for k in params if getattr(mod, k, None) is not None]
        input_data, output_data = traced.get(
            name, ([True] * len(ins), [True] * len(outs))
        )
        roles = [
            "data" if i >= len(input_data) or input_data[i] else "control"
            for i in range(len(ins))
        ]
        for index in getattr(mod, "_rx_parameter_inputs", ()):
            roles[index] = "parameter"
        typ = _onnx_type(mod)
        for index in range(len(roles)):
            if _is_control_input(mod, typ, index):
                roles[index] = "control"
        fused = getattr(mod, "_rx_fused_ports", ())
        convolution = isinstance(mod, torch.nn.modules.conv._ConvNd)
        group_type = None
        if convolution:
            group_type = "ConvTranspose" if mod.transposed else "Conv"
        node = rules.resolve(
            name, typ, roles, keys, builtin=typ in builtins, group_type=group_type,
            groups=mod.groups if convolution else 1,
            in_channels=mod.in_channels if convolution else None,
        )
        for side, index in fused:
            validate_fused_port(name, side, index, node, rules.base_path)
        previous = getattr(mod, "_rx_applied_node_rules", None)
        originals = getattr(mod, "_rx_rule_origins", None)
        if originals is None:
            originals = (tuple(ins), tuple(outs), {k: params[k] for k in keys})
        new_in, new_out, new_params = [], [], {}
        entry = {
            "type": typ,
            "op_group": node.op_group,
            "match": node.match,
            "sources": node.sources,
            "inputs": [],
            "outputs": [],
            "params": {},
            "excluded_ports": {},
        }
        fp_in, fp_out = [], []
        for side, slots, base, formats, policy, new in (
            ("input", ins, originals[0], node.inputs, fp_in, new_in),
            ("output", outs, originals[1], [node.output] * len(outs), fp_out, new_out),
        ):
            for i in range(len(slots)):
                data = roles[i] == "data" if side == "input" else i >= len(output_data) or output_data[i]
                f = formats[i] if data else {}
                # Eval Dropout is an identity and has no node to own encodings on export.
                identity_port = (
                    isinstance(mod, torch.nn.modules.dropout._DropoutNd)
                    and base[i] is None
                )
                reason = None
                if (side, i) in fused:
                    reason = "fused"
                elif identity_port:
                    reason = "identity"
                elif not data:
                    reason = roles[i] if side == "input" else "control"
                elif name in traced and i >= len(input_data if side == "input" else output_data):
                    reason = "absent"
                if reason:
                    entry["excluded_ports"][f"{side}.{i}"] = reason
                previous_fields = (previous.inputs[i] if side == "input" else previous.output) if previous else None
                grid, axis = None, None
                if data and (side, i) not in fused and not identity_port:
                    if f.get("per_channel_quantization") and f.get("is_quantized", base[i] is not None):
                        geometry = shapes.get(name, ((), ()))[side == "output"]
                        shape, device = geometry[i] if i < len(geometry) else (None, None)
                        port = f"{name}.{side}[{i}]"
                        if base[i] is not None and not hasattr(base[i], "signed"):
                            raise ValueError(f"{port}: per-channel activation quantization requires an integer grid")
                        axis = activation_channel_axis(shape, f.get("channel_axis", -1), port)
                        q_shape = tuple(size if dim == axis else 1 for dim, size in enumerate(shape))
                        if f == previous_fields:
                            grid = slots[i]
                        else:
                            grid = _make_grid(mod, None, base[i], f, defaults[0], scheme, percentile,
                                              activation_shape=q_shape, device=device)
                            grid.register_forward_pre_hook(_check_activation_shape(port, q_shape, axis))
                    elif f == previous_fields:
                        grid = slots[i]
                    else:
                        grid = _make_grid(mod, None, base[i], f, defaults[0], scheme, percentile)
                new.append(grid)
                dtype = (
                    f.get("unquantized_dtype", "float32")
                    if data and grid is None
                    else None
                )
                policy.append(dtype)
                port = {**f, "is_quantized": grid is not None}
                if dtype:
                    port["unquantized_dtype"] = dtype
                if grid is not None:
                    port["bitwidth"] = grid.bitwidth
                    port["per_channel_quantization"] = axis is not None
                    if axis is not None:
                        port["channel_axis"] = axis
                entry[side + "s"].append(port)
        for role, f in node.params.items():
            if ("param", role) in fused:
                entry["excluded_ports"][f"param.{role}"] = "fused"
            grid = (
                None
                if ("param", role) in fused
                else _make_grid(mod, role, originals[2][role], f, defaults[1], scheme, percentile)
            )
            if previous is not None and f == previous.params.get(role):
                grid = params[role]
            new_params[role] = grid
            actual = {**f, "is_quantized": grid is not None}
            if grid is not None:
                actual["bitwidth"] = grid.bitwidth
                if hasattr(grid, "signed"):
                    actual.update(signed=grid.signed, is_symmetric=grid.symmetric,
                                  dtype=("INT" if grid.signed else "UINT") + str(grid.bitwidth))
            entry["params"][role] = actual
        changes.append((mod, originals, node, new_in, new_out, new_params))
        bias_policies.append((name, typ, node))
        policies.append((mod, fp_in, fp_out))
        report[name] = entry
        if node.disabled:
            stats["disabled_count"] += 1
        if node.match:
            stats["name_matched_count"] += 1
        else:
            stats["default_count"] += 1
        stat = {
            "Conv": "conv",
            "Gemm": "linear",
            "Add": "add",
            "Mul": "multiply",
            "Sub": "subtract",
        }.get(typ)
        if stat:
            stats[stat + "_count"] += 1
    rules.finish()
    rules.validate_bias_alignment(bias_policies)
    for mod, originals, node, ins, outs, params in changes:
        mod._rx_rule_origins = originals
        mod._rx_applied_node_rules = node
        for i, q in enumerate(ins):
            mod.input_quantizers[i] = q
        for i, q in enumerate(outs):
            mod.output_quantizers[i] = q
        for role, q in params.items():
            mod.param_quantizers[role] = q
    for _, apply in native_updates:
        apply()
    for name, (mod, op) in native.items():
        state = "enabled" if mod.use_quantization else "disabled"
        report[name] = {
            "type": op.onnx_type,
            "is_quantized": mod.use_quantization,
            "config": rules.recurrent.for_node(op.onnx_type, name),
        }
        key = op.package + "_" + state
        stats[key] = stats.get(key, 0) + 1
        if not mod.use_quantization:
            typ = op.onnx_type
            rule = {**rules.defaults["activations"], **rules.op_types.get(typ, {})}
            inputs, outputs = traced.get(name, ([True], [True]))
            policies.append(
                (
                    mod,
                    [
                        rule.get("unquantized_input_dtype", "float32") if f else None
                        for f in inputs
                    ],
                    [
                        rule.get("unquantized_output_dtype", "float32") if f else None
                        for f in outputs
                    ],
                )
            )
        else:
            policies.append((mod, [], []))
    for mod, ins, outs in policies:
        mod._rx_fp_ports = (ins, outs)
        if (any(ins) or any(outs)) and not getattr(mod, "_rx_rounding_hooks", False):
            mod.register_forward_pre_hook(_cast_inputs, with_kwargs=True)
            mod.register_forward_hook(_cast_outputs)
            mod._rx_rounding_hooks = True
    model._rx_quantization_rules = rules
    model._rx_quantization_report = report
    rules.log_applied_nodes(report, verbose=verbose)
    return stats
