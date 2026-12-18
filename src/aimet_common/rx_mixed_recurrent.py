"""FP32 recurrent equations and sparse, per-boundary QDQ records."""
from copy import deepcopy
from weakref import WeakKeyDictionary

import numpy as np
import torch

from .quantization_grid import IntegerGrid


def prune(entry, disabled):
    """The fused GRU products have no QDQ boundary in the FP32 equations."""
    if not disabled:
        return
    if "output" in disabled:
        entry["output"] = {}
    for field in ("internal_ops", "internal_ops_reverse"):
        if field not in entry:
            continue
        ops = entry[field]
        if "output" in disabled:
            # The same h grid is still required by the recurrent projection.
            key = "add_final_hidden" if entry.get("is_GRU") else "output"
            ops["linear_hh_input"] = ops.pop(key)
        for name in tuple(ops):
            if name in disabled or name.startswith("mul_") or name == "sub_one_minus_update":
                del ops[name]


def parameter_record(params, key, direction, bidirectional):
    """Read one physical projection from direction-major stage or ONNX parameters."""
    bias = key.startswith("bias_")
    record = dict(params["bias" if bias else key + ".weight"])
    parts = 2 if bias else 1
    count = parts * (1 + int(bidirectional))
    group = direction * parts + int(key == "bias_hh")
    for field in ("scale", "zero_point"):
        values = record[field]
        if isinstance(values, list):
            length, extra = divmod(len(values), count)
            if extra or not length:
                raise ValueError(f"Invalid {key} direction count")
            record[field] = values[group * length:(group + 1) * length]
        elif count != 1:
            raise ValueError(f"Missing {key} direction records")
    return record


def _validate_mixed(module, name, entry, params, gru):
    config = module.get_quant_config()
    if not gru:
        config = config["operators"]
    rows = (3 if gru else 4) * module.hidden_size

    def check(role, record, parameter=False):
        grid = IntegerGrid.from_compiler_record(record)
        spec = config[role]
        if gru:
            from quant_gru import _OPERATOR_MAP
            info = _OPERATOR_MAP[role]
            unsigned = getattr(module._bitwidth_config, info["unsigned_attr"])
        else:
            unsigned = spec.get("is_unsigned", False)
        symmetric = str(record.get("is_symmetric")).lower() == "true"
        if (grid.bitwidth != spec["bitwidth"] or grid.signed == unsigned
                or symmetric != spec.get("is_symmetric", True)):
            raise ValueError(f"{name}.{role}: encoding format conflicts with configuration")
        if not parameter:
            if np.ndim(grid.scale) or np.ndim(grid.zero_point):
                raise ValueError(f"{name}.{role}: expected a scalar activation grid")
            return grid
        if np.any(grid.zero_point):
            raise ValueError(f"{name}.{role}: recurrent parameters require zero point 0")
        if gru:
            granularity = ("per_tensor", "per_gate", "per_channel")[
                getattr(module._bitwidth_config, info["bw_attr"] + "granularity_")]
        else:
            granularity = spec["granularity"]
        groups = {"per_tensor": 1, "per_gate": 3 if gru else 4, "per_channel": rows}[granularity]
        scales = np.asarray(grid.scale).reshape(-1)
        # ONNX expands even tensor and gate scales to one value per row.
        if scales.size not in (groups, rows) or (not gru and scales.size != rows):
            raise ValueError(f"{name}.{role}: unexpected parameter channel count")
        grouped = scales.reshape(groups, -1)
        if np.any(grouped != grouped[:, :1]):
            raise ValueError(f"{name}.{role}: parameter scales conflict with {granularity}")

    source = check("input", entry["input"]["0"])
    for direction in range(1 + int(module.bidirectional)):
        ops = entry["internal_ops_reverse" if direction else "internal_ops"]
        for key, operation in ops.items():
            role = "output" if key in ("linear_hh_input", "add_final_hidden") else key
            grid = check(role, operation["output"][0])
            if role == "input" and grid != source:
                raise ValueError(f"{name}: input summary differs from internal grid")
            if role == "output" and not direction and entry["output"]:
                if grid != check(role, entry["output"]["0"]):
                    raise ValueError(f"{name}: output summary differs from internal grid")
        for role in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
            if module.bias or not role.startswith("bias"):
                check(role, parameter_record(params, role, direction, module.bidirectional), True)


def restore(module, document, name, kind):
    """Keep sparse records separate from the fixed-layout fused backend."""
    from .compiler_graph_validation import validate_native_recurrent_encoding_coverage
    from .compiler_encodings import validate_compiler_encodings

    entry = document.get("activation_encodings", {}).get(name, {})
    validate_native_recurrent_encoding_coverage(
        entry, kind, bidirectional=module.bidirectional, name=name,
        expected_disabled=module._rx_disabled_points)
    parameters = document.get("param_encodings", {})
    suffixes = ["weight_ih.weight", "weight_hh.weight"]
    if module.bias:
        suffixes.append("bias")
    elif f"{name}.bias" in parameters:
        raise ValueError(f"{name}: unexpected recurrent bias encoding")
    try:
        params = {suffix: parameters[f"{name}.{suffix}"] for suffix in suffixes}
    except KeyError as exc:
        raise ValueError(f"{name}: missing recurrent parameter {exc}") from exc
    validate_compiler_encodings({"activation_encodings": {name: entry},
                                 "param_encodings": {f"{name}.{k}": v for k, v in params.items()}})
    _validate_mixed(module, name, entry, params, kind == "GRU")
    if getattr(module, "_rx_bias_width", None):
        from .rx_recurrent_bias import packed_scales
        if "bias" not in params or packed_scales(module, entry, params) != params["bias"]["scale"]:
            raise ValueError(f"{name}: recurrent bias does not match accumulator scales")
    module.__dict__.pop("_rx_mixed_affine", None)
    module._rx_mixed_loaded = deepcopy((entry, params))
    return True


def export_loaded(module, document, name):
    entry, params = deepcopy(module._rx_mixed_loaded)
    document.setdefault("activation_encodings", {})[name] = entry
    target = document.setdefault("param_encodings", {})
    target.update({f"{name}.{suffix}": rec for suffix, rec in params.items()})
    document.setdefault("schema_version", 3)
    return document


def validate_loaded_po2(module, method, tolerance):
    from .rx_native_grids import locked

    if locked(module):
        from .compiler_encodings import validate_compiler_encodings
        validate_compiler_encodings(export_loaded(module, {}, "rnn"), require_po2=True)
    elif module.calibrating:
        raise RuntimeError("Cannot convert recurrent grids during calibration")
    return method, tolerance


def enable_loaded_po2(module, method, tolerance):
    """Convert saved affine ranges without re-observing updated QAT weights."""
    from .compiler_encodings import validate_compiler_encodings
    from .rx_native_grids import locked

    if locked(module):
        return False
    source = getattr(module, "_rx_mixed_affine", module._rx_mixed_loaded)
    entry, params = deepcopy(source)

    def convert(record, bias=False):
        grid = IntegerGrid.from_compiler_record(record)
        scale = np.asarray(grid.scale, dtype=np.float64)
        symmetric = str(record["is_symmetric"]).lower() == "true"
        span = scale * (grid.qmax - (max(grid.qmin, -grid.qmax) if symmetric else grid.qmin))
        near = np.exp2(np.rint(np.log2(span)))
        nearest = (method == "round") | (np.abs(span - near) < tolerance * near)
        exponent = np.log2(scale)
        power = np.ceil(exponent) if bias else np.where(nearest, np.rint(exponent), np.ceil(exponent))
        step = np.exp2(power)
        zero = (np.zeros_like(scale) if symmetric else
                np.clip(np.rint(grid.qmin - grid.real_min / step), grid.qmin, grid.qmax))
        record.update(scale=step.tolist(), zero_point=zero.astype(np.int64).tolist(),
                      n=(-power).astype(np.int64).tolist(),
                      real_min=((grid.qmin - zero) * step).tolist(),
                      real_max=((grid.qmax - zero) * step).tolist())

    for key, record in params.items():
        if key.startswith("bias") and getattr(module, "_rx_bias_width", None):
            continue
        convert(record, key.startswith("bias"))
    for side in ("input", "output"):
        for record in entry[side].values():
            convert(record)
    for field in ("internal_ops", "internal_ops_reverse"):
        for operation in entry.get(field, {}).values():
            convert(operation["output"][0])
    from .rx_recurrent_bias import update_packed_bias
    update_packed_bias(module, entry, params)
    validate_compiler_encodings({"activation_encodings": {"rnn": entry},
                                 "param_encodings": {f"rnn.{k}": v for k, v in params.items()}},
                                require_po2=True)
    module._rx_mixed_affine = source
    module._rx_mixed_loaded = entry, params
    return True


# Native parameter order is ZRN (GRU) or IFGO (LSTM). Compiler files
# serialize ZRN or IOFC, while both kernels take PyTorch's RZN or IFGO.
def _records(module, gru, direction):
    suffix = "_reverse" if direction else ""
    loaded = getattr(module, "_rx_mixed_loaded", None)
    if not loaded:
        if gru:
            from quant_gru import _build_operators_dict
            return _build_operators_dict(module._bitwidth_config, getattr(module, "quant_params" + suffix), False)
        return module.export_quant_params()["operators" + suffix]

    entry, params = loaded
    ops = {k: v["output"][0] for k, v in entry["internal_ops" + suffix].items()}
    ops["input"] = entry["input"]["0"]
    ops["output"] = ops["linear_hh_input" if not entry["output"] else
                        ("add_final_hidden" if gru else "output")]
    for side in ("ih", "hh"):
        for kind in ("weight", "bias"):
            if kind == "bias" and not module.bias:
                continue
            key = kind + "_" + side
            ops[key] = parameter_record(params, key, direction, module.bidirectional)
    return ops


def _rows(record, order, hidden):
    dtype = record["dtype"]
    bits = int(dtype.removeprefix("U").removeprefix("INT"))
    low = 0 if dtype.startswith("U") else -(1 << (bits - 1))

    def expand(values):
        values = np.asarray(values, np.float32).reshape(-1)
        channels = len(order) * hidden
        if values.size == 1:
            return np.full(channels, values.item(), np.float32)
        if values.size not in (len(order), channels):
            raise ValueError("Unexpected recurrent parameter scale count")
        packed = values.reshape(len(order), -1)[list(order)]
        return np.broadcast_to(packed, (len(order), hidden)).reshape(-1)

    scales = expand(record["scale"])
    return np.stack((scales, expand(record.get("zero_point", 0)),
                     np.full_like(scales, low), np.full_like(scales, low + (1 << bits) - 1)), 1)


def _ratio(value, gru):
    if not np.all(np.isfinite(value) & (value > 0)):
        raise ValueError("Invalid mixed recurrent Linear scale ratio")
    if gru:
        return np.stack((value, np.zeros_like(value)), 1)
    # Match LSTM encodeMShift, including its carry at the upper endpoint.
    mantissa, exponent = np.frexp(value)
    multiplier = np.rint(mantissa * 65536)
    carry = multiplier == 65536
    multiplier[carry] = 32768
    shift = 16 - exponent - carry
    exact_power = multiplier == 32768
    shift[exact_power] -= 15
    multiplier[exact_power] = 0
    if np.any((shift < -128) | (shift > 127)):
        raise ValueError("LSTM mixed Linear shift out of range")
    return np.stack((multiplier, shift), 1)


def _pack(module, gru, direction, device):
    ops = _records(module, gru, direction)
    disabled = module._rx_disabled_points
    names = ("reset", "update", "new") if gru else ("input", "forget", "cell", "output")
    grids = np.zeros((15, 4), np.float32)
    points = ["input", "output", "weight_ih_linear", "weight_hh_linear", "cell_state", "cell_tanh_output"]
    for index, name in enumerate(points):
        if index < 4 or (not gru and name not in disabled):
            grids[index] = _rows(ops[name], (0,), 1)[0]
    for index, name in enumerate(names):
        for offset, suffix in ((6, "_gate_input"), (10, "_gate_output")):
            if name + suffix not in disabled:
                grids[offset + index] = _rows(ops[name + suffix], (0,), 1)[0]
    if "output" not in disabled:
        grids[14] = grids[1]

    order = (1, 0, 2) if gru else ((0, 2, 3, 1) if getattr(module, "_rx_mixed_loaded", None)
                                  else (0, 1, 2, 3))
    channels = []
    for index, role in enumerate(("ih", "hh")):
        w = _rows(ops["weight_" + role], order, module.hidden_size)
        b = _rows(ops["bias_" + role], order, module.hidden_size) if module.bias else w
        if np.any(w[:, 1]) or np.any(b[:, 1]):
            raise ValueError("Recurrent weights and biases must be symmetric")
        # LSTM productScale rounds to float before encodeMShift divides in double.
        acc = w[:, 0] * grids[index, 0]
        if not gru:
            acc = acc.astype(np.float64)
        channels.append(np.concatenate((w, b, _ratio(b[:, 0] / acc, gru),
                                        _ratio(acc / grids[2 + index, 0], gru)), 1))
    channels = np.stack(channels).astype(np.float32, copy=False)
    if gru:
        # quantizeGRUWeights and the two Linear inputs use toFixedScale,
        # whereas inv_rescale_ratio above uses the original float scales.
        carriers = [grids[:2, 0], channels[:, :, 0]]
        if not getattr(module, "_rx_bias_width", None):
            carriers.append(channels[:, :, 4])
        for scales in carriers:
            fraction, exponent = np.frexp(scales)
            scales[:] = np.ldexp(np.rint(fraction * 65536), exponent - 16)
        if grids[14, 0]:
            grids[14] = grids[1]
    return torch.as_tensor(grids, device=device), torch.as_tensor(channels, device=device)


# Keep device-specific derived data out of checkpoints and module copies.
_plans = WeakKeyDictionary()


def _plans_for(module, gru, device):
    loaded = getattr(module, "_rx_mixed_loaded", None)
    if loaded:
        sources = (loaded,)
    elif gru:
        if module._quant_params_dirty:
            from quant_gru import _ensure_quant_params_fresh_for_export
            _ensure_quant_params_fresh_for_export(module)
        sources = (module.quant_params, getattr(module, "quant_params_reverse", None))
    else:
        sources = (module._quant_params_bundle_json, getattr(module, "_reverse_quant_params_bundle_json", None))
    stream = torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None
    key = (device, stream, module._rx_disabled_points)
    cached = _plans.get(module)
    if (cached is None or cached[0] != key or len(cached[1]) != len(sources)
            or any(a is not b for a, b in zip(cached[1], sources))):
        plans = [_pack(module, gru, d, device) for d in range(1 + int(module.bidirectional))]
        _plans[module] = key, sources, plans
        return plans
    return cached[2]


class _MixedFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, backend, x, h, c, wi, wh, bi, bh, grids, channels):
        outputs = backend.forward_mixed(x, h, c, wi, wh, bi, bh, grids, channels, True)
        ctx.backend = backend
        ctx.bias = bool(bi.numel())
        ctx.save_for_backward(*outputs)
        ctx.set_materialize_grads(False)
        return outputs[0][1:], outputs[0][-1], outputs[1][-1] if c.numel() else None

    @staticmethod
    def backward(ctx, dy, dh, dc):
        saved = ctx.saved_tensors
        states, cells = saved[:2]
        dy = torch.zeros_like(states[1:]) if dy is None else dy.contiguous()
        dh = torch.zeros_like(states[0]) if dh is None else dh.contiguous()
        dc = torch.zeros_like(cells[0] if cells.numel() else cells) if dc is None else dc.contiguous()
        grads = ctx.backend.backward_mixed(saved, dy, dh, dc)
        if not ctx.bias:
            grads = (*grads[:5], None, None)
        return None, *grads, None, None


def _cuda(backend, *args):
    if torch.is_grad_enabled() and any(t.requires_grad for t in args[:7]):
        return _MixedFunction.apply(backend, *args)
    states, cells = backend.forward_mixed(*args, False)
    return states[1:], states[-1], cells[-1] if cells.numel() else None


def _cpu(x, h, c, wi, wh, bi, bh, grids, channels):
    """PTQ reference with FP32 code carriers and separate bias alignment."""
    def quant(v, g, master=False):
        s, z, lo, hi = g.unbind(-1)
        normalized = v.double() / s if c.numel() and master else v / s
        return (normalized.round().float() + z).clamp(lo, hi)

    def q(index, value, master=False):
        grid = grids[index]
        return (quant(value, grid, master) - grid[1]) * grid[0] if grid[0] else value

    def prepare(w, b, index):
        rows = channels[index]
        codes = quant(w, rows[:, None, :4], master=True)
        bias = quant(b, rows[:, 4:8], master=True) if b.numel() else 0
        correction = codes.sum(1) * grids[index, 1]
        def ratio(k):
            multiplier = rows[:, k]
            multiplier = torch.where(multiplier == 0, 1., multiplier)
            return torch.ldexp(multiplier, -rows[:, k + 1].int())
        aligned = (bias * ratio(8)).round()
        scale = ratio(10)
        s, z, lo, hi = grids[index + 2]

        def project(v):
            dot = v @ codes.T
            y = ((dot - correction + aligned) * scale).round() + z
            return (y.clamp(lo, hi) - z) * s
        return project

    a = prepare(wi, bi, 0)(quant(x, grids[0], master=True))
    recurrent = prepare(wh, bh, 1)
    lstm = bool(c.numel())
    if lstm:
        c = q(4, c, master=True)
    outputs = []
    feedback = quant(h, grids[1], master=True)
    if grids[14, 0]:
        h = (feedback - grids[1, 1]) * grids[1, 0]

    def gate(k, v):
        value = q(6 + k, v)
        return q(10 + k, value.tanh() if k == 2 else value.sigmoid())

    for row in a:
        b = recurrent(feedback)
        if lstm:
            i, f, g, o = (row + b).chunk(4, -1)
            c = q(4, gate(1, f) * c + gate(0, i) * gate(2, g))
            h = gate(3, o) * q(5, c.tanh())
        else:
            ar, az, an = row.chunk(3, -1)
            br, bz, bn = b.chunk(3, -1)
            z = gate(1, az + bz)
            h = z * h + (1 - z) * gate(2, an + gate(0, ar + br) * bn)
        feedback = quant(h, grids[1])
        if grids[14, 0]:
            h = (feedback - grids[1, 1]) * grids[1, 0]
        outputs.append(h)
    return torch.stack(outputs), outputs[-1], c if lstm else None


def forward(module, sequence, hx):
    """One native call per direction, using PyTorch time-major state order."""
    gru = hasattr(module, "_bitwidth_config")
    count = 1 + int(module.bidirectional)
    with torch.autocast(device_type=sequence.device.type, enabled=False):
        x = sequence.float().contiguous()
        if x.ndim != 3 or not x.numel() or x.size(2) != module.input_size:
            raise ValueError("Expected a nonempty [T,B,input_size] sequence")
        if not module.is_calibrated():
            raise RuntimeError("Mixed recurrent QDQ requires calibration or loaded encodings")
        shape = (count, x.size(1), module.hidden_size)
        if hx is None:
            zero = x.new_zeros(shape)
            hx = zero if gru else (zero, zero)
        if not gru and (not isinstance(hx, tuple) or len(hx) != 2):
            raise ValueError("LSTM requires a pair of initial states")
        for state in (hx,) if gru else hx:
            if not torch.is_tensor(state) or state.shape != shape or state.device != x.device:
                raise ValueError(f"Expected state {shape} on {x.device}")

        plans = _plans_for(module, gru, x.device)
        if x.is_cuda:
            if gru:
                import gru_interface_binding as backend
            else:
                import _quant_lstm as backend

        outputs, hidden, cells = [], [], []
        empty = x.new_empty(0)
        for d, plan in enumerate(plans):
            suffix = "_reverse" if d else ""
            def param(role):
                return getattr(module, role + "_l0" + suffix).float().contiguous()
            args = (x.flip(0) if d else x, (hx if gru else hx[0])[d].float().contiguous(),
                    empty if gru else hx[1][d].float().contiguous(),
                    param("weight_ih"), param("weight_hh"),
                    param("bias_ih") if module.bias else empty,
                    param("bias_hh") if module.bias else empty, *plan)
            y, last, cell = _cuda(backend, *args) if x.is_cuda else _cpu(*args)
            outputs.append(y.flip(0) if d else y)
            hidden.append(last)
            if not gru:
                cells.append(cell)
        states = torch.stack(hidden)
        result = torch.cat(outputs, -1) if count == 2 else outputs[0]
        return result, states if gru else (states, torch.stack(cells))
