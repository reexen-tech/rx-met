"""Share compatible grids of directly connected activation ports."""

import torch

from .v2.quantization.affine import QuantizeDequantize
from .native_recurrent import named_native_recurrent
from aimet_common.quantization_grid import IntegerGrid
from aimet_common.rx_native_grids import locked, prepare_boundary_update, same_native_scale


def _format(q):
    return q.qmin, q.qmax, q.symmetric, tuple(q.shape)


def frozen(q):
    return not all(q._is_overwrite_allowed.values())


def check_equal(source, a, name, b):
    if a is b:
        return
    if _format(a) != _format(b) or not (a.is_initialized() and b.is_initialized()):
        raise ValueError(f"Conflicting locked grids: {source} and {name}, incompatible formats or missing values")
    for field, left, right in (("scale", a.get_scale(), b.get_scale()),
                               ("offset", a.get_offset(), b.get_offset())):
        if not torch.equal(left, right):
            index = (left != right).flatten().nonzero()[0].item()
            raise ValueError(f"Conflicting locked grids: {source} and {name}, channel {index} "
                             f"{field} {left.flatten()[index].item()} != {right.flatten()[index].item()}")


def _components(links):
    seen = set()
    for first in links:
        if first in seen:
            continue
        group, stack = [], [first]
        while stack:
            port = stack.pop()
            if port not in seen:
                group.append(port)
                seen.add(port)
                stack.extend(links[port])
        yield group


def share_grids(model, *, verify=False, modules=None, loaded=()):
    if not getattr(model, "_rx_edges", None):
        return
    if modules is None:
        modules = dict(model.named_modules())
    links, ports = {}, {}
    for edge in sorted(model._rx_edges):
        src, i, dst, j = edge
        outputs = getattr(modules[src], "output_quantizers", ())
        inputs = getattr(modules[dst], "input_quantizers", ())
        if i >= len(outputs) or j >= len(inputs):
            continue
        a, b = outputs[i], inputs[j]
        if not (isinstance(a, QuantizeDequantize) and isinstance(b, QuantizeDequantize)):
            continue
        if _format(a) != _format(b):
            continue
        if edge in model._rx_view_edges and a.shape:
            axes = model._rx_view_edges[edge]
            if not axes or any(size != 1 and axis not in axes for axis, size in enumerate(a.shape)):
                continue
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
        ports.setdefault(a, []).append((f"{src}.output.{i}", outputs, i))
        ports.setdefault(b, []).append((f"{dst}.input.{j}", inputs, j))

    updates = []
    for group in _components(links):
        # A checkpoint value is authoritative for this load even when subsequent
        # calibration is allowed. Check it against locked and other loaded ports.
        fixed = [q for q in group if verify or frozen(q)]
        if loaded and not verify:
            fixed.extend(q for q in group if q in loaded and not frozen(q))
        owner = (fixed or group)[0]
        for q in fixed[1:]:
            check_equal(ports[owner][0][0], owner, ports[q][0][0], q)
        if not verify:
            for q in group:
                updates.extend((slots, index, owner) for _, slots, index in ports[q])
    for slots, index, owner in updates:
        slots[index] = owner


def sync_native(model, *, verify=False, modules=None, loaded=()):
    if not getattr(model, "_rx_edges", None):
        return set()
    if modules is None:
        modules = dict(model.named_modules())
    native = {name: modules[name] for name, _, _ in named_native_recurrent(model)
              if modules[name].use_quantization and modules[name].is_calibrated()}
    if not native:
        return set()
    records, grids, labels, links = {}, {}, {}, {}

    def port(name, side, index):
        if name in native:
            m = native[name]
            if name not in records:
                doc = m.export_quant_params_to_aimet_format({}, module_name=name, for_onnx=False)
                records[name] = doc["activation_encodings"][name]
            rec = records[name]
            role = "cell_state" if index == 2 else ("input" if side == "input" and index == 0 else "output")
            if role in getattr(m, "_rx_disabled_points", ()):
                return None, None
            # Sequence and h_n share the hidden grid. The two directions
            # share only x, never the scalar forward output summary.
            if m.bidirectional and (side != "input" or index != 0):
                return None, None
            if index == 2 and rec.get("is_LSTM"):
                point = rec["internal_ops"][role]["output"][0]
            elif index in (0, 1):
                point = rec[role]["0"]
            else:
                return None, None
            key = (name, role)
            grid = IntegerGrid.from_compiler_record(point)
            grids[key] = grid
            labels[key] = f"{name}.{role}"
            return key, (grid.qmin, grid.qmax, str(point["is_symmetric"]) == "True", ())
        slots = getattr(modules[name], f"{side}_quantizers", ())
        q = slots[index] if index < len(slots) else None
        if not isinstance(q, QuantizeDequantize) or q.shape:
            return None, None
        labels[q] = f"{name}.{side}.{index}"
        return q, _format(q)

    for src, i, dst, j in sorted(model._rx_edges):
        if src not in native and dst not in native:
            continue
        a, fmt = port(src, "output", i)
        b, other = port(dst, "input", j)
        if fmt and fmt == other and a != b:
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)

    def fixed(key):
        if isinstance(key, tuple):
            module = native[key[0]]
            return module in loaded or locked(module)
        return key in loaded or frozen(key)

    def values(key):
        if isinstance(key, tuple):
            g = grids[key]
            return g.scale, g.zero_point
        if key.is_initialized():
            return key.get_scale().item(), -key.get_offset().item()
        return None

    replacements, pending = {}, {}
    for group in _components(links):
        # A locked or freshly loaded boundary takes precedence over calibration.
        owner = next((k for k in group if fixed(k)), next(k for k in group if isinstance(k, tuple)))
        target = values(owner)
        if target is None:
            raise ValueError(f"Uninitialized locked grid: {labels[owner]}")
        grid = (grids[owner] if isinstance(owner, tuple) else
                IntegerGrid.from_offset(target[0], -target[1], owner.bitwidth, owner.signed,
                                        qmin=owner.qmin, qmax=owner.qmax))
        for key in group:
            current = values(key)
            check_only = verify or fixed(key)
            if current == target or (
                check_only and current is not None and (isinstance(owner, tuple) or isinstance(key, tuple))
                and current[1] == target[1] and same_native_scale(current[0], target[0])
            ):
                continue
            if check_only:
                raise ValueError(f"Inconsistent activation grids: {labels[owner]} and {labels[key]}, "
                                 f"channel 0 (scale, zero_point) {target} != {current}")
            if isinstance(key, tuple):
                replacements.setdefault(key[0], {})[key[1]] = grid
            else:
                pending[key] = grid
    if verify:
        return
    prepared = {name: prepare_boundary_update(native[name], name, updates)
                for name, updates in replacements.items()}
    for name, state in prepared.items():
        native[name].__dict__.update(state)
    for q, grid in pending.items():
        q.set_integer_grid(grid, symmetric=q.symmetric)
    for q in links:
        if not isinstance(q, tuple):
            q.requires_grad_(False)
            for param in q.parameters():
                param.grad = None
    return set(prepared) | {q for q in links if not isinstance(q, tuple)}


def verify_grids(model):
    share_grids(model, verify=True)
    sync_native(model, verify=True)
