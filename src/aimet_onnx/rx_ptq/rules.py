"""Map public quantization rules to ONNX producer, consumer and parameter grids."""

from __future__ import annotations

import copy
import hashlib
import logging

import numpy as np
from onnx import TensorProto, helper

from aimet_common import libpymo, libquant_info
from aimet_common.defs import QuantizationDataType
from aimet_common.mixed_precision import QuantizerConfigPlan
from aimet_common.rx_config import activation_channel_axis, validate_fused_port
from aimet_common.run_context import active_run
from aimet_onnx.qc_quantize_op import QcQuantizeOp, TensorQuantizerParams
from .input_quantization import input_quantizer
from .mixed_precision import _apply_plan, _protected_quantizer_ids


def _dtype(sim, name):
    value = sim.activation_dtypes.get(name)
    if value is None or np.dtype(value).kind != "f":
        return None
    return helper.np_dtype_to_tensor_dtype(np.dtype(value))


def _id(name, side, index):
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    return f"__rx_{side}_{digest}_{index}"


def _local_input(sim, node, index, template, runtime, pending, occupied, reusable):
    port = (node.name, index)
    alias = sim._rx_input_quantizers.get(port)
    if alias is not None:
        return sim.qc_quantize_op_dict[alias]
    alias = _id(node.name, "input", index)
    names = {alias, alias + "_updated", "QcQuantizeOp_" + alias}
    if names & occupied:
        raise ValueError(f"{node.name}.input[{index}]: reserved input name collision")
    occupied.update(names)
    q = reusable.pop(port, None)
    if q is None:
        q = QcQuantizeOp(
            quant_info=libquant_info.QcQuantizeInfo(), quant_scheme=sim._quant_scheme,
            op_mode=libpymo.TensorQuantizerOpMode.updateStats,
            bitwidth=template.bitwidth if template is not None else sim._activation_type.to_legacy_repr()[1],
        )
        if template is not None:
            q.data_type = template.data_type
            q.use_symmetric_encodings = template.use_symmetric_encodings
            q.signed = template.signed
            q.use_strict_symmetric = template.use_strict_symmetric
    src = runtime.input[index]
    pending.extend(
        [
            helper.make_node("Identity", [src], [alias], name=alias),
            helper.make_node(
                "QcQuantizeOp",
                [alias],
                [alias + "_updated"],
                name="QcQuantizeOp_" + alias,
                domain=sim._op_domain,
                op_name=alias,
                quant_info=libpymo.PtrToInt64(q.quant_info),
            ),
        ]
    )
    runtime.input[index] = alias + "_updated"
    sim._rx_input_quantizers[port] = alias
    sim.qc_quantize_op_dict[alias] = q
    sim.activation_names.append(alias)
    return q


def _detach_rule_inputs(sim):
    """Unwire only the optional grids added by the preceding public rules plan."""
    ports = getattr(sim, "_rx_rule_local_ports", ())
    if not ports:
        return {}
    graph = sim.model.model.graph
    runtime = {n.name: n for n in graph.node}
    reusable, remove = {}, set()
    for port in ports:
        name, i = port
        alias = sim._rx_input_quantizers.pop(port)
        runtime[name].input[i] = runtime[alias].input[0]
        reusable[port] = sim.qc_quantize_op_dict.pop(alias)
        remove.update((alias, "QcQuantizeOp_" + alias))
    for i in reversed(range(len(graph.node))):
        if graph.node[i].name in remove:
            del graph.node[i]
    sim.activation_names = [name for name in sim.activation_names if name not in remove]
    return reusable


def _layout_inputs(model, plans, rules, linear_groups, initial):
    """Follow unowned changes of layout; stop at an actual or explicit boundary."""
    graph_outputs = {v.name for v in model.graph.output}
    views = {}
    passive = set()
    for node, _, _, _, settings in plans:
        if (node.domain not in ("", "ai.onnx") or node.op_type not in
                {"Identity", "Transpose", "Reshape", "Flatten", "Squeeze", "Unsqueeze"}
                or len(node.output) != 1 or node.output[0] in graph_outputs):
            continue
        type_rule = rules.op_types.get(node.op_type, {})
        if settings.match or type_rule or node.op_type in rules.backend["op_type"]:
            continue
        if initial.get(node.output[0], {}).get("is_quantized"):
            continue
        # An explicit floating-point rounding boundary must survive a layout change.
        if any(port.get("unquantized_dtype", "float32") != "float32"
               for port in (settings.inputs[0], settings.output)):
            continue
        views[node.output[0]] = node.input[0]
        passive.add(node.name)
    # The normalizer's input reshape is part of Gemm, never an independent port.
    for group in linear_groups.values():
        if group["gemm_input"] != group["input"]:
            views[group["gemm_input"]] = group["input"]

    def origin(tensor):
        while tensor in views:
            tensor = views[tensor]
        return tensor
    return origin, passive


def _settings(q, *, activation=False):
    settings = {
        "is_quantized": q.enabled,
        "bitwidth": q.bitwidth,
        "signed": q.signed,
        "is_symmetric": q.use_symmetric_encodings,
    }
    if activation:
        settings["per_channel_quantization"] = q.quant_info.usePerChannelMode
        if q.quant_info.usePerChannelMode:
            settings["channel_axis"] = q.quant_info.channelAxis
    return settings


def _request(plan, q, fields, source, *, activation_shape=None):
    for key, target in (
        ("is_quantized", "enabled"),
        ("bitwidth", "bitwidth"),
        ("signed", "signed"),
        ("is_symmetric", "symmetric"),
        ("per_channel_quantization", "per_channel_quantization"),
    ):
        plan.request(q, target, fields.get(key), source)
    if activation_shape is not None and fields.get("per_channel_quantization"):
        if q.data_type != QuantizationDataType.int:
            raise ValueError(f"{source}: per-channel activation quantization requires an integer grid")
        axis = fields["channel_axis"]
        shape = tuple(size if i == axis else 1 for i, size in enumerate(activation_shape))
        plan.request(q, "activation_params", TensorQuantizerParams(shape, axis), source)


def _activation_fields(sim, name, fields, location):
    if not fields.get("is_quantized"):
        return {k: v for k, v in fields.items() if k not in ("per_channel_quantization", "channel_axis")}, None
    if not fields.get("per_channel_quantization"):
        return fields, None
    shape = sim._rx_activation_shapes.get(name)
    axis = fields.get("channel_axis")
    axis = activation_channel_axis(shape, -1 if axis is None else axis, location)
    return {**fields, "channel_axis": axis}, shape


def _grid_format(fields):
    axis = fields.get("channel_axis") if fields.get("per_channel_quantization") else None
    return fields.get("bitwidth"), fields.get("signed"), fields.get("is_symmetric"), axis


def _replace_nodes(graph, nodes):
    del graph.node[:]
    graph.node.extend(nodes)


def set_float_rounding(sim, enabled):
    """Build eval-only Cast pairs from the unrounded runtime graph, once per policy."""
    ports = getattr(sim, "_rx_float_ports", ())
    if not ports or getattr(sim, "_rx_rounding_active", False) == enabled:
        return
    graph = sim.model.model.graph
    _replace_nodes(graph, sim._rx_nodes_before_rounding)
    if enabled:
        runtime = {n.name: n for n in graph.node}
        occupied = {v for n in graph.node for v in (*n.input, *n.output, n.name) if v}
        pending = []
        types = {
            "float16": TensorProto.FLOAT16,
            "bfloat16": TensorProto.BFLOAT16,
            "float32": TensorProto.FLOAT,
        }
        for p in ports:
            n = runtime[p.get("runtime_node", p["node"])]
            side = p["direction"]
            i = p["runtime_index"]
            if p["source_type"] == types[p["dtype"]]:
                continue
            key = _id(n.name, "round_" + side, i)
            if {key, key + "_reduced", key + "_restore", key + "_value"} & occupied:
                raise ValueError(f"{n.name}.{side}[{i}]: reserved cast name collision")
            occupied.update({key, key + "_reduced", key + "_restore", key + "_value"})
            if side == "input":
                source = n.input[i]
                dest = key + "_value"
                n.input[i] = dest
            else:
                dest = n.output[i]
                source = key + "_value"
                n.output[i] = source
            pending.extend(
                [
                    helper.make_node(
                        "Cast",
                        [source],
                        [key + "_reduced"],
                        name=key,
                        to=types[p["dtype"]],
                    ),
                    helper.make_node(
                        "Cast",
                        [key + "_reduced"],
                        [dest],
                        name=key + "_restore",
                        to=p["source_type"],
                    ),
                ]
            )
        graph.node.extend(pending)
    sim._producers = {v: n for n in graph.node for v in n.output if v}
    sim._rebuild_session()
    sim._rx_rounding_active = enabled


def reconcile_loaded_ports(sim):
    """Suppress eval-only casts and stale port flags when raw encodings reactivate a grid."""
    report = getattr(sim, "_rx_quantization_report", {})
    ports = getattr(sim, "_rx_float_ports", ())
    if not report and not ports:
        return
    nodes = {n.name: n for n in sim._rx_normalized_model.graph.node}
    ops = sim.connected_graph.get_all_ops()
    native = getattr(sim, "_rx_native_recurrent", {})
    enabled_ports = set()
    for name, entry in report.items():
        if name in native:
            entry["is_quantized"] = native[name].module.use_quantization
            continue
        for side in ("input", "output"):
            excluded = getattr(sim, f"_rx_disabled_{side}_ports", ())
            for record in entry.get(side + "s", ()):
                i = record["index"]
                if side == "input":
                    q = input_quantizer(sim, ops[name], i)
                else:
                    group = sim._rx_linear_groups.get(name)
                    tensor = group["output"] if group and i == 0 else nodes[name].output[i]
                    q = sim.qc_quantize_op_dict.get(tensor)
                enabled = (name, i) not in excluded and q is not None and q.enabled
                record["is_quantized"] = enabled
                if enabled:
                    record.pop("channel_axis", None)
                    record.update(_settings(q, activation=True))
                    enabled_ports.add((name, side, i))
    keep = [p for p in ports if (p["node"], p["direction"], p["index"]) not in enabled_ports
            and not (p["node"] in native and native[p["node"]].module.use_quantization)]
    if len(keep) != len(ports):
        active = sim._rx_rounding_active
        if active:
            set_float_rounding(sim, False)
        sim._rx_float_ports = keep
        if active and keep:
            set_float_rounding(sim, True)


def _log_shared_ports(sim):
    conflicts = getattr(sim, "_rx_shared_activation_conflicts", ())
    run = active_run()
    if not conflicts or run is None:
        return
    report = sim._rx_quantization_report
    nodes = sim._rx_normalized_model.graph.node
    producers = {t: (n.name, i) for n in nodes for i, t in enumerate(n.output) if t in conflicts}
    for node in nodes:
        if node.name not in report:
            continue
        entry = report[node.name]
        for fields in entry.get("inputs", ()):
            i = fields["index"]
            tensor = node.input[i]
            if tensor not in producers:
                continue
            name, index = producers[tensor]
            producer = report.get(name, {})
            if not producer.get("outputs"):
                continue
            source = producer["sources"]["output"][0].get("is_quantized", "前端初值")
            target = entry["sources"]["input"][i].get("is_quantized", "前端初值")
            output_on = sim.qc_quantize_op_dict[tensor].enabled
            local = (node.name, i) in sim._rx_input_quantizers
            action = "关闭" if not fields["is_quantized"] else ("独立量化" if local else "复用上游网格")
            run.message(
                f"共享张量 {tensor} 构图时开关冲突，临时开启。按端口规则处理后，"
                f"{name}.output[{index}] ({producer['type']}) 整数量化{'开启' if output_on else '关闭'}（{source}），"
                f"{node.name}.input[{i}] ({node.op_type}) {action}（{target}）。"
                "无需修改。如需调整，请分别配置 is_output_quantized 和 is_input_quantized。",
                console=False, level=logging.DEBUG,
            )


def apply_rules(sim, rules, *, verbose=False, saved_bindings=()):
    """Keep the usable session and its grids intact when a new policy fails."""
    graph = sim.model.model.graph
    nodes = list(copy.deepcopy(graph.node))
    graph_outputs = [v.name for v in graph.output]
    previous = dict(sim.__dict__)
    changed_maps = {
        name: value.copy()
        for name, value in previous.items()
        if name
        in {
            "qc_quantize_op_dict",
            "activation_names",
            "_rx_input_quantizers",
            "_rx_input_owned_io",
            "_rx_initial_grids",
        }
    }
    backup = []
    try:
        stats = _apply_rules(sim, rules, backup, saved_bindings)
    except Exception:
        _replace_nodes(graph, nodes)
        for output, name in zip(graph.output, graph_outputs):
            output.name = name
        for q, state, params, per_channel, encodings, mode in reversed(backup):
            if q.bitwidth != state["bitwidth"]:
                q.set_bitwidth(state["bitwidth"])
            if q.signed != state["signed"]:
                q.signed = state["signed"]
            if q.use_symmetric_encodings != state["is_symmetric"]:
                q.use_symmetric_encodings = state["is_symmetric"]
            if q.tensor_quantizer_params != params or q.quant_info.usePerChannelMode != per_channel:
                q.tensor_quantizer_params = params
                q.enable_per_channel_quantization(per_channel)
            if encodings:
                q.load_encodings(encodings)
            q.enabled = state["is_quantized"]
            q.op_mode = mode
        sim.__dict__.update(previous)
        sim.__dict__.update(changed_maps)
        for name in tuple(sim.__dict__):
            if name.startswith("_rx_") and name not in previous:
                delattr(sim, name)
        sim._producers = {v: n for n in graph.node for v in n.output if v}
        raise
    aliases = {group["add"]: name for name, group in sim._rx_linear_groups.items()}
    rules.log_applied_nodes(sim._rx_quantization_report, verbose=verbose, aliases=aliases)
    _log_shared_ports(sim)
    return stats


def _apply_rules(sim, rules, backup, saved_bindings):
    model = sim._rx_normalized_model
    by_name = {n.name: n for n in model.graph.node}
    native = getattr(sim, "_rx_native_recurrent", {})
    conv_bn = getattr(sim, "_rx_conv_bn_groups", {})
    bn_groups = {group["bn"]: group for group in conv_bn.values()}
    graph_inputs = {v.name for v in model.graph.input}
    graph_outputs = {v.name for v in model.graph.output}
    generated = {
        n for group in sim._rx_linear_groups.values() for n in group["generated_nodes"]
    }
    plans = []
    native_plans = {}
    for name, op in sim.connected_graph.get_all_ops().items():
        n = by_name.get(name)
        if n is None or name in generated:
            continue
        if name in native:
            native_plans[name] = rules.recurrent.prepare_node(n.op_type, name, native[name].module)
            continue
        parameters = {product.name: role for product, role in op.parameters.values()}
        weight, bias = sim._get_weight_and_bias(op)
        for param, role in ((weight, "weight"), (bias, "bias")):
            if param is not None:
                parameters[param.name] = role
        roles = [
            (
                "control"
                if sim._input_roles.is_control_port(name, i) or not _dtype(sim, v)
                else parameters.get(v, "data")
            )
            for i, v in enumerate(n.input)
        ]
        group = sim._rx_linear_groups.get(name)
        aliases = (group["matmul"],) if group and group["matmul"] != name else ()
        left_weight = n.op_type == "MatMul" and n.input and roles[0] == "weight"
        conv = {}
        if n.op_type in ("Conv", "ConvTranspose"):
            shape = sim._rx_activation_shapes.get(n.input[0])
            conv = dict(groups=next((a.i for a in n.attribute if a.name == "group"), 1),
                        in_channels=shape[1] if shape and len(shape) > 1 else None,
                        weight_shape=weight.shape if weight is not None else None)
        settings = rules.resolve(
            name, n.op_type, roles, parameters.values(), aliases=aliases, domain=n.domain, **conv,
            weight_operand=0 if left_weight else None,
        )
        for side, names in (("input", n.input), ("output", n.output)):
            for i, tensor in enumerate(names):
                q = sim.qc_quantize_op_dict.get(tensor)
                bn_internal = i == 0 and ((side == "output" and name in conv_bn)
                                           or (side == "input" and name in bn_groups))
                if bn_internal:
                    validate_fused_port(name, side, i, settings, rules.base_path, group="Conv/BatchNormalization fused")
                elif ((name, side, i) in getattr(sim, "_rx_fused_ports", ())
                      or side == "output" and getattr(q, "_rx_fused_boundary", False)):
                    validate_fused_port(name, side, i, settings, rules.base_path)
        if name in bn_groups:
            terminal = sim.qc_quantize_op_dict.get(bn_groups[name]["bn_output"])
            terminal_name = bn_groups[name]["bn_output"]
            initial_terminal = getattr(sim, "_rx_initial_grids", {}).get(terminal_name, {})
            terminal_enabled = initial_terminal.get("is_quantized", terminal is not None and terminal.enabled)
            if not terminal_enabled:
                node_enable = settings.match and rules._node_settings(
                    settings.match, rules.names[settings.match]).get("is_output_quantized")
                origin = settings.sources["output"][0].get("bitwidth")
                if origin and origin != f"{rules.base_path}.defaults.activations.output_bitwidth" and not node_enable:
                    raise ValueError(
                        f"{name}: disabled Conv/BatchNormalization terminal output"
                    )
                if not node_enable:
                    settings.output["is_quantized"] = False
        if group:
            # Original Add's output is the terminal output of the normalized Linear.
            key, terminal = rules.match(group["add"], (), rules._node_settings)
            if key:
                primary = (rules._node_settings(settings.match, rules.names[settings.match])
                           if settings.match else {})
                if "is_quantized" in terminal and terminal["is_quantized"] == settings.disabled:
                    legacy = "（旧字段 disable_quantization）" if "disable_quantization" in rules.names[key] else ""
                    raise ValueError(
                        f"{rules.node_path} 中 {group['add']} 的 is_quantized{legacy} 与 "
                        f"{group['matmul']} 冲突，请统一融合前两个节点的开关。"
                    )
                for field in terminal:
                    if not (
                        field.startswith("output_")
                        or field in ("is_output_quantized", "is_quantized")
                    ):
                        raise ValueError(
                            f"{group['add']}: normalized Linear has no independent internal {field}"
                        )
                for k, dest in (
                    ("output_bitwidth", "bitwidth"),
                    ("output_signed", "signed"),
                    ("output_symmetric", "is_symmetric"),
                    ("output_per_channel_quantization", "per_channel_quantization"),
                    ("output_channel_axis", "channel_axis"),
                    ("is_output_quantized", "is_quantized"),
                ):
                    if k in terminal:
                        original = primary.get(k)
                        if settings.disabled and k == "is_output_quantized":
                            original = False
                        value = terminal[k]
                        if original is not None and original != value:
                            rank = len(sim._rx_activation_shapes.get(group["output"]) or ())
                            if not (k == "output_channel_axis" and -rank <= original < rank
                                    and -rank <= value < rank and original % rank == value % rank):
                                raise ValueError(
                                    f"Conflicting Linear {k}: {group['matmul']}={original!r} "
                                    f"vs {group['add']}={value!r}"
                                )
                        settings.output[dest] = value
                        settings.sources["output"][0][dest] = f"{rules.node_path}.layer_name_config[{key!r}].{k}"
        plans.append((n, op, roles, parameters, settings))
    rules.finish()
    rules.validate_bias_alignment((n.name, n.op_type, policy) for n, _, _, _, policy in plans)
    signature = {
        node.name: (settings.inputs, settings.output, settings.params, settings.disabled)
        for node, _, _, _, settings in plans
    }
    signature.update({name: rules.recurrent.for_node(by_name[name].op_type, name) for name in native})
    if signature == getattr(sim, "_rx_last_effective", None):
        sim._rx_quantization_rules = rules
        for n, _, _, _, settings in plans:
            sim._rx_quantization_report[n.name].update(match=settings.match, sources=settings.sources)
        return _update_rule_stats(sim, len(plans))
    set_float_rounding(sim, False)
    base_owned = sim.__dict__.setdefault("_rx_base_input_owned_io", frozenset(sim._rx_input_owned_io))
    sim._rx_input_owned_io = set(base_owned)
    reusable = _detach_rule_inputs(sim)
    detached = bool(reusable)
    managed_inputs = set()
    protected = _protected_quantizer_ids(sim)
    protected.update(id(q) for q in sim.qc_quantize_op_dict.values()
                     if getattr(q, "_rx_fused_boundary", False))
    graph = sim.model.model.graph
    runtime = {n.name: n for n in graph.node}
    occupied = {v for n in graph.node for v in (*n.input, *n.output, n.name) if v}
    pending = []
    fp = []
    report = {}
    disabled_inputs = set()
    required_inputs = {}
    excluded = set()
    initial = sim.__dict__.setdefault("_rx_initial_grids", {})
    activation_names = set(sim.activation_names)
    for name, q in sim.qc_quantize_op_dict.items():
        if name not in initial:
            initial[name] = _settings(q, activation=name in activation_names)
    # Only split conflicting internal tensors. Model I/O, fusion and native
    # ownership can supersede the configurator's initial switches.
    conflicts = getattr(sim, "_rx_shared_activation_conflicts", set()) - graph_outputs
    port_defaults = getattr(sim, "_rx_port_defaults", {})
    if not hasattr(sim, "_rx_initial_input_settings"):
        for node, *_ in plans:
            for tensor in node.output:
                if tensor in conflicts and (node.name, "output") in port_defaults:
                    # Older artifacts can bind the merged grid to the producer.
                    initial[tensor]["is_quantized"] = (
                        tensor in saved_bindings or port_defaults[node.name, "output"]
                    )
    origin, passive_views = _layout_inputs(model, plans, rules, sim._rx_linear_groups, initial)
    # A propagated port can have no grid under its own tensor name. Freeze its
    # constructor-time fallback before another rule changes its producer.
    if not hasattr(sim, "_rx_initial_input_settings"):
        activation_grids = {q for name, q in sim.qc_quantize_op_dict.items() if name in activation_names}
        sim._rx_initial_input_settings = {}
        for node, op, roles, _, _ in plans:
            for idx, role in enumerate(roles):
                if role == "data":
                    base_grid = input_quantizer(sim, op, idx)
                    sim._rx_initial_input_settings[node.name, idx] = (
                        _settings(base_grid, activation=base_grid in activation_grids)
                        if base_grid is not None else {"is_quantized": False})
                    if node.input[idx] in conflicts and (node.name, "input") in port_defaults:
                        sim._rx_initial_input_settings[node.name, idx]["is_quantized"] = port_defaults[node.name, "input"]
    output_settings = {}
    added_output = False
    plan = QuantizerConfigPlan()

    def rounded(n, side, i, v, fields, ri=None, runtime_node=None):
        source = _dtype(sim, v)
        if source and (
            fields.get("unquantized_dtype", "float32") != "float32"
            or source != TensorProto.FLOAT
        ):
            fp.append(
                {
                    "node": n.name,
                    "runtime_node": runtime_node or n.name,
                    "direction": side,
                    "index": i,
                    "runtime_index": i if ri is None else ri,
                    "dtype": fields.get("unquantized_dtype", "float32"),
                    "source_type": source,
                }
            )

    for n, op, roles, parameters, settings in plans:
        if settings.disabled:
            excluded.add(n.name)
        for name, role in parameters.items():
            q = sim.qc_quantize_op_dict.get(name)
            if q is not None and id(q) not in protected:
                fields = {**initial[name], **settings.params[role]}
                _request(plan, q, fields, f"{n.name}.params.{role}")
        entry = {
            "type": n.op_type,
            "op_group": settings.op_group,
            "match": settings.match,
            "sources": settings.sources,
            "inputs": [],
            "outputs": [],
            "params": settings.params,
        }
        report[n.name] = entry
        excluded_ports = entry["excluded_ports"] = {}
        for i, role in enumerate(roles):
            if role != "data":
                excluded_ports[f"input.{i}"] = "control" if role == "control" else "parameter"
            elif (n.name, "input", i) in getattr(sim, "_rx_fused_ports", ()) or (n.name in bn_groups and i == 0):
                excluded_ports[f"input.{i}"] = "fused"
        for tensor, role in parameters.items():
            q = sim.qc_quantize_op_dict.get(tensor)
            if q is None:
                excluded_ports[f"param.{role}"] = "absent"
            elif id(q) in protected:
                excluded_ports[f"param.{role}"] = "fused" if n.name in bn_groups else "protected"
        group = sim._rx_linear_groups.get(n.name)
        outputs = [group["output"]] if group else n.output
        for i, name in enumerate(outputs):
            if not _dtype(sim, name) or n.op_type == "Constant":
                excluded_ports[f"output.{i}"] = "control" if name else "absent"
                continue
            q = sim.qc_quantize_op_dict.get(name)
            fields = settings.output.copy()
            if (n.name, "output", i) in getattr(sim, "_rx_fused_ports", ()) or (n.name in conv_bn and i == 0):
                excluded_ports[f"output.{i}"] = "fused"
            if (
                q is None
                and fields.get("is_quantized")
                and (
                    "is_output_quantized" in rules.op_types.get(n.op_type, {})
                    or settings.match
                )
            ):
                sim._insert_quantizer(name, is_param=False)
                added_output = True
                sim.activation_names.append(name)
                q = sim.qc_quantize_op_dict[name]
                initial[name] = _settings(q, activation=True)
            if q is not None:
                fields = {**initial[name], **fields}
                if id(q) in protected:
                    excluded_ports.setdefault(f"output.{i}", "protected")
                    fields["is_quantized"] = False
                else:
                    location = f"{n.name}.output[{i}]"
                    fields, shape = _activation_fields(sim, name, fields, location)
                    _request(plan, q, fields, location, activation_shape=shape)
            else:
                if fields.get("is_quantized") is not False:
                    excluded_ports.setdefault(f"output.{i}", "absent")
                fields["is_quantized"] = False
            output_settings[name] = fields
            entry["outputs"].append({"index": i, **fields})
            if not fields.get("is_quantized"):
                owner = sim._producers.get(name) if group else None
                rounded(
                    n,
                    "output",
                    i,
                    name,
                    fields,
                    runtime_node=owner.name if owner else n.name,
                )
    # All producer intents are known before deciding whether a consumer can reuse its grid.
    # Data constants, like model inputs, have no producer rule to own their grid.
    # A float branch or incompatible requests make integer branches port-local.
    constants = {t.name for t in model.graph.initializer}
    constants.update(t for n in model.graph.node if n.op_type == "Constant" for t in n.output)
    constants.difference_update(sim.param_names)
    external_sources = graph_inputs | constants
    external = {}
    # A global parameter grid would also change compiler attributes and Resize geometry.
    local_inputs = {origin(tensor) for tensor in sim._input_roles.attribute_ports.values()}
    local_inputs.update(origin(tensor) for node in model.graph.node if node.op_type == "Resize"
                        for i, tensor in enumerate(node.input)
                        if tensor and sim._input_roles.is_control_port(node.name, i))
    for n, op, roles, _, settings in plans:
        if n.name in passive_views:
            continue
        for i, (name, role, f) in enumerate(zip(n.input, roles, settings.inputs)):
            source = origin(name)
            if source in external_sources and role == "data":
                alias = sim._rx_input_quantizers.get((n.name, i))
                if (alias is None or source in constants) and source in initial:
                    fields, shape = _activation_fields(sim, name, {**initial[source], **f}, f"{n.name}.input[{i}]")
                    if alias is not None or (shape is not None and source != name):
                        local_inputs.add(source)
                    external.setdefault(source, []).append(fields)
    raw_inputs = set()
    shared_inputs = set()
    for name, requests in external.items():
        if name in graph_outputs or (name in graph_inputs and rules.backend["model_input"]):
            continue
        signatures = {(f.get("is_quantized"), _grid_format(f)) for f in requests}
        if name in local_inputs:
            raw_inputs.add(name)
        elif len(signatures) == 1 and id(sim.qc_quantize_op_dict[name]) not in protected:
            _request(
                plan, sim.qc_quantize_op_dict[name], requests[0], f"shared input {name}",
                activation_shape=sim._rx_activation_shapes.get(name),
            )
            shared_inputs.add(name)
        elif len(signatures) > 1:
            raw_inputs.add(name)
    for n, op, roles, parameters, settings in plans:
        for i, (name, role, f) in enumerate(zip(n.input, roles, settings.inputs)):
            if role != "data":
                continue
            source = origin(name)
            alias = sim._rx_input_quantizers.get((n.name, i))
            base = sim.qc_quantize_op_dict.get(alias or source)
            if base is None:
                base = input_quantizer(sim, op, i)
            baseline = sim._rx_initial_input_settings[n.name, i]
            if name not in conflicts:
                baseline = initial.get(alias or source, baseline)
            fields = {**baseline, **f}
            producer = output_settings.get(source, initial.get(source, {}))
            enabled = fields.get("is_quantized", False)
            if base is not None and id(base) in protected:
                report[n.name]["excluded_ports"].setdefault(f"input.{i}", "protected")
                enabled = False
            if not enabled:
                if f.get("is_quantized") is False:
                    disabled_inputs.add((n.name, i))
                if alias:
                    _request(
                        plan, base, {"is_quantized": False}, f"{n.name}.input[{i}]"
                    )
                rounded(n, "input", i, name, fields)
            elif n.name not in passive_views:
                location = f"{n.name}.input[{i}]"
                fields, shape = _activation_fields(sim, name, fields, location)
                format_differs = _grid_format(fields) != _grid_format(producer)
                # An inherited input still needs its own grid if the producer no longer supplies it.
                needs_local = (
                    source in raw_inputs or not producer.get("is_quantized")
                    or format_differs or (shape is not None and source != name)
                )
                if alias is not None or (source not in shared_inputs and needs_local):
                    q = _local_input(sim, n, i, base, runtime[n.name], pending, occupied, reusable)
                    if alias is None:
                        managed_inputs.add((n.name, i))
                    fields.setdefault("per_channel_quantization", False)
                    _request(plan, q, fields, location, activation_shape=shape)
                if source in output_settings and f"input.{i}" not in report[n.name]["excluded_ports"]:
                    port = (n.name, i)
                    required_inputs[port] = sim._rx_input_quantizers.get(port, source)
            report[n.name]["inputs"].append(
                {"index": i, **fields, "is_quantized": enabled}
            )
    for name in raw_inputs:
        plan.request(
            sim.qc_quantize_op_dict.get(name),
            "enabled",
            False,
            f"consumer-owned input {name}",
        )
    for port, q in reusable.items():
        if q.is_encoding_frozen() and q.enabled:
            raise RuntimeError(f"Cannot remove a frozen ONNX input grid at {port}")
    changes = QuantizerConfigPlan()
    for q, settings in plan.entries():
        current = _settings(q)
        actual = {
            "enabled": q.enabled,
            "bitwidth": q.bitwidth,
            "signed": q.signed,
            "symmetric": q.use_symmetric_encodings,
            "per_channel_quantization": q.quant_info.usePerChannelMode,
            "activation_params": q.tensor_quantizer_params,
        }
        if any(actual[k] != v for k, v in settings.items()):
            if q.is_encoding_frozen():
                raise RuntimeError("Cannot reconfigure a frozen ONNX quantizer")
            if settings.get("signed") is False and q.use_strict_symmetric:
                raise ValueError("Strict symmetric requires a signed integer domain")
            for field, value in settings.items():
                if value != actual[field]:
                    changes.request(q, field, value, "effective port configuration")
            backup.append(
                (
                    q,
                    current,
                    q.tensor_quantizer_params,
                    q.quant_info.usePerChannelMode,
                    q.get_encodings() if q.is_initialized() else None,
                    q.op_mode,
                )
            )
    _apply_plan(changes)
    for (name, index), tensor in required_inputs.items():
        grid = sim.qc_quantize_op_dict.get(tensor)
        if grid is None or not grid.enabled:
            raise RuntimeError(f"{name}.input[{index}] 要求量化，但网格 {tensor} 缺失或已关闭。")
    for name, adapter in native.items():
        n = by_name[name]
        section = rules.recurrent.for_node(n.op_type, name)
        enabled = native_plans[name][0]
        report[name] = {"type": n.op_type, "is_quantized": enabled, "config": section}
        if not enabled:
            f = {**rules.defaults["activations"], **rules.op_types.get(n.op_type, {})}
            for ri, i in enumerate((0, 5, 6) if n.op_type == "LSTM" else (0, 5)):
                if i < len(n.input) and n.input[i]:
                    rounded(
                        n,
                        "input",
                        i,
                        n.input[i],
                        {
                            "unquantized_dtype": f.get(
                                "unquantized_input_dtype", "float32"
                            )
                        },
                        ri,
                    )
            for i, v in enumerate(n.output):
                if v:
                    rounded(
                        n,
                        "output",
                        i,
                        v,
                        {
                            "unquantized_dtype": f.get(
                                "unquantized_output_dtype", "float32"
                            )
                        },
                    )
    graph.node.extend(pending)
    sim._rx_quantization_rules = rules
    sim._rx_quantization_report = report
    sim._rx_disabled_input_ports = disabled_inputs
    sim._rx_required_input_grids = {
        port: tensor for port, tensor in required_inputs.items() if port in sim._rx_input_quantizers
    }
    sim._rx_disabled_output_ports = {
        (n.name, i) for n, _, _, _, node in plans if node.output.get("is_quantized") is False
        for i, tensor in enumerate(n.output) if tensor and _dtype(sim, tensor) is not None
    }
    sim._excluded_layer_names = sorted(excluded)
    sim._rx_explicit_disabled_quantizers = {
        id(q) for q, s in plan.entries() if s.get("enabled") is False
    }
    sim._rx_input_owned_io.update(raw_inputs)
    sim._rx_rule_local_ports = managed_inputs
    sim._rx_float_ports = fp
    sim._rx_nodes_before_rounding = [copy.deepcopy(n) for n in graph.node] if fp else []
    sim._rx_rounding_active = False
    if fp:
        set_float_rounding(sim, True)
    elif detached or pending or added_output:
        sim._producers = {v: n for n in graph.node for v in n.output if v}
        sim._rebuild_session()
    for _, apply in native_plans.values():
        apply()
    sim._rx_last_effective = signature
    return _update_rule_stats(sim, len(plans))


def _update_rule_stats(sim, plan_count):
    # Explicit JSON2 matches can change even when all effective grids are identical.
    report = sim._rx_quantization_report
    matched = sum(bool(entry.get("match")) for entry in report.values())
    disabled = len(sim._excluded_layer_names)
    sim._rx_rule_stats = {
        "name_matched": matched,
        "disabled_ops": disabled,
        "applied_ops": plan_count - disabled,
        "type_matched": 0,
        "default_ops": len(report) - matched,
        "ignored_types": [],
        "unsupported_types": [],
    }
    return dict(sim._rx_rule_stats)
