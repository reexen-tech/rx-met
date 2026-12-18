"""File-only per-operator diagnostics for RX calibration, export and reload."""

from copy import deepcopy

from .run_context import active_run


def _grid(quantizer, requested, owners, location):
    """Read the live grid in the signed or unsigned integer domain used by the compiler."""
    q = quantizer
    if q is None or not getattr(q, "enabled", True):
        return {"is_quantized": False, "dtype": requested.get("unquantized_dtype", "float32")}
    width = int(q.bitwidth)
    result = {"is_quantized": True, "bitwidth": width}
    owner = owners.setdefault(id(q), location)
    if owner != location:
        result["shared_with"] = owner
    if hasattr(q, "quant_info"):
        signed = q.signed
        symmetric = q.use_symmetric_encodings
        per_channel = q.quant_info.usePerChannelMode
        floating = q.data_type.name == "float"
    else:
        signed = getattr(q, "signed", None)
        symmetric = getattr(q, "symmetric", None)
        per_channel = bool(getattr(q, "shape", ()))
        floating = signed is None
    if floating:
        result["dtype"] = f"FLOAT{width}"
    else:
        result.update(signed=signed, is_symmetric=symmetric, per_channel_quantization=per_channel,
                      dtype=("INT" if signed else "UINT") + str(width))
        result["initialized"] = bool(q.is_initialized())
        if result["initialized"]:
            if hasattr(q, "quant_info"):
                encodings = q.get_encodings()
                qmin = -(1 << (width - 1)) + int(q.use_strict_symmetric) if signed else 0
                result["scale"] = [float(enc.delta) for enc in encodings]
                result["zero_point"] = [qmin - int(enc.offset) for enc in encodings]
            else:
                scale = q.get_scale().detach().reshape(-1)
                offset = q.get_offset().detach().reshape(-1)
                result["scale"] = scale.cpu().tolist()
                result["zero_point"] = (-offset).cpu().tolist()
                if q.zero_point_shift:
                    result["zero_point_shift"] = q.zero_point_shift
        if per_channel and "channel_axis" in requested:
            result["channel_axis"] = requested["channel_axis"]
    if requested.get("bitwidth", width) != width:
        result["requested_bitwidth"] = requested["bitwidth"]
    return result


def _native(module, kind):
    config = module.get_quant_config()
    lstm = kind == "LSTM"
    points = config["operators"] if lstm else config
    policy = {"enabled": config["scale_mode"] == "pot2" if lstm else module.use_po2_scale,
              "method": module.po2_method, "tolerance": module.po2_tolerance}
    result = {}
    calibrated = module.is_calibrated()
    mixed = getattr(module, "_rx_mixed_loaded", None)
    disabled = getattr(module, "_rx_disabled_points", ())
    exported = module.export_quant_params() if lstm and calibrated and not mixed else None
    for name, attrs in points.items():
        if name in ("bias_ih", "bias_hh") and not module.bias:
            continue
        if (name != "output" and name in disabled) or (disabled and name.startswith("mul_")):
            result[name] = {"is_quantized": False}
            continue
        if lstm:
            signed = not attrs.get("is_unsigned", False)
            granularity = attrs.get("granularity")
        else:
            # The standalone GRU API returns width/symmetry but keeps signedness
            # and grouping on the C++ configuration object.
            prefix = {"input": "x", "output": "h", "weight_ih": "W", "weight_hh": "R",
                      "bias_ih": "bw", "bias_hh": "br"}.get(name, name)
            signed = not getattr(module._bitwidth_config, prefix + "_unsigned_", False)
            mode = getattr(module._bitwidth_config, prefix + "_granularity_", None)
            granularity = ("per_tensor", "per_gate", "per_channel")[mode] if mode is not None else None
        result[name] = {"is_quantized": True, "initialized": calibrated,
                        "bitwidth": attrs["bitwidth"], "signed": signed,
                        "is_symmetric": attrs.get("is_symmetric", True)}
        if name == "input" and getattr(module, "_rx_requested_input", None) is False:
            result[name].update(requested_is_quantized=False, reason="Linear_ih requires quantized input")
        if granularity is not None:
            result[name]["granularity"] = granularity
        if calibrated:
            for suffix in ("", "_reverse") if module.bidirectional else ("",):
                if mixed:
                    entry, parameters = mixed
                    if name.startswith(("weight_", "bias_")) and not name.endswith("_linear"):
                        from .rx_mixed_recurrent import parameter_record
                        record = parameter_record(parameters, name, int(bool(suffix)), module.bidirectional)
                        scale, zero = record["scale"], record["zero_point"]
                    else:
                        role = "add_final_hidden" if not lstm and name == "output" else name
                        if name == "output" and name in disabled:
                            role = "linear_hh_input"
                        record = (entry["input"]["0"] if name == "input" else
                                  entry["internal_ops" + suffix][role]["output"][0])
                        scale, zero = record["scale"], record["zero_point"]
                elif lstm:
                    values = exported["operators" + suffix][name]
                    scale, zero = values["scale"], values["zero_point"]
                else:
                    params = getattr(module, "quant_params" + suffix)
                    scale = getattr(params, "scale_" + prefix + "_")
                    zero = getattr(params, "zp_" + prefix + "_", 0)
                scales = [float(scale)] if isinstance(scale, (int, float)) else list(scale)
                result[name]["scale" + suffix] = scales
                result[name]["zero_point" + suffix] = zero if isinstance(zero, list) else [zero] * len(scales)
    if "output" in disabled:
        result["linear_hh_input"] = result["output"]
        result["output"] = {"is_quantized": False}
    return {"power_of_2": policy, "operator_config": result}


def _point_grid(entry, side, index, q, fields, owners):
    key = f"{side}.{index}"
    excluded = entry.setdefault("excluded_ports", {})
    if key in excluded:
        return {"is_quantized": False, "excluded": excluded[key]}
    if q is None and fields.get("is_quantized") is not False:
        excluded[key] = "absent"
        return {"is_quantized": False, "excluded": "absent"}
    return _grid(q, fields, owners, f'{entry["node"]}.{key}')


def _torch_fields(module, entry, owners):
    for side in ("input", "output"):
        grids = getattr(module, side + "_quantizers", ())
        for index, fields in enumerate(entry[side + "s"]):
            if index < len(grids):
                grid = _point_grid(entry, side, index, grids[index], fields, owners)
                entry[side + "s"][index] = dict(index=index, **grid)
    params = getattr(module, "param_quantizers", {})
    for role, fields in entry["params"].items():
        if role in params:
            entry["params"][role] = _point_grid(entry, "param", role, params[role], fields, owners)


def _onnx_fields(sim, op, entry, owners):
    from aimet_onnx.rx_ptq.input_quantization import input_quantizer

    # A disabled consumer can share a tensor with an enabled producer.
    for fields in entry["inputs"]:
        index = fields["index"]
        q = input_quantizer(sim, op, index) if fields["is_quantized"] else None
        grid = _point_grid(entry, "input", index, q, fields, owners)
        fields.clear()
        fields.update(index=index, **grid)
    group = getattr(sim, "_rx_linear_groups", {}).get(op.name)
    for fields in entry["outputs"]:
        index = fields["index"]
        tensor = group["output"] if group else op.outputs[index].name
        q = sim.qc_quantize_op_dict.get(tensor) if fields["is_quantized"] else None
        grid = _point_grid(entry, "output", index, q, fields, owners)
        fields.clear()
        fields.update(index=index, **grid)
    params = {role: product.name for product, role in op.parameters.values()}
    for role, param in zip(("weight", "bias"), sim._get_weight_and_bias(op)):
        if param is not None:
            params[role] = param.name
    for role, fields in entry["params"].items():
        q = sim.qc_quantize_op_dict.get(params.get(role))
        entry["params"][role] = _point_grid(entry, "param", role, q, fields, owners)


def _entries(sim, model, onnx):
    rules = model._rx_quantization_rules
    owners = {}
    if onnx:
        ops = sim.connected_graph.get_all_ops()
        native = {key: adapter.module for key, adapter in getattr(sim, "_rx_native_recurrent", {}).items()}
    else:
        ops = dict(model.named_modules())
    for name, template in model._rx_quantization_report.items():
        entry = deepcopy(template)
        entry["node"] = name
        if name in rules.unknown_nodes:
            entry["json2_key"] = rules.unknown_nodes[name]["json2_key"]
        if "config" in entry:
            module = native[name] if onnx else ops[name]
            entry.pop("config")
            entry["match"] = rules._selected_rules.get(name)
            entry["sources"] = dict(rules.recurrent.node_sources.get(name, {}))
            if "bias" in entry["sources"]:
                bias_source = entry["sources"].pop("bias")
                if module.bias:
                    entry["sources"].update(bias_ih=bias_source, bias_hh=bias_source)
            entry["is_quantized"] = module.use_quantization
            if module.use_quantization:
                entry.update(_native(module, entry["type"]))
            else:
                from .rx_recurrent_config import _POINTS

                points = _POINTS[entry["type"]] - {"bias"}
                if module.bias:
                    points.update(("bias_ih", "bias_hh"))
                entry["operator_config"] = {
                    key: {"is_quantized": False}
                    for key in sorted(points)
                }
        elif onnx:
            _onnx_fields(sim, ops[name], entry, owners)
        else:
            _torch_fields(ops[name], entry, owners)
        for role in entry.get("params", {}):
            entry["sources"]["params"].setdefault(role, {}).setdefault("is_quantized", "frontend")
        yield entry


def _sources(value, rules):
    if isinstance(value, dict):
        return {k: _sources(v, rules) for k, v in value.items()}
    if isinstance(value, list):
        return [_sources(v, rules) for v in value]
    if isinstance(value, str):
        for label, path in (("JSON1", rules.base_path), ("JSON2", rules.node_path)):
            if value.startswith(path + "."):
                return label + value[len(path):]
    return value


def operator_snapshot(sim):
    """Detach values from live quantizers before conversion can overwrite them."""
    onnx = hasattr(sim, "qc_quantize_op_dict")
    model = sim if onnx else sim.model
    if not hasattr(model, "_rx_quantization_report"):
        return {}
    entries = {}
    for entry in _entries(sim, model, onnx):
        entry["sources"] = _sources(entry.get("sources", {}), model._rx_quantization_rules)
        active = [point["is_quantized"] for _, point in _points(entry) if "excluded" not in point]
        if not active:
            entry["status"] = "N/A"
        elif all(active):
            entry["status"] = "FULL"
        elif any(active):
            entry["status"] = "PARTIAL"
        else:
            entry["status"] = "OFF"
        entries[entry["node"]] = entry
    return entries


def _previous_values(before, after):
    """Store only fields that differ from the next snapshot, including removed nodes."""
    changes = {}
    for key in before.keys() | after.keys():
        old, new = before.get(key), after.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            nested = _previous_values(old, new)
            if nested:
                changes[key] = nested
        elif old != new or (key in before) != (key in after):
            changes[key] = old
    return changes


def _table(rows):
    widths = [max(len(value) for value in col) for col in zip(*rows)]
    return ["  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip() for row in rows]


def _points(node):
    if "operator_config" in node:
        for point in node["operator_config"].values():
            yield node["type"], point
        return
    for side in ("inputs", "outputs"):
        for point in node[side]:
            yield side, point
    for role, point in node["params"].items():
        yield role if role in ("weight", "bias") else "other_params", point


def _coverage(entries):
    categories = ("inputs", "outputs", "weight", "bias", "other_params", "GRU", "LSTM")
    counts = {name: dict(total=0, enabled=0, disabled=0, uninitialized=0)
              for name in (*categories, "total")}
    groups, excluded = {}, {}
    unique = shared = 0
    for node in entries.values():
        for reason in node.get("excluded_ports", {}).values():
            excluded[reason] = excluded.get(reason, 0) + 1
        for category, point in _points(node):
            if "excluded" in point:
                continue
            active = point["is_quantized"]
            if active and category not in ("GRU", "LSTM"):
                if "shared_with" in point:
                    shared += 1
                else:
                    unique += 1
            for bucket in (counts[category], counts["total"]):
                bucket["total"] += 1
                bucket["enabled" if active else "disabled"] += 1
                if active and point.get("initialized") is False:
                    bucket["uninitialized"] += 1
        group = node.get("op_group") or ("Native" if "operator_config" in node else "UNKNOWN")
        group_counts = groups.setdefault(group, {"total": 0, "FULL": 0, "PARTIAL": 0, "OFF": 0, "N/A": 0})
        group_counts["total"] += 1
        group_counts[node["status"]] += 1
    for bucket in counts.values():
        bucket["enabled_ratio"] = bucket["enabled"] / bucket["total"] if bucket["total"] else None
    return {"points": counts, "groups": groups, "excluded": excluded,
            "unique_enabled_quantizers": unique, "shared_references": shared}


def _coverage_table(coverage):
    rows = [("Point", "Total", "Enabled", "Disabled", "Uninitialized", "Enabled %")]
    for name, item in coverage["points"].items():
        ratio = item["enabled_ratio"]
        rows.append((name, *(str(item[k]) for k in ("total", "enabled", "disabled", "uninitialized")),
                     "-" if ratio is None else f"{ratio:.1%}"))
    groups = [("Group", "Total", "FULL", "PARTIAL", "OFF", "N/A")]
    for name, item in coverage["groups"].items():
        groups.append((name, *(str(item[k]) for k in ("total", "FULL", "PARTIAL", "OFF", "N/A"))))
    note = (f'普通量化器去重后启用 {coverage["unique_enabled_quantizers"]} 个 | '
            f'共享引用 {coverage["shared_references"]} 个 | 排除项 {sum(coverage["excluded"].values())} 个')
    return "\n".join(["量化点统计", *_table(rows), note, "算子分组统计", *_table(groups)])


def _summary(entries):
    rows = [("Node", "Type", "Group", "Status", "Input", "Output", "Weight", "Bias", "Other params")]
    native = []

    def dtype(grid):
        if "excluded" in grid:
            return "-"
        if grid.get("initialized") is False:
            return "PENDING"
        if "dtype" in grid:
            return grid["dtype"].upper().replace("FLOAT", "FP")
        if "bitwidth" in grid:
            return ("INT" if grid["signed"] else "UINT") + str(grid["bitwidth"])
        return "-"

    def ports(items):
        return ",".join(map(dtype, items)) or "-"

    for name, node in entries.items():
        if "is_quantized" in node:
            points = node.get("operator_config", {})
            rows.append((name or "<root>", node["type"], "Native", node["status"],
                         dtype(points.get("input", {})), dtype(points.get("output", {})),
                         ports([points[p] for p in ("weight_ih", "weight_hh") if p in points]),
                         ports([points[p] for p in ("bias_ih", "bias_hh") if p in points]), "-"))
            if node["is_quantized"]:
                native.append(f'{node["type"]} {name} | Po2={node["power_of_2"]["enabled"]}')
                native.extend(_table([("Point", "Dtype", "Symmetric", "Granularity")] + [
                    (point, dtype(grid), str(grid["is_symmetric"]), grid.get("granularity", "per_tensor"))
                    if grid["is_quantized"] else (point, "FP32", "-", "-")
                    for point, grid in points.items()
                ]))
        else:
            params = node["params"]
            others = [f"{key}={dtype(grid)}" for key, grid in params.items() if key not in ("weight", "bias")]
            rows.append((name or "<root>", node["type"], node.get("op_group") or "UNKNOWN", node["status"],
                         ports(node["inputs"]), ports(node["outputs"]),
                         dtype(params.get("weight", {})), dtype(params.get("bias", {})), ",".join(others) or "-"))
    return "\n".join(_table(rows) + native)


def log_quantization_report(sim, stage, *, workflow=None, calibrated=None, converted=None):
    """Save actual grids once per state and render only changed nodes in the summary."""
    run = active_run()
    onnx = hasattr(sim, "qc_quantize_op_dict")
    model = sim if onnx else sim.model
    if run is None or not hasattr(model, "_rx_quantization_report"):
        return
    rules = model._rx_quantization_rules
    report = run.quantization
    entries = operator_snapshot(sim)
    coverage = _coverage(entries)
    previous = report["operators"]
    diff = _previous_values(previous, entries) if report["events"] else {}
    # Paths can change when the graph is restored from metadata. They do not change its grids.
    changed = sorted(k for k, v in diff.items() if not isinstance(v, dict) or set(v) - {"sources", "match"})
    event = {"stage": stage, "framework": "onnx" if onnx else "torch", "nodes": len(entries),
             "changed_nodes": changed, "previous": diff}
    if workflow is not None:
        event["stages"] = workflow["stages"]
        event["calibration"] = workflow["calibration"]
        if calibrated is not None:
            event["before_conversion"] = _previous_values(calibrated, converted if converted is not None else entries)
        if converted is not None:
            event["before_alignment"] = _previous_values(converted, entries)
        bias = workflow["bias_align"]
        if bias:
            event["bias_alignment"] = {k: v for k, v in bias.items() if k != "scale_changes"}
            event["aligned_nodes"] = [v.get("op", v.get("layer")) for v in bias["scale_changes"]]
        if workflow["po2"]:
            po2 = workflow["po2"]
            event["po2"] = {k: po2[k] for k in ("verification", "stats", "all_power_of_2") if k in po2}
    first = not report["events"]
    if first:
        report.update(base_config=rules.base_path, node_config=rules.node_path if rules.nodes else None)
        run.message(f'量化配置 JSON1={rules.base_path} | JSON2={report["node_config"] or "-"}', console=False)
    effective = getattr(sim, "_rx_effective_config", None)
    if effective and effective != report.get("effective_config"):
        if "effective_config" in report:
            event["previous_config"] = report["effective_config"]
        report["effective_config"] = effective
        power, bias = effective["power_of_2"], effective["bias_alignment"]
        run.message(f'校准 {effective["calibration"]["method"]} | Po2 method={power["method"]} '
                    f'enabled={power["enabled"]} tolerance={power["tolerance"]} | '
                    f'bias 对齐={bias["enabled"]} INT{bias["bitwidth"]}')
    if report.get("coverage") != coverage:
        run.message("\n" + _coverage_table(coverage), console=False)
    report["coverage"] = coverage
    report["operators"] = entries
    report["events"].append(event)
    run.save_quantization()
    label = {"compute_encodings": "校准完成", "calibration_failed": "校准中断",
             "export": "导出完成", "reload": "重载完成"}[stage]
    summary = f'{label} {event["framework"]} | {len(entries)} 个节点'
    if not first:
        summary += f' | 量化配置及网格变化 {len(changed)} 个节点'
    if workflow and stage == "compute_encodings":
        summary += (f' | Po2 变化 {len(event.get("before_conversion", {}))} 个节点'
                    if workflow["po2"] else ' | Po2 已跳过')
        summary += (f' | bias 对齐 {len(event.get("aligned_nodes", []))} 个节点'
                    if workflow["bias_align"] else ' | bias 对齐已跳过')
    run.message(summary)
    display = entries if first else {k: entries[k] for k in changed if k in entries}
    if display:
        run.message("\n" + _summary(display), console=False)
