"""File-only per-operator diagnostics for RX calibration, export and reload."""

from copy import deepcopy
import hashlib
import json

from .run_context import active_run


def _grid(quantizer, requested):
    """Read live widths after alignment, without collecting channel-sized arrays."""
    q = quantizer
    if q is None or not getattr(q, "enabled", True):
        return {"is_quantized": False, "dtype": requested.get("unquantized_dtype", "float32")}
    width = int(q.bitwidth)
    result = {"is_quantized": True, "bitwidth": width}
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
    for name, attrs in points.items():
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
        result[name] = {"bitwidth": attrs["bitwidth"], "signed": signed,
                        "is_symmetric": attrs.get("is_symmetric", True)}
        if granularity is not None:
            result[name]["granularity"] = granularity
    return {"power_of_2": policy, "operator_config": result}


def _torch_fields(module, entry):
    for side in ("input", "output"):
        grids = getattr(module, side + "_quantizers", ())
        for index, fields in enumerate(entry[side + "s"]):
            if index < len(grids):
                entry[side + "s"][index] = dict(index=index, **_grid(grids[index], fields))
    params = getattr(module, "param_quantizers", {})
    for role, fields in entry["params"].items():
        if role in params:
            entry["params"][role] = _grid(params[role], fields)


def _onnx_fields(sim, op, entry):
    from aimet_onnx.rx_ptq.input_quantization import input_quantizer

    # A disabled consumer can share a tensor with an enabled producer.
    for fields in entry["inputs"]:
        index = fields["index"]
        q = input_quantizer(sim, op, index) if fields["is_quantized"] else None
        grid = _grid(q, fields)
        fields.clear()
        fields.update(index=index, **grid)
    group = getattr(sim, "_rx_linear_groups", {}).get(op.name)
    for fields in entry["outputs"]:
        index = fields["index"]
        tensor = group["output"] if group else op.outputs[index].name
        q = sim.qc_quantize_op_dict.get(tensor) if fields["is_quantized"] else None
        grid = _grid(q, fields)
        fields.clear()
        fields.update(index=index, **grid)
    params = {role: product.name for product, role in op.parameters.values()}
    for role, param in zip(("weight", "bias"), sim._get_weight_and_bias(op)):
        if param is not None:
            params[role] = param.name
    for role, fields in entry["params"].items():
        entry["params"][role] = _grid(sim.qc_quantize_op_dict.get(params.get(role)), fields)


def _entries(sim, model, onnx):
    rules = model._rx_quantization_rules
    if onnx:
        ops = sim.connected_graph.get_all_ops()
        native = {key: adapter.module for key, adapter in getattr(sim, "_rx_native_recurrent", {}).items()}
    else:
        ops = dict(model.named_modules())
    for name, template in model._rx_quantization_report.items():
        entry = deepcopy(template)
        if "config" in entry:
            module = native[name] if onnx else ops[name]
            entry.pop("config")
            entry["match"] = rules._selected_rules.get(name)
            entry["sources"] = rules.recurrent.node_sources.get(name, {})
            entry["is_quantized"] = module.use_quantization
            if module.use_quantization:
                entry.update(_native(module, entry["type"]))
        elif onnx:
            _onnx_fields(sim, ops[name], entry)
        else:
            _torch_fields(ops[name], entry)
        yield {"node": name, **entry}


def log_quantization_report(sim, stage):
    """Write one searchable JSON line per node, once for each distinct final configuration."""
    run = active_run()
    onnx = hasattr(sim, "qc_quantize_op_dict")
    model = sim if onnx else sim.model
    if run is None or not hasattr(model, "_rx_quantization_report"):
        return
    rules = model._rx_quantization_rules
    header = {"framework": "onnx" if onnx else "torch", "nodes": len(model._rx_quantization_report),
              "base_config": rules.base_path, "node_config": rules.node_path if rules.nodes else None,
              "effective_config": getattr(sim, "_rx_effective_config", None)}

    def encode(value):
        return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))

    lines = [encode(entry) for entry in _entries(sim, model, onnx)]
    digest = hashlib.sha256(encode(header).encode())
    for line in lines:
        digest.update(line.encode())
    identity = (run.execution_id, digest.digest())
    if stage == "export" and getattr(sim, "_rx_logged_report", None) == identity:
        return
    run.message("quantization_report " + encode(dict(stage=stage, **header)), console=False)
    for line in lines:
        run.message("quantization_operator " + line, console=False)
    sim._rx_logged_report = identity
