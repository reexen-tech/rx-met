"""Derive native bias grids from the current Linear accumulator units."""
import numpy as np


def products(module, direction, side, activation, weights, *, packed=False):
    """Use the same FP32 product as the native Linear execution parameters."""
    gru = hasattr(module, "_bitwidth_config")
    gates = 3 if gru else 4
    rows = gates * module.hidden_size
    scales = np.asarray(weights, dtype=np.float32).reshape(-1)
    if scales.size not in (1, gates, rows):
        raise ValueError(f"weight_{side}: invalid scale count {scales.size}")
    scales = np.repeat(scales, rows // scales.size) * np.float32(activation)
    if not np.all(np.isfinite(scales) & (scales > 0)):
        raise ValueError(f"bias_{side}: invalid accumulator scale")

    suffix = "_reverse" if direction else ""
    param = getattr(module, f"bias_{side}_l0{suffix}")
    bias = param.detach().float().cpu().numpy().reshape(gates, -1)
    if gru:
        bias = bias[[1, 0, 2]]  # RZN -> ZRN
    elif packed:
        bias = bias[[0, 3, 1, 2]]  # IFGO -> IOFC
    bits = module._rx_bias_width
    codes = np.rint(bias.reshape(-1).astype(np.float32 if gru else np.float64) / scales)
    limit = 1 << (bits - 1)
    if not np.all(np.isfinite(codes) & (codes >= -limit) & (codes < limit)):
        raise ValueError(f"bias_{side}{suffix}: aligned bias overflows INT{bits}")
    return scales.tolist()


def align_gru(module, params, reverse):
    width = getattr(module, "_rx_bias_width", None)
    if width is None or not module.bias:
        return
    ih = products(module, reverse, "ih", params.scale_x_, params.scale_W_)
    hh = products(module, reverse, "hh", params.scale_h_, params.scale_R_)
    params.scale_bw_, params.scale_br_ = ih, hh
    params.bias_aligned_ = True


def align_lstm(module, ops, reverse):
    for side, source in (("ih", "input"), ("hh", "output")):
        record = ops["bias_" + side]
        scales = products(module, reverse, side, ops[source]["scale"], ops["weight_" + side]["scale"])
        limit = 1 << (module._rx_bias_width - 1)
        record.update(scale=scales, zero_point=[0] * len(scales),
                      real_min=[-limit * s for s in scales], real_max=[(limit-1) * s for s in scales])


def packed_scales(module, entry, params):
    """Match the exported [direction, projection, gate, channel] layout."""
    from .rx_mixed_recurrent import parameter_record

    scales = []
    for d in range(1 + int(module.bidirectional)):
        ops = entry["internal_ops_reverse" if d else "internal_ops"]
        key = "add_final_hidden" if entry.get("is_GRU") else "output"
        feedback = ops[key if entry["output"] else "linear_hh_input"]["output"][0]
        for side, source in (("ih", entry["input"]["0"]), ("hh", feedback)):
            weight = parameter_record(params, "weight_" + side, d, module.bidirectional)
            scales.extend(products(module, d, side, source["scale"], weight["scale"], packed=True))
    return scales


def update_packed_bias(module, entry, params):
    width = getattr(module, "_rx_bias_width", None)
    if width is None or not module.bias:
        return
    scales = packed_scales(module, entry, params)
    limit = 1 << (width - 1)
    params["bias"].update(scale=scales, zero_point=[0] * len(scales),
                          n=np.rint(-np.log2(scales)).astype(int).tolist(),
                          real_min=[-limit * s for s in scales], real_max=[(limit-1) * s for s in scales])
