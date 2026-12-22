"""Update native recurrent boundaries through the operator encoding interface."""

import math
from ctypes import c_float


def same_native_scale(left, right):
    """Compare at the FP32 precision of native GRU/LSTM boundaries only."""
    a, b = c_float(left).value, c_float(right).value
    return a == b and a > 0 and math.isfinite(a)


def locked(module):
    check = getattr(module, "quant_params_locked", None)
    return check() if check else module._quant_params_locked


def prepare_boundary_update(module, name, updates):
    """Validate a complete replacement without publishing a partially loaded module."""
    if locked(module):
        raise ValueError(f"{name}: locked native grid cannot be replaced")
    candidate = object.__new__(type(module))
    candidate.__dict__ = module.__dict__.copy()
    # Keep the native calibration bundle intact across temporary edge
    # overrides. Only a checkpoint import should switch to sparse storage.
    disabled = (None if getattr(candidate, "_rx_mixed_loaded", None)
                else candidate.__dict__.pop("_rx_disabled_points", None))
    document = candidate.export_quant_params_to_aimet_format({}, module_name=name, for_onnx=False)
    record = document["activation_encodings"][name]
    for side, grid in updates.items():
        original = (record["internal_ops"][side]["output"][0] if side == "cell_state"
                    else record[side]["0"])
        point = dict(original, scale=grid.scale, zero_point=grid.zero_point,
                     real_min=float(grid.real_min), real_max=float(grid.real_max),
                     n=round(-math.log2(grid.scale)))
        if side != "cell_state":
            record[side]["0"] = point
        key = "add_final_hidden" if side == "output" and record.get("is_GRU") else side
        if key in record["internal_ops"]:
            record["internal_ops"][key]["output"] = [point]
        if side == "input" and key in record.get("internal_ops_reverse", {}):
            record["internal_ops_reverse"][key]["output"] = [point]
    if getattr(candidate, "_rx_bias_width", None):
        from .rx_recurrent_bias import update_packed_bias
        params = {k.removeprefix(name + "."): v for k, v in document["param_encodings"].items()}
        update_packed_bias(candidate, record, params)
    if not candidate.load_quant_params_from_aimet_format(document, module_name=name, verbose=False):
        raise ValueError(f"{name}: cannot restore shared activation grid")
    if disabled is not None:
        candidate._rx_disabled_points = disabled
    # A boundary override is part of this calibration, not a fresh import.
    for key in ("quant_ranges", "quant_ranges_reverse", "hist_collectors",
                "hist_collectors_reverse", "_calibration_session"):
        if key in module.__dict__:
            candidate.__dict__[key] = module.__dict__[key]
    return candidate.__dict__
