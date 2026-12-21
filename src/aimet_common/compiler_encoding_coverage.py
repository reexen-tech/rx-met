"""Check compiler encoding coverage against the exporter-declared records."""

import json


_COVERAGE_PROPERTY = "rx_met.encoding_coverage"
SIMULATION_METADATA_PROPERTY = "rx_met.simulation"


def _records(encodings):
    paths = {("param_encodings", name) for name in encodings["param_encodings"]}
    paths.update(
        ("activation_encodings", name, side, port)
        for name, entry in encodings["activation_encodings"].items()
        for side in ("input", "output")
        for port in entry.get(side, {})
    )
    return paths


def _read_metadata(model, key):
    values = [entry.value for entry in model.metadata_props if entry.key == key]
    if len(values) > 1:
        raise ValueError(f"Duplicate ONNX metadata {key}")
    if not values:
        return None
    metadata = json.loads(values[0])
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid ONNX metadata {key}")
    return metadata


def read_simulation_metadata(model):
    metadata = _read_metadata(model, SIMULATION_METADATA_PROPERTY)
    if metadata is None:
        return None
    if (metadata.get("version") != 1
            or not isinstance(metadata.get("bindings"), dict)
            or not isinstance(metadata.get("disabled_quantizers"), list)):
        raise ValueError("Invalid ONNX simulation metadata")
    return metadata


def float_recurrent_consumers(model):
    coverage = _read_metadata(model, _COVERAGE_PROPERTY) or {}
    return {tuple(port) for port in coverage.get("float_recurrent_consumers", ())}


def attach_compiler_encoding_coverage(model, expected, *, inherited_ports=(), float_consumers=()):
    """Record the expected locations, keeping the calibrated values in JSON."""
    entry = next((entry for entry in model.metadata_props if entry.key == _COVERAGE_PROPERTY), None)
    if entry is None:
        entry = model.metadata_props.add(key=_COVERAGE_PROPERTY)
    coverage = {"version": 1, "records": sorted(_records(expected))}
    if float_consumers:
        coverage["float_recurrent_consumers"] = sorted(float_consumers)
    if inherited_ports:
        coverage["inherited"] = [("activation_encodings", *port) for port in sorted(inherited_ports)]
    entry.value = json.dumps(coverage, separators=(",", ":"))


def _reference(path):
    if (not isinstance(path, list) or not all(isinstance(part, str) for part in path)
            or not (len(path) == 2 and path[0] == "param_encodings"
                    or len(path) == 4 and path[0] == "activation_encodings"
                    and path[2] in ("input", "output"))):
        raise ValueError(f"Invalid compiler encoding reference {path!r}")
    return tuple(path)


def _check_records(expected, encodings, *, inherited=frozenset(), allow_extra=False):
    actual = _records(encodings)
    if missing := expected - actual - inherited:
        raise ValueError(f"{'.'.join(min(missing))}: missing compiler quantization grid for enabled quantizer")
    if not allow_extra and (extra := actual - expected):
        raise ValueError(f"{'.'.join(min(extra))}: unexpected compiler quantization grid")


def validate_live_encoding_coverage(expected, encodings):
    """Use the independently collected QuantSim records for a live export."""
    _check_records(_records(expected), encodings)


def _read_records(paths):
    if not isinstance(paths, list):
        raise ValueError("Invalid ONNX compiler encoding coverage")
    records = {_reference(path) for path in paths}
    if len(records) != len(paths):
        raise ValueError("Duplicate record in ONNX compiler encoding coverage")
    return records


def validate_declared_encoding_coverage(model, encodings):
    """Check persisted coverage, returning False for graphs without provenance."""
    coverage = _read_metadata(model, _COVERAGE_PROPERTY)
    if coverage is not None:
        if coverage.get("version") != 1:
            raise ValueError("Invalid ONNX compiler encoding coverage")
        records = _read_records(coverage.get("records"))
        inherited = _read_records(coverage.get("inherited", []))
        if not inherited <= records or any(path[0] != "activation_encodings" for path in inherited):
            raise ValueError("Invalid inherited ONNX compiler encoding coverage")
        _check_records(records, encodings, inherited=inherited)
        return True

    simulation = read_simulation_metadata(model)
    if simulation is None:
        return False
    # Earlier PTQ graphs recorded independent bindings, while inherited records
    # could be present in the JSON without a binding of their own.
    records = set()
    for binding in simulation["bindings"].values():
        if not isinstance(binding, dict) or ("record" in binding) == ("encoding" in binding):
            raise ValueError("Invalid ONNX simulation grid binding")
        if "record" in binding:
            records.add(_reference(binding["record"]))
    _check_records(records, encodings, allow_extra=True)
    return True
