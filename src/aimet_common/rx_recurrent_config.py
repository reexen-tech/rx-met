"""Read the sparse public recurrent declarations before applying either operator."""

from __future__ import annotations

import copy
import json
import math

from .rx_config import _COMMENTS, _enum, _flag, _object, _path, _unique, read_document

_PARAMS = {"weight_ih", "weight_hh", "bias_ih", "bias_hh"}
_SHARED = _PARAMS | {"input", "output", "weight_ih_linear", "weight_hh_linear"}
_POINTS = {
    "GRU": _SHARED
    | {
        f"{gate}_gate_{side}"
        for gate in ("reset", "update", "new")
        for side in ("input", "output")
    }
    | {"mul_reset_hidden", "mul_old_contribution", "mul_new_contribution"},
    "LSTM": _SHARED
    | {
        f"{gate}_gate_{side}"
        for gate in ("input", "forget", "cell", "output")
        for side in ("input", "output")
    }
    | {"cell_state", "cell_tanh_output"},
}
_GRU_ALIASES = {
    "W": "weight_ih",
    "R": "weight_hh",
    "bw": "bias_ih",
    "br": "bias_hh",
    "x": "input",
    "h": "output",
}
_QUANTIZATION_FIELDS = {"use_quantization", "scale_mode", "po2_method", "po2_tolerance"}


def merge_native(base, override, *, conflict=None, prefix=""):
    """Merge only supplied leaves, optionally rejecting inconsistent type declarations."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        path = f"{prefix}.{key}"
        if isinstance(value, dict):
            result[key] = merge_native(
                result.get(key, {}), value, conflict=conflict, prefix=path
            )
        elif conflict and key in result and result[key] != value:
            first, second = conflict
            raise ValueError(
                f"Conflicting native settings: {first}{path}={result[key]!r}, "
                f"{second}{path}={value!r}; put type settings in JSON1 or use a named exception"
            )
        else:
            result[key] = value
    return result


def _native_points(kind, data, path, diag):
    out = {}
    for key, attrs in _object(data, path).items():
        if key in _COMMENTS:
            continue
        name = _GRU_ALIASES.get(key, key) if kind == "GRU" else key
        loc = _path(path, key)
        if name not in _POINTS[kind]:
            diag.warn(loc, f"unknown {kind} quantization point; inherited")
            continue
        allowed = {"bitwidth", "is_symmetric", "is_unsigned"}
        gran = "quantization_granularity" if kind == "GRU" else "granularity"
        if name in _PARAMS:
            allowed = (allowed if kind == "GRU" else {"bitwidth"}) | {gran}
        diag.keys(attrs, allowed, loc)
        item = {}
        for attr, v in attrs.items():
            if attr not in allowed:
                continue
            at = _path(loc, attr)
            if attr == "bitwidth":
                if (
                    type(v) is not int
                    or not 1 <= v <= 32
                    or kind == "LSTM"
                    and name in _PARAMS
                    and v < 2
                ):
                    raise ValueError(f"{at}: unsupported native bitwidth {v!r}")
            elif attr == gran:
                choices = {"per_tensor", "per_gate", "per_channel"}
                if kind == "GRU":
                    choices = {x.upper() for x in choices}
                if not isinstance(v, str):
                    raise ValueError(f"{at}: expected granularity string")
                v = _enum(v, choices, at, diag)
            else:
                v = _flag(v, at, diag, json1=False)
                if name in _PARAMS and attr == "is_symmetric" and v is False:
                    raise ValueError(
                        f"{at}: GRU weight and bias calibration requires symmetry"
                    )
            if v is not None:
                item[attr] = v
        if item:
            out[name] = merge_native(out.get(name, {}), item, conflict=(loc, loc))
    return out


def _quantization_settings(raw, path, diag):
    diag.keys(raw, _QUANTIZATION_FIELDS, path)
    settings = {}
    for key, value in raw.items():
        if key not in _QUANTIZATION_FIELDS:
            continue
        at = _path(path, key)
        if key == "use_quantization":
            value = _flag(value, at, diag, json1=False)
        elif key in ("scale_mode", "po2_method"):
            if not isinstance(value, str):
                raise ValueError(f"{at}: expected a string")
            value = _enum(
                value,
                {"cover_range", "round"} if key == "po2_method" else {"affine", "pot2"},
                at,
                diag,
            )
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{at}: invalid Po2 tolerance")
        if value is not None:
            settings[key] = value
    return settings


def _legacy_gru_settings(raw, path, diag):
    if "default_config" not in raw:
        return {}
    loc = path + ".default_config"
    diag.warn(loc, "deprecated field. Use quantization_config")
    config = raw["default_config"]
    aliases = {"disable_quantization", "use_po2_scale", "use_pot2_scale"}
    policy = {"po2_method", "po2_tolerance"}
    diag.keys(config, aliases | policy, loc)
    settings = _quantization_settings(
        {key: config[key] for key in policy if key in config}, loc, diag
    )
    if "disable_quantization" in config:
        disabled = _flag(config["disable_quantization"], loc + ".disable_quantization", diag, json1=False)
        if disabled is not None:
            settings["use_quantization"] = not disabled
    scale_path = None
    for alias in ("use_po2_scale", "use_pot2_scale"):
        if alias not in config:
            continue
        at = loc + "." + alias
        use_po2 = _flag(config[alias], at, diag, json1=False)
        if use_po2 is None:
            continue
        scale_mode = "pot2" if use_po2 else "affine"
        if scale_path is not None and settings["scale_mode"] != scale_mode:
            raise ValueError(f"Conflicting native settings: {scale_path} and {at}")
        settings["scale_mode"] = scale_mode
        scale_path = at
    return settings


def _legacy_lstm_settings(raw, path, diag):
    settings, points = {}, {}
    expanded = None
    if "use_quantization" in raw:
        loc = path + ".use_quantization"
        diag.warn(loc, "deprecated field location. Move to quantization_config.use_quantization")
        enabled = _flag(raw["use_quantization"], loc, diag, json1=False)
        if enabled is not None:
            settings["use_quantization"] = enabled
    if "quant_config" not in raw:
        return settings, points, expanded
    loc = path + ".quant_config"
    diag.warn(loc, "deprecated field. Use quantization_config and operator_config")
    config = raw["quant_config"]
    if isinstance(config, str):
        if config.lstrip().startswith("{"):
            try:
                config = json.loads(config, object_pairs_hook=_unique)
            except ValueError as exc:
                raise ValueError(f"{loc}: {exc}") from exc
        else:
            config, ref = read_document(config, loc)
            loc += f" ({ref})"
        expanded = config
    if config is None:
        return settings, points, expanded
    policy = _QUANTIZATION_FIELDS - {"use_quantization"}
    diag.keys(config, policy | {"schema_version", "operators"}, loc)
    if "schema_version" in config:
        version = config["schema_version"]
        if type(version) is not int or version != 1:
            raise ValueError(f"{loc}.schema_version: expected LSTM schema version 1")
    settings.update(_quantization_settings(
        {key: config[key] for key in policy if key in config}, loc, diag
    ))
    points = _native_points("LSTM", config.get("operators", {}), loc + ".operators", diag)
    return settings, points, expanded


def _section(kind, raw, path, diag):
    legacy = {"default_config"} if kind == "GRU" else {"use_quantization", "quant_config"}
    diag.keys(raw, {"quantization_config", "operator_config"} | legacy, path)
    settings = _quantization_settings(raw.get("quantization_config", {}), path + ".quantization_config", diag)
    points = _native_points(kind, raw.get("operator_config", {}), path + ".operator_config", diag)
    if kind == "GRU":
        old_settings = _legacy_gru_settings(raw, path, diag)
        settings = merge_native(
            old_settings, settings, conflict=(path + ".default_config", path + ".quantization_config")
        )
        expanded = None
    else:
        old_settings, old_points, expanded = _legacy_lstm_settings(raw, path, diag)
        for key, value in old_settings.items():
            loc = path if key == "use_quantization" else path + ".quant_config"
            settings = merge_native(
                {key: value}, settings, conflict=(loc, path + ".quantization_config")
            )
        points = merge_native(
            old_points, points, conflict=(path + ".quant_config.operators", path + ".operator_config")
        )
    section = {}
    if settings:
        section["quantization_config"] = settings
    if points:
        section["operator_config"] = points
    return section, expanded


class RecurrentRules:
    def __init__(self, rules):
        self.rules = rules
        self.types = {}
        self.source_sections = ({}, {})
        self.named_lstm = {}
        self.seen = set()
        for kind in _POINTS:
            key = kind + "_config"
            sources = (rules.base_path + "." + key, rules.node_path + "." + key)
            sections = [
                _section(kind, doc.get(key, {}), path, rules.diagnostics)[0]
                for doc, path in zip((rules.base, rules.nodes), sources)
            ]
            self.types[kind] = merge_native(*sections, conflict=sources)
            for index, section in enumerate(sections):
                self.source_sections[index][key] = section

    def for_node(self, kind, name):
        self.seen.add(kind)
        rules = self.rules

        def parse(key, raw):
            section, expanded = _section(
                kind,
                raw,
                _path(rules.node_path + ".layer_name_config", key),
                rules.diagnostics,
            )
            if expanded is not None:
                self.named_lstm[key] = expanded
            return section

        _, override = rules.match(name, (), parse)
        return merge_native(self.types[kind], override)

    def prepare_node(self, kind, name, module):
        if not getattr(module, "supports_quantization_config", False):
            raise RuntimeError(f"{name}: install the matching {kind} operator package for quantization_config")
        return module.prepare_rx_config(self.for_node(kind, name), name)

    def finish(self):
        for kind, section in self.types.items():
            if section and kind not in self.seen:
                self.rules.diagnostics.warn(
                    ", ".join(_path(path, kind + "_config") for path, source in
                              zip((self.rules.base_path, self.rules.node_path), self.source_sections)
                              if source[kind + "_config"]),
                    "matched 0 native nodes; no instance to configure"
                )

    def snapshot(self):
        """Expand native references so reload does not depend on the old working directory."""
        base, nodes = copy.deepcopy(self.rules.base), copy.deepcopy(self.rules.nodes)
        for document, sections in zip((base, nodes), self.source_sections):
            for key, section in sections.items():
                if key in document:
                    document[key] = copy.deepcopy(section)
        for name, section in self.named_lstm.items():
            nodes["layer_name_config"][name]["quant_config"] = copy.deepcopy(section)
        return {"base": base, "nodes": nodes}
