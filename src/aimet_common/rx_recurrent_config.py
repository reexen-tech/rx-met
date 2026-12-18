"""Read the sparse public recurrent declarations before applying either operator."""

from __future__ import annotations

import copy
import math

from .rx_config import (
    Diagnostics, WORKFLOW_DEFAULTS, _is_comment, _enum, _flag, _object, _parse_base, _parse_json,
    _parse_workflow_options, _path, _unknown, _workflow_value,
    read_document,
)

_PARAMS = {"weight_ih", "weight_hh", "bias"}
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
    "x": "input",
    "h": "output",
}
_QUANTIZATION_FIELDS = {"use_quantization", "scale_mode", "po2_method", "po2_tolerance"}
_DATA_POINT_FIELDS = {"bitwidth", "is_symmetric", "signed", "is_unsigned"}
_LINEAR = _PARAMS | {"weight_ih_linear", "weight_hh_linear"}
# Only real operator boundaries have a matching op_type. The layer I/O and
# LSTM accumulator are not the output of one of these internal operations.
_POINT_PORTS = {
    "weight_ih_linear": ("Gemm", "output"),
    "weight_hh_linear": ("Gemm", "output"),
    "cell_tanh_output": ("Tanh", "output"),
    **{f"{gate}_gate_{side}": ("Sigmoid", side)
       for gate in ("reset", "update", "input", "forget", "output") for side in ("input", "output")},
    **{f"{gate}_gate_{side}": ("Tanh", side)
       for gate in ("new", "cell") for side in ("input", "output")},
    **{point: ("Mul", "output") for point in _POINTS["GRU"] if point.startswith("mul_")},
}
_GRANULARITIES = {
    "granularity": {"per_tensor", "per_gate", "per_channel"},
    "quantization_granularity": {"PER_TENSOR", "PER_GATE", "PER_CHANNEL"},
}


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
                f"原生配置冲突（Conflicting native settings）{first}{path}={result[key]!r}，"
                f"{second}{path}={value!r}。请统一 JSON1 类型配置，或在 JSON2 使用命名节点例外。"
            )
        else:
            result[key] = value
    return result


def _point_spec(kind, key, path):
    if key in {"bias_ih", "bias_hh", "bw", "br"}:
        raise ValueError(f"{path}.{key} 已移除，请统一使用 operator_config.bias。")
    name = _GRU_ALIASES.get(key, key) if kind == "GRU" else key
    if name not in _POINTS[kind]:
        return name, set()
    if name not in _LINEAR and not name.startswith("mul_"):
        return name, _DATA_POINT_FIELDS | {"is_quantized"}
    if name not in _PARAMS:
        return name, _DATA_POINT_FIELDS
    if kind == "GRU":
        return name, _DATA_POINT_FIELDS | {"granularity", "quantization_granularity"}
    return name, {"bitwidth", "granularity"}


def _point_value(attr, value, path):
    if attr == "bitwidth":
        if type(value) is not int or not 1 <= value <= 32:
            raise ValueError(f"{path} 原生量化位宽请填写 1 到 32 的整数，实际为 {value!r}。")
        return value
    if attr in _GRANULARITIES:
        return _enum(value, _GRANULARITIES[attr], path)
    return _flag(value, path, json1=False)


def _normalize_sign(attrs, path):
    """Translate the public signed field at the native operator boundary."""
    if "signed" not in attrs:
        return attrs
    attrs = dict(attrs)
    signed = attrs.pop("signed")
    if signed is not None:
        unsigned = not _flag(signed, path + ".signed", json1=False)
        legacy = attrs.get("is_unsigned")
        if legacy is not None and _flag(legacy, path + ".is_unsigned", json1=False) != unsigned:
            raise ValueError(f"{path}.signed 与 {path}.is_unsigned 冲突，请保留 signed，"
                             "有符号填 true，无符号填 false。")
        attrs["is_unsigned"] = unsigned
    return attrs


def _validate_named_points(data, path, diag):
    for key, attrs in _object(data, path).items():
        allowed = _point_spec("GRU", key, path)[1] | _point_spec("LSTM", key, path)[1]
        if _is_comment(key, attrs):
            continue
        if not allowed:
            _unknown(path, key, _POINTS["GRU"] | _POINTS["LSTM"] | set(_GRU_ALIASES), "原生量化点")
        loc = _path(path, key)
        diag.keys(attrs, allowed, loc)
        for attr, value in _normalize_sign(_object(attrs, loc), loc).items():
            if attr in allowed and value is not None:
                _point_value(attr, value, _path(loc, attr))


def _native_points(kind, data, path, diag):
    out = {}
    for key, attrs in _object(data, path).items():
        if _is_comment(key, attrs):
            continue
        name, allowed = _point_spec(kind, key, path)
        loc = _path(path, key)
        if isinstance(attrs, dict) and "is_quantized" in attrs and "is_quantized" not in allowed:
            raise ValueError(f"{loc}.is_quantized: only activation boundaries support point switches")
        if not allowed:
            _unknown(path, key, _POINTS[kind] | (set(_GRU_ALIASES) if kind == "GRU" else set()),
                     f"{kind} 量化点")
        diag.keys(attrs, allowed, loc)
        attrs = _normalize_sign(attrs, loc)
        item = {}
        for attr, v in attrs.items():
            if attr not in allowed or v is None:
                continue
            at = _path(loc, attr)
            v = _point_value(attr, v, at)
            if attr == "bitwidth" and kind == "LSTM" and name in _PARAMS and v < 2:
                raise ValueError(f"{at} LSTM 参数位宽请填写 2 到 32 的整数，实际为 {v!r}。")
            if name in _PARAMS and attr == "is_symmetric" and v is False:
                raise ValueError(f"{at} GRU 权重和 bias 仅支持对称校准，请设为 true。")
            if kind == "GRU" and attr == "granularity":
                attr, v = "quantization_granularity", v.upper()
            if attr in item and item[attr] != v:
                raise ValueError(f"{loc} 的 granularity 与 quantization_granularity 冲突，"
                                 "请只保留 granularity 并使用小写取值。")
            item[attr] = v
        if item:
            out[name] = merge_native(out.get(name, {}), item, conflict=(loc, loc))
    return out


def _quantization_settings(raw, path, diag):
    diag.keys(raw, _QUANTIZATION_FIELDS | {"is_quantized", "power_of_2"}, path)
    settings = {}
    for key, value in raw.items():
        if key not in _QUANTIZATION_FIELDS:
            continue
        at = _path(path, key)
        if key == "use_quantization":
            value = _flag(value, at, json1=False)
        elif key in ("scale_mode", "po2_method"):
            value = _enum(
                value,
                {"cover_range", "round"} if key == "po2_method" else {"affine", "pot2"},
                at,
            )
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{at} Po2 容差须为非负有限数，实际为 {value!r}。")
        settings[key] = value

    if raw.get("is_quantized") is not None:
        enabled = _flag(raw["is_quantized"], path + ".is_quantized", json1=False)
        if "use_quantization" in settings and settings["use_quantization"] != enabled:
            raise ValueError(f"{path}.is_quantized 与 {path}.use_quantization 冲突，请只保留 is_quantized。")
        settings["use_quantization"] = enabled

    # Keep the operator ABI and saved native settings in their original format.
    policy = raw.get("power_of_2")
    if policy is not None:
        location = path + ".power_of_2"
        diag.keys(policy, set(WORKFLOW_DEFAULTS["power_of_2"]), location)
        for key, target in (("enabled", "scale_mode"), ("method", "po2_method"), ("tolerance", "po2_tolerance")):
            if policy.get(key) is None:
                continue
            source = f"{location}.{key}"
            value = _workflow_value("power_of_2", key, policy[key], source)
            if key == "enabled":
                value = "pot2" if value else "affine"
            if target in settings and settings[target] != value:
                raise ValueError(f"{source} 与 {path}.{target} 冲突，请删除旧字段或统一取值。")
            settings[target] = value
    return settings


def _legacy_gru_settings(raw, path, diag):
    if "default_config" not in raw:
        return {}
    loc = path + ".default_config"
    diag.warn(loc, "旧字段（deprecated），请改用 quantization_config。")
    config = raw["default_config"]
    aliases = {"disable_quantization", "use_po2_scale", "use_pot2_scale"}
    policy = {"po2_method", "po2_tolerance"}
    diag.keys(config, aliases | policy, loc)
    settings = _quantization_settings(
        {key: config[key] for key in policy if key in config}, loc, diag
    )
    if "disable_quantization" in config:
        settings["use_quantization"] = not _flag(
            config["disable_quantization"], loc + ".disable_quantization", json1=False
        )
    scale_path = None
    for alias in ("use_po2_scale", "use_pot2_scale"):
        if alias not in config:
            continue
        at = loc + "." + alias
        use_po2 = _flag(config[alias], at, json1=False)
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
        diag.warn(loc, "旧字段（deprecated），请改用 quantization_config.is_quantized。")
        settings["use_quantization"] = _flag(raw["use_quantization"], loc, json1=False)
    if "quant_config" not in raw:
        return settings, points, expanded
    loc = path + ".quant_config"
    diag.warn(loc, "旧字段（deprecated），请改用 quantization_config 和 operator_config。")
    config = raw["quant_config"]
    if isinstance(config, str):
        if config.lstrip().startswith("{"):
            try:
                config = _parse_json(config)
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


def _section(kind, raw, path, diag, *, settings=None):
    legacy = {"default_config"} if kind == "GRU" else {"use_quantization", "quant_config"}
    diag.keys(raw, {"quantization_config", "operator_config"} | legacy, path)
    if settings is None:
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


def _inherited_section(kind, defaults, power, op_types, *, standalone=False, used_types=None, sources=None):
    """Build the lower-priority layer independently of which keys the user wrote."""
    settings = {}
    if "enabled" in power:
        # QuantSim applies the global switch after affine calibration. A direct
        # operator load has no subsequent whole-model conversion step.
        settings["scale_mode"] = "pot2" if standalone and power["enabled"] else "affine"
    for field in ("method", "tolerance"):
        if field in power:
            settings["po2_" + field] = power[field]

    points = {}
    for name in sorted(_POINTS[kind]):
        role = None
        if name in _PARAMS:
            role = name.split("_")[0]
            op = "Gemm"
            source = defaults["params"].get(role, {})
            override = op_types.get(op, {}).get("params", {}).get(role, {})
            keys = {"bitwidth": "bitwidth", "granularity": "per_channel_quantization"}
            if kind == "GRU":
                keys.update(is_unsigned="signed", is_symmetric="is_symmetric")
        else:
            # Cell state inherits the output format, not the hidden output grid or its op_type override.
            op, side = (None, "output") if name == "cell_state" else _POINT_PORTS.get(name, (kind, name))
            source = defaults["activations"]
            override = op_types.get(op, {})
            keys = {"bitwidth": f"{side}_bitwidth", "is_symmetric": f"{side}_symmetric",
                    "is_unsigned": f"{side}_signed"}
            if name == "input":
                keys["is_quantized"] = "is_input_quantized"

        point = {}
        for key, field in keys.items():
            value = override.get(field)
            if isinstance(value, list):
                value = value[0] if value else None
            if value is None:
                value = source.get(field)
                origin = f"defaults.params.{role}" if role else "defaults.activations"
            else:
                origin = f"op_type.{op}" + (f".params.{role}" if role else "")
                if used_types is not None:
                    used_types.add((op, role))
            if value is None:
                continue
            if sources is not None:
                public = "signed" if key == "is_unsigned" else key
                sources.setdefault(name, {})[public] = f"{origin}.{field}"
            if key == "is_unsigned":
                value = not value
            elif key == "granularity":
                value = "per_channel" if value else "per_tensor"
                if kind == "GRU":
                    key, value = "quantization_granularity", value.upper()
            point[key] = value
        if point:
            points[name] = point
    section = {}
    if settings:
        section["quantization_config"] = settings
    if points:
        section["operator_config"] = points
    return section


def _validate_inherited_params(kind, section, path):
    if kind == "GRU":
        for name, point in section.get("operator_config", {}).items():
            if name in _PARAMS and point.get("is_symmetric") is False:
                role = name.split("_")[0]
                raise ValueError(
                    f"{path} 的 GRU 参数 {name} 只支持对称校准，请将 defaults.params.{role}.is_symmetric "
                    f"或 op_type.Gemm.params.{role}.is_symmetric 设为 true，也可在该量化点显式覆盖。"
                )
    return section


def _aligned_section(section, kind, width):
    if width is None:
        return section
    result = copy.deepcopy(section)
    points = result.setdefault("operator_config", {})
    points["bias"] = (dict(bitwidth=width, quantization_granularity="PER_CHANNEL",
                           is_unsigned=False, is_symmetric=True) if kind == "GRU"
                      else dict(bitwidth=width, granularity="per_channel"))
    return result


def _alignment_width(options):
    from .rx_config import WORKFLOW_DEFAULTS

    policy = {**WORKFLOW_DEFAULTS["bias_alignment"], **options}
    return policy["bitwidth"] if policy["enabled"] else None


def standalone_native_section(document, kind, path, *, with_alignment=False):
    """Use the same validated defaults for direct operator loading as for QuantSim."""
    diagnostics = Diagnostics()
    defaults, types, _ = _parse_base(document, path, diagnostics)
    _, power, bias = _parse_workflow_options(document, path, diagnostics)
    inherited = _inherited_section(kind, defaults, power, types, standalone=True)
    key = kind + "_config"
    explicit, _ = _section(kind, document.get(key, {}), f"{path}.{key}", diagnostics)
    # Direct operators start in float mode. Loading an integer RX recipe opts into
    # quantization, as integer QuantSim already does for both frontends.
    if document.get("defaults"):
        inherited.setdefault("quantization_config", {})["use_quantization"] = True
    section = _validate_inherited_params(kind, merge_native(inherited, explicit), path)
    if not with_alignment:
        return section
    width = _alignment_width(bias) if "defaults" in document or bias else None
    return _aligned_section(section, kind, width), width


def apply_bias_policy(module, policy):
    """Resolve compute_encodings overrides before starting a new observation pass."""
    from .rx_native_grids import locked

    if not module.bias or not module.use_quantization or locked(module):
        return
    width = _alignment_width(policy)
    if width == getattr(module, "_rx_bias_width", None):
        return
    kind, section = module._rx_calibration_recipe
    module.reset_calibration()
    _, apply = module.prepare_rx_config(_aligned_section(section, kind, width), module._module_name)
    apply()
    module._rx_bias_width = width


def extract_point_switches(section):
    """Remove switches from a resolved recipe before native format parsing."""
    points = section.get("operator_config", {})
    requested_input = points.get("input", {}).pop("is_quantized", None)
    disabled = frozenset(name for name, attrs in points.items()
                         if attrs.pop("is_quantized", True) is False)
    return requested_input, disabled


class RecurrentRules:
    def __init__(self, rules):
        self.rules = rules
        self.types = {}
        self.used_types = {kind: set() for kind in _POINTS}
        self.type_sources = {kind: {} for kind in _POINTS}
        self.node_sources = {}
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
            explicit = merge_native(*sections, conflict=sources)
            inherited = _inherited_section(
                kind, rules.defaults, rules.power_of_2, rules.op_types, used_types=self.used_types[kind],
                sources=self.type_sources[kind],
            )
            self.types[kind] = merge_native(inherited, explicit)
            for index, section in enumerate(sections):
                self.source_sections[index][key] = section
                self._record_sources(self.type_sources[kind], section, f"JSON{index + 1}.{key}")
        named_path = rules.node_path + ".layer_name_config"
        self.named_settings = {}
        for name, raw in rules.names.items():
            loc = _path(named_path, name)
            if "quantization_config" in raw:
                self.named_settings[name] = _quantization_settings(
                    raw["quantization_config"], loc + ".quantization_config", rules.diagnostics
                )
            switch = rules._ordinary[name].get("is_quantized")
            if switch is not None:
                settings = self.named_settings.setdefault(name, {})
                if settings.get("use_quantization", switch) != switch:
                    raise ValueError(f"{loc}.is_quantized 与 {loc}.quantization_config 的整层开关冲突，"
                                     "请只保留节点的 is_quantized。")
                settings["use_quantization"] = switch
            if "operator_config" in raw:
                _validate_named_points(raw["operator_config"], loc + ".operator_config", rules.diagnostics)

    @staticmethod
    def _record_sources(sources, section, prefix):
        # Use canonical public field names even when reading a legacy recipe.
        for point, attrs in section.get("operator_config", {}).items():
            for field in attrs:
                public = {"is_unsigned": "signed", "quantization_granularity": "granularity"}.get(field, field)
                sources.setdefault(point, {})[public] = f"{prefix}.operator_config.{point}.{public}"

    def for_node(self, kind, name):
        self.seen.add(kind)
        rules = self.rules
        for op, role in self.used_types[kind]:
            rules._types_seen.add(op)
            if role is not None:
                rules._type_roles_seen.add((op, role))

        def parse(key, raw):
            section, expanded = _section(
                kind,
                {k: v for k, v in raw.items() if k not in ("is_quantized", "disable_quantization")},
                _path(rules.node_path + ".layer_name_config", key),
                rules.diagnostics,
                settings=self.named_settings.get(key),
            )
            if expanded is not None:
                self.named_lstm[key] = expanded
            return section

        match, override = rules.match(name, (), parse)
        sources = self.type_sources[kind]
        if match is not None:
            sources = copy.deepcopy(sources)
            self._record_sources(sources, override, _path("JSON2.layer_name_config", match))
        self.node_sources[name] = sources
        return _validate_inherited_params(kind, merge_native(self.types[kind], override),
                                          f"{rules.base_path}（节点 {name}）")

    def prepare_node(self, kind, name, module):
        if not getattr(module, "supports_quantization_config", False):
            raise RuntimeError(f"{name}: install the matching {kind} operator package for quantization_config")
        section = self.for_node(kind, name)
        # Linear_ih is the sole consumer of x. Keep its grid and adjacency
        # even when ordinary activation inputs are disabled by the recipe.
        requested_input, disabled = extract_point_switches(section)
        width = _alignment_width(self.rules.bias_alignment) if module.bias else None
        enabled, apply = module.prepare_rx_config(_aligned_section(section, kind, width), name)
        if disabled != getattr(module, "_rx_disabled_points", frozenset()) and (
                module.is_calibrated() or getattr(module, "_quant_params_locked", False)):
            raise RuntimeError(f"{name}: reset calibration before changing recurrent point switches")

        def configure():
            apply()
            module._rx_disabled_points = disabled
            module._rx_requested_input = requested_input
            module._rx_calibration_recipe = kind, section
            module._rx_bias_width = width

        return enabled, configure

    def finish(self):
        for kind, section in self.types.items():
            if kind not in self.seen and any(source[kind + "_config"] for source in self.source_sections):
                self.rules.diagnostics.warn(
                    ", ".join(_path(path, kind + "_config") for path, source in
                              zip((self.rules.base_path, self.rules.node_path), self.source_sections)
                              if source[kind + "_config"]),
                    f"当前模型中没有可配置的 {kind} 节点，已忽略此规则。"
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
