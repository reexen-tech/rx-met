"""Public rx-met quantizer rules shared by the Torch and ONNX frontends."""

from __future__ import annotations

import copy
import difflib
import fnmatch
import json
import logging
import math
import sys
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

_LOG = logging.getLogger("rx_met.config")
_COMMENTS = {"comment", "description", "examples"}
_DTYPES = {"float32", "float16", "bfloat16"}
_PORT = {
    "is_input_quantized",
    "is_output_quantized",
    "input_bitwidth",
    "output_bitwidth",
    "input_signed",
    "output_signed",
    "input_symmetric",
    "output_symmetric",
    "input_per_channel_quantization",
    "output_per_channel_quantization",
    "input_channel_axis",
    "output_channel_axis",
}
_INPUT_VECTOR = ("input_bitwidth", "input_signed",
                 "input_per_channel_quantization", "input_channel_axis")
_FLOAT_PORT = {"unquantized_input_dtype", "unquantized_output_dtype"}
_PARAM = {
    "is_quantized",
    "bitwidth",
    "signed",
    "is_symmetric",
    "per_channel_quantization",
}
_NODE = (
    _PORT
    | {"params", "is_quantized", "disable_quantization", "per_channel_quantization"}
    | {
        f"{role}_{field}"
        for role in ("weight", "bias", "param")
        for field in ("signed", "bitwidth", "symmetric")
    }
)
_NATIVE = {"GRU_config", "LSTM_config"}
_WORKFLOW_SECTIONS = {"calibration", "power_of_2", "bias_alignment"}
_REMOVED = {
    "ops": "defaults.activations",
    "input_bitwidths": "input_bitwidth",
    "input_signeds": "input_signed",
    "is_symmetric": "input_symmetric and output_symmetric",
    "unsigned_symmetric": "input_signed, output_signed and each parameter's signed",
    "default_bitwidth": "JSON1 defaults.activations and defaults.params",
    "layer_type_config": "JSON1 op_type",
    "default_config": "JSON1 defaults",
    "hw_version": "当前支持的算子规则",
    "strict_symmetric": "普通有符号对称量化",
}


def _is_comment(key, value):
    # Preserve real parameters and nodes named "common".
    return key in _COMMENTS or (key == "common" and isinstance(value, str))


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_json_number(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite JSON number: {text}")
    return value


def _parse_json(text):
    return json.loads(text, object_pairs_hook=_unique, parse_float=_finite_json_number,
                      parse_constant=_finite_json_number)


def resolve_config_alias(value, legacy_value, name: str, legacy_name: str):
    """Resolve one preferred configuration argument and its deprecated spelling."""
    if legacy_value is None:
        return value
    if value is not None:
        raise TypeError(f"请只传一个配置参数（Specify only one of {name} and {legacy_name}）")
    warnings.warn(f"{legacy_name} 已弃用（deprecated），请使用 {name}。",
                  DeprecationWarning, stacklevel=4)
    return legacy_value


def resolve_json1_path(config_file: str | PathLike[str] | None, *, argument_name="config_file") -> Path | None:
    """Resolve the public JSON1 argument before reading any rules."""
    if config_file is None:
        return None
    if not isinstance(config_file, (str, PathLike)):
        raise TypeError(f"{argument_name} 请填写 JSON1 文件路径。")
    path = Path(config_file)
    if not path.is_file():
        raise FileNotFoundError(
            f"{argument_name} 指定的 JSON1 文件不存在：{path.resolve()}。请修正路径。"
        )
    return path.resolve()


def require_base_config(base_config_file, config_file=None) -> Path:
    """New RX quantization runs require an explicit JSON1 file, including via the legacy alias."""
    value = resolve_config_alias(base_config_file, config_file, "base_config_file", "config_file")
    path = resolve_json1_path(value, argument_name="base_config_file")
    if path is None:
        raise TypeError("请显式传入 base_config_file，指定基础量化配置 JSON1 的文件路径。")
    return path


def read_document(source, label):
    """Read a path or mapping without losing duplicate keys or changing the source."""
    if source is None or source == "":
        return {}, label
    if isinstance(source, dict):
        return copy.deepcopy(source), label
    path = Path(source).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} 文件不存在：{path}。请检查配置路径。")
    try:
        doc = _parse_json(path.read_text(encoding="utf-8"))
    except (UnicodeError, ValueError) as error:
        raise ValueError(f"{label} 文件 {path} 无法解析，请检查 JSON 语法、重复键和数值。{error}") from error
    return _object(doc, str(path)), str(path)


def _object(value, path):
    if not isinstance(value, dict):
        raise ValueError(f"{path} 请填写 JSON 对象（expected an object）")
    return value


def _path(path, key):
    if isinstance(key, str) and key.isidentifier():
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def _unknown(path, key, choices, kind="字段"):
    choices = sorted(choices)
    matches = difflib.get_close_matches(key, choices, n=1, cutoff=0.6)
    hint = f"是否要填写 {matches[0]}？" if matches else "请核对名称、大小写及配置层级。"
    raise ValueError(f"{_path(path, key)} 未知{kind} {key!r}。{hint}请修正或删除该项。")


def _check_operator(name, path, extra_types):
    import onnx

    if name in extra_types or onnx.defs.has(name):
        return
    # Public configs can be reused between ONNX and Torch, including registered
    # Torch modules without an ONNX mapping.
    try:
        from aimet_torch.rx_rules import registered_operator_types
    except ModuleNotFoundError as error:
        if error.name not in ("torch", "aimet_torch"):
            raise
        torch_types = set()
    else:
        torch_types = registered_operator_types()
    if name not in torch_types:
        known = {s.name for s in onnx.defs.get_all_schemas()} | torch_types | extra_types
        _unknown(path, name, known, "算子类型")


class Diagnostics:
    def __init__(self):
        self.messages = []
        self._seen = set()
        self._logged_count = 0

    def warn(self, path, reason):
        item = (path, reason)
        if item not in self._seen:
            self._seen.add(item)
            self.messages.append({"path": path, "reason": reason})
            from .run_context import active_run, console_passthrough

            with console_passthrough():
                _LOG.warning("%s: %s", path, reason)

            run = active_run()
            if run is not None:
                self.flush(run)

    def flush(self, run):
        """Include diagnostics produced before the frontend attached its execution."""
        for item in self.messages[self._logged_count:]:
            path, reason = item["path"], item["reason"]
            record = _LOG.makeRecord(_LOG.name, logging.WARNING, __file__, 0, "%s: %s", (path, reason), None)
            record.rx_warning_group = reason
            record.rx_warning_path = path
            run.emit(record)
            self._logged_count += 1

    def keys(self, obj, allowed, path):
        for key, value in _object(obj, path).items():
            if key in allowed or _is_comment(key, value):
                continue
            if key == "per_channel_quantization" and (path.endswith(".defaults") or ".op_type." in path):
                self.warn(_path(path, key), "旧字段已忽略，请改为 params.<参数角色>.per_channel_quantization。")
                continue
            if key in _REMOVED:
                self.warn(_path(path, key), f"旧字段已停用，已忽略。请改用 {_REMOVED[key]}。")
                continue
            _unknown(path, key, allowed)


class AimetConfigPath(str):
    """A validated internal graph configuration produced by the public rules reader."""

    def snapshot_source(self, **constructor):
        if self.generated_defaults:
            return {"graph_config": self.public_source, "constructor": constructor}
        return self.public_source


def _enum(value, choices, path):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{path} 请填写 {sorted(choices)} 中的一项，实际为 {value!r}")
    return value


def _flag(value, path, *, json1):
    if isinstance(value, bool):
        return value
    if json1 and isinstance(value, str) and value in ("True", "False"):
        return value == "True"
    raise ValueError(f"{path} 请填写布尔值（expected true or false），实际为 {value!r}")


def node_quantization_switch(raw, path):
    """Normalize the legacy opt-out flag without making false shadow wildcard rules."""
    enabled = raw.get("is_quantized")
    disabled = raw.get("disable_quantization")
    if enabled is not None:
        enabled = _flag(enabled, path + ".is_quantized", json1=False)
    if disabled is not None:
        disabled = _flag(disabled, path + ".disable_quantization", json1=False)
        if enabled is not None and disabled == enabled:
            raise ValueError(f"{path}.is_quantized 与 {path}.disable_quantization 冲突，"
                             "请只保留 is_quantized，开启填 true，关闭填 false。")
        if disabled:
            return False
    return enabled


def _width(value, path):
    if type(value) is not int or not 2 <= value <= 32:
        raise ValueError(f"{path} 请填写 2 到 32 的整数（integer bitwidth must be in [2, 32]），实际为 {value!r}")
    return value


def _values(obj, fields, path, *, json1, vectors=False):
    out = {}
    for key in fields:
        value = obj.get(key)
        if value is None:
            continue
        loc = _path(path, key)
        if key in _FLOAT_PORT:
            parsed = _enum(value, _DTYPES, loc)
        else:

            def parse(v, where):
                if v is None:
                    return None
                if key.endswith("bitwidth"):
                    return _width(v, where)
                if key.endswith("channel_axis"):
                    if type(v) is not int:
                        raise ValueError(f"{where} 通道轴请填写整数（expected an integer channel axis）。")
                    return v
                return _flag(v, where, json1=json1)

            if (
                vectors
                and key in _INPUT_VECTOR
                and isinstance(value, list)
            ):
                parsed = [parse(v, f"{loc}[{i}]") for i, v in enumerate(value)]
                if all(v is None for v in parsed):
                    continue
            else:
                parsed = parse(value, loc)
        if parsed is not None:
            out[key] = parsed
    return out


def _roles(obj, path, diag, *, node=False):
    out = {}
    for role, spec in _object(obj, path).items():
        if _is_comment(role, spec):
            continue
        loc = _path(path, role)
        if role == "*" or role in _PARAM and not isinstance(spec, dict):
            diag.warn(loc, "请填写实际的参数角色，如 weight 或 bias。本项已忽略。")
            continue
        spec = _object(spec, loc)
        fields = {"is_quantized"} if node else _PARAM
        diag.keys(spec, fields, loc)
        values = _values(spec, sorted(fields), loc, json1=not node)
        if values:
            out[role] = values
    return out


def _kernels(obj, path, diag, *, default):
    if obj is None:
        return []
    if not isinstance(obj, list):
        raise ValueError(f"{path} 请填写候选内核列表。")
    out = []
    for i, candidate in enumerate(obj):
        loc = f"{path}[{i}]"
        diag.keys(candidate, {"activation", "param"}, loc)
        item = {}
        incomplete = False
        for role in ("activation", "param"):
            spec = candidate.get(role)
            if spec is None:
                continue
            rloc = f"{loc}.{role}"
            diag.keys(spec, {"bitwidth", "dtype"}, rloc)
            if spec.get("bitwidth") is None and spec.get("dtype") is None:
                continue
            width, dtype = spec.get("bitwidth"), spec.get("dtype")
            if width is not None and (
                type(width) is not int or width not in (4, 8, 16, 32)
            ):
                raise ValueError(
                    f"{rloc}.bitwidth 请填写 4、8、16 或 32，实际为 {width!r}。"
                )
            if dtype is not None:
                dtype = _enum(dtype, ("int", "float"), f"{rloc}.dtype")
            if width is None or dtype is None:
                incomplete = True
            else:
                item[role] = {"bitwidth": width, "dtype": dtype}
        if not item and not incomplete:
            continue
        if incomplete or "activation" not in item or default and "param" not in item:
            raise ValueError(f"{loc} 候选内核不完整，请补齐 activation 和所需的 param 的 bitwidth、dtype。")
        out.append(item)
    return out


def _constraints(obj, path, diag):
    if obj is None:
        return None
    diag.keys(obj, {"min", "max"}, path)
    bounds = {k: obj[k] for k in ("min", "max") if obj.get(k) is not None}
    if not bounds:
        return None
    if any(
        type(n) not in (int, float) or not math.isfinite(n) for n in bounds.values()
    ):
        raise ValueError(f"{path} 编码上下界请填写有限数值。")
    if "min" not in bounds:
        raise ValueError(f"{path} 请填写编码下界 min（min is required）。")
    if bounds.get("max", math.inf) <= bounds["min"]:
        raise ValueError(f"{path} 上界须大于下界（max must exceed min）。")
    return bounds


def _parse_op_groups(document, path):
    groups = {}
    location = path + ".op_group"
    for name, spec in _object(document.get("op_group", {}), location).items():
        if _is_comment(name, spec):
            continue
        loc = _path(location, name)
        if name not in ("TE", "VE"):
            raise ValueError(f"{loc} 分组名称无效，请使用 TE 或 VE。")
        for key in _object(spec, loc):
            if key != "is_quantized" and not _is_comment(key, spec[key]):
                raise ValueError(f"{loc}.{key} 不支持，请使用 {loc}.is_quantized，其他策略写在 defaults。")
        if spec.get("is_quantized") is not None:
            groups[name] = _flag(spec["is_quantized"], loc + ".is_quantized", json1=False)
    return groups


def _json2_node_key(name):
    """Use the exact node name unless a literal star would activate glob matching."""
    if "*" not in name:
        return name
    return "".join({"[": "[[]", "*": "[*]", "?": "[?]"}.get(char, char) for char in name)


def operator_group(op_type, *, groups=1, in_channels=None, weight_shape=None, domain="", builtin=False):
    """Classify ordinary operators after Linear normalization, before port resolution."""
    if domain not in ("", "ai.onnx"):
        return "UNKNOWN"
    if op_type in ("GRU", "LSTM"):
        return None
    if op_type in ("MatMul", "Gemm", "Linear"):
        return "TE"
    if op_type not in ("Conv", "ConvTranspose"):
        import onnx

        return "VE" if builtin or onnx.defs.has(op_type) else "UNKNOWN"
    if groups <= 1:
        return "TE"
    if weight_shape and len(weight_shape) >= 2:
        # Conv stores [M, C/group, ...], ConvTranspose stores [C, M/group, ...].
        channels = weight_shape[1] if op_type == "Conv" else weight_shape[0]
        if isinstance(channels, int) and channels > 0:
            channels = channels * groups if op_type == "Conv" else channels
            if isinstance(in_channels, int) and in_channels > 0 and channels != in_channels:
                return "UNKNOWN"
            in_channels = channels
    if not isinstance(in_channels, int) or in_channels < groups or in_channels % groups:
        return "UNKNOWN"
    return "VE" if in_channels == groups else "TE"


def _parse_base(document, path, diag, *, extra_types=frozenset()):
    graph_fields = {
        "supergroups",
        "supergroup_pass_list",
        "model_input",
        "model_output",
    }
    diag.keys(
        document, {"defaults", "op_group", "op_type", "params"} | graph_fields | _NATIVE | _WORKFLOW_SECTIONS, path
    )
    if "params" in document:
        diag.warn(
            f"{path}.params",
            "顶层 params 已停用，请将参数角色移到 defaults.params。",
        )
    defaults = _object(document.get("defaults", {}), f"{path}.defaults")
    dp = f"{path}.defaults"
    if "op_group" in defaults:
        raise ValueError(f"{dp}.op_group 请移到 JSON1 顶层 {path}.op_group。")
    diag.keys(defaults, {"activations", "params", "supported_kernels"} | _WORKFLOW_SECTIONS, dp)
    activations = _object(defaults.get("activations", {}), f"{dp}.activations")
    diag.keys(activations, _PORT | _FLOAT_PORT, f"{dp}.activations")
    groups = {
        "activations": _values(
            activations,
            sorted(_PORT | _FLOAT_PORT),
            f"{dp}.activations",
            json1=True,
        ),
        "params": _roles(defaults.get("params", {}), f"{dp}.params", diag),
    }
    # Internal AIMET schema handles graph passes, model boundaries and kernel constraints.
    # Port-specific switches and grids are applied by the frontend after graph construction.
    backend = {
        "defaults": {
            "ops": {"is_output_quantized": "True", "is_symmetric": "True"},
            "params": {"is_quantized": "True", "is_symmetric": "True"},
            "per_channel_quantization": "True",
            "strict_symmetric": "False",
        },
        "params": {"bias": {"is_quantized": "True"}},
        "op_type": {},
        "supergroups": [],
        "model_input": {},
        "model_output": {},
    }
    kernels = _kernels(
        defaults.get("supported_kernels"), f"{dp}.supported_kernels", diag, default=True
    )
    if kernels:
        backend["defaults"]["supported_kernels"] = kernels
    types = {}
    for name, rule in _object(document.get("op_type", {}), f"{path}.op_type").items():
        if _is_comment(name, rule):
            continue
        _check_operator(name, f"{path}.op_type", extra_types)
        loc = _path(f"{path}.op_type", name)
        _reject_local_policy(rule, loc, path)
        diag.keys(
            rule,
            _PORT
            | _FLOAT_PORT
            | {"params", "supported_kernels", "encoding_constraints"},
            loc,
        )
        spec = _values(
            rule, sorted(_PORT | _FLOAT_PORT), loc, json1=True, vectors=True
        )
        roles = _roles(rule.get("params", {}), loc + ".params", diag)
        if roles:
            spec["params"] = roles
        types[name] = spec
        extra = {}
        # The graph configurator uses output ownership when folding Conv -> BN.
        if "is_output_quantized" in spec:
            extra["is_output_quantized"] = str(spec["is_output_quantized"])
        limits = _constraints(
            rule.get("encoding_constraints"), loc + ".encoding_constraints", diag
        )
        if limits:
            extra["encoding_constraints"] = limits
        kernels = _kernels(
            rule.get("supported_kernels"),
            loc + ".supported_kernels",
            diag,
            default=False,
        )
        if kernels:
            extra["supported_kernels"] = kernels
        if extra:
            backend["op_type"][name] = extra
    for direction in ("input", "output"):
        key = "model_" + direction
        loc = f"{path}.{key}"
        obj = _object(document.get(key, {}), loc)
        field = f"is_{direction}_quantized"
        diag.keys(obj, {field}, loc)
        val = obj.get(field)
        if val is not None:
            val = _flag(val, loc + "." + field, json1=True)
            if val is False:
                raise ValueError(
                    f"{loc}.{field} 模型边界仅支持 true，也可省略（only true is supported on a model boundary）。"
                )
            if val:
                backend[key][field] = "True"
    for key in ("supergroups", "supergroup_pass_list"):
        backend[key] = []
        raw = document.get(key)
        if raw is None:
            continue
        if not isinstance(raw, list):
            raise ValueError(f"{path}.{key} 请填写列表（expected list）。")
        for i, item in enumerate(raw):
            loc = f"{path}.{key}[{i}]"
            if key == "supergroup_pass_list":
                if not isinstance(item, str):
                    raise ValueError(f"{loc} 请填写图处理名称字符串。")
                backend[key].append(item)
            else:
                diag.keys(item, {"op_list"}, loc)
                ops = item.get("op_list")
                if ops is not None:
                    if (
                        not isinstance(ops, list)
                        or len(ops) < 2
                        or not all(isinstance(k, str) for k in ops)
                    ):
                        raise ValueError(
                            f"{loc}.op_list 请按连接顺序填写至少两个算子名称。"
                        )
                    for op in ops:
                        _check_operator(op, f"{loc}.op_list", extra_types)
                    backend[key].append({"op_list": ops})
    return groups, types, backend


WORKFLOW_DEFAULTS = {
    "calibration": {"method": "percentile", "percentile_value": 99.99},
    "power_of_2": {"enabled": True, "method": "cover_range", "tolerance": 0.02},
    "bias_alignment": {"enabled": True, "bitwidth": 32},
}
_LEGACY_CALIBRATION = {"method": "scheme"}


def _reject_local_policy(obj, path, base):
    for key in _object(obj, path):
        if key == "op_group":
            raise ValueError(f"{path}.op_group 请移到 JSON1 顶层 {base}.op_group。")
        if key in _WORKFLOW_SECTIONS:
            raise ValueError(f"{path}.{key} 仅支持整网设置，请移到 JSON1 的 {base}.defaults.{key}。")


def _workflow_value(section, key, value, loc):
    if key == "enabled":
        if type(value) is not bool:
            raise ValueError(f"{loc} 请填写布尔值 true 或 false，实际为 {value!r}")
    elif key == "method":
        choices = ({"min_max", "tf", "tf_enhanced", "percentile"}
                   if section == "calibration" else {"cover_range", "round"})
        if not isinstance(value, str) or value not in choices:
            raise ValueError(f"{loc} 请填写 {sorted(choices)} 中的一项，实际为 {value!r}")
        return "min_max" if value == "tf" else value
    elif key == "percentile_value":
        if type(value) not in (int, float) or not 50 <= value <= 100:
            raise ValueError(f"{loc} 应为 50 到 100 之间的数值，实际为 {value!r}")
    elif key == "tolerance":
        if type(value) not in (int, float) or not 0 <= value <= sys.float_info.max:
            raise ValueError(f"{loc} 应为有限的非负数值，实际为 {value!r}")
    elif key == "bitwidth":
        return _width(value, loc)
    return value


def _parse_workflow_options(document, path, diag):
    result = {}
    for section, fields in WORKFLOW_DEFAULTS.items():
        aliases = _LEGACY_CALIBRATION if section == "calibration" else {}
        values, sources = {}, {}
        for parent, prefix, legacy in ((document, path, True),
                                       (document.get("defaults", {}), path + ".defaults", False)):
            loc = f"{prefix}.{section}"
            block = parent.get(section, {})
            if block is None:
                continue
            names = {(aliases.get(key, key) if legacy else key): key for key in fields}
            if section == "calibration" and not legacy:
                names["percentile"] = "percentile_value"
            diag.keys(block, set(names), loc)
            for name, key in names.items():
                if block.get(name) is None:
                    continue
                source = f"{loc}.{name}"
                value = _workflow_value(section, key, block[name], source)
                dest = aliases.get(key, key)
                if dest in values and values[dest] != value:
                    raise ValueError(f"{sources[dest]} 与 {source} 冲突，请删除旧字段或统一取值。")
                values[dest], sources[dest] = value, source
        result[section] = values
    return result["calibration"], result["power_of_2"], result["bias_alignment"]


def effective_config(rules, *, quant_scheme=None, percentile_value=None, enable_po2=None,
                     po2_method=None, po2_tolerance=None, align_bias_scale=None, bias_bitwidth=None):
    """Merge explicit API values, validated JSON1 settings and whole-model defaults."""
    if quant_scheme is not None and not isinstance(quant_scheme, str):
        from .defs import QuantScheme

        if isinstance(quant_scheme, QuantScheme):
            quant_scheme = {
                QuantScheme.min_max: "min_max",
                QuantScheme.post_training_tf_enhanced: "tf_enhanced",
                QuantScheme.post_training_percentile: "percentile",
            }.get(quant_scheme, quant_scheme)
    overrides = {
        "calibration": {"method": quant_scheme, "percentile_value": percentile_value},
        "power_of_2": {"enabled": enable_po2, "method": po2_method, "tolerance": po2_tolerance},
        "bias_alignment": {"enabled": align_bias_scale, "bitwidth": bias_bitwidth},
    }
    for section, options in overrides.items():
        aliases = _LEGACY_CALIBRATION if section == "calibration" else {}
        for key, value in options.items():
            if value is None:
                value = getattr(rules, section).get(aliases.get(key, key), WORKFLOW_DEFAULTS[section][key])
            options[key] = _workflow_value(section, key, value, f"API {section}.{key}")
    return overrides


def quantization_option(model, section, field, value, default):
    """Resolve explicit API values, then JSON1 options, then library defaults."""
    if value is not None:
        return value
    rules = getattr(model, "_rx_quantization_rules", None)
    return getattr(rules, section, {}).get(field, default)


def quantization_config_hint(model):
    rules = getattr(model, "_rx_quantization_rules", None)
    if rules is not None and rules.base_path != "JSON1":
        return f"量化配置文件「{rules.base_path}」"
    return "创建 QuantSim 时传入的 JSON1（示例为 examples/config/base_config.json）"


@dataclass
class NodeRules:
    inputs: list
    output: dict
    params: dict
    disabled: bool
    match: str | None
    sources: dict
    op_group: str | None = None


def activation_channel_axis(shape, axis, port):
    if not shape or not -len(shape) <= axis < len(shape):
        raise ValueError(f"{port}: channel axis {axis} requires a known, compatible tensor rank (shape {shape})")
    axis %= len(shape)
    if not shape[axis] or shape[axis] < 0:
        raise ValueError(f"{port}: per-channel activation quantization requires a fixed positive channel dimension at axis {axis}")
    return axis


def validate_fused_port(name, side, index, settings, base_path, *, group="fused"):
    """An explicit integer grid request needs an independently representable port."""
    if side not in ("input", "output"):
        return
    i = index if side == "input" else 0
    resolved = settings.inputs[i] if side == "input" else settings.output
    for key, field in (
        ("is_quantized", f"is_{side}_quantized"),
        ("bitwidth", f"{side}_bitwidth"),
        ("signed", f"{side}_signed"),
        ("is_symmetric", f"{side}_symmetric"),
        ("per_channel_quantization", f"{side}_per_channel_quantization"),
        ("channel_axis", f"{side}_channel_axis"),
    ):
        source = settings.sources[side][i].get(key)
        if source is None or source == f"{base_path}.defaults.activations.{field}":
            continue
        if key == "is_quantized" and not resolved[key]:
            continue
        raise ValueError(f"{name}.{side}[{index}]: {group} internal port has no independent grid for {field} ({source})")


class QuantizationRules:
    """Resolve one immutable pair of public configuration documents for one graph."""

    def __init__(
        self, base_file=None, node_file=None, *, diagnostics=None, base_origin="JSON1", operator_types=()
    ):
        self.operator_types = frozenset(operator_types)
        self.diagnostics = diagnostics or Diagnostics()
        try:
            self._load(base_file, node_file, base_origin)
        except (ValueError, OSError, TypeError) as error:
            self._report_error(error)
            raise

    def _load(self, base_file, node_file, base_origin):
        self.base, self.base_path = read_document(base_file, base_origin)
        self.nodes, self.node_path = read_document(node_file, "JSON2")
        self.op_groups = _parse_op_groups(self.base, self.base_path)
        self.defaults, self.op_types, self.backend = _parse_base(
            self.base, self.base_path, self.diagnostics, extra_types=self.operator_types
        )
        self.calibration, self.power_of_2, self.bias_alignment = _parse_workflow_options(
            self.base, self.base_path, self.diagnostics
        )
        _reject_local_policy(self.nodes, self.node_path, self.base_path)
        self.diagnostics.keys(
            self.nodes, {"layer_name_config"} | _NATIVE, self.node_path
        )
        self.names = _object(
            self.nodes.get("layer_name_config", {}),
            self.node_path + ".layer_name_config",
        )
        self.names = {
            n: _object(v, _path(self.node_path + ".layer_name_config", n))
            for n, v in self.names.items()
            if not _is_comment(n, v)
        }
        self._ordinary = {
            name: self._parse_node_settings(name, raw) for name, raw in self.names.items()
        }
        self._types_seen = set()
        self._roles_seen = set()
        self._type_roles_seen = set()
        self._names_seen = set()
        self._selected_rules = {}
        self.unknown_nodes = {}
        from .rx_recurrent_config import RecurrentRules

        self.recurrent = RecurrentRules(self)

    def _report_error(self, error):
        from .run_context import active_run, console_passthrough

        run = active_run()
        message = f"配置检查失败 | 配置错误 1 | 已停止加载。{error}"
        with console_passthrough():
            print(message, file=sys.stderr)
        if run is not None:
            summary = {"errors": 1, "warnings": len(self.diagnostics.messages), "error": str(error)}
            run.record["config_check"] = summary
            run.message("配置检查失败 | 配置错误 1 | 已停止加载", console=False)
            run.message("config_check " + json.dumps(summary, ensure_ascii=False),
                        console=False, level=logging.DEBUG)
            run.exception(error)

    def log_check(self, owner=None):
        """Count rule matches, separately from the number of affected nodes."""
        from .run_context import active_run, get_run

        run = active_run() or (get_run(owner) if owner is not None else None)
        if run is None or getattr(self, "_checked_run", None) == run.execution_id:
            return
        self._checked_run = run.execution_id
        self.diagnostics.flush(run)
        types = set(self.op_types)
        names = set(self.names)
        matched_types = len(types & self._types_seen)
        matched_names = len(names & self._names_seen)
        summary = {
            "op_type": {"total": len(types), "matched": matched_types},
            "layer_name_config": {"total": len(names), "matched": matched_names},
            "selected_nodes": len(self._selected_rules),
            "unknown_nodes": self.unknown_nodes,
            "unmatched_types": sorted(types - self._types_seen),
            "unmatched_rules": sorted(names - self._names_seen),
            "warnings": len(self.diagnostics.messages),
            "diagnostics": list(self.diagnostics.messages),
            "errors": 0,
        }
        run.record["config_check"] = summary
        run.save()
        matched = matched_types + matched_names
        run.message(f"配置检查 | JSON1 算子规则 {len(types)}（匹配 {matched_types}） | "
                    f"JSON2 节点规则 {len(names)}（匹配 {matched_names}） | "
                    f"成功匹配 {matched} | 未匹配 {len(types) + len(names) - matched} | "
                    f"节点覆盖 {len(self._selected_rules)} 个 | 告警 {summary['warnings']} | 配置错误 0")
        run.message("config_check " + json.dumps(summary, ensure_ascii=False),
                    console=False, level=logging.DEBUG)

    @contextmanager
    def aimet_config_file(self, frontend=None):
        """Supply the legacy graph configurator only the fields it owns."""
        import onnx

        config = copy.deepcopy(self.backend)
        for key in list(config["op_type"]):
            if not onnx.defs.has(key):
                self.diagnostics.warn(
                    _path(self.base_path + ".op_type", key),
                    "此类型没有标准 ONNX 图规则，已跳过图级设置，继续应用端口规则。",
                )
                del config["op_type"][key]
        patterns = []
        torch_types = None
        if frontend == "torch" and config["supergroups"]:
            from aimet_torch.quantsim_config.quantsim_config import supported_supergroup_ops

            torch_types = supported_supergroup_ops()
        for index, group in enumerate(config["supergroups"]):
            unknown = [op for op in group["op_list"]
                       if not onnx.defs.has(op) or (torch_types is not None and op not in torch_types)]
            if unknown:
                self.diagnostics.warn(
                    f"{self.base_path}.supergroups[{index}].op_list",
                    f"当前前端不支持融合 {unknown}，已跳过该组合。",
                )
            else:
                patterns.append(group)
        config["supergroups"] = patterns
        if frontend and config["supergroup_pass_list"]:
            from aimet_onnx.graph_passes.pass_registry import PASS_REGISTRY

            selected = []
            for index, name in enumerate(config["supergroup_pass_list"]):
                if frontend == "onnx" and name in PASS_REGISTRY:
                    selected.append(name)
                else:
                    self.diagnostics.warn(
                        f"{self.base_path}.supergroup_pass_list[{index}]",
                        f"当前前端 {frontend} 未注册图处理 {name!r}，已跳过。",
                    )
            config["supergroup_pass_list"] = selected
        with tempfile.TemporaryDirectory(prefix="rx-met-rules-") as directory:
            path = Path(directory) / "aimet.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            internal = AimetConfigPath(path)
            internal.generated_defaults = self.base_path == "JSON1" and not self.base
            internal.public_source = (
                config if internal.generated_defaults else
                self.base_path if self.base_path != "JSON1" else self.base
            )
            yield internal

    def with_nodes(self, node_file):
        return type(self)(
            self.base,
            node_file,
            diagnostics=self.diagnostics,
            base_origin=self.base_path,
            operator_types=self.operator_types,
        )

    def match(self, name, aliases, parser):
        """Filter candidate fields for this node's kind before choosing one match."""
        names = (name, *aliases)
        keys = [k for k in names if k in self.names]
        keys += [
            k
            for k in self.names
            if "*" in k and any(fnmatch.fnmatchcase(n, k) for n in names)
        ]
        selected, settings = None, {}
        for key in dict.fromkeys(keys):
            self._names_seen.add(key)
            candidate = parser(key, self.names[key])
            if selected is None and candidate:
                selected, settings = key, candidate
        if selected is not None:
            self._selected_rules[name] = selected
        return selected, settings

    def log_applied_nodes(self, report, *, verbose=False, aliases=None):
        if not self.nodes:
            return
        from .run_context import active_run

        run = active_run()
        if run is None:
            return
        aliases = aliases or {}
        summary = {"source": self.node_path, "matches": len(self._selected_rules)}
        run.message("quantization_config_applied " + json.dumps(summary, ensure_ascii=False),
                    console=verbose, level=logging.DEBUG)
        for name, rule in self._selected_rules.items():
            effect = report.get(aliases.get(name, name))
            if effect is None:
                continue
            details = {"node": name, "rule": rule, "effective": effect}
            run.message("quantization_config_match " + json.dumps(details, ensure_ascii=False, default=str),
                        console=False, level=logging.DEBUG)
            if verbose:
                from .run_context import console_passthrough
                with console_passthrough():
                    print(f"quantization_config_match {name} <- {rule}")

    def _parse_node_settings(self, key, raw):
        path = _path(self.node_path + ".layer_name_config", key)
        _reject_local_policy(raw, path, self.base_path)
        self.diagnostics.keys(raw, _NODE | {"operator_config", "quantization_config", "quant_config",
                                           "use_quantization", "default_config"}, path)
        rule = _values(raw, sorted(_NODE - {"params", "is_quantized", "disable_quantization"}),
                       path, json1=False, vectors=True)
        enabled = node_quantization_switch(raw, path)
        if enabled is not None:
            rule["is_quantized"] = enabled
        roles = _roles(raw.get("params", {}), path + ".params", self.diagnostics, node=True)
        if roles:
            rule["params"] = roles
        if enabled is False and (
            rule.get("is_input_quantized")
            or rule.get("is_output_quantized")
            or any(v.get("is_quantized") for v in roles.values())
        ):
            legacy = "（disable_quantization conflicts with an explicit enable）" if raw.get("disable_quantization") else ""
            raise ValueError(f"{path}.is_quantized 为 false 时不能单独开启端口或参数，"
                             f"请删除冲突设置或将节点开关设为 true。{legacy}")
        return rule

    def _node_settings(self, key, raw):
        self.diagnostics.keys(raw, _NODE, _path(self.node_path + ".layer_name_config", key))
        return self._ordinary[key]

    def resolve(self, name, op_type, input_roles, parameter_roles=(), *, aliases=(),
                weight_operand=None, groups=1, in_channels=None, weight_shape=None, domain="",
                builtin=False, group_type=None):
        """Resolve an ordinary node; input_roles contains 'data' or the protected role name."""
        self._types_seen.add(op_type)
        group = operator_group(group_type or op_type, groups=groups, in_channels=in_channels,
                               weight_shape=weight_shape, domain=domain, builtin=builtin)
        params = {
            role: dict(self.defaults["params"].get(role, {}))
            for role in parameter_roles
        }
        if group == "UNKNOWN":
            label = f"{domain}::{op_type}" if domain else op_type
            key = _json2_node_key(name)
            self.unknown_nodes[name] = {"type": label, "json2_key": key, "params": list(params)}
            example = {"layer_name_config": {key: {"is_quantized": False}}}
            roles = f"可单独配置的参数：{', '.join(params)}。" if params else ""
            self.diagnostics.warn(
                f"{self.base_path} 节点 {json.dumps(name, ensure_ascii=False)} ({label})",
                f"无法判断 TE/VE 分组，沿用 defaults 和前端初值，可用类型或节点规则覆盖。{roles}"
                f"JSON2 关闭该节点的示例：{json.dumps(example, ensure_ascii=False)}",
            )
        self._roles_seen.update(params)
        self._type_roles_seen.update((op_type, role) for role in params)

        def applicable(key, raw):
            candidate = self._node_settings(key, raw).copy()
            path = _path(self.node_path + ".layer_name_config", key)
            if "params" in candidate:
                supported = {}
                for role, spec in candidate.pop("params").items():
                    if role in params:
                        supported[role] = spec
                    else:
                        self.diagnostics.warn(_path(path + ".params", role),
                                              f"节点 {name} 不存在该参数，请检查参数角色，已跳过。")
                if supported:
                    candidate["params"] = supported
            for field in _INPUT_VECTOR:
                vals = candidate.get(field)
                if isinstance(vals, list):
                    valid = []
                    for index, value in enumerate(vals):
                        port = input_roles[index] if index < len(input_roles) else "no matching port"
                        weight_alias = index == weight_operand and field in ("input_bitwidth", "input_signed")
                        if value is not None and port != "data" and not weight_alias:
                            self.diagnostics.warn(f"{path}.{field}[{index}]", f"节点 {name} 无对应数据输入（{port}），已跳过。")
                            value = None
                        valid.append(value)
                    if any(v is not None for v in valid):
                        candidate[field] = valid
                    else:
                        candidate.pop(field)
            return candidate

        match, override = self.match(name, aliases, applicable)
        # A positive node switch opts back into the ordinary port and parameter rules.
        activations = self.defaults["activations"]
        group_off = self.op_groups.get(group) is False and override.get("is_quantized") is not True
        if group_off:
            activations = dict(activations, is_input_quantized=False, is_output_quantized=False)
            for fields in params.values():
                fields["is_quantized"] = False
        layers = [activations, self.op_types.get(op_type, {}), override]
        inputs = [{} for _ in input_roles]
        output = {}
        origin_paths = (self.base_path + ".defaults.activations",
                        _path(self.base_path + ".op_type", op_type),
                        _path(self.node_path + ".layer_name_config", match) if match is not None else self.node_path)
        sources = {"input": [{} for _ in input_roles], "output": [{}],
                   "params": {r: {k: _path(self.base_path + ".defaults.params", r) + "." + k for k in cfg}
                              for r,cfg in params.items()}}
        if group_off:
            group_source = f"{self.base_path}.op_group.{group}.is_quantized"
            for fields in sources["params"].values():
                fields["is_quantized"] = group_source
        for layer, layer_path in zip(layers, origin_paths):
            for side, dests in (("input", inputs), ("output", [output])):
                for key, dest_key in (
                    ("is_" + side + "_quantized", "is_quantized"),
                    (side + "_bitwidth", "bitwidth"),
                    (side + "_signed", "signed"),
                    (side + "_symmetric", "is_symmetric"),
                    (side + "_per_channel_quantization", "per_channel_quantization"),
                    (side + "_channel_axis", "channel_axis"),
                    ("unquantized_" + side + "_dtype", "unquantized_dtype"),
                ):
                    value = layer.get(key)
                    if value is None:
                        continue
                    vector = isinstance(value, list)
                    for idx, v in enumerate(value if vector else [value] * len(dests)):
                        if v is None:
                            continue
                        if (
                            idx >= len(dests)
                            or side == "input"
                            and input_roles[idx] != "data"
                        ):
                            if layer is override and idx == weight_operand and key in ("input_bitwidth", "input_signed"):
                                continue
                            if vector:
                                origin = (
                                    _path(self.node_path + ".layer_name_config", match)
                                    if layer is override
                                    else _path(self.base_path + ".op_type", op_type)
                                )
                                self.diagnostics.warn(
                                    f"{origin}.{key}[{idx}]",
                                    f"节点 {name} 无对应数据端口，请检查输入下标，已跳过。",
                                )
                            continue
                        dests[idx][dest_key] = v
                        if group_off and layer is activations and dest_key == "is_quantized":
                            sources[side][idx][dest_key] = group_source
                        else:
                            sources[side][idx][dest_key] = layer_path + "." + key + (f"[{idx}]" if vector else "")
            for role, spec in layer.get("params", {}).items():
                if role in params:
                    params[role].update(spec)
                    sources["params"][role].update({k: _path(layer_path + ".params", role) + "." + k for k in spec})
                elif layer is override:
                    self.diagnostics.warn(
                        _path(
                            _path(self.node_path + ".layer_name_config", match)
                            + ".params",
                            role,
                        ),
                        f"节点 {name} 不存在该参数，请检查参数角色，已跳过。",
                    )
        for role, fields in params.items():
            prefix = role if role in ("weight", "bias") else "param"
            if role == "weight" and weight_operand is not None:
                # Legacy operand lists for an ONNX static-left MatMul address
                # the initializer by its original input index.
                for key, field in (("input_bitwidth", "bitwidth"), ("input_signed", "signed")):
                    values = override.get(key)
                    if isinstance(values, list) and len(values) > weight_operand and values[weight_operand] is not None:
                        fields[field] = values[weight_operand]
                        sources["params"][role][field] = f"{origin_paths[-1]}.{key}[{weight_operand}]"
                        if ("is_quantized" not in override.get("params", {}).get(role, {})
                                and "is_input_quantized" in override):
                            fields["is_quantized"] = override["is_input_quantized"]
                            sources["params"][role]["is_quantized"] = origin_paths[-1] + ".is_input_quantized"
            for attribute, dest in (
                ("bitwidth", "bitwidth"),
                ("signed", "signed"),
                ("symmetric", "is_symmetric"),
            ):
                key = f"{prefix}_{attribute}"
                if key in override:
                    fields[dest] = override[key]
                    sources["params"][role][dest] = origin_paths[-1] + "." + key
            if role == "weight" and "per_channel_quantization" in override:
                sources["params"][role]["per_channel_quantization"] = origin_paths[-1]+".per_channel_quantization"
                fields["per_channel_quantization"] = override[
                    "per_channel_quantization"
                ]
        disabled = override.get("is_quantized") is False
        if disabled:
            origin = origin_paths[-1] + ".is_quantized"
            for i, role in enumerate(input_roles):
                if role == "data":
                    inputs[i]["is_quantized"] = False
                    sources["input"][i]["is_quantized"] = origin
            output["is_quantized"] = False
            sources["output"][0]["is_quantized"] = origin
            for role, fields in params.items():
                fields["is_quantized"] = False
                sources["params"][role]["is_quantized"] = origin
        return NodeRules(inputs, output, params, disabled, match, sources, group)

    def validate_bias_alignment(self, nodes):
        """Check resolved node switches before committing a configuration change."""
        if not self.bias_alignment.get("enabled", WORKFLOW_DEFAULTS["bias_alignment"]["enabled"]):
            return
        errors = []
        for name, kind, policy in nodes:
            if kind not in ("Conv", "ConvTranspose", "Gemm", "MatMul"):
                continue
            if not policy.params.get("bias", {}).get("is_quantized"):
                continue
            invalid = []
            if policy.inputs and policy.inputs[0].get("is_quantized") is False:
                invalid.append("输入量化已关闭 " + policy.sources["input"][0]["is_quantized"])
            if policy.params.get("weight", {}).get("is_quantized") is False:
                invalid.append("权重量化已关闭 " + policy.sources["params"]["weight"]["is_quantized"])
            if invalid:
                errors.append(f"{name or '<root>'} ({kind}): {', '.join(invalid)}")
        if errors:
            raise ValueError("以下节点的整数 bias 无法对齐到 Sx * Sw\n  - " + "\n  - ".join(errors)
                             + "\n请开启 is_input_quantized 和 params.weight.is_quantized，"
                             "或关闭 params.bias.is_quantized。独立校准 bias 时将 "
                             "defaults.bias_alignment.enabled 设为 false。")

    def finish(self):
        self.recurrent.finish()
        for key in self.names:
            if key not in self._names_seen:
                self.diagnostics.warn(
                    _path(self.node_path + ".layer_name_config", key),
                    "未匹配任何节点，已忽略。请检查实际节点名或通配符。",
                )
        for key in self.defaults["params"].keys() - self._roles_seen:
            self.diagnostics.warn(
                _path(self.base_path + ".defaults.params", key),
                    "未匹配任何参数，请检查角色名称，已忽略。",
            )
        for key, rule in self.op_types.items():
            if key not in self._types_seen:
                self.diagnostics.warn(
                    _path(self.base_path + ".op_type", key),
                    "当前模型未匹配该算子类型，已忽略。请核对建图后的算子类型。",
                )
            else:
                for role in rule.get("params", {}):
                    if (key, role) not in self._type_roles_seen:
                        self.diagnostics.warn(
                            _path(
                                _path(self.base_path + ".op_type", key) + ".params",
                                role,
                            ),
                            "该算子未匹配此参数，请检查角色名称，已忽略。",
                        )
