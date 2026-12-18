"""Operator-owned integration with AIMET-style encodings; no AIMET dependency.

The public methods on QuantLSTM mirror QuantGRU's configuration and encoding
interface. Calibration, scale conversion and ONNX packing stay in this library.
"""
from contextlib import contextmanager
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import struct
from typing import Any
import warnings


try:
    from aimet_common.run_context import log_details, log_print as print, logged_operation
except ModuleNotFoundError as error:
    if error.name not in ('aimet_common', 'aimet_common.run_context'):
        raise
    # Standalone operator wheels do not require AIMET.
    import builtins as _builtins
    from contextvars import ContextVar as _ContextVar
    _console_details = _ContextVar('operator_console_details', default=True)

    @contextmanager
    def log_details(verbose):
        token = _console_details.set(_console_details.get() and bool(verbose))
        try:
            yield
        finally:
            _console_details.reset(token)

    def print(*args, **kwargs):
        if _console_details.get():
            _builtins.print(*args, **kwargs)

    def logged_operation(function):
        return function

def _strict_json_loads(text: str) -> dict[str, Any]:
    def reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"JSON 包含重复 key: {key}")
            result[key] = value
        return result

    value = json.loads(text, object_pairs_hook=reject_duplicates)
    if not isinstance(value, dict):
        raise ValueError("JSON 根必须是 object")
    return value


def _json_source(value: dict[str, Any] | str | Path | None) -> str:
    if value is None:
        return '{"schema_version":1}'
    if isinstance(value, dict):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    if isinstance(value, Path):
        return value.read_text(encoding="utf-8")
    stripped = value.lstrip()
    if stripped.startswith("{"):
        return value
    return Path(value).read_text(encoding="utf-8")


def _merge_stage_overrides(base, overrides, path="", *, reject_conflicts=True):
    merged = dict(base)
    for key, value in overrides.items():
        location = f"{path}.{key}" if path else key
        if key in merged:
            previous = merged[key]
            if isinstance(previous, dict) and isinstance(value, dict):
                value = _merge_stage_overrides(
                    previous, value, location, reject_conflicts=reject_conflicts
                )
            elif reject_conflicts and previous != value:
                raise ValueError(f"Conflicting LSTM legacy and current settings for {location}")
        merged[key] = value
    return merged


def _stage_quantization_config(section, source="LSTM_config"):
    notes = {"common", "comment", "description", "examples"}
    if not isinstance(section, dict):
        raise ValueError("LSTM_config must be an object")
    allowed = {"quantization_config", "operator_config", "use_quantization", "quant_config"}
    unknown = set(section) - allowed - notes
    if unknown:
        raise ValueError(f"Unknown LSTM_config fields: {sorted(unknown)}")
    options = section.get("quantization_config", {})
    if not isinstance(options, dict):
        raise ValueError("LSTM quantization_config must be an object")
    fields = {"use_quantization", "scale_mode", "po2_method", "po2_tolerance"}
    unknown = set(options) - fields - notes - {"is_quantized", "power_of_2"}
    if unknown:
        raise ValueError(f"Unknown LSTM quantization_config fields: {sorted(unknown)}")
    if "use_quantization" in section:
        warnings.warn(
            "LSTM 的 use_quantization 已迁移到 quantization_config.is_quantized。",
            FutureWarning, stacklevel=3,
        )
    enabled = options.get("is_quantized")
    if enabled is not None and type(enabled) is not bool:
        raise ValueError(f"{source}.quantization_config.is_quantized 请填写 true 或 false。")
    for block in (section, options):
        if "use_quantization" not in block:
            continue
        requested = block["use_quantization"]
        if not isinstance(requested, bool):
            raise ValueError("LSTM quantization_config.use_quantization must be boolean")
        if enabled is not None and enabled != requested:
            raise ValueError(f"{source}.quantization_config.is_quantized 与旧 use_quantization 冲突，"
                             "请保留新字段（Conflicting LSTM settings）。")
        enabled = requested

    settings = {key: options[key] for key in fields - {"use_quantization"} if key in options}
    policy = options.get("power_of_2")
    if policy is not None:
        path = f"{source}.quantization_config.power_of_2"
        if not isinstance(policy, dict) or set(policy) - notes - {"enabled", "method", "tolerance"}:
            raise ValueError(f"{path} 请填写包含 enabled、method、tolerance 的对象。")
        for key, target in (("enabled", "scale_mode"), ("method", "po2_method"), ("tolerance", "po2_tolerance")):
            value = policy.get(key)
            if value is None:
                continue
            if key == "enabled":
                if type(value) is not bool:
                    raise ValueError(f"{path}.enabled 请填写 true 或 false。")
                value = "pot2" if value else "affine"
            if target in settings and settings[target] != value:
                raise ValueError(f"{path}.{key} 与旧字段 {target} 冲突，请删除旧字段或统一取值。")
            settings[target] = value
    if "operator_config" in section:
        points = section["operator_config"]
        if not isinstance(points, dict):
            raise ValueError("LSTM operator_config must be an object")
        operators = {}
        for name, point in points.items():
            if name in notes:
                continue
            if not isinstance(point, dict):
                raise ValueError(f"LSTM operator_config.{name} must be an object")
            fields = {key: value for key, value in point.items() if key not in notes}
            signed = fields.pop("signed", None)
            if signed is not None:
                if type(signed) is not bool:
                    raise ValueError(f"{source}.operator_config.{name}.signed 请填写 true 或 false。")
                if fields.get("is_unsigned") is not None and fields["is_unsigned"] is not (not signed):
                    raise ValueError(f"{source}.operator_config.{name} 的 signed 与 is_unsigned 冲突。")
                fields["is_unsigned"] = not signed
            operators[name] = fields
        if operators:
            settings["operators"] = operators
    if "quant_config" in section:
        warnings.warn(
            "LSTM quant_config is deprecated. Use quantization_config and operator_config.",
            FutureWarning, stacklevel=3,
        )
        legacy = _strict_json_loads(_json_source(section["quant_config"]))
        settings = _merge_stage_overrides(legacy, settings)
    else:
        settings = {"schema_version": 1, **settings} if settings else None
    if settings and "operators" in settings:
        points = settings["operators"]
        for key in points:
            if key in {"bias_ih", "bias_hh", "bw", "br"}:
                raise ValueError(f"{source}.{key} 已移除，请统一使用 operator_config.bias。")
        if "bias" in points:
            bias = points.pop("bias")
            points["bias_ih"] = bias
            points["bias_hh"] = deepcopy(bias)
    return enabled, settings


def _validate_po2_policy(method, tolerance):
    if not isinstance(method, str) or method not in {"round", "cover_range"}:
        raise ValueError("method must be round or cover_range")
    if (isinstance(tolerance, bool) or not isinstance(tolerance, (int, float))
            or not math.isfinite(tolerance) or tolerance < 0):
        raise ValueError("tolerance must be finite and nonnegative")
    return method, float(tolerance)


def _symmetric_calibration_extent(scale, qmax):
    # C++ 先把 qmax 转为 float，再做 float 乘法。若用 Python FP64 重建，
    # 例如 max_abs=.505/tolerance=.01 会落在容差边界另一侧，差一档 Po2。
    def as_float32(value):
        return struct.unpack("f", struct.pack("f", value))[0]
    return as_float32(as_float32(qmax) * scale)


def _pot2_scale(scale, method, rmin, rmax, tolerance):
    exponent = math.log2(scale)
    span = abs(rmax - rmin)
    nearest_span = 2.0 ** round(math.log2(span)) if span > 0 else 0
    near_power = nearest_span > 0 and abs(span - nearest_span) / nearest_span < tolerance
    return 2.0 ** (round(exponent) if method == "round" or near_power else math.ceil(exponent))


_PARAMETER_OPERATORS = {"weight_ih", "weight_hh", "bias_ih", "bias_hh"}
_ENCODING_FIELDS = ("scale", "zero_point", "real_min", "real_max")


def _parse_encoding_dtype(dtype, *, symmetric=None):
    if not isinstance(dtype, str):
        raise ValueError("Encoding dtype must be an INTn or UINTn string")
    match = re.fullmatch(r"(U?INT)([1-9][0-9]*)", dtype)
    if match is None:
        raise ValueError("Encoding dtype must be an INTn or UINTn string")
    bitwidth = int(match.group(2))
    unsigned = match.group(1) == "UINT"
    if not 1 <= bitwidth <= (31 if unsigned else 32):
        raise ValueError("Encoding bitwidth must be INT1..INT32 or UINT1..UINT31")
    if not unsigned and bitwidth == 1 and symmetric is True:
        raise ValueError("signed symmetric INT1 has qmax=0 and is unsupported")
    return bitwidth, unsigned


def _encoding_n(scale):
    if isinstance(scale, list):
        if not scale:
            raise ValueError("Encoding scale cannot be empty")
        return [_encoding_n(value) for value in scale]
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Encoding scale must be positive and finite")
    return int(round(-math.log2(scale)))


def _aimet_encoding(native):
    """Use the same scalar/vector record as QuantGRU's AIMET export."""
    encoding = deepcopy(native)
    encoding["bitwidth"], _ = _parse_encoding_dtype(
        encoding["dtype"], symmetric=encoding["symmetric"])
    encoding["is_symmetric"] = "True" if encoding.pop("symmetric") else "False"
    encoding["n"] = _encoding_n(encoding["scale"])
    return encoding


def _internal_encodings(operators):
    # Parameter records belong to param_encodings. Each internal activation
    # follows GRU's operator -> output -> list[encoding] structure.
    return {name: {"output": [_aimet_encoding(encoding)]}
            for name, encoding in operators.items() if name not in _PARAMETER_OPERATORS}


def _onnx_parameter_encoding(doc, names):
    """Expand quantization groups and reorder IFGO to ONNX IOFC per direction."""
    hidden = doc["model_info"]["hidden_size"]
    directions = [doc["operators"]]
    if "operators_reverse" in doc:
        directions.append(doc["operators_reverse"])
    template = directions[0][names[0]]
    for operators in directions:
        for name in names:
            if any(operators[name][key] != template[key] for key in ("dtype", "symmetric")):
                raise ValueError(f"ONNX packed parameter has incompatible encodings: {names}")
    result = {"dtype": template["dtype"], "symmetric": template["symmetric"], "enc_type": "PER_CHANNEL"}
    for field in _ENCODING_FIELDS:
        packed = []
        for operators in directions:
            rows = []
            for name in names:
                enc = operators[name]
                values = enc[field]
                # Native per-gate and per-channel documents already carry one
                # value per row; only per-tensor scalars need expansion.
                if not isinstance(values, list):
                    values = [values] * (4 * hidden)
                if len(values) != 4 * hidden:
                    raise ValueError(f"Invalid native LSTM parameter row count: {name}.{field}")
                rows.extend(values[i * hidden + j] for i in (0, 3, 1, 2) for j in range(hidden))
            packed.extend(rows)
        result[field] = packed
    return _aimet_encoding(result)


def _native_encoding(record, name):
    """Translate a public RX encoding record for the native loader."""
    if not isinstance(record, dict):
        raise ValueError(f"Invalid encoding record: {name}")
    dtype = record.get("dtype")
    symmetric = record.get("is_symmetric")
    if symmetric not in ("True", "False"):
        raise ValueError(f"Invalid encoding symmetry: {name}")
    try:
        bitwidth, _ = _parse_encoding_dtype(dtype, symmetric=symmetric == "True")
    except ValueError as error:
        raise ValueError(f"Invalid encoding dtype for {name}: {error}") from error
    if (not isinstance(record.get("bitwidth"), int)
            or isinstance(record["bitwidth"], bool) or record["bitwidth"] != bitwidth):
        raise ValueError(f"Inconsistent encoding bitwidth: {name}")
    try:
        if "n" in record:
            def matches(actual, expected):
                if isinstance(expected, list):
                    return (isinstance(actual, list) and len(actual) == len(expected)
                            and all(matches(a, b) for a, b in zip(actual, expected)))
                return isinstance(actual, int) and not isinstance(actual, bool) and actual == expected
            if not matches(record["n"], _encoding_n(record["scale"])):
                raise ValueError(f"Encoding n does not match scale: {name}")
        return {"dtype": dtype, "symmetric": symmetric == "True",
                "enc_type": record["enc_type"],
                **{field: deepcopy(record[field]) for field in _ENCODING_FIELDS}}
    except KeyError as error:
        raise ValueError(f"Missing encoding field for {name}: {error.args[0]}") from error


def _unpack_parameter(record, names, hidden, directions, label):
    """Split ONNX directions/biases and undo IOFC packing to native IFGO."""
    encoding = _native_encoding(record, label)
    rows = 4 * hidden
    length = directions * len(names) * rows
    fields = {}
    for field in _ENCODING_FIELDS:
        values = encoding[field]
        if not isinstance(values, list) or len(values) != length:
            raise ValueError(f"Invalid ONNX parameter encoding length: {label}.{field}")
        fields[field] = values
    result = [dict() for _ in range(directions)]
    for direction in range(directions):
        for index, name in enumerate(names):
            unpacked = {"dtype": encoding["dtype"], "symmetric": encoding["symmetric"],
                        "enc_type": "PER_CHANNEL"}
            start = (direction * len(names) + index) * rows
            for field, values in fields.items():
                unpacked[field] = [values[start + gate * hidden + channel]
                                   for gate in (0, 2, 3, 1) for channel in range(hidden)]
            result[direction][name] = unpacked
    return result


class LSTMAimetIntegration:
    """Shared recurrent-operator interface, implemented using native LSTM state."""

    owns_quantization = True

    def set_module_name(self, module_name: str) -> None:
        self._module_name = module_name

    @logged_operation
    def load_bitwidth_config(self, config_file, verbose: bool = False) -> None:
        """Read the LSTM quantization_config and operator_config from a stage config."""
        config = config_file if isinstance(config_file, dict) else _strict_json_loads(
            Path(config_file).read_text(encoding="utf-8"))
        section = config.get("LSTM_config")
        requested, disabled = None, frozenset()
        width = None
        if "defaults" in config or "op_type" in config or any(
                isinstance(v, dict) and "is_quantized" in v
                for v in (section or {}).get("operator_config", {}).values()):
            from aimet_common.rx_recurrent_config import standalone_native_section, extract_point_switches
            path = "JSON1" if isinstance(config_file, dict) else str(config_file)
            section, width = standalone_native_section(config, "LSTM", path, with_alignment=True)
            requested, disabled = extract_point_switches(section)
        if not section:
            return
        source = "LSTM_config" if isinstance(config_file, dict) else f"{config_file}.LSTM_config"
        enabled, settings = _stage_quantization_config(section, source)
        if disabled != getattr(self, "_rx_disabled_points", frozenset()) and (
                self.is_calibrated() or self.quant_params_locked()):
            raise RuntimeError("Reset LSTM calibration before changing point switches")
        if settings is not None:
            self.load_quant_config(settings)
        if enabled is not None:
            self.use_quantization = enabled
        self._rx_requested_input, self._rx_disabled_points = requested, disabled
        self._rx_bias_width = width if width and self.bias else None
        with log_details(verbose):
            print(f"[QuantLSTM] {getattr(self, '_module_name', '')}: configuration loaded")

    @contextmanager
    def calibration_context(self):
        """Collect a fresh PTQ pass; preserve locks and restore flags on failure."""
        if self.quant_params_locked() or self.calibrating:
            yield
            return
        previous = self.calibrating
        self.reset_calibration()
        self.calibrating = True
        try:
            yield
            state = self.calibration_state()
            states = state.values() if isinstance(state, dict) else [state]
            if any(value != "empty" for value in states):
                self.finalize_calibration()
        finally:
            self.calibrating = previous

    @property
    def po2_method(self):
        return self.get_quant_config().get("po2_method", "cover_range")

    @property
    def po2_tolerance(self):
        return self.get_quant_config().get("po2_tolerance", 0.02)

    def validate_po2(self, method=None, tolerance=None):
        """无副作用预检；rx-met 在更改任意网格前检查所有循环层。"""
        method, tolerance = _validate_po2_policy(
            self.po2_method if method is None else method,
            self.po2_tolerance if tolerance is None else tolerance)
        if getattr(self, "_rx_mixed_loaded", None):
            from aimet_common.rx_mixed_recurrent import validate_loaded_po2
            return validate_loaded_po2(self, method, tolerance)
        unchanged = (self.get_quant_config()["scale_mode"] == "pot2"
                     and method == self.po2_method and tolerance == self.po2_tolerance)
        if unchanged:
            return method, tolerance
        if self.quant_params_locked():
            raise RuntimeError("QuantLSTM encodings are locked; cannot change Po2 policy")
        if self.calibrating:
            raise RuntimeError("Cannot change QuantLSTM Po2 policy during calibration")
        if self.is_calibrated() and self.get_quant_config()["scale_mode"] == "pot2":
            fields = {"operators", "operators_reverse"} if self.bidirectional else {"operators"}
            if not fields <= set(getattr(self, "_po2_affine_operators", {})):
                raise RuntimeError("QuantLSTM has no original affine calibration; recalibrate before changing Po2 policy")
        return method, tolerance

    def enable_po2(self, method=None, tolerance=None):
        """统一原生校准和后处理策略；省略参数时沿用配置，不覆盖用户策略。"""
        method, tolerance = self.validate_po2(method, tolerance)
        if getattr(self, "_rx_mixed_loaded", None):
            from aimet_common.rx_mixed_recurrent import enable_loaded_po2
            if enable_loaded_po2(self, method, tolerance):
                config = self.get_quant_config()
                config.update(scale_mode="pot2", po2_method=method, po2_tolerance=tolerance)
                self._set_mixed_po2_config(config)
            return
        if (self.get_quant_config()["scale_mode"] == "pot2"
                and method == self.po2_method and tolerance == self.po2_tolerance):
            return
        if not self.is_calibrated():
            config = self.get_quant_config()
            # native resolver 的 canonical 配置也接受为完整 override。
            config.update(scale_mode="pot2", po2_method=method, po2_tolerance=tolerance)
            self.load_quant_config(config)
            return
        document = self.export_quant_params()
        source = deepcopy(getattr(self, "_po2_affine_operators", {}))
        if not source:
            # 旧模块或导入 affine 文档仍可直接使用未舍入网格。
            source = {field: deepcopy(document[field]) for field in ("operators", "operators_reverse")
                      if field in document}
        for field, operators in source.items():
            document[field] = deepcopy(operators)
        ranges = deepcopy(getattr(self, "_calibration_ranges", {}))
        bias_ranges = deepcopy(getattr(self, "_po2_bias_ranges", {}))
        for field in ("operators", "operators_reverse"):
            for name, encoding in document.get(field, {}).items():
                if name in ("bias_ih", "bias_hh") and getattr(self, "_rx_bias_width", None):
                    continue
                bitwidth, unsigned = _parse_encoding_dtype(
                    encoding["dtype"], symmetric=encoding["symmetric"])
                qmax = (1 << (bitwidth if unsigned else bitwidth - 1)) - 1
                qmin = 0 if unsigned else -qmax - 1
                vector = isinstance(encoding["scale"], list)
                values = {key: value if vector else [value] for key, value in encoding.items()
                          if key in {"scale", "zero_point", "real_min", "real_max"}}
                # 对称量化使用校准时的 ±qmax 范围；导出端点额外含最小负码，
                # 直接用导出端点会改变 cover_range 的容差边界。
                bounds = ranges.get(field, {}).get(name)
                if bounds is not None:
                    # 激活复用 native 的 FP32 adjusted bounds，尤其是容差临界值。
                    scale_bounds = [bounds]
                elif encoding["symmetric"]:
                    extents = [_symmetric_calibration_extent(scale, qmax)
                               for scale in values["scale"]]
                    scale_bounds = [(0 if unsigned else -extent, extent) for extent in extents]
                else:
                    scale_bounds = zip(values["real_min"], values["real_max"])
                scales = [_pot2_scale(scale, method, lo, hi, tolerance)
                          for scale, (lo, hi) in zip(values["scale"], scale_bounds)]
                if name in {"bias_ih", "bias_hh"}:
                    # native bias 有独立安全预留量；Po2 必须向上取整，
                    # 不能因 round 或容差放宽而缩窄累加器安全范围。
                    observed = bias_ranges.get(field, {}).get(name)
                    if observed:
                        # INT26/32 的 FP64 headroom 可能刚超过幂次，但 affine FP32
                        # 已舍入回该幂次。必须复用原始观测范围，不能从浮点网格反推。
                        # 使用校准时的范围，也避免 QAT 更新 bias 后悄悄重校准。
                        headroom = [max(2.0 * max(abs(lo), abs(hi)), 0.01) / qmax
                                    for lo, hi in observed]
                        repeats = len(values["scale"]) // len(headroom)
                        scales = [2.0 ** math.ceil(math.log2(scale))
                                  for scale in headroom for _ in range(repeats)]
                    else:
                        # 导入的 affine 编码没有观测统计，仅转换其已有网格。
                        scales = [2.0 ** math.ceil(math.log2(scale)) for scale in values["scale"]]
                # 非对称网格保留原始校准下界；导入 affine 网格无观测统计时，
                # 使用其编码下界。统计只保存在模块内，不加入编译器 encoding。
                lower = [bounds[0]] if bounds is not None else values["real_min"]
                zero_points = ([0] * len(scales) if encoding["symmetric"] else
                               [max(qmin, min(qmax, round(qmin - lo / scale)))
                                for lo, scale in zip(lower, scales)])
                for key, values_out in {
                    "scale": scales,
                    "zero_point": zero_points,
                    "real_min": [s * (qmin - z) for s, z in zip(scales, zero_points)],
                    "real_max": [s * (qmax - z) for s, z in zip(scales, zero_points)],
                }.items():
                    encoding[key] = values_out if vector else values_out[0]
            if field in document and getattr(self, "_rx_bias_width", None):
                from aimet_common.rx_recurrent_bias import align_lstm
                align_lstm(self, document[field], field == "operators_reverse")
        document["model_info"]["use_pot2_scale"] = True
        document["execution_metadata"].update(
            standard_scale_mode="pot2", po2_method=method, po2_tolerance=tolerance)
        # load 先完成所有方向的 native 安全检查，成功后才替换模块状态。
        self.load_quant_params(document)
        self._po2_affine_operators = source
        self._calibration_ranges = ranges
        self._po2_bias_ranges = bias_ranges

    def enable_pot2(self, method=None, tolerance=None):
        """Compatibility alias for enable_po2()."""
        return self.enable_po2(method=method, tolerance=tolerance)

    @logged_operation
    def export_quant_params_to_aimet_format(
        self, encodings_dict: dict, module_name: str = None, verbose: bool = False,
        *, for_onnx: bool = True,
    ) -> dict:
        """Merge GRU-compatible public encodings, with ONNX IOFC parameters.

        Stage and compiler encodings share one direction-major bias record.
        Native checkpoints are available separately through export_quant_params().
        """
        if not self.is_calibrated():
            if self.use_quantization:
                raise RuntimeError("QuantLSTM must be calibrated before exporting encodings")
            return encodings_dict
        name = module_name if module_name is not None else getattr(self, "_module_name", "lstm")
        if getattr(self, "_rx_mixed_loaded", None):
            from aimet_common.rx_mixed_recurrent import export_loaded
            return export_loaded(self, encodings_dict, name)
        doc = self.export_quant_params()
        ops = doc["operators"]
        entry = {
            "is_LSTM": True,
            # Match GRU's single forward input/output records. These do not
            # enumerate ONNX ports. State grids remain scalar in each
            # direction's internal_ops (output for h, cell_state for c).
            "input": {"0": _aimet_encoding(ops["input"])},
            "output": {"0": _aimet_encoding(ops["output"])},
            "internal_ops": _internal_encodings(ops),
        }
        if "operators_reverse" in doc:
            entry["internal_ops_reverse"] = _internal_encodings(doc["operators_reverse"])
        if getattr(self, "_rx_disabled_points", None):
            from aimet_common.rx_mixed_recurrent import prune
            prune(entry, self._rx_disabled_points)
        params = {}
        for suffix, operators in (("weight_ih.weight", ("weight_ih",)),
                                  ("weight_hh.weight", ("weight_hh",)),
                                  ("bias", ("bias_ih", "bias_hh"))):
            if suffix == "bias" and not self.bias:
                continue
            params[f"{name}.{suffix}"] = _onnx_parameter_encoding(doc, operators)
        # schema_version=3 is the existing QuantGRU public encoding schema.
        # Validate packing before modifying the caller's dictionary.
        encodings_dict.setdefault("schema_version", 3)
        encodings_dict.setdefault("activation_encodings", {})[name] = entry
        encodings_dict.setdefault("param_encodings", {}).update(params)
        return encodings_dict

    @logged_operation
    def load_quant_params_from_aimet_format(
        self, encodings_dict: dict, module_name: str = None, verbose: bool = False
    ) -> bool:
        """Restore from the same activation/parameter containers used by GRU.

        ONNX parameters are represented per channel, including expanded tensor
        and gate grids. Execution settings remain properties of the target
        module; they are not added to compiler encodings.
        """
        name = module_name if module_name is not None else getattr(self, "_module_name", "lstm")
        entry = encodings_dict.get("activation_encodings", {}).get(name)
        if entry is None:
            return False
        if not isinstance(entry, dict) or entry.get("is_LSTM") is not True:
            raise ValueError(f"Expected LSTM activation encodings: {name}")
        params = encodings_dict.get("param_encodings", {})
        if any(f"{name}.{role}" in params for role in ("bias_ih", "bias_hh")):
            raise ValueError(f"{name}: expected one packed .bias encoding")
        required = set(self.get_quant_config()["operators"]) - _PARAMETER_OPERATORS
        if getattr(self, "_rx_disabled_points", None):
            from aimet_common.rx_mixed_recurrent import restore
            return restore(self, encodings_dict, name, "LSTM")
        directions = 2 if self.bidirectional else 1
        if not self.bidirectional and "internal_ops_reverse" in entry:
            raise ValueError(f"Unexpected reverse LSTM encodings: {name}")
        operators = []
        for field in ("internal_ops", "internal_ops_reverse")[:directions]:
            internal = entry.get(field)
            if not isinstance(internal, dict) or set(internal) != required:
                raise ValueError(f"Missing or unexpected LSTM internal encodings: {name}.{field}")
            values = {}
            for operator, operation in internal.items():
                records = operation.get("output") if isinstance(operation, dict) else None
                if not isinstance(records, list) or len(records) != 1:
                    raise ValueError(f"Expected one internal encoding: {name}.{field}.{operator}")
                values[operator] = _native_encoding(records[0], f"{name}.{field}.{operator}")
            operators.append(values)
        groups = [("weight_ih.weight", ("weight_ih",)), ("weight_hh.weight", ("weight_hh",))]
        if self.bias:
            groups.append(("bias", ("bias_ih", "bias_hh")))
        for suffix, names in groups:
            key = f"{name}.{suffix}"
            if key not in params:
                raise ValueError(f"Missing LSTM parameter encoding: {key}")
            unpacked = _unpack_parameter(params[key], names, self.hidden_size, directions, key)
            for values, parameters in zip(operators, unpacked):
                for role, encoding in parameters.items():
                    granularity = self.get_quant_config(role)["granularity"]
                    if granularity == "per_channel":
                        continue
                    span = self.hidden_size * (4 if granularity == "per_tensor" else 1)
                    for field in _ENCODING_FIELDS:
                        rows = encoding[field]
                        if any(v != rows[i // span * span] for i, v in enumerate(rows)):
                            raise ValueError(f"{name}.{role} 的 {field} 与配置的 granularity 不一致。")
                    encoding["enc_type"] = granularity.upper()
                values.update(parameters)
        scales = [scale for values in operators for encoding in values.values()
                  for scale in (encoding["scale"] if isinstance(encoding["scale"], list)
                                else [encoding["scale"]])]
        pot2 = all(isinstance(scale, (int, float)) and scale > 0
                   and math.isfinite(scale) and math.frexp(scale)[0] == 0.5 for scale in scales)
        scale_mode = "pot2" if pot2 else "affine"
        # Construct a native document only in memory for the existing audited
        # loader. This metadata is never written into RX/compiler encodings.
        document = {
            "schema_version": 1,
            "model_info": {"input_size": self.input_size, "hidden_size": self.hidden_size,
                           "bias": self.bias, "batch_first": self.batch_first,
                           "bidirectional": self.bidirectional, "use_pot2_scale": pot2},
            "execution_metadata": {"carrier": "cuda_fp32_qcarrier",
                                   "activation_mode": "real_sigmoid_tanh",
                                   "cublas_math_mode": self.cublas_math_mode,
                                   "standard_scale_mode": scale_mode,
                                   # 公共编码没有策略来源；保留接收模块的执行配置，
                                   # 避免 round 网格导入后被默认 cover_range 覆盖。
                                   "po2_method": self.po2_method,
                                   "po2_tolerance": self.po2_tolerance},
            "operators": operators[0],
        }
        if self.bidirectional:
            document["operators_reverse"] = operators[1]
        for kind in ("input", "output"):
            port = entry.get(kind)
            if isinstance(port, dict) and set(port) == {"0"}:
                record = port["0"]
            elif isinstance(port, list) and len(port) == 1:
                record = port[0]
            else:
                raise ValueError(f"Expected one LSTM {kind} encoding: {name}")
            if _native_encoding(record, f"{name}.{kind}") != operators[0][kind]:
                raise ValueError(f"LSTM input/output encodings disagree with internal grids: {name}")
        self.load_quant_params(document)
        return True


def normalize_quant_lstm_onnx(onnx_path) -> None:
    """Align standard ONNX LSTM node/initializer names with exported encodings.

    The caller must have assigned PyTorch module paths to ONNX nodes. Shared
    constants are cloned so other consumers retain their original inputs.
    """
    import onnx

    graph = onnx.load(onnx_path)
    initializers = {item.name: item for item in graph.graph.initializer}
    nodes = [node for node in graph.graph.node if node.op_type == "LSTM"]
    seen = set()
    replaced = set()
    for node in nodes:
        name = node.name.split("#", 1)[0]
        if name in seen:
            raise RuntimeError(f"Expected one ONNX LSTM for {name!r}")
        seen.add(name)
        for other in graph.graph.node:
            if other is not node and other.name == name:
                other.name = name + "#" + other.op_type
        node.name = name
        for index, suffix in ((1, "weight_ih.weight"), (2, "weight_hh.weight"), (3, "bias")):
            if index >= len(node.input) or not node.input[index]:
                continue
            old_name = node.input[index]
            new_name = f"{name}.{suffix}"
            if old_name == new_name:
                continue
            if old_name not in initializers:
                raise RuntimeError(f"ONNX LSTM parameter is not a constant initializer: {old_name}")
            if new_name in initializers:
                raise RuntimeError(f"ONNX LSTM initializer name collision: {new_name}")
            copied = deepcopy(initializers[old_name])
            copied.name = new_name
            graph.graph.initializer.append(copied)
            initializers[new_name] = copied
            node.input[index] = new_name
            replaced.add(old_name)
    # Remove only replaced, unused constants. Other ONNX graph data stays intact.
    def input_names(subgraph):
        for current in subgraph.node:
            yield from current.input
            for attribute in current.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    yield from input_names(attribute.g)
                elif attribute.type == onnx.AttributeProto.GRAPHS:
                    for nested in attribute.graphs:
                        yield from input_names(nested)

    used = set(input_names(graph.graph))
    used.update(value.name for value in graph.graph.output)
    used.update(value.name for value in graph.graph.input)
    for item in list(graph.graph.initializer):
        if item.name not in used and item.name in replaced:
            graph.graph.initializer.remove(item)
    onnx.checker.check_model(graph)
    onnx.save(graph, onnx_path)
