"""Whole-model PTQ ordering and transaction shared by both RX frontends."""

from contextlib import ExitStack
from copy import deepcopy
from itertools import chain

from .rx_config import effective_config, quantization_config_hint
from .rx_division import calibration_samples
from .run_context import get_run, logged_operation
from .rx_report import log_quantization_report, operator_snapshot


def _restore_native(module, state, po2_enabled):
    # Both native operators replace their grids. GRU also mutates a C++ config in place.
    module.__dict__.clear()
    module.__dict__.update(state)
    if hasattr(module, "_set_po2_policy"):
        module._bitwidth_config.usePOT2_ = po2_enabled
        module._set_po2_policy(module.po2_method, module.po2_tolerance)


def _snapshot_native(modules):
    from .rx_native_grids import locked
    return [(m, m.__dict__.copy(), getattr(m, "use_po2_scale", None))
            for m in modules if m.use_quantization and not locked(m)]


def _reset_native(states):
    for module, state, po2_enabled in states:
        locked = getattr(module, "quant_params_locked", None)
        if not (locked() if locked else module._quant_params_locked):
            _restore_native(module, state, po2_enabled)


def check_exportable(sim):
    if getattr(sim, "_rx_calibration_incomplete", False):
        raise RuntimeError("上次整模型校准未完成，请重新运行 compute_encodings 后再导出。")


def _batch_size(sample):
    """Infer a leading batch axis only when all non-scalar inputs agree."""
    if isinstance(sample, dict):
        values = sample.values()
    elif isinstance(sample, tuple):
        values = sample
    else:
        values = (sample,)
    shapes = [value.shape for value in values if getattr(value, "ndim", 0)]
    if not shapes or not any(len(shape) > 1 for shape in shapes):
        return None
    sizes = {int(shape[0]) for shape in shapes}
    return sizes.pop() if len(sizes) == 1 else None


def _count_inputs(samples, counts):
    for sample in samples:
        size = _batch_size(sample)
        counts["batches"] += 1
        if size is None:
            counts["samples"] = None
        elif counts["samples"] is not None:
            counts["samples"] += size
        yield sample


def _config_summary(rules, config, activation_bw, weight_bw):
    """Describe global defaults before per-type and per-node overrides."""
    base = rules.base_path
    if base == "JSON1":
        base = "内存配置" if rules.base else "内置规则"
    nodes = rules.node_path
    if nodes == "JSON2":
        nodes = "内存配置" if rules.nodes else "未使用"

    activations = rules.defaults["activations"]
    weight = rules.defaults["params"].get("weight", {})

    def width(settings, prefix, default):
        if settings.get(f"is_{prefix}quantized") is False:
            return "关闭"
        return f'{settings.get(prefix + "bitwidth", default)} 位'

    def group(name):
        return {True: "开启", False: "关闭", None: "继承"}[rules.op_groups.get(name)]

    calibration = config["calibration"]
    method = calibration["method"]
    if method == "percentile":
        method += f' ({calibration["percentile_value"]}%)'
    power = config["power_of_2"]
    bias = config["bias_alignment"]
    po2 = f'开启 ({power["method"]})' if power["enabled"] else "关闭"
    alignment = f'开启 ({bias["bitwidth"]} 位)' if bias["enabled"] else "关闭"
    return (
        f"量化配置 | JSON1: {base}\n"
        f"节点覆盖 | JSON2: {nodes}\n"
        f"全局默认 | 激活输入 {width(activations, 'input_', activation_bw)} | "
        f"激活输出 {width(activations, 'output_', activation_bw)} | "
        f"权重 {width(weight, '', weight_bw)} | TE {group('TE')} | VE {group('VE')}\n"
        f"整网策略 | 校准 {method} | Po2 {po2} | bias 对齐 {alignment}"
    )


class Workflow:
    division_guard = None

    def __init__(self, sim, model):
        self.sim = sim
        self.model = model

    @logged_operation(owner_attr="sim")
    def compute(self, calibration_data, *, on_stage_end=None, **options):
        # A policy override can change the native bias format before calibration.
        # Restore the last usable grids as well as the in-place GRU config on failure.
        with ExitStack() as rollback:
            previous = _snapshot_native(self.native_modules())
            for module, _, _ in previous:
                config = getattr(module, "_bitwidth_config", None)
                if config is not None:
                    for prefix in ("bw_", "br_"):
                        for field in ("", "symmetric_", "unsigned_", "granularity_"):
                            key = prefix + field
                            rollback.callback(setattr, config, key, getattr(config, key))
            rollback.callback(_reset_native, previous)
            with calibration_samples(self.sim, self.division_guard, whole_model=True) as samples:
                def check_stage(stage, sim):
                    samples.validate(stage, remember=on_stage_end is not None)
                    if on_stage_end is not None:
                        with samples.guard.observe_validation():
                            on_stage_end(stage, sim)

                report = self._compute(calibration_data,
                                       on_stage_end=check_stage if samples is not None else on_stage_end,
                                       **options)
            rollback.pop_all()
            return report

    def _compute(self, calibration_data, *, on_stage_end=None, **options):
        sim = self.sim
        run = get_run()
        rules = self.model._rx_quantization_rules
        config = effective_config(rules, **sim._rx_calibration, **options)
        run.message(_config_summary(rules, config, *self.constructor_widths()))
        rules.log_check()
        power, bias = config["power_of_2"], config["bias_alignment"]
        po2, align = power["enabled"], bias["enabled"]
        stages = []
        report = dict(effective_config=config, stages=stages, po2=None, bias_align=None)

        def stage(name, enabled=True):
            stages.append(dict(name=name, status="completed" if enabled else "skipped",
                               reason=None if enabled else f"defaults.{name}.enabled=false"))

        counts = report["calibration"] = {"batches": 0, "samples": 0}
        with run.step("calibration", "整模型校准") as calibration:
            calibration["counts"] = counts
            if align:
                self.preflight()
            samples = iter(calibration_data)
            try:
                first = next(samples)
            except StopIteration:
                raise ValueError("校准数据为空，请至少提供一个模型输入。") from None

            self.reset_bias()
            _reset_native(getattr(sim, "_rx_before_native_po2", ()))
            sim._rx_before_native_po2 = ()
            sim._rx_calibration_incomplete = True
            sim._rx_effective_config = None
            try:
                from .rx_recurrent_config import apply_bias_policy
                for module in self.native_modules():
                    apply_bias_policy(module, bias)
                self.calibrate(_count_inputs(chain((first,), samples), counts))
                self.validate()
            except Exception:
                # An incomplete grid must not obscure the original calibration error.
                try:
                    log_quantization_report(sim, "calibration_failed", workflow=report)
                except Exception as error:
                    run.message(f"无法记录中断时的量化状态：{error}", console=False)
                raise
            count = counts["samples"] if counts["samples"] is not None else "无法从输入形状推断"
            run.message(f"校准样本 {count} | 前向批次 {counts['batches']}")
        stage("calibration")
        calibrated = operator_snapshot(sim) if po2 or align else None
        converted = None
        with ExitStack() as rollback:
            native = []
            if po2:
                self.check_frozen()
                native = _snapshot_native(self.native_modules())
                rollback.callback(_reset_native, native)
                self.snapshot(rollback)
            if align:
                self.save_bias()
                rollback.callback(self.reset_bias)
            if po2 and on_stage_end is not None:
                try:
                    if align:
                        report["ptq_bias_align"] = self.align(bias["bitwidth"])
                    with run.step("evaluate_ptq", "评估回调 PTQ"):
                        on_stage_end("ptq", sim)
                finally:
                    if align:
                        self.restore_bias()
            if po2:
                with run.step("power_of_2", "Power-of-2 转换"):
                    report["po2"] = self.convert(power["method"], power["tolerance"])
                    if not report["po2"]["all_power_of_2"]:
                        raise RuntimeError(f"Po2 转换校验失败，请检查{quantization_config_hint(self.model)}"
                                           "中的 defaults.power_of_2.method 和 tolerance。")
            stage("power_of_2", po2)
            if po2 and align:
                converted = operator_snapshot(sim)
            if align:
                with run.step("bias_alignment", "普通层 bias 对齐"):
                    report["bias_align"] = self.align(bias["bitwidth"])
            stage("bias_alignment", align)
            self.validate()
            if on_stage_end is not None:
                name = "po2" if po2 else "ptq"
                with run.step("evaluate_" + name, "评估回调 " + ("Po2" if po2 else "PTQ")):
                    on_stage_end(name, sim)
            rollback.pop_all()
        sim._rx_before_native_po2 = native
        sim._rx_effective_config = deepcopy(config)
        sim._rx_calibration_incomplete = False
        log_quantization_report(sim, "compute_encodings", workflow=report,
                                calibrated=calibrated, converted=converted)
        return report

    def reset_bias(self):
        if getattr(self.sim, "_rx_before_alignment", None):
            self.restore_bias()
            self.sim._rx_before_alignment = None
