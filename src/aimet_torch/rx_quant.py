"""PyTorch whole-model PTQ. The returned simulator also supports QAT."""

from pathlib import Path

import torch

from aimet_common.rx_config import require_base_config, quantization_config_hint
from aimet_common.rx_workflow import Workflow, check_exportable
from aimet_common.run_context import logged_operation
from aimet_torch import utils_rx
from aimet_torch.native_recurrent import validate_native_po2_targets
from aimet_torch.power_of_2_quantization import named_generic_quantizers
from aimet_torch.rx_export.export_onnx_json import export_onnx_json as _export
from aimet_torch.v2 import nn, quantsim
from .rx_grids import frozen as _frozen, sync_native, verify_grids
from .rx_division import DivisionGuard, record_feeds


@logged_operation(capture_config=False, step=("create_sim", "创建 PyTorch QuantSim"), model_init=True)
def QuantizationSimModel(model, dummy_input, *, base_config_file=None, node_override_config_file=None,
                         config_file=None, **kwargs):
    """Create a QuantSim from a required JSON1 file and optional JSON2 node overrides."""
    base = require_base_config(base_config_file, config_file)
    sim = quantsim.QuantizationSimModel(
        model, dummy_input, config_file=base, node_override_config_file=node_override_config_file,
        _rx_whole_model=True, **kwargs,
    )
    sim._rx_export_input = dummy_input
    return sim


def apply_node_override_config(sim, node_override_config_file, verbose=True):
    model = sim.model if isinstance(sim, quantsim.QuantizationSimModel) else sim
    return utils_rx.apply_node_override_config(model, node_override_config_file, verbose=verbose)


def export_onnx_json(sim, output_dir, filename_prefix, *, dummy_input_shape=None, opset=18):
    check_exportable(sim)
    verify_grids(sim.model)
    if dummy_input_shape is None:
        dummy_input_shape = sim._rx_export_input
    onnx, encodings = _export(sim, str(output_dir), filename_prefix, dummy_input_shape, opset)
    return {"onnx": Path(onnx), "encodings": Path(encodings)}


def _restore_grid(q, state, values):
    q.__dict__.clear()
    q.__dict__.update(state)
    with torch.no_grad():
        for param, value in values:
            param.copy_(value)


class _TorchWorkflow(Workflow):
    division_guard = DivisionGuard

    def constructor_widths(self):
        return self.model._rx_constructor_widths

    def preflight(self):
        utils_rx._bias_alignment_candidates(self.model, calibrated=False)

    def calibrate(self, samples):
        with record_feeds(self.sim), torch.no_grad(), nn.compute_encodings(self.model):
            for sample in samples:
                self.model(*(sample if isinstance(sample, tuple) else (sample,)))

    def native_modules(self):
        from .native_recurrent import named_native_recurrent
        return (m for _, m, _ in named_native_recurrent(self.model))

    def validate(self):
        validate_native_po2_targets(self.model)
        verify_grids(self.model)
        for name, q in named_generic_quantizers(self.model):
            if not q.is_initialized():
                raise RuntimeError(f"{name} 尚未校准，请检查{quantization_config_hint(self.model)}"
                                   "的量化开关并提供覆盖该节点的校准输入。")
            if hasattr(q, "get_scale"):
                scale = q.get_scale().detach()
                if not scale.numel() or not (torch.isfinite(scale) & (scale > 0)).all():
                    raise ValueError(f"{name} 的 scale 必须为有限正数，请检查校准样本。")

    def check_frozen(self):
        for name, q in named_generic_quantizers(self.model):
            if _frozen(q) and not torch.all(torch.frexp(q.get_scale().detach()).mantissa == 0.5):
                raise ValueError(f"{name} 已冻结，请解锁或在{quantization_config_hint(self.model)}"
                                 "中关闭 defaults.power_of_2.enabled。")

    def snapshot(self, stack):
        for q in dict.fromkeys(q for _, q in named_generic_quantizers(self.model)):
            # Po2 can replace min/max with scale/offset. Preserve original Parameters and aliases.
            state = q.__dict__.copy()
            for key in ("_parameters", "_initial_parameters", "_is_overwrite_allowed"):
                state[key] = state[key].copy()
            stack.callback(_restore_grid, q, state, [(p, p.detach().clone()) for p in q.parameters()])

    def save_bias(self):
        candidates, _ = utils_rx._bias_alignment_candidates(self.model)
        self.sim._rx_before_alignment = [(m, q) for _, m, _, _, q in candidates]

    def restore_bias(self):
        for m, q in self.sim._rx_before_alignment:
            current = m.param_quantizers["bias"]
            if not _frozen(current):
                m.param_quantizers["bias"] = q.to(m.bias.device)

    def align(self, width):
        return utils_rx.align_bias_scale(self.model, verbose=False, bias_bitwidth=width)

    def convert(self, method, tolerance):
        result = utils_rx.apply_power_of_2_workflow(self.model, method, tolerance,
                                                    align_bias_scale=False, verbose=False)
        sync_native(self.model)
        return result


def compute_encodings(sim, calibration_data, *, on_stage_end=None, **options):
    """Calibrate once on tensors or positional tuples and apply the resolved JSON1 policy."""
    return _TorchWorkflow(sim, sim.model).compute(calibration_data, on_stage_end=on_stage_end, **options)
