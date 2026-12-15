"""ONNX whole-model PTQ on the normalized RX graph."""

from aimet_common.defs import QuantizationDataType
from aimet_common.rx_config import quantization_config_hint
from aimet_common.rx_workflow import Workflow, check_exportable
from .rx_ptq import apply_node_override_config, create_onnx_ptq_sim, export_onnx_json as _export
from .rx_ptq import po2
from .rx_ptq.validation import validate_quantizer_state

__all__ = ["QuantizationSimModel", "apply_node_override_config", "compute_encodings", "export_onnx_json"]


def QuantizationSimModel(model, dummy_input, *, base_config_file=None, **kwargs):
    return create_onnx_ptq_sim(model, dummy_input, base_config_file=base_config_file, **kwargs)


def export_onnx_json(sim, output_dir, filename_prefix):
    check_exportable(sim)
    return _export(sim, sim._rx_normalized_model, output_dir, filename_prefix)


def _grid(q):
    return (q, q.bitwidth, q.signed, q.use_symmetric_encodings, q.use_strict_symmetric,
            q.get_encodings())


def _restore(q, width, signed, symmetric, strict, encodings):
    if not q.is_encoding_frozen():
        q.use_strict_symmetric = False
        q.set_bitwidth(width)
        q.signed = signed
        q.use_symmetric_encodings = symmetric
        q.use_strict_symmetric = strict
        q.load_encodings(encodings)


class _OnnxWorkflow(Workflow):
    def preflight(self):
        candidates, _ = po2._bias_alignment_candidates(self.sim, (), calibrated=False)
        for op, _, q, _, _ in candidates:
            if q.is_encoding_frozen():
                raise ValueError(f"{op.name} 的 bias 网格已冻结，请解锁或在{quantization_config_hint(self.sim)}"
                                 "中关闭 defaults.bias_alignment.enabled。")

    def calibrate(self, samples):
        modes = [(q, q.op_mode) for q in self.sim.qc_quantize_op_dict.values() if q.enabled]
        try:
            self.sim.compute_encodings(samples)
        except BaseException:
            for q, mode in modes:
                q.op_mode = mode
            raise

    def validate(self):
        try:
            validate_quantizer_state(self.sim)
        except (RuntimeError, ValueError) as error:
            raise type(error)(f"量化网格无效，请检查{quantization_config_hint(self.sim)}的量化开关"
                              f"并重新完整校准。{error}") from error

    def native_modules(self):
        return (a.module for a in getattr(self.sim, "_rx_native_recurrent", {}).values())

    def _quantizers(self):
        seen = set()
        for name, q in self.sim.qc_quantize_op_dict.items():
            if q.enabled and q.data_type == QuantizationDataType.int and id(q) not in seen:
                seen.add(id(q))
                yield name, q

    def check_frozen(self):
        for name, q in self._quantizers():
            if q.is_encoding_frozen():
                raise ValueError(f"{name} 已冻结，请解锁或在{quantization_config_hint(self.sim)}"
                                 "中关闭 defaults.power_of_2.enabled。")

    def snapshot(self, stack):
        for _, q in self._quantizers():
            stack.callback(_restore, *_grid(q))
        for key in ("_rx_expected_quantizers", "_rx_expected_native_recurrent"):
            if hasattr(self.sim, key):
                stack.callback(setattr, self.sim, key, getattr(self.sim, key))
            else:
                stack.callback(self.sim.__dict__.pop, key, None)

    def save_bias(self):
        candidates, _ = po2._bias_alignment_candidates(self.sim, ())
        self.sim._rx_before_alignment = [_grid(q) for q in dict.fromkeys(c[2] for c in candidates)]

    def restore_bias(self):
        for state in self.sim._rx_before_alignment:
            _restore(*state)

    def align(self, width):
        return po2.align_onnx_bias_scale(self.sim, bias_bitwidth=width)

    def convert(self, method, tolerance):
        return po2.apply_power_of_2_workflow(self.sim, method, tolerance,
                                             align_bias_scale=False, verbose=False)


def compute_encodings(sim, calibration_data, *, on_stage_end=None, **options):
    """Calibrate once on input dictionaries and apply the resolved JSON1 policy."""
    return _OnnxWorkflow(sim, sim).compute(calibration_data, on_stage_end=on_stage_end, **options)
