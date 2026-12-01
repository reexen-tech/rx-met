"""LSTM Po2 policy must affect native calibration, reconfiguration and checkpoint reuse."""
import copy
import json
import math
import pickle
import unittest

import torch
from quant_lstm import QuantLSTM
import _quant_lstm

_DEVICE = "cuda" if getattr(_quant_lstm, "supports_cuda", True) else "cpu"


def _calibrate(module, values):
    module.eval()
    with torch.no_grad(), module.calibration_context():
        module(values)
    return module


def _make(*, mode="affine", method="cover_range", tolerance=0.02,
          calibration="minmax", bidirectional=False, device=_DEVICE):
    torch.manual_seed(321)
    module = QuantLSTM(3, 2, bidirectional=bidirectional, device=device,
                       calibration_method=calibration, quant_config={
        "schema_version": 1, "scale_mode": mode,
        "po2_method": method, "po2_tolerance": tolerance})
    values = torch.linspace(-0.509, 0.509, 24, device=device).reshape(4, 2, 3)
    return _calibrate(module, values), values


class TestLstmPo2Api(unittest.TestCase):
    def test_configuration_precalibration_and_validation(self):
        module = QuantLSTM(3, 2)
        module.load_bitwidth_config({"LSTM_config": {"quant_config": {
            "schema_version": 1, "po2_method": "round", "po2_tolerance": 0}}})
        module.enable_po2()
        self.assertEqual((module.po2_method, module.po2_tolerance), ("round", 0))
        self.assertEqual(module.get_quant_config()["scale_mode"], "pot2")
        before = module.get_quant_config()
        for method, tolerance in (("floor", 0), (None, -1), (None, math.inf),
                                  (None, math.nan), (None, True), ([], 0)):
            with self.subTest(method=method, tolerance=tolerance):
                with self.assertRaises(ValueError):
                    module.enable_po2(method, tolerance)
                self.assertEqual(module.get_quant_config(), before)
        for field, value in (("po2_method", "floor"), ("po2_tolerance", True),
                             ("po2_tolerance", "0.1"), ("po2_tolerance", -1)):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                QuantLSTM(3, 2, quant_config={"schema_version": 1, field: value})

    def test_tolerance_and_round_change_real_native_scale(self):
        for device in (_DEVICE,):
            with self.subTest(device=device):
                ordinary, values = _make(mode="pot2", device=device)
                strict, _ = _make(mode="pot2", tolerance=0, device=device)
                rounded, _ = _make(mode="pot2", method="round", tolerance=0, device=device)
                get_scale = lambda m: m.export_quant_params()["operators"]["input"]["scale"]
                self.assertEqual(get_scale(ordinary), 2.0 ** -8)
                self.assertEqual(get_scale(strict), 2.0 ** -7)
                self.assertEqual(get_scale(rounded), 2.0 ** -8)
                ordinary.enable_po2(tolerance=0)
                self.assertEqual(ordinary.export_quant_params(), strict.export_quant_params())
                ordinary.enable_po2(method="round", tolerance=0)
                self.assertEqual(ordinary.export_quant_params(), rounded.export_quant_params())
                for module in (ordinary, strict, rounded):
                    module.use_quantization = True
                    with torch.no_grad():
                        self.assertTrue(torch.isfinite(module(values)[0]).all())

    def test_native_and_post_calibration_conversion_share_all_grids(self):
        # 必须覆盖全部方向、校准方法和量化点，而非只断言配置字段被写入。
        for calibration in ("minmax", "sqnr", "percentile"):
            for bidirectional in (False, True):
                for method, tolerance in (("cover_range", 0), ("cover_range", 0.02), ("round", 0)):
                    with self.subTest(calibration=calibration, bidirectional=bidirectional,
                                      method=method, tolerance=tolerance):
                        source, values = _make(calibration=calibration, bidirectional=bidirectional)
                        native, _ = _make(mode="pot2", method=method, tolerance=tolerance,
                                          calibration=calibration, bidirectional=bidirectional)
                        source.enable_po2(method, tolerance)
                        self.assertEqual(source.export_quant_params(), native.export_quant_params())
                        source.use_quantization = native.use_quantization = True
                        with torch.no_grad():
                            torch.testing.assert_close(source(values), native(values), rtol=0, atol=0)

    def test_custom_policy_matches_asymmetric_native_zero_points(self):
        for calibration in ("minmax", "sqnr", "percentile"):
            for method in ("cover_range", "round"):
                with self.subTest(calibration=calibration, method=method):
                    config = {"schema_version": 1, "po2_method": method, "po2_tolerance": 0,
                              "operators": {"input": {"is_symmetric": False}}}
                    affine = QuantLSTM(1, 1, device=_DEVICE, calibration_method=calibration,
                                       quant_config=config)
                    native = QuantLSTM(1, 1, device=_DEVICE, calibration_method=calibration,
                                       quant_config=dict(config, scale_mode="pot2"))
                    native.load_state_dict(affine.state_dict())
                    values = torch.tensor([-1., 9.], device=_DEVICE).reshape(2, 1, 1)
                    _calibrate(affine, values)
                    _calibrate(native, values)
                    affine.enable_po2()
                    self.assertEqual(affine.export_quant_params(), native.export_quant_params())

    def test_native_float32_tolerance_boundary_matches_post_conversion(self):
        # .505 的范围接近 1.01；FP64 重建可把严格 <.01 的结果翻到另一侧。
        modules = []
        values = torch.tensor([-0.505, 0.505], device=_DEVICE).reshape(2, 1, 1)
        for mode in ("affine", "pot2"):
            torch.manual_seed(17)
            module = QuantLSTM(1, 1, device=_DEVICE, quant_config={
                "schema_version": 1, "scale_mode": mode,
                "po2_method": "cover_range", "po2_tolerance": 0.01})
            with torch.no_grad():
                module.weight_ih_l0.fill_(0.505)
                module.weight_hh_l0.fill_(0.505)
            modules.append(_calibrate(module, values))
        modules[0].enable_po2()
        self.assertEqual(modules[0].export_quant_params(), modules[1].export_quant_params())
        encoding = modules[0].export_quant_params()["operators"]
        self.assertEqual(encoding["input"]["scale"], 2.0 ** -8)
        self.assertEqual(encoding["weight_ih"]["scale"], [2.0 ** -8] * 4)

    def test_high_bitwidth_bias_matches_native_headroom_before_float32_rounding(self):
        for bits in (8, 16, 25, 26, 32):
            for granularity in ("per_tensor", "per_gate", "per_channel"):
                with self.subTest(bits=bits, granularity=granularity):
                    config = {"schema_version": 1, "po2_method": "round", "po2_tolerance": 0,
                              "operators": {name: {"bitwidth": bits, "granularity": granularity}
                                            for name in ("bias_ih", "bias_hh")}}
                    values = torch.tensor([-0.5, 0.5], device=_DEVICE).reshape(2, 1, 1)
                    modules = []
                    for mode in ("affine", "pot2"):
                        torch.manual_seed(31)
                        module = QuantLSTM(1, 2, device=_DEVICE,
                                           quant_config=dict(config, scale_mode=mode))
                        with torch.no_grad():
                            module.bias_ih_l0.fill_(0.5)
                            module.bias_hh_l0.zero_()
                        modules.append(_calibrate(module, values))
                    modules[0].enable_po2()
                    actual, expected = (m.export_quant_params() for m in modules)
                    self.assertEqual(actual, expected)
                    # INT26/32 affine scale 舍入到 2^-(bits-1)，native 安全网格应大一档。
                    self.assertEqual(actual["operators"]["bias_ih"]["scale"],
                                     [2.0 ** -(bits - 2)] * 8)
                    for name in ("bias_ih", "bias_hh"):
                        self.assertTrue(actual["operators"][name]["symmetric"])
                        self.assertEqual(actual["operators"][name]["zero_point"], [0] * 8)

    def test_high_bitwidth_bias_uses_retained_ranges_after_parameter_updates(self):
        values = torch.tensor([-0.5, 0.5], device=_DEVICE).reshape(2, 1, 1)
        edge = torch.tensor(0.5, device=_DEVICE)
        profile = torch.stack((edge, -edge, edge * 0, edge * 0, edge / 2, edge / 2,
                               torch.nextafter(edge, edge * 0),
                               torch.nextafter(edge, edge + 1)))
        for calibration in ("minmax", "sqnr", "percentile"):
            for granularity in ("per_gate", "per_channel"):
                with self.subTest(calibration=calibration, granularity=granularity):
                    config = {"schema_version": 1, "po2_method": "round", "po2_tolerance": 0,
                              "operators": {name: {"bitwidth": 32, "granularity": granularity}
                                            for name in ("bias_ih", "bias_hh")}}
                    modules = []
                    for mode in ("affine", "pot2"):
                        torch.manual_seed(29)
                        module = QuantLSTM(1, 2, device=_DEVICE, bidirectional=True,
                                           calibration_method=calibration,
                                           quant_config=dict(config, scale_mode=mode))
                        with torch.no_grad():
                            for name, parameter in module.named_parameters():
                                if name.startswith("bias"):
                                    parameter.copy_(profile)
                        modules.append(_calibrate(module, values))
                    source, native = modules
                    expected = native.export_quant_params()
                    # 模拟 QAT 修改主权重；重新应用策略应复用校准来源而非当前参数。
                    source = copy.deepcopy(source)
                    with torch.no_grad():
                        for name, parameter in source.named_parameters():
                            if name.startswith("bias"):
                                parameter.zero_()
                    source.enable_po2()
                    self.assertEqual(source.export_quant_params(), expected)
                    native.enable_po2("cover_range", 0.02)
                    native.enable_po2("round", 0)
                    self.assertEqual(native.export_quant_params(), expected)

    def test_public_encoding_import_preserves_target_po2_policy(self):
        source, values = _make(mode="pot2", method="round", tolerance=0.125,
                               bidirectional=True)
        public = source.export_quant_params_to_aimet_format({}, module_name="lstm")
        self.assertNotIn("po2_method", json.dumps(public))
        self.assertNotIn("po2_tolerance", json.dumps(public))
        target = QuantLSTM(3, 2, device=_DEVICE, bidirectional=True, quant_config={
            "schema_version": 1, "po2_method": "round", "po2_tolerance": 0.125}).eval()
        target.load_state_dict(source.state_dict())
        self.assertTrue(target.load_quant_params_from_aimet_format(public, module_name="lstm"))
        self.assertEqual((target.po2_method, target.po2_tolerance), ("round", 0.125))
        before = target.export_quant_params()
        target.validate_po2("round", 0.125)
        target.enable_po2("round", 0.125)
        self.assertEqual(target.export_quant_params(), before)
        source.use_quantization = target.use_quantization = True
        with torch.no_grad():
            torch.testing.assert_close(source(values), target(values), rtol=0, atol=0)

    def test_reconfiguration_uses_source_and_survives_pickle(self):
        module, _ = _make(mode="pot2", bidirectional=True)
        expected = module.export_quant_params()
        for clone in (copy.deepcopy(module), pickle.loads(pickle.dumps(module))):
            before = clone.export_quant_params()
            clone.validate_po2("round", 0)
            self.assertEqual(clone.export_quant_params(), before)
            clone.enable_po2("cover_range", 0)
            clone.enable_po2("round", 0)
            clone.enable_pot2("cover_range", 0.02)
            self.assertEqual(clone.export_quant_params(), expected)
            clone.set_quant_params_locked(True)
            clone.enable_po2()
            with self.assertRaisesRegex(RuntimeError, "locked"):
                clone.validate_po2(tolerance=0)
            with self.assertRaisesRegex(RuntimeError, "locked"):
                clone.enable_po2(method="round")
            self.assertEqual(clone.export_quant_params(), expected)

    def test_native_file_preserves_policy_but_requires_source_to_reconfigure(self):
        module, values = _make(mode="pot2", method="round", tolerance=0.1, bidirectional=True)
        document = module.export_quant_params()
        fresh = QuantLSTM(3, 2, bidirectional=True, device=_DEVICE).eval()
        fresh.load_state_dict(module.state_dict())
        fresh.load_quant_params(document)
        self.assertEqual((fresh.po2_method, fresh.po2_tolerance), ("round", 0.1))
        self.assertEqual(document, fresh.export_quant_params())
        fresh.enable_po2()  # Same policy is safe without original statistics.
        with self.assertRaisesRegex(RuntimeError, "recalibrate"):
            fresh.enable_po2("cover_range", 0)
        self.assertEqual(document, fresh.export_quant_params())
        fresh = _calibrate(fresh, values)
        fresh.enable_po2("cover_range", 0)
        self.assertEqual(fresh.po2_tolerance, 0)

    def test_legacy_checkpoint_can_start_new_calibration(self):
        module = QuantLSTM(1, 1, device=_DEVICE).eval()
        state = module.__getstate__()
        old_config = json.loads(state["_resolved_config_json"])
        old_config.pop("po2_method")
        old_config.pop("po2_tolerance")
        state["_resolved_config_json"] = json.dumps(old_config, indent=2) + "\n"
        state.pop("_po2_affine_operators")
        restored = QuantLSTM.__new__(QuantLSTM)
        restored.__setstate__(state)
        self.assertEqual((restored.po2_method, restored.po2_tolerance), ("cover_range", 0.02))
        _calibrate(restored, torch.ones(2, 1, 1, device=_DEVICE))
        restored.enable_po2(tolerance=0)
        self.assertTrue(restored.is_calibrated())

    def test_legacy_documents_and_affine_import_remain_supported(self):
        module, _ = _make()
        doc = module.export_quant_params()
        doc["execution_metadata"].pop("po2_method")
        doc["execution_metadata"].pop("po2_tolerance")
        restored = QuantLSTM(3, 2, device=_DEVICE).eval()
        restored.load_quant_params(doc)
        self.assertEqual((restored.po2_method, restored.po2_tolerance), ("cover_range", 0.02))
        restored.enable_po2("round", 0)
        self.assertEqual(restored.po2_method, "round")

    @unittest.skipUnless(_DEVICE == "cuda" and torch.cuda.is_available(), "CUDA is required for QAT")
    def test_custom_native_policy_supports_qat_backward(self):
        module, values = _make(mode="pot2", method="round", tolerance=0, device="cuda")
        module.use_quantization = True
        module.train()
        output, _ = module(values)
        output.square().mean().backward()
        for parameter in module.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
