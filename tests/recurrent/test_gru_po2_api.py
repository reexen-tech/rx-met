"""GRU public PO2 names retain legacy configuration and checkpoint compatibility."""

import copy
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from quant_gru import QuantGRU, _CPU_ONLY, gru_ops


class TestPo2Api(unittest.TestCase):
    def test_constructor_and_legacy_aliases(self):
        self.assertFalse(QuantGRU(3, 4).use_po2_scale)
        for model in (
            QuantGRU(3, 4, use_po2_scale=True),
            QuantGRU(3, 4, use_pot2_scale=True),
            QuantGRU(3, 4, 1, True, False, 0.0, False, False, True),
            QuantGRU(3, 4, use_po2_scale=True, use_pot2_scale=True),
        ):
            self.assertTrue(model.use_po2_scale)
            self.assertTrue(model.use_pot2_scale)
            model.use_pot2_scale = False
            self.assertFalse(model.use_po2_scale)
            model.use_po2_scale = True
            self.assertTrue(model.use_pot2_scale)
            self.assertTrue(copy.deepcopy(model).use_po2_scale)

    def test_constructor_rejects_conflicting_aliases(self):
        for canonical, legacy in ((True, False), (False, True)):
            with self.subTest(canonical=canonical, legacy=legacy):
                with self.assertRaisesRegex(ValueError, "use_po2_scale and use_pot2_scale conflict"):
                    QuantGRU(3, 4, use_po2_scale=canonical, use_pot2_scale=legacy)

    def test_config_names_and_legacy_checkpoint(self):
        for field in ("use_po2_scale", "use_pot2_scale"):
            with self.subTest(field=field), TemporaryDirectory() as directory:
                path = Path(directory) / "config.json"
                path.write_text(json.dumps({"GRU_config": {"default_config": {field: True}}}))
                model = QuantGRU(3, 4)
                model.load_bitwidth_config(str(path))
                self.assertTrue(model.use_po2_scale)
                state = model.__getstate__()
                self.assertTrue(state["_bitwidth_config"]["usePOT2_"])
                restored = QuantGRU(3, 4)
                restored.__setstate__(state)
                self.assertTrue(restored.use_po2_scale)

    def test_config_rejects_conflicting_aliases_without_changing_mode(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"GRU_config": {"default_config": {
                "disable_quantization": False,
                "use_po2_scale": False,
                "use_pot2_scale": True,
            }}}))
            model = QuantGRU(3, 4)
            with self.assertRaisesRegex(ValueError, "use_po2_scale and use_pot2_scale conflict"):
                model.load_bitwidth_config(str(path))
            self.assertFalse(model.use_po2_scale)
            self.assertFalse(model.use_quantization)

    def test_methods_preserve_lock_behavior(self):
        for method in ("enable_po2", "enable_pot2"):
            with self.subTest(method=method):
                model = QuantGRU(3, 4)
                model.set_quant_params_locked(True)
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    getattr(model, method)()
                model.set_quant_params_locked(False)
                getattr(model, method)()
                self.assertTrue(model.use_po2_scale)
                model = QuantGRU(3, 4, use_po2_scale=True)
                model.set_quant_params_locked(True)
                getattr(model, method)()

    def test_policy_survives_constructor_config_and_serialization(self):
        model = QuantGRU(3, 4, po2_method="round", po2_tolerance=0.125)
        model.enable_po2()
        for restored in (copy.deepcopy(model), pickle.loads(pickle.dumps(model))):
            self.assertEqual((restored.po2_method, restored.po2_tolerance), ("round", 0.125))
            self.assertEqual(restored._bitwidth_config.pot_scale_method_, 0)
            self.assertEqual(restored._bitwidth_config.pot_scale_tolerance_, 0.125)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"GRU_config": {"default_config": {
                "po2_method": "cover_range", "po2_tolerance": 0.0,
            }}}))
            model.load_bitwidth_config(str(path))
            self.assertEqual((model.po2_method, model.po2_tolerance), ("cover_range", 0.0))
            self.assertTrue(model.use_po2_scale)
            self.assertEqual(model._bitwidth_config.pot_scale_method_, 1)
            self.assertEqual(model._bitwidth_config.pot_scale_tolerance_, 0.0)

    def test_old_checkpoint_uses_legacy_defaults(self):
        state = QuantGRU(3, 4).__getstate__()
        for name in ("_po2_method", "_po2_tolerance"):
            state.pop(name)
        for name in ("pot_scale_method_", "pot_scale_tolerance_"):
            state["_bitwidth_config"].pop(name)
        restored = QuantGRU(3, 4, po2_method="round", po2_tolerance=0.5)
        restored.__setstate__(state)
        self.assertEqual((restored.po2_method, restored.po2_tolerance), ("cover_range", 0.02))

    def test_invalid_policy_never_mutates_mode_or_configuration(self):
        for kwargs in ({"method": "floor"}, {"method": []}, {"tolerance": -1},
                       {"tolerance": float("nan")}, {"tolerance": float("inf")},
                       {"tolerance": True}, {"tolerance": "0.02"}):
            with self.subTest(kwargs=kwargs):
                model = QuantGRU(3, 4)
                with self.assertRaises(ValueError):
                    model.validate_po2(**kwargs)
                with self.assertRaises(ValueError):
                    model.enable_po2(**kwargs)
                self.assertFalse(model.use_po2_scale)
                self.assertEqual((model.po2_method, model.po2_tolerance), ("cover_range", 0.02))

    def test_locked_policy_is_idempotent_but_cannot_change(self):
        model = QuantGRU(3, 4, use_po2_scale=True)
        model.set_quant_params_locked(True)
        model.validate_po2("cover_range", 0.02)
        model.enable_po2("cover_range", 0.02)
        for kwargs in ({"method": "round"}, {"tolerance": 0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    model.validate_po2(**kwargs)
                with self.assertRaisesRegex(RuntimeError, "locked"):
                    model.enable_po2(**kwargs)
        self.assertEqual((model.po2_method, model.po2_tolerance), ("cover_range", 0.02))

    def check_unrepresentable_tolerance_preserves_state(self, tolerance):
        model = QuantGRU(3, 4, use_po2_scale=True)
        original_native = model._bitwidth_config.pot_scale_tolerance_
        for operation in (model.validate_po2, model.enable_po2):
            with self.assertRaisesRegex(ValueError, "float32"):
                operation(method="round", tolerance=tolerance)
            self.assertTrue(model.use_po2_scale)
            self.assertEqual((model.po2_method, model.po2_tolerance), ("cover_range", 0.02))
            self.assertEqual(model._bitwidth_config.pot_scale_method_, 1)
            self.assertEqual(model._bitwidth_config.pot_scale_tolerance_, original_native)

    def test_tolerance_overflow_is_rejected_without_mutation(self):
        self.check_unrepresentable_tolerance_preserves_state(1e100)

    def test_positive_tolerance_underflow_is_rejected_without_mutation(self):
        self.check_unrepresentable_tolerance_preserves_state(1e-100)

    def test_calibration_in_progress_rejects_changes_but_allows_same_policy(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                model = QuantGRU(3, 4, use_po2_scale=enabled)
                model.calibrating = True
                for operation in (model.validate_po2, model.enable_po2):
                    with self.assertRaisesRegex(RuntimeError, "during calibration"):
                        operation(tolerance=0)
                self.assertEqual(model.use_po2_scale, enabled)
                self.assertEqual((model.po2_method, model.po2_tolerance), ("cover_range", 0.02))
                if enabled:
                    model.validate_po2()
                    model.enable_po2()

    def test_uncalibrated_dirty_mode_keeps_idempotent_enable(self):
        model = QuantGRU(3, 4)
        model.use_po2_scale = True
        self.assertTrue(model._quant_params_dirty)
        model.validate_po2()
        model.enable_po2()
        self.assertTrue(model.use_po2_scale)
        self.assertIsNone(model.quant_params)

    def test_invalid_json_policy_does_not_enable_quantization(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({"GRU_config": {"default_config": {
                "disable_quantization": False, "use_po2_scale": True,
                "po2_method": "unknown", "po2_tolerance": 0,
            }}}))
            model = QuantGRU(3, 4)
            with self.assertRaises(ValueError):
                model.load_bitwidth_config(str(path))
            self.assertFalse(model.use_quantization)
            self.assertFalse(model.use_po2_scale)


@unittest.skipUnless(_CPU_ONLY or torch.cuda.is_available(), "native GRU device is required")
class TestPo2NativeCalibration(unittest.TestCase):
    def calibrated(self, *, bidirectional=False, method="minmax", weight=0.5,
                   before_calibration=False, tolerance=0.02):
        torch.manual_seed(17)
        device = "cpu" if _CPU_ONLY else "cuda"
        model = QuantGRU(3, 2, bidirectional=bidirectional,
                         po2_tolerance=tolerance).to(device).eval()
        model.calibration_method = method
        # 权重范围 ±0.5 对应跨度 1；容差 0 与 .02 应产生不同的 C++ Po2 网格。
        with torch.no_grad():
            model.weight_ih_l0.fill_(weight)
            if bidirectional:
                model.weight_ih_l0_reverse.fill_(weight)
        if before_calibration:
            model.enable_po2()
        values = torch.linspace(-0.5, 0.5, 30, device=device).reshape(5, 2, 3)
        model.calibrating = True
        with torch.no_grad():
            model(values)
        model.calibrating = False
        model.finalize_calibration()
        return model

    def weight_scales(self, model):
        result = list(model.quant_params.scale_W_)
        if model.bidirectional:
            result += list(model.quant_params_reverse.scale_W_)
        return result

    def input_scales(self, model):
        result = [model.quant_params.scale_x_]
        if model.bidirectional:
            result.append(model.quant_params_reverse.scale_x_)
        return result

    def test_tolerance_changes_native_scales_and_round_trip_reuses_original_statistics(self):
        for method in ("minmax", "sqnr", "percentile"):
            with self.subTest(method=method):
                model = self.calibrated(bidirectional=True, method=method)
                model.enable_po2(tolerance=0.02)
                # 输入分布覆盖 ±0.5，避免恒定权重触发直方图退化范围扩展影响期望值。
                tolerant = self.input_scales(model)
                self.assertEqual(tolerant, [2 ** -8] * 2)
                model.enable_po2(tolerance=0)
                strict = self.input_scales(model)
                self.assertEqual(strict, [2 ** -7] * 2)
                model.enable_po2(tolerance=0.02)
                self.assertEqual(self.input_scales(model), tolerant)

    def test_constructor_policy_is_used_when_enabled_before_calibration(self):
        model = self.calibrated(before_calibration=True, tolerance=0)
        self.assertEqual(self.weight_scales(model), [2 ** -7] * 6)

    def test_round_and_cover_range_change_actual_native_scales(self):
        model = self.calibrated(weight=0.625, bidirectional=True)
        model.enable_po2(method="cover_range", tolerance=0)
        self.assertEqual(self.weight_scales(model), [2 ** -7] * 12)
        model.enable_po2(method="round")
        self.assertEqual(self.weight_scales(model), [2 ** -8] * 12)

    def test_native_export_preserves_policy_and_missing_statistics_reject_change(self):
        model = self.calibrated(bidirectional=True)
        model.enable_po2(tolerance=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "encodings.json"
            model.export_quant_params(str(path))
            # 已校准的目标也必须清掉旧统计，防止导入后使用另一轮统计重配策略。
            target = self.calibrated(bidirectional=True, weight=0.625)
            target.load_quant_params(str(path))
            self.assertEqual((target.po2_method, target.po2_tolerance), ("cover_range", 0.0))
            self.assertEqual(self.weight_scales(target), self.weight_scales(model))
            target.enable_po2()
            with self.assertRaisesRegex(RuntimeError, "recalibrate"):
                target.enable_po2(tolerance=0.02)
            self.assertEqual(self.weight_scales(target), self.weight_scales(model))
            self.assertEqual(target.po2_tolerance, 0.0)

    def test_missing_reverse_statistics_fails_preflight_without_partial_mutation(self):
        model = self.calibrated(bidirectional=True)
        original = self.weight_scales(model)
        model.quant_ranges_reverse = None
        with self.assertRaisesRegex(RuntimeError, "recalibrate"):
            model.enable_po2(tolerance=0)
        self.assertFalse(model.use_po2_scale)
        self.assertEqual(model.po2_tolerance, 0.02)
        self.assertEqual(self.weight_scales(model), original)

    def test_dirty_same_policy_recomputes_from_original_statistics(self):
        model = self.calibrated(bidirectional=True)
        original = self.weight_scales(model)
        model.use_po2_scale = True
        self.assertTrue(model._quant_params_dirty)
        model.validate_po2()
        self.assertEqual(self.weight_scales(model), original)
        self.assertTrue(model._quant_params_dirty)
        model.enable_po2()
        self.assertFalse(model._quant_params_dirty)
        self.assertEqual(self.weight_scales(model), [2 ** -8] * 12)

    def test_imported_affine_with_dirty_po2_mode_is_rejected_during_preflight(self):
        source = self.calibrated(bidirectional=True)
        document = source.export_quant_params_to_aimet_format({}, module_name="gru")
        target = QuantGRU(3, 2, bidirectional=True)
        self.assertTrue(target.load_quant_params_from_aimet_format(document, module_name="gru"))
        original = self.weight_scales(target)
        self.assertFalse(target.use_po2_scale)
        target.use_po2_scale = True
        for operation in (target.validate_po2, target.enable_po2):
            with self.assertRaisesRegex(RuntimeError, "recalibrate"):
                operation()
            self.assertTrue(target._quant_params_dirty)
            self.assertEqual(self.weight_scales(target), original)

    def test_reverse_calibration_error_rolls_back_both_directions(self):
        model = self.calibrated(bidirectional=True)
        original = self.weight_scales(model)
        original_params = model.quant_params, model.quant_params_reverse
        calibrate = gru_ops.calculate_gru_quantitative_parameters
        completed_forward = calibrate(quant_ranges=model.quant_ranges,
                                      bitwidth_config=model._bitwidth_config)
        with patch.object(gru_ops, "calculate_gru_quantitative_parameters",
                          side_effect=[completed_forward, RuntimeError("reverse failure")]):
            with self.assertRaisesRegex(RuntimeError, "reverse failure"):
                model.enable_po2(tolerance=0)
        self.assertFalse(model.use_po2_scale)
        self.assertEqual(model.po2_tolerance, 0.02)
        self.assertEqual((model.quant_params, model.quant_params_reverse), original_params)
        self.assertEqual(self.weight_scales(model), original)

    def test_public_encoding_reload_cannot_reuse_stale_calibration_statistics(self):
        source = self.calibrated(bidirectional=True)
        source.enable_po2(tolerance=0)
        document = source.export_quant_params_to_aimet_format({}, module_name="gru")
        target = self.calibrated(bidirectional=True)
        self.assertTrue(target.load_quant_params_from_aimet_format(document, module_name="gru"))
        self.assertEqual(self.weight_scales(target), self.weight_scales(source))
        with self.assertRaisesRegex(RuntimeError, "recalibrate"):
            target.enable_po2(method="round")
        self.assertIsNone(target.quant_ranges)
        self.assertIsNone(target.quant_ranges_reverse)


if __name__ == "__main__":
    unittest.main()
