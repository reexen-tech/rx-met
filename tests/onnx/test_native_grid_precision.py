"""Precision checks at the ordinary-to-native activation boundary."""

import unittest
from types import SimpleNamespace

import numpy as np

from aimet_common.rx_native_grids import same_native_scale
from aimet_onnx.rx_ptq.shared_grids import _same_grid


class NativeGridPrecisionTest(unittest.TestCase):
    def test_compare_only_at_native_precision(self):
        scale = 0.009977141703207662
        stored = float(np.float32(scale))
        self.assertNotEqual(scale, stored)
        a = [SimpleNamespace(delta=scale, offset=-128)]
        b = [SimpleNamespace(delta=stored, offset=-128)]
        self.assertTrue(_same_grid(a, b, native_boundary=True))
        self.assertFalse(_same_grid(a, b, native_boundary=False))
        self.assertFalse(_same_grid(a, b + b, native_boundary=True))
        b[0].offset = -127
        self.assertFalse(_same_grid(a, b, native_boundary=True))
        b[0].offset = -128
        b[0].delta = float(np.nextafter(np.float32(stored), np.float32(1)))
        self.assertFalse(_same_grid(a, b, native_boundary=True))

    def test_invalid_or_out_of_range_scales_are_not_equivalent(self):
        for value in (0., -1., 1e-60, 1e60, float('inf'), float('nan')):
            with self.subTest(scale=value):
                self.assertFalse(same_native_scale(value, value))
