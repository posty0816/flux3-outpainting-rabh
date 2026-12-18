"""Pixel-level checks for RABH and the comparison methods."""
import unittest

import numpy as np

from src.harmonization import boundary_context, harmonize


class BoundaryTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((80, 160, 3), 100, np.uint8)
        self.keep = np.zeros(self.raw.shape[:2], bool)
        self.keep[16:64, 48:112] = True
        self.condition = np.full_like(self.raw, 128)
        self.condition[self.keep] = [110, 120, 90]

    def test_first_pixel_and_support(self):
        ctx = boundary_context(self.raw, self.condition, self.keep)
        for method in ("paste", "fixed16", "fixed32", "smooth32", "adaptive"):
            with self.subTest(method=method):
                out = harmonize(self.raw, self.condition, self.keep, method, ctx)
                np.testing.assert_array_equal(out[self.keep], self.condition[self.keep])
                np.testing.assert_array_equal(out[ctx[1] >= 32], self.raw[ctx[1] >= 32])
                if method == "paste":
                    np.testing.assert_array_equal(out[~self.keep], self.raw[~self.keep])
                else:
                    np.testing.assert_array_equal(out[40, 112], [110, 120, 90])

    def test_padding_color_is_ignored(self):
        other = self.condition.copy()
        other[~self.keep] = [10, 255, 0]
        base = harmonize(self.raw, self.condition, self.keep, "adaptive")
        changed = harmonize(self.raw, other, self.keep, "adaptive")
        np.testing.assert_array_equal(base, changed)

    def test_identity_and_clipping(self):
        np.testing.assert_array_equal(
            harmonize(self.raw, self.raw, self.keep, "adaptive"), self.raw
        )
        self.raw[40, 112] = [254, 255, 2]
        out = harmonize(self.raw, self.condition, self.keep, "adaptive")
        np.testing.assert_array_equal(out[40, 112], [255, 255, 0])

    def test_degenerate_masks(self):
        for keep in (np.zeros_like(self.keep), np.ones_like(self.keep), self.keep[1:]):
            with self.assertRaises(ValueError):
                boundary_context(self.raw, self.condition, keep)
