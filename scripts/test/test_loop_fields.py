"""Contract and quality checks for procedural looping VFX fields."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "vfx"))
from loop_fields import field


class LoopFieldTests(unittest.TestCase):
    def test_contract_and_ranges(self):
        for kind in ("fire", "smoke", "steam"):
            density, heat, emission, flow = field(kind, .25, 12, depth=7)
            self.assertEqual(density.shape, (7, 12, 12))
            self.assertEqual(density.dtype, np.float32)
            self.assertEqual(len(flow), 2)
            for channel in (density, heat, emission):
                self.assertTrue(np.isfinite(channel).all())
                self.assertGreaterEqual(float(channel.min()), 0.0)
                self.assertLessEqual(float(channel.max()), 1.0)
            for component in flow:
                self.assertTrue(np.isfinite(component).all())
                self.assertLessEqual(float(np.abs(component).max()), 1.0)

    def test_phase_wrap_is_exact(self):
        for kind in ("fire", "smoke", "steam"):
            first = field(kind, .371, 16)
            wrapped = field(kind, 1.371, 16)
            for lhs, rhs in zip(first[:3], wrapped[:3]):
                np.testing.assert_array_equal(lhs, rhs)
            for lhs, rhs in zip(first[3], wrapped[3]):
                np.testing.assert_array_equal(lhs, rhs)

    def test_motion_changes_but_is_deterministic(self):
        for kind in ("fire", "smoke", "steam"):
            a = field(kind, .2, 16)
            b = field(kind, .2, 16)
            c = field(kind, .7, 16)
            for lhs, rhs in zip(a[:3], b[:3]):
                np.testing.assert_array_equal(lhs, rhs)
            self.assertGreater(float(np.abs(a[0] - c[0]).mean()), 1.0e-5)

    def test_material_characteristics(self):
        fire = field("fire", .3, 20)
        smoke = field("smoke", .3, 20)
        steam = field("steam", .3, 20)
        self.assertGreater(float(fire[1].max()), .8)
        self.assertGreater(float(fire[2].max()), .25)
        self.assertLess(float(smoke[1].max()), .15)
        self.assertLess(float(steam[1].max()), .10)
        # Heavy vapor is concentrated near its ground-facing half.
        lower = float(steam[0][:, :5, :].mean())
        upper = float(steam[0][:, -5:, :].mean())
        self.assertGreater(lower, upper)

    def test_finite_volume_has_zero_outer_border_and_nonempty_masks(self):
        for kind in ("fire", "smoke", "steam"):
            density = field(kind, .13, 18, depth=9)[0]
            self.assertGreater(float(density.max()), .01)
            border = np.concatenate((density[:, 0, :].ravel(), density[:, -1, :].ravel(),
                                     density[:, :, 0].ravel(), density[:, :, -1].ravel(),
                                     density[0].ravel(), density[-1].ravel()))
            self.assertLessEqual(float(border.max()), 1.0e-6)


if __name__ == "__main__":
    unittest.main()
