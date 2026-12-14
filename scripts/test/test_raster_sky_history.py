"""Check the raster sky coverage half-float contract without a GPU."""
import math
from pathlib import Path
import struct
import unittest


SHADERS = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"


class SkyHistory(unittest.TestCase):
    def test_half_storage(self):
        for code in range(112 * 128):
            raw = struct.pack("<H", 0x4000 + code)
            alpha, = struct.unpack("<e", raw)
            self.assertTrue(math.isfinite(alpha) and alpha >= 2)
            self.assertEqual(struct.pack("<e", alpha), raw)

    def test_motion_depth_tolerance(self):
        # Raster TAA accepts |oldDepth - projectedDepth| < 0.001.
        for i in range(1, 167773):
            gap = i / 2**24
            index = round((-math.log2(gap) - 6.5) * 111 / 17.5)
            self.assertTrue(0 <= index <= 111)
            restored = 2**(-6.5 - index * 17.5 / 111)
            self.assertLess(abs(gap - restored), .001)

    def test_coverage_settles(self):
        for initial in range(64):
            for weight in (.033, 1 - .967 * .65, 1.):
                remaining = initial
                for _ in range(63):
                    remaining = max(0, remaining - max(1, round(remaining * weight)))
                    if weight == 1:
                        self.assertEqual(remaining, 0)
                self.assertEqual(remaining, 0)

    def test_geometry_history(self):
        for i in range(1, 16778):
            gap = i / 2**24
            value = 1 + (-math.log2(gap) - 9.95) / 14.1
            alpha, = struct.unpack("<e", struct.pack("<e", value))
            self.assertTrue(1 < alpha < 2)
            restored = 2**(-9.95 - (alpha-1)*14.1)
            self.assertLess(abs(restored / gap - 1), .005)

    def test_near_fog(self):
        for density in (.0016, .01, .03, .1):
            end = math.exp(-62.5 * density)
            for distance in (0, 1, 10, 25, 62.5):
                weight = (1 - end**(distance/62.5)) / (1-end)
                transmission = 1 + weight*(end-1)
                self.assertAlmostEqual(transmission, math.exp(-distance*density))
                self.assertTrue(0 <= weight <= 1)

    def test_readers(self):
        for name in ("raster_taa.comp", "raster_post.comp", "raster_post_fast_frag.frag"):
            src = (SHADERS / name).read_text(encoding="utf8")
            self.assertIn('#include "raster_sky_history.glsl"', src)
            self.assertIn("skyHistoryDepth(", src)
        taa = (SHADERS / "raster_taa.comp").read_text(encoding="utf8")
        self.assertIn("writeSkyHistory(", taa)
        self.assertNotIn("texture(inHistory, uv)", taa)
        self.assertIn("texture(inHistory, prevUv)", taa)


if __name__ == "__main__":
    unittest.main()
