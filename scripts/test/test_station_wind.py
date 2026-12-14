"""Offline checks for the station grass profile and Y-X-Z instance convention."""
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


class WindTests(unittest.TestCase):
    def test_profile(self):
        scene = ROOT / "RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_Exterior.rtp"
        group, = [g for g in json.loads(scene.read_bytes())["instances"]
                  if g["name"] == "ss_ext_wild_grass"]
        wind = group["wind"]
        self.assertTrue(wind["inherit_atmosphere"] and wind["use_source_profiles"])
        peaks = []
        for src in group["sources"]:
            settings = src["settings"]
            limit = 25 * settings["wind_bend_limit_scale"]
            strength = wind["strength"] * settings["wind_strength_scale"]
            for speed in (0., 4.2, 12., 30.8):
                peak = min(strength * (speed / 5)**2, limit)
                self.assertLessEqual(peak, 10)
                if speed == 0:
                    self.assertEqual(peak, 0)
                if speed == 4.2:
                    self.assertTrue(3 < peak < limit)
                    peaks.append(peak)
        self.assertTrue(peaks[0] < peaks[1] < peaks[2])

    def test_storm_does_not_pin_tufts(self):
        # Even the weakest point of the old oscillation exceeded the cap.
        self.assertGreater(1.15 * (30.8/5)**2 * .2, 25*.18)
        path = ROOT / "RayTrophiStudio/source/src/Render/FoliageWindSystem.cpp"
        code = path.read_text(encoding="utf8")
        self.assertIn("gustNoise(along - travel, across)", code)
        self.assertIn("(std::min)(source_strength, source_bend_limit)", code)
        self.assertIn("peak * std::clamp(response + 0.55f * gust", code)
        for limit in (5.5, 8., 9.5):
            peak = min(6.8 * (30.8/5)**2, limit)
            for gust in (-.36, 0., .36):
                low = peak * max(0, .2 + .55*gust)
                high = peak * min(1, 1 + .55*gust)
                self.assertGreater(high-low, .5*limit)

    def test_random_yaw_preserves_wind_direction(self):
        for yaw in range(0, 360, 5):
            c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            for dx, dz in [(1., 0.), (0., -1.), (-.6, .8)]:
                bend = math.radians(9.5)
                x, z = (s*dx + c*dz)*bend, -(c*dx - s*dz)*bend
                # Column 1 of InstanceTransform::toMatrix rotates a vertical blade.
                wx = math.cos(z)*s*math.sin(x) - c*math.sin(z)
                wz = c*math.cos(z)*math.sin(x) + s*math.sin(z)
                self.assertGreater((wx*dx + wz*dz)/math.hypot(wx, wz), .9999)


if __name__ == "__main__":
    unittest.main()
