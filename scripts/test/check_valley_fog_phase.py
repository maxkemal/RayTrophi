"""Offline bounds for the raster local fog phase, in units of 1/(4*pi)."""

import math
from pathlib import Path
import re
import unittest


SHADERS = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"


class ValleyFogPhase(unittest.TestCase):
    def test_lightning_scattered_from_cloud_base(self):
        march = (SHADERS / "cloud_rt.glsl").read_text(encoding="utf-8")
        helper = march.split("vec3 rasterFlashScatter(", 1)[1].split("\n}", 1)[0]
        self.assertIn("cloudFlashIrradiance(", helper)
        self.assertIn("cloudFogDensity(", helper)
        self.assertIn("cloudPrecipDensityLod(", helper)
        self.assertIn("exp(-tau)", helper)
        self.assertIn("1.0 / (4.0 * CLOUD_PI)", helper)
        self.assertIn("fogFlash = rasterFlashScatter(p, lightningActivity) * L.e.rgb", march)
        self.assertIn("shaftFlash = rasterFlashScatter(p, flashActivity)", march)
        self.assertIn("frontFogFlash + frontFog.a * rainFlash", march)

        # Disc irradiance divided by 4 pi, with a normal-free receiver.
        # Even directly under a large disc, fog cannot emit its full radiance.
        def fraction(height, radius, incoming_tau, view_tau):
            solid_angle = math.pi * radius**2 / (radius**2 + height**2)
            return solid_angle * math.exp(-incoming_tau) * -math.expm1(-view_tau) / (4 * math.pi)

        self.assertEqual(fraction(1500, 3500, 0, 0), 0)
        clear = fraction(1500, 3500, 0, 10)
        self.assertLess(clear, 0.25)
        self.assertLess(fraction(3000, 3500, 0, 10), clear)
        self.assertLess(fraction(1500, 3500, 3, 10), clear * 0.05)

    def test_sunlight_is_local_and_independent_of_framing(self):
        scene = (SHADERS / "cloud_scene.comp").read_text(encoding="utf-8")
        march = (SHADERS / "cloud_rt.glsl").read_text(encoding="utf-8")
        self.assertNotIn("diskVisibility", scene)
        self.assertNotIn("fogSunDisk", march)
        self.assertIn("tau += path * cloudPrecipDensityLod(", march)
        self.assertIn("S = Es * (full * exp(-tau) * terrainLight)", march)

    def test_distant_rain_preserves_near_fog(self):
        march = (SHADERS / "cloud_rt.glsl").read_text(encoding="utf-8")
        self.assertIn("frontFog.rgb + frontFog.a * pin + pT * (inscatter - frontFog.rgb)", march)
        for fog_t in (0, 0.01, 0.5, 1):
            for rain_t in (0, 0.1, 0.8, 1):
                fog = (1 - fog_t) * 0.35
                rain = (1 - rain_t) * 0.05
                for background in (0, 0.2, 2):
                    original = fog + fog_t * background
                    result = fog + fog_t * rain + rain_t * (original - fog)
                    self.assertAlmostEqual(result, fog + fog_t * (rain + rain_t * background))
                    if fog_t == 0:
                        self.assertEqual(result, fog)

    def test_both_raster_paths_use_the_same_fog_only_limit(self):
        for name in ("cloud_scene.comp", "cloud_raster.comp"):
            source = (SHADERS / name).read_text(encoding="utf-8")
            self.assertLess(source.index("#define CLOUD_FOG_TERRAIN"),
                            source.index('#include "cloud_rt.glsl"'))
        source = (SHADERS / "cloud_rt.glsl").read_text(encoding="utf-8")
        phase = source.split("float full = cloudLayerPhase(", 1)[1].split("ph[oc] =", 1)[0]
        self.assertIn("#ifdef CLOUD_FOG_TERRAIN", phase)
        self.assertIn("if (fogLayer)", phase)
        self.assertIn("max(full - pIso, 0.0)", phase)
        self.assertIn("min(full, pIso) + shoulder * (excess / (shoulder + excess))", phase)
        shoulder = float(re.search(r"float shoulder = ([0-9.]+) \* pIso", phase)[1])
        previous = -1.0
        for i in range(10001):
            full = math.expm1(i * 0.001)
            excess = max(full - 1, 0)
            result = min(full, 1) + shoulder * excess / (shoulder + excess)
            self.assertGreaterEqual(result, previous)
            self.assertLessEqual(result, min(full, 2.5))
            if full <= 1:
                self.assertEqual(result, full)
            previous = result


if __name__ == "__main__":
    unittest.main()
