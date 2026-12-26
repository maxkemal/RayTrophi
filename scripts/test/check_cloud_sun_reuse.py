"""Offline model of the optional cloud_raster far-sun quadrature."""

from dataclasses import dataclass, replace
from pathlib import Path
import unittest


@dataclass(frozen=True)
class ViewStep:
    distance: float
    interval: int = 0
    transmittance: float = 0.8
    primary: bool = True
    fog: bool = False
    sun: bool = True
    occupied: bool = True


def march(steps, density, reuse=True):
    # These are sun-ray segment lengths at the highest lighting LOD.
    # The cache lives between camera steps, never between sun-ray taps.
    previous = None
    results = []
    for step in steps:
        saved, previous = previous, None
        if not step.occupied or not step.sun:
            results.append((0.0, 0))
            continue
        eligible = step.primary and not step.fog and step.transmittance > 0.35
        hit = (reuse and eligible and saved is not None
               and saved[0].interval == step.interval
               and 0 <= step.distance - saved[0].distance <= 64)
        if not eligible:
            # Other lighting LODs are outside this comparison.
            results.append((None, None))
            continue
        start = near = far = 0.0
        for j, length in enumerate((40, 80, 160, 320, 640, 1280, 3000)):
            if j == 3 and hit:
                far = saved[1]
                break
            tau = density(step.distance, start + length / 2) * length
            if j < 3:
                near += tau
            else:
                far += tau
            start += length
        if not hit:
            previous = (step, far)
        results.append((near + far, 3 if hit else 7))
    return results


class CloudSunReuseContracts(unittest.TestCase):
    def test_shader_opt_in_and_cutoffs(self):
        shaders = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"
        raster = (shaders / "cloud_raster.comp").read_text(encoding="utf-8")
        self.assertIn("defined(RT_TEST_CLOUD_FAR_SUN) && RT_TEST_CLOUD_FAR_SUN", raster)
        rt = (shaders / "cloud_rt.glsl").read_text(encoding="utf-8")
        for guard in ("t - farSunT <= 64.0", "lightDetail && lightTaps == 6",
                      "j == 3 && shareTail", "tau += farSunTau"):
            self.assertIn(guard, rt)

    def test_homogeneous_pairs_and_distance(self):
        steps = [ViewStep(x) for x in (0, 64, 90, 155, 195, 225)]
        result = march(steps, lambda x, s: 0.001)
        self.assertEqual([n for _, n in result], [7, 3, 7, 7, 3, 7])
        for tau, _ in result:
            self.assertAlmostEqual(tau, 5.52)

    def test_interval_and_ineligible_step_invalidate_entry(self):
        for change in (dict(interval=1), dict(transmittance=0.35), dict(fog=True),
                       dict(primary=False), dict(sun=False), dict(occupied=False)):
            steps = [ViewStep(0), replace(ViewStep(25), **change), ViewStep(50)]
            result = march(steps, lambda x, s: 1)
            self.assertNotEqual(result[1][1], 3)
            self.assertEqual(result[2][1], 7)

    def test_near_field_is_fresh(self):
        steps = [ViewStep(0), ViewStep(40)]
        def density(x, s):
            return x if s < 280 else 1
        self.assertEqual(march(steps, density)[1], (40 * 280 + 5240, 3))

    def test_sharp_distant_shadow_can_be_stale(self):
        steps = [ViewStep(0), ViewStep(40)]
        def density(x, s):
            return 0.001 if x > 20 and s > 280 else 0
        self.assertEqual(march(steps, density)[1][0], 0)
        self.assertAlmostEqual(march(steps, density, reuse=False)[1][0], 5.24)


if __name__ == "__main__":
    unittest.main()
