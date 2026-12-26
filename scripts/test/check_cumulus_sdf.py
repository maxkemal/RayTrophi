"""Offline checks for the shared normal cumulus volume atlas slot.

These checks intentionally do not require Vulkan, shader compilation, or a
running Studio process.  The small slot/coordinate models below mirror the
packing rules in CloudParams.h and cloud_common.glsl, while the source checks
make accidental removal of the CPU/GPU wiring visible in review.
"""

from __future__ import annotations

import itertools
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PARAMS = ROOT / "RayTrophiStudio/source/include/Backend/CloudParams.h"
COMMON = ROOT / "RayTrophiStudio/source/shaders/cloud_common.glsl"
GENERATOR = ROOT / "RayTrophiStudio/source/shaders/cloud_volume_gen.comp"

VOXELS = 128


def slot_budget(requested_slots: int) -> int:
    """Return the atlas budget, retaining one physical slot at zero request."""

    return min(16, max(1, requested_slots))


def normal_template(requested_slots: int, packed_index: int) -> dict[str, object] | None:
    """Model the appended normal template and its physical tail slot."""

    budget = slot_budget(requested_slots)
    if packed_index >= budget:
        return None
    return {
        "packed_index": packed_index,
        "physical_slot": budget - 1,
        "marker_a_w": 2.0,
        "marker_c_w": -1.0,
        "volume_x": 2.0 + packed_index,
    }


def half_texel(value: float, size: int = VOXELS) -> float:
    """Clamp a normalized coordinate to the centre-safe texel interval."""

    return max(0.5 / size, min(1.0 - 0.5 / size, value))


def atlas_coordinate(local: tuple[float, float, float], slot: int, slots: int) -> tuple[float, float, float]:
    """Map a local volume coordinate to a z-stacked, trilinear-safe atlas."""

    x, y, z = (half_texel(c) for c in local)
    return x, y, (slot + z) / slots


class CumulusSdfContractTests(unittest.TestCase):
    def test_slot_model_is_exhaustive_and_tail_is_physical_slot(self) -> None:
        for requested in range(0, 33):
            budget = slot_budget(requested)
            for packed in range(0, budget + 2):
                entry = normal_template(requested, packed)
                if packed >= budget:
                    self.assertIsNone(entry)
                    continue
                assert entry is not None
                self.assertEqual(entry["packed_index"], packed)
                self.assertEqual(entry["physical_slot"], budget - 1)
                self.assertEqual(entry["marker_a_w"], 2.0)
                self.assertEqual(entry["marker_c_w"], -1.0)
                self.assertEqual(entry["volume_x"], 2.0 + packed)

    def test_storm_prefix_remains_unchanged_and_exhaustion_falls_back(self) -> None:
        # Existing storm slots occupy the prefix; a normal template may only
        # append at the first free index.  If no index exists, the full atlas
        # fallback remains the only valid choice.
        for budget in range(1, 17):
            for storm_count in range(0, budget + 1):
                storm_slots = list(range(storm_count))
                normal = normal_template(budget, storm_count)
                if storm_count < budget:
                    self.assertNotIn(normal["physical_slot"], storm_slots)
                    self.assertEqual(normal["packed_index"], storm_count)
                else:
                    self.assertIsNone(normal)

    def test_trilinear_boundaries_for_every_atlas_slot(self) -> None:
        for slots in range(1, 17):
            for slot in range(slots):
                for local in itertools.product((-1.0, 0.0, 0.5, 1.0, 2.0), repeat=3):
                    x, y, z = atlas_coordinate(local, slot, slots)
                    self.assertGreaterEqual(x, 0.5 / VOXELS)
                    self.assertLessEqual(x, 1.0 - 0.5 / VOXELS)
                    self.assertGreaterEqual(y, 0.5 / VOXELS)
                    self.assertLessEqual(y, 1.0 - 0.5 / VOXELS)
                    self.assertGreaterEqual(z, (slot + 0.5 / VOXELS) / slots)
                    self.assertLessEqual(z, (slot + 1.0 - 0.5 / VOXELS) / slots)

    def test_density_majorant_for_mixed_shapes(self) -> None:
        # A convex mix of shape values in [0, 1], multiplied by covScale, can
        # never exceed the authored coverage majorant cov.
        for cov in (0.0, 0.01, 0.25, 0.5, 0.9, 1.0):
            for cov_h in (0.0, 0.1, 0.5, 1.0, 1.5):
                cov_scale = min(cov_h, cov)
                for shape_a, shape_b, mix in itertools.product(
                    (0.0, 0.25, 0.5, 1.0), repeat=3
                ):
                    shape = (1.0 - mix) * shape_a + mix * shape_b
                    self.assertGreaterEqual(shape, 0.0)
                    self.assertLessEqual(shape, 1.0)
                    self.assertLessEqual(shape * cov_scale, cov + 1e-12)

    def test_source_wiring_and_no_warped_sphere_trace(self) -> None:
        params = PARAMS.read_text(encoding="utf-8")
        common = COMMON.read_text(encoding="utf-8")
        generator = GENERATOR.read_text(encoding="utf-8")
        sampler = COMMON.with_name("cloud_cumulus.glsl").read_text(encoding="utf-8")
        shapes = COMMON.with_name("cloud_cumulus_gen.glsl").read_text(encoding="utf-8")

        # The normal template is appended after the storm prefix and marks a
        # shared shape; the call is in the canonical pack path.
        self.assertIn("inline void packCumulusVolume", params)
        self.assertIn("packCumulusVolume(p);", params)
        self.assertRegex(params, r"slot\.a\[3\]\s*=\s*2\.0f")
        self.assertRegex(params, r"slot\.c\[3\]\s*=\s*-1\.0f")
        self.assertRegex(params, r"p\.volume\[0\]\s*=\s*2\.0f\s*\+\s*static_cast<float>\(k\)")
        self.assertRegex(params, r"slot\.b\[3\]\s*=\s*static_cast<float>\(budget\s*-\s*1\)")

        # All three axes are half-texel clamped and z is explicitly stacked.
        self.assertIn("0.5 / float(size.x)", sampler)
        self.assertIn("clamp(uvw, vec3(margin), vec3(1.0 - margin))", sampler)
        self.assertIn("(entry.b.w + uvw.z) / float(slots)", sampler)
        self.assertIn("entry.b.w + 0.5 > float(slots)", sampler)
        self.assertIn("if (sdf.a > -0.5) return original", sampler)
        self.assertEqual(common.count("if (S.a.w != 1.0) break"), 2)
        self.assertIn("shapeN = cumulusShape(", common)
        self.assertIn("return mix(original, shape, weight)", sampler)
        self.assertNotIn("cloudVolumeLastSdf =", sampler)
        self.assertIn("#if !defined(__ANDROID__)\n    packCumulusVolume(p);", params)

        # The generator must remain a direct voxel evaluation.  In particular,
        # no sphere-trace loop may be introduced for the warped normal shape.
        self.assertIn("imageStore(cloudVolumeAtlas, target, cumulusLibrary(", generator)
        self.assertIn("if (pc.a.w > 1.5)", generator)
        self.assertEqual(shapes.count("cumulusBody(p,"), 3)
        self.assertNotRegex(generator, r"\bsphereTrace\b|\bsphere_trac\w*")

        # The shell majorant remains explicit when a shape is mixed or dented.
        self.assertRegex(common, r"float\s+covScale\s*=\s*min\(covH,\s*cov\)")
        self.assertIn("return dens * covScale * L.b.x", common)


if __name__ == "__main__":
    unittest.main()
