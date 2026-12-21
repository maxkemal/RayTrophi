"""Water V4 W4a acceptance: the shore field is baked from the scene and drives shore foam.

Needs RayTrophi Studio running with an EMPTY scene (no water bodies, nothing
crossing y = 0) and the viewport in RayFusion (raster) mode. Run from a
separate terminal:

    python scripts/test/test_water_w4a_shore.py

Scene it builds: an ocean at y = 0, a 40 m "beach" (a cube slab tilted 10
degrees so it crosses the water plane along x = 0) and a 1 m pillar standing in
open water at (20, -, -30).

What it proves (docs/dev/WATER_V4_ARCHITECTURE_PLAN.md, W4a):
  S1  without a body there is no field and bake.last_issue says why.
  S2  water.rebuild_shore bakes from the scene meshes: land and water nodes,
      water-plane crossings (contour) and no issue.
  S3  sampled geometry is right: the dry beach is land (sdf > 0, depth 0), the
      sea is water (sdf < 0), the submerged slab gives the slab's depth, the
      pillar is a land island in open water (sdf near 0 right next to it,
      strongly negative far from both).
  S4  moving the pillar re-bakes by itself (frame loop, no rebuild call) and the
      island follows it.
  S5  foam pixels: the same top-down view of the pillar with shore_intensity 1
      shows clearly more near-white pixels than with 0 (the contact ring).
Sneaky failure: with a field that is valid but empty of land (contour missed),
everything above still "works" except S3's pillar sample and S5; a far sea
with no foam ring looks perfectly plausible.
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys
import time
import unittest

from rt_ipc import RtIpc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_water_w3a_rt import read_png_rgb  # noqa: E402  (same rig, no PIL)

TILT_DEG = 10.0
PILLAR_XZ = (20.0, -30.0)


def decode_screenshot(b64: str):
    data = base64.b64decode(b64.split(",")[-1])
    try:
        from PIL import Image  # type: ignore
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            return im.width, im.height, bytearray(im.tobytes())
    except ImportError:
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".png")
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        try:
            return read_png_rgb(path)
        finally:
            os.remove(path)


def white_fraction(rgb, w, h, frac=0.6):
    """Share of near-white, unsaturated pixels in the central frac x frac box."""
    x0, x1 = int(w * (1 - frac) / 2), int(w * (1 + frac) / 2)
    y0, y1 = int(h * (1 - frac) / 2), int(h * (1 + frac) / 2)
    hits = total = 0
    for y in range(y0, y1, 2):
        row = y * w * 3
        for x in range(x0, x1, 2):
            r, g, b = rgb[row + 3 * x], rgb[row + 3 * x + 1], rgb[row + 3 * x + 2]
            total += 1
            if min(r, g, b) > 170 and max(r, g, b) - min(r, g, b) < 40:
                hits += 1
    return hits / max(total, 1)


class WaterW4aShore(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ipc = RtIpc()
        status = cls.ipc.call("water.status")
        if status.get("bodies"):
            raise SystemExit("water world is not empty: run on an empty scene")
        cls.objects = []
        cls.ocean_id = None

    @classmethod
    def tearDownClass(cls) -> None:
        for name in cls.objects:
            try:
                cls.ipc.call("scene.delete", name=name)
            except Exception:
                pass
        if cls.ocean_id is not None:
            try:
                cls.ipc.call("water.remove", id=cls.ocean_id)
            except Exception:
                pass
        try:
            cls.ipc.call("water.set_time", time_mode="realtime")
            cls.ipc.call("water.rebuild_shore")
        except Exception:
            pass

    def shore(self, points=None):
        if points is None:
            return self.ipc.call("water.shore_status")
        return self.ipc.call("water.shore_status", points=[list(p) for p in points])

    def test_w4a(self) -> None:
        # S1
        st = self.ipc.call("water.rebuild_shore")
        print("S1 no body:", st["bake"]["last_issue"])
        self.assertFalse(st["has_field"])
        self.assertTrue(st["bake"]["last_issue"])

        # Scene: ocean, tilted beach slab, pillar.
        self.__class__.ocean_id = int(self.ipc.call(
            "water.create", name="__w4a_ocean", kind="ocean", preset="calm_ocean",
            is_infinite=True, elevation=0.0, default_depth=20.0)["body"]["id"])
        beach = self.ipc.call("scene.add_primitive", type="cube", name="__w4a_beach", size=1.0)
        self.objects.append(beach)
        # 40 m (x) by 40 m (z), 1 m thick, centred on x = 0 and tilted about z:
        # the top surface rises toward +x... and crosses y = 0 near x = 0.
        self.ipc.call("scene.set_transform", name=beach, translation=[0.0, -0.5, 0.0],
                      rotation=[0.0, 0.0, TILT_DEG], scale=[40.0, 1.0, 40.0])
        pillar = self.ipc.call("scene.add_primitive", type="cylinder", name="__w4a_pillar", size=1.0)
        self.objects.append(pillar)
        self.ipc.call("scene.set_transform", name=pillar,
                      translation=[PILLAR_XZ[0], 0.0, PILLAR_XZ[1]], scale=[1.0, 10.0, 1.0])

        # S2
        st = self.ipc.call("water.rebuild_shore")
        bake = st["bake"]
        print("S2 bake: %dx%d cell %.2f m, land %d water %d, contour %d, %d tris, %.1f ms" % (
            st["width"], st["height"], bake["cell_m"], bake["land_nodes"], bake["water_nodes"],
            bake["contour_segments"], bake["triangles_used"], bake["ms"]))
        self.assertTrue(st["has_field"], bake["last_issue"])
        self.assertEqual(bake["last_issue"], "")
        self.assertGreater(bake["land_nodes"], 0)
        self.assertGreater(bake["water_nodes"], 0)
        self.assertGreater(bake["contour_segments"], 0)

        # S3: which side is dry depends on the tilt's sign; find it from the samples.
        tan = math.tan(math.radians(TILT_DEG))
        samples = self.shore([(15.0, 0.0), (-15.0, 0.0), (-8.0, 0.0),
                              (PILLAR_XZ[0] + 1.5, PILLAR_XZ[1]),
                              (PILLAR_XZ[0], PILLAR_XZ[1]),
                              (PILLAR_XZ[0] + 30.0, PILLAR_XZ[1] - 30.0)])["samples"]
        for s in samples:
            print("S3 (%.1f, %.1f): in_field=%s depth=%.2f sdf=%.2f" % (
                s["x"], s["z"], s["in_field"], s.get("depth", -1), s.get("sdf", 0)))
        dry_x = 15.0 if samples[0]["sdf"] > 0 else -15.0
        dry = samples[0] if dry_x > 0 else samples[1]
        wet = samples[1] if dry_x > 0 else samples[0]
        self.assertGreater(dry["sdf"], 0.0, "dry beach is not land")
        self.assertAlmostEqual(dry["depth"], 0.0, places=3)
        self.assertLess(wet["sdf"], 0.0, "sea side of the beach is not water")
        if dry_x > 0:
            sub = samples[2]
            expect = 8.0 * tan  # top surface ~ x * tan below the plane at x = -8
            print("S3 submerged slab depth %.2f (expect ~%.2f)" % (sub["depth"], expect))
            self.assertLess(abs(sub["depth"] - expect), 0.6)
        near, centre, far = samples[3], samples[4], samples[5]
        self.assertGreaterEqual(centre["sdf"], -0.5, "pillar is not land in the field (contour missed)")
        self.assertLess(near["sdf"], 0.5)
        self.assertGreater(near["sdf"], -3.0, "no shore next to the pillar")
        self.assertLess(far["sdf"], -10.0)

        # S4: move the pillar; the frame loop re-bakes without a rebuild call.
        v0 = int(self.shore()["version"])
        moved = (PILLAR_XZ[0] - 6.0, PILLAR_XZ[1])
        self.ipc.call("scene.set_transform", name=pillar,
                      translation=[moved[0], 0.0, moved[1]], scale=[1.0, 10.0, 1.0])
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline and int(self.shore()["version"]) == v0:
            time.sleep(0.2)
        self.assertNotEqual(int(self.shore()["version"]), v0, "moving a mesh did not re-bake the shore")
        s = self.shore([moved, PILLAR_XZ])["samples"]
        print("S4 moved pillar sdf %.2f, old spot sdf %.2f" % (s[0]["sdf"], s[1]["sdf"]))
        self.assertGreaterEqual(s[0]["sdf"], -0.5)
        self.assertLess(s[1]["sdf"], -1.0)

        # S5: foam ring pixels, same view with shore_intensity 1 and 0.
        self.ipc.call("water.set_time", time_mode="static", time_seconds=30.0)
        self.ipc.call("camera.set_position", position=[moved[0] + 0.01, 14.0, moved[1]])
        self.ipc.call("camera.set_target", target=[moved[0], 0.0, moved[1]])
        self.ipc.call("viewport.capture", enabled=True)
        fractions = {}
        for intensity in (1.0, 0.0):
            self.ipc.call("water.update", id=self.ocean_id, patch={"foam": {"shore_intensity": intensity}})
            time.sleep(1.0)
            w, h, rgb = decode_screenshot(self.ipc.call("viewport.get_screenshot")["image_base64"])
            fractions[intensity] = white_fraction(rgb, w, h)
        self.ipc.call("viewport.capture", enabled=False)
        print("S5 white pixels: shore foam on %.2f %%, off %.2f %%" % (
            fractions[1.0] * 100.0, fractions[0.0] * 100.0))
        self.assertGreater(fractions[1.0] - fractions[0.0], 0.005,
                           "no shore/contact foam around the pillar")


if __name__ == "__main__":
    unittest.main(verbosity=2)
