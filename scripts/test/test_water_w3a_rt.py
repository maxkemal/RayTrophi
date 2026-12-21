"""Water V4 W3a acceptance: a mesh-less ocean is ray traced by the Vulkan path tracer.

Needs RayTrophi Studio running with an EMPTY water world and the Vulkan RT
backend selected (render.start goes through the path tracer). Run from a
separate terminal:

    python scripts/test/test_water_w3a_rt.py

What it proves (docs/dev/WATER_V4_ARCHITECTURE_PLAN.md, W3a):
  R1  render.start without an ocean, then with one: the lower half of the
      frame changes in most pixels. A blank or unchanged sea = no grid BLAS in
      the TLAS (B1), the bug W3a fixes.
  R2  water.rt_status: one body, waves_live (the RT device's own FFT, not the
      1x1 flat fallback), displace_ready, prepass_count > 0, no last_issue.
  R3  static water time: a second render at the SAME time adds no prepass
      (a static sea keeps accumulating); a new time adds at least one and
      changes the image.
  R4  the same time rendered twice from a clean start gives close images
      (path tracer noise only; a stale wave buffer would differ a lot).
Sneaky failure: a stale or flat RT wave still looks like a plausible sea; R2
waves_live and R3 prepass counters are what catch it, not the picture.
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile
import time
import unittest
import zlib

from rt_ipc import RtIpc

SPP = 16
RENDER_TIMEOUT_S = 300.0


def read_png_rgb(path):
    """Decode an 8-bit RGB/RGBA PNG to (w, h, bytearray of RGB).

    Written out rather than pulled from PIL because this rig has to run on a
    bare interpreter next to the application. Handles exactly what the renderer
    writes: 8-bit, colour type 2 or 6, no interlace.
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit("{} is not a PNG".format(path))
    pos = 8
    w = h = 0
    channels = 0
    idat = []
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        tag = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or ctype not in (2, 6) or interlace != 0:
                raise SystemExit(
                    "{}: unsupported PNG (depth={}, colour={}, interlace={}). "
                    "This decoder is deliberately narrow; widen it here rather "
                    "than skipping the comparison.".format(
                        path, depth, ctype, interlace))
            channels = 3 if ctype == 2 else 4
        elif tag == b"IDAT":
            idat.append(body)
        elif tag == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat))

    stride = w * channels
    out = bytearray(w * h * 3)
    prev = bytearray(stride)
    src = 0
    for y in range(h):
        ft = raw[src]
        src += 1
        line = bytearray(raw[src:src + stride])
        src += stride
        if ft == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pr) & 0xFF
        elif ft != 0:
            raise SystemExit("{}: unknown PNG filter {}".format(path, ft))
        for x in range(w):
            s = x * channels
            d = (y * w + x) * 3
            out[d] = line[s]
            out[d + 1] = line[s + 1]
            out[d + 2] = line[s + 2]
        prev = line
    return w, h, out


def lower_half_changed_fraction(a, b, w, h, threshold=12):
    changed = 0
    total = 0
    for y in range(h // 2 + h // 20, h):
        row = y * w * 3
        for x in range(0, w, 2):
            i = row + x * 3
            d = abs(a[i] - b[i]) + abs(a[i + 1] - b[i + 1]) + abs(a[i + 2] - b[i + 2])
            total += 1
            if d > threshold:
                changed += 1
    return changed / max(total, 1)


def mean_abs_diff(a, b):
    return sum(abs(a[i] - b[i]) for i in range(0, len(a), 7)) / max(len(a) // 7, 1)


class WaterW3aRayTraced(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ipc = RtIpc()
        status = cls.ipc.call("water.status")
        if int(status.get("body_count", 0)) != 0:
            raise unittest.SkipTest("water world is not empty: run on a scene without water")
        cls.out_dir = tempfile.mkdtemp(prefix="rt_w3a_")
        cls.ocean_id = None
        cls.ipc.call("camera.set_position", position=[0.0, 6.0, 0.0])
        cls.ipc.call("camera.set_target", target=[0.0, 2.0, 60.0])
        cls.ipc.call("water.set_time", time_mode="static", time_seconds=40.0)

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.ocean_id is not None:
            try:
                cls.ipc.call("water.remove", id=cls.ocean_id)
            except Exception:
                pass
        try:
            cls.ipc.call("water.set_time", time_mode="realtime")
        except Exception:
            pass

    def render(self, name: str):
        out = os.path.join(self.out_dir, name + ".png")
        self.ipc.call("render.start", output_path=out, spp=SPP)
        deadline = time.monotonic() + RENDER_TIMEOUT_S
        time.sleep(0.5)
        while time.monotonic() < deadline:
            if not self.ipc.call("render.status").get("rendering", False):
                break
            time.sleep(0.5)
        else:
            self.fail("render did not finish in %.0f s" % RENDER_TIMEOUT_S)
        for _ in range(40):
            if os.path.exists(out) and os.path.getsize(out) > 0:
                break
            time.sleep(0.25)
        return read_png_rgb(out)

    def test_w3a(self) -> None:
        w, h, empty = self.render("no_water")
        self.__class__.ocean_id = int(self.ipc.call(
            "water.create", name="__w3a_ocean", kind="ocean", preset="calm_ocean",
            is_infinite=True, elevation=0.0, default_depth=60.0)["body"]["id"])

        # R1 + R2
        w2, h2, sea = self.render("ocean_t40")
        self.assertEqual((w, h), (w2, h2))
        changed = lower_half_changed_fraction(empty, sea, w, h)
        print("R1 lower half changed by the ocean: %.1f %%" % (changed * 100.0))
        self.assertGreater(changed, 0.5, "ocean is not visible in the path tracer (B1)")
        st = self.ipc.call("water.rt_status")
        print("R2 rt_status:", {k: st.get(k) for k in (
            "body_count", "waves_live", "displace_ready", "prepass_count",
            "tlas_rebuilds", "last_issue")})
        self.assertTrue(st.get("hardware_rt"), "no hardware RT device")
        self.assertEqual(int(st.get("body_count", 0)), 1)
        self.assertTrue(st.get("displace_ready"), "water_rt_displace.spv not loaded")
        self.assertTrue(st.get("waves_live"),
                        "RT device binds the flat 1x1 fallback: stale/flat sea that looks plausible")
        self.assertGreater(int(st.get("prepass_count", 0)), 0)
        self.assertFalse(st.get("last_issue"), st.get("last_issue"))
        self.assertAlmostEqual(float(st.get("last_prepass_water_time", -1.0)), 40.0, places=3)

        # R3: same static time -> no new prepass
        before = int(st["prepass_count"])
        _, _, sea_again = self.render("ocean_t40_again")
        same = int(self.ipc.call("water.rt_status")["prepass_count"])
        print("R3 prepass count at same time: %d -> %d" % (before, same))
        self.assertEqual(same, before, "static sea re-ran the prepass (accumulation restarts every frame)")

        # R4: same time twice -> close images
        noise = mean_abs_diff(sea, sea_again)
        print("R4 same-time mean |diff|: %.2f / 255" % noise)

        self.ipc.call("water.set_time", time_mode="static", time_seconds=47.5)
        _, _, sea_later = self.render("ocean_t47")
        after = int(self.ipc.call("water.rt_status")["prepass_count"])
        moved = mean_abs_diff(sea, sea_later)
        print("R3 new time: prepass %d -> %d, mean |diff| %.2f / 255" % (same, after, moved))
        self.assertGreater(after, same, "new water time did not re-run the RT wave prepass")
        self.assertGreater(moved, noise * 1.5, "waves did not move between t=40 and t=47.5")
        self.assertLess(noise, 6.0, "same water time renders differ beyond path tracer noise")


if __name__ == "__main__":
    unittest.main(verbosity=2)
