"""Water V4 W0 acceptance: physical spectrum, external clock, determinism.

Needs RayTrophi Studio running with an EMPTY water world (the FFT is driven by
the FIRST water body, and the test creates its own ocean) and the raster
viewport drawing frames. Run from a separate terminal:

    python scripts/test/test_water_w0_acceptance.py

What it proves (docs/dev/WATER_V4_ARCHITECTURE_PLAN.md, W0):
  A1  derived Hm0 of the presets matches the calibrated numbers.
  A2  the GPU wave buffer's measured 4*sigma matches the CPU grid expectation:
      mean over 8 water times within +-5 %, every single time within +-10 %
      (one snapshot scatters ~4-8 %: that is statistics, not a bug).
  A3  same water time -> bit-identical buffer (hash); scrubbing back and the
      3600 s loop give the same hash; a held clock does not recompute.
  A4  timeline mode owns the clock (set_time refused); amplitude is rejected.
  A5  storm makes more whitecap foam than calm.
  A6  the new GPU stages report (water_waves).
"""

from __future__ import annotations

import statistics
import sys
import time
import unittest

from rt_ipc import RtIpc, RtIpcError

PROBE_TIMEOUT_S = 10.0


class WaterW0Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ipc = RtIpc()
        status = cls.ipc.call("water.status")
        if int(status.get("body_count", 0)) != 0:
            raise unittest.SkipTest(
                "water world is not empty: the FFT follows the FIRST body, so this "
                "test needs a scene without water bodies")
        cls.ocean_id = int(cls.ipc.call(
            "water.create", name="__w0_ocean", kind="ocean", preset="calm_ocean",
            is_infinite=True, elevation=0.0, default_depth=15.0)["body"]["id"])
        cls.ipc.call("water.set_time", time_mode="static", time_seconds=10.0)

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            cls.ipc.call("water.remove", id=cls.ocean_id)
        except Exception:
            pass
        try:
            cls.ipc.call("water.set_time", time_mode="realtime")
        except Exception:
            pass

    # ---------------------------------------------------------------- helpers

    def probe(self) -> dict:
        armed = self.ipc.call("water.wave_probe", arm=True)
        request = int(armed["request"])
        deadline = time.monotonic() + PROBE_TIMEOUT_S
        while time.monotonic() < deadline:
            r = self.ipc.call("water.wave_probe")
            if r.get("valid") and int(r.get("serial", 0)) == request:
                return r
            if r.get("last_error"):
                self.fail("wave probe failed: " + r["last_error"])
            time.sleep(0.05)
        self.fail("wave probe timed out: is the raster viewport drawing frames?")

    def set_static_time(self, t: float) -> None:
        self.ipc.call("water.set_time", time_mode="static", time_seconds=t)

    def set_preset(self, preset: str) -> dict:
        self.ipc.call("water.set_preset", id=self.ocean_id, preset=preset)
        return self.ipc.call("water.get", id=self.ocean_id)["body"]

    # ------------------------------------------------------------------ tests

    def test_a1_derived_hm0(self) -> None:
        expected = {"calm_ocean": 0.79, "stormy_ocean": 3.47, "lake": 0.11}
        for preset, hm0 in expected.items():
            body = self.set_preset(preset)
            derived = body["derived"]
            print(f"{preset}: Hm0 {derived['hm0_m']:.3f} m, grid {derived['hm0_grid_m']:.3f} m, "
                  f"Tp {derived['peak_period_s']:.2f} s")
            self.assertAlmostEqual(derived["hm0_m"], hm0, delta=0.1 * hm0)
        self.set_preset("calm_ocean")

    def test_a2_gpu_hm0_matches_grid(self) -> None:
        for preset in ("calm_ocean", "stormy_ocean"):
            self.set_preset(preset)
            ratios = []
            for k in range(8):
                self.set_static_time(37.0 + 113.0 * k)
                r = self.probe()
                ratios.append(r["hm0_measured_m"] / r["expected"]["hm0_grid_m"])
            mean = statistics.fmean(ratios)
            print(f"{preset}: measured/expected per time "
                  + " ".join(f"{x:.3f}" for x in ratios) + f"  mean {mean:.3f}")
            self.assertLess(abs(mean - 1.0), 0.05, f"{preset} mean ratio {mean:.3f}")
            for x in ratios:
                self.assertLess(abs(x - 1.0), 0.10, f"{preset} single ratio {x:.3f}")
        self.set_preset("calm_ocean")

    def test_a3_determinism_scrub_loop_hold(self) -> None:
        self.set_preset("calm_ocean")
        self.set_static_time(10.0)
        first = self.probe()
        self.set_static_time(20.0)
        other = self.probe()
        self.set_static_time(10.0)
        back = self.probe()
        self.set_static_time(10.0 + 3600.0)
        looped = self.probe()
        print(f"hash t=10 {first['hash']} t=20 {other['hash']} back {back['hash']} "
              f"loop {looped['hash']}")
        self.assertNotEqual(first["hash"], other["hash"], "time does not move the waves")
        self.assertEqual(first["hash"], back["hash"], "scrubbing back changed the buffer")
        self.assertEqual(first["hash"], looped["hash"], "the 3600 s loop is not seamless")
        # Held clock: a second probe at the same time reuses the buffer.
        held = self.probe()
        self.assertFalse(held["waves_computed_this_frame"], "static water is recomputed")
        self.assertEqual(held["hash"], first["hash"])

    def test_a4_clock_ownership_and_rejections(self) -> None:
        self.ipc.call("water.set_time", time_mode="timeline")
        try:
            with self.assertRaises(RtIpcError):
                self.ipc.call("water.set_time", time_seconds=5.0)
            with self.assertRaises(RtIpcError):
                self.ipc.call("water.set_time", advance_seconds=1.0)
        finally:
            self.ipc.call("water.set_time", time_mode="static", time_seconds=10.0)
        self.ipc.call("water.set_time", advance_seconds=0.5)
        self.assertAlmostEqual(self.ipc.call("water.status")["time_seconds"], 10.5, places=6)
        with self.assertRaises(RtIpcError):
            self.ipc.call("water.update", id=self.ocean_id, waves={"amplitude": 1.0})
        with self.assertRaises(RtIpcError):
            self.ipc.call("water.update", id=self.ocean_id, foam={"threshold": 0.5})

    def test_a5_storm_has_more_whitecaps(self) -> None:
        cover = {}
        for preset in ("calm_ocean", "stormy_ocean"):
            self.set_preset(preset)
            # Foam history needs small forward steps; walk 2 s at 30 Hz.
            for i in range(60):
                self.set_static_time(100.0 + i / 30.0)
                self.ipc.call("water.status")
            r = self.probe()
            cover[preset] = sum(r["foam_coverage"]) / len(r["foam_coverage"])
        print(f"foam coverage calm {cover['calm_ocean']:.4f} storm {cover['stormy_ocean']:.4f}")
        self.assertGreater(cover["stormy_ocean"], cover["calm_ocean"])
        self.set_preset("calm_ocean")

    def test_a6_gpu_stage_reports(self) -> None:
        self.ipc.call("water.set_time", time_mode="realtime")
        time.sleep(1.0)
        t = self.ipc.call("viewport.frame_timings")
        names = {s["name"]: s for s in t.get("stages", [])}
        for stage in ("water_waves", "water_surface", "water_surface_fsr",
                      "water_underwater", "transient_vfx"):
            self.assertIn(stage, names, f"stage {stage} not reported")
        print("water_waves gpu mean ms:", names["water_waves"].get("gpu_mean_ms"),
              "frames_ran:", names["water_waves"].get("frames_ran"))
        self.assertGreater(names["water_waves"].get("frames_ran", 0), 0)
        self.ipc.call("water.set_time", time_mode="static", time_seconds=10.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
