"""Water V4 W1 acceptance: one sea for the GPU and the CPU, wave sets, swell.

Needs RayTrophi Studio running with an EMPTY water world and the raster
viewport drawing frames. Run from a separate terminal:

    python scripts/test/test_water_w1_acceptance.py

What it proves (docs/dev/WATER_V4_ARCHITECTURE_PLAN.md, W1):
  B1  CPU wave query == GPU wave buffer at 256 random points: the CPU sums the
      long and mid bands of the SAME h0 the FFT animates. Against the cascades
      the CPU sums: max error < 3 % of Hm0 (bilinear + half float only);
      against all cascades the rms floor is the capillary band the CPU leaves
      out (fine_band_sigma_m); what remains beyond it < 3 % of Hm0. A boat that rocks with the right amplitude
      but the WRONG PHASE fails this, which is why it compares heights, not
      statistics.
  B2  a lake and an ocean in one scene get different wave sets and the probe
      of each matches its own spectrum (was: every body drew the first one's).
  B3  water.query_batch == water.query point by point.
  B4  swell adds its Hm0 in quadrature; frequency_scale is rejected.
  B5  water.status reports wave sets and renderer limits (K12).
  (64^2 vs 128^2 identity of the long waves is proven offline in
   tests/water_v4_core_test.cpp 16a: the FFT size is fixed per platform.)
"""

from __future__ import annotations

import math
import random
import time
import unittest

from rt_ipc import RtIpc, RtIpcError

PROBE_TIMEOUT_S = 10.0


class WaterW1Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ipc = RtIpc()
        status = cls.ipc.call("water.status")
        if int(status.get("body_count", 0)) != 0:
            raise unittest.SkipTest("water world is not empty: run on a scene without water")
        cls.ocean_id = int(cls.ipc.call(
            "water.create", name="__w1_ocean", kind="ocean", preset="stormy_ocean",
            is_infinite=True, elevation=0.0, default_depth=60.0)["body"]["id"])
        cls.lake_id = None
        cls.ipc.call("water.set_time", time_mode="static", time_seconds=321.0)

    @classmethod
    def tearDownClass(cls) -> None:
        for body in (cls.lake_id, cls.ocean_id):
            if body is None:
                continue
            try:
                cls.ipc.call("water.remove", id=body)
            except Exception:
                pass
        try:
            cls.ipc.call("water.set_time", time_mode="realtime")
        except Exception:
            pass

    # ---------------------------------------------------------------- helpers

    def probe(self, body_id: int | None = None, points=None) -> dict:
        params = {"arm": True}
        if body_id is not None:
            params["id"] = body_id
        request = int(self.ipc.call("water.wave_probe", **params)["request"])
        deadline = time.monotonic() + PROBE_TIMEOUT_S
        while time.monotonic() < deadline:
            r = self.ipc.call("water.wave_probe")
            if r.get("valid") and int(r.get("serial", 0)) == request:
                if points is not None:
                    r = self.ipc.call("water.wave_probe", points=points)
                return r
            if r.get("last_error"):
                self.fail("wave probe failed: " + r["last_error"])
            time.sleep(0.05)
        self.fail("wave probe timed out: is the raster viewport drawing frames?")

    @staticmethod
    def random_points(n: int, seed: int, cx=0.0, cz=0.0, half=500.0):
        rng = random.Random(seed)
        return [[cx + rng.uniform(-half, half), cz + rng.uniform(-half, half)] for _ in range(n)]

    # ------------------------------------------------------------------ tests

    def test_b1_cpu_matches_gpu(self) -> None:
        for preset in ("calm_ocean", "stormy_ocean"):
            self.ipc.call("water.set_preset", id=self.ocean_id, preset=preset)
            for t in (321.0, 1777.25):
                self.ipc.call("water.set_time", time_mode="static", time_seconds=t)
                r = self.probe(points=self.random_points(256, int(t)))
                c = r["compare"]
                print(f"{preset} t={t}: Hm0 {c['hm0_grid_m']:.3f} m  long max "
                      f"{c['max_error_long_m']:.4f} m ({100 * c['max_error_long_rel_hm0']:.2f} %)  "
                      f"all rms {c['rms_error_m']:.4f} m ({100 * c['rms_error_rel_hm0']:.2f} %)  "
                      f"fine sigma {c['fine_band_sigma_m']:.4f} m")
                self.assertLess(c["max_error_long_rel_hm0"], 0.03,
                                "CPU query and GPU long/mid bands disagree (phase or amplitude)")
                # The CPU leaves out the capillary cascade on purpose, so the
                # all-cascade rms floor IS fine_band_sigma_m. What is left after
                # removing it must stay small.
                residual = math.sqrt(max(c["rms_error_m"] ** 2 - c["fine_band_sigma_m"] ** 2, 0.0))
                print(f"    residual beyond the fine band {residual:.4f} m "
                      f"({100 * residual / c['hm0_grid_m']:.2f} %)")
                self.assertLess(residual / c["hm0_grid_m"], 0.03)
                self.assertLess(c["rms_error_m"], 1.25 * c["fine_band_sigma_m"] + 0.03 * c["hm0_grid_m"])
                # Not a trivial pass: the sea actually moves at these points.
                spread = max(c["gpu_height_m"]) - min(c["gpu_height_m"])
                self.assertGreater(spread, 0.5 * c["hm0_grid_m"])
        self.ipc.call("water.set_preset", id=self.ocean_id, preset="stormy_ocean")

    def test_b2_lake_and_ocean_have_their_own_sea(self) -> None:
        lake = self.ipc.call(
            "water.create", name="__w1_lake", kind="lake", preset="lake",
            elevation=5.0, default_depth=6.0, is_infinite=False,
            bounds_min=[1000.0, -10.0, 1000.0], bounds_max=[1200.0, 6.0, 1200.0],
            input_priority=10)["body"]
        type(self).lake_id = int(lake["id"])
        status = self.ipc.call("water.status")
        sets = status["wave_sets"]["sets"]
        self.assertEqual(len(sets), 2, f"expected 2 wave sets, got {sets}")
        lake_get = self.ipc.call("water.get", id=self.lake_id)["body"]["derived"]
        ocean_get = self.ipc.call("water.get", id=self.ocean_id)["body"]["derived"]
        self.assertNotEqual(lake_get["wave_set"], ocean_get["wave_set"])
        self.assertLess(lake_get["hm0_m"], 0.5 * ocean_get["hm0_m"])
        lake_probe = self.probe(self.lake_id, self.random_points(128, 7, 1100.0, 1100.0, 90.0))
        ocean_probe = self.probe(self.ocean_id)
        ratio_lake = lake_probe["hm0_measured_m"] / lake_probe["expected"]["hm0_grid_m"]
        ratio_ocean = ocean_probe["hm0_measured_m"] / ocean_probe["expected"]["hm0_grid_m"]
        print(f"lake set {lake_probe['wave_set']} ratio {ratio_lake:.3f}, "
              f"ocean set {ocean_probe['wave_set']} ratio {ratio_ocean:.3f}, "
              f"lake cpu/gpu max {lake_probe['compare']['max_error_long_m']:.4f} m")
        self.assertNotEqual(lake_probe["wave_set"], ocean_probe["wave_set"])
        self.assertLess(abs(ratio_lake - 1.0), 0.15)
        self.assertLess(abs(ratio_ocean - 1.0), 0.15)
        self.assertLess(lake_probe["compare"]["max_error_long_rel_hm0"], 0.03)
        # The CPU query answers with the lake's waves inside the lake.
        q = self.ipc.call("water.query", position=[1100.0, 0.0, 1100.0])
        self.assertEqual(int(q["body_id"]), self.lake_id)
        self.assertEqual(q["wave_set"], lake_get["wave_set"])

    def test_b3_batch_equals_single(self) -> None:
        pts = [[12.5, -1.0, -40.0], [300.0, 0.0, 77.0], [-900.0, 2.0, 410.0]]
        batch = self.ipc.call("water.query_batch", points=pts)
        self.assertEqual(batch["count"], 3)
        for i, p in enumerate(pts):
            single = self.ipc.call("water.query", position=p)
            self.assertAlmostEqual(batch["height"][i], single["height"], places=4)
            self.assertEqual(batch["wave_set"][i], single["wave_set"])
        with self.assertRaises(RtIpcError):
            self.ipc.call("water.query_batch", points=[[1.0, 2.0]])

    def test_b4_swell_and_rejections(self) -> None:
        self.ipc.call("water.set_preset", id=self.ocean_id, preset="calm_ocean")
        base = self.ipc.call("water.get", id=self.ocean_id)["body"]["derived"]["hm0_m"]
        self.ipc.call("water.update", id=self.ocean_id,
                      waves={"swell_hm0_m": 1.5, "swell_period_s": 12.0,
                             "swell_direction_rad": 0.8})
        d = self.ipc.call("water.get", id=self.ocean_id)["body"]["derived"]
        expected = math.hypot(base, 1.5)
        print(f"wind Hm0 {base:.3f} + swell 1.5 -> {d['hm0_m']:.3f} (quadrature {expected:.3f}), "
              f"swell wavelength {d['swell_wavelength_m']:.1f} m")
        self.assertAlmostEqual(d["hm0_m"], expected, delta=0.1 * expected)
        self.assertGreater(d["swell_wavelength_m"], 150.0)
        r = self.probe(points=self.random_points(128, 99))
        self.assertLess(r["compare"]["max_error_long_rel_hm0"], 0.03)
        self.ipc.call("water.update", id=self.ocean_id, waves={"swell_hm0_m": 0.0})
        with self.assertRaises(RtIpcError):
            self.ipc.call("water.update", id=self.ocean_id, waves={"frequency_scale": 1.0})
        with self.assertRaises(RtIpcError):
            self.ipc.call("water.update", id=self.ocean_id, waves={"swell_hm0_m": -1.0})
        self.ipc.call("water.set_preset", id=self.ocean_id, preset="stormy_ocean")

    def test_b5_status_reports_sets_and_limits(self) -> None:
        s = self.ipc.call("water.status")
        self.assertIn("wave_sets", s)
        self.assertIn("limits", s)
        self.assertGreaterEqual(s["wave_sets"]["max_sets"], 2)
        self.assertEqual(s["wave_sets"]["cascades"], 4)
        self.assertEqual(s["limits"]["undrawn_body_ids"], [])
        self.assertEqual(s["wave_sets"]["overflow_body_ids"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
