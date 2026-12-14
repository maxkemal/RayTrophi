import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_player_atmosphere_perf import _delta, collider_rates, counters, window_delta


class _FakeIpc:
    def __init__(self, telemetry, mesh=None):
        self.telemetry = telemetry
        self.mesh = mesh if mesh is not None else {}

    def __call__(self, method):
        if method == "viewport.frame_telemetry":
            return self.telemetry
        if method == "viewport.status":
            return {"mesh_updates": self.mesh}
        raise AssertionError(method)


class PlayerPerfCounterTests(unittest.TestCase):
    def test_new_counters_are_read(self):
        sample = counters(_FakeIpc({
            "frames_submitted": 12,
            "resource_drains": 3,
            "resource_drain_wait_ms": 4.5,
            "last_frame_drain_wait_ms": 1.25,
            "last_drain_reason": "scene_lights",
            "last_frame_instance_uploads": 7,
            "last_frame_instance_upload_bytes": 448,
            "shadow_views_total": 24,
            "shadow_views_dirty": 2,
            "shadow_views_cached": 22,
            "submit_ms": 0.031,
        }, {"raster_transform_batches": 5, "raster_rebuilds": 1}))
        self.assertEqual(sample["submitted"], 12)
        self.assertEqual(sample["drain_wait_ms"], 4.5)
        self.assertEqual(sample["last_drain_reason"], "scene_lights")
        self.assertEqual(sample["upload_bytes"], 448)
        self.assertEqual(sample["shadow_cached"], 22)
        self.assertAlmostEqual(sample["submit_ms"], 0.031)

    def test_old_player_payload_defaults_unknown_fields(self):
        sample = counters(_FakeIpc({"frames_submitted": 4, "resource_drains": 0}))
        self.assertEqual(sample["submitted"], 4)
        self.assertIsNone(sample["drain_wait_ms"])
        self.assertIsNone(sample["last_drain_reason"])
        self.assertIsNone(sample["uploads"])
        self.assertIsNone(sample["shadow_total"])
        self.assertIsNone(sample["submit_ms"])

    def test_cumulative_delta_rejects_rollback(self):
        self.assertEqual(_delta(8, 3), 5)
        self.assertIsNone(_delta(2, 3))
        self.assertIsNone(_delta(None, 3))

    def test_window_uses_submitted_frames_only_for_wait(self):
        first = counters(_FakeIpc({"frames_submitted": 9, "resource_drain_wait_ms": 4}))
        last = dict(first, submitted=13, drain_wait_ms=10, batches=45)
        self.assertEqual(window_delta(first, last)["drain_wait_ms_per_submit"], 1.5)
        self.assertIsNone(window_delta(first, first)["drain_wait_ms_per_submit"])
        self.assertIsNone(window_delta(last, first)["drain_wait_ms_per_submit"])
        self.assertIsNone(window_delta(first, last)["batches"])

    def test_collider_rates_use_simulation_steps(self):
        scopes = {"sim.timeline.step": [4, 1, 2], "sim.collider.obb_hit": [18, 0, 0]}
        self.assertEqual(collider_rates(scopes), {"sim.collider.obb_hit": 4.5})
        self.assertIsNone(collider_rates({}))


if __name__ == "__main__":
    unittest.main()
