import unittest
from unittest.mock import patch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from probe_shadow_cascades import cascade_deltas, summarize, sample


class FakeIpc:
    def __init__(self, rows):
        self.rows = iter(rows)

    def call(self, method):
        if method == "camera.get":
            return {"position": [1, 2, 3], "target": [0, 1, 0]}
        return next(self.rows)


class ProbeTests(unittest.TestCase):
    def test_cascade_deltas_and_reset(self):
        before = {"cascades": [{"views": 4, "cached": 3, "copy_bytes": 8}]}
        after = {"cascades": [{"views": 7, "cached": 1, "copy_bytes": 2},
                               {"views": 2}]}
        before["cascades"].append({"views": 0})
        self.assertEqual(cascade_deltas(before, after)[0]["views"], 3)
        self.assertEqual(cascade_deltas(before, after)[0]["cached"], 1)
        self.assertEqual(cascade_deltas(before, after)[0]["copy_bytes"], 2)
        self.assertEqual(cascade_deltas(before, after)[1]["views"], 2)

    def test_summary_empty_and_percentile(self):
        self.assertEqual(summarize([]), {"samples": 0, "median_ms": None, "p95_ms": None})
        report = summarize([1, 2, 3, 4, 5])
        self.assertEqual(report["median_ms"], 3)
        self.assertEqual(report["p95_ms"], 4.8)

    def test_missing_counters_are_unsupported(self):
        result = sample(FakeIpc([{}]), seconds=0, sleep=lambda _: None)
        self.assertEqual(result["status"], "unsupported")

    def test_zero_atlas_is_real_zero(self):
        row = {"shadow_dirty_reasons": {"frames": 10, "cascades": [{"views": 1}]},
               "stages": [{"name": "shadow_atlas", "gpu_ms": 0}]}
        result = sample(FakeIpc([row]), seconds=0, sleep=lambda _: None)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["atlas_gpu_ms"]["rolling_mean"]["median_ms"], 0)

    def test_stage_samples_and_camera(self):
        first = {"gpu_supported": True, "frames_with_gpu": 1,
                 "shadow_dirty_reasons": {"frames": 4, "cascades": [{"views": 1}]},
                 "stages": [{"name": "shadow_atlas", "gpu_mean_ms": 2,
                              "gpu_p95_ms": 3}]}
        last = {"gpu_supported": True, "frames_with_gpu": 2,
                "shadow_dirty_reasons": {"frames": 6, "cascades": [{"views": 3}]},
                "stages": [{"name": "shadow_atlas", "gpu_mean_ms": 6,
                             "gpu_p95_ms": 7},
                           {"name": "cloud_raster", "gpu_mean_ms": 0.52,
                            "gpu_p95_ms": 0.76}]}
        with patch("probe_shadow_cascades.time.monotonic", side_effect=[0, 0, 0, 2]):
            result = sample(FakeIpc([first, last]), seconds=1, interval=1,
                            sleep=lambda _: None)
        self.assertEqual(result["camera"]["start"]["target"], [0, 1, 0])
        self.assertEqual(result["camera"]["end"]["position"], [1, 2, 3])
        self.assertEqual(result["cascades"][0]["views"], 2)
        self.assertEqual(result["atlas_gpu_ms"]["rolling_mean"]["median_ms"], 4)
        self.assertEqual(result["atlas_gpu_ms"]["latest_gpu_p95_ms"], 7)
        self.assertEqual(result["cloud_raster_gpu_ms"]["latest_gpu_p95_ms"], 0.76)
        self.assertTrue(result["camera_endpoints_match"])
        self.assertTrue(result["active_directional_views"])

    def test_inactive_window_with_historical_views(self):
        row = {"shadow_dirty_reasons": {"frames": 8, "cascades": [{"views": 44}]}}
        result = sample(FakeIpc([row]), seconds=0)
        self.assertFalse(result["active_directional_views"])

    def test_outcomes_partition_all_views(self):
        counts = dict(views=0, cached=0, deferred=0, full=0, stores=0, restores=0)
        first = {"shadow_dirty_reasons": {"frames": 8, "cascades": [counts, counts]}}
        last = {"shadow_dirty_reasons": {"frames": 12, "cascades": [
            dict(counts, views=4, full=1, stores=1, restores=2),
            dict(counts, views=4, cached=1, deferred=2)]}}
        with patch("probe_shadow_cascades.time.monotonic", side_effect=[0, 0, 0, 2]):
            result = sample(FakeIpc([first, last]), seconds=1, sleep=lambda _: None)
        self.assertEqual(result["counter_mismatches"], [1])

    def test_gpu_unsupported_and_no_active_views(self):
        row = {"gpu_supported": False, "frames_with_gpu": 0,
               "shadow_dirty_reasons": {"frames": 1, "cascades": [{"views": 0}]}}
        result = sample(FakeIpc([row]), seconds=0, sleep=lambda _: None)
        self.assertEqual(result["status"], "unsupported")
        row["gpu_supported"], row["frames_with_gpu"] = True, 1
        result = sample(FakeIpc([row]), seconds=0, sleep=lambda _: None)
        self.assertFalse(result["active_directional_views"])


if __name__ == "__main__":
    unittest.main()
