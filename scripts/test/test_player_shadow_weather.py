"""Offline checks for shadow split/fog counters, plus an opt-in read-only IPC snapshot."""
import argparse
import json
import time
import unittest


from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/src"
SCOPES = ("atmosphere.cloud.fog_rebuild", "atmosphere.cloud.local_weather",
          "raster.shadow.static_restore", "raster.shadow.static_store")


def _perf_map(rows):
    return {row["name"]: (row.get("count", 0), row.get("total_ms", 0.0)) for row in rows}


def _perf_delta(before, after, name):
    old = before.get(name, (0, 0.0))
    new = after.get(name)
    if old is None or new is None:
        return None
    count = new[0] - old[0]
    total_ms = new[1] - old[1]
    if count < 0 or total_ms < 0:
        return None
    return {"count": count, "total_ms": total_ms}


def _counter_delta(before, after, key):
    old = before.get(key)
    new = after.get(key)
    if not isinstance(old, (int, float)) or not isinstance(new, (int, float)):
        return None
    value = new - old
    return value if value >= 0 else None


def live_snapshot(ipc, interval_s=3.0):
    """Read two snapshots from an already-running Player; never mutates it."""
    before_perf = _perf_map(ipc.call("perf.list"))
    before_frame = ipc.call("viewport.frame_telemetry")
    time.sleep(interval_s)
    after_perf = _perf_map(ipc.call("perf.list"))
    after_frame = ipc.call("viewport.frame_telemetry")
    return {
        "perf": {name: _perf_delta(before_perf, after_perf, name) for name in SCOPES},
        "viewport": {key + "_delta": _counter_delta(before_frame, after_frame, key)
                     for key in ("frames_submitted", "resource_drains")},
        "telemetry": {
            "shadow_draw_calls": after_frame.get("shadow_draw_calls"),
            "shadow_views_dirty": after_frame.get("shadow_views_dirty"),
            "resource_drain_wait_ms": after_frame.get("resource_drain_wait_ms"),
            "last_drain_reason": after_frame.get("last_drain_reason"),
            "submit_ms": after_frame.get("submit_ms"),
        },
    }


class ShadowWeatherTests(unittest.TestCase):
    def test_depth_composition(self):
        # Two tile samples. A caster moves across the seam, then disappears.
        saved = [0.8, 0.7]
        for moving, expected in [([0.2, 1], [0.2, 0.7]), ([1, 0.3], [0.8, 0.3]),
                                 ([1, 1], [0.8, 0.7]), ([0.9, 0.9], [0.8, 0.7])]:
            self.assertEqual(list(map(min, saved, moving)), expected)

    def test_shadow_recording_order(self):
        source = (SRC / "Viewport/MaterialPreviewShadow.cpp").read_text(encoding="utf8")
        steps = ["state->staticDepth.reset(", "saved != 0 && saved == staticKey",
                 "drawTile(entry, false)", "atlas.image, stores, false",
                 "atlas.image, restores, true", "drawTile(entry, true)", "toSample.oldLayout"]
        positions = [source.index(step) for step in steps]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("view.tile < state->staticDepth.signatures.size()", source)
        self.assertIn("dirtyEntry.split && caster.dynamic != overlay", source)
        self.assertIn("shadowHashMix(staticKey, caster.contentHash)", source)
        header = (SRC / "Viewport/RasterShadowDepthCache.h").read_text(encoding="utf8")
        for token in ("depth.size / bytes", "RT_SHADOW_STATIC_DEPTH",
                      "VK_ATTACHMENT_LOAD_OP_LOAD", *SCOPES[2:]):
            self.assertIn(token, header)

    def test_fog_key(self):
        source = (SRC / "Atmosphere/AtmosphereLocalWeather.cpp").read_text(encoding="utf8")
        key = source[source.index("const float timeQ ="):source.index(SCOPES[0])]
        self.assertNotIn("world.cloudRevision()", key)
        for token in ("clouds.storms.enabled ? quantizeTime(cloud_time_s) : 0.0f",
                      "fogCloudInputKey(key, clouds)", "fnvValue(key, timeQ)", "key == g_fogKey"):
            self.assertIn(token, key)
        self.assertIn("std::floor(t / kFogTimeQuantumS)", source)
        self.assertIn("local.fog_strength", source)

    def test_new_and_reset_counters(self):
        self.assertEqual(_perf_delta({}, {"a": (1, 2)}, "a"), {"count": 1, "total_ms": 2})
        self.assertIsNone(_perf_delta({"a": (2, 3)}, {"a": (1, 2)}, "a"))
        self.assertIsNone(_perf_delta({}, {}, "a"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Read an already-running Player")
    args = parser.parse_args()
    if not args.live:
        return unittest.main(argv=["test_player_shadow_weather"], exit=False).result.wasSuccessful()
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc
    ipc = RtIpc(PLAYER_PIPE_NAME)
    try:
        print(json.dumps(live_snapshot(ipc), indent=2), flush=True)
    finally:
        ipc.close()
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
