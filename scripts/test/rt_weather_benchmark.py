"""Measure Player weather cases through external IPC.

The benchmark never launches Player and does not move the camera.  With no
``--live`` it runs only the parser and telemetry normalization checks.  Live
mode requires an already running Player and restores every atmosphere edit via
``atmosphere.undo`` before moving to the next case.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path


def _number(value, default=0.0):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _perf_map(rows):
    return {row["name"]: (_number(row.get("count")), _number(row.get("total_ms")))
            for row in rows if isinstance(row, dict) and isinstance(row.get("name"), str)}


def _telemetry(payload):
    """Keep only stable counters shared by current and older Player builds."""
    return {
        "frames_submitted": _number(payload.get("frames_submitted")),
        "submit_ms": _number(payload.get("submit_ms")),
        "resource_drain_wait_ms": _number(payload.get("resource_drain_wait_ms")),
        "shadow_views_dirty": _number(payload.get("shadow_views_dirty")),
        "shadow_views_total": _number(payload.get("shadow_views_total")),
    }


def _delta(after, before):
    result = {}
    for key, value in after.items():
        if key == "submit_ms":
            # submit_ms is the latest frame's gauge, not a cumulative counter.
            continue
        old = before.get(key)
        result[key] = value - old if isinstance(old, (int, float)) and value >= old else None
    frames = result.get("frames_submitted") or 0
    result["submitted_frames"] = frames
    return result


def self_test():
    assert _telemetry({"frames_submitted": 7, "submit_ms": 14})["frames_submitted"] == 7
    assert _delta(_telemetry({"frames_submitted": 12, "submit_ms": 20}),
                  _telemetry({"frames_submitted": 10, "submit_ms": 16}))[
                      "submitted_frames"] == 2
    assert _perf_map([{"name": "weather", "count": 2, "total_ms": 3}])["weather"] == (2, 3)
    print("PASS offline weather benchmark telemetry")


def _operator(ipc, operation, config=None):
    return ipc.call("player.operator", operation=operation, config=config or {})


def _perf_delta(before, after):
    result = {}
    for name, (count, total) in after.items():
        old_count, old_total = before.get(name, (0, 0.0))
        if count >= old_count and total >= old_total and count > old_count:
            n = count - old_count
            result[name] = {"calls": n, "total_ms": total - old_total,
                            "avg_ms": (total - old_total) / n}
    return result


def run_live(seconds: float, output: Path | None):
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc

    ipc = RtIpc(PLAYER_PIPE_NAME)
    field_capture = None
    try:
        initial = _operator(ipc, "atmosphere.status")
        camera_before = ipc.call("camera.get")
        camera_pose = (camera_before.get("position"), camera_before.get("target"))
        if initial.get("cycle") or initial.get("timeline"):
            raise RuntimeError("Stop atmosphere cycle/timeline before benchmarking")
        if initial.get("surface_field", {}).get("active"):
            field_capture = _operator(ipc, "atmosphere.field_capture")
        cases = {
            "clear": {"coverage": 0.0, "rain_mm_h": 0.0, "form": "rain",
                       "surface": "none", "amount": 0.0, "auto_surface": False},
            "rain": {"temperature_c": 8.0, "coverage": 0.8, "rain_mm_h": 12.0, "form": "rain",
                     "surface": "wet", "amount": 0.6, "auto_surface": False},
            "snow": {"temperature_c": -8.0, "coverage": 0.8, "rain_mm_h": 12.0,
                     "form": "snow", "surface": "snow", "amount": 0.8,
                     "auto_surface": False},
        }
        report = {"project": ipc.call("project.path"), "camera": camera_before,
                  "field_captured": field_capture is not None, "cases": []}
        for name, patch in cases.items():
            changed = False
            try:
                _operator(ipc, "atmosphere.apply", patch)
                changed = True
                time.sleep(max(0.2, seconds * 0.25))
                before_perf = _perf_map(ipc.call("perf.list"))
                before_frame = _telemetry(ipc.call("viewport.frame_telemetry"))
                samples = []
                started = time.monotonic()
                for _ in range(max(1, int(seconds))):
                    time.sleep(seconds / max(1, int(seconds)))
                    sample = _telemetry(ipc.call("viewport.frame_telemetry"))
                    sample["wall_time_s"] = time.monotonic() - started
                    samples.append(sample)
                after_perf = _perf_map(ipc.call("perf.list"))
                after_frame = _telemetry(ipc.call("viewport.frame_telemetry"))
                camera_after = ipc.call("camera.get")
                assert (camera_after.get("position"), camera_after.get("target")) == camera_pose, \
                    "camera moved during benchmark"
                elapsed = max(samples[-1]["wall_time_s"], 1e-6)
                frame_delta = samples[-1]["frames_submitted"] - before_frame["frames_submitted"]
                report["cases"].append({
                    "name": name,
                    "atmosphere": _operator(ipc, "atmosphere.status"),
                    "telemetry_delta": _delta(after_frame, before_frame),
                    "telemetry_samples": samples,
                    "elapsed_s": elapsed,
                    "submitted_fps": frame_delta / elapsed if frame_delta >= 0 else None,
                    "perf": _perf_delta(before_perf, after_perf),
                    "surface_update_perf": _perf_delta(before_perf, after_perf).get(
                        "atmosphere.surface.update"),
                    "mean_submit_ms": statistics.mean(
                        [s["submit_ms"] for s in samples]) if samples else None,
                })
                print(name, report["cases"][-1]["telemetry_delta"], flush=True)
            finally:
                if changed:
                    _operator(ipc, "atmosphere.undo")
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if field_capture is not None:
            try:
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    if _operator(ipc, "atmosphere.status")["surface_field"]["active"]:
                        break
                    time.sleep(0.1)
                _operator(ipc, "atmosphere.field_restore", field_capture)
            except Exception as error:
                print("WARNING: atmosphere field restore failed:", error, flush=True)
        ipc.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="probe an already running Player")
    parser.add_argument("--seconds", type=float, default=4.0, help="seconds per case")
    parser.add_argument("--out", type=Path, help="optional JSON report path")
    args = parser.parse_args()
    self_test()
    if args.live:
        run_live(max(1.0, args.seconds), args.out)


if __name__ == "__main__":
    main()
