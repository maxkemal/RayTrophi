"""Read-only probe for directional shadow-cascade reuse and atlas cost.

Run from a separate terminal while Studio or Player is open::

    python scripts/test/probe_shadow_cascades.py --player --seconds 4

The probe is deliberately tolerant of older executables: missing timing data
is reported as ``unsupported`` instead of being mistaken for zero work.
"""
import argparse
import json
import math
import statistics
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc, RtIpcError

CASCADE_FIELDS = ("views", "cached", "deferred", "full", "stores", "restores",
                  "static_draws", "dynamic_draws", "changed_skin",
                  "changed_scatter", "changed_other", "copy_bytes")


def _number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def _delta(old, new):
    """Delta for a monotonic counter; ``None`` means absent/invalid.

    A backwards jump is a counter reset. Returning the new value keeps the
    first post-reset window useful and prevents negative deltas.
    """
    old, new = _number(old), _number(new)
    if old is None or new is None:
        return None
    return new - old if new >= old else new


def cascade_deltas(before, after):
    """Return per-cascade cumulative-counter deltas, reset-aware."""
    left = (before or {}).get("cascades", [])
    right = (after or {}).get("cascades", [])
    rows = []
    for index in range(max(len(left), len(right))):
        a = left[index] if index < len(left) and isinstance(left[index], dict) else {}
        b = right[index] if index < len(right) and isinstance(right[index], dict) else {}
        rows.append({field: _delta(a.get(field), b.get(field)) for field in CASCADE_FIELDS})
    return rows


def _stage(timings, wanted):
    """Find a named GPU stage in current and older timing shapes."""
    timings = timings or {}
    stages = timings.get("stages", [])
    if isinstance(stages, dict):
        stages = [dict(row, name=name) if isinstance(row, dict) else {"name": name}
                  for name, row in stages.items()]
    for stage in stages if isinstance(stages, list) else []:
        if not isinstance(stage, dict) or str(stage.get("name", "")).lower() != wanted:
            continue
        if "gpu_mean_ms" not in stage and "gpu_ms" in stage:
            stage = dict(stage)
            stage["gpu_mean_ms"] = stage["gpu_ms"]
        return stage
    # Compatibility with an early flat timing shape.
    value = next((_number(timings.get(key)) for key in
                  (wanted + "_gpu_ms", wanted + "_ms") if _number(timings.get(key)) is not None), None)
    return {"gpu_mean_ms": value} if value is not None else None


def _atlas_value(timings):
    return _stage(timings, "shadow_atlas")


def _cloud_value(timings):
    return _stage(timings, "cloud_raster")


def _rolling_mean(stage):
    return _number((stage or {}).get("gpu_mean_ms"))


def _latest_p95(stage):
    return _number((stage or {}).get("gpu_p95_ms"))


def summarize(values):
    values = [float(value) for value in values if _number(value) is not None]
    if not values:
        return {"samples": 0, "median_ms": None, "p95_ms": None}
    ordered = sorted(values)
    # Linear interpolation agrees with statistics.quantiles and is stable for n=1.
    rank = (len(ordered) - 1) * .95
    lo, hi = math.floor(rank), math.ceil(rank)
    p95 = ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
    return {"samples": len(values), "median_ms": statistics.median(values), "p95_ms": p95}


def sample(ipc, seconds=4.0, interval=0.25, sleep=time.sleep):
    """Collect a read-only report from an already connected IPC client."""
    try:
        first = ipc.call("viewport.frame_timings")
        camera = ipc.call("camera.get")
    except (RtIpcError, KeyError) as exc:
        return {"status": "unsupported", "reason": str(exc)}
    first = first if isinstance(first, dict) else {}
    dirty0 = first.get("shadow_dirty_reasons")
    if not isinstance(dirty0, dict) or not isinstance(dirty0.get("cascades"), list):
        return {"status": "unsupported", "reason": "shadow cascade counters unavailable"}
    if first.get("gpu_supported") is False or first.get("frames_with_gpu") == 0:
        return {"status": "unsupported", "reason": "GPU timing unavailable"}
    values = []
    cloud_values = []
    atlas = _atlas_value(first)
    value = _rolling_mean(atlas)
    if value is not None:
        values.append(value)
    cloud = _cloud_value(first)
    value = _rolling_mean(cloud)
    if value is not None:
        cloud_values.append(value)
    latest_atlas_p95 = _latest_p95(atlas)
    latest_cloud_p95 = _latest_p95(cloud)
    end = time.monotonic() + max(0.0, seconds)
    last = first
    camera_end = camera
    try:
        while time.monotonic() < end:
            sleep(max(0.0, min(interval, end - time.monotonic())))
            last = ipc.call("viewport.frame_timings")
            if last.get("gpu_supported") is False or last.get("frames_with_gpu") == 0:
                return {"status": "unsupported", "reason": "GPU timing unavailable"}
            atlas = _atlas_value(last)
            value = _rolling_mean(atlas)
            if value is not None:
                values.append(value)
            cloud = _cloud_value(last)
            value = _rolling_mean(cloud)
            if value is not None:
                cloud_values.append(value)
            latest_atlas_p95 = _latest_p95(atlas)
            latest_cloud_p95 = _latest_p95(cloud)
        camera_end = ipc.call("camera.get")
    except RtIpcError as exc:
        return {"status": "unsupported", "reason": str(exc)}
    dirty1 = (last or {}).get("shadow_dirty_reasons")
    if not isinstance(dirty1, dict) or not isinstance(dirty1.get("cascades"), list):
        return {"status": "unsupported", "reason": "final shadow timing unavailable"}
    rows = cascade_deltas(dirty0, dirty1)
    active = any((row["views"] or 0) > 0 for row in rows)
    mismatches = []
    for index, row in enumerate(rows):
        outcomes = [row[k] for k in ("cached", "deferred", "full", "stores", "restores")]
        if None not in outcomes and sum(outcomes) != row["views"]:
            mismatches.append(index)
    return {"status": "ok", "frames": _delta(dirty0.get("frames"), dirty1.get("frames")),
            "active_directional_views": active,
            "counter_mismatches": mismatches,
            "camera_endpoints_match": all((camera or {}).get(k) is not None and
                                          camera[k] == (camera_end or {}).get(k)
                                          for k in ("position", "target")),
            "quality": last.get("applied", {}).get("quality_preset"),
            "latest_frame_gpu_mean_ms": last.get("frame_gpu_mean_ms"),
            "latest_frame_gpu_p95_ms": last.get("frame_gpu_p95_ms"),
            "camera": {"start": {"position": (camera or {}).get("position"),
                                   "target": (camera or {}).get("target")},
                       "end": {"position": (camera_end or {}).get("position"),
                                 "target": (camera_end or {}).get("target")}},
            "atlas_gpu_ms": {"rolling_mean": summarize(values),
                              "latest_gpu_p95_ms": latest_atlas_p95},
            "cloud_raster_gpu_ms": {"rolling_mean": summarize(cloud_values),
                                     "latest_gpu_p95_ms": latest_cloud_p95},
            "cascades": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--interval", type=float, default=.25)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x > 0 for x in (args.seconds, args.interval)):
        parser.error("--seconds and --interval must be positive finite numbers")
    client = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    try:
        print(json.dumps(sample(client, args.seconds, args.interval), indent=2), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
