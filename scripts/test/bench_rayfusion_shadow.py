"""Measure RayFusion shadow on/off through the external Player IPC channel.

Run from a separate terminal while the target Player is already open; this
script never launches an application.  The temporary ``rt_shadow`` override
is restored even when sampling or JSON output fails.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _telemetry(call):
    payload = call("viewport.frame_telemetry") or {}
    timings = call("viewport.frame_timings") or {}
    frame = call("player.display") or {}
    return {
        "frame": frame.get("frame"),
        "visible_triangles": _number(payload.get("visible_triangles")),
        "full_triangles": _number(payload.get("full_triangles")),
        "lod_triangles": _number(payload.get("lod_triangles")),
        "proxy_triangles": _number(payload.get("proxy_triangles")),
        "lod_instances": _number(payload.get("lod_instances")),
        "occluded_instances": _number(payload.get("occluded_instances")),
        "last_frame_drain_wait_ms": _number(payload.get("last_frame_drain_wait_ms")),
        "slot_wait_ms": _number(payload.get("slot_wait_ms")),
        "cpu_record_ms": _number(payload.get("cpu_record_ms")),
        "presented_fps": _number((frame.get("frame") or {}).get("presented_fps")),
        "submit_ms": _number(payload.get("submit_ms")),
        "shadow_views_total": _number(payload.get("shadow_views_total")),
        "shadow_views_dirty": _number(payload.get("shadow_views_dirty")),
        "shadow_views_cached": _number(payload.get("shadow_views_cached")),
        "frame_gpu_mean_ms": _number(timings.get("frame_gpu_mean_ms")),
        "frame_gpu_p95_ms": _number(timings.get("frame_gpu_p95_ms")),
        "stages": timings.get("stages"),
    }


def _summarize(samples):
    result = {"samples": samples, "count": len(samples)}
    for key in (
        "presented_fps",
        "visible_triangles",
        "full_triangles",
        "lod_triangles",
        "proxy_triangles",
        "lod_instances",
        "occluded_instances",
        "last_frame_drain_wait_ms",
        "slot_wait_ms",
        "cpu_record_ms",
        "submit_ms",
        "frame_gpu_mean_ms",
        "frame_gpu_p95_ms",
        "shadow_views_dirty",
        "shadow_views_cached",
    ):
        values = [sample[key] for sample in samples if sample[key] is not None]
        result[key] = {
            "mean": statistics.mean(values) if values else None,
            "p95": (statistics.quantiles(values, n=20, method="inclusive")[18]
                    if len(values) >= 2 else (values[0] if values else None)),
        }
    return result


def measure(call, label, seconds, interval):
    call("viewport.reset_frame_timings")
    deadline = time.monotonic() + seconds
    samples = []
    while time.monotonic() < deadline:
        time.sleep(interval)
        samples.append(_telemetry(call))
    return {"label": label, **_summarize(samples)}


def _stage_summary(timings):
    """Keep the named stages useful even when a device omits GPU totals."""
    stages = timings.get("stages") or []
    if isinstance(stages, dict):
        return stages
    return {
        str(stage.get("name")): stage
        for stage in stages
        if isinstance(stage, dict) and stage.get("name")
    }


def _cpu_scopes(call):
    entries = call("perf.list") or []
    return {e["name"]: (e["count"], e["total_ms"]) for e in entries
            if isinstance(e, dict) and e.get("name", "").startswith(
                ("rayfusion.tlas.", "rayfusion.shadow."))}


def shadow_acceptance(before, after):
    """Report sampled invariants separately from the visual acceptance run."""
    keys = ("shadow_source_instances", "shadow_selected_instances",
            "shadow_excluded_instances", "shadow_extra_instances",
            "shadow_group_box_pairs", "shadow_group_box_overlaps",
            "shadow_blas_bytes", "shadow_plan_reserved_bytes", "shadow_group_width",
            "shadow_grouped_instances", "shadow_group_pending", "shadow_blas_builds",
            "shadow_blas_failures", "shadow_group_publications", "shadow_transfer_mode")
    if any(_number(data.get(k)) is None for data in (before, after) for k in keys):
        return {"state": "missing_counters"}
    errors = []
    for label, data in (("before", before), ("after", after)):
        source = data["shadow_source_instances"]
        extra = data["shadow_extra_instances"]
        selected = data["shadow_selected_instances"]
        if not source or selected + data["shadow_excluded_instances"] != source + extra:
            errors.append(label + ": selection")
        if not (data["shadow_grouped_instances"] <= extra <= min(4096, selected)):
            errors.append(label + ": expansion")
        if not 0 <= data["shadow_group_box_overlaps"] <= data["shadow_group_box_pairs"]:
            errors.append(label + ": bounds")
        if data["shadow_blas_bytes"] > 64 << 20 or data["shadow_plan_reserved_bytes"] > 32 << 20:
            errors.append(label + ": budget")
        if data["shadow_group_width"] not in (0, 8, 32, 128) or data["shadow_transfer_mode"] not in (0, 1, 2):
            errors.append(label + ": configuration")
    deltas = {key: after[key] - before[key] for key in (
        "shadow_blas_builds", "shadow_blas_failures", "shadow_group_publications")}
    if any(value < 0 for value in deltas.values()):
        errors.append("scene counters reset")
    if deltas["shadow_blas_failures"]:
        errors.append("build failure")
    if errors:
        state = "invalid"
    elif after["shadow_group_pending"]:
        state = "incomplete"
    elif after["shadow_group_width"] and not after["shadow_grouped_instances"]:
        state = "no_groups_exercised"
    elif deltas["shadow_blas_builds"] or deltas["shadow_group_publications"]:
        state = "building"
    else:
        state = "stable"
    pairs = after["shadow_group_box_pairs"]
    return {"state": state, "errors": errors, "delta": deltas,
            "box_overlap_fraction": after["shadow_group_box_overlaps"] / pairs if pairs else None}


def presentation_window(call, interval, warmup, seconds=20.0):
    """Sample presented FPS without GPU timers, readbacks or perf polling."""
    call("viewport.set_rt_shadow", enabled=True)
    current = call("rayfusion.raster_controls")
    call("rayfusion.set_raster_controls", gpu_timing=False, diagnostics=False,
         bands=current["bands"])
    time.sleep(warmup)
    applied = call("rayfusion.raster_controls")
    status = call("viewport.rt_shadow")
    if applied.get("gpu_timing") is not False or applied.get("diagnostics") is not False:
        raise RuntimeError("Player did not disable timing and diagnostics")
    if not status.get("enabled") or not status.get("ready"):
        raise RuntimeError("RT shadow unavailable for the presentation window")
    start = time.monotonic()
    values = []
    while time.monotonic() - start < seconds:
        time.sleep(interval)
        frame = (call("player.display") or {}).get("frame") or {}
        fps = _number(frame.get("presented_fps"))
        if fps is not None and fps > 0:
            values.append(fps)
    elapsed = time.monotonic() - start
    status = call("viewport.rt_shadow")
    if not values or not status.get("ready") or not status.get("enabled"):
        raise RuntimeError("No valid RT shadow presentation window")
    return {"seconds": elapsed, "count": len(values), "fps_mean": statistics.mean(values),
            "fps_median": statistics.median(values), "controls": applied}


def run(call, output, seconds, interval, warmup, phase8=False):
    tier = call("viewport.get_presentation_status")
    if tier["active_tier"] != "hybrid_rayfusion_rt":
        raise RuntimeError("Select Hybrid RayFusion RT before measuring shadow cost")
    wind = call("scatter.wind_hierarchy")
    if not wind["gpu_wind"] or (wind["plants"] and not wind["active"]):
        raise RuntimeError("Enable GPU foliage wind before measuring shadow cost")
    initial = call("viewport.rt_shadow")
    if not isinstance(initial, dict) or "enabled" not in initial:
        raise RuntimeError("viewport.rt_shadow did not expose enabled; use a compatible Player")
    restore = bool(initial["enabled"])
    controls = call("rayfusion.raster_controls")
    report = {
        "project": call("project.path"),
        "initial_render": initial,
        "tier": tier,
        "wind": {k: value for k, value in wind.items() if k != "sources"},
        "samples": [],
    }
    try:
        report["raster_controls"] = call(
            "rayfusion.set_raster_controls", gpu_timing=True, diagnostics=True,
            bands=controls["bands"])
        for enabled in (True, False):
            call("viewport.set_rt_shadow", enabled=enabled)
            time.sleep(warmup)
            status = call("viewport.rt_shadow")
            before = call("rayfusion.scene_as")
            scopes = _cpu_scopes(call)
            result = measure(call, "on" if enabled else "off", seconds, interval)
            timing = call("viewport.frame_timings") or {}
            result["scene_as"] = call("rayfusion.scene_as")
            after = result["scene_as"]
            result["cpu_scope_delta"] = {}
            for name, (count, total) in _cpu_scopes(call).items():
                n, ms = scopes.get(name, (0, 0))
                if count > n and total >= ms:
                    result["cpu_scope_delta"][name] = {
                        "count": count - n, "total_ms": total - ms,
                        "mean_ms": (total - ms) / (count - n),
                    }
            shadow_fields = (
                "shadow_source_instances",
                "shadow_selected_instances",
                "shadow_excluded_instances",
                "shadow_fallback_instances",
                "shadow_receiver_radius",
                "shadow_receiver_regions",
                "shadow_receiver_samples",
                "shadow_overflow_samples",
                "shadow_wind_instances", "shadow_lod1_instances", "shadow_triangles_saved",
                "shadow_private_bytes", "as_bytes",
                "shadow_group_width",
                "shadow_extra_instances",
                "shadow_grouped_instances",
                "shadow_group_box_pairs",
                "shadow_group_box_overlaps",
                "shadow_blas_bytes",
                "shadow_blas_builds",
                "shadow_blas_failures",
                "shadow_group_publications",
                "shadow_group_pending",
                "shadow_transfer_mode",
                "shadow_plan_reserved_bytes",
                "tlas_patched_instances",
                "tlas_reused_instances",
                "scatter_band_triangles_skipped",
                "scatter_bands_skipped",
                "scatter_lod1_instances",
                "scatter_lod2_instances",
            )
            result["as_delta"] = {
                name: after[name] - before[name]
                for name in ("builds", "tlas_recorded_refreshes", "tlas_sync_rebuilds",
                             "tlas_patched_instances", "tlas_reused_instances")
                if name in before and name in after and after[name] >= before[name]
            }
            # Keep the applied window next to its before/after values. These
            # are selection counters, not ray counts: source is the full scene
            # count and selected is the active TLAS count (shared when there
            # is no private TLAS). Excluded is source+extra-selected. Fallback is the
            # retained subset that skipped the shadow-volume test.
            result["shadow_selection"] = {
                "before": {name: before.get(name) for name in shadow_fields},
                "after": {name: after.get(name) for name in shadow_fields},
                "delta": {
                    name: after[name] - before[name]
                    for name in shadow_fields
                    if isinstance(before.get(name), (int, float))
                    and isinstance(after.get(name), (int, float))
                },
            }
            result["end_status"] = call("viewport.rt_shadow")
            if enabled:
                result["phase8"] = shadow_acceptance(before, after)
                if not status.get("ready") or not result["end_status"].get("ready"):
                    result["phase8"]["state"] = "unavailable"
            if enabled and wind["plants"]:
                result["wind_path_active"] = bool(
                    result["end_status"].get("ready") and after.get("shadow_wind_instances", 0)
                )
                if not result["wind_path_active"]:
                    result["phase8"]["wind_check"] = "no_visible_wind_instances"
            result["render"] = {
                "requested": enabled,
                "actual": bool(status.get("enabled")),
                "supported": bool(status.get("supported")),
                "ready": bool(status.get("ready")),
                "fallback": enabled and not status.get("ready", False),
                "status": status,
            }
            result["gpu_window"] = {
                key: timing.get(key) for key in ("frames", "frames_with_gpu", "frame_gpu_mean_ms",
                                                  "frame_gpu_p95_ms", "gpu_unsupported_reason")
            }
            result["stage_summary"] = _stage_summary(timing)
            result["timing_applied"] = timing.get("applied")
            result["timing_warnings"] = timing.get("warnings")
            report["samples"].append(result)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if phase8:
            report["presentation"] = presentation_window(call, interval, warmup)
    finally:
        try:
            call("viewport.set_rt_shadow", enabled=restore)
        finally:
            call("rayfusion.set_raster_controls", **controls)
        report["restored_rt_shadow"] = call("viewport.rt_shadow")["enabled"]
        if report["restored_rt_shadow"] != restore:
            raise RuntimeError("Could not restore the initial RT shadow setting")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--warmup", type=float, default=1.0)
    parser.add_argument("--phase8", action="store_true",
                        help="Also sample RT-on FPS for 20 seconds with diagnostics and timers off")
    parser.add_argument("--out", type=Path, default=Path("docs/dev/.captures") /
                        time.strftime("rayfusion_shadow_%Y%m%d_%H%M%S.json"))
    args = parser.parse_args()
    if args.interval <= 0 or args.seconds <= 0 or args.warmup < 0:
        parser.error("seconds and interval must be positive, warmup must be nonnegative")
    ipc = RtIpc(PLAYER_PIPE_NAME)
    try:
        report = run(ipc.call, args.out, args.seconds, args.interval, args.warmup, args.phase8)
        print(json.dumps({"output": str(args.out), "restored_rt_shadow": report["restored_rt_shadow"],
                          "phase8": report["samples"][0]["phase8"],
                          "presentation": report.get("presentation")}))
    finally:
        ipc.close()
