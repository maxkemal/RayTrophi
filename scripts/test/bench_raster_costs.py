"""Compare raster profiling, wind and indexed LOD draws in an open RoadValley Player."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import statistics
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def cases():
    # Match wind and draw settings when isolating instrumentation. Repeat
    # the full-quality baseline at the end to detect clock/thermal drift.
    for bands, wind in ((False, True), (True, True), (True, False), (False, False)):
        yield wind, bands, False, False
        yield wind, bands, True, False
        yield wind, bands, True, True
    yield True, False, False, False


def sample(call, camera, case, seconds, warmup):
    wind, bands, timing, diagnostics = case
    settings = dict(gpu_timing=timing, diagnostics=diagnostics, bands=bands)
    if call("viewport.gpu_wind")["enabled"] != wind:
        call("viewport.set_gpu_wind", enabled=wind)
    call("rayfusion.set_raster_controls", **settings)
    time.sleep(warmup)
    if call("rayfusion.raster_controls") != settings:
        raise RuntimeError("Raster controls did not apply")
    if call("viewport.gpu_wind")["enabled"] != wind:
        raise RuntimeError("Wind switch did not apply")
    if wind and not call("scatter.wind_hierarchy")["active"]:
        raise RuntimeError("Hierarchical wind inactive")
    call("viewport.reset_frame_timings")
    first = call("viewport.frame_telemetry")
    start = time.monotonic()
    time.sleep(seconds)
    last = call("viewport.frame_telemetry")
    elapsed = time.monotonic() - start
    frames = last["frames_submitted"] - first["frames_submitted"]
    stats = call("viewport.frame_timings")
    view = call("camera.get")
    if any(math.dist(view[k], camera[k]) > 0.002 for k in ("position", "target")):
        raise RuntimeError("Camera moved during benchmark")
    if frames <= 0 or not last["hiz_occlusion"]:
        raise RuntimeError("No submitted frames or Hi-Z inactive")
    if call("viewport.get_presentation_status")["active_tier"] != "fast_raster":
        raise RuntimeError("Fast Raster inactive")
    applied = stats["applied"]
    if (applied["rt_shadow_ready"] or applied["quality_preset"] != "full"
            or (applied["width"], applied["height"]) != (1920, 1080)):
        raise RuntimeError("Expected native Full 1080p raster without RT shadows")
    if bool(stats["frames_with_gpu"]) != timing:
        raise RuntimeError("GPU timestamp state mismatch or unsupported device")
    scene = call("rayfusion.scene_as") if diagnostics else {}
    # A minimized or background window can submit frames without presenting.
    presented = (call("player.display").get("frame") or {}).get("presented_fps")
    result = dict(wind=wind, **settings, frames=frames, seconds=elapsed,
                  presented_fps=presented if presented and presented > 0 else None,
                  submitted_fps=frames/elapsed, ms=1000*elapsed/frames,
                  visible_triangles=last["visible_triangles"],
                  resource_drains=last["resource_drains"]-first["resource_drains"],
                  drain_ms=last["resource_drain_wait_ms"]-first["resource_drain_wait_ms"],
                  gpu_frames=stats["frames_with_gpu"],
                  gpu_mean_ms=stats["frame_gpu_mean_ms"] if timing else None,
                  gpu_p95_ms=stats["frame_gpu_p95_ms"] if timing else None,
                  stages={s["name"]: s["gpu_mean_ms"] for s in stats["stages"]}
                         if timing else {},
                  scatter={k: v for k, v in scene.items() if k.startswith("scatter_")})
    if diagnostics and bands and not scene.get("scatter_bands_skipped"):
        result["warning"] = "No partial LOD reduction confirmed in this camera"
    return result


def summarize(rows):
    def ms(wind=True, bands=False, timing=False, diagnostics=False):
        return statistics.mean(row["ms"] for row in rows if
            (row["wind"], row["bands"], row["gpu_timing"], row["diagnostics"])
            == (wind, bands, timing, diagnostics))

    def stage(wind, bands, name):
        return next(row["stages"].get(name) for row in rows
                    if row["wind"] == wind and row["bands"] == bands
                    and row["gpu_timing"] and not row["diagnostics"])

    gpu = {}
    for name in ("gpu_cull", "depth_prepass", "main_pass"):
        regular, sliced, calm, calm_sliced = (
            stage(w, b, name) for w, b in ((True, False), (True, True),
                                           (False, False), (False, True)))
        if None not in (regular, sliced, calm, calm_sliced):
            gpu[name] = dict(bands_with_wind_ms=sliced-regular,
                             bands_without_wind_ms=calm_sliced-calm,
                             wind_without_bands_ms=regular-calm,
                             wind_with_bands_ms=sliced-calm_sliced)

    return dict(baseline_submitted_fps=1000/ms(), gpu_stage_deltas=gpu,
                default_submitted_fps=1000/ms(timing=True),
                repeated_baseline_delta_ms=rows[-1]["ms"]-rows[0]["ms"],
                bands_with_wind_ms=ms(True, True)-ms(),
                bands_without_wind_ms=ms(False, True)-ms(False),
                wind_without_bands_ms=ms()-ms(False),
                wind_with_bands_ms=ms(True, True)-ms(False, True),
                timestamps_ms=ms(timing=True)-ms(),
                diagnostics_ms=ms(timing=True, diagnostics=True)-ms(timing=True),
                band_diagnostics_ms=ms(True, True, True, True)-ms(True, True, True))


def run(call, path, seconds=5, warmup=2):
    if not all(math.isfinite(x) and x > 0 for x in (seconds, warmup)):
        raise ValueError("Expected positive sample and warmup durations")
    project = call("project.path")
    if Path(project).name.lower() != "roadvalley.rtp":
        raise RuntimeError("Open RoadValley in Player")
    display = call("player.display")
    if (not display["continuous"] or display["pacing_hz"] or
            display["render"] != [1920, 1080] or call("viewport.status")["capture_enabled"]
            or call("viewport.quality")["preset"] != "full"):
        raise RuntimeError("Use continuous Full 1920x1080, pacing 0, capture off")
    controls = call("rayfusion.raster_controls")
    tier = call("viewport.get_presentation_status")["requested_tier"]
    taa = call("viewport.taa")
    wind = call("viewport.gpu_wind")["enabled"]
    shadow = call("viewport.rt_shadow")["enabled"]
    hiz = call("viewport.hiz_occlusion")["enabled"]
    cam = call("camera.get")
    report = dict(project=project, camera=cam, samples=[], restored=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as restore:
        restore.callback(call, "rayfusion.set_raster_controls", **controls)
        restore.callback(call, "viewport.set_gpu_wind", enabled=wind)
        restore.callback(call, "viewport.set_hiz_occlusion", enabled=hiz)
        restore.callback(call, "viewport.set_taa", enabled=taa["enabled"],
                         samples=taa["target_samples"])
        restore.callback(call, "viewport.set_rt_shadow", enabled=shadow)
        restore.callback(call, "viewport.set_presentation_tier", tier=tier)
        call("viewport.set_rt_shadow", enabled=False)
        call("viewport.set_presentation_tier", tier="fast_raster")
        call("viewport.set_taa", enabled=False, samples=taa["target_samples"])
        call("viewport.set_hiz_occlusion", enabled=True)
        for case in cases():
            row = sample(call, cam, case, seconds, warmup)
            report["samples"].append(row)
            path.write_text(json.dumps(report, indent=2), encoding="utf8")
    report["restored"] = (
        call("rayfusion.raster_controls") == controls and
        call("viewport.get_presentation_status")["requested_tier"] == tier and
        call("viewport.gpu_wind")["enabled"] == wind and
        call("viewport.hiz_occlusion")["enabled"] == hiz and
        call("viewport.taa")["enabled"] == taa["enabled"] and
        call("viewport.taa")["target_samples"] == taa["target_samples"] and
        call("viewport.rt_shadow")["enabled"] == shadow)
    report["summary"] = summarize(report["samples"])
    path.write_text(json.dumps(report, indent=2), encoding="utf8")
    if not report["restored"]:
        raise RuntimeError("Could not verify restoration")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--out", type=Path, default=Path("docs/dev/.captures") /
                        time.strftime("raster_costs_%Y%m%d_%H%M%S.json"))
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME)
    try:
        report = run(ipc.call, args.out, args.seconds, args.warmup)
        print(args.out, json.dumps(report["summary"], indent=2))
    finally:
        ipc.close()
