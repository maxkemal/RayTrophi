"""Benchmark a stationary open Player. No project writes. Restores transient settings."""
import argparse
import json
from pathlib import Path
import statistics
import time
from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def profile(call):
    return {x["name"]: (x["count"], x["total_ms"]) for x in call("perf.list")}


def camera(call):
    data = call("camera.get")
    return [data[k] for k in ("position", "target", "fov")]


def _number(mapping, key, default=None):
    """Read a telemetry number while accepting older Player payloads."""
    value = mapping.get(key, default)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def counters(call):
    t = call("viewport.frame_telemetry")
    return counters_from_payload(t, call("viewport.status").get("mesh_updates", {}))


def counters_from_payload(t, mesh=None):
    """Normalize one telemetry payload without requiring another IPC query."""
    m = mesh or {}
    return {
        "submitted": int(_number(t, "frames_submitted", 0)),
        "drains": int(_number(t, "resource_drains", 0)),
        "drain_wait_ms": _number(t, "resource_drain_wait_ms"),
        "last_drain_wait_ms": _number(t, "last_frame_drain_wait_ms"),
        "last_drain_reason": t.get("last_drain_reason"),
        "uploads": _number(t, "last_frame_instance_uploads"),
        "upload_bytes": _number(t, "last_frame_instance_upload_bytes"),
        "shadow_total": _number(t, "shadow_views_total"),
        "shadow_dirty": _number(t, "shadow_views_dirty"),
        "shadow_cached": _number(t, "shadow_views_cached"),
        "submit_ms": _number(t, "submit_ms"),
        "batches": _number(m, "raster_transform_batches"),
        "rebuilds": _number(m, "raster_rebuilds"),
    }


def _delta(after, before):
    """Return a cumulative delta, or None when the counter rolled back."""
    if after is None or before is None:
        return None
    value = after - before
    return value if value >= 0 else None


def window_delta(first, last):
    delta = {k: _delta(last[k], first[k])
             for k in ("submitted", "drains", "batches", "rebuilds", "drain_wait_ms")}
    wait = delta["drain_wait_ms"]
    n = delta["submitted"]
    delta["drain_wait_ms_per_submit"] = wait / n if wait is not None and n else None
    return delta


def collider_rates(scopes):
    steps = scopes.get("sim.timeline.step", [0])[0]
    if not steps:
        return None
    return {key: values[0] / steps for key, values in scopes.items()
            if key.startswith("sim.collider.")}


def run(call, path, cases):
    def op(kind, **config):
        return call("player.operator", operation="atmosphere."+kind, config=config)

    d = call("player.display")
    start = op("status")
    assert not start["cycle"] and not start["timeline"] and not start["auto_surface"]
    restore = {k: d[k] for k in ("render_scale", "pacing_hz", "continuous", "hud")}
    restore.update(render_width=d["render_base"][0], render_height=d["render_base"][1])
    report = dict(project=call("project.path"), display=d, atmosphere=start,
                  camera=camera(call), samples=[])
    print(report["camera"], flush=True)
    try:
        for h, patch in cases:
            changed = False
            try:
                w = h*16//9
                base = 720 if h == 360 else h
                call("player.set_display", render_width=base*16//9, render_height=base, render_scale=h/base,
                     continuous=True, pacing_hz=0, hud=False)
                if patch:
                    op("apply", **patch)
                    changed = True
                time.sleep(3)
                current = call("player.display")
                assert current["render"] == [w,h] and current["pacing_hz"] == 0, current["render"]
                call("viewport.reset_frame_timings")
                first = counters(call)
                before = profile(call)
                frames = []
                telemetry_samples = []
                for _ in range(6):
                    time.sleep(1.07)
                    frames.append(call("player.display")["frame"])
                    telemetry_samples.append(
                        counters_from_payload(call("viewport.frame_telemetry")))
                after = profile(call)
                last = counters(call)
                timings = call("viewport.frame_timings")
                assert timings["applied"]["height"] == h and timings["applied"]["width"] == w
                if any(f["presented_fps"] == 0 for f in frames):
                    raise RuntimeError("Keep Player in focus for the presentation benchmark")
                avg = {k:statistics.mean(f[k] for f in frames) for k in frames[0]
                       if all(isinstance(f.get(k), (int,float)) for f in frames)}
                delta = window_delta(first, last)
                n = delta["submitted"]
                scopes = {}
                for key,(count,ms) in after.items():
                    c0,m0 = before.get(key,(0,0))
                    if count > c0 and n:
                        scopes[key] = [count-c0, (ms-m0)/(count-c0), (ms-m0)/max(n,1)]
                assert camera(call) == report["camera"], "Camera moved during measurement"
                submit_samples = [s["submit_ms"] for s in telemetry_samples
                                  if s["submit_ms"] is not None]
                result = dict(
                    res=[w, h], patch=patch, actual=op("status"), camera=camera(call),
                    mean=avg, frames=frames, timings=timings, scopes=scopes, delta=delta,
                    collider_calls_per_step=collider_rates(scopes),
                    telemetry=dict(
                        submit_ms=submit_samples,
                        submit_ms_avg=(statistics.mean(submit_samples)
                                       if submit_samples else None),
                        drain_wait_ms_delta=delta["drain_wait_ms"],
                        last_drain_reason=[s["last_drain_reason"] for s in telemetry_samples],
                        last_frame_drain_wait_ms=[s["last_drain_wait_ms"] for s in telemetry_samples],
                        last_frame_instance_uploads=[s["uploads"] for s in telemetry_samples],
                        last_frame_instance_upload_bytes=[s["upload_bytes"] for s in telemetry_samples],
                        shadow_views_total=[s["shadow_total"] for s in telemetry_samples],
                        shadow_views_dirty=[s["shadow_dirty"] for s in telemetry_samples],
                        shadow_views_cached=[s["shadow_cached"] for s in telemetry_samples],
                    ),
                    raster=call("viewport.quality"),
                )
                report["samples"].append(result)
                path.write_text(json.dumps(report, indent=2),encoding="utf8")
                print(h,patch, [round(avg[k],2) for k in
                      ("rendered_fps","presented_fps","advance_ms_avg","render_ms_avg","slot_wait_ms_avg")],
                      [round(timings[k],2) for k in ("frame_gpu_mean_ms","frame_gpu_p95_ms")],
                      sorted([(k,round(v[2],2)) for k,v in scopes.items()],key=lambda x:-x[1])[:6],
                      flush=True)
            finally:
                if changed:
                    op("undo")
    finally:
        call("player.set_display", **restore)


def suite(call, directory, full):
    directory.mkdir(parents=True, exist_ok=True)
    cases = [(720, {}), (1080, {})]
    run(call, directory/"foreground.json", cases + [
        (1080, {"quality": "low"}), (720, {"quality": "low"}), *reversed(cases)])
    if not full:
        return
    lights = [l["index"] for l in call("lights.list") if l["cast_shadows"] and l["type"] == "point"]
    try:
        for index in lights:
            call("lights.set_cast_shadows", index=index, cast_shadows=False)
        run(call, directory/"point_shadows_off.json", cases)
    finally:
        for index in lights:
            call("lights.set_cast_shadows", index=index, cast_shadows=True)
    original = call("viewport.quality")["preset"]
    try:
        call("viewport.set_quality", preset="performance")
        run(call, directory/"performance.json", cases)
    finally:
        call("viewport.set_quality", preset=original)
    off = {"coverage": 0, "rain_mm_h": 0, "lightning_per_minute": 0}
    run(call, directory/"nocloud.json", [(720, off), (1080, off)])
    run(call, directory/"control.json", cases)
    run(call, directory/"detail.json", [(360, {}), (720, {"wind_hz": 10}),
        (720, {"near_rain": False}), (720, {"rain_mm_h": 0, "lightning_per_minute": 0}),
        (720, off), (720, {})])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also isolate shadows and weather")
    parser.add_argument("--out", type=Path, default=Path("docs/dev/.captures") /
                        time.strftime("perf_%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    print("Focus Player and leave the camera stationary. Starting in five seconds.", flush=True)
    time.sleep(5)
    c = RtIpc(PLAYER_PIPE_NAME)
    try:
        suite(c.call, args.out, args.full)
    finally:
        c.close()
