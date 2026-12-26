"""Normal cumulus SDF volumes, live. Never saves, never launches.

    python scripts/test/rt_test_cumulus_sdf_ipc.py <picture folder> [--player] [preset ...]

Checks the counters of docs/dev/CLOUD_SHAPE_LIGHTING_PLAN.md, takes one picture per sky,
reports GPU pass times, and puts the clouds and the sun back.
"""
import base64
import json
import pathlib
import sys
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc

OUT = pathlib.Path(sys.argv[1])
ipc = RtIpc(PLAYER_PIPE_NAME) if "--player" in sys.argv else RtIpc()
failed = []
PRESETS = [a for a in sys.argv[2:] if not a.startswith("--")]


def call(method, **params):
    for _ in range(20):
        try:
            return ipc.call(method, **params)
        except Exception as busy:
            if "timeout" not in str(busy):
                raise
            time.sleep(0.5)
    raise RuntimeError(f"{method}: Studio stayed busy")


def check(name, ok, seen):
    print("PASS" if ok else "FAIL", name, seen, flush=True)
    if not ok:
        failed.append(name)


def volumes():
    # Studio also lists its idle path tracing device; the one that draws holds the textures
    rows = [b for b in call("world.cloud_stats")["backends"] if "volumes" in b]
    return max(rows, key=lambda b: (b.get("resources_available", False), b["volumes"]["generator_ready"]))["volumes"] if rows else {}


def passes(seconds=5.0):
    """Mean GPU ms per pass while the view turns; a still view is not redrawn."""
    call("viewport.reset_frame_timings")
    end, side = time.time() + seconds, 1
    while time.time() < end:
        call("camera.orbit", yaw=0.4 * side, pitch=0.0)
        side = -side
        time.sleep(0.02)
    t = call("viewport.frame_timings")
    keep = {r["name"]: [round(r["gpu_mean_ms"], 2), round(r["gpu_p95_ms"], 2)] for r in t["stages"] if "cloud" in r["name"]}
    return {**keep, "frame": [round(t["frame_gpu_mean_ms"], 1), round(t["frame_gpu_p95_ms"], 1)], "frames": t["frames"],
            "size": [t["applied"]["width"], t["applied"]["height"]]}


def picture(name):
    call("viewport.capture", enabled=True)
    time.sleep(1.5)
    reply = call("viewport.get_screenshot")
    call("viewport.capture", enabled=False)
    if "image_base64" in reply:
        (OUT / f"{name}.png").write_bytes(base64.b64decode(reply["image_base64"].split(",")[-1]))
    else:
        print("no picture", name, list(reply))


before, sky, view = call("world.get_clouds"), call("world.get"), call("camera.get")
print("presets", before.get("presets"))
if "--player" not in sys.argv:  # half the picture is sky
    x, y, z = view["position"]
    call("camera.set_target", target=[x, y + 25, z - 60])
try:
    for preset in [p for p in ("fair_weather_cumulus", "overcast_stratus", "storm") if not PRESETS or p in PRESETS]:
        call("world.apply_cloud_preset", preset=preset)
        time.sleep(4)
        v = volumes()
        slim = {k: v.get(k) for k in ("generator_ready", "atlas_slots", "live_slots", "cumulus_slot", "cumulus_ready", "repaints_total")}
        if preset == "fair_weather_cumulus":
            check("cumulus has its volume", v.get("cumulus_slot") == 0 and v.get("cumulus_ready") and v.get("live_slots") == 0, slim)
            first = v["repaints_total"]
            time.sleep(4)
            check("wind alone does not repaint", volumes()["repaints_total"] == first, first)
        elif preset == "overcast_stratus":
            check("stratus keeps the layer path", v.get("cumulus_slot") == -1, slim)
        else:
            check("boxes hold storms only", len(v.get("boxes", [])) == v.get("live_slots"), slim)
        picture(f"cloud_{preset}")
        print("   ", preset, passes(), flush=True)
finally:
    keep = {k: v for k, v in before.items() if k not in ("time_seconds", "wind_offset_m", "revision", "any_enabled", "presets")}
    call("world.set_clouds", **keep)
    after = {k: v for k, v in call("world.get_clouds").items() if k in keep}
    if "--player" not in sys.argv:
        call("camera.set_position", position=view["position"])
        call("camera.set_target", target=view["target"])
    check("clouds restored", json.dumps(after, sort_keys=True) == json.dumps(keep, sort_keys=True), "")
print("RESULT", "FAIL " + ", ".join(failed) if failed else "PASS")
sys.exit(bool(failed))
