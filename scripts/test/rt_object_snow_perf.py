"""External Player IPC timing. --baseline observes, --live compares object snow."""
import argparse
import statistics
import time

from rt_weather_benchmark import _operator, _perf_map, _perf_delta


def snapshot(ipc):
    camera = ipc.call("camera.get")
    state = _operator(ipc, "atmosphere.status")
    pose = tuple(camera[key] for key in ("position", "target", "fov"))
    weather = tuple(state.get(key) for key in
                    ("surface", "amount", "near_rain", "rain_mm_h", "ground_temperature_c"))
    return pose, weather


def measure(ipc, expected, seconds):
    ipc.call("viewport.reset_frame_timings")
    before = _perf_map(ipc.call("perf.list"))
    fps = []
    for _ in range(seconds):
        time.sleep(1)
        pose, weather = snapshot(ipc)
        # A stationary controller can settle by a fraction of a millimetre.
        moved = any(abs(a - b) > 0.001 for v, w in zip(pose[:2], expected[0][:2])
                    for a, b in zip(v, w))
        if moved or pose[2] != expected[0][2] or weather != expected[1]:
            raise RuntimeError("Camera or weather changed during comparison")
        fps.append(ipc.call("player.display")["frame"]["presented_fps"])
    data = ipc.call("viewport.frame_timings")
    if data["frames_with_gpu"] < 20 or min(fps) <= 0:
        raise RuntimeError("Insufficient continuous rendering. Keep Player active.")
    state = _operator(ipc, "atmosphere.status")["surface_field"]
    perf = _perf_delta(before, _perf_map(ipc.call("perf.list")))
    stages = {row["name"]: round(row["gpu_mean_ms"], 3) for row in data["stages"]
              if row["name"] in ("depth_prepass", "main_pass", "post", "cloud_raster")}
    result = dict(gpu_ms=data["frame_gpu_mean_ms"], p95_ms=data["frame_gpu_p95_ms"],
                  fps=statistics.median(fps), samples=data["frames_with_gpu"], stages=stages,
                  size=[data["applied"][key] for key in ("width", "height")],
                  quads=state.get("object_snow_quads"), build=perf.get("atmosphere.object_snow.build"))
    print(result, flush=True)
    return result


def run(compare, seconds):
    from rt_ipc import PLAYER_PIPE_NAME, RtIpc
    ipc = RtIpc(PLAYER_PIPE_NAME)
    initial = None
    try:
        ref = snapshot(ipc)
        print(ref, flush=True)
        if not compare:
            measure(ipc, ref, seconds)
            return
        state = _operator(ipc, "atmosphere.status")["surface_field"]
        if ref[1][0] != "snow" or "object_snow_enabled" not in state:
            raise RuntimeError("Use the rebuilt Player in steady snow")
        initial = state["object_snow_enabled"]
        samples = {True: [], False: []}
        size = None
        for on in (False, True, True, False):
            _operator(ipc, "atmosphere.field_object_snow", {"enabled": on})
            time.sleep(1.5)
            sample = measure(ipc, ref, seconds)
            if bool(sample["quads"]) != on:
                raise RuntimeError("Object coverage mismatch. Face exposed solid objects.")
            if size and sample["size"] != size:
                raise RuntimeError("Render dimensions changed")
            size = sample["size"]
            samples[on].append(sample["gpu_ms"])
        print("Object snow GPU delta (ms)", statistics.mean(samples[True]) -
              statistics.mean(samples[False]))
    finally:
        try:
            if initial is not None:
                _operator(ipc, "atmosphere.field_object_snow", {"enabled": initial})
        finally:
            ipc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--baseline", action="store_true")
    group.add_argument("--live", action="store_true")
    parser.add_argument("--seconds", type=int, default=4, choices=range(2, 11))
    args = parser.parse_args()
    run(args.live, args.seconds)
