"""Read-only Player probe. Stand still in cold air with a fixed camera.

Counts swapchain presents, including slow intervals across puff boundaries.
Polling gaps are wall-clock measurements, not GPU timestamps.
"""
import argparse
from statistics import median
import time
from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def sample(client, seconds):
    poses = set()
    rows = []
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        if len(rows) % 8 == 0:
            view = client.call("game.input_inject", status_only=True)
            poses.add(tuple(round(v, 4) for v in (*view["eye"], view["pitch"], view["yaw"])))
        fx = client.call("game.effects", operation="status")["vfx"]
        perf = {item["name"]: item for item in client.call("perf.list")}
        active = fx["active"]
        visible = any("breath_drift_mps" in item and not item["preview"] for item in active)
        state = "other" if len(active) > int(visible) else "breath" if visible else "idle"
        drain = perf.get("raster.drain.vfx_prepare", {})
        rows.append((time.perf_counter() - start,
                     perf["player.swapchain.queue_present"]["count"], state,
                     drain.get("count", 0), drain.get("last_ms", 0),
                     fx.get("gpu_cached", False), fx["gpu_bytes"]))
        time.sleep(.025)
    return rows, len(poses)


def report(rows, poses, verify):
    print("camera poses", poses, "samples", len(rows))
    if len(rows) < 2 or rows[-1][1] <= rows[0][1]:
        raise RuntimeError("No presents recorded. Keep the Player viewport visible and running.")
    fps = {"idle": [], "breath": []}
    starts, waits, cached = [], [], []
    begin = 0
    for i in range(1, len(rows)):
        a, b = rows[i-1], rows[i]
        if b[3] > a[3]:
            waits.append(round(b[4], 2))
        if b[2] == "idle":
            cached.append(b[5] and b[6] > 0)
        if a[2] == b[2]:
            continue
        if (a[2], b[2]) == ("idle", "breath"):
            starts.append(round((b[0] - a[0]) * 1000, 1))
        first = rows[begin]
        duration = a[0] - first[0]
        if a[2] in fps and duration > .25:
            if a[1] <= first[1]:
                raise RuntimeError("Presentation stopped during the sample. Repeat in foreground.")
            fps[a[2]].append(round((a[1] - first[1]) / duration, 2))
        begin = i
    print("entry gaps ms", starts, "drain waits ms", waits)
    for name, values in fps.items():
        print(name, "steady FPS", values, "median", median(values) if values else None)
    print("aggregate FPS", round((rows[-1][1] - rows[0][1]) / (rows[-1][0] - rows[0][0]), 2))
    if verify:
        assert poses == 1, "repeat with fixed camera"
        assert len(starts) >= 3 and fps["breath"] and fps["idle"], "need three breaths"
        assert all(r[2] != "other" for r in rows), "unrelated effects in sample"
        assert any(cached) and not waits, "expected reuse without VFX drains"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=24.)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.seconds <= 120:
        parser.error("use 2 to 120 seconds")
    client = RtIpc(PLAYER_PIPE_NAME)
    try:
        report(*sample(client, args.seconds), args.verify)
    finally:
        client.close()
