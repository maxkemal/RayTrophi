"""Run in an isolated RoadValley Player at native 1080p. No project writes.

Repeat with standard, region only and region + paging startup flags.
--stress replaces Player's in-memory input recording. Use only on a fresh run.
"""
import argparse
import math
import statistics
import time
from pathlib import Path

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def sample(q, seconds):
    first = q("viewport.frame_telemetry")
    begin = time.perf_counter()
    time.sleep(seconds)
    last = q("viewport.frame_telemetry")
    dt = time.perf_counter() - begin
    fps = (last["frames_submitted"] - first["frames_submitted"]) / dt
    assert fps > 0 and not last["device_lost"]
    print("fps", round(fps, 2), "triangles", last["visible_triangles"],
          "drains", last["resource_drains"] - first["resource_drains"], flush=True)
    return fps


def warp(q):
    def pos():
        return q("game.input_inject", status_only=True)["position"]

    def record(operation, **config):
        return q("game.input_record", operation=operation, config=config)

    state = record("status")
    if state["recording"] or state["replaying"]:
        raise RuntimeError("Input recording busy")
    before = q("streaming.geometry.status")
    assert before["active"]
    origin = pos()
    record("start")
    try:
        time.sleep(.35)
    finally:
        record("stop")
    try:
        q("game.input_inject", move=[0., 1.], duration_s=12., replace=True)
        time.sleep(12.6)
        q("game.input_inject", look_delta=[math.pi, 0.], duration_s=0., replace=True)
        time.sleep(2)
        q("game.input_inject", look_delta=[-math.pi, 0.], duration_s=0., replace=True)
        time.sleep(.5)
        moved = math.dist(pos(), origin)
    finally:
        record("replay", align_start=True)
        time.sleep(1.5)
    after = q("streaming.geometry.status")
    print("travel", moved, "residual", math.dist(pos(), origin), after)
    assert moved > 1 and math.dist(pos(), origin) < .1
    assert before["generation"] == after["generation"] and not after["failures"]
    assert after["used_slots"] <= after["capacity_slots"] and after["requests"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    client = RtIpc(PLAYER_PIPE_NAME)
    q = client.call
    assert Path(q("project.path")).name.lower() == "roadvalley.rtp"
    assert q("player.display")["render"] == [1920, 1080]
    assert q("viewport.gpu_wind")["enabled"]
    assert q("viewport.get_presentation_status")["active_tier"] == "fast_raster"
    print(q("rayfusion.raster_controls"), q("streaming.geometry.status"))
    time.sleep(3)

    def yaw():
        return q("game.input_inject", status_only=True)["yaw_deg"]

    def turn(angle):
        q("game.input_inject", look_delta=[math.radians(angle-yaw()), 0.],
          duration_s=0., replace=True)

    start = yaw()
    rates = []
    try:
        for delta in (0, 45, 180, -45, 0):
            turn(start+delta)
            time.sleep(1.3)
            print("yaw", yaw())
            rates.append(sample(q, 4))
    finally:
        turn(start)
    print("route mean", statistics.mean(rates), q("streaming.geometry.status"))
    saved = {}
    keys = ("mode", "lod1_px", "lod2_px", "proxy_px", "cull_px")
    try:
        for group in ("ss_hl_boulder", "ss_hl_stone", "ss_hl_moss"):
            old = q("scatter.get_lod", group=group)
            saved[group] = {k: old[k] for k in keys}
            q("scatter.set_lod", group=group, mode="custom", lod1_px=1.,
              lod2_px=0., proxy_px=0., cull_px=0.)
        time.sleep(2)
        print("forced mean", statistics.mean(sample(q, 3) for _ in range(3)))
        print(q("streaming.geometry.status"))
        if args.stress:
            warp(q)
    finally:
        for group, values in saved.items():
            q("scatter.set_lod", group=group, **values)
        for group, values in saved.items():
            restored = q("scatter.get_lod", group=group)
            assert all(restored[k] == v for k, v in values.items())


if __name__ == "__main__":
    main()
