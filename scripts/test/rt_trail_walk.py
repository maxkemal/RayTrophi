"""Walk a JSON [[x,z],...] trail via external Player IPC, without saving.

Launch the project with its controller spawn at point zero. --respawn uses
the already active game.objectives checkpoint, not arbitrary coordinates.
Example: python scripts/test/rt_trail_walk.py trail.json
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import time


def points(data):
    if not isinstance(data, list) or len(data) < 2:
        raise ValueError("En az iki [x,z] noktası gerekli.")
    for i, pair in enumerate(data):
        if (not isinstance(pair, list) or len(pair) != 2 or
                not all(type(v) in (float, int) and math.isfinite(v) for v in pair)):
            raise ValueError(f"Geçersiz [x,z] noktası: {i}")
    return data


def deviation(p, start, end):
    dx, dz = end[0] - start[0], end[1] - start[1]
    x, z = p[0] - start[0], p[2] - start[1]
    length2 = dx * dx + dz * dz
    t = min(1., max(0., (x * dx + z * dz) / length2)) if length2 else 0.
    return math.hypot(x - t * dx, z - t * dz)


def walk(call, route, *, respawn=False, clock=time.monotonic, sleep=time.sleep):
    points(route)
    method = "game.input_inject"

    def status():
        s = call(method, status_only=True)
        if not s.get("ready") or s.get("suspended"):
            raise RuntimeError("Player karakter kontrolcüsü hazır değil veya askıda.")
        return s

    def distance(p, goal):
        return math.hypot(goal[0] - p[0], goal[1] - p[2])

    s = status()
    if s.get("active") or s.get("queued"):
        raise RuntimeError("Sanal girdi kuyruğu kullanımda.")
    if respawn:
        call("game.objectives", operation="respawn", config={})
        sleep(.3)
        s = status()
    p = s["position"]
    if distance(p, route[0]) > .4:
        raise RuntimeError(f"Başlangıç {p}. Oyuncuyu ilk noktada başlatın: {route[0]}.")
    cam = call("camera.get")
    dx, dz = (cam["target"][k] - cam["position"][k] for k in (0, 2))
    if math.hypot(dx, dz) < 1e-5:
        raise RuntimeError("Kamera yatay yönü belirlenemedi.")
    reference = math.atan2(dx, -dz) - s["yaw"]
    frames = call("viewport.frame_telemetry")["frames_submitted"]
    start = clock()
    last_floor = p[1]
    falling = False
    rows = []
    result = {"points": rows, "max_deviation_m": 0., "falls": [], "stuck_at": None}
    try:
        for index, goal in enumerate(route):
            begin = clock()
            history = deque()
            peak = 0.
            falls = 0
            remaining = distance(p, goal)
            reason = None
            while remaining > (.4 if index == 0 else .25):
                now = clock()
                history.append((now, remaining))
                while len(history) > 1 and now - history[1][0] >= 2:
                    history.popleft()
                if now - history[0][0] >= 2 and history[0][1] - remaining < .5:
                    reason = "stuck"
                    result["stuck_at"] = p
                    break
                if now - begin > 300:
                    reason = "timeout"
                    break
                heading = math.atan2(goal[0] - p[0], p[2] - goal[1])
                turn = math.remainder(heading - reference - s["yaw"], math.tau)
                speed = min(1., remaining / .8) if abs(turn) < .6 else 0.
                call(method, replace=True, duration_s=.12, move=[0., speed],
                     look_delta=[turn, 0.])
                sleep(.05)
                s = status()
                p = s["position"]
                remaining = distance(p, goal)
                peak = max(peak, deviation(p, route[index - 1], goal))
                # Falling is a loss of at least 1 m from the last support, not a slope.
                if not falling and last_floor - p[1] >= 1:
                    result["falls"].append({"index": index, "at": p, "elapsed_s": clock()-start})
                    falls += 1
                    falling = True
                if s["on_ground"]:
                    last_floor = p[1]
                    falling = False
            result["max_deviation_m"] = max(result["max_deviation_m"], peak)
            rows.append({"index": index, "target": goal, "position": p,
                         "elapsed_s": clock() - start, "leg_s": clock() - begin,
                         "max_deviation_m": peak, "falls": falls,
                         "status": reason or "reached"})
            if reason:
                break
    finally:
        call(method, clear=True)
    end_frames = call("viewport.frame_telemetry")["frames_submitted"]
    result["total_s"] = clock() - start
    count = end_frames - frames
    result["average_frame_ms"] = result["total_s"] * 1000 / count if count > 0 else None
    return result, int(rows[-1]["status"] != "reached" or bool(result["falls"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--respawn", action="store_true", help="Use the active checkpoint first")
    args = parser.parse_args()
    try:
        route = points(json.loads(args.path.read_text(encoding="utf-8-sig")))
        from rt_ipc import PLAYER_PIPE_NAME, RtIpc
        result, code = walk(RtIpc(PLAYER_PIPE_NAME).call, route, respawn=args.respawn)
        print(json.dumps(result, allow_nan=False, indent=2))
        return code
    except (ValueError, RuntimeError, OSError, KeyError, OverflowError) as error:
        print(f"Patika denetimi: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
