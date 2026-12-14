"""Live R-07 Shutdown regression probe.

Run against the disposable Son Sinyal scene already open in Player/Studio.
The probe drives the existing health component to zero and emits the normal
death event. It changes the disposable gameplay session, including objectives.
Reload the test scene afterwards. It checks the authored Shutdown one-shot through animation
status and evaluated parent-relative joint transforms.

If evaluated joint transforms are unavailable, this reports INCONCLUSIVE (2):
playback time alone is not evidence that the final pose is held.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


DEFAULT_ENTITY = "ss_sentry"
DEFAULT_CHARACTER = "8"
DEFAULT_SHUTDOWN = "8_Shutdown"


def _finite_matrix(value):
    if not isinstance(value, list) or len(value) != 16:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        return None
    return tuple(float(v) for v in value)


def _inverse_affine(m):
    a, b, c, tx = m[0], m[1], m[2], m[3]
    d, e, f, ty = m[4], m[5], m[6], m[7]
    g, h, i, tz = m[8], m[9], m[10], m[11]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-10:
        return None
    inv = 1.0 / det
    r00, r01, r02 = (e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv
    r10, r11, r12 = (f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv
    r20, r21, r22 = (d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv
    return (r00, r01, r02, -(r00 * tx + r01 * ty + r02 * tz),
            r10, r11, r12, -(r10 * tx + r11 * ty + r12 * tz),
            r20, r21, r22, -(r20 * tx + r21 * ty + r22 * tz),
            0.0, 0.0, 0.0, 1.0)


def _mul(a, b):
    return tuple(sum(a[r * 4 + k] * b[k * 4 + c] for k in range(4))
                 for r in range(4) for c in range(4))


def _pose(ipc, character):
    rows = ipc.call("rig.list_bones", character=character)
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("rig.list_bones returned no joints")
    worlds = {}
    parents = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            continue
        world = _finite_matrix(row.get("world_transform"))
        if world is not None:
            worlds[row["name"]] = world
            parents[row["name"]] = row.get("parent", "")
    local = {}
    for name, world in worlds.items():
        parent = parents.get(name, "")
        if parent and parent in worlds:
            inverse = _inverse_affine(worlds[parent])
            if inverse is None:
                continue
            local[name] = _mul(inverse, world)
    local = {name: value for name, value in local.items()
             if name in {character + "_head", character + "_torso", character + "_chassis"}}
    if not local:
        raise RuntimeError("rig.list_bones exposed no finite parent-relative transforms")
    return local


def _distance(a, b):
    names = set(a).intersection(b)
    return max((max(abs(x - y) for x, y in zip(a[name], b[name])) for name in names),
               default=0.0)


def _wait(timeout, predicate, label):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last is not None:
            return last
        time.sleep(0.05)
    raise RuntimeError(f"timed out waiting for {label}: {last!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", default=DEFAULT_ENTITY)
    parser.add_argument("--character", default=DEFAULT_CHARACTER)
    parser.add_argument("--shutdown-clip", default=DEFAULT_SHUTDOWN)
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--timeout", type=float, default=6.0)
    args = parser.parse_args()
    if not args.entity.strip() or not args.character.strip() or not args.shutdown_clip.strip():
        parser.error("entity, character and shutdown clip must be non-empty")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    try:
        status = ipc.call("game.components", operation="status", config={"entity": args.entity})
        entity = (status.get("entities") or {}).get(args.entity, {})
        health = entity.get("health") or {}
        if not isinstance(health.get("current"), (int, float)) or not isinstance(health.get("max"), (int, float)):
            raise RuntimeError("target has no readable health component")
        if health["current"] <= 0:
            raise RuntimeError("target is already dead; refusing to reuse its death state")

        clips = ipc.call("anim.clips", character=args.character)
        clip = next((row for row in clips if isinstance(row, dict) and
                     row.get("name") == args.shutdown_clip), None)
        if not clip:
            raise RuntimeError(f"Shutdown clip not available: {args.shutdown_clip!r}")
        duration = float(clip.get("duration_seconds", 0.0))
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError("Shutdown clip has no finite duration")

        before = _pose(ipc, args.character)
        ipc.call("game.components", operation="damage", config={
            "entity": args.entity, "amount": float(health["current"]),
        })

        def shutdown_status():
            value = ipc.call("anim.status", character=args.character, layer=0)
            return value if value.get("clip") == args.shutdown_clip else None

        _wait(args.timeout, shutdown_status, "Shutdown clip activation")

        def near_end_status():
            value = ipc.call("anim.status", character=args.character, layer=0)
            return value if value.get("clip") == args.shutdown_clip and \
                value.get("time", 0) >= duration * 0.76 else None

        near_end = _wait(args.timeout, near_end_status, "Shutdown clip end")
        pose_near_end = _pose(ipc, args.character)
        following = shutdown_status()
        if not following or following["time"] >= duration - 1e-4:
            raise RuntimeError("missed the pre-terminal frame, rerun the probe")

        def final_status():
            value = ipc.call("anim.status", character=args.character, layer=0)
            return value if value.get("clip") == args.shutdown_clip and \
                abs(value.get("time", 0) - duration) <= 1e-4 else None

        final = _wait(args.timeout, final_status, "Shutdown final status")
        # isPlaying() reports an assigned clip even after its clock has clamped.
        time.sleep(0.15)
        pose_final_a = _pose(ipc, args.character)
        time.sleep(0.65)
        if not final_status():
            raise AssertionError("Shutdown no longer held at duration")
        pose_final_b = _pose(ipc, args.character)
        motion = _distance(before, pose_near_end)
        held = _distance(pose_final_a, pose_final_b)
        from_start = _distance(before, pose_final_a)
        terminal_delta = _distance(pose_near_end, pose_final_a)
        print(f"pre_end_time={near_end['time']:.4f} terminal_delta={terminal_delta:.7g}")
        print(f"character={args.character} clip={args.shutdown_clip} duration={duration:.4f} "
              f"status_time={final.get('time', 0):.4f}")
        print(f"parent_relative_motion={motion:.7g} final_hold_delta={held:.7g} "
              f"final_vs_start={from_start:.7g}")
        if motion <= 1e-5:
            print("INCONCLUSIVE: death pose did not measurably change", file=sys.stderr)
            return 2
        if terminal_delta > max(0.08, motion * 0.45):
            raise AssertionError("Shutdown snapped away from its near-end pose")
        if held > 2e-4:
            raise AssertionError(f"final pose was not held: delta={held:.7g}")
        if from_start <= 2e-4:
            raise AssertionError("final pose returned to initial pose (snap-back/loop suspected)")
        transform = ipc.call("scene.get_world_transform", name=args.entity)
        up = transform["matrix"][1][1]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        print(f"body tilt={tilt:.2f} degrees")
        if not transform["simulated"] or not math.isfinite(up) or tilt <= 45.0:
            raise AssertionError("Shutdown pose held but the rigid body did not topple")
        print("PASS R-07 Shutdown final pose held and body toppled after health.dead")
        return 0
    except (RuntimeError, ValueError, KeyError) as error:
        print(f"INCONCLUSIVE: evaluated pose/status unavailable ({error})", file=sys.stderr)
        return 2
    finally:
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
