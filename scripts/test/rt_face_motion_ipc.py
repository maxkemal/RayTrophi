"""IPC contract smoke test for P10 face controls.

Run against an open project with ``--character <import-name>``. The default
mode only checks the request schema so CI does not require a running Studio.
"""

import argparse
import math
import time


def bone_in_head(client, character):
    """Rotation of the jaw and left eye relative to the head, from the live pose."""
    roles = {r["role"]: r["bone"] for r in
             client.call("rig.get_anatomy", character=character)["roles"]}
    bones = {b["name"]: b["world_transform"] for b in
             client.call("rig.list_bones", character=character)}

    def axes(name):
        m = bones[name]
        columns = []
        for c in range(3):
            v = [m[r * 4 + c] for r in range(3)]
            length = math.sqrt(sum(x * x for x in v))
            columns.append([x / length for x in v])
        return columns

    head = axes(roles["head"])
    out = {}
    for role in ("jaw", "left_eye"):
        joint = axes(roles[role])
        out[role] = [[sum(a * b for a, b in zip(h, j)) for j in joint] for h in head]
    return out, bones[roles["head"]]


def angle(a, b):
    trace = sum(a[r][c] * b[r][c] for r in range(3) for c in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def check_pose(client, character, label):
    """jaw=30 and a side gaze must rotate the real jaw and eye joints."""
    client.call("rig.face.set", character=character, expression="calm", jaw=0,
                target=None, strength=1)
    time.sleep(1.0)
    closed, head = bone_in_head(client, character)
    side = [head[r * 4] * 3 + head[r * 4 + 2] * 3 + head[r * 4 + 3] for r in range(3)]
    client.call("rig.face.set", character=character, jaw=30, target=side)
    time.sleep(1.0)
    opened, _ = bone_in_head(client, character)
    state = client.call("rig.face.get", character=character)
    assert state["enabled"] and state["jaw"] == 30, (label, state)
    assert abs(state["eye_degrees"][0]) > 5, (label, "eyes did not turn", state)
    assert angle(closed["jaw"], opened["jaw"]) > 15, (label, "jaw joint did not move")
    assert angle(closed["left_eye"], opened["left_eye"]) > 5, (label, "eye joint did not move")


def check_survives_playback(client, character):
    frame = client.call("timeline.get_frame")
    try:
        client.call("timeline.pause")
        check_pose(client, character, "paused")
        client.call("timeline.play")
        time.sleep(1.0)
        state = client.call("rig.face.get", character=character)
        assert state["enabled"] and state["jaw"] == 30, ("playback reset the face", state)
        check_pose(client, character, "playing")
    finally:
        client.call("timeline.pause")
        client.call("timeline.set_frame", frame=frame["frame"] if isinstance(frame, dict) else frame)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--character")
    args = parser.parse_args()
    if not args.character:
        import json
        from pathlib import Path
        root = Path(__file__).resolve().parents[2]
        spec = json.loads((root / "RayTrophiStudio/assets/characters/rigs/wolf.json")
                          .read_text(encoding="utf8"))
        assert spec["version"] == 2
        assert set(spec["face"]) >= {"calm", "alert", "snarl", "pant", "bite", "pain", "howl"}
        for jaw, ear, lip, tongue in spec["face"].values():
            assert 0 <= jaw <= 35 and abs(ear) <= 90 and 0 <= lip <= 1
            assert tongue in {"rest", "pant", "lick"}
        for name in ("RtIpcPhysicalAnimation.cpp", "RtIpcSecurity.cpp", "RtPlayerIpcPolicy.h"):
            source = (root / "RayTrophiStudio/source/src/Api" / name).read_text(encoding="utf8")
            assert all("rig.face." + op in source for op in ("get", "set"))
        print("PASS face presets and IPC routing (live probe skipped)")
        return
    from rt_ipc import RtIpc, RtIpcError

    client = RtIpc()
    current = client.call("rig.face.get", character=args.character)
    assert current["status"] == "ready", current
    try:
        for bad in ({"jaw": 36}, {"tongue": "invalid"}, {"target": [1, 2]}):
            try:
                client.call("rig.face.set", character=args.character, **bad)
            except RtIpcError:
                continue
            raise AssertionError(bad)
        for expression in ("alert", "pant", "snarl", "bite", "howl", "pain", "calm"):
            updated = client.call("rig.face.set", character=args.character,
                                  target=[0, 2, -10], expression=expression, strength=1)
            assert updated["enabled"] and updated["expression"] == expression
            x, y = client.call("rig.face.get", character=args.character)["eye_degrees"]
            assert abs(x) <= 25 and abs(y) <= 15
        check_survives_playback(client, args.character)
    finally:
        keys = ("character", "enabled", "expression", "strength", "jaw", "tongue", "target")
        client.call("rig.face.set", **{k: current[k] for k in keys})
    print("PASS rig.face.get/set IPC contract")


if __name__ == "__main__":
    main()
