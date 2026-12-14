"""Replay the disposable Wiezzorek course described in SON_SINYAL_PLAYER_20261212.md.

Run with a dedicated Player already on the fixture. Reloads that fixture only.
The ledge run is automatic. A second run forces a fall on the solid platform.
Use --void for the version without a landing.
"""
import argparse
from pathlib import Path
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def profile(character, ground):
    prefix = character + "_mixamorig:"
    legs = [dict(hip=prefix + side + "UpLeg", knee=prefix + side + "Leg",
                 foot=prefix + side + "Foot") for side in ("Left", "Right")]
    bones = ("Hips Spine Spine1 Spine2 Neck Head LeftUpLeg LeftLeg LeftFoot "
             "RightUpLeg RightLeg RightFoot LeftShoulder LeftArm LeftForeArm "
             "LeftHand RightShoulder RightArm RightForeArm RightHand").split()
    links = []
    for bone in bones:
        link = dict(bone=prefix + bone, radius=0.035)
        if links:
            link["axis"] = [1, 0, 0]
        links.append(link)
    arms = [dict(shoulder=prefix + side + "Arm",
                 elbow=prefix + side + "ForeArm",
                 hand=prefix + side + "Hand") for side in ("Left", "Right")]
    return dict(character=character, legs=legs, arms=arms, links=links,
                ground_y=ground, sole_m=0.13)


def prepare(call, path, source, void):
    if path.name != "wiezzorek_1212_trip.rtp" or any(path.parent.glob(path.name + "*")):
        raise RuntimeError("Use an unused wiezzorek_1212_trip.rtp path")
    if call("project.path") or call("scene.list_objects") != ["Default_Cube"]:
        raise RuntimeError("Use a fresh, disposable Studio session with only Default_Cube")
    call("scene.import_model", path=str(source.resolve(strict=True)))
    call("rig.set_pose_view", character="1", mode="animated")
    call("anim.set_root_motion", character="1", enabled=True)
    boxes = [
        ("Default_Cube", [0, -0.2, -0.8], [6, 0.2, 5]),
        ("WalkHurdle", [0, 0.1, 2.38], [2, 0.2, 0.1]),
    ]
    if not void:
        boxes.append(("WalkLanding", [0, -0.1, 11], [6, 0.2, 10]))
    for name, center, scale in boxes:
        if name != "Default_Cube":
            call("scene.add_primitive", type="cube", name=name)
        call("scene.set_transform", name=name, translation=center, scale=scale)
        call("physics.add_body", object=name, motion_type="static")
    path.parent.mkdir(parents=True, exist_ok=True)
    call("project.save", path=str(path))


def raycast_object(call, z):
    hit = call("physics.raycast", origin=[0, 1, z], direction=[0, -1, 0],
                max_distance=3)
    return hit["object"] if hit["hit"] else ""


def animation_status(call):
    row = call("anim.status", character="1")
    if row.get("clip") != "1_mixamo.com":
        raise AssertionError(row)
    if not row.get("playing"):
        raise AssertionError(row)
    return row


def assert_frozen_animation(samples):
    if not samples:
        raise AssertionError("no animation samples during physical fall")
    times = [sample["time"] for sample in samples]
    if max(times) - min(times) > 1e-4:
        raise AssertionError(("movement clip drifted during physical fall", times))


def wait_for_recovery(call, timeout, require_support):
    start = time.monotonic()
    states = []
    frozen = []
    saw_fall = False
    diagnostic = ""
    braced = False
    while time.monotonic() - start < timeout:
        physical = call("anim.physical.status", character="1")
        animation = animation_status(call)
        state = physical["state"]
        braced = braced or physical.get("bracing", False)
        if not states or states[-1] != state:
            states.append(state)
            print(round(time.monotonic() - start, 2), state, physical["supports"],
                  physical["diagnostic"], flush=True)
        if state in {"falling", "ragdoll", "recovering"}:
            saw_fall = saw_fall or state in {"falling", "ragdoll"}
            # Avoid mixing two simulation frames at the recovery boundary.
            if call("anim.physical.status", character="1")["state"] == state:
                frozen.append(animation)
        diagnostic = physical["diagnostic"]
        if not require_support and saw_fall and diagnostic == "recovery_no_support":
            if not braced or "stumbling" not in states or "falling" not in states:
                raise AssertionError(("missing stumble, fall or arm response", states, braced))
            if physical["supports"] != 0 or state != "ragdoll":
                raise AssertionError(physical)
            if time.monotonic() - start < timeout - 0.25:
                continue
            assert_frozen_animation(frozen)
            return physical, states
        if not require_support and saw_fall and state in {"balanced", "recovering"}:
            raise AssertionError(("unsupported recovery", physical))
        if require_support and state == "balanced" and saw_fall:
            if not physical["supports"]:
                raise AssertionError(physical)
            assert_frozen_animation(frozen)
            return physical, states
        time.sleep(0.025)
    raise AssertionError(("physical recovery timeout", states, diagnostic))


def probe_positive_recovery(call, path, ground):
    call("project.open", path=str(path))
    time.sleep(0.2)
    call("anim.play", character="1", clip="1_mixamo.com", blend=0)
    call("anim.physical.configure", **profile("1", ground))
    try:
        if raycast_object(call, 0.0) != "Default_Cube":
            raise AssertionError("supported recovery start has no actual floor")
        call("anim.physical.impact", character="1",
             bone="1_mixamorig:Head", direction=[1, 0, 0], strength=1.0,
             fall=True)
        row, states = wait_for_recovery(call, 7.0, require_support=True)
        if "recovering" not in states:
            raise AssertionError(("supported fall skipped recovery", states, row))
        before = animation_status(call)
        time.sleep(0.15)
        after = animation_status(call)
        if after["time"] <= before["time"] + 0.02:
            raise AssertionError(("movement clip did not resume", before, after))
        print("PASS supported recovery, frozen fall clip, and resumed animation")
    finally:
        call("anim.physical.reset", character="1")


def probe(call, path, void):
    if Path(call("project.path")).resolve() != path or path.name != "wiezzorek_1212_trip.rtp":
        raise RuntimeError("Open the temporary Wiezzorek course in a dedicated Player first")
    if call("anim.physical.status", character="1")["configured"]:
        raise RuntimeError("An existing physical profile is active")
    call("project.open", path=str(path))
    time.sleep(0.2)
    call("anim.play", character="1", clip="1_mixamo.com", blend=0)
    call("anim.physical.configure", **profile("1", -0.6 if void else 0))
    try:
        for z, expected in [(2.38, "WalkHurdle"), (4.6, ""),
                            (7, "" if void else "WalkLanding")]:
            if raycast_object(call, z) != expected:
                raise RuntimeError((z, expected))
        if raycast_object(call, 4.6):
            raise AssertionError("ledge gap unexpectedly has ground")
        row, states = wait_for_recovery(call, 7.0, require_support=False)
        if "recovering" in states or "balanced" in states[states.index("falling"):]:
            raise AssertionError(("unsupported ledge recovered", states, row))
        print("PASS ledge remains ragdoll with recovery_no_support and frozen clip")
    finally:
        call("anim.physical.reset", character="1")
    probe_positive_recovery(call, path, 0.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("--prepare", type=Path, metavar="FBX",
                        help="Create the course in a fresh Studio session")
    parser.add_argument("--void", action="store_true")
    args = parser.parse_args()
    client = RtIpc() if args.prepare else RtIpc(PLAYER_PIPE_NAME)
    try:
        if args.prepare:
            prepare(client.call, args.project.resolve(), args.prepare, args.void)
        else:
            probe(client.call, args.project.resolve(strict=True), args.void)
    finally:
        client.close()
