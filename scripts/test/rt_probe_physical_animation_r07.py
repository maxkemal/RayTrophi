"""External IPC smoke test for the two Son Sinyal R-07 sentries.

The target scene must already be open and playing.  This probe reads the
current RTP only to discover the two authored character IDs; it does not edit
the scene or project.  Normal smoke-test configurations are reset only when
this probe created them; ``--enable-only`` intentionally leaves them active.
"""

import argparse
import json
import math
from pathlib import Path
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROJECT = ROOT / "RayTrophiStudio" / "assets" / "scenes" / "son_sinyal" / "Son_Sinyal.rtp"
SENTRY_ENTITIES = ("ss_sentry", "ss_sentry_east")


def wait_for(label, probe, timeout):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = probe()
        if last is not None:
            return last
        time.sleep(0.025)
    raise AssertionError(f"Timed out waiting for {label}: {last!r}")


def load_character_ids(project):
    document = json.loads(project.read_text(encoding="utf-8-sig"))
    components = document.get("game_design", {}).get("components", {})
    result = []
    for entity in SENTRY_ENTITIES:
        character = components.get(entity, {}).get("npc_agent", {}).get("character")
        if not isinstance(character, str) or not character:
            raise AssertionError(f"{project} has no R-07 character for {entity}")
        result.append(character)
    if len(set(result)) != len(result):
        raise AssertionError(f"Sentry character IDs are not distinct: {result}")
    return tuple(result)


def status(ipc, character):
    snapshot = ipc.call("anim.physical.status", character=character)
    assert isinstance(snapshot, dict), snapshot
    assert isinstance(snapshot.get("configured"), bool), snapshot
    assert isinstance(snapshot.get("state"), str), snapshot
    assert isinstance(snapshot.get("peak_deg"), (int, float)), snapshot
    assert isinstance(snapshot.get("last_bone"), str), snapshot
    return snapshot


def robot_profile(character, entity, ground_y=None):
    # RTP stores canonical names with the imported character's prefix.
    profile = dict(character=character, target=entity, max_deg=12.0,
                   frequency_hz=5.0, propagation=0.28)
    if ground_y is not None:
        profile.update(ground_y=ground_y, links=[
            {"bone": f"{character}_root", "mass": 10.0, "radius": 0.075},
            {"bone": f"{character}_chassis", "axis": [1, 0, 0],
             "mass": 8.0, "radius": 0.09, "limit_deg": 25.0},
            {"bone": f"{character}_torso", "axis": [1, 0, 0],
             "mass": 5.0, "radius": 0.085, "limit_deg": 30.0},
            {"bone": f"{character}_head", "axis": [1, 0, 0],
             "mass": 2.0, "radius": 0.10, "limit_deg": 40.0},
        ])
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT,
                        help="Current Son_Sinyal.rtp used to discover sentry IDs")
    parser.add_argument("--player", action="store_true")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--fall", action="store_true",
                        help="Also exercise fall/ragdoll/recovery (disposable scene only)")
    parser.add_argument("--ground-y", type=float,
                        help="Ground height required by --fall")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--enable-only", action="store_true",
                       help="Configure both sentries for normal play and leave them enabled")
    modes.add_argument("--disable", action="store_true",
                       help="Explicitly reset configured sentries without running impacts")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.ground_y is not None and not math.isfinite(args.ground_y):
        parser.error("--ground-y must be finite")
    if args.fall and args.ground_y is None:
        parser.error("--ground-y is required with --fall")
    if args.ground_y is not None and not (args.enable_only or args.fall):
        parser.error("--ground-y requires --fall or --enable-only")
    if args.fall and (args.enable_only or args.disable):
        parser.error("--fall cannot be combined with --enable-only or --disable")
    characters = load_character_ids(args.project)
    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    configured = []
    try:
        before = {character: status(ipc, character) for character in characters}
        if args.disable:
            for character, snapshot in before.items():
                if snapshot["configured"]:
                    ipc.call("anim.physical.reset", character=character)
            print("PASS R-07 physical animation disabled for configured sentries")
            return
        if any(snapshot["configured"] for snapshot in before.values()):
            raise AssertionError(
                "refusing to overwrite an existing R-07 physical-animation configuration")

        head = f"{characters[0]}_head"
        for character, entity in zip(characters, SENTRY_ENTITIES):
            config = robot_profile(character, entity, args.ground_y)
            if not args.enable_only:
                config["event_strength"] = 0.0
            result = ipc.call("anim.physical.configure", **config)
            assert isinstance(result, dict), result
            configured.append(character)
        if args.enable_only:
            print("PASS R-07 physical animation enabled for both sentries")
            configured.clear()
            return
        assert all(status(ipc, character)["configured"] for character in characters)

        baseline = {character: status(ipc, character) for character in characters}

        def poll(character, predicate):
            snapshot = status(ipc, character)
            return snapshot if predicate(snapshot) else None

        ipc.call("anim.physical.impact", character=characters[0], bone=head,
                 direction=[1.0, 0.0, 0.0], strength=0.5)

        reacting = wait_for(
            "west sentry head reaction",
            lambda: poll(characters[0], lambda snapshot:
                         snapshot["state"] == "reacting" and
                         snapshot["peak_deg"] > baseline[characters[0]]["peak_deg"]),
            args.timeout)
        assert reacting["last_bone"] == head, reacting
        untouched = status(ipc, characters[1])
        assert untouched["state"] == baseline[characters[1]]["state"], untouched
        assert untouched["peak_deg"] == baseline[characters[1]]["peak_deg"], untouched
        assert untouched["last_bone"] == baseline[characters[1]]["last_bone"], untouched

        wait_for("west sentry balanced", lambda: poll(
            characters[0], lambda snapshot: snapshot["state"] == "balanced" and
            snapshot["peak_deg"] < reacting["peak_deg"]), args.timeout)

        point = status(ipc, characters[0])["joint_position"]
        assert len(point) == 3 and all(math.isfinite(v) for v in point)
        point[1] += 0.10  # Inside the head, away from its shared torso endpoint.
        ipc.call("anim.physical.impact", character=characters[0], point=point,
                 direction=[-1.0, 0.0, 0.0], strength=0.35)
        point_reaction = wait_for(
            "west sentry point reaction",
            lambda: poll(characters[0], lambda snapshot:
                         snapshot["state"] == "reacting" and snapshot["peak_deg"] > 0),
            args.timeout)
        assert point_reaction["last_bone"] == head, point_reaction
        wait_for("west sentry balanced", lambda: poll(
            characters[0], lambda snapshot: snapshot["state"] == "balanced"),
            args.timeout)

        if args.fall:
            ipc.call("anim.physical.impact", character=characters[0], bone=head,
                     direction=[1.0, 0.0, 0.0], strength=1.0, fall=True)
            fall = wait_for(
                "west sentry fall",
                lambda: poll(characters[0], lambda snapshot:
                             snapshot["state"] in {"falling", "ragdoll"}),
                args.timeout)
            assert fall["state"] in {"falling", "ragdoll"}, fall
            wait_for("west sentry recovery", lambda: poll(
                characters[0], lambda snapshot: snapshot["state"] == "recovering"),
                args.timeout)
            wait_for("west sentry recovered", lambda: poll(
                characters[0], lambda snapshot: snapshot["state"] == "balanced"),
                args.timeout)
        print("PASS R-07 physical animation isolation, head impact, and recovery")
    finally:
        try:
            for character in configured:
                ipc.call("anim.physical.reset", character=character)
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
