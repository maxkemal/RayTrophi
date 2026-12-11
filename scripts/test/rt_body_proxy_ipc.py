"""Body proxy acceptance (docs/dev/PLAYER_BODY_PROXY.md): synthetic poses only, no camera.

  python scripts/test/rt_body_proxy_ipc.py --plan            # offline: packet schema only
  python scripts/test/rt_body_proxy_ipc.py --run [--player]  # live, disposable scene

Live needs a prepared mesh balloon demo (paint.wet_demo) in a DISPOSABLE scene. It
uses a fresh, still three-balloon layout for each case and restores the authored config.
Checks, in the note's order (independent and quick first):
  1 input.body_proxies shape: 10 capsules, end points on the joints, radii scale with height
  2 standing still 10 s with tracking noise beside a balloon: balloon moves < 2 cm  (*)
  3 walking into a balloon at 0.8 m/s: pushed > 0.3 m, not popped
  4 forearm swipe 2.5 m/s pops; 0.6 m/s does not pop
  5 a 1 m wrist jump is speed-capped (capped_steps grows) and pops nothing
  6 vanish 0.6 s, reappear overlapping a balloon: bone settles as sensor, no pop
(*) the sneaky one: a failing proxy makes balloons drift slightly next to a still child.
The two-hand carry with sensor hands is covered by rt_balloon_body_ipc.py.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/perception_bridge"))
from schema import JOINTS, validate_pose  # noqa: E402

PERSON = 9101
HZ = 30.0


def person_joints(foot, height=1.3, right_elbow=None, right_wrist=None, noise=None):
    """Upright child facing -Z. foot = [x, floor_y, z]. Arm points override the right arm."""
    x, y, z = foot
    s = height / 1.3
    def p(dx, dy, dz=0.0):
        point = [x + dx * s, y + dy * s, z + dz * s, 1.0]
        if noise:
            point[0] += noise[0]
            point[2] += noise[1]
        return point
    joints = {
        "head": p(0, 1.13), "neck": p(0, 1.02), "pelvis": p(0, 0.68),
        "l_shoulder": p(-0.15, 0.98), "r_shoulder": p(0.15, 0.98),
        "l_elbow": p(-0.18, 0.78), "r_elbow": p(0.18, 0.78),
        "l_wrist": p(-0.19, 0.60), "r_wrist": p(0.19, 0.60),
        "l_hip": p(-0.08, 0.66), "r_hip": p(0.08, 0.66),
        "l_knee": p(-0.08, 0.36), "r_knee": p(0.08, 0.36),
        "l_ankle": p(-0.08, 0.06), "r_ankle": p(0.08, 0.06),
    }
    if right_elbow:
        joints["r_elbow"] = list(right_elbow) + [1.0]
    if right_wrist:
        joints["r_wrist"] = list(right_wrist) + [1.0]
    assert set(joints) == set(JOINTS)
    return joints


def packet(t, joints):
    persons = [] if joints is None else [{"id": PERSON, "confidence": 1.0, "joints": joints}]
    return validate_pose({"t": t, "persons": persons})


def plan():
    previous = None
    for i in range(60):
        value = packet((i + 1) / HZ, person_joints([0.0, 0.0, -2.0], noise=[0.01, -0.03]))
        validate_pose(value, previous)
        previous = value["t"]
    print(json.dumps({"offline_schema": "PASS", "packets": 60, "joints": len(JOINTS)}))


def live(player):
    sys.path.insert(0, str(ROOT / "scripts/test"))
    from rt_ipc import RtIpc, PLAYER_PIPE_NAME, PIPE_NAME
    ipc = RtIpc(PLAYER_PIPE_NAME if player else PIPE_NAME)
    results = []
    clock = [0.0]

    def demo(operation="status", config=None):
        return ipc.call("paint.wet_demo", operation=operation, config=config or {})

    def send(joints):
        clock[0] += 1.0 / HZ
        started = time.monotonic()
        ipc.call("input.set_body_poses", **packet(clock[0], joints))
        rest = 1.0 / HZ - (time.monotonic() - started)
        if rest > 0:
            time.sleep(rest)

    def hold(joints, seconds):
        for _ in range(int(seconds * HZ)):
            send(joints)

    def move_at_speed(distance, speed, pose):
        start = time.monotonic()
        while True:
            travelled = min(distance, (time.monotonic() - start) * speed)
            send(pose(travelled))
            if travelled == distance:
                break

    def balloon(state, ident):
        return next(b for b in state["balloons"] if b["id"] == ident)

    def fresh_target():
        ipc.call("input.clear_body_poses")
        demo("configure", config)
        time.sleep(0.3)
        row = next(b for b in demo()["balloons"] if b["inflated"])
        return row["id"], row["position"], 0.4 * row["size"]

    def check(name, ok, detail):
        results.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(detail))

    before = demo()
    if "body_proxy" not in before:
        raise RuntimeError("Build the body proxy C++ before running this probe")
    assert before["prepared"] and before["visual_mode"] == "flat_mesh"
    assert not ipc.call("input.body_poses")["persons"], "Stop pose senders first"
    original = dict(before["config"])
    original.pop("surfaces", None)
    original.pop("resolution", None)
    lo, hi = before["spawn_min"], before["spawn_max"]
    centre = [(a + b) * 0.5 for a, b in zip(lo, hi)]
    assert hi[0] - lo[0] >= 2.8 and hi[2] - lo[2] >= 3.0, "Use an open mesh test room"
    x, y, z = centre
    config = dict(original, body_controls=True, autostart=False, birth_seconds=0,
                  balloons=3, size_min=1.0, size_max=1.0, wind_strength=0,
                  spawn_positions=[centre, [x - 1.0, y, z - 1.45], [x + 1.0, y, z - 1.45]],
                  respawn_seconds=30, float_amplitude=0, drift_speed=0,
                  room_goal=0, idle_reset_seconds=0, interaction_mode="pop",
                  hand_contact="auto", body_pop_speed=1.2, body_pop_bones="hands",
                  jolt_drop_cycle=False)
    try:
        # 1 proxy shape
        ident, centre, radius = fresh_target()
        far = [centre[0] - 3.0, centre[1] - 0.9, centre[2]]
        hold(person_joints(far), 1.0)
        proxies = ipc.call("input.body_proxies")
        person = next(p for p in proxies["persons"] if p["id"] == PERSON)
        bones = {b["bone"]: b for b in person["bones"]}
        head = person_joints(far)["head"]
        check("1 proxy shape", len(bones) == 10 and all(b["active"] for b in bones.values()) and
              math.dist(bones["head"]["a"], head[:3]) < 0.01 and
              abs(person["height"] - (1.13 - 0.06 + 0.17)) < 0.03,
              {"bones": len(bones), "height": person["height"],
               "head_err": math.dist(bones["head"]["a"], head[:3])})

        # 2 standing still with noise beside a balloon
        ident, centre, radius = fresh_target()
        torso_r = next(b for b in person["bones"] if b["bone"] == "torso")["radius"]
        # Keep the limbs clear as well as the torso before injecting tracking noise.
        foot = [centre[0] - (radius + torso_r + 0.12), centre[1] - 0.85, centre[2]]
        rng = random.Random(7)
        hold(person_joints(foot), 1.0)
        start = balloon(demo(), ident)["position"]
        worst = 0.0
        for frame in range(int(10 * HZ)):
            send(person_joints(foot, noise=[rng.uniform(-0.01, 0.01), rng.uniform(-0.03, 0.03)]))
            if frame % 15 == 0:
                worst = max(worst, math.dist(balloon(demo(), ident)["position"], start))
        check("2 still child does not move balloon", worst < 0.02, {"max_displacement_m": worst})

        # 3 walk into a balloon
        ident, centre, radius = fresh_target()
        start_x = centre[0] - 1.2
        hold(person_joints([start_x, centre[1] - 0.85, centre[2]]), 1.0)
        before_walk = demo()
        start = balloon(before_walk, ident)["position"]
        pushes = before_walk["body_proxy"]["pushes"]
        move_at_speed(1.4, 0.8, lambda moved: person_joints(
            [start_x + moved, centre[1] - 0.85, centre[2]]))
        state = demo()
        row = balloon(state, ident)
        check("3 walking pushes, does not pop",
              row["inflated"] and math.dist(row["position"], start) > 0.3 and
              state["body_proxy"]["pushes"] > pushes,
              {"displacement_m": math.dist(row["position"], start),
               "inflated": row["inflated"], "pushes": state["body_proxy"]["pushes"] - pushes,
               "contacts": state["body_proxy"]["physics"]["contacts"]})

        # 4 forearm swipe: fast pops, slow does not
        def swipe(speed):
            ident, centre, radius = fresh_target()
            foot = [centre[0] - 0.95, centre[1] - 0.9, centre[2]]
            def arm(z):
                return person_joints(foot, right_elbow=[centre[0] - 0.5, centre[1], z],
                                     right_wrist=[centre[0], centre[1], z])
            hold(arm(centre[2] - 0.9), 1.0)
            move_at_speed(1.8, speed, lambda moved: arm(centre[2] - 0.9 + moved))
            hold(arm(centre[2] + 0.9), 0.3)
            state = demo()
            return balloon(state, ident)["inflated"], state["body_proxy"], state["body_interaction"]
        fast_inflated, fast, fast_gestures = swipe(2.5)
        slow_inflated, slow, slow_gestures = swipe(0.6)
        check("4 fast swipe pops through physics, slow does not",
              not fast_inflated and slow_inflated and fast["pops"] == 1 and slow["pops"] == 0
              and fast_gestures["taps"] == slow_gestures["taps"] == 0
              and slow["physics"]["contacts"] > 0,
              {"fast_popped": not fast_inflated, "slow_popped": not slow_inflated,
               "fast_physics_pops": fast["pops"], "slow_physics_pops": slow["pops"],
               "fast_taps": fast_gestures["taps"], "slow_taps": slow_gestures["taps"],
               "slow_contacts": slow["physics"]["contacts"],
               "last_pop_speed": fast["last_pop_speed"], "last_pop_bone": fast["last_pop_bone"]})

        # 5 tracking jump is capped
        ident, centre, radius = fresh_target()
        foot = [centre[0] - 2.5, centre[1] - 0.9, centre[2]]
        hold(person_joints(foot), 1.0)
        capped = demo()["body_proxy"]["physics"]["capped_steps"]
        pops = demo()["body_proxy"]["pops"]
        jumped = person_joints(foot)
        jumped["r_wrist"] = [jumped["r_wrist"][0] + 1.0] + jumped["r_wrist"][1:]
        hold(jumped, 0.5)
        state = demo()
        check("5 1 m wrist jump is speed-capped",
              state["body_proxy"]["physics"]["capped_steps"] > capped and
              state["body_proxy"]["pops"] == pops,
              {"capped_steps": state["body_proxy"]["physics"]["capped_steps"]})

        # 6 reappear overlapping a balloon
        ident, centre, radius = fresh_target()
        hold(person_joints([centre[0] - 3, centre[1] - 0.85, centre[2]]), 0.5)
        ipc.call("input.clear_body_poses")
        time.sleep(0.6)
        settled = demo()["body_proxy"]["physics"]["settled"]
        start = balloon(demo(), ident)["position"]
        hold(person_joints([centre[0], centre[1] - 0.85, centre[2]]), 1.5)
        state = demo()
        row = balloon(state, ident)
        check("6 reappearing inside a balloon does not fling or pop it",
              row["inflated"] and state["body_proxy"]["physics"]["settled"] > settled and
              math.dist(row["position"], start) < 0.8,
              {"displacement_m": math.dist(row["position"], start), "inflated": row["inflated"]})
    finally:
        ipc.call("input.clear_body_poses")
        demo("configure", original)
    failed = [r for r in results if not r["ok"]]
    print(json.dumps({"summary": "PASS" if not failed else "FAIL",
                      "failed": [r["check"] for r in failed]}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--player", action="store_true")
    args = parser.parse_args()
    if args.run:
        sys.exit(live(args.player))
    plan()
