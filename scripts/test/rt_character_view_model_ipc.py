"""Live IPC acceptance of the first-person view-model (F6).

Run on an EMPTY Studio scene. Builds a floor and a small "gun" box authored far away
(5, 0.5, 5), configures a first-person controller with
first_person.view_model {object, offset, fov_deg, depth_scale} and checks:

  1. status.view_model: active, 1 piece, camera-only ray visibility, near_m from the
     geometry (box 0.4 m long centred 0.45 m ahead -> nearest 0.25 m * depth_scale)
  2. the object's WORLD transform sits at eye + depth_scale * (camera-space offset)
     and its scale is depth_scale (FOV ratio 1 with fov_deg 0)
  3. the item follows the view: a 90 deg yaw carries it round the eye, same frame
  4. its own FOV: fov_deg 40 under a 75 deg camera -> fov_ratio tan(37.5)/tan(20),
     x/y scale = depth_scale * ratio, z scale = depth_scale; with aim zoom the ratio
     tracks the camera FOV so the item keeps its on-screen size
  5. scene.get_ray_visibility: camera true, shadow false while held
  6. Playtest Stop restores the authored transform and the ray flags
  7. a view_model object that is also a collider is rejected

The most silent failures this guards against:
  * the item is placed but one frame late (refit serviced before the controller
    tick) -- it would swim while turning; check 3 reads the pose right after a
    single-frame look
  * flags stuck after Stop: the gun keeps casting no shadow in the editor forever
"""

import argparse
import math
import sys
import time

from rt_ipc import PIPE_NAME, RtIpc, RtIpcError

EYE = 1.65
BASE_FOV = 75.0
SCALE = 0.05
OFFSET = [0.2, -0.2, -0.45]
AUTHORED = [5.0, 0.5, 5.0]
GUN_LEN = 0.4


def wait_for(label, probe, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = probe()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for {label}")


def close(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


def fmt(v):
    return "[" + ", ".join(f"{x:.4f}" for x in v) + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipe", default=None)
    parser.add_argument("--timeout", type=float, default=8.0)
    args = parser.parse_args()
    ipc = RtIpc(args.pipe or PIPE_NAME)
    created = []
    original_cfg = None
    failures = []

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            failures.append(msg)

    def status():
        return ipc.call("game.input_inject", status_only=True)

    def configure(cfg):
        return ipc.call("game.session", operation="controller.configure", config=cfg)

    def playtest(op):
        return ipc.call("game.playtest", operation=op)

    # Background Studio: the Playtest controller only ticks while the virtual queue
    # holds a command, so every action replaces the queue and is followed by a hold.
    def keep_stepping(seconds, replace=False):
        ipc.call("game.input_inject", move=[0.0, 0.0], duration_s=seconds, replace=replace)

    def restart_playtest():
        if playtest("status")["active"]:
            playtest("stop")
        assert playtest("start")["active"]
        wait_for("controller ready", lambda: status() if status()["ready"] else None,
                 args.timeout)
        keep_stepping(3.0)
        wait_for("grounded", lambda: (lambda t: t if t["on_ground"] is True else None)(status()),
                 args.timeout)

    def world(name):
        return ipc.call("scene.get_world_transform", name=name)

    def eye_basis(s):
        """Camera basis from the controller's yaw/pitch (pitch 0 here)."""
        yaw = math.radians(s["yaw_deg"] if "yaw_deg" in s else s["yaw"])
        cam = ipc.call("camera.get")
        lf = cam.get("position") or cam.get("lookfrom")
        la = cam.get("target") or cam.get("lookat")
        fwd = [la[i] - lf[i] for i in range(3)]
        n = math.sqrt(sum(x * x for x in fwd))
        fwd = [x / n for x in fwd]
        up = [0.0, 1.0, 0.0]
        right = [fwd[1] * up[2] - fwd[2] * up[1], fwd[2] * up[0] - fwd[0] * up[2],
                 fwd[0] * up[1] - fwd[1] * up[0]]
        return lf, right, up, fwd, yaw

    def expected_centre(ratio=1.0):
        eye, right, up, fwd, _ = eye_basis(status())
        # camera space (x right, y up, z back): offset scaled by K = (s r, s r, s)
        x, y, z = OFFSET[0] * SCALE * ratio, OFFSET[1] * SCALE * ratio, OFFSET[2] * SCALE
        return [eye[i] + right[i] * x + up[i] * y - fwd[i] * z for i in range(3)]

    try:
        original_cfg = ipc.call("game.session", operation="controller.status").get(
            "character_controller") or {}

        floor = ipc.call("scene.add_primitive", type="cube", name="vm_floor", size=1.0)
        created.append(floor)
        ipc.call("scene.set_transform", name=floor, translation=[0.0, -0.2, 0.0],
                 scale=[60.0, 0.4, 60.0])
        gun = ipc.call("scene.add_primitive", type="cube", name="vm_gun", size=1.0)
        created.append(gun)
        ipc.call("scene.set_transform", name=gun, translation=AUTHORED,
                 scale=[0.1, 0.1, GUN_LEN])
        authored = world(gun)
        ray0 = ipc.call("scene.get_ray_visibility", name=gun)
        ipc.call("camera.set_position", position=[0.0, EYE, 0.0])
        ipc.call("camera.set_target", target=[0.0, EYE, -10.0])

        vm = {"object": gun, "offset": OFFSET, "rotation_deg": [0.0, 0.0, 0.0],
              "fov_deg": 0.0, "depth_scale": SCALE}
        base = {
            "enabled": True, "view": "first_person", "character": "",
            "first_person": {"eye_height": EYE, "fov_deg": BASE_FOV, "body": "hidden",
                             "view_model": vm},
            "move_speed": 2.5, "colliders": [floor], "spawn": [0.0, 0.0, 0.0],
            "aim": {"fov_deg": 40.0, "transition_s": 0.05, "look_scale": 1.0},
        }

        # ---- 7: validation first (cheap, no Playtest) ---------------------------------
        bad = dict(base, colliders=[floor, gun])
        ok, err = ipc.try_call("game.session", operation="controller.configure", config=bad)
        check(not ok and "collider" in str(err),
              f"view_model object that is also a collider rejected ({err})")

        # ---- 1: status ----------------------------------------------------------------
        configure(base)
        restart_playtest()
        v = status()["view_model"]
        check(v["active"] is True and v["pieces"] == 1, f"view-model active, 1 piece ({v})")
        check(v["camera_only"] == 1, f"camera-only ray visibility applied ({v['camera_only']})")
        want_near = (-(OFFSET[2]) - GUN_LEN / 2.0) * SCALE
        check(abs(v["near_m"] - want_near) < 0.002,
              f"near_m {v['near_m']:.4f} ~ {want_near:.4f}")
        check(abs(v["fov_ratio"] - 1.0) < 1e-4, f"fov_ratio {v['fov_ratio']:.4f} == 1 (fov_deg 0)")

        # ---- 2: world placement --------------------------------------------------------
        w = world(gun)
        want = expected_centre()
        check(close(w["translation"], want, 0.002),
              f"held at {fmt(w['translation'])} == eye + s*offset {fmt(want)}")
        check(close(w["scale"], [0.1 * SCALE, 0.1 * SCALE, GUN_LEN * SCALE], 1e-4),
              f"scale {fmt(w['scale'])} == authored * depth_scale")

        # ---- 3: follows the view in the same frame ------------------------------------
        ipc.call("game.input_inject", look_delta=[math.pi / 2.0, 0.0], duration_s=0.0,
                 replace=True)
        time.sleep(0.25)   # the zero-duration look is consumed by one tick; queue then empty
        w = world(gun)
        want = expected_centre()
        check(close(w["translation"], want, 0.002),
              f"after 90 deg yaw held at {fmt(w['translation'])} == {fmt(want)}")
        ipc.call("game.input_inject", look_delta=[-math.pi / 2.0, 0.0], duration_s=0.0,
                 replace=True)
        time.sleep(0.25)

        # ---- 5: ray visibility while held ---------------------------------------------
        r = ipc.call("scene.get_ray_visibility", name=gun)
        check(r["camera"] is True and r["shadow"] is False,
              f"held item camera-only: camera={r['camera']} shadow={r['shadow']}")

        # ---- 4: own FOV ----------------------------------------------------------------
        configure(dict(base, first_person=dict(base["first_person"],
                                               view_model=dict(vm, fov_deg=40.0))))
        restart_playtest()
        want_ratio = math.tan(math.radians(BASE_FOV / 2)) / math.tan(math.radians(20.0))
        v = status()["view_model"]
        check(abs(v["fov_ratio"] - want_ratio) < 1e-3,
              f"fov_ratio {v['fov_ratio']:.4f} == tan(37.5)/tan(20) {want_ratio:.4f}")
        w = world(gun)
        sx = 0.1 * SCALE * want_ratio
        check(close(w["scale"], [sx, sx, GUN_LEN * SCALE], 2e-4),
              f"scale {fmt(w['scale'])} == x/y * ratio, z unscaled")
        want = expected_centre(want_ratio)
        check(close(w["translation"], want, 0.002),
              f"own-FOV placement {fmt(w['translation'])} == {fmt(want)}")
        # Aim zoom 75 -> 40: the item's ratio follows tan(cam/2)/tan(vm/2) -> 1.0
        ipc.call("game.input_inject", aim=True, duration_s=0.8, replace=True)
        keep_stepping(0.5)
        time.sleep(0.5)
        s = status()
        aimed_ratio = math.tan(math.radians(s["aim"]["fov_deg"] / 2)) / math.tan(math.radians(20.0))
        check(abs(s["aim"]["fov_deg"] - 40.0) < 1.0 and
              abs(s["view_model"]["fov_ratio"] - aimed_ratio) < 2e-3,
              f"aimed: camera fov {s['aim']['fov_deg']:.2f}, ratio {s['view_model']['fov_ratio']:.4f}"
              f" ~ {aimed_ratio:.4f} (item keeps its on-screen size)")
        time.sleep(1.0)

        # ---- 6: Stop restores ----------------------------------------------------------
        playtest("stop")
        time.sleep(0.2)
        w = world(gun)
        check(close(w["translation"], authored["translation"], 1e-4) and
              close(w["scale"], authored["scale"], 1e-4),
              f"Stop restored the authored transform {fmt(w['translation'])} {fmt(w['scale'])}")
        r = ipc.call("scene.get_ray_visibility", name=gun)
        check(r["camera"] == ray0["camera"] and r["shadow"] == ray0["shadow"],
              f"Stop restored ray visibility camera={r['camera']} shadow={r['shadow']}")

        print("ALL PASS" if not failures else f"{len(failures)} FAIL")
        return 0 if not failures else 1
    finally:
        try:
            ipc.try_call("game.input_inject", clear=True)
            if playtest("status")["active"]:
                playtest("stop")
            if original_cfg is not None:
                ipc.try_call("game.session", operation="controller.configure",
                             config=original_cfg)
            for name in created:
                ipc.try_call("scene.delete", name=name)
        except RtIpcError as exc:
            print(f"cleanup failed: {exc}", file=sys.stderr)
        ipc.close()


if __name__ == "__main__":
    raise SystemExit(main())
