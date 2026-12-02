"""Live check of the CharacterVirtual movement path on a RADIAL (planet) controller.

Needs a project with an enabled third-person controller that has `world_center`
(e.g. local_assets/minik_dunya/adventure/*_acceptance/Minik_Dunya.rtp) open in the
Player (default) or in a running Studio Playtest (--studio). The original controller
config is restored at the end. Checks:
  1. controller.configure reaches the live controller,
  2. walking keeps the feet on the planet surface (radius drift small),
  3. jump lifts the feet off the surface and they land again.
"""
from __future__ import annotations

import argparse
import math
import sys
import time

import rt_ipc

PLAYER_PIPE_NAME = r"\\.\pipe\RayTrophiPlayer"


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--studio", action="store_true", help="Use the Studio pipe (Playtest must be running).")
    args = parser.parse_args()
    ipc = rt_ipc.RtIpc() if args.studio else rt_ipc.RtIpc(PLAYER_PIPE_NAME)

    status = ipc.call("game.session", operation="controller.status")
    original = status.get("third_person_controller") or {}
    center = original.get("world_center")
    if not original.get("enabled") or center is None:
        print("SKIP: open a project whose third-person controller is radial (world_center)")
        return 0

    def st():
        return ipc.call("game.input_inject", status_only=True)

    failures = []

    def check(label, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + label + (f"  ({detail})" if detail else ""))
        if not ok:
            failures.append(label)

    try:
        cfg = dict(original)
        reply = ipc.call("game.session", operation="controller.configure", config=cfg)
        time.sleep(1.0)
        s0 = st()
        live = bool(reply.get("applied")) and s0.get("on_ground") is not None
        check("configure reaches the live controller", live,
              f"applied={reply.get('applied')} on_ground={s0.get('on_ground')}")
        if not live:
            return 1
        r0 = dist(s0["position"], center)
        ipc.call("game.input_inject", action="forward", duration_s=1.5)
        time.sleep(2.0)
        s1 = st()
        walked = dist(s0["position"], s1["position"])
        r1 = dist(s1["position"], center)
        check("walks on the planet", walked > 0.5, f"{walked:.2f} m")
        check("stays on the surface while walking", abs(r1 - r0) < 0.15 and bool(s1.get("on_ground")),
              f"radius {r0:.3f} -> {r1:.3f}, on_ground={s1.get('on_ground')}")
        ipc.call("game.input_inject", action="jump")
        peak = 0.0
        for _ in range(30):
            time.sleep(0.04)
            peak = max(peak, dist(st()["position"], center) - r1)
        time.sleep(1.2)
        s2 = st()
        r2 = dist(s2["position"], center)
        check("jump leaves the surface", peak > 0.2, f"peak {peak:.3f} m")
        check("lands again", abs(r2 - r1) < 0.15 and bool(s2.get("on_ground")),
              f"radius {r2:.3f}, on_ground={s2.get('on_ground')}")
    finally:
        ipc.try_call("game.session", operation="controller.configure", config=original)
    print("ALL PASS" if not failures else f"FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
