#!/usr/bin/env python3
"""Living World T11: live creature checks against whatever scene is open.

Switches creatures on for the run, saves nothing, restores every setting it touches,
and finishes within 60 s unless --perch is passed (bird perching may take up to 90 s).

Checks:
  1. (--perch) Birds: if perches > 0, perched > 0 within 90 s and nearest
     same-species perched neighbor distance is >= 0.2 m.
  2. Flee collision: the player walks at the nearest solid animal; once it has left,
     its body must be gone from the old place.
  3. Grazing rate: under an accelerated world clock, world.changes grows by at
     most a few plants per game minute (not dozens).
  4. Wildlife audio: with sounds enabled, sound_events.started increases; with
     sounds disabled, sound_events.voices returns to 0.
  5. Stop cleanup: after game.playtest stop, no active voices or setting drift remain.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rt_ipc import RtIpc  # type: ignore

BIRD_STATE_PERCHED = 0
MIN_PERCH_SPACING_M = 0.2
PERCH_TIMEOUT_S = 90.0
DEFAULT_BUDGET_S = 60.0
GRAZING_MAX_PER_MIN = 20.0
GRAZING_SAMPLE_S = 10.0


def dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt(
        (float(a[0]) - float(b[0])) ** 2
        + (float(a[1]) - float(b[1])) ** 2
        + (float(a[2]) - float(b[2])) ** 2
    )


def camera_position(cam: dict) -> list[float]:
    for key in ("position", "lookfrom", "eye"):
        val = cam.get(key)
        if isinstance(val, list) and len(val) == 3:
            return [float(val[0]), float(val[1]), float(val[2])]
    return [0.0, 0.0, 0.0]


def check_perching(ipc: RtIpc, cam_pos: list[float], check) -> None:
    st = ipc.call("fauna.birds.status")
    perches = int(st.get("perches", 0))
    if perches <= 0:
        check("bird_perch_has_tree_tops", False, f"enabled={st.get('enabled')} perches=0: open a scene with trees")
        return

    deadline = time.monotonic() + PERCH_TIMEOUT_S
    perched = int(st.get("perched", 0))
    while perched <= 0 and time.monotonic() < deadline:
        time.sleep(1.0)
        st = ipc.call("fauna.birds.status")
        perched = int(st.get("perched", 0))

    check("bird_perch_within_90s", perched > 0, f"perches={perches} perched={perched}")
    if perched <= 0:
        return

    around = ipc.call("fauna.birds.around", at=cam_pos, radius=500.0, limit=32)
    perched_by_species: dict[str, list[list[float]]] = {}
    for bird in around.get("birds", []):
        if int(bird.get("state", -1)) == BIRD_STATE_PERCHED:
            sp = str(bird.get("species", ""))
            perched_by_species.setdefault(sp, []).append(bird["at"])

    min_gap = float("inf")
    pairs = 0
    for pts in perched_by_species.values():
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                pairs += 1
                gap = dist3(pts[i], pts[j])
                if gap < min_gap:
                    min_gap = gap

    if pairs > 0:
        check("bird_perch_spacing", min_gap >= MIN_PERCH_SPACING_M,
              f"pairs={pairs} min_gap_m={min_gap:.3f}")
    else:
        check("bird_perch_spacing", True, f"perched={perched} pairs_in_500m=0 (no overlap sample)")


def untracked_at(ipc: RtIpc, at: list[float]) -> int:
    hit = ipc.call("physics.overlap_sphere", center=[at[0], at[1] + 0.5, at[2]], radius=0.8)
    return int(hit.get("untracked_bodies", 0))


def flat(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[2] - b[2])


def check_flee_collision(ipc: RtIpc, check) -> None:
    """Walk the player at the nearest animal: only the player's own position scares animals."""
    player = lambda: ipc.call("game.input_inject", status_only=True)["position"]
    around = lambda: ipc.call("fauna.animals.around", at=player(), radius=200.0, limit=32)["animals"]
    if not around():
        check("flee_has_animal", False, "no animal within 200 m of the player")
        return

    sign = 1.0
    last_error = None
    solid = None  # (key, place, untracked count) of an animal seen with a body
    deadline = time.monotonic() + 22.0
    while time.monotonic() < deadline:
        start = player()
        animals = sorted(around(), key=lambda a: flat(a["at"], start))
        if solid is None:
            for a in animals:
                count = untracked_at(ipc, a["at"]) if a.get("form") == "full" else 0
                if count > 0:
                    solid = (a["key"], [float(v) for v in a["at"]], count)
                    break
        if solid is not None:
            place = solid[1]
            now = next((a for a in animals if a["key"] == solid[0]), None)
            others = [a for a in animals if a["key"] != solid[0] and flat(a["at"], place) < 3.0]
            if (now is None or flat(now["at"], place) > 4.0) and not others and flat(start, place) > 2.0:
                time.sleep(0.3)
                left = untracked_at(ipc, place)
                check("flee_no_ghost_collider", left < solid[2],
                      f"act={now and now.get('act')} bodies at old place {solid[2]}->{left}")
                ipc.call("game.input_inject", clear=True)
                return
        goal = next((a["at"] for a in animals if solid and a["key"] == solid[0]), animals[0]["at"] if animals else None)
        if goal is None:
            break
        ipc.call("game.input_inject", move=[0.0, 1.0], sprint=True, duration_s=0.6, replace=True)
        time.sleep(0.6)
        end = player()
        if flat(end, start) < 0.2:
            ipc.call("game.input_inject", look_delta=[0.8, 0.0], duration_s=0.0, replace=True)
            continue
        heading = math.atan2(end[0] - start[0], end[2] - start[2])
        wanted = math.atan2(goal[0] - end[0], goal[2] - end[2])
        error = math.remainder(wanted - heading, 2.0 * math.pi)
        if last_error is not None and abs(error) > abs(last_error) + 0.2:
            sign = -sign  # the controller's yaw runs the other way
        last_error = error
        if abs(error) > 0.05:
            ipc.call("game.input_inject", look_delta=[sign * error, 0.0], duration_s=0.0, replace=True)
            time.sleep(0.1)
    ipc.call("game.input_inject", clear=True)
    check("flee_sampled", False, "no solid animal left its place" if solid else "never got near a solid animal")


def check_grazing_rate(ipc: RtIpc, saved_time: dict, budget_deadline: float, check) -> None:
    before = ipc.call("world.changes")
    base_count = len(before.get("items", []))
    base_sec = float(before.get("seconds", 0.0))

    remaining = max(2.0, min(GRAZING_SAMPLE_S, budget_deadline - time.monotonic() - 12.0))
    ipc.call("world.time.set", rate=60.0)
    t0 = time.monotonic()
    time.sleep(remaining)
    wall_dt = max(0.001, time.monotonic() - t0)
    after = ipc.call("world.changes")
    ipc.call("world.time.set", rate=saved_time["rate"])

    after_count = len(after.get("items", []))
    after_sec = float(after.get("seconds", base_sec))
    delta_items = after_count - base_count
    delta_sec = after_sec - base_sec
    effective_sec = delta_sec if delta_sec > 0.1 else wall_dt
    per_min = delta_items / (effective_sec / 60.0)
    check("grazing_changes_per_minute", per_min <= GRAZING_MAX_PER_MIN,
          f"delta={delta_items} dt_s={effective_sec:.1f} per_min={per_min:.2f}")


def check_sounds(ipc: RtIpc, check) -> None:
    ipc.call("fauna.animals.set", sounds=True)
    st0 = ipc.call("fauna.animals.status").get("sound_events", {})
    started0 = int(st0.get("started", 0))

    deadline = time.monotonic() + 8.0
    st1 = st0
    while time.monotonic() < deadline:
        time.sleep(0.5)
        st1 = ipc.call("fauna.animals.status").get("sound_events", {})
        if int(st1.get("started", 0)) > started0:
            break

    started1 = int(st1.get("started", 0))
    voices_on = int(st1.get("voices", -1))
    check("sound_started_increases", started1 > started0,
          f"started={started0}->{started1} voices={voices_on}")

    ipc.call("fauna.animals.set", sounds=False)
    time.sleep(0.5)
    st_off = ipc.call("fauna.animals.status").get("sound_events", {})
    voices_off = int(st_off.get("voices", -1))
    check("sound_off_zero_voices", voices_off == 0, f"voices={voices_off}")


def settings_match(actual: dict, saved: dict) -> list[str]:
    diffs: list[str] = []
    for k, v in saved.items():
        if actual.get(k) != v:
            diffs.append(f"{k}:{actual.get(k)}!={v}")
    return diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="T11 live creature checks")
    parser.add_argument("--perch", action="store_true",
                        help="Run the bird perching check (up to 90 s)")
    args = parser.parse_args()

    t_start = time.monotonic()
    budget_deadline = t_start + (PERCH_TIMEOUT_S + DEFAULT_BUDGET_S if args.perch else DEFAULT_BUDGET_S)
    rows: list[tuple[str, bool, str]] = []
    ipc: RtIpc | None = None
    saved_animals: dict | None = None
    saved_birds: dict | None = None
    saved_time: dict | None = None
    saved_cam_pos: list[float] | None = None
    started_playtest = False

    def check(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, ok, detail))

    try:
        ipc = RtIpc()
        saved_animals = ipc.call("fauna.animals.get")
        saved_birds = ipc.call("fauna.birds.get")
        saved_time = ipc.call("world.time.get")
        saved_cam_pos = camera_position(ipc.call("camera.get"))

        ipc.call("game.playtest", operation="start")
        started_playtest = True
        # Most scenes keep creatures off: a check without creatures proves nothing.
        ipc.call("fauna.animals.set", enabled=True, density=4.0)
        ipc.call("fauna.birds.set", enabled=True)
        time.sleep(1.5)

        if args.perch:
            check_perching(ipc, saved_cam_pos, check)

        check_flee_collision(ipc, check)
        check_grazing_rate(ipc, saved_time, budget_deadline, check)
        check_sounds(ipc, check)

    except Exception as exc:
        check("fatal_exception", False, str(exc))
    finally:
        if ipc is not None:
            if saved_cam_pos is not None:
                try:
                    ipc.call("camera.set_position", position=saved_cam_pos)
                except Exception:
                    pass
            if saved_time is not None and "rate" in saved_time:
                try:
                    ipc.call("world.time.set", rate=saved_time["rate"])
                except Exception:
                    pass
            if saved_animals is not None:
                try:
                    ipc.call("fauna.animals.set", **saved_animals)
                except Exception:
                    pass
            if saved_birds is not None:
                try:
                    ipc.call("fauna.birds.set", **saved_birds)
                except Exception:
                    pass
            if started_playtest:
                try:
                    ipc.call("game.playtest", operation="stop")
                    time.sleep(0.4)
                except Exception:
                    pass

            # Check (5): after Playtest stops, verify no active voices or setting drift remain.
            try:
                st_stop = ipc.call("fauna.animals.status")
                voices_stop = int(st_stop.get("sound_events", {}).get("voices", -1))
                diffs: list[str] = []
                if saved_animals is not None:
                    diffs.extend(f"animals.{d}" for d in settings_match(ipc.call("fauna.animals.get"), saved_animals))
                if saved_birds is not None:
                    diffs.extend(f"birds.{d}" for d in settings_match(ipc.call("fauna.birds.get"), saved_birds))
                if saved_time is not None and "rate" in saved_time:
                    cur_rate = ipc.call("world.time.get").get("rate")
                    if cur_rate != saved_time["rate"]:
                        diffs.append(f"time.rate:{cur_rate}!={saved_time['rate']}")
                check("stop_no_leftover_state", voices_stop == 0 and not diffs,
                      f"voices={voices_stop} diffs={diffs}")
            except Exception as exc:
                check("stop_no_leftover_state", False, str(exc))
            finally:
                ipc.close()

    elapsed = time.monotonic() - t_start
    if not args.perch:
        check("within_60s_budget", elapsed <= DEFAULT_BUDGET_S, f"elapsed={elapsed:.1f}s")

    print("\n=== T11 rt_creature_checks.py ===")
    passed = sum(1 for _, ok, _ in rows if ok)
    for name, ok, detail in rows:
        print(f"  {'PASS' if ok else 'FAIL':4s}  {name:34s}  {detail}")
    print(f"SUMMARY: {passed}/{len(rows)} PASS ({elapsed:.1f}s)")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
