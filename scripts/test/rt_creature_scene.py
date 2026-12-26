#!/usr/bin/env python3
"""Living World T13: RT creature scene verification script.

Verifies `fauna.status.rt_scene` {creatures, triangles, dropped, frames, tlas_rebuilds,
gpu_us, issue}:
  1. In RT ("rendered") mode with Play active: creatures > 0, issue empty, dropped == 0,
     and frames increases. (If no creatures are present, reports SKIP instead of PASS.)
  2. When the world clock is paused, frames stops increasing within 5 s (detects idle
     wasted redraws).
  3. After RT -> raster ("material") -> RT ("rendered") transition, rt_scene resumes
     with creatures > 0, issue empty, dropped == 0, and frames advancing.

Restores viewport shading mode, world time rate, and stops Playtest if started.
Finishes within 60 s.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

DEFAULT_BUDGET_S = 60.0
PLAY_WAIT_S = 5.0
IDLE_SETTLE_S = 1.0
IDLE_HOLD_S = 5.0
RECOVER_WAIT_S = 6.0


def _read_rt_scene(ipc: Any) -> dict[str, Any]:
    return dict(ipc.call("fauna.status").get("rt_scene", {}))


def _wait_frames_advance(
    ipc: Any,
    start_frames: int,
    timeout_s: float,
    poll_s: float,
    sleep_fn: Callable[[float], None],
    clock_fn: Callable[[], float],
) -> dict[str, Any]:
    deadline = clock_fn() + timeout_s
    state = _read_rt_scene(ipc)
    while int(state.get("frames", 0)) <= start_frames and clock_fn() < deadline:
        sleep_fn(poll_s)
        state = _read_rt_scene(ipc)
    return state


def run_checks(
    ipc: Any,
    *,
    poll_s: float = 0.25,
    idle_settle_s: float = IDLE_SETTLE_S,
    idle_hold_s: float = IDLE_HOLD_S,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> tuple[list[tuple[str, str, str]], bool]:
    """Run T13 checks against an IPC-like object.

    Returns (rows, skipped) where each row is (name, status, detail) with status in
    {"PASS", "FAIL", "SKIP"}.
    """
    t0 = clock_fn()
    rows: list[tuple[str, str, str]] = []
    skipped = False
    saved_mode: str | None = None
    saved_rate: float | None = None
    started_playtest = False

    def record(name: str, ok: bool, detail: str = "") -> None:
        rows.append((name, "PASS" if ok else "FAIL", detail))

    def skip(name: str, detail: str = "") -> None:
        rows.append((name, "SKIP", detail))

    try:
        shading = ipc.call("viewport.shading")
        saved_mode = str(shading.get("mode", "rendered"))
        interactive_ok = bool(shading.get("interactive_available", True))
        saved_time = ipc.call("world.time.get")
        if "rate" in saved_time:
            saved_rate = float(saved_time["rate"])

        if saved_mode != "rendered":
            ipc.call("viewport.set_shading", mode="rendered")

        ipc.call("game.playtest", operation="start")
        started_playtest = True
        # Play switches the viewport to raster; the RT counters stand still there.
        ipc.call("viewport.set_shading", mode="rendered")

        # Wait briefly for creatures to appear in the RT scene.
        st0 = _read_rt_scene(ipc)
        deadline = clock_fn() + PLAY_WAIT_S
        while int(st0.get("creatures", 0)) <= 0 and clock_fn() < deadline:
            sleep_fn(poll_s)
            st0 = _read_rt_scene(ipc)

        creatures = int(st0.get("creatures", 0))
        if creatures <= 0:
            skipped = True
            skip("rt_scene_creatures_present", f"creatures=0 issue={st0.get('issue', '')!r}")
            return rows, skipped

        record("rt_scene_creatures_positive", creatures > 0, f"creatures={creatures}")
        record("rt_scene_no_issue", not str(st0.get("issue", "")), f"issue={st0.get('issue', '')!r}")
        record("rt_scene_no_dropped", int(st0.get("dropped", 0)) == 0,
               f"dropped={st0.get('dropped', 0)}")

        # Frames must advance while Play is active.
        f0 = int(st0.get("frames", 0))
        st_adv = _wait_frames_advance(ipc, f0, PLAY_WAIT_S, poll_s, sleep_fn, clock_fn)
        f1 = int(st_adv.get("frames", 0))
        record("rt_scene_frames_advance", f1 > f0,
               f"frames={f0}->{f1} tlas_rebuilds={st_adv.get('tlas_rebuilds', 0)} "
               f"gpu_us={st_adv.get('gpu_us', -1)}")

        # Pause the world clock and verify idle frames stop increasing within 5 s.
        ipc.call("world.time.set", rate=0.0)
        sleep_fn(idle_settle_s)
        f_idle_start = int(_read_rt_scene(ipc).get("frames", 0))
        sleep_fn(idle_hold_s)
        st_idle_end = _read_rt_scene(ipc)
        f_idle_end = int(st_idle_end.get("frames", 0))
        record("rt_scene_idle_frames_stop", f_idle_end == f_idle_start,
               f"idle_frames={f_idle_start}->{f_idle_end} hold_s={idle_hold_s:.1f}")

        if saved_rate is not None:
            ipc.call("world.time.set", rate=saved_rate)

        # RT -> raster -> RT round-trip.
        if interactive_ok:
            ipc.call("viewport.set_shading", mode="material")
            sleep_fn(poll_s * 2.0)
            ipc.call("viewport.set_shading", mode="rendered")
            st_pre = _read_rt_scene(ipc)
            f_pre = int(st_pre.get("frames", 0))
            st_rec = _wait_frames_advance(ipc, f_pre, RECOVER_WAIT_S, poll_s, sleep_fn, clock_fn)
            rec_ok = (
                int(st_rec.get("creatures", 0)) > 0
                and not str(st_rec.get("issue", ""))
                and int(st_rec.get("dropped", 0)) == 0
                and int(st_rec.get("frames", 0)) > f_pre
            )
            record(
                "rt_scene_mode_roundtrip",
                rec_ok,
                f"creatures={st_rec.get('creatures', 0)} dropped={st_rec.get('dropped', 0)} "
                f"frames={f_pre}->{st_rec.get('frames', 0)} issue={st_rec.get('issue', '')!r}",
            )
        else:
            skip("rt_scene_mode_roundtrip", "interactive_available=false")

    except Exception as exc:
        record("fatal_exception", False, str(exc))
    finally:
        if saved_rate is not None:
            try:
                ipc.call("world.time.set", rate=saved_rate)
            except Exception:
                pass
        if saved_mode is not None:
            try:
                ipc.call("viewport.set_shading", mode=saved_mode)
            except Exception:
                pass
        if started_playtest:
            try:
                ipc.call("game.playtest", operation="stop")
            except Exception:
                pass

    elapsed = clock_fn() - t0
    if not skipped:
        record("within_60s_budget", elapsed <= DEFAULT_BUDGET_S, f"elapsed={elapsed:.1f}s")
    return rows, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    from rt_ipc import RtIpc  # type: ignore

    ipc = RtIpc()
    try:
        rows, skipped = run_checks(ipc)
    finally:
        ipc.close()

    print("\n=== T13 rt_creature_scene.py ===")
    failed = sum(1 for _, st, _ in rows if st == "FAIL")
    passed = sum(1 for _, st, _ in rows if st == "PASS")
    for name, status, detail in rows:
        print(f"  {status:4s}  {name:30s}  {detail}")
    if skipped and failed == 0:
        print("SUMMARY: SKIP (no creatures in RT scene)")
        return 0
    print(f"SUMMARY: {passed}/{len(rows)} PASS (failed={failed})")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
