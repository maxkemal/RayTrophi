#!/usr/bin/env python3
"""Offline unit test for T13 rt_creature_scene.py using a fake IPC endpoint."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rt_creature_scene as t13  # type: ignore


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, dt: float) -> None:
        self.t += dt


class FakeIpc:
    def __init__(
        self,
        *,
        creatures: int = 12,
        issue: str = "",
        dropped: int = 0,
        idle_advances: bool = False,
        recover_fails: bool = False,
        start_mode: str = "material",
    ) -> None:
        self.mode = start_mode
        self.rate = 1.0
        self.playing = False
        self.creatures = creatures
        self.issue = issue
        self.dropped = dropped
        self.idle_advances = idle_advances
        self.recover_fails = recover_fails
        self.visited_modes: list[str] = []
        self.frames = 10
        self.saw_material = False

    def call(self, method: str, **kwargs):
        if method == "viewport.shading":
            return {"mode": self.mode, "interactive_available": True}
        if method == "viewport.set_shading":
            self.mode = kwargs["mode"]
            self.visited_modes.append(self.mode)
            if self.mode == "material":
                self.saw_material = True
            return {"mode": self.mode}
        if method == "world.time.get":
            return {"rate": self.rate}
        if method == "world.time.set":
            self.rate = float(kwargs["rate"])
            return {"rate": self.rate}
        if method == "game.playtest":
            op = kwargs.get("operation")
            if op == "start":
                self.playing = True
            elif op == "stop":
                self.playing = False
            return {"active": self.playing}
        if method == "fauna.status":
            if self.mode == "rendered" and self.playing:
                if self.rate > 0.0 or self.idle_advances:
                    if not (self.saw_material and self.recover_fails):
                        self.frames += 1
            return {
                "rt_scene": {
                    "creatures": self.creatures if self.mode == "rendered" else 0,
                    "triangles": self.creatures * 48,
                    "dropped": self.dropped,
                    "frames": self.frames,
                    "tlas_rebuilds": 2,
                    "gpu_us": 180.0,
                    "issue": self.issue,
                }
            }
        raise AssertionError(f"unexpected IPC call: {method} {kwargs}")


def status_map(rows):
    return {name: st for name, st, _ in rows}


def main() -> int:
    # 1. Happy path + settings restored.
    clk = FakeClock()
    ipc = FakeIpc(start_mode="material")
    rows, skipped = t13.run_checks(ipc, poll_s=0.25, idle_settle_s=0.5, idle_hold_s=5.0,
                                   sleep_fn=clk.sleep, clock_fn=clk.now)
    sm = status_map(rows)
    assert not skipped
    assert all(st == "PASS" for st in sm.values()), rows
    assert ipc.mode == "material", f"mode not restored: {ipc.mode}"
    assert ipc.rate == 1.0, f"rate not restored: {ipc.rate}"
    assert not ipc.playing, "playtest not stopped"
    assert "material" in ipc.visited_modes and "rendered" in ipc.visited_modes

    # 2. No creatures -> SKIP, never PASS.
    clk = FakeClock()
    ipc = FakeIpc(creatures=0)
    rows, skipped = t13.run_checks(ipc, sleep_fn=clk.sleep, clock_fn=clk.now)
    assert skipped and any(st == "SKIP" for _, st, _ in rows), rows
    assert not any(st == "PASS" for _, st, _ in rows), rows

    # 3. Idle frames continuing to rise -> FAIL.
    clk = FakeClock()
    ipc = FakeIpc(idle_advances=True)
    rows, _ = t13.run_checks(ipc, sleep_fn=clk.sleep, clock_fn=clk.now)
    assert status_map(rows)["rt_scene_idle_frames_stop"] == "FAIL", rows

    # 4. Non-empty issue or dropped > 0 -> FAIL.
    clk = FakeClock()
    ipc = FakeIpc(issue="tlas_overflow", dropped=3)
    rows, _ = t13.run_checks(ipc, sleep_fn=clk.sleep, clock_fn=clk.now)
    sm = status_map(rows)
    assert sm["rt_scene_no_issue"] == "FAIL" and sm["rt_scene_no_dropped"] == "FAIL", rows

    # 5. Recovery after RT -> raster -> RT fails -> FAIL.
    clk = FakeClock()
    ipc = FakeIpc(recover_fails=True)
    rows, _ = t13.run_checks(ipc, sleep_fn=clk.sleep, clock_fn=clk.now)
    assert status_map(rows)["rt_scene_mode_roundtrip"] == "FAIL", rows

    print("PASS T13 test_rt_creature_scene.py (5 scenarios)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
