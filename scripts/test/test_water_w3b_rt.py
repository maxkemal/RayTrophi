"""Opt-in W3b-R smoke test for river RT lifetime and status counters.

Run from a separate terminal while RayTrophi Studio is open with the target
project in a continuously rendering hardware RT viewport with a free water slot::

    python scripts/test/test_water_w3b_rt.py

The test owns one uniquely named river, edits that river twenty times, and
removes it in ``finally``.  Existing water bodies are left untouched.  It
expects ``water.rt_status`` to expose ``river_count`` and the cumulative
``river_blas_builds`` counter alongside the existing RT ``body_count``.
"""

from __future__ import annotations

import sys
import time

from rt_ipc import RtIpc


def fail(message: str) -> None:
    print("FAIL", message)
    raise SystemExit(1)


def status(ipc: RtIpc) -> dict:
    value = ipc.call("water.rt_status")
    if not isinstance(value, dict):
        fail(f"water.rt_status returned {value!r}")
    for field in ("body_count", "river_count", "river_blas_builds"):
        if field not in value:
            fail(f"water.rt_status missing {field}: {value}")
    return value


def wait_for_frame(ipc: RtIpc, ids: set[int], builds: int) -> dict:
    # The render thread commits the new TLAS after water.update returns.
    deadline = time.monotonic() + 30.0
    while True:
        current = status(ipc)
        observed = int(current["river_blas_builds"])
        if observed > builds:
            fail(f"unrelated BLAS rebuilt, expected {builds}, got {current}")
        if observed == builds and set(map(int, current["bodies"])) == ids:
            return current
        if time.monotonic() >= deadline:
            fail(f"RT did not publish {ids} at build {builds}: {current}")
        time.sleep(0.1)


def river_points(edit: int = 0) -> list[dict]:
    # Keep the river small and deterministic; each update changes its authored
    # width, which is enough to invalidate only this river's RT mesh.
    width = 5.0 + 0.05 * edit
    return [
        {"position": [0.0, 2.0, 0.0], "width": width, "depth": 1.0,
         "flow_speed": 1.5},
        {"position": [15.0, 1.8, 1.0], "width": width, "depth": 1.0,
         "flow_speed": 1.5},
        {"position": [30.0, 1.6, 0.0], "width": width, "depth": 1.0,
         "flow_speed": 1.5},
    ]


def main() -> None:
    ipc = RtIpc()
    suffix = str(time.monotonic_ns())
    name = f"__w3b_rt_river_{suffix}"
    before = status(ipc)
    initial = set(map(int, before["bodies"]))
    if len(initial) >= 4 or before.get("skipped_bodies"):
        fail("test needs a free RT water slot and no skipped bodies")
    created_id = None
    try:
        created = ipc.call(
            "water.create", name=name, kind="river", preset="river",
            river_points=river_points())
        created_id = int(created["body"]["id"])

        expected = initial | {created_id}
        after_create = wait_for_frame(ipc, expected, int(before["river_blas_builds"]) + 1)
        if after_create["body_count"] != before["body_count"] + 1:
            fail(f"body_count changed unexpectedly: {before} -> {after_create}")
        if after_create["river_count"] != before["river_count"] + 1:
            fail(f"river_count changed unexpectedly: {before} -> {after_create}")
        last_builds = int(after_create["river_blas_builds"])

        for edit in range(1, 21):
            ipc.call("water.update", id=created_id, river_points=river_points(edit))
            current = wait_for_frame(ipc, expected, last_builds + 1)
            builds = int(current["river_blas_builds"])
            if builds < last_builds:
                fail(f"river_blas_builds decreased on edit {edit}: {last_builds} -> {builds}")
            if current["body_count"] != after_create["body_count"]:
                fail(f"unrelated body count changed on edit {edit}: {current}")
            if current["river_count"] != after_create["river_count"]:
                fail(f"unrelated river count changed on edit {edit}: {current}")
            last_builds = builds

        ipc.call("water.remove", id=created_id)
        created_id = None
        after_remove = wait_for_frame(ipc, initial, last_builds)
        if after_remove["body_count"] != before["body_count"]:
            fail(f"body_count did not return after removal: {before} -> {after_remove}")
        if after_remove["river_count"] != before["river_count"]:
            fail(f"river_count did not return after removal: {before} -> {after_remove}")
        if int(after_remove["river_blas_builds"]) < int(before["river_blas_builds"]):
            fail(f"river_blas_builds was not cumulative: {before} -> {after_remove}")
        print("PASS W3b-R: 20 river edits, RT counters monotonic, river removed cleanly")
    finally:
        if created_id is not None:
            # Best-effort cleanup must not mask the original assertion or IPC error.
            try:
                ipc.call("water.remove", id=created_id)
            except Exception as exc:  # pragma: no cover - exercised only on failure
                print(f"cleanup warning: could not remove {name}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
