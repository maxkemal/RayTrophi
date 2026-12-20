"""Check the authored VFX actor contract without building or saving a project.

The optional live pass is deliberately destructive only to actors it creates in
the disposable RoadValley copy.  It restores the original selection and never
calls a project-save operation.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "docs" / "dev" / ".captures" / "f12-copy" / "RoadValley.rtp"
API_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Api" / "VfxActorCommands.inl"
EFFECTS_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Game" / "GameEffects.cpp"
ACTORS_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Game" / "VfxActors.inl"


def fail(message: str) -> None:
    raise AssertionError(message)


def read(path: Path) -> str:
    if not path.is_file():
        fail(f"missing VFX actor source: {path}")
    return path.read_text(encoding="utf-8")


def offline() -> None:
    api = read(API_SOURCE)
    effects = read(EFFECTS_SOURCE)
    actors = read(ACTORS_SOURCE)

    for operation in ("actor.list", "actor.create", "actor.update", "actor.select",
                      "actor.duplicate", "actor.delete"):
        if operation not in api + actors:
            fail(f"IPC operation missing from VFX actor command surface: {operation}")
    for token in ("source", "preset", "position", "rotation", "scale", "enabled"):
        if token not in actors:
            fail(f"VFX actor command does not mention config field {token!r}")
    for token in ("vfx_actor_invalid_transform", "vfx_actor_missing_preset", "jsonVector", "jsonScalar"):
        if token not in actors and token not in api:
            fail(f"VFX actor validation contract missing {token!r}")
    if "vfx_actors" not in actors or "VfxActors::save" not in effects:
        fail("GameEffects persistence hook does not contain vfx_actors")
    for token in ("design_save", "design_apply", "design_reset"):
        if token not in effects:
            fail(f"GameEffects persistence hook missing {token}")
    if not re.search(r"actor\.list|actor\.create", api):
        fail("VFX actor operations are not registered in the command source")
    print("PASS VFX actor source contract")


def result_state(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        fail(f"VFX actor command returned non-object: {result!r}")
    state = result.get("vfx_actors", result)
    if not isinstance(state, dict):
        fail(f"VFX actor command returned malformed state: {result!r}")
    required = {"actors", "selected", "favorites"}
    if set(state) != required:
        fail(f"VFX actor result shape changed: {sorted(state)}")
    if not isinstance(state["actors"], dict) or not isinstance(state["selected"], str):
        fail("VFX actor state has invalid actors or selected field")
    if not isinstance(state["favorites"], list) or any(
            not isinstance(item, str) for item in state["favorites"]):
        fail("VFX actor favorites must be a string array")
    return state


def live() -> None:
    if not PROJECT.is_file():
        fail(f"live test project is missing: {PROJECT}")
    import sys
    import math
    import time
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rt_ipc import RtIpc, RtIpcError  # type: ignore

    ipc = RtIpc()
    owned: set[str] = set()

    def call(operation: str, **config: Any) -> dict[str, Any]:
        return result_state(ipc.call("game.effects", operation=operation, config=config))

    def rejected(operation: str, **config: Any) -> None:
        try:
            call(operation, **config)
        except RtIpcError:
            return
        fail(f"invalid VFX actor operation unexpectedly succeeded: {operation}")

    try:
        project = ipc.call("project.path")
        actual = Path(project["path"] if isinstance(project, dict) else project).resolve()
        if actual != PROJECT.resolve():
            fail(f"refusing live actor test on unexpected project: {actual}")

        playtest = ipc.call("game.playtest", operation="status", config={})
        if isinstance(playtest, dict):
            state = playtest.get("state", playtest)
            if playtest.get("active") is True or str(state) in {"playing", "paused", "running"}:
                fail("stop Playtest before the VFX actor live test")

        baseline = call("actor.list")
        baseline_ids = set(baseline["actors"])
        baseline_selected = baseline["selected"]
        if baseline_selected and baseline_selected not in baseline_ids:
            fail("actor.list selected an actor not present in actors")

        created = call("actor.create", source="builtin", preset="aurora_portal",
                       position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0], scale=1.0)
        actor_id = created["selected"]
        if not actor_id or actor_id in baseline_ids or actor_id not in created["actors"]:
            fail("actor.create did not select a new actor")
        owned.add(actor_id)
        if created["actors"][actor_id].get("preset") != "aurora_portal":
            fail("created actor does not retain its preset")

        rejected("actor.update", id=actor_id, scale=0.0)
        rejected("actor.create", source="builtin", preset="__unknown_vfx_preset__",
                 position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0], scale=1.0)
        if call("actor.list") != created:
            fail("failed edit changed the actor document")

        def samples():
            rows = ipc.call("game.effects", operation="actor.samples", config={})["samples"]
            return [row for row in rows if row["id"] == actor_id]

        call("actor.update", id=actor_id, rotation=[0., 0., 90.], position=[1., 2., 3.],
             preset="frost_gate", scale=1.25)
        deadline = time.monotonic() + 2.0
        rows = samples()
        while len(rows) < 2 and time.monotonic() < deadline:
            time.sleep(.05)
            rows = samples()
        if len(rows) != 2:
            fail("Frost Gate did not expose both active layers")
        for row in rows:
            if row["layer"] == 0 and row["rotation"] != [0., 0., 90.]:
                fail("actor orientation missing from the render sample")
            if row["layer"] == 1 and math.dist(row["position"], [1.8125, 2., 3.]) > 1e-4:
                fail("local layer offset was not rotated and scaled")
        call("actor.update", id=actor_id, preset="aurora_portal")
        layer, = samples()
        if layer["position"] != [1., 2., 3.] or layer["radius"] <= 0:
            fail("actor transform missing from the render sample")
        updated = call("actor.update", id=actor_id, position=[1.0, 2.0, 3.0],
                       rotation=[0.1, 0.2, 0.3], scale=1.25, enabled=False)
        if samples():
            fail("disabled actor still appears in render samples")
        actor = updated["actors"][actor_id]
        if actor.get("position") != [1.0, 2.0, 3.0] or actor.get("enabled") is not False:
            fail("actor.update did not publish the requested values")

        deselected = call("actor.select", id="")
        if deselected["selected"] != "":
            fail("actor.select with an empty id did not deselect")
        duplicated = call("actor.duplicate", id=actor_id)
        duplicate_id = duplicated["selected"]
        if not duplicate_id or duplicate_id == actor_id or duplicate_id in baseline_ids:
            fail("actor.duplicate did not select a distinct actor")
        owned.add(duplicate_id)
        if duplicated["actors"][duplicate_id] != duplicated["actors"][actor_id]:
            fail("actor.duplicate did not copy the actor object")

        removed = call("actor.delete", id=actor_id)
        if actor_id in removed["actors"]:
            fail("actor.delete left the owned actor in the collection")
        owned.remove(actor_id)
        print("PASS VFX actor IPC create/update/select/duplicate/delete")
    finally:
        try:
            if "baseline" in locals() and owned:
                current = call("actor.list")
                for actor_id in owned:
                    if actor_id in current["actors"]:
                        call("actor.delete", id=actor_id)
                restored = call("actor.select", id=baseline_selected)
                if restored != baseline:
                    fail("actor cleanup did not restore baseline")
        finally:
            ipc.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    offline()
    if args.live:
        live()


if __name__ == "__main__":
    main()
