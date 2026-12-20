"""External IPC acceptance for per-actor VFX playback and local styling.

Run this from a separate terminal while Studio has the disposable
``docs/dev/.captures/f12-copy/RoadValley.rtp`` project open.  The test never
saves the project and removes only the two actors it creates.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "docs" / "dev" / ".captures" / "f12-copy" / "RoadValley.rtp"
API_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Api" / "VfxActorCommands.inl"
ACTORS_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Game" / "VfxActors.inl"
PLAYBACK_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Game" / "VfxActorPlayback.inl"
LIBRARY_SOURCE = ROOT / "RayTrophiStudio" / "source" / "src" / "Game" / "VfxLibrary.inl"


def fail(message: str) -> None:
    raise AssertionError(message)


def offline() -> None:
    text = (API_SOURCE.read_text(encoding="utf-8") +
            ACTORS_SOURCE.read_text(encoding="utf-8") +
            PLAYBACK_SOURCE.read_text(encoding="utf-8") +
            LIBRARY_SOURCE.read_text(encoding="utf-8"))
    for operation in ("actor.play", "actor.pause", "actor.stop", "actor.playback",
                      "actor.seek", "actor.step"):
        if operation not in text:
            fail(f"VFX actor playback operation missing: {operation}")
    for field in ("speed", "brightness", "tint", "loop", "time_s", "duration_s",
                  "frames"):
        if field not in text:
            fail(f"VFX actor playback field missing: {field}")
    if "aurora_portal" not in text:
        fail("playback test preset id is not present in the VFX catalog")
    print("PASS VFX actor playback source contract")


def state(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        fail(f"expected VFX actor document, got {result!r}")
    value = result.get("vfx_actors", result)
    if not isinstance(value, dict) or not isinstance(value.get("actors"), dict):
        fail(f"malformed VFX actor document: {result!r}")
    return value


def playback(result: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(result, dict) or not isinstance(result.get("playback"), dict):
        fail(f"actor.playback did not return keyed playback: {result!r}")
    rows = result["playback"]
    for actor_id, row in rows.items():
        if not isinstance(actor_id, str) or not isinstance(row, dict):
            fail(f"malformed playback row: {result!r}")
        if row.get("state") not in {"playing", "paused", "stopped"}:
            fail(f"invalid playback state: {row!r}")
        for key in ("time_s", "duration_s"):
            if not isinstance(row.get(key), (int, float)) or row[key] < 0:
                fail(f"invalid playback {key}: {row!r}")
    return rows


def live() -> None:
    if not PROJECT.is_file():
        fail(f"live test project is missing: {PROJECT}")
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from rt_ipc import RtIpc, RtIpcError  # type: ignore

    ipc = RtIpc()
    owned: set[str] = set()
    baseline_selected = ""
    project_verified = False

    def call(operation: str, **config: Any) -> Any:
        return ipc.call("game.effects", operation=operation, config=config)

    def document() -> dict[str, Any]:
        return state(call("actor.list"))

    def reject(operation: str, **config: Any) -> None:
        try:
            call(operation, **config)
        except RtIpcError:
            return
        fail(f"invalid request unexpectedly succeeded: {operation} {config}")

    try:
        project = ipc.call("project.path")
        actual = Path(project["path"] if isinstance(project, dict) else project).resolve()
        if actual != PROJECT.resolve():
            fail(f"refusing live actor test on unexpected project: {actual}")
        project_verified = True

        catalog = call("library")
        items = catalog.get("items", []) if isinstance(catalog, dict) else []
        if not any(item.get("id") == "aurora_portal" for item in items):
            fail("required VFX preset aurora_portal is not in the library")

        def previews():
            return [r for r in call("status")["vfx"]["active"] if r["preview"]]

        if previews():
            fail("stop the existing preview before running the disposable actor test")
        baseline = document()
        baseline_ids = set(baseline["actors"])
        baseline_selected = baseline.get("selected", "")

        def create(position: list[float]) -> str:
            result = state(call("actor.create", source="builtin", preset="aurora_portal",
                                position=position, rotation=[0., 0., 0.], scale=1.0,
                                speed=1.0, brightness=1.0, tint=[1., 1., 1.], loop=False))
            actor_id = result.get("selected", "")
            if not actor_id or actor_id in baseline_ids or actor_id not in result["actors"]:
                fail("actor.create did not create a distinct actor")
            owned.add(actor_id)
            return actor_id

        first = create([0., 0., 0.])
        second = create([2., 0., 0.])
        # New actors autoplay. Establish a deterministic baseline for both.
        playback(call("actor.stop", id=first))
        playback(call("actor.stop", id=second))
        rows = playback(call("actor.playback"))
        if first not in rows or second not in rows:
            fail("actor.playback omitted a created actor")
        if any(rows[actor_id]["state"] != "stopped" for actor_id in (first, second)):
            fail("actor.stop did not stop both actors")

        # Scrubbing is per actor, always pauses, and returns the same keyed
        # playback document as play/pause/stop.  The other actor and selection
        # must remain untouched.
        duration = rows[first]["duration_s"]
        if not math.isfinite(duration) or duration <= 0:
            fail(f"invalid VFX actor duration: {rows[first]!r}")
        midpoint = duration * .5
        seeked = playback(call("actor.seek", id=first, time_s=midpoint))
        if seeked[first]["state"] != "paused":
            fail("actor.seek did not pause the selected actor")
        if abs(seeked[first]["time_s"] - midpoint) > .01:
            fail(f"actor.seek did not reach the requested time: {seeked[first]!r}")
        if seeked[second]["state"] != "stopped" or seeked[second]["time_s"] != 0:
            fail("actor.seek affected the independent peer")
        if document()["selected"] != second:
            fail("actor.seek changed the current selection")

        # A library preview and a placed actor must never seek or stop each other.
        action = call("library", id="aurora_portal")["preset"]["actions"][0]
        call("preview", action=action, time_s=1.5, origin=[0, 0, 0])
        try:
            frozen = previews()
            if not frozen or playback(call("actor.playback"))[first] != seeked[first]:
                fail("starting a preview disturbed the paused actor")
            call("actor.step", id=first, frames=1)
            call("actor.stop", id=first)
            if previews() != frozen:
                fail("actor transport affected the frozen library preview")
            call("actor.seek", id=first, time_s=midpoint)
        finally:
            call("stop_preview")
        if previews() or playback(call("actor.playback"))[first] != seeked[first]:
            fail("stopping the preview disturbed the actor clock")

        # The inclusive endpoint must keep the final drawable instant instead
        # of wrapping or dropping the actor at exactly duration_s.
        endpoint = playback(call("actor.seek", id=first, time_s=duration))[first]
        if endpoint["state"] != "paused" or not math.isfinite(endpoint["time_s"]):
            fail(f"endpoint seek did not return a paused finite row: {endpoint!r}")
        if endpoint["time_s"] < max(0., duration - 1. / 60.) - .01 or \
                endpoint["time_s"] > duration + .01:
            fail(f"endpoint seek lost the last drawable instant: {endpoint!r}")
        endpoint_samples = [row for row in call("actor.samples")["samples"]
                            if row["id"] == first]
        if not endpoint_samples:
            fail("endpoint seek produced no drawable actor sample")
        playback(call("actor.stop", id=first))

        # Frame stepping is exactly one 60 Hz frame, clamps at both ends, and
        # pauses even when the actor was playing before the request.
        playback(call("actor.seek", id=first, time_s=0.))
        stepped = playback(call("actor.step", id=first, frames=1))[first]
        if stepped["state"] != "paused" or abs(stepped["time_s"] - 1. / 60.) > 1e-7:
            fail(f"positive actor.step did not pause at one frame: {stepped!r}")
        rewound = playback(call("actor.step", id=first, frames=-1))[first]
        if rewound["state"] != "paused" or rewound["time_s"] > .01:
            fail(f"negative actor.step did not clamp at zero: {rewound!r}")
        endpoint = playback(call("actor.seek", id=first, time_s=duration))[first]
        stepped_endpoint = playback(call("actor.step", id=first, frames=1))[first]
        if stepped_endpoint["state"] != "paused" or \
                stepped_endpoint["time_s"] > duration + .01:
            fail(f"actor.step crossed the duration boundary: {stepped_endpoint!r}")
        playback(call("actor.stop", id=first))

        # Use valid JSON so this exercises the actor validator, not the IPC parser.
        before_invalid_playback = playback(call("actor.playback"))
        before_invalid_selection = document()["selected"]
        for value in (None, True, -0.001, duration + .001, "0.5"):
            reject("actor.seek", id=first, time_s=value)
        for frames in (0, 2, -2, 1.5, "1"):
            reject("actor.step", id=first, frames=frames)
        if playback(call("actor.playback")) != before_invalid_playback:
            fail("rejected seek/step changed playback state")
        if document()["selected"] != before_invalid_selection:
            fail("rejected seek/step changed selection")

        updated = state(call("actor.update", id=first, speed=2.5, brightness=3.0,
                             tint=[.2, .4, .8], loop=True))
        actor = updated["actors"][first]
        if actor.get("speed") != 2.5 or actor.get("brightness") != 3.0 or \
                actor.get("tint") != [.2, .4, .8] or actor.get("loop") is not True:
            fail("actor.update did not retain local playback styling")
        # Looping does not make explicit paused scrubbing wrap around: both
        # loop boundaries remain inclusive and are clamped by step.
        playback(call("actor.seek", id=first, time_s=0.))
        loop_start = playback(call("actor.step", id=first, frames=-1))[first]
        if loop_start["state"] != "paused" or loop_start["time_s"] > .01:
            fail(f"looping actor.step underflow wrapped: {loop_start!r}")
        playback(call("actor.seek", id=first, time_s=duration))
        loop_end = playback(call("actor.step", id=first, frames=1))[first]
        if loop_end["state"] != "paused" or loop_end["time_s"] > duration + .01:
            fail(f"looping actor.step overflow wrapped: {loop_end!r}")
        if abs(loop_end["time_s"] - endpoint["time_s"]) > 1e-6:
            fail("looping frame step did not hold the last visible instant")
        playback(call("actor.stop", id=first))
        before_invalid = document()
        for field, value in (("speed", .009), ("speed", 8.001), ("brightness", -.01),
                             ("brightness", 8.001), ("loop", 1), ("speed", "2"), ("tint", [-.01, .5, .5]),
                             ("tint", [0., 1.01, 0.])):
            reject("actor.update", id=first, **{field: value})
        if document() != before_invalid:
            fail("rejected styling update changed the actor document")

        playing = playback(call("actor.play", id=first))
        if playing[first]["state"] != "playing" or playing[second]["state"] != "stopped":
            fail("actor.play affected another actor")
        time.sleep(.12)
        advanced = playback(call("actor.playback"))
        if advanced[first]["time_s"] <= playing[first]["time_s"]:
            fail("playing actor time did not advance")
        paused = playback(call("actor.pause", id=first))
        paused_time = paused[first]["time_s"]
        time.sleep(.12)
        if abs(playback(call("actor.playback"))[first]["time_s"] - paused_time) > .02:
            fail("paused actor time changed")
        call("actor.update", id=first, speed=4.0)
        if playback(call("actor.playback"))[first]["time_s"] != paused_time:
            fail("changing speed while paused jumped actor time")
        if document()["selected"] != second:
            fail("editing or playing a different actor changed selection")
        paused_rows = [r for r in call("actor.samples")["samples"] if r["id"] == first]
        if not paused_rows or "draw_color" not in paused_rows[0]:
            fail("missing paused portal color")
        call("actor.update", id=first, brightness=1., tint=[1., 1., 1.])
        neutral = [r for r in call("actor.samples")["samples"] if r["id"] == first][0]
        if abs(neutral["emission"] * 3 - paused_rows[0]["emission"]) > 1e-5:
            fail("portal brightness did not multiply the curve")
        for a, b, factor in zip(neutral["draw_color"], paused_rows[0]["draw_color"], [.2, .4, .8]):
            if abs(a * factor - b) > 1e-5:
                fail("portal tint did not multiply the color curve")
        playback(call("actor.play", id=first))
        time.sleep(.08)
        if playback(call("actor.playback"))[first]["time_s"] <= paused_time:
            fail("resumed actor did not continue after a paused speed change")
        stopped = playback(call("actor.stop", id=first))
        if stopped[first]["state"] != "stopped" or stopped[first]["time_s"] != 0:
            fail("actor.stop did not reset playback")

        if any(row["id"] in owned for row in call("actor.samples")["samples"]):
            fail("stopped actors still produced draw samples")

        # A delayed layer uses local age, while transport always uses actor seconds.
        call("actor.update", id=first, preset="solar_rift", speed=2., loop=True)
        playback(call("actor.seek", id=first, time_s=2.4))
        early = [r for r in call("actor.samples")["samples"] if r["id"] == first]
        if [r["layer"] for r in early] != [0]:
            fail("delayed layer appeared before its start")
        playback(call("actor.seek", id=first, time_s=2.7))
        late = [r for r in call("actor.samples")["samples"] if r["id"] == first]
        if len(late) != 2 or abs(late[1]["age_s"] - .25) > 1e-5:
            fail("delayed layer did not follow the actor playhead")

        # Both actors share one timestamp per snapshot, independent of IPC latency.
        for actor_id in (first, second):
            call("actor.seek", id=actor_id, time_s=0.)
            call("actor.play", id=actor_id)
        start = playback(call("actor.playback"))
        time.sleep(.12)
        end = playback(call("actor.playback"))
        fast = end[first]["time_s"] - start[first]["time_s"]
        slow = end[second]["time_s"] - start[second]["time_s"]
        if slow <= 0 or abs(fast - 2 * slow) > .001:
            fail("independent actor speeds did not advance in a 2:1 ratio")
        if playback(call("actor.step", id=first, frames=1))[first]["state"] != "paused":
            fail("stepping a running actor did not pause it")
        if playback(call("actor.playback"))[second]["state"] != "playing":
            fail("stepping paused the other actor")
        for actor_id in (first, second):
            call("actor.stop", id=actor_id)

        # A styling edit is one production history step and survives undo/redo.
        call("actor.update", id=second, speed=4.0)
        if document()["actors"][second].get("speed") != 4.0:
            fail("second actor speed update was not applied")
        # Playback positioning is transient and must not consume this edit's
        # history slot.
        playback(call("actor.seek", id=first, time_s=duration * .25))
        playback(call("actor.step", id=first, frames=1))
        ipc.call("undo")
        if document()["actors"][second].get("speed") == 4.0:
            fail("undo did not restore the second actor")
        ipc.call("redo")
        if document()["actors"][second].get("speed") != 4.0:
            fail("redo did not restore the second actor")

        # Non-looping playback must settle at stopped rather than wrapping.
        call("actor.update", id=second, loop=False, speed=8.0)
        playback(call("actor.stop", id=second))
        started = playback(call("actor.play", id=second))[second]
        deadline = time.monotonic() + max(2.0, started["duration_s"] / 8.0 + .5)
        while time.monotonic() < deadline:
            row = playback(call("actor.playback"))[second]
            if row["state"] == "stopped":
                if row["time_s"] != 0:
                    fail("non-looping actor stopped without resetting time")
                break
            time.sleep(.03)
        else:
            fail("non-looping actor did not stop at the end of its duration")
        print("PASS VFX seek, step, preview isolation, delayed layer, playback, styling, undo/redo")
    finally:
        try:
            if project_verified and owned:
                for actor_id in list(owned):
                    try:
                        if actor_id in document()["actors"]:
                            call("actor.delete", id=actor_id)
                    except RtIpcError:
                        pass
                if baseline_selected is not None:
                    call("actor.select", id=baseline_selected)
        finally:
            ipc.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="drive the open disposable project")
    args = parser.parse_args()
    offline()
    if args.live:
        live()


if __name__ == "__main__":
    main()
