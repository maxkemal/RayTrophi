"""Verify flower closing, reopening and a paint-driven bird visit in Boyama Odasi."""

import argparse
import math
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc


GATE = "__BalloonParkPaintGate"


def _demo(ipc, operation="status", **config):
    return ipc.call("paint.wet_demo", operation=operation, config=config)


def _park(ipc, action="status", **config):
    result = _demo(ipc, "park_life", action=action, **config)
    return result["park_life"]


def _assert_status_shape(status):
    assert status["butterfly_capacity"] == 16, status
    for key in ("flowers_open", "flowers_closed", "flowers_held_by_butterflies"):
        assert isinstance(status[key], int) and status[key] >= 0, (key, status[key])
    bird = status["birds"]
    assert bird["phase"] in ("hidden", "arriving", "perched", "leaving"), bird
    assert isinstance(bird["chirps"], int) and bird["chirps"] >= 0, bird
    assert isinstance(bird["sound_configured"], bool), bird
    assert isinstance(bird["sound_error"], str), bird
    assert {s["object"] for s in bird["stops"]} == {
        GATE, "13_Park_MushroomGarden", "13_Park_Playhouse", "13_Park_Slide"
    }, bird
    for stop in bird["stops"]:
        assert math.isfinite(stop["coverage"]) and 0 <= stop["coverage"] <= 1, stop
        for key in ("measurable", "visited", "queued"):
            assert isinstance(stop[key], bool), stop
    opening_sound = status.get("opening_sound")
    assert isinstance(opening_sound, dict), opening_sound
    assert isinstance(opening_sound.get("configured"), bool), opening_sound
    assert (
        isinstance(opening_sound.get("played"), int)
        and opening_sound["played"] >= 0
    ), opening_sound
    assert isinstance(opening_sound.get("by_bed"), list), opening_sound
    assert all(
        isinstance(value, int) and value >= 0 for value in opening_sound["by_bed"]
    ), opening_sound
    assert isinstance(opening_sound.get("error"), str), opening_sound


def _wait(ipc, predicate, label, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = _demo(ipc)
        if predicate(state):
            return state["park_life"]
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for " + label)


def run(ipc):
    before = _demo(ipc)
    _assert_status_shape(before["park_life"])
    samples = before["park_life"].get("sample_positions", [])
    sample_beds = before["park_life"].get("sample_beds", [])
    if not samples or len(sample_beds) != len(samples):
        print("SKIP: opening rustle requires the Boyama Odasi park sample positions and beds")
        return
    pair = None
    for first, bed in enumerate(sample_beds):
        if not isinstance(bed, int) or bed < 0:
            continue
        second = next((index for index in range(first + 1, len(sample_beds))
                       if sample_beds[index] == bed), None)
        if second is not None:
            pair = (first, second, bed)
            break
    if pair is None:
        print("SKIP: park samples do not contain two positions for one flower bed")
        return
    first_index, second_index, target_bed = pair
    was_running = bool(before.get("running"))

    _demo(ipc, "stop")
    try:
        start = _demo(ipc)["time_s"]
        _wait(ipc, lambda s: s["time_s"] - start >= 3.2, "previous drops to clear")
        ipc.call("paint.wet_reset")
        _park(ipc, "reset")
        opening_before = _park(ipc)
        sound_before = opening_before["opening_sound"]
        assert sound_before["played"] == 0, sound_before
        assert not any(sound_before["by_bed"]), sound_before
        target_before = sound_before["by_bed"][target_bed] \
            if target_bed < len(sound_before["by_bed"]) else None
        _park(ipc, "paint_contact", position=samples[first_index])
        _park(ipc, "paint_contact", position=samples[second_index])
        _wait(ipc, lambda s: s["park_life"]["flowers_open"] > 0, "paint to open a flower patch")
        if sound_before["configured"] and target_before is not None:
            _wait(ipc, lambda s: s["park_life"]["opening_sound"]["by_bed"][target_bed]
                  >= target_before + 1, "opening rustle")
            opened = _park(ipc)
            target_opened = opened["opening_sound"]["by_bed"][target_bed]
            assert target_opened == target_before + 1, opened
        else:
            print("Opening rustle not configured; checking flower lifecycle only")

        reblob_wait_started = _demo(ipc)["time_s"]
        _wait(ipc, lambda s: s["time_s"] - reblob_wait_started >= 1.2,
              "reblob delay")
        _park(ipc, "paint_contact", position=samples[first_index])
        reblob_at = _demo(ipc)["time_s"]
        reblobbed = _wait(ipc, lambda s: s["time_s"] - reblob_at >= 0.8,
                         "reblob animation to finish")
        if sound_before["configured"] and target_before is not None:
            assert reblobbed["opening_sound"]["by_bed"][target_bed] == target_opened, reblobbed

        # The reblob can attract butterflies. Start with fresh buds for a clean dry-out check.
        _park(ipc, "reset")
        touched_at = _demo(ipc)["time_s"]
        _park(ipc, "paint_contact", position=samples[first_index])
        opened = _wait(ipc, lambda s: s["park_life"]["flowers_open"] > 0,
                       "fresh buds to open before drying")
        hold_seconds = opened["flower_open_seconds"]
        close_seconds = opened["flower_close_seconds"]
        assert (hold_seconds, close_seconds) == (6.0, 3.0), opened
        dry = _wait(ipc, lambda s: s["park_life"]["flowers_open"] < opened["flowers_open"],
                    "dry flowers to start closing")
        drying_after = _demo(ipc)["time_s"] - touched_at
        assert hold_seconds <= drying_after < hold_seconds + 1.0, (drying_after, dry)
        closed = _wait(ipc, lambda s: s["park_life"]["flowers_closed"] > 0 and
                       s["park_life"]["flowers_open"] == 0, "dry flowers to close")
        closed_after = _demo(ipc)["time_s"] - touched_at
        assert hold_seconds + close_seconds - 0.25 <= closed_after, (closed_after, closed)
        assert closed["opening_sound"]["played"] == opened["opening_sound"]["played"], closed
        _park(ipc, "paint_contact", position=samples[first_index])
        _wait(ipc, lambda s: s["park_life"]["flowers_open"] > 0, "paint to reopen closed flowers")
        if sound_before["configured"] and target_before is not None:
            reopened = _wait(
                ipc,
                lambda s: s["park_life"]["opening_sound"]["by_bed"][target_bed]
                >= target_before + 2,
                "reopening rustle",
            )
            assert reopened["opening_sound"]["by_bed"][target_bed] == target_before + 2, reopened

        def gate_from(state):
            return next(s for s in state["park_life"]["birds"]["stops"] if s["object"] == GATE)

        _wait(ipc, lambda s: gate_from(s)["measurable"], "a paintable gate")
        for _ in range(3):
            ipc.call("paint.wet_dab", position=[0.12, 1.08, -4.28], radius=2.0,
                     color=[0.9, 0.15, 0.4], amount=1.0, facing=False)
        bird = _wait(ipc, lambda s: gate_from(s)["coverage"] > 0.5 and gate_from(s)["visited"],
                     "more than 50 percent paint and a gate visit")["birds"]
        if bird["sound_configured"]:
            assert bird["chirps"] >= 1, bird
        print("PASS: flower opens, dries, reopens, and paint above 50 percent attracts a bird")
        print("Park chirp configured:", bird["sound_configured"])
    finally:
        ipc.call("paint.wet_reset")
        _park(ipc, "reset")
        if was_running:
            _demo(ipc, "start")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", action="store_true", help="connect to Studio instead of Player")
    parser.add_argument("--exercise-disposable", action="store_true",
                        help="allow stop/reset/contact operations on the open session")
    args = parser.parse_args()
    if not args.exercise_disposable:
        parser.error("open a disposable Boyama Odasi session and pass --exercise-disposable")

    ipc = RtIpc(pipe_name=PIPE_NAME if args.studio else PLAYER_PIPE_NAME)
    try:
        run(ipc)
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
