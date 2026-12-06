"""Exercise park butterflies in an already-open, disposable Boyama Odası session."""

import argparse
from collections import Counter
import math
import statistics
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc, RtIpcError


def checked_population(park_status):
    butterflies = park_status["butterflies"]
    assert len({b["id"] for b in butterflies}) == len(butterflies), butterflies
    assert len(butterflies) <= park_status["butterfly_capacity"], butterflies
    by_color = Counter(b["color_index"] for b in butterflies)
    assert all(n <= park_status.get("butterfly_color_capacity", 2) for n in by_color.values()), (
        by_color, butterflies
    )
    return butterflies


def run(ipc, profile=False, dense=False):
    def demo(operation="status", **config):
        return ipc.call("paint.wet_demo", operation=operation, config=config)

    def park(action="status", **config):
        return demo("park_life", action=action, **config)["park_life"]

    def wait_for(condition, description):
        deadline = time.monotonic() + 35.0
        while time.monotonic() < deadline:
            state = demo()
            value = condition(state)
            if value:
                return value
            time.sleep(0.05)
        raise AssertionError(f"Timed out waiting for {description}")

    def find(state, identity):
        return next((b for b in checked_population(state["park_life"]) if b["id"] == identity), {})

    def advance(game_seconds):
        until = demo()["time_s"] + game_seconds
        wait_for(lambda state: state["time_s"] >= until, "the game clock to advance")

    def contact(position):
        park("paint_contact", position=position)

    def require_rejected(position):
        try:
            contact(position)
        except RtIpcError as exc:
            assert "position" in str(exc), exc
        else:
            raise AssertionError(f"Accepted an invalid paint-contact position {position!r}")

    before = demo()
    assert before["prepared"] and before["park_life"]["flowers_enabled"], before
    assert before["park_life"]["sample_positions"], "Open Boyama Odası with park flowers"
    demo("stop")
    try:
        # Drain droplets from prior manual or attract-mode play before resetting the park.
        advance(3.2)
        park("reset")
        assert not park()["butterflies"]
        for invalid in ([1, 2], [0, "bad", 0]):
            require_rejected(invalid)
        park("bloom_all")
        ready = wait_for(
            lambda state: state["park_life"]
            if state["park_life"]["flowers_open"] == state["park_life"]["flowers_total"]
            else None,
            "all flower patches to finish blooming",
        )
        assert not ready["butterflies"], "Blooming alone must leave butterflies hidden"
        if profile:
            positions = ready["sample_positions"] if dense else ready["sample_positions"][:6]
            measure_flock(ipc, park, contact, advance, positions, dense)
            return
        x, y, z = ready["sample_positions"][0]
        contact([x, y + 2.0, z])
        advance(0.2)
        assert not park()["butterflies"], "A contact well above the park must be ignored"

        flying = None
        for position in ready["sample_positions"]:
            contact(position)
            advance(0.19)
            active = park()["butterflies"]
            if active:
                flying = active[0]
                break
        assert flying and flying["phase"] == "flying", "The meadow ripple should start a flight"
        assert flying["flights"] == 1 and flying["origin_flower"] != flying["target_flower"]

        identity = flying["id"]
        def landing_from(state):
            butterfly = find(state, identity)
            return butterfly if butterfly.get("phase") == "landing" else None

        landing = wait_for(landing_from, "approach to the first target")
        contact(landing["target_ground_position"])

        def detour_from(state):
            butterfly = find(state, identity)
            assert butterfly and butterfly["flights"] == 1, butterfly
            return butterfly if butterfly["detours"] == 1 else None

        wait_for(detour_from, "the same butterfly to take an extra lap")

        def perch_from(state):
            butterfly = find(state, identity)
            return butterfly if butterfly.get("phase") == "perched" else None

        perched = wait_for(perch_from, "perching on another flower")
        assert perched["flights"] == 1 and perched["origin_flower"] != perched["target_flower"]
        assert perched["detours"] == 1
        assert math.dist(perched["position"], perched["target_position"]) < 0.01, perched
        advance(1.25)
        still_perched = find(demo(), identity)
        assert still_perched["phase"] == "perched" and still_perched["flights"] == 1, still_perched
        contact(perched["target_ground_position"])
        again = wait_for(
            lambda state: find(state, identity)
            if find(state, identity).get("flights", 0) == 2 else None,
            "the same butterfly to take off again",
        )
        assert again["origin_flower"] == perched["target_flower"], again
        assert again["target_flower"] != again["origin_flower"], again
        park("reset")
        assert not park()["butterflies"], "Reset must clear all flights and perches"
        print("PASS: paint ripple, extra lap, perch, same-butterfly takeoff and reset")
    finally:
        park("reset")
        if before["running"]:
            demo("start")


def measure_flock(ipc, park, contact, advance, sample_positions, dense):
    print("Presentation tier:", ipc.call("viewport.get_presentation_status")["active_tier"])
    fields = ("advance_ms_avg", "render_ms_avg", "draw_calls")

    def measure(sample_count):
        readings = []
        for _ in range(sample_count):
            butterflies = checked_population(park())
            frame = ipc.call("player.display")["frame"]
            if frame["cost_frames"] and frame["cost_age_s"] <= 1.5:
                readings.append((
                    len(butterflies),
                    sum(b["phase"] != "perched" for b in butterflies),
                    *(frame[key] for key in fields),
                ))
            time.sleep(0.25)
        assert readings, "Player didn't report a fresh frame timing window"
        return readings

    advance(1.1)
    quiet = measure(6)
    for position in sample_positions:
        contact(position)
    advance(1.65)
    for position in reversed(sample_positions):
        contact(position)
    if dense:
        advance(1.65)
        for position in sample_positions:
            contact(position)
    advance(1.1)
    active = measure(12)
    peak_active = max(row[1] for row in active)
    assert peak_active > 0, "The benchmark did not start any flights"
    peak_windows = [row for row in active if row[1] >= peak_active - 1]
    print("Peak total / in flight:", max(row[0] for row in active), "/", peak_active)
    for column, key in enumerate(fields, 2):
        quiet_value = statistics.median(row[column] for row in quiet)
        active_value = statistics.median(row[column] for row in peak_windows)
        print(f"{key}: {quiet_value:.3f} idle, {active_value:.3f} in flight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio", action="store_true", help="Connect to Studio instead of Player")
    parser.add_argument("--exercise-disposable", action="store_true",
                        help="Allow the test to reset and re-bloom the open park")
    parser.add_argument("--profile", action="store_true",
                        help="Compare the open Player's idle and flock frame costs")
    parser.add_argument("--dense", action="store_true",
                        help="Profile more beds in three paint waves")
    args = parser.parse_args()
    if not args.exercise_disposable:
        parser.error("open a disposable Boyama Odası session and pass --exercise-disposable")
    if args.studio and args.profile:
        parser.error("--profile needs Player display telemetry")
    if args.dense and not args.profile:
        parser.error("--dense requires --profile")
    ipc = RtIpc(pipe_name=PIPE_NAME if args.studio else PLAYER_PIPE_NAME)
    continuous = None
    try:
        if args.profile:
            continuous = ipc.call("player.display")["continuous"]
            ipc.call("player.set_display", continuous=True)
        run(ipc, profile=args.profile, dense=args.dense)
    finally:
        if continuous is not None:
            ipc.call("player.set_display", continuous=continuous)
        ipc.close()


if __name__ == "__main__":
    main()
