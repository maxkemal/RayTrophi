"""Check authored player-zone events while manually moving an in-game character."""

import argparse
import json
import math
from pathlib import Path
import time

from rt_game_authored_session_ipc import wait_for
from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def counts(session):
    events = session["events"]
    return events.get("zone.enter", 0), events.get("zone.exit", 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true", help="Use an open Player instead of Studio.")
    parser.add_argument("--exercise-disposable", action="store_true", required=True)
    parser.add_argument("--zone", required=True, help="Name of the RTP's only player-source zone.")
    parser.add_argument("--timeout", type=float, default=60, help="Seconds per manual crossing.")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")

    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    started_here = False
    try:
        def game(operation="status"):
            return ipc.call("game.session", operation=operation)

        def playing():
            current = game()
            assert current["person_count"] == 0, "Clear tracked persons before checking player zones"
            return current if current["configured"] and current["state"] == "playing" else None

        path = Path(ipc.call("project.path"))
        saved = json.loads(path.read_text(encoding="utf-8-sig"))["game_design"]["game_session"]
        saved_zones = saved["zones"]
        player_zones = [zone for zone in saved_zones if zone.get("source") == "player"]
        assert len(player_zones) == 1 and player_zones[0]["name"] == args.zone, player_zones
        authored = wait_for("authored game session", lambda: game("authored.status")["config"])
        assert authored["zones"] == saved_zones, authored

        if not args.player and not ipc.call("game.playtest", operation="status")["active"]:
            playtest = ipc.call("game.playtest", operation="start")
            started_here = playtest["active"]
            assert started_here and playtest["third_person_ready"], playtest

        baseline = wait_for("running authored game session", playing)
        assert baseline["config"]["zones"] == saved_zones, baseline
        enter_before, exit_before = counts(baseline)

        def check_crossing(expected_enter, expected_exit):
            state = playing()
            assert state, "The game session stopped during the zone check"
            enter, exit_ = counts(state)
            expected = expected_enter, expected_exit
            assert enter <= expected_enter and exit_ <= expected_exit, (counts(state), expected)
            return state if counts(state) == expected else None

        zone = player_zones[0]
        print(f"From outside {args.zone!r}, walk into it and stop. Bounds {zone['min']} to {zone['max']}.",
              flush=True)
        wait_for("one player zone.enter", lambda: check_crossing(enter_before + 1, exit_before),
                 timeout=args.timeout)

        print(f"Walk back out of {args.zone!r} and stop.", flush=True)
        wait_for("one player zone.exit", lambda: check_crossing(enter_before + 1, exit_before + 1),
                 timeout=args.timeout)
        time.sleep(0.25)
        assert check_crossing(enter_before + 1, exit_before + 1)
        print(f"PASS {path.name}: {args.zone} emitted one enter and one exit with no tracked persons.")
    finally:
        try:
            if started_here:
                ipc.call("game.playtest", operation="stop")
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
