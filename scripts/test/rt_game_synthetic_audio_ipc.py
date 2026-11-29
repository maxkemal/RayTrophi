"""Check prepared Minik Dünya cues and their shared event flow in an open host."""

import argparse

from rt_game_authored_session_ipc import wait_for
from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true", required=True)
    parser.add_argument("--player", action="store_true")
    args = parser.parse_args()
    ipc = RtIpc(PLAYER_PIPE_NAME) if args.player else RtIpc()
    started = False

    def game(operation, **config):
        return ipc.call("game.session", operation=operation, config=config)

    def runtime():
        return game("audio_cues.status")["runtime"]

    try:
        status = game("audio_cues.status")
        prepared = status["runtime"]
        assert prepared["ready"] and prepared["bytes"] > 0, status
        variants = {cue["id"]: cue["variants"] for cue in prepared["cues"]}
        assert variants == {"minik.pop": 4, "minik.latch": 4, "minik.chime": 4}, variants
        first = game("audio_cues.preview", id="minik.chime")
        second = game("audio_cues.preview", id="minik.chime")
        assert first["played"] and second["played"] and first["variant"] != second["variant"]

        if not args.player and not ipc.call("game.playtest", operation="status")["active"]:
            legacy_demo = ipc.call("paint.wet_demo")
            assert legacy_demo["config"]["pop_sound"] == "audio_source_2", legacy_demo
            old_count = legacy_demo["pop_sounds_played"]
            ipc.call("paint.wet_demo", operation="pop", config={"balloon": 0})
            assert ipc.call("paint.wet_demo")["pop_sounds_played"] == old_count + 1
            started = ipc.call("game.playtest", operation="start")["active"]
            assert started

        def ready_door():
            target = game("interaction.status")["selection"]
            return target and target["type"] == "door"

        wait_for("the closed door in view", ready_door)
        before = runtime()
        legacy = ipc.call("paint.wet_demo")["pop_sounds_played"]
        assert game("interaction.use")["queued"]
        wait_for("the door sound and its balloon sound",
                 lambda: runtime()["played"] >= before["played"] + 2)
        after = runtime()
        assert after["played"] == before["played"] + 2, after
        assert after["dropped"] == before["dropped"], after
        assert ipc.call("paint.wet_demo")["pop_sounds_played"] == legacy

        before = runtime()
        ipc.call("game.post_event", event={"type": "zone.enter", "target": "Door approach",
                                         "position": [-.5, 6.9, 0]})
        wait_for("the zone cue and its balloon cue",
                 lambda: runtime()["played"] >= before["played"] + 2)
        after = runtime()
        assert after["played"] == before["played"] + 2 and after["dropped"] == before["dropped"]
        print(f"PASS prepared {prepared['bytes']} bytes; distinct variants; door, zone and pop cues.")
    finally:
        try:
            if started:
                ipc.call("game.playtest", operation="stop")
        finally:
            ipc.close()


if __name__ == "__main__":
    main()
