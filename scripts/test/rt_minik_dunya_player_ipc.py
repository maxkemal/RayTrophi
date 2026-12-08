"""Acceptance probe for Minik Dünya in an already running Windows Player."""

import argparse
import json
from pathlib import Path
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def until(predicate, timeout=6.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(0.1)
    raise AssertionError("Player acceptance condition timed out")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open", type=Path)
    parser.add_argument("--scene-only", action="store_true",
                        help="Validate the authored scene on the previous binary.")
    parser.add_argument("--authored-controller", action="store_true",
                        help="Check that the RTP player profile is loaded without a sidecar.")
    args = parser.parse_args()
    player = RtIpc(PLAYER_PIPE_NAME)
    reset = False
    try:
        if args.open:
            assert player.call("project.open", path=str(args.open.resolve()))
        path = Path(player.call("project.path"))
        assert path.name == "Minik_Dunya.rtp"
        if args.authored_controller:
            assert not path.with_suffix(".rtp.controller.json").exists(), path
            expected = json.loads(path.read_text(encoding="utf-8-sig"))[
                "game_design"]["character_controller"]
            profile = player.call("game.session", operation="controller.status")
            assert profile["character_controller"] == expected, profile
        state = until(lambda: (
            state if (state := player.call("agent.get_state_summary")["runtime"])["scene_ready"]
            else None
        ))
        if not args.scene_only:
            assert state["character_controller"]["enabled"] and state["character_controller"]["ready"], state
            until(lambda: player.call("agent.get_state_summary")["runtime"]
                  ["animation_skin_sync_calls"] > state["animation_skin_sync_calls"])

        demo = until(lambda: (state if (state := player.call("paint.wet_demo"))["prepared"]
                              else None))
        reset = True
        expected = demo["config"]["spawn_positions"]
        assert len(demo["balloons"]) == len(expected) == 11
        assert demo["visual_mode"] == "flat_mesh"
        for balloon, position in zip(demo["balloons"], expected, strict=True):
            assert all(abs(a - b) < .01 for a, b in zip(balloon["position"], position)), balloon
        as_keys = ("as_bytes", "builds", "tlas_only_refreshes", "skin_refits")
        before = player.call("rayfusion.scene_as")
        result = None
        for balloon in demo["balloons"]:
            value = player.call("paint.wet_demo", operation="pop",
                                config={"balloon": balloon["id"]})
            assert value["popped"] == balloon["id"]
            time.sleep(.55)
            surfaces = player.call("paint.wet_coverage")["surfaces"]
            result = next(item for item in surfaces if item["object"].endswith("_Paint_Target"))
            if result["picture_revealed_texels"] > 0:
                break
        assert result and result["picture_revealed_texels"] > 0, result
        def terrain_coverage():
            return sum(item["covered_texels"] for item in player.call("paint.wet_coverage")["surfaces"]
                       if item["object"] == "1_Planet_Surface")

        terrain_before = terrain_coverage()
        demo = player.call("paint.wet_demo")
        terrain_balloon = next(item for item in demo["balloons"]
                               if item["id"] > 0 and item["inflated"])
        result_pop = player.call("paint.wet_demo", operation="pop",
                                 config={"balloon": terrain_balloon["id"]})
        assert result_pop["popped"] == terrain_balloon["id"]
        terrain_after = until(lambda: count if (count := terrain_coverage()) > terrain_before
                              else None)
        after = player.call("rayfusion.scene_as")
        assert all(before[key] == after[key] == 0 for key in as_keys), (before, after)
        print(f"PASS: {result['picture_revealed_texels']} picture texels, "
              f"{terrain_after - terrain_before} newly covered terrain texels, zero AS activity.")
    finally:
        if reset:
            player.try_call("paint.wet_demo", operation="reset")
        player.close()


if __name__ == "__main__":
    main()
