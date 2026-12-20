"""Live check for the NPC belief layer (suspicion, memories, emit_clue).

Run from a separate terminal while Studio/Player has RoadValley open and the
simulation running.  Default mode is read-only (validates `belief` in
game.npc status).  `--clue` emits one anomaly near the first NPC and checks
that its suspicion rises and a `clue` memory appears.
"""
from __future__ import annotations

import argparse
import time

from rt_ipc import PIPE_NAME, PLAYER_PIPE_NAME, RtIpc

LEVELS = {"calm", "curious", "alert", "combat"}


def check_shape(belief: dict) -> None:
    assert 0.0 <= belief["suspicion"] <= 1.0, belief
    assert belief["level"] in LEVELS, belief
    assert 0.0 <= belief["stress"] <= 1.0, belief
    assert 0.0 <= belief["morale"] <= 1.0, belief
    assert len(belief["memories"]) <= 4, belief
    for mem in belief["memories"]:
        assert mem["kind"] in {"vision", "sound", "clue"}, mem
        assert 0.0 <= mem["confidence"] <= 1.0, mem


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--player", action="store_true", help="use the Player pipe")
    parser.add_argument("--clue", action="store_true", help="emit one clue (mutates runtime)")
    args = parser.parse_args()
    client = RtIpc(PLAYER_PIPE_NAME if args.player else PIPE_NAME)
    agents = client.call("game.npc", operation="status")["agents"]
    with_belief = {k: v for k, v in agents.items() if v.get("belief")}
    assert with_belief, "no agent reports belief (is the simulation running?)"
    for name, agent in with_belief.items():
        check_shape(agent["belief"])
    print(f"belief shape OK for {len(with_belief)}/{len(agents)} agents")
    if not args.clue:
        return 0

    name, agent = next(iter(with_belief.items()))
    pos = agent["decision"]["feet"]
    before = agent["belief"]["suspicion"]
    out = client.call("game.npc", operation="emit_clue", config={
        "position": [pos[0] + 3.0, pos[1], pos[2]], "radius": 20.0,
        "severity": 0.8, "investigate": False})
    assert out["serial"] >= 1, out
    time.sleep(1.0)
    after = client.call("game.npc", operation="status",
                        config={"entity": name})["agents"][name]["belief"]
    assert after["suspicion"] > before or after["suspicion"] >= 0.45, (before, after)
    assert any(m["kind"] == "clue" for m in after["memories"]), after
    ok, message = client.try_call("game.npc", operation="emit_clue",
                                  config={"position": "x"})
    assert not ok and "position" in str(message), (ok, message)
    print(f"clue OK: {name} suspicion {before:.2f} -> {after['suspicion']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
