"""Exercise both tree lanes in the open tree-balloon park, then stop playtest."""

import argparse
import collections
import math
import time

from rt_ipc import RtIpc


def run(ipc):
    def demo(operation, **config):
        return ipc.call("paint.wet_demo", operation=operation, config=config)

    def playtest(operation):
        return ipc.call("game.playtest", operation=operation)

    def wait_for(predicate, label):
        end = time.monotonic() + 25.0
        while time.monotonic() < end:
            result = predicate()
            if result:
                return result
            time.sleep(0.065)
        raise AssertionError(f"Timed out waiting for {label}")

    assert "park-agac-balonlari" in ipc.call("project.path").lower()
    assert not playtest("status")["active"], "Stop the current playtest first"
    assert len(demo("clouds")["nodes"]) == 4
    playtest("start")
    try:
        def status():
            result = demo("status")
            assert not result["error"], result["error"]
            return result

        def pool():
            return status()["balloons"]

        balloons = wait_for(lambda: status()["prepared"] and pool(), "the balloon pool")
        assert len(balloons) == 8
        assert collections.Counter(b["spawn_tree"] for b in balloons) == {0: 4, 1: 4}
        assert all(1.375 <= b["size"] <= 1.625 for b in balloons)
        config = status()["config"]
        assert not config["autostart"]
        branches = config["tree_spawn"]["branches"]
        canopy = config["tree_spawn"].get("canopy")
        if canopy:
            assert status()["tree_canopy_ready"] == [10, 10]
            assert {b["color"] for b in balloons} == set(range(8))
        wait_for(lambda: all(b["poppable"] for b in pool()), "all eight arrivals")
        demo("trigger_milestone", level=2)
        gift = demo("claim_gift")
        assert gift["gift_claimed"], gift["milestones_ui"]
        rewards = [b for b in gift["balloons"] if b["spawn_stage"] == "gift"]
        assert len(gift["balloons"]) == 8 and len(rewards) == 5
        assert all(b["surprise"] and not b["poppable"] for b in rewards)
        assert all(max(b["visual_scale"]) < 0.2 for b in rewards)
        if canopy:
            assert gift["tree_canopy_ready"] == [10, 10]
        wait_for(lambda: all(b["poppable"] for b in pool()), "gift balloon arrivals")
        for tree in (0, 1):
            ready = next(b for b in pool() if b["spawn_tree"] == tree and b["poppable"])
            slot = ready["id"]

            def balloon(stage):
                info = pool()[slot]
                assert info["spawn_tree"] == tree
                assert info["visual_node"] == ready["visual_node"]
                return info if info["spawn_stage"] == stage else None

            assert demo("pop", balloon=slot)["popped"] == slot
            assert balloon("respawn")
            if not canopy:
                bud = wait_for(lambda: balloon("branch"), f"tree {tree} bud")
                assert math.dist(bud["position"], branches[tree]) < 0.01
                assert not bud["poppable"]
                assert demo("pop", balloon=slot)["popped"] == -1
            falling = wait_for(lambda: balloon("falling"), f"tree {tree} descent")
            assert not falling["poppable"]
            if canopy:
                assert min(math.dist(falling["position"], anchor) for anchor in canopy[tree]) < 1.25
                ready_counts = status()["tree_canopy_ready"]
                assert ready_counts[tree] == 9 and ready_counts[1 - tree] == 10
            assert demo("pop", balloon=slot)["popped"] == -1
            arrived = wait_for(lambda: balloon("park"), f"tree {tree} arrival")
            assert arrived["poppable"]
            assert math.dist(arrived["position"], branches[tree]) > 1.0
            assert all(abs(scale - 1.0) < 0.002 for scale in arrived["visual_scale"])
            assert len(pool()) == 8
            if canopy:
                wait_for(lambda: status()["tree_canopy_ready"] == [10, 10],
                         f"tree {tree} reserve to regrow")
        print("PASS: eight shared slots, both trees regrow, only park stages accept pops")
    finally:
        playtest("stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true")
    args = parser.parse_args()
    if not args.exercise_disposable:
        parser.error("Open park-agac-balonlari/park.rtp and pass --exercise-disposable")
    ipc = RtIpc()
    try:
        run(ipc)
    finally:
        ipc.close()
