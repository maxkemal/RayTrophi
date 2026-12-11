"""Exercise cloud motion and pop response in the open, disposable cloud park."""

import argparse
import time

from rt_ipc import RtIpc


def run(ipc):
    def demo(operation, **config):
        return ipc.call("paint.wet_demo", operation=operation, config=config)

    def playtest(operation):
        return ipc.call("game.playtest", operation=operation)

    def wait_for(predicate, label):
        end = time.monotonic() + 25
        while time.monotonic() < end:
            value = predicate()
            if value:
                return value
            time.sleep(0.15)
        raise AssertionError(f"Timed out waiting for {label}")

    assert "park-bulutlar" in ipc.call("project.path").lower()
    clouds = demo("clouds")
    assert len(clouds["nodes"]) == 4, clouds
    assert not playtest("status")["active"], "Stop the current playtest first"
    surfaces = ipc.call("paint.wet_design")["design"]["wet_paint"]["surfaces"]
    assert not any(s["object"] == "21_HD_Gate" for s in surfaces)
    node = clouds["nodes"][0]

    def cloud_x():
        return ipc.call("scene.object_info", name=node)["world_center"][0]

    playtest("start")
    try:
        # Once the initial route is applied, the cloud moves right without
        # changing its node identity.
        time.sleep(1)
        first = cloud_x()
        wait_for(lambda: cloud_x() > first + 0.2, "cloud travel")
        wait_for(lambda: not demo("clouds")["pulsing"], "initial effects to settle")
        rest = ipc.call("scene.object_info", name=node)["world_size"]
        before = demo("clouds")["pulses"]
        balloon = next(b for b in demo("status")["balloons"] if b["inflated"])
        demo("pop", balloon=balloon["id"])
        wait_for(lambda: demo("clouds")["pulses"] > before, "pop-triggered cloud pulse")
        wait_for(lambda: not demo("clouds")["pulsing"], "cloud to return to rest")
        final = ipc.call("scene.object_info", name=node)["world_size"]
        assert max(abs(a - b) for a, b in zip(rest, final)) < 0.002, (rest, final)
        print("PASS: clouds travel right, respond to an actual pop, and return to rest")
    finally:
        playtest("stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise-disposable", action="store_true")
    args = parser.parse_args()
    if not args.exercise_disposable:
        parser.error("Open a disposable park-bulutlar copy and pass --exercise-disposable")
    ipc = RtIpc()
    try:
        run(ipc)
    finally:
        ipc.close()
