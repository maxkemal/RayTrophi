"""Explicit Player-only station acceptance. Requires a fresh, disposable game session."""
import argparse
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


def run():
    ipc = RtIpc(PLAYER_PIPE_NAME)
    call = ipc.call

    def rules():
        return {r["id"]: r for r in call("game.rules_v2", operation="status")["rules"]}

    def hit(name, point):
        call("game.post_event", event={"type": "character.hit", "target": name,
             "other": "player", "position": point, "normal": [0, 0, 1]})

    def marked(name):
        return sum(row["covered_texels"] for row in call("paint.wet_coverage")["surfaces"]
                   if row["object"] == name)

    def plume(name):
        active = call("game.effects", operation="status")["vfx"]["active"]
        return next((a["position"] for a in active if a["kind"] == "fire"
                     and a.get("attached_to") == name and a["duration_s"] > 2), None)

    def wait(check):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            if check():
                return
            time.sleep(.04)
        raise AssertionError("Expected game rule did not run within 5 s")

    initial = rules()
    assert "ss-sentry-overload-east" in initial
    lenses = [k for k in initial if k.startswith("ss_lens_") and k.endswith("-break")]
    assert len(lenses) == 32 and all(initial[k]["trigger_count"] == 0 for k in lenses)
    assert len(call("paint.wet_coverage")["surfaces"]) == 34, "Rebuild Player and reload"
    for other in (2, "x"*129):
        ok, _ = ipc.try_call("game.post_event", event={"type":"character.hit","other":other})
        assert not ok
    old = call("viewport.status")["capture_enabled"]
    try:
        call("viewport.capture", enabled=True)
        for side, target in [("east", "ss_sentry_east"), ("front", "ss_sentry")]:
            key = "ss-sentry-overload-" + side
            assert initial[key]["trigger_count"] == 0
            before = marked(target)
            trace_count = rules()["player.trace_contact"]["trigger_count"]
            for i in range(3):
                # Synthetic hits have no muzzle socket. Supply the pre-shot phase explicitly.
                call("game.blackboard", operation="set", config={
                    "scope": "scene", "name": "player.trace_phase", "value": 3 if i == 1 else 0})
                matrix = call("scene.get_world_transform", name=target)["matrix"]
                point = [row[3] + 1.1 * row[1] for row in matrix[:3]]
                point[2] += .52
                hit(target, point)
                wait(lambda: call("game.blackboard", operation="get", config={
                    "scope":"scene", "name":target+".cell_hits"})["value"] == i+1)
                assert rules()["player.trace_contact"]["trigger_count"] == trace_count + int(i >= 1)
            wait(lambda: rules()[key]["trigger_count"] == 1)
            wait(lambda: plume(target) is not None)
            first = plume(target)
            wait(lambda: marked(target) > before)
            def moved():
                current = plume(target)
                return current and sum((x-y)**2 for x, y in zip(first, current)) > .12**2
            wait(moved)
            active = call("game.effects", operation="status")["vfx"]["active"]
            assert any(a["kind"] == "smoke" and a.get("attached_to") == target for a in active)
            time.sleep(4.6)
        lights = {l["name"]:l for l in call("lights.list")}
        authored = call("game.rules_v2",operation="status")["authored"]
        broken = []
        for rule in authored:
            if rule["id"] not in lenses:
                continue
            off = next(a for a in rule["actions"] if a["type"] == "light.set")
            lamp = lights[off["light"]]
            hit(rule["when"]["target"], lamp["position"])
            broken.append(lamp["index"])
            if len(broken) % 4 == 0:
                time.sleep(1.9)
        final = rules()
        assert len(broken) == 32 and all(final[k]["trigger_count"] == 1 for k in lenses)
        assert all(not call("lights.get",index=i)["visible"] for i in broken)
        print("PASS 34 canvases, two robot overloads, 32 disabled lights")
    finally:
        call("viewport.capture", enabled=old)
        ipc.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Changes live game state. Reload after testing.")
    if parser.parse_args().run:
        run()
    else:
        print("SKIP: use --run only in a disposable Player session")
