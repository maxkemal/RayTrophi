"""Water and atmosphere keys must survive saving and opening the project.

Run from an external terminal with a NEW, EMPTY project (about 10 s). The test
saves to a temporary folder and ends with a new project:

    python scripts/test/rt_property_keys_save_ipc.py
"""
import os
import sys
import tempfile
import time

import rt_property_keys_playback_ipc as keys
from rt_ipc import RtIpc


def wait_open(client, ready):
    # Not scene.list_objects: a reopened terrain's mesh is called <name>_Chunk.
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        ok, terrains = client.try_call("terrain.list")
        if ok and ready([t["name"] for t in terrains]):
            return
        time.sleep(0.25)
    raise RuntimeError("the project did not finish opening")


def main():
    client = RtIpc()
    call = client.call
    if not client.try_call("anim.list_keyable")[0]:
        sys.exit("old binary: no anim.list_keyable; rebuild Studio first")
    if set(call("scene.list_objects")) - {"Default_Cube"} or call("project.path") or \
            call("water.list")["bodies"] or call("fluid.list_domains")["domains"]:
        sys.exit("use a new, empty project: this test opens another one over it")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = os.path.join(folder, "rt_property_keys.rtp")
        try:
            call("timeline.set_frame", frame=1)
            river = keys.make_river(client)
            if not river:
                sys.exit("NOT TESTED: the river graph made no V3 water surface")
            for frame, wind, air in ((0, 4.0, 10.0), (40, 20.0, 30.0)):
                call("anim.insert_property_key", kind="water", target=river, frame=frame,
                     values={"fft_wind_speed": wind, "fft_wind_direction": 45.0})
                call("anim.insert_property_key", kind="world", frame=frame, values={"atmosphere_intensity": air})

            def listed():
                return {kind: call("anim.list_property_keys", kind=kind)["keys"] for kind in ("water", "world")}

            before = listed()
            call("project.save", path=path)
            deadline = time.monotonic() + 30
            while not os.path.exists(path) and time.monotonic() < deadline:
                time.sleep(0.2)
            call("project.new")
            wait_open(client, lambda names: keys.BOWL not in names)
            gone = listed()
            keys.check("PS1 a new project has no keys", not gone["water"] and not gone["world"], gone)
            call("project.open", path=path)
            wait_open(client, lambda names: keys.BOWL in names)
            time.sleep(1.0)
            after = listed()
            keys.check("PS2 keys come back unchanged", after == before, after)
            call("timeline.set_frame", frame=40)
            time.sleep(0.5)
            wind = call("water.get_wind", surface=river)["speed_mps"]
            air = call("world.get")["atmosphere_intensity"]
            keys.check("PS3 reopened keys drive the water", abs(wind - 20.0) < 1e-3, wind)
            keys.check("PS4 reopened keys drive the atmosphere", abs(air - 30.0) < 1e-3, air)
        finally:
            client.try_call("project.new")
            client.close()
    if not all(keys.results):
        sys.exit(1)
    print("PASS PS1-PS4")


if __name__ == "__main__":
    main()
