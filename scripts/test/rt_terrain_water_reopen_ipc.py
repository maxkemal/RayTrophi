"""Terrain-generated rivers must not multiply when a project is reopened or re-evaluated.

Every open used to give graph nodes new ids, and a river's Water V4 body is named
after its node, so each open and save added another set. Run from an external
terminal with a NEW, EMPTY project (about 20 s); it ends with a new project:

    python scripts/test/rt_terrain_water_reopen_ipc.py
"""
import os
import sys
import tempfile
import time

import rt_property_keys_playback_ipc as keys
from rt_ipc import RtIpc
from rt_property_keys_save_ipc import wait_open


def main():
    client = RtIpc()
    call = client.call
    if set(call("scene.list_objects")) - {"Default_Cube"} or call("project.path") or \
            call("water.list")["bodies"] or call("fluid.list_domains")["domains"]:
        sys.exit("use a new, empty project: this test opens another one over it")

    def bodies():
        return call("water.list")["bodies"]

    def nodes():
        return sorted((n["id"], n["type_id"]) for n in
                      call("nodes.list", graph_type="terrain", graph_name=keys.BOWL))

    def objects():
        return sorted(n for n in call("scene.list_objects") if n.startswith("AutoRiver"))

    def edited():
        return [b["name"] for b in bodies() if abs(b["foam"]["amount"] - 0.77) < 1e-3]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = os.path.join(folder, "rt_terrain_water.rtp")
        try:
            river = keys.make_river(client)
            if not river:
                sys.exit("NOT TESTED: the river graph made no water")
            count, surfaces, ids = len(bodies()), len(objects()), nodes()
            body = next(b for b in bodies() if b["name"] == river)
            call("water.update", id=body["id"], patch={"foam": {"amount": 0.77}})
            call("water.set_wind", surface=river, speed_mps=13.0)
            keys.check("TW1 the edit is in place", len(edited()) == 1, edited())

            keys.evaluate(call, keys.BOWL)
            time.sleep(0.5)
            keys.check("TW2 evaluating again keeps the count", len(bodies()) == count,
                       "%d -> %s" % (count, [b["name"] for b in bodies()]))
            keys.check("TW3 evaluating again keeps the Water V4 edit", len(edited()) == 1, edited())

            for turn in (1, 2):
                call("project.save", path=path)
                deadline = time.monotonic() + 30
                while not os.path.exists(path) and time.monotonic() < deadline:
                    time.sleep(0.2)
                time.sleep(1.0)
                call("project.new")
                wait_open(client, lambda names: keys.BOWL not in names)
                call("project.open", path=path)
                wait_open(client, lambda names: keys.BOWL in names)
                time.sleep(1.0)
                names = [b["name"] for b in bodies()]
                keys.check("TW4.%d reopening keeps the count" % turn, len(names) == count, names)
                keys.check("TW5.%d nodes keep their ids" % turn, nodes() == ids, "%d nodes" % len(ids))
                keys.check("TW6.%d reopening keeps the Water V4 edit" % turn, len(edited()) == 1, edited())
                keys.check("TW7.%d the river meshes are in the scene" % turn, len(objects()) == surfaces, objects())
                winds = [client.try_call("water.get_wind", surface=n) for n in objects()]
                keys.check("TW8.%d the V3 surface keeps its wind" % turn,
                           sum(ok and abs(w["speed_mps"] - 13.0) < 1e-3 for ok, w in winds) == 1,
                           [w["speed_mps"] if ok else w for ok, w in winds])
        finally:
            client.try_call("project.new")
            client.close()
    if not all(keys.results):
        sys.exit(1)
    print("PASS all %d checks" % len(keys.results))


if __name__ == "__main__":
    main()
