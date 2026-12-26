"""Offline test for repeated Living Valley setup. Run from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.examples.living_valley import build


class Fake:
    def __init__(self):
        self.objects = {}
        self.groups = {}
        self.terrain = []
        self.water = []
        self.settings = {}
        self.writes = []

    def call(self, method, **params):
        if method == "scene.list_objects":
            return list(self.objects)
        if method == "terrain.list":
            return self.terrain
        if method == "water.list":
            return {"bodies": self.water}
        if method == "terrain.evaluation_status":
            return {"state": "completed"}
        if method == "vegetation.species":
            return {"species": ["English Oak", "Short Meadow"]}
        if method == "scatter.list_groups":
            return [{"name": name} for name in self.groups]
        if method == "vegetation.scene_get":
            return self.objects[params["object"]]
        if method.endswith((".get", ".status")):
            return self.settings.get(method.rsplit(".", 1)[0], {})
        if method == "vegetation.scatter":
            state = self.groups[params["group"]]
            if params["action"] == "distribution":
                return {"state": state.copy()}
            assert params["expected"] == state
            self.writes.append(method)
            if params["action"] == "bind":
                state["linked"] = True
            else:
                assert state["linked"] and params["action"] == "refill"
                state["instances"] = 42
            return {"state": state.copy()}
        self.writes.append(method)
        if method == "terrain.create":
            self.terrain.append(params)
        elif method == "water.create":
            self.water.append(params)
        elif method == "vegetation.scene_apply":
            plant = {"source_id": params["name"]}
            self.objects[params["name"]] = plant
            return plant
        elif method == "scatter.create_group":
            self.groups[params["name"]] = {"linked": False, "instances": 0}
        elif method.endswith(".set"):
            self.settings[method[:-4]] = params
        else:
            assert method in {"terrain.apply_preset", "terrain.evaluate"}


ipc = Fake()
first = build(ipc)
assert len(first["scatter"]) == 2 and len(ipc.settings) == 5
ipc.writes.clear()
assert build(ipc) == first and not ipc.writes
print("PASS V2 two runs, no duplicate writes")
