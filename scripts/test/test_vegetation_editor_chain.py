"""External Studio IPC. --disposable saves and reopens a new temporary test project."""
import argparse
from pathlib import Path
from uuid import uuid4

from rt_ipc import RtIpc
from vegetation_session_guard import require_clean_draft


def check(q, folder):
    require_clean_draft(q)
    if (q("project.path") or q("scatter.list_groups") or
            q("scene.list_objects") not in ([], ["Default_Cube"])):
        raise RuntimeError("Use a fresh disposable Studio session.")
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "editor.rtp"
    name = "VEG_chain_" + uuid4().hex[:10]
    species = "English Oak"
    stroke = dict(id=3, attach=0.41, radius=0.09,
                  points=[[0, 0, 0], [1, 0.3, 0], [2, 0.6, 0.3], [3, 1.1, 0.4]])
    first = q("vegetation.scene_apply", name=name, species=species,
              position=[2, 0, -3], parameters=dict(seed=7, branchSplines=[stroke]))

    def read():
        plant = q("vegetation.scene_get", object=name)
        assert plant["source_id"] == first["source_id"] and plant["species"] == species
        assert plant["parameters"]["branchSplines"] == [stroke]
        assert q("scene.get_transform", name=name)["translation"] == [2, 0, -3]
        return plant

    def update(before, **changes):
        identity = {k: before[k] for k in ("object", "source_id", "revision", "species")}
        params = dict(before["parameters"], **changes)
        q("vegetation.scene_apply", **identity, parameters=params)
        after = read()
        assert after["revision"] == before["revision"] + 1
        assert after["parameters"] == params
        return after

    def stats(plant):
        return q("vegetation.build", species=species, save=False,
                 parameters=plant["parameters"])["stats"]

    initial = read()
    grown = update(initial, growthAge=35)
    full = stats(grown)
    assert full["growth"]["age"] == 35 and full["bounds_max"][1] > 2
    trimmed = update(grown, heightCap=2)
    clipped = stats(trimmed)
    assert clipped["triangles"] > 0 and clipped["bounds_max"][1] <= 2.000001
    assert clipped["growth"] == full["growth"]
    for action, expected in [("undo", grown), ("undo", initial),
                             ("redo", grown), ("redo", trimmed)]:
        q(action)
        assert read() == expected, action
    q("project.save", path=str(path))
    assert path.is_file()
    q("project.open", path=str(path))
    reopened = read()
    for key in ("object", "revision", "parameters"):
        assert reopened[key] == trimmed[key], key
    rebuilt = stats(reopened)
    for key in ("growth", "triangles", "leaves", "bounds_min", "bounds_max"):
        assert rebuilt[key] == clipped[key], key
    print("PASS editor chain", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disposable", action="store_true", required=True)
    parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required.")
    client = RtIpc()
    try:
        root = Path(__file__).resolve().parents[2] / "docs/dev/.captures"
        check(client.call, root / ("veg-chain-" + uuid4().hex))
    finally:
        client.close()
