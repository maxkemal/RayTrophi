"""Studio IPC smoke test. Use an idle disposable scene, never the embedded console."""
import json
from pathlib import Path
import sys
import uuid

from rt_ipc import RtIpc, RtIpcError
from vegetation_session_guard import require_clean_draft


def main():
    client = RtIpc()
    q = client.call
    owned = []
    try:
        require_clean_draft(q)
        if (q("project.path") or q("scatter.list_groups") or
                q("scene.list_objects") not in ([], ["Default_Cube"])):
            raise RuntimeError("Use a disposable new project.")
        library = q("vegetation.list")
        name = "VEG2a_" + uuid.uuid4().hex[:12]
        first = q("vegetation.scene_apply", species="English Oak", name=name,
                  position=[2, 0, -3], parameters={"seed": 42})
        owned.append(first["object"])
        assert first["object"] == name and first["revision"] == 1
        assert "asset" not in first and first["stats"]["triangles"] > 0
        pose = q("scene.get_transform", name=name)
        assert pose["translation"] == [2, 0, -3], pose
        plant = q("vegetation.scene_get", object=name)
        assert plant["parameters"]["seed"] == 42
        edit = {k: plant[k] for k in ("species", "object", "source_id", "revision")}
        edit["parameters"] = dict(plant["parameters"], seed=43)
        result = q("vegetation.scene_apply", **edit)
        assert result["source_id"] == first["source_id"] and result["revision"] == 2
        assert q("scene.get_transform", name=name) == pose
        for bad in (edit, {"object": name}, {"species": "English Oak", "position": [1]}):
            try:
                q("vegetation.scene_apply", **bad)
            except RtIpcError:
                pass
            else:
                raise AssertionError("accepted stale or malformed scene edit")
        assert q("vegetation.scene_get", object=name)["revision"] == 2
        q("undo")
        assert q("vegetation.scene_get", object=name) == plant
        q("redo")
        assert q("vegetation.scene_get", object=name)["parameters"]["seed"] == 43
        name = q("scene.rename", name=name, new_name=name + "_moved")
        owned[0] = name
        assert q("vegetation.scene_get", object=name)["source_id"] == first["source_id"]
        copy = q("scene.duplicate", name=name)
        owned.append(copy)
        clone = q("vegetation.scene_get", object=copy)
        assert clone["source_id"] != first["source_id"] and clone["revision"] == 1
        assert clone["parameters"] == result["parameters"]
        assert q("vegetation.list") == library
    finally:
        try:
            for obj in reversed(owned):
                q("scene.delete", name=obj)
        finally:
            client.close()
    print("VEG2a scene IPC PASSED")


def placements(path):
    """Compare actual packed placement data, including source, rotation and scale."""
    groups = json.loads(path.read_text(encoding="utf-8"))["instances"]
    records = {}
    with Path(str(path) + ".bin").open("rb") as stream:
        for group in groups:
            stream.seek(group["instances_binary_offset"])
            data = stream.read(group["instances_binary_size"])
            assert data and len(data) == group["instances_binary_size"]
            fields = {k: v for k, v in group.items()
                      if k.startswith("instances_") and k != "instances_binary_offset"}
            records[group["name"]] = (fields, data, group["settings"], group["wind"], group["lod"])
    return records


def plant_materials(plant):
    card = plant["card_material"]
    assert card.startswith("Plant_Card1_") and card not in plant["materials"]
    return set(plant["materials"]) | {card}


def check_materials(path, keep, unused):
    shared = json.loads(Path(str(path) + ".shared").read_text(encoding="utf-8"))
    rows = shared["materials"]["materials"]
    assert all(m["id"] == i for i, m in enumerate(rows))
    assert keep <= {m["name"] for m in rows}
    for key in unused - keep:
        assert key not in json.dumps(shared), key
    textures = {t["original_name"] for t in shared["textures"]}
    for key in keep:
        assert any(key in texture for texture in textures), key


def scatter_session(q, folder):
    require_clean_draft(q)
    # Saving and reopening must never replace an existing authoring session.
    if q("project.path") or q("scene.list_objects") not in ([], ["Default_Cube"]):
        raise RuntimeError("Use a new disposable Studio scene with only the default cube.")
    if q("scatter.list_groups"):
        raise RuntimeError("Start with no scatter groups.")
    folder.mkdir(parents=True, exist_ok=False)
    surface = q("scene.add_primitive", type="plane", name="VEG2b_ground", size=80.0)
    # Leave discarded slots before the first live bark, including a card atlas.
    discarded = q("vegetation.scene_apply", species="English Oak", parameters={"seed": 43})
    q("scene.delete", name=discarded["object"])
    tree = q("vegetation.scene_apply", species="English Oak", parameters={"seed": 7})
    name = tree["object"]
    groups = ("VEG2b_A", "VEG2b_B")
    for seed, group in enumerate(groups, start=17):
        q("scatter.create_group", name=group, target_node=surface)
        q("scatter.add_source", group=group, mesh=name)
        q("scatter.set_wind", group=group, enabled=False)
        assert q("scatter.get_lod", group=group)["foliage"] is True
        q("scatter.set_settings", group=group, target_count=4, seed=seed, min_distance=1)
        assert q("scatter.fill", group=group)["spawned"] > 0
        q("scatter.set_settings", group=group, exclusion_threshold=0.37,
          scale_mask_influence=0.63)
    before = folder / "before.rtp"
    q("project.save", path=str(before))
    original = placements(before)
    assert set(original) == set(groups)
    assert original[groups[0]][1] != original[groups[1]][1]
    check_materials(before, plant_materials(tree), plant_materials(discarded))
    name = q("scene.rename", name=name, new_name="VEG2b_renamed")
    q("scene.set_transform", name=name, translation=[8, 2, 4], rotation=[0, 36, 0],
      scale=[1.4, 1.4, 1.4])
    plant = q("vegetation.scene_get", object=name)
    assert len(plant["links"]) == 2
    edit = {k: plant[k] for k in ("object", "source_id", "revision", "species")}
    changed = q("vegetation.scene_apply", **edit,
                parameters={"seed": 8, "meshQuality": "game"})
    assert changed["parameters"]["meshQuality"] == "game"
    assert changed["card_material"] != tree["card_material"]
    for group in groups:
        assert q("vegetation.scatter", group=group, slot=0)["card_material"] == changed["card_material"]
    assert all(link["triangles"] == changed["stats"]["triangles"] for link in changed["links"])
    q("undo")
    restored = q("vegetation.scene_get", object=name)
    assert restored["revision"] == 1 and "meshQuality" not in restored["parameters"]
    assert restored["card_material"] == tree["card_material"]
    q("redo")
    current = q("vegetation.scatter", group=groups[0], slot=0)
    assert current["revision"] == 2 and current["source_id"] == tree["source_id"]
    assert current["parameters"]["meshQuality"] == "game"
    assert current["card_material"] == changed["card_material"]
    q("vegetation.scatter", group=groups[0], slot=0, action="refresh",
      source_id=current["source_id"])
    after = folder / "after.rtp"
    q("project.save", path=str(after))
    assert placements(after) == original
    unused = plant_materials(tree) | plant_materials(discarded)
    check_materials(after, plant_materials(changed), unused)
    independent = q("vegetation.scatter", group=groups[1], slot=0, action="detach",
                    source_id=current["source_id"])
    assert independent["source_id"] != tree["source_id"]
    assert independent["card_material"] == changed["card_material"]
    q("undo")
    assert len(q("vegetation.scene_get", object=name)["links"]) == 2
    q("redo")
    q("scene.delete", name=name)
    orphan = q("vegetation.scatter", group=groups[0], slot=0)
    edit = {k: orphan[k] for k in ("object", "source_id", "revision", "species")}
    final = q("vegetation.scene_apply", **edit,
              parameters={"seed": 42, "meshQuality": "scatter"})
    assert final["parameters"]["meshQuality"] == "scatter"
    assert independent["parameters"]["meshQuality"] == "game"
    saved = folder / "orphan.rtp"
    q("project.save", path=str(saved))
    assert placements(saved) == original
    check_materials(saved, plant_materials(final) | plant_materials(independent), unused)
    q("project.open", path=str(saved))
    for group in groups:
        assert q("scatter.get_lod", group=group)["foliage"] is True
    assert name not in q("scene.list_objects")
    reopened = {g["name"]: g for g in q("scatter.list_groups")}
    for group, expected in zip(groups, (final, independent)):
        assert reopened[group]["target_type"] == "mesh"
        assert reopened[group]["target_node_name"] == surface
        loaded = q("vegetation.scatter", group=group, slot=0)
        for field in ("source_id", "revision", "parameters", "materials", "card_material"):
            assert loaded[field] == expected[field], field
        assert loaded["links"][0]["instances"] == original[group][0]["instances_count"]
    assert not list(folder.rglob("*.glb"))
    print("VEG2b scatter and material save PASSED", folder)


if __name__ == "__main__":
    if sys.argv[1:] == ["--scatter"]:
        client = RtIpc()
        try:
            root = Path(__file__).resolve().parents[2]
            scatter_session(client.call, root / "docs/dev/.captures" / ("veg2b-" + uuid.uuid4().hex))
        finally:
            client.close()
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit("Usage: test_vegetation_scene.py [--scatter]")
