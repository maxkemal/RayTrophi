"""Guarded IPC smoke test for vegetation scatter source variants.

Run with ``--variants`` against an idle, fresh default Studio scene.  This test
does not launch Studio and deliberately rejects a non-disposable authoring
session before making any scene changes.
"""
import json
from pathlib import Path
import sys
import uuid

from rt_ipc import RtIpc, RtIpcError
from vegetation_session_guard import require_clean_draft
from test_vegetation_scene import placements


def records(path, group):
    fields, blob, *_ = placements(path)[group]
    count = int.from_bytes(blob[:4], "little")
    assert count == fields["instances_count"] and count > 0
    stride, remainder = divmod(len(blob) - 4, count)
    assert not remainder and stride in (20, 40)
    split = stride - stride // 10
    transforms, slots = [], []
    for start in range(4, len(blob), stride):
        transforms.append(blob[start:start + split])
        slots.append(int.from_bytes(blob[start + split:start + stride], "little"))
    return fields, transforms, slots


def check_materials(path, expected):
    shared = json.loads(Path(str(path) + ".shared").read_text(encoding="utf-8"))
    rows = shared["materials"]["materials"]
    assert all(row["id"] == index for index, row in enumerate(rows))
    names = {row["name"] for row in rows}
    assert set(expected) <= names, (expected, names)


def variant_session(q, folder, *, disposable_snapshot=None):
    require_clean_draft(q, disposable_snapshot=disposable_snapshot)
    if q("project.path") or q("scene.list_objects") not in ([], ["Default_Cube"]):
        raise RuntimeError("Use a new disposable Studio scene with only the default cube.")
    if q("scatter.list_groups"):
        raise RuntimeError("Start with no scatter groups.")

    folder.mkdir(parents=True, exist_ok=False)
    surface = q("scene.add_primitive", type="plane", name="VEG3a_variants_ground", size=80.0)
    tree = q("vegetation.scene_apply", species="English Oak", parameters={"seed": 17})
    name = tree["object"]
    group = "VEG3a_variants"
    q("scatter.create_group", name=group, target_node=surface)
    q("scatter.add_source", group=group, mesh=name)
    pine = q("vegetation.scene_apply", species="Scots Pine", parameters={"seed": 11})
    q("scatter.add_source", group=group, mesh=pine["object"])
    q("scatter.set_settings", group=group, target_count=48, seed=31, min_distance=1)
    assert q("scatter.fill", group=group)["spawned"] > 0
    before_path = folder / "before.rtp"
    q("project.save", path=str(before_path))
    fields, transforms, old_slots = records(before_path, group)
    assert set(old_slots) == {0, 1}

    original = q("vegetation.scatter", group=group, slot=0)
    assert original["source_id"] == tree["source_id"]
    revision = original["revision"]
    base = dict(group=group, slot=0, action="variants", source_id=original["source_id"])
    for invalid in (dict(revision=revision + 1), dict(revision=revision, count=5),
                    dict(revision=revision, amount=-1)):
        try:
            q("vegetation.scatter", **base, **invalid)
        except RtIpcError:
            continue
        raise AssertionError(f"accepted invalid request {invalid}")
    assert not q("vegetation.scatter", **base, revision=revision, amount=0)["changed"]
    changed = q(
        "vegetation.scatter",
        group=group,
        slot=0,
        action="variants",
        source_id=original["source_id"],
        revision=revision,
        count=3,
        amount=0.8,
        shape=1.0,
        color=1.0,
    )
    variants = changed["variants"]
    slots = [0, 2, 3]
    assert [item["slot"] for item in variants] == slots, variants
    assert sum(item["instances"] for item in variants) == old_slots.count(0)

    loaded = [q("vegetation.scatter", group=group, slot=index) for index in slots]
    assert len({tuple(item["materials"]) for item in loaded}) == 3
    assert loaded[0]["source_id"] == original["source_id"]
    assert len({item["source_id"] for item in loaded}) == 3
    assert abs(sum(v["weight"] for v in variants) - original["links"][0]["weight"]) < 1e-5
    assert len({json.dumps(item["parameters"], sort_keys=True) for item in loaded}) == 3
    assert [item["links"][0]["slot_instances"] for item in loaded] == [
        item["instances"] for item in variants
    ]

    q("undo")
    assert q("vegetation.scatter", group=group, slot=0)["revision"] == revision
    try:
        q("vegetation.scatter", group=group, slot=2)
    except RtIpcError:
        pass
    else:
        raise AssertionError("undo retained a generated vegetation variant")
    q("redo")
    restored = [q("vegetation.scatter", group=group, slot=index) for index in slots]
    assert [item["links"][0]["slot_instances"] for item in restored] == [
        item["instances"] for item in variants
    ]

    saved = folder / "variants.rtp"
    q("project.save", path=str(saved))
    new_fields, new_transforms, new_slots = records(saved, group)
    assert new_fields == fields and new_transforms == transforms
    assert [i == 1 for i in new_slots] == [i == 1 for i in old_slots]
    assert [new_slots.count(i) for i in slots] == [item["instances"] for item in variants]
    check_materials(saved, [key for item in loaded for key in item["materials"]])
    assert not list(folder.rglob("*.glb"))
    q("project.open", path=str(saved))
    reopened = [q("vegetation.scatter", group=group, slot=index) for index in slots]
    assert q("vegetation.scatter", group=group, slot=1)["source_id"] == pine["source_id"]
    assert [item["links"][0]["slot_instances"] for item in reopened] == [
        item["instances"] for item in variants
    ]
    assert len({json.dumps(item["parameters"], sort_keys=True) for item in reopened}) == 3
    for before, after in zip(loaded, reopened):
        for key in ("materials", "source_id", "parameters"):
            assert before[key] == after[key], key
    assert not list(folder.rglob("*.glb"))
    print("VEG3a vegetation variants and RTP save PASSED", folder)


if __name__ == "__main__":
    if sys.argv[1:] != ["--variants"]:
        raise SystemExit("Usage: test_vegetation_variants.py --variants")
    client = RtIpc()
    try:
        root = Path(__file__).resolve().parents[2]
        capture = root / "docs/dev/.captures" / ("veg3a-variants-" + uuid.uuid4().hex)
        variant_session(client.call, capture)
    finally:
        client.close()
