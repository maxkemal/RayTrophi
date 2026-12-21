"""Live IPC acceptance for terrain-biome vegetation distribution.

Run this from a separate terminal while a disposable empty RayTrophi Studio
scene is open.  The test deliberately uses only IPC, so the application's main
thread remains free to process each mutation.
"""
import json
import sys
import time
import uuid
from pathlib import Path

from test_vegetation_variants import records

from rt_ipc import RtIpc, RtIpcError
from vegetation_session_guard import require_clean_draft


RULE_KEYS = (
    "target_count", "min_distance", "slope_max", "height_min", "height_max",
    "density_mask", "exclusion_mask", "scale_mask",
)


def check_distribution(value):
    assert isinstance(value, dict), value
    assert isinstance(value.get("state"), dict), value
    assert isinstance(value.get("fields"), list), value
    state = value["state"]
    assert isinstance(state.get("rules"), dict), value
    assert isinstance(state.get("linked"), bool), value
    assert isinstance(state.get("instances"), int), value
    assert set(RULE_KEYS) <= set(state["rules"]), value
    assert all(isinstance(field, str) for field in value["fields"]), value
    return value


def expect_error(ipc, method, **params):
    try:
        ipc.call(method, **params)
    except RtIpcError:
        return
    raise AssertionError("expected IPC refusal for %s: %s" % (method, params))


def main(*, disposable_snapshot=None):
    if not __debug__ or sys.argv[1:] != ["--distribution"]:
        raise SystemExit("Use python -B scripts/test/test_vegetation_distribution.py --distribution")
    ipc = RtIpc()
    terrain = "VegDistribution_" + uuid.uuid4().hex[:8]
    group = "BiomeGrass_" + uuid.uuid4().hex[:8]
    try:
        require_clean_draft(ipc.call, disposable_snapshot=disposable_snapshot)
        if (ipc.call("project.path") or ipc.call("scatter.list_groups") or
                ipc.call("scene.list_objects") not in ([], ["Default_Cube"])):
            raise RuntimeError("Use a disposable empty scene without groups.")
        created = ipc.call("terrain.create", name=terrain, resolution=64,
                           mesh_resolution=64, size=64.0, height_scale=8.0)
        assert created["name"] == terrain
        assert isinstance(created["resolution"], list) and len(created["resolution"]) == 2

        # The graph publishes the canonical biome masks used by Foliage Layers.
        ipc.call("terrain.apply_preset", name=terrain, preset="snowy_mountain_valley",
                 replace_graph=True)
        ipc.call("terrain.apply_preset", name=terrain, preset="biome_temperate",
                 replace_graph=False)
        ipc.call("terrain.evaluate", name=terrain)
        deadline = time.monotonic() + 45
        while True:
            status = ipc.call("terrain.evaluation_status", name=terrain)
            if status["state"] in ("completed", "idle"):
                break
            if status["state"] in ("failed", "cancelled") or time.monotonic() > deadline:
                raise AssertionError(status)
            time.sleep(0.1)
        fields = ipc.call("terrain.list_fields", terrain=terrain)
        assert isinstance(fields, list) and all(isinstance(field, str) for field in fields)
        density_field = next((field for field in fields if field == "biome.grass"), None)
        assert density_field is not None, fields

        species_info = ipc.call("vegetation.species")
        species = species_info["species"][0]
        plant = ipc.call("vegetation.scene_apply", species=species,
                         name="DistributionPlant_" + uuid.uuid4().hex[:8],
                         position=[0.0, 0.0, 0.0])
        source_id = plant["source_id"]
        assert isinstance(source_id, str) and source_id

        created_group = ipc.call("scatter.create_group", name=group,
                                 target_node=terrain, target_type="terrain")
        group_key = created_group.get("name", group) if isinstance(created_group, dict) else group
        def query(action="distribution", **extra):
            return check_distribution(ipc.call("vegetation.scatter", group=group_key,
                                               source_id=source_id, action=action, **extra))

        before = query()
        assert not before["state"]["linked"] and density_field in before["fields"]
        for rules in ({"density_mask": "missing.field"}, {"target_count": -1},
                      {"height_min": 10, "height_max": 3}, {"slope_max": 91}):
            expect_error(ipc, "vegetation.scatter", group=group_key, source_id=source_id,
                         action="bind", expected=before["state"], rules=rules)
        assert query() == before
        bound = query("bind", expected=before["state"],
                      rules={"target_count": 128, "slope_max": 90, "min_distance": 0.5,
                             "density_mask": density_field})
        assert bound["state"]["linked"] and bound["state"]["instances"] == 0
        assert bound["state"]["rules"]["density_mask"] == density_field
        assert ipc.call("vegetation.scatter", group=group_key, slot=0)["source_id"] == source_id
        expect_error(ipc, "vegetation.scatter", group=group_key, source_id=source_id,
                     action="bind", expected=before["state"])
        ipc.call("undo")
        assert not query()["state"]["linked"]
        ipc.call("redo")
        restored = query()
        assert restored["state"]["linked"]
        # The biome may have zero local coverage. Verify clearing and filling separately.
        patched = query("bind", expected=restored["state"], rules={"density_mask": ""})
        assert len(patched["state"]["sources"]) == 1
        refilled = query("refill", expected=patched["state"])
        count = refilled["state"]["instances"]
        assert 0 < count <= 128
        expect_error(ipc, "vegetation.scatter", group=group_key, source_id=source_id,
                     action="refill", expected=patched["state"])
        ipc.call("undo")
        assert query()["state"]["instances"] == 0
        ipc.call("redo")
        redone = query()
        assert redone["state"]["instances"] == count
        locked = query("bind", expected=redone["state"], rules={"target_count": 0})
        expect_error(ipc, "vegetation.scatter", group=group_key, source_id=source_id,
                     action="refill", expected=locked["state"])
        assert query()["state"]["instances"] == count
        ipc.call("undo")

        # Compare saved transforms and source indices, not just the total.
        root = Path(__file__).resolve().parents[2]
        folder = root / "docs/dev/.captures" / ("veg3b-" + uuid.uuid4().hex)
        folder.mkdir(parents=True, exist_ok=False)
        first = folder / "first.rtp"
        second = folder / "second.rtp"
        ipc.call("project.save", path=str(first))
        _, transforms, slots = records(first, group_key)
        repeated = query("refill", expected=query()["state"])
        assert repeated["state"]["instances"] == count
        ipc.call("project.save", path=str(second))
        _, repeated_transforms, repeated_slots = records(second, group_key)
        assert transforms == repeated_transforms and slots == repeated_slots
        ipc.call("project.open", path=str(second))
        assert query()["state"]["linked"]
        assert query()["state"]["instances"] == count
        assert ipc.call("vegetation.scatter", group=group_key, slot=0)["source_id"] == source_id
        print(json.dumps({"result": "PASS", "terrain": terrain,
                          "group": group_key, "source_id": source_id,
                          "fields": redone["fields"],
                          "instances": redone["state"]["instances"]}, indent=2))
    finally:
        # Keep the disposable scene for visual and RTP checks.
        ipc.close()


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, RtIpcError) as exc:
        print("FAIL:", exc, file=sys.stderr)
        sys.exit(1)
