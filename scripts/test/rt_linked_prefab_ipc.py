"""IPC acceptance for linked prefab authoring in a disposable Studio process."""
import argparse
import json
from pathlib import Path
import tempfile
import time

from rt_ipc import PLAYER_PIPE_NAME, RtIpc


CAPTURES = Path(__file__).resolve().parents[2] / "docs/dev/.captures"
TRIANGLE = {"positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "indices": [0, 1, 2]}


def command(client, operation="status", **config):
    return client.call("prefab.linked", operation=operation, config=config)


def member(client, instance, slot):
    row = next(item for item in command(client)["instances"] if item["id"] == instance)
    return next(item for item in row["members"] if item["member"] == slot)


def move(client, record, x):
    client.call("scene.set_transform", name=record["object"], translation=[x, 0, 0])


def check_pose(client, instance, slot, x, override):
    record = member(client, instance, slot)
    assert record["overridden"] is override, record
    actual = client.call("scene.get_transform", name=record["object"])["translation"]
    assert all(abs(a - b) < 1e-4 for a, b in zip(actual, [x, 0, 0])), (actual, x)
    return record


def material_slot(record, slot=0):
    slots = record.get("material_slots")
    assert isinstance(slots, list) and slots, record
    return next(item for item in slots if item["slot"] == slot)


def check_player(path, material):
    player = RtIpc(PLAYER_PIPE_NAME)
    try:
        player.call("project.open", path=str(path))
        for _ in range(80):
            if len(command(player)["instances"]) == 2:
                break
            time.sleep(0.25)
        else:
            raise AssertionError("Player did not load both linked prefab instances")
        linked = member(player, "second", "member_a")
        stored = material_slot(linked)
        assert stored["overridden"] and stored["source_material"] == material, stored
        assert stored["material"] == material, stored
        assert player.call("material.of_object", object_name=linked["object"]) == [material]
    finally:
        player.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", action="store_true",
                        help="also open the saved fixture in an already-running disposable Player")
    args = parser.parse_args()
    CAPTURES.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="linked-prefab-", dir=CAPTURES) as temp:
        path = Path(temp) / "fixture.rtp"
        client = RtIpc()
        try:
            client.call("project.new")
            source_material = client.call("material.create", type="principled",
                                          name="LinkedSource")
            override_material = client.call("material.create", type="principled",
                                            name="LinkedOverride_A")
            other_material = client.call("material.create", type="principled",
                                         name="LinkedOverride_B")
            client.call("blueprint.apply", document={"version": 1, "meshes": [
                dict(TRIANGLE, name="member_a"), dict(TRIANGLE, name="member_b"),
            ]})
            client.call("material.assign", object_name="member_a", material_name=source_material)
            client.call("scene.set_transform", name="member_b", translation=[3, 0, 0])
            command(client, "source_create", id="fixture", names=["member_a", "member_b"])
            command(client, "instantiate", source="fixture", instance="first", offset=[2, 0, 0])
            command(client, "instantiate", source="fixture", instance="second", offset=[10, 0, 0])
            ok, _ = client.try_call("prefab.linked", operation="instantiate",
                                    config={"source": "fixture", "instance": "first"})
            assert not ok and len(command(client)["instances"]) == 2
            a1 = check_pose(client, "first", "member_a", 2, False)
            b1 = check_pose(client, "first", "member_b", 5, False)
            exported = client.call("blueprint.export", names=[b1["object"]])
            assert exported["meshes"][0]["positions"][0] == [5, 0, 0], exported
            a2 = check_pose(client, "second", "member_a", 10, False)
            b2 = check_pose(client, "second", "member_b", 13, False)
            move(client, a1, 4)
            move(client, b1, 6)
            move(client, b2, 14)
            check_pose(client, "first", "member_a", 4, True)
            assert material_slot(a1)["source_material"] == source_material
            ok, _ = client.try_call("prefab.linked", operation="set_material", config={
                "instance": "first", "member": "member_a", "slot": 1, "material": override_material,
            })
            assert not ok
            ok, _ = client.try_call("prefab.linked", operation="set_material", config={
                "instance": "first", "member": "member_a", "slot": 0, "material": "missing",
            })
            assert not ok
            command(client, "set_material", instance="first", member="member_a",
                    slot=0, material=override_material)
            first_material = material_slot(member(client, "first", "member_a"))
            peer_material = material_slot(member(client, "second", "member_a"))
            assert first_material == {
                "slot": 0, "material": override_material,
                "source_material": source_material, "overridden": True,
            }, first_material
            assert peer_material["material"] == source_material
            assert peer_material["overridden"] is False
            command(client, "apply", instance="first")
            check_pose(client, "second", "member_a", 12, False)
            check_pose(client, "second", "member_b", 14, True)
            applied_material = material_slot(member(client, "first", "member_a"))
            assert applied_material["material"] == override_material
            assert applied_material["overridden"] is False, applied_material
            assert client.call("material.of_object", object_name=a2["object"]) == [override_material]
            client.call("undo")
            check_pose(client, "second", "member_a", 10, False)
            check_pose(client, "first", "member_a", 4, True)
            assert material_slot(member(client, "first", "member_a"))["overridden"]
            assert client.call("material.of_object", object_name=a2["object"]) == [source_material]
            client.call("redo")
            check_pose(client, "second", "member_a", 12, False)
            check_pose(client, "first", "member_a", 4, False)
            assert client.call("material.of_object", object_name=a2["object"]) == [override_material]
            move(client, b1, 8)
            command(client, "set_material", instance="first", member="member_a",
                    slot=0, material=other_material)
            command(client, "revert", instance="first", kind="material")
            check_pose(client, "first", "member_b", 8, True)
            reverted_material = material_slot(member(client, "first", "member_a"))
            assert reverted_material["material"] == override_material
            assert reverted_material["overridden"] is False, reverted_material
            command(client, "apply", instance="first")
            check_pose(client, "second", "member_b", 14, True)
            move(client, a2, 21)
            command(client, "unlink", instance="second")
            assert all(row["id"] != "second" for row in command(client)["instances"])
            assert client.call("scene.get_transform", name=a2["object"])["translation"][0] == 21
            client.call("undo")
            check_pose(client, "second", "member_a", 21, True)

            # An explicit choice equal to the current source must survive reload
            # and subsequent source changes.
            command(client, "set_material", instance="second", member="member_a",
                    slot=0, material=override_material)
            client.call("project.save", path=str(path))
            saved = json.loads(path.read_text(encoding="utf-8-sig"))
            assert "fixture" in saved["linked_prefab_sources"]
            assert sum("linked" in item for item in saved["prefab_sources"].values()) == 4
            if args.player:
                check_player(path, override_material)
            client.call("project.new")
            assert command(client)["sources"] == []
            client.call("project.open", path=str(path))
            for _ in range(40):
                if len(command(client)["instances"]) == 2:
                    break
                time.sleep(0.1)
            else:
                raise AssertionError("Linked instances were not restored")
            check_pose(client, "first", "member_a", 4, False)
            check_pose(client, "second", "member_a", 21, True)
            check_pose(client, "second", "member_b", 14, True)
            reloaded_material = material_slot(member(client, "first", "member_a"))
            assert reloaded_material["material"] == override_material
            assert reloaded_material["overridden"] is False, reloaded_material
            assert material_slot(member(client, "second", "member_a"))["overridden"]
            command(client, "set_material", instance="first", member="member_a",
                    slot=0, material=other_material)
            command(client, "apply", instance="first", kind="material")
            preserved = material_slot(member(client, "second", "member_a"))
            assert preserved["material"] == override_material, preserved
            assert preserved["source_material"] == other_material, preserved
            assert preserved["overridden"], preserved
            command(client, "revert", instance="second")
            check_pose(client, "second", "member_a", 12, False)
            check_pose(client, "second", "member_b", 16, False)
            assert client.call("material.of_object", object_name=a2["object"]) == [other_material]
        finally:
            client.try_call("project.new")
            client.close()
    print("PASS linked prefab transforms, material slots, undo/redo and RTP reload")


if __name__ == "__main__":
    main()
