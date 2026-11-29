"""Live Studio acceptance for atomic authoring IPC batches (version 2).

Run from a separate terminal while RayTrophi Studio has a disposable scene open:

    python scripts\\test\\rt_atomic_batch_v2_ipc.py

The v2 batch contract is intentionally narrower than the legacy ``batch``
method: it accepts only the four authoring calls below, resolves whole-field
references to earlier results, and commits all mutations as one undo step.
This test does not save the project.
"""
import json
import os
import time

from rt_ipc import RtIpc


def _mesh(name):
    return {
        "name": name,
        "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0]],
        "indices": [0, 1, 2],
    }


def _batch(client, calls):
    result = client.call("batch", version=2, calls=calls)
    assert isinstance(result, list), result
    assert all(isinstance(item, dict) and "result" in item for item in result), result
    return result


def _refused_batch(client, calls):
    ok, result = client.try_call("batch", version=2, calls=calls)
    assert not ok, "invalid v2 batch unexpectedly succeeded: %s" % json.dumps(result)
    return result


def main():
    suffix = "%x_%x" % (os.getpid(), int(time.time() * 1000000) & 0xFFFFFF)
    primitive = "__batch_v2_primitive_%s" % suffix
    blueprint = "__batch_v2_blueprint_%s" % suffix
    prefab = "__batch_v2_prefab_%s" % suffix
    legacy = "__batch_v2_legacy_%s" % suffix
    redo_name = "__batch_v2_redo_%s" % suffix
    baseline = None
    client = RtIpc()
    undo_steps = 0
    report = {"status": "FAIL", "checks": []}
    cleanup_error = None
    try:
        baseline = client.call("scene.list_objects")

        success = _batch(client, [
            {"method": "scene.add_primitive",
             "params": {"type": "cube", "name": primitive, "size": 0.25}},
            {"method": "scene.object_exists", "params": {"name": "$1.name"}},
        ])
        assert success[0]["result"] == {"name": primitive}, success
        assert success[1]["result"] is True, success
        undo_steps += 1
        report["checks"].append("v2 returns result envelopes and resolves $1.name")

        client.call("undo")
        undo_steps -= 1
        assert client.call("scene.object_exists", name=primitive) is False
        client.call("redo")
        undo_steps += 1
        assert client.call("scene.object_exists", name=primitive) is True
        report["checks"].append("one v2 mutation is one undo/redo step")

        tracked = primitive + "_tracked"
        receipt = client.call("batch", version=2, ai_title="Create test mesh", calls=[
            {"method": "scene.create_mesh", "params": _mesh(tracked)},
            {"method": "scene.object_exists", "params": {"name": tracked}},
        ])
        undo_steps += 1
        transaction = receipt["transaction_id"]
        assert isinstance(transaction, str) and transaction, receipt
        assert receipt["ai_summary"] == {
            "title": "Create test mesh",
            "calls_by_method": {"scene.create_mesh": 1, "scene.object_exists": 1},
        }, receipt
        client.call("scene.add_primitive", type="cube", name=redo_name, size=0.2)
        undo_steps += 1
        ok, _ = client.try_call("undo", transaction_id=transaction)
        assert not ok and client.call("scene.object_exists", name=redo_name)
        client.call("undo")
        undo_steps -= 1
        client.call("undo", transaction_id=transaction)
        undo_steps -= 1
        assert not client.call("scene.object_exists", name=tracked)
        client.call("redo")
        undo_steps += 1
        assert client.call("scene.object_exists", name=tracked)
        client.call("undo", transaction_id=transaction)
        undo_steps -= 1
        read_receipt = client.call("batch", version=2, ai_title="Read test mesh", calls=[
            {"method": "scene.object_exists", "params": {"name": tracked}},
        ])
        assert read_receipt == {"results": [{"result": False}], "transaction_id": None}
        invalid_title, _ = client.try_call(
            "batch", version=2, ai_title="Invalid\nTitle", calls=[
                {"method": "scene.create_mesh", "params": _mesh(tracked)},
            ],
        )
        assert not invalid_title and not client.call("scene.object_exists", name=tracked)
        report["checks"].append("AI summary is emitted only for a committed, labelled edit")
        report["checks"].append("transaction IDs survive redo and refuse to undo newer edits")

        blueprint_batch = _batch(client, [
            {"method": "blueprint.apply",
             "params": {"document": {"version": 1,
                                      "meshes": [_mesh(blueprint)]}}},
            {"method": "scene.object_exists",
             "params": {"name": "$1.created.0"}},
        ])
        assert blueprint_batch[0]["result"] == {"created": [blueprint]}, blueprint_batch
        assert blueprint_batch[1]["result"] is True, blueprint_batch
        undo_steps += 1
        client.call("undo")
        undo_steps -= 1
        assert client.call("scene.object_exists", name=blueprint) is False
        report["checks"].append("blueprint.apply supports $1.created.0 references")

        prefab_batch = _batch(client, [
            {"method": "prefab.instantiate",
             "params": {"id": "mesh_triangle",
                         "arguments": {"name": prefab}}},
            {"method": "scene.object_exists", "params": {"name": "$1.created.0"}},
        ])
        assert prefab_batch[0]["result"] == {"created": [prefab]}, prefab_batch
        assert prefab_batch[1]["result"] is True, prefab_batch
        undo_steps += 1
        client.call("undo")
        undo_steps -= 1
        assert client.call("scene.object_exists", name=prefab) is False
        report["checks"].append("prefab.instantiate supports $1.created.0 references")

        legacy_batch = client.call("batch", calls=[
            {"method": "scene.object_exists", "params": {"name": primitive}},
            {"method": "scene.object_exists", "params": {"name": prefab}},
        ])
        assert isinstance(legacy_batch, list), legacy_batch
        assert [item["result"] for item in legacy_batch] == [True, False], legacy_batch
        report["checks"].append("legacy batch remains available and unchanged")

        # Establish a redo entry, then prove a failed batch does not consume it.
        client.call("scene.add_primitive", type="cube", name=redo_name, size=0.2)
        undo_steps += 1
        client.call("undo")
        undo_steps -= 1
        assert client.call("scene.object_exists", name=redo_name) is False
        _refused_batch(client, [
            {"method": "scene.add_primitive",
             "params": {"type": "cube", "name": legacy, "size": 0.2}},
            {"method": "scene.object_exists", "params": {"name": "$0.name"}},
        ])
        assert client.call("scene.object_exists", name=legacy) is False
        client.call("redo")
        undo_steps += 1
        assert client.call("scene.object_exists", name=redo_name) is True
        report["checks"].append("mid-batch failure is atomic and preserves redo history")

        before_invalid = client.call("scene.object_exists", name=legacy)
        _refused_batch(client, [
            {"method": "scene.object_exists", "params": {"name": "$1.name"}},
        ])
        assert client.call("scene.object_exists", name=legacy) == before_invalid
        literal_reference = _batch(client, [
            {"method": "scene.object_exists",
             "params": {"name": "prefix-$1.name"}},
        ])
        assert literal_reference[0]["result"] is False, literal_reference
        _refused_batch(client, [
            {"method": "scene.object_exists",
             "params": {"name": {"value": "$1.name"}}},
        ])
        _refused_batch(client, [
            {"method": "scene.list_objects", "params": {}},
        ])
        assert client.call("scene.object_exists", name=legacy) == before_invalid
        report["checks"].append("invalid, nested, and unsupported references/methods reject")

        undo_before_reads = client.call("undo_description")
        redo_before_reads = client.call("redo_description")
        read_calls = [
            {"method": "scene.object_exists", "params": {"name": primitive}}
            for _ in range(512)
        ]
        read_batch = _batch(client, read_calls)
        assert len(read_batch) == 512, len(read_batch)
        assert all(item["result"] is True for item in read_batch), read_batch[:2]
        assert client.call("undo_description") == undo_before_reads
        assert client.call("redo_description") == redo_before_reads
        report["checks"].append("512 read calls succeed without changing undo/redo descriptions")

        _refused_batch(client, read_calls + [
            {"method": "scene.object_exists", "params": {"name": primitive}}
        ])
        assert client.call("undo_description") == undo_before_reads
        assert client.call("redo_description") == redo_before_reads
        report["checks"].append("513 calls are rejected")
        report["status"] = "PASS"
    finally:
        try:
            for _ in range(undo_steps):
                client.call("undo")
            if baseline is not None:
                assert client.call("scene.list_objects") == baseline
                report["cleanup"] = "undo restored disposable scene"
        except Exception as error:
            cleanup_error = error
            report["cleanup_error"] = str(error)
        client.close()
    if cleanup_error is not None:
        raise RuntimeError("acceptance cleanup failed: %s" % cleanup_error)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
