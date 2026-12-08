"""Live Studio acceptance for the Phase 3B blueprint/prefab authoring slice.

Run from a separate terminal while RayTrophi Studio has a disposable scene open:

    python scripts\\test\\rt_blueprint_prefab_ipc.py

The test normally does not save the project. With --roundtrip PATH, it saves and
reopens only the caller-provided fresh disposable RTP path after all checks.
It creates unique temporary mesh names, checks valid authoring and parameter
substitution, verifies invalid requests are atomic, and undoes every successful
authoring operation before returning.
"""
import argparse
import json
import os
import re
import time

from rt_ipc import RtIpc


_PREFAB_SOURCE_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _mesh(name, offset=0.0):
    return {
        "name": name,
        "positions": [
            [offset + 0.0, 0.0, 0.0],
            [offset + 1.0, 0.0, 0.0],
            [offset + 0.0, 1.0, 0.0],
        ],
        "indices": [0, 1, 2],
    }


def _objects(client):
    value = client.call("scene.list_objects")
    if isinstance(value, list):
        return {
            row.get("name") if isinstance(row, dict) else row
            for row in value
        }
    if isinstance(value, dict):
        rows = value.get("objects", value.get("items", []))
        return {
            row.get("name") if isinstance(row, dict) else row
            for row in rows
        }
    raise AssertionError("scene.list_objects returned unexpected data: " + repr(value))


def _refused(client, method, **params):
    ok, result = client.try_call(method, **params)
    assert not ok, "%s unexpectedly succeeded: %s" % (method, json.dumps(result))
    return result


def _assert_prefab_source(client, name, expected):
    info = client.call("scene.object_info", name=name)
    if expected is None:
        assert "prefab_source_id" not in info, info
        return info
    assert _PREFAB_SOURCE_ID.fullmatch(expected), expected
    assert info.get("prefab_source_id") == expected, info
    return info


def _redo_prefab_source(client, name, expected):
    client.call("undo")
    assert name not in _objects(client)
    client.call("redo")
    assert name in _objects(client)
    _assert_prefab_source(client, name, expected)


def _mesh_from(document, name):
    meshes = document.get("meshes", [])
    for mesh in meshes:
        if isinstance(mesh, dict) and mesh.get("name") == name:
            return mesh
    raise AssertionError("mesh %r missing from export: %s" % (name, document))


def _assert_mesh_geometry(actual, expected):
    assert actual.get("name") == expected["name"], (actual, expected)
    assert actual.get("positions") == expected["positions"], (actual, expected)
    assert actual.get("indices") == expected["indices"], (actual, expected)


def _wait(predicate, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        value = predicate()
        if value:
            return value
        time.sleep(0.1)
    raise AssertionError("timed out")


def _press_check(client, suffix, report, scene_before):
    """Plate sinks by press_offset_y while the player stands on it and returns exactly."""
    name = "__phase3b_press_%s" % suffix
    started = False
    try:
        pb = client.call("game.playtest", operation="start")
        started = pb.get("active")
        assert started and pb.get("character_ready"), pb
        feet = client.call("game.input_inject", status_only=True)["position"]
        client.call("prefab.instantiate", id="pressure_plate",
                    arguments={"name": name, "press_offset_y": -0.04, "press_time_s": 0.05})
        client.call("scene.set_transform", name=name, translation=feet)
        base_y = client.call("scene.get_world_transform", name=name)["translation"][1]

        def comp():
            return client.call("game.components", operation="get",
                               config={"entity": name})
        _wait(lambda: '"player_inside": true' in json.dumps(comp()))
        time.sleep(0.4)
        y_in = client.call("scene.get_world_transform", name=name)["translation"][1]
        assert abs((y_in - base_y) + 0.04) < 1e-3, (base_y, y_in)
        report["checks"].append("plate world Y drops by press offset while player inside")

        client.call("game.input_inject", move=[1.0, 0.0], duration_s=1.5)
        _wait(lambda: '"player_inside": false' in json.dumps(comp()), timeout=6.0)
        time.sleep(0.4)
        y_out = client.call("scene.get_world_transform", name=name)["translation"][1]
        assert abs(y_out - base_y) < 1e-5, (base_y, y_out)
        report["checks"].append("plate world Y returns exactly to base after exit")
    finally:
        if started:
            client.call("game.playtest", operation="stop")
        # instantiate (and possibly set_transform) may each be a history entry
        for _ in range(3):
            if name not in _objects(client):
                break
            client.call("undo")
        assert _objects(client) == scene_before, "press test left objects behind"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--press", action="store_true",
                        help="Also run the live pressure-plate test (starts Playtest; needs a "
                             "scene with a ready character controller player).")
    parser.add_argument("--roundtrip", metavar="PATH",
                        help="Save/reopen to this fresh disposable RTP path after all checks.")
    args = parser.parse_args()
    roundtrip_path = os.path.abspath(args.roundtrip) if args.roundtrip else None
    if roundtrip_path and (
        not roundtrip_path.lower().endswith(".rtp") or os.path.lexists(roundtrip_path)
    ):
        parser.error("--roundtrip needs a fresh .rtp path")
    suffix = "%x_%x" % (os.getpid(), int(time.time() * 1000000) & 0xFFFFFF)
    first = "__phase3b_blueprint_%s_a" % suffix
    second = "__phase3b_blueprint_%s_b" % suffix
    collision_stage = "__phase3b_collision_stage_%s" % suffix
    collision_candidate = "__phase3b_collision_candidate_%s" % suffix
    prefab_default = "__phase3b_prefab_default_%s" % suffix
    prefab_custom = "__phase3b_prefab_custom_%s" % suffix
    prefab_library_triangle = "__phase3b_prefab_library_triangle_%s" % suffix

    client = RtIpc()
    successful_operations = 0
    report = {"status": "FAIL", "checks": []}
    baseline = None
    cleanup_error = None
    try:
        baseline = _objects(client)

        document = {
            "version": 1,
            "meshes": [
                _mesh(first),
                _mesh(second, offset=2.0),
                _mesh(collision_stage, offset=4.0),
            ],
        }
        applied = client.call("blueprint.apply", document=document)
        assert applied == {"created": [first, second, collision_stage]}, applied
        successful_operations += 1
        for direct_name in (first, second, collision_stage):
            _assert_prefab_source(client, direct_name, None)
        after_apply = _objects(client)
        assert {first, second, collision_stage} <= after_apply - baseline, (
            applied, baseline, after_apply)
        report["checks"].append("blueprint.apply creates all meshes")

        default_export = client.call("blueprint.export")
        assert default_export.get("version") == 1, default_export
        assert {first, second, collision_stage} <= {
            mesh.get("name") for mesh in default_export.get("meshes", [])
            if isinstance(mesh, dict)
        }, default_export
        _assert_mesh_geometry(_mesh_from(default_export, first), _mesh(first))
        _assert_mesh_geometry(
            _mesh_from(default_export, second), _mesh(second, offset=2.0))
        report["checks"].append("blueprint.export without names returns scene export")

        explicit_export = client.call("blueprint.export", names=[second, first])
        assert explicit_export.get("version") == 1, explicit_export
        assert [mesh.get("name") for mesh in explicit_export["meshes"]] == [
            second, first
        ], explicit_export
        _assert_mesh_geometry(explicit_export["meshes"][0], _mesh(second, offset=2.0))
        _assert_mesh_geometry(explicit_export["meshes"][1], _mesh(first))
        report["checks"].append("blueprint.export preserves explicit name order and geometry")

        empty_export = client.call("blueprint.export", names=[])
        assert empty_export == {"version": 1, "meshes": []}, empty_export
        report["checks"].append("blueprint.export accepts an explicit empty name list")

        missing_name = "__phase3b_missing_export_%s" % suffix
        before_missing_export = _objects(client)
        _refused(client, "blueprint.export", names=[second, missing_name, first])
        assert _objects(client) == before_missing_export
        report["checks"].append("blueprint.export rejects missing names atomically")

        renamed_second = "__phase3b_blueprint_renamed_%s_b" % suffix
        renamed_first = "__phase3b_blueprint_renamed_%s_a" % suffix
        patch_operations = [
            {"op": "test", "path": "/meshes/0/name", "value": second},
            {"op": "replace", "path": "/meshes/0/name", "value": renamed_second},
            {"op": "test", "path": "/meshes/1/name", "value": first},
            {"op": "replace", "path": "/meshes/1/name", "value": renamed_first},
        ]
        patched = client.call(
            "blueprint.patch", document=explicit_export, operations=patch_operations)
        assert patched["version"] == explicit_export["version"], patched
        assert [mesh.get("name") for mesh in patched["meshes"]] == [
            renamed_second, renamed_first
        ], patched
        _assert_mesh_geometry(patched["meshes"][0], _mesh(renamed_second, offset=2.0))
        _assert_mesh_geometry(patched["meshes"][1], _mesh(renamed_first))
        assert client.call("blueprint.export", names=[second, first]) == explicit_export
        assert _objects(client) == after_apply
        report["checks"].append("blueprint.patch applies test and replace detached from scene")

        _refused(
            client,
            "blueprint.patch",
            document=explicit_export,
            operations=[{"op": "replace", "path": "/meshes/99/name", "value": "bad"}],
        )
        _refused(
            client,
            "blueprint.patch",
            document=explicit_export,
            operations=[{"op": "test", "path": "/meshes/0/name", "value": "wrong"}],
        )
        _refused(
            client,
            "blueprint.patch",
            document=explicit_export,
            operations=[{"op": "replace", "path": "/meshes/0/positions", "value": []}],
        )
        assert client.call("blueprint.export", names=[second, first]) == explicit_export
        assert _objects(client) == after_apply
        report["checks"].append(
            "blueprint.patch rejects invalid paths, failed tests, and invalid mesh schemas")

        added_name = "__phase3b_patch_added_%s" % suffix
        copied_name = "__phase3b_patch_copied_%s" % suffix
        operation_export = client.call(
            "blueprint.patch",
            document=explicit_export,
            operations=[
                {"op": "add", "path": "/meshes/-",
                 "value": _mesh(added_name, offset=6.0)},
                {"op": "copy", "from": "/meshes/0", "path": "/meshes/3"},
                {"op": "move", "from": "/meshes/3", "path": "/meshes/2"},
                {"op": "replace", "path": "/meshes/2/name", "value": copied_name},
                {"op": "remove", "path": "/meshes/3"},
            ],
        )
        assert [mesh.get("name") for mesh in operation_export["meshes"]] == [
            second, first, copied_name
        ], operation_export
        _assert_mesh_geometry(
            operation_export["meshes"][2], _mesh(copied_name, offset=2.0))
        assert client.call("blueprint.export", names=[second, first]) == explicit_export
        assert _objects(client) == after_apply
        report["checks"].append("blueprint.patch supports add, copy, move, and remove")

        _refused(
            client,
            "blueprint.patch",
            document=explicit_export,
            operations=[{"op": "add", "path": "/version/key", "value": "bad"}],
        )
        assert client.call("blueprint.export", names=[second, first]) == explicit_export
        assert _objects(client) == after_apply
        report["checks"].append("blueprint.patch rejects primitive parents atomically")

        applied_patch = client.call("blueprint.apply", document=patched)
        assert applied_patch == {"created": [renamed_second, renamed_first]}, applied_patch
        successful_operations += 1
        after_patched_apply = _objects(client)
        assert {renamed_second, renamed_first} <= after_patched_apply - after_apply
        client.call("undo")
        successful_operations -= 1
        assert _objects(client) == after_apply
        report["checks"].append("valid patched document applies and undoes cleanly")

        invalid_name = "__phase3b_invalid_%s" % suffix
        invalid_document = {
            "version": 1,
            "meshes": [_mesh(invalid_name), {
                "name": "__phase3b_invalid_tail_%s" % suffix,
                "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "indices": [0, 1, 9],
            }],
        }
        _refused(client, "blueprint.apply", document=invalid_document)
        assert _objects(client) == after_apply
        report["checks"].append("invalid index is rejected atomically")

        collision_document = {
            "version": 1,
            "meshes": [_mesh(collision_candidate), _mesh(collision_stage)],
        }
        _refused(client, "blueprint.apply", document=collision_document)
        assert _objects(client) == after_apply
        report["checks"].append("name collision is rejected atomically")

        prefab_catalog = client.call("prefab.list")
        assert isinstance(prefab_catalog, dict), prefab_catalog
        prefab_ids = prefab_catalog.get("ids")
        assert isinstance(prefab_ids, list), prefab_catalog
        assert prefab_ids == sorted(prefab_ids), prefab_catalog
        assert {"mesh_triangle", "mesh_quad"} <= set(prefab_ids), prefab_catalog
        report["checks"].append("prefab.list returns sorted built-in IDs")

        library_result = client.call(
            "prefab.instantiate",
            id="mesh_triangle",
            arguments={"name": prefab_library_triangle},
        )
        assert library_result == {"created": [prefab_library_triangle]}, library_result
        successful_operations += 1
        after_library = _objects(client)
        assert prefab_library_triangle in after_library - after_apply, after_library
        _assert_prefab_source(client, prefab_library_triangle, "mesh_triangle")
        library_export = client.call(
            "blueprint.export", names=[prefab_library_triangle])
        library_mesh = _mesh_from(library_export, prefab_library_triangle)
        assert library_mesh.get("positions") == [
            [0, 0, 0], [1, 0, 0], [0, 1, 0]
        ], library_mesh
        assert library_mesh.get("indices") == [0, 1, 2], library_mesh
        client.call("undo")
        successful_operations -= 1
        client.call("redo")
        successful_operations += 1
        _assert_prefab_source(client, prefab_library_triangle, "mesh_triangle")
        client.call("undo")
        successful_operations -= 1
        assert _objects(client) == after_apply
        report["checks"].append(
            "mesh_triangle prefab instantiates exact triangle geometry and undoes cleanly")

        before_invalid_library = _objects(client)
        _refused(
            client,
            "prefab.instantiate",
            id="../mesh_triangle",
            arguments={"name": prefab_library_triangle},
        )
        assert _objects(client) == before_invalid_library
        _refused(
            client,
            "prefab.instantiate",
            id="mesh_missing",
            arguments={"name": prefab_library_triangle},
        )
        assert _objects(client) == before_invalid_library
        _refused(
            client,
            "prefab.instantiate",
            id="mesh_triangle",
            arguments={"name": 42},
        )
        assert _objects(client) == before_invalid_library
        report["checks"].append(
            "invalid library IDs and arguments are rejected atomically")

        prefab = {
            "parameters": {"name": prefab_default},
            "blueprint": {
                "version": 1,
                "meshes": [_mesh({"$param": "name"})],
            },
        }
        default_result = client.call("prefab.instantiate", prefab=prefab,
                                     arguments={})
        assert default_result == {"created": [prefab_default]}, default_result
        successful_operations += 1
        after_default = _objects(client)
        assert prefab_default in after_default - after_apply, after_default
        _assert_prefab_source(client, prefab_default, None)
        client.call("undo")
        successful_operations -= 1
        assert _objects(client) == after_apply
        report["checks"].append("prefab default resolves and is undoable")

        _refused(client, "prefab.instantiate", prefab=prefab,
                 arguments={"unknown": "not-declared"})
        assert _objects(client) == after_apply
        report["checks"].append("unknown prefab argument is rejected atomically")

        _refused(
            client,
            "prefab.instantiate",
            id="mesh_triangle",
            prefab=prefab,
            arguments={"name": prefab_library_triangle},
        )
        assert _objects(client) == after_apply
        report["checks"].append(
            "library ID and inline prefab cannot be supplied together")

        custom_result = client.call(
            "prefab.instantiate", prefab=prefab,
            arguments={"name": prefab_custom})
        assert custom_result == {"created": [prefab_custom]}, custom_result
        successful_operations += 1
        after_prefab = _objects(client)
        assert prefab_custom in after_prefab - after_apply, after_prefab
        _assert_prefab_source(client, prefab_custom, None)
        client.call("undo")
        successful_operations -= 1
        assert _objects(client) == after_apply
        report["checks"].append("prefab argument substitution is exact")

        invalid_inline = {
            "id": "1invalid",
            "parameters": {"name": prefab_custom},
            "blueprint": {
                "version": 1,
                "meshes": [_mesh({"$param": "name"})],
            },
        }
        before_invalid_inline = _objects(client)
        _refused(client, "prefab.instantiate", prefab=invalid_inline,
                 arguments={"name": prefab_custom})
        assert _objects(client) == before_invalid_inline
        report["checks"].append("invalid inline prefab IDs are rejected atomically")

        inline_with_id = {
            "id": "inline_mesh_source",
            "parameters": {"name": prefab_custom},
            "blueprint": {
                "version": 1,
                "meshes": [_mesh({"$param": "name"})],
            },
        }
        explicit_inline = client.call(
            "prefab.instantiate", prefab=inline_with_id,
            arguments={"name": prefab_custom})
        assert explicit_inline == {"created": [prefab_custom]}, explicit_inline
        successful_operations += 1
        _assert_prefab_source(client, prefab_custom, "inline_mesh_source")
        _redo_prefab_source(client, prefab_custom, "inline_mesh_source")
        client.call("undo")
        successful_operations -= 1
        assert _objects(client) == after_apply
        report["checks"].append("inline prefab id is readable and survives redo")

        # Gameplay prefabs: instantiate, components visible, one undo removes them.
        assert {"pressure_plate", "interactive_door", "moving_platform"} <= set(prefab_ids),             prefab_catalog
        expected = {
            "pressure_plate": "trigger_volume",
            "interactive_door": "interactable",
            "moving_platform": "mover",
        }
        for prefab_id, component in expected.items():
            name = "__phase3b_%s_%s" % (prefab_id, suffix)
            result = client.call("prefab.instantiate", id=prefab_id,
                                 arguments={"name": name})
            assert result == {"created": [name]}, result
            successful_operations += 1
            snap = client.call("game.components", operation="get", config={"entity": name})
            assert component in json.dumps(snap), (prefab_id, snap)
            client.call("undo")
            successful_operations -= 1
            assert _objects(client) == after_apply, prefab_id
            report["checks"].append("%s prefab instantiates with %s and undoes" % (
                prefab_id, component))

        if args.press:
            _press_check(client, suffix, report, after_apply)

        if roundtrip_path:
            roundtrip_name = "__phase3b_roundtrip_%s" % suffix
            roundtrip = client.call(
                "prefab.instantiate", id="mesh_triangle",
                arguments={"name": roundtrip_name})
            successful_operations += 1
            assert roundtrip == {"created": [roundtrip_name]}, roundtrip
            client.call("project.save", path=roundtrip_path)
            client.call("project.open", path=roundtrip_path)
            # Opening a project establishes a new history; no old undo count is valid.
            successful_operations = 0
            _assert_prefab_source(client, roundtrip_name, "mesh_triangle")
            for name in (first, second, collision_stage):
                _assert_prefab_source(client, name, None)
            baseline = None
            report["cleanup"] = "reopened disposable RTP remains active"
            report["checks"].append("RTP save/reopen preserves prefab identity and plain meshes")
        report["status"] = "PASS"
    finally:
        try:
            for _ in range(successful_operations):
                client.call("undo")
            if baseline is not None:
                assert _objects(client) == baseline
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
