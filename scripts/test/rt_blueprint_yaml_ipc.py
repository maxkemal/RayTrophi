"""Live Studio acceptance for WorldBlueprint / prefab YAML authoring.

Run from a separate terminal while RayTrophi Studio has a disposable scene open:

    python scripts\\test\\rt_blueprint_yaml_ipc.py

The test never saves the project. It creates unique mesh names, checks that
blueprint.from_yaml equals the JSON equivalent, that blueprint.apply with
document_yaml creates the mesh and one undo removes it, that malformed YAML is
refused with a line:column message while Studio stays alive, and that the
bundled YAML library prefab (mesh_quad_yaml) instantiates. Every successful
mutation is undone before returning.
"""
import argparse
import json
import os
import re
import time

from rt_ipc import RtIpc


_PREFAB_SOURCE_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _objects(client):
    value = client.call("scene.list_objects")
    rows = value
    if isinstance(value, dict):
        rows = value.get("objects", value.get("items", []))
    return {row.get("name") if isinstance(row, dict) else row for row in rows}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    suffix = "%x_%x" % (os.getpid(), int(time.time() * 1000000) & 0xFFFFFF)
    tri = "__yaml_tri_%s" % suffix
    quad = "__yaml_quad_%s" % suffix
    client = RtIpc()
    report = {"status": "FAIL", "checks": []}
    mutations = 0
    baseline = None
    try:
        baseline = _objects(client)

        yaml_doc = (
            "# triangle authored as YAML\n"
            "version: 1\n"
            "meshes:\n"
            "  - name: %s\n"
            "    positions:\n"
            "      - [0, 0, 0]\n"
            "      - [1.5, 0, 0]\n"
            "      - [0, 1, 0]\n"
            "    indices: [0, 1, 2]  # one triangle\n"
            "    uvs: [[0, 0], [1, 0], [0, 1]]\n"
        ) % tri
        json_doc = {
            "version": 1,
            "meshes": [{
                "name": tri,
                "positions": [[0, 0, 0], [1.5, 0, 0], [0, 1, 0]],
                "indices": [0, 1, 2],
                "uvs": [[0, 0], [1, 0], [0, 1]],
            }],
        }

        converted = client.call("blueprint.from_yaml", yaml=yaml_doc)
        assert converted == json_doc, (converted, json_doc)
        report["checks"].append("from_yaml equals the JSON equivalent")

        # Scalar typing and quoting round trip.
        typed = client.call(
            "blueprint.from_yaml",
            yaml='a: 1\nb: 2.5e1\nc: "007"\nd: [true, null, ~, x]\ne: {$param: name}\n'
                 "f: 'it''s'\n")
        assert typed == {"a": 1, "b": 25.0, "c": "007", "d": [True, None, None, "x"],
                         "e": {"$param": "name"}, "f": "it's"}, typed
        report["checks"].append("scalar typing, quoting and $param keys convert correctly")

        both = _refused(client, "blueprint.apply", document=json_doc, document_yaml=yaml_doc)
        assert "only one" in both, both
        neither = _refused(client, "blueprint.apply")
        assert "exactly one" in neither, neither
        assert _objects(client) == baseline
        report["checks"].append("apply requires exactly one of document / document_yaml")

        applied = client.call("blueprint.apply", document_yaml=yaml_doc)
        assert applied == {"created": [tri]}, applied
        mutations += 1
        assert tri in _objects(client)
        _assert_prefab_source(client, tri, None)
        exported = client.call("blueprint.export", names=[tri])
        mesh = exported["meshes"][0]
        assert mesh["positions"] == json_doc["meshes"][0]["positions"], mesh
        assert mesh["indices"] == [0, 1, 2], mesh
        client.call("undo")
        mutations -= 1
        assert tri not in _objects(client)
        assert _objects(client) == baseline
        report["checks"].append("apply via document_yaml creates the mesh; one undo removes it")

        patched = client.call(
            "blueprint.patch", document_yaml=yaml_doc,
            operations=[{"op": "replace", "path": "/meshes/0/name", "value": quad}])
        assert patched["meshes"][0]["name"] == quad, patched
        assert _objects(client) == baseline
        report["checks"].append("patch accepts document_yaml and does not touch the scene")

        malformed = [
            ("tab indentation", "version: 1\nmeshes:\n\t- name: x\n", r"line 3:1"),
            ("alias", "version: 1\nmeshes: *x\n", r"line 2:9"),
            ("anchor", "version: &a 1\n", r"line 1:10"),
            ("duplicate key", "version: 1\nversion: 2\n", r"line 2:1"),
            ("unterminated quote", "version: 1\nname: \"open\n", r"line 2:7"),
        ]
        for label, text, where in malformed:
            message = _refused(client, "blueprint.apply", document_yaml=text)
            assert re.search(r"YAML line \d+:\d+", message), (label, message)
            assert re.search(where, message), (label, message)
            from_yaml = _refused(client, "blueprint.from_yaml", yaml=text)
            assert re.search(where, from_yaml), (label, from_yaml)
            assert _objects(client) == baseline, label
        report["checks"].append("malformed YAML refused with line:column; Studio stays alive")

        ids = client.call("prefab.list")["ids"]
        assert "mesh_quad_yaml" in ids and ids == sorted(set(ids)), ids
        report["checks"].append("prefab.list includes the YAML library prefab")

        inline = client.call(
            "prefab.instantiate",
            prefab_yaml=(
                "parameters: {name: Marker}\n"
                "blueprint:\n"
                "  version: 1\n"
                "  meshes:\n"
                "    - name: {$param: name}\n"
                "      positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0]]\n"
                "      indices: [0, 1, 2]\n"),
            arguments={"name": tri})
        assert inline == {"created": [tri]}, inline
        mutations += 1
        _assert_prefab_source(client, tri, None)
        client.call("undo")
        mutations -= 1
        assert _objects(client) == baseline
        _refused(client, "prefab.instantiate", id="mesh_quad_yaml", prefab_yaml="a: 1\n")
        report["checks"].append("inline prefab_yaml instantiates; id+prefab_yaml is refused")

        explicit_inline = client.call(
            "prefab.instantiate",
            prefab_yaml=(
                "id: yaml_inline_source\n"
                "parameters: {name: Marker}\n"
                "blueprint:\n"
                "  version: 1\n"
                "  meshes:\n"
                "    - name: {$param: name}\n"
                "      positions: [[0, 0, 0], [1, 0, 0], [0, 1, 0]]\n"
                "      indices: [0, 1, 2]\n"),
            arguments={"name": tri})
        assert explicit_inline == {"created": [tri]}, explicit_inline
        mutations += 1
        _assert_prefab_source(client, tri, "yaml_inline_source")
        client.call("undo")
        mutations -= 1
        client.call("redo")
        mutations += 1
        _assert_prefab_source(client, tri, "yaml_inline_source")
        client.call("undo")
        mutations -= 1
        assert _objects(client) == baseline
        report["checks"].append("inline YAML prefab id is readable and survives redo")

        created = client.call("prefab.instantiate", id="mesh_quad_yaml",
                              arguments={"name": quad, "size": 2})
        assert created == {"created": [quad]}, created
        mutations += 1
        _assert_prefab_source(client, quad, "mesh_quad_yaml")
        mesh = client.call("blueprint.export", names=[quad])["meshes"][0]
        assert mesh["positions"][2] == [2, 2, 0] or mesh["positions"][2] == [2.0, 2.0, 0.0], mesh
        client.call("undo")
        mutations -= 1
        client.call("redo")
        mutations += 1
        _assert_prefab_source(client, quad, "mesh_quad_yaml")
        client.call("undo")
        mutations -= 1
        assert _objects(client) == baseline
        report["checks"].append("YAML library prefab mesh_quad_yaml instantiates with arguments")

        report["status"] = "PASS"
    finally:
        cleanup_error = None
        try:
            # Undo anything a failed assertion left behind.
            for _ in range(mutations):
                client.call("undo")
            if baseline is not None:
                leftover = _objects(client) - baseline
                if leftover:
                    cleanup_error = "objects left behind: %s" % sorted(leftover)
        except Exception as exc:  # report, do not mask the original failure
            cleanup_error = "cleanup failed: %s" % exc
        if cleanup_error:
            report["status"] = "FAIL"
            report["cleanup_error"] = cleanup_error
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
