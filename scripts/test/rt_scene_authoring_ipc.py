"""Live IPC acceptance for disposable scene mesh authoring and placement.

Run this from a separate terminal while RayTrophi Studio has a disposable
scene open (the script never saves the project)::

    python scripts\\test\\rt_scene_authoring_ipc.py

The fixture creates a flat target and a sloped target, places a source mesh on
both, and undoes every successful edit before returning.  It deliberately
exercises invalid input and name collision paths as atomic refusals.  This is
an acceptance source only; do not run it from the embedded script workspace.
"""
import json
import math
import os
import time

from rt_ipc import RtIpc


def _unit_cross(a, b, c):
    ab = [b[i] - a[i] for i in range(3)]
    ac = [c[i] - a[i] for i in range(3)]
    n = [ab[1] * ac[2] - ab[2] * ac[1],
         ab[2] * ac[0] - ab[0] * ac[2],
         ab[0] * ac[1] - ab[1] * ac[0]]
    length = math.sqrt(sum(value * value for value in n))
    assert length > 1.0e-8, (a, b, c)
    return [value / length for value in n]


def _close_vector(actual, expected, tolerance=1.0e-5):
    assert len(actual) == len(expected), (actual, expected)
    assert all(abs(float(a) - float(b)) <= tolerance
               for a, b in zip(actual, expected)), (actual, expected)


def _objects(client):
    value = client.call("scene.list_objects")
    rows = value if isinstance(value, list) else value.get(
        "objects", value.get("items", []))
    return {row.get("name") if isinstance(row, dict) else row for row in rows}


def _export_mesh(client, name):
    document = client.call("blueprint.export", names=[name])
    meshes = document.get("meshes", [])
    for mesh in meshes:
        if isinstance(mesh, dict) and mesh.get("name") == name:
            return mesh
    raise AssertionError("mesh missing from export: %s" % name)


def _refused(client, method, **params):
    ok, result = client.try_call(method, **params)
    assert not ok, "%s unexpectedly succeeded: %s" % (method, json.dumps(result))
    return result


def _mesh(name, positions, indices, normals=None, uvs=None):
    result = {"name": name, "positions": positions, "indices": indices}
    if normals is not None:
        result["normals"] = normals
    if uvs is not None:
        result["uvs"] = uvs
    return result


def main():
    suffix = "%x_%x" % (os.getpid(), int(time.time() * 1000000) & 0xFFFFFF)
    flat = "__scene_authoring_flat_%s" % suffix
    slope = "__scene_authoring_slope_%s" % suffix
    source = "__scene_authoring_source_%s" % suffix
    client = RtIpc()
    created = []
    placed = 0
    baseline = None
    report = {"status": "FAIL", "checks": []}
    try:
        baseline = _objects(client)
        flat_mesh = _mesh(
            flat,
            [[-2.0, 0.0, -2.0], [2.0, 0.0, -2.0], [2.0, 0.0, 2.0]],
            [0, 1, 2],
        )
        slope_mesh = _mesh(
            slope,
            [[3.0, 0.0, -2.0], [7.0, 2.0, -2.0], [3.0, 0.0, 2.0]],
            [0, 1, 2],
        )
        source_mesh = _mesh(
            source,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [0, 1, 2],
            normals=[[0.0, 1.0, 0.0]] * 3,
            uvs=[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        )

        for mesh in (flat_mesh, slope_mesh, source_mesh):
            result = client.call("scene.create_mesh", **mesh)
            created.append(mesh["name"])
            assert result == {"name": mesh["name"]}, result
        assert {flat, slope, source} <= _objects(client) - baseline
        report["checks"].append("create_mesh accepts flat geometry plus normals and UVs")

        before_invalid = _objects(client)
        _refused(client, "scene.create_mesh", **_mesh(
            "__scene_authoring_bad_index_%s" % suffix,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [0, 1, 4]))
        _refused(client, "scene.create_mesh", **_mesh(
            "__scene_authoring_degenerate_%s" % suffix,
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [0, 1, 2]))
        _refused(client, "scene.create_mesh", **flat_mesh)
        assert _objects(client) == before_invalid
        report["checks"].append(
            "invalid indices, degenerate triangles, and collisions are atomic refusals")

        original = _export_mesh(client, source)
        elevated = client.call(
            "scene.place_on_surface", name=source, origin=[0.0, 5.0, 0.0],
            direction=[0.0, -1.0, 0.0], filter="ground_plane", offset=2.0,
            align_to_normal=False)
        placed += 1
        assert elevated["name"] == source and elevated["object"] == "", elevated
        assert elevated["kind"] == "ground_plane", elevated
        _close_vector(elevated["position"], [0.0, 2.0, 0.0])
        through_source = client.call(
            "scene.place_on_surface", name=source, origin=[0.25, 5.0, 0.1],
            direction=[0.0, -1.0, 0.0], filter="mesh_and_terrain", offset=0.0,
            align_to_normal=False)
        placed += 1
        assert through_source["name"] == source and through_source["object"] == flat, through_source
        assert abs(float(through_source["distance"]) - 5.0) <= 1.0e-5, through_source
        _close_vector(through_source["position"], [0.25, 0.0, 0.1])
        client.call("undo")
        placed -= 1
        client.call("undo")
        placed -= 1
        assert _export_mesh(client, source) == original
        report["checks"].append(
            "ground-plane placement lifts source and excludes it from a ray through the source")

        placed_flat = client.call(
            "scene.place_on_surface", name=source, origin=[0.0, 5.0, -0.5],
            direction=[0.0, -1.0, 0.0], filter="mesh_and_terrain", offset=0.25,
            align_to_normal=True)
        placed += 1
        assert placed_flat["name"] == source and placed_flat["object"] == flat, placed_flat
        assert placed_flat["kind"] == "mesh", placed_flat
        _close_vector(placed_flat["position"], [0.0, 0.25, -0.5])
        _close_vector(placed_flat["normal"], [0.0, 1.0, 0.0])
        assert abs(float(placed_flat["distance"]) - 5.0) <= 1.0e-5, placed_flat
        report["checks"].append("ground placement returns hit, normal, distance, and offset pivot")

        after_flat = _export_mesh(client, source)
        assert after_flat.get("positions") != original.get("positions"), after_flat
        client.call("undo")
        placed -= 1
        assert _export_mesh(client, source).get("positions") == original.get("positions")
        report["checks"].append("undo restores source mesh transform after ground placement")

        placed_slope = client.call(
            "scene.place_on_surface", name=source, origin=[4.0, 5.0, -0.5],
            direction=[0.0, -1.0, 0.0], filter="mesh_and_terrain", offset=0.1,
            align_to_normal=True)
        placed += 1
        assert placed_slope["name"] == source and placed_slope["object"] == slope, placed_slope
        slope_normal = _unit_cross(slope_mesh["positions"][0], slope_mesh["positions"][1],
                                   slope_mesh["positions"][2])
        # Either winding sign is valid, but the source itself must be excluded.
        dot = sum(float(a) * float(b) for a, b in zip(placed_slope["normal"], slope_normal))
        assert abs(abs(dot) - 1.0) <= 1.0e-5, (placed_slope, slope_normal)
        transformed = _export_mesh(client, source)
        actual_normal = _unit_cross(transformed["positions"][0], transformed["positions"][1],
                                    transformed["positions"][2])
        alignment = sum(a * b for a, b in zip(actual_normal, placed_slope["normal"]))
        assert abs(abs(alignment) - 1.0) <= 1.0e-5
        report["checks"].append("sloped placement aligns exported triangle to returned surface normal")

        before_invalid_place = _export_mesh(client, source)
        _refused(client, "scene.place_on_surface", name=source, origin=[0.0, 5.0, 0.0],
                 direction=[0.0, 0.0, 0.0])
        _refused(client, "scene.place_on_surface", name=source, origin=[0.0, 5.0, 0.0],
                 direction=[0.0, 1.0, 0.0])
        assert _export_mesh(client, source) == before_invalid_place
        report["checks"].append("zero direction and no-hit placement preserve geometry")
        report["status"] = "PASS"
    finally:
        cleanup_errors = []
        try:
            while placed:
                client.call("undo")
                placed -= 1
            while created:
                client.call("undo")
                created.pop()
            if baseline is not None and _objects(client) != baseline:
                cleanup_errors.append("scene objects did not return to baseline")
        except Exception as exc:  # report cleanup without hiding acceptance result
            cleanup_errors.append(str(exc))
        client.close()
        if cleanup_errors:
            report["cleanup_errors"] = cleanup_errors
            report["status"] = "FAIL"
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
