"""Read-only Studio IPC checks for guide snapshots and native landscape meshes."""
import json
from math import isclose
from pathlib import Path

from rt_ipc import RtIpc, RtIpcError


def rejected(client, method, field, **params):
    try:
        client.call(method, **params)
    except RtIpcError as exc:
        assert field in str(exc), exc
        return
    raise AssertionError((method, params))


def check_guides(client):
    root = Path(__file__).resolve().parents[2]
    source = root / "tests/vegetation_fixtures/path_refs/54/reference_paths.json"
    for row in json.loads(source.read_text(encoding="utf8"))["paths"]:
        # The gap case has its own input-segment limit. The Studio step controls
        # resampling, so its value cannot express this separate fixture policy.
        if not row["expectedAccepted"]:
            assert row["id"] == "gap_reject"
            continue
        points = row["points"]
        if row["closed"]:
            points = points + [points[0]]
        ivy = row["id"] in {"vertical_wall", "corner_wrap"}
        sampled = client.call("vegetation.path", points=points, normal=row["normal"],
                              species="Climbing Ivy" if ivy else "Boxwood Hedge",
                              step=row["spacingMeters"])
        assert isclose(sampled["length"], row["totalLengthMeters"], abs_tol=.0002), row["id"]
        for point, expected in ((0, row["startPoint"]), (-1, row["endPoint"])):
            for i, world in enumerate(expected):
                actual = sampled["position"][i] + sampled["path"][point][i]
                assert isclose(world, actual, abs_tol=.0001), row["id"]


def check_rows(client):
    for name in ("Privet Hedgerow", "Wild Rose Hedgerow", "Mixed Border"):
        guide = client.call("vegetation.path", species=name,
                            points=[[1, 0, 2], [3, .1, 2], [3, .3, 4]])
        params = dict(path=guide["path"], seed=7, variation=.12, scatterWidth=.05,
                      spacing=.7, tint="#cdf1ee")
        if name == "Mixed Border":
            params.update(plant1="Daisy", plant2="Lavender", plant3="Short Meadow")
        else:
            params.update(width=1.1, height=1.4)
        def build(values):
            return client.call("vegetation.build", species=name, parameters=values,
                               save=False, preview={})
        full = build(params)
        assert full["jpeg_hex"].startswith("ffd8")
        restored = build(full["recipe"])
        assert restored["recipe"] == full["recipe"]
        for key in ("bounds_min", "bounds_max", "triangles", "vertices"):
            assert restored["stats"][key] == full["stats"][key]
        low = build(dict(params, meshQuality="scatter"))
        assert 0 < low["stats"]["triangles"] < full["stats"]["triangles"]
        if name == "Mixed Border":
            grass = build(dict(params, plant1="Flat Lawn", plant2="Sparse Tall"))
            assert grass["stats"]["triangles"] != full["stats"]["triangles"]
    rejected(client, "vegetation.build", "plant1", species="Mixed Border",
             parameters=dict(plant1="Mixed Border"), save=False)
    rejected(client, "vegetation.build", "spacing", species="Mixed Border",
             parameters=dict(path=[[0, 0, 0], [20, 0, 0]], spacing=.12), save=False)
    rejected(client, "vegetation.path", "projection", species="Mixed Border",
             points=[[0, 0, 0], [1, 0, 0]], projection="follow")
    rejected(client, "vegetation.path", "projection", species="Climbing Ivy",
             points=[[0, 0, 0], [0, 1, 0]], projection="follow",
             target="__missing_vegetation_support__")


def main():
    client = RtIpc()
    try:
        ivy = "Climbing Ivy"
        hedge = "Boxwood Hedge"
        names = client.call("vegetation.species", category="landscape")["species"]
        assert {ivy, hedge} <= set(names)
        check_guides(client)
        check_rows(client)
        for species, points, length in (
            (ivy, [[3, 2, 1], [3, 4, 1], [4, 4, 1]], 3),
            (hedge, [[3, 2, 1], [5, 2, 1], [5, 2, 3]], 4),
            (hedge, [[3, 2, 1], [5, 2, 1], [5, 2, 3], [3, 2, 3], [3, 2, 1]], 8),
        ):
            snap = client.call("vegetation.path", species=species, points=points, step=.25)
            assert snap["position"] == points[0]
            assert snap["path"][0][:3] == [0, 0, 0]
            assert snap["count"] == len(snap["path"]) == 4 * length + 1
            assert isclose(snap["length"], length)
            assert all(p[3:] == ([0, 0, 1] if species == ivy else [0, 1, 0])
                       for p in snap["path"])
            params = dict(seed=42, path=snap["path"])
            full = client.call("vegetation.build", species=species, parameters=params,
                               save=False, preview={})
            assert full["jpeg_hex"].startswith("ffd8")
            assert full["recipe"]["path"] == snap["path"]
            again = client.call("vegetation.build", species=species,
                                parameters=full["recipe"], save=False)
            for key in ("triangles", "vertices", "bounds_min", "bounds_max"):
                assert full["stats"][key] == again["stats"][key]
            low = client.call("vegetation.build", species=species, save=False,
                              parameters=dict(params, meshQuality="scatter"))
            assert 0 < low["stats"]["triangles"] < full["stats"]["triangles"]
            print(species, length, full["stats"]["triangles"], low["stats"]["triangles"])
        for field, override in (
            ("points", dict(spline="ambiguous")),
            ("path", dict(points=[[0, 0, 0]] * 2)),
            ("step", dict(step=.001)),
            ("step", dict(points=[[0, 0, 0], [90, 0, 0]], step=.1)),
            ("normal", dict(normal=[0, 0, 0])),
            ("projection", dict(projection="plane")),
            ("target", dict(target="Wall")),
        ):
            request = dict(species=hedge, points=[[0, 0, 0], [1, 0, 0]])
            request.update(override)
            rejected(client, "vegetation.path", field, **request)
        for path in ([], [[0, 0, 0], [0, 1, 0]], [[0, 0, 0], [1, 0, "x"]],
                     [[0, 0, 0], [1, 0, 0, 0, 0, 0]]):
            rejected(client, "vegetation.build", "path", species=hedge, save=False,
                     parameters=dict(path=path))
        rejected(client, "vegetation.build", "spacing", species=hedge, save=False,
                 parameters=dict(path=[[0, 0, 0], [99, 0, 0]], spacing=.03))
    finally:
        client.close()


if __name__ == "__main__":
    main()
