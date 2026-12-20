"""Read-only IPC smoke checks for the built-in vegetation species catalog.

This test deliberately uses ``save=False`` throughout: it is safe to run against
an open Studio and does not create or mutate project/asset files.
"""

import json
import sys
from pathlib import Path

from rt_ipc import RtIpc, RtIpcError


SPECIES = ("English Oak", "Scots Pine", "Weeping Willow")
FIXTURE_NAMES = {
    "English Oak": "oak_seed1.summary.json",
    "Scots Pine": "pine_seed1.summary.json",
    "Weeping Willow": "willow_seed1.summary.json",
}


def _fixture_stats(species):
    path = Path(__file__).resolve().parents[2] / "tests" / "vegetation_fixtures" / FIXTURE_NAMES[species]
    summary = json.loads(path.read_text(encoding="utf-8"))
    geometry = summary["geometry"]
    triangles = geometry["bark"]["triangles"] + geometry["leaf"]["triangles"]
    return triangles, summary["leaves"]


def _assert_preview(result, species, seed):
    assert isinstance(result, dict)
    assert result.get("jpeg_hex", "").startswith("ffd8")
    assert result["jpeg_hex"].endswith("ffd9")
    assert result["recipe"]["species"] == species
    assert result["recipe"]["seed"] == seed
    assert result["stats"]["triangles"] == _fixture_stats(species)[0]
    assert result["stats"]["leaves"] == _fixture_stats(species)[1]
    assert result["preview_ms"] >= 0
    assert "asset" not in result


def _expect_invalid(client, **params):
    try:
        client.call("vegetation.build", **params)
    except RtIpcError as error:
        assert "species" in str(error).lower(), error
    else:
        raise AssertionError("accepted invalid vegetation species")


def main():
    client = RtIpc()
    try:
        # Catalog discovery must expose the canonical English display names and
        # return the same parameter shape used by vegetation.build.
        catalog = client.call("vegetation.species")
        names = catalog["species"]
        assert names[0] == SPECIES[0] and len(names) == len(set(names)), catalog
        assert set(SPECIES).issubset(names), catalog
        for species in SPECIES:
            params = client.call("vegetation.parameters", species=species)
            assert isinstance(params, dict)
            assert params["species"] == species
            defaults = {f["name"]: f["default"] for f in params["parameters"]}
            assert defaults["height"] == dict(zip(SPECIES, (10, 15, 11)))[species]

        results = {}
        for species in SPECIES:
            result = client.call(
                "vegetation.build",
                species=species,
                parameters={"seed": 1},
                save=False,
                preview={},
            )
            _assert_preview(result, species, 1)
            results[species] = result

        # A/B accepts a different catalog species and keeps both recipes and
        # stats independent; this catches accidental hard-coded Oak previews.
        pair = client.call(
            "vegetation.build",
            species="English Oak",
            parameters={"seed": 1},
            save=False,
            preview={
                "reference": {
                    "species": "Scots Pine",
                    "parameters": {"seed": 1},
                }
            },
        )
        _assert_preview(pair, "English Oak", 1)
        _assert_preview(pair["reference"], "Scots Pine", 1)
        assert pair["jpeg_hex"] == results["English Oak"]["jpeg_hex"]
        assert pair["reference"]["jpeg_hex"] == results["Scots Pine"]["jpeg_hex"]
        assert pair["stats"]["triangles"] != pair["reference"]["stats"]["triangles"]
        assert pair["stats"]["leaves"] != pair["reference"]["stats"]["leaves"]

        _expect_invalid(
            client,
            species="Not A Catalog Tree",
            parameters={"seed": 1},
            save=False,
        )
    finally:
        client.close()
    print("VEGETATION CATALOG IPC PASSED")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: test_vegetation_catalog.py")
    main()
