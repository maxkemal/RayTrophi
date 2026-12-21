"""Read-only IPC smoke checks for the built-in vegetation species catalog.

This test deliberately uses ``save=False`` throughout: it is safe to run against
an open Studio and does not create or mutate project/asset files.
"""

import json
import sys
from pathlib import Path

from rt_ipc import RtIpc, RtIpcError


SPECIES = ("English Oak", "Scots Pine", "Weeping Willow")
STANDALONE_FORMS = ("shrub", "grass", "flower", "fern")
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


def _assert_standalone_schema(client, catalog):
    """Check native recipes, both detail levels and explicit capability rejection."""
    forms = catalog.get("growth_forms")
    assert isinstance(forms, dict), catalog
    assert set(catalog["species"]) == set(forms), catalog
    for form in STANDALONE_FORMS:
        names = [name for name, value in forms.items() if value == form]
        assert len(names) >= {"shrub": 4, "grass": 3, "flower": 4, "fern": 3}[form]
        for species in names:
            schema = client.call("vegetation.parameters", species=species)
            assert schema["species"] == species
            assert schema["growth_form"] == form
            assert "branch_edits" not in schema
            assert "branch_splines" not in schema
            fields = schema.get("parameters")
            assert isinstance(fields, list) and fields, schema
            for field in fields:
                assert isinstance(field, dict), field
                assert isinstance(field.get("name"), str) and field["name"], field
                assert field.get("type") in {
                    "number", "optional_number", "choice", "colour"
                }, field
                assert isinstance(field.get("group"), str), field
                assert "default" in field and "inspector" in field, field
                assert field["inspector"] in {"shape", "material"}, field
            quality = next((field for field in fields if field["name"] == "meshQuality"), None)
            assert quality is not None, (species, schema)
            assert quality["choices"] == ["reference", "scatter"], quality
            assert quality.get("available", quality["choices"]) == quality["choices"]
            assert schema["generator"] == catalog["generators"][species]
            colour = next(f["name"] for f in fields if f["type"] == "colour")
            params = {"seed": 42, colour: "#25a451"}
            full = client.call("vegetation.build", species=species, parameters=params,
                               save=False, preview={})
            assert full["jpeg_hex"].startswith("ffd8") and full["jpeg_hex"].endswith("ffd9")
            assert full["recipe"][colour] == params[colour]
            assert full["stats"]["limbs"] == 0
            restored = client.call("vegetation.build", species=species,
                                   parameters=full["recipe"], save=False)
            assert restored["recipe"] == full["recipe"]
            for key in ("triangles", "vertices", "bounds_min", "bounds_max"):
                assert restored["stats"][key] == full["stats"][key]
            low = client.call("vegetation.build", species=species, save=False,
                              parameters=dict(params, meshQuality="scatter"),
                              preview={"impostor": True, "yaw": 90})
            assert 0 < low["stats"]["triangles"] < full["stats"]["triangles"]
            assert 0 < low["stats"]["mesh_bytes"] < full["stats"]["mesh_bytes"]
            assert low["impostor"]["index"] == 2
            assert low["impostor"]["png_hex"].startswith("89504e470d0a1a0a")
            print(species, "reference/scatter", [
                (r["stats"]["triangles"], r["stats"]["mesh_bytes"], r["stats"]["build_ms"])
                for r in (full, low)
            ])
            for key, value in (("branchSplines", []), ("meshQuality", "game"),
                               (colour, "invalid"), ("seed", True)):
                try:
                    client.call("vegetation.build", species=species,
                                parameters={key: value}, save=False)
                except RtIpcError as error:
                    assert key in str(error), error
                else:
                    raise AssertionError((species, key, value))


def main():
    client = RtIpc()
    try:
        # Catalog discovery must expose the canonical English display names and
        # return the same parameter shape used by vegetation.build.
        catalog = client.call("vegetation.species")
        names = catalog["species"]
        assert names[0] == SPECIES[0] and len(names) == len(set(names)), catalog
        assert set(SPECIES).issubset(names), catalog
        for name in names:
            card = client.call("vegetation.build", species=name, save=False,
                               preview={"yaw": 30.0})
            assert card["recipe"]["species"] == name
            assert card["jpeg_hex"].startswith("ffd8") and card["jpeg_hex"].endswith("ffd9")
            assert "asset" not in card
        _assert_standalone_schema(client, catalog)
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
