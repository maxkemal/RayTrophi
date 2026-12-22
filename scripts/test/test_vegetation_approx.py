"""Read-only IPC acceptance checks for the selected approximate plant presets.

The source fixtures describe the upstream plant and the local approximation.  This
test intentionally exercises only the IDs in ``scripts/vegetation/approx_ids.json``
so a later integration batch can be reviewed without making the test depend on the
entire upstream catalog.
"""

import json
import re
import sys
from pathlib import Path

from rt_ipc import RtIpc


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_ROOT = ROOT / "tests" / "vegetation_fixtures" / "ag34_45"
APPROX_ID_PATH = ROOT / "scripts" / "vegetation" / "approx_ids.json"
APPROX_BATCHES = ("35", "36", "37", "38", "39")
COLOUR = re.compile(r"^#[0-9a-fA-F]{6}$")
EPSILON = 1e-5


def _load_ids():
    payload = json.loads(APPROX_ID_PATH.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("sourceIds", payload.get("source_ids"))
    if not isinstance(payload, list) or not payload:
        raise AssertionError("approx_ids.json must contain a non-empty integer array")
    if not all(isinstance(value, int) and not isinstance(value, bool) for value in payload):
        raise AssertionError("approx_ids.json source IDs must be integers")
    if len(payload) != len(set(payload)):
        raise AssertionError("approx_ids.json contains duplicate source IDs")
    return set(payload)


def _load_approx_rows(source_ids):
    rows = {}
    for batch in APPROX_BATCHES:
        path = FIXTURE_ROOT / batch / "approx_presets.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            source_id = row.get("sourceId")
            if source_id in source_ids:
                if source_id in rows:
                    raise AssertionError(f"duplicate approximation fixture sourceId {source_id}")
                rows[source_id] = row
    missing = source_ids - set(rows)
    assert not missing, f"approximation IDs missing from 35..39 fixtures: {sorted(missing)}"
    return rows


def _load_entry_metadata(source_ids):
    metadata = {}
    for batch in APPROX_BATCHES:
        path = FIXTURE_ROOT / batch / "entries.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            source_id = row.get("sourceId")
            if source_id in source_ids:
                metadata[source_id] = row
    missing = source_ids - set(metadata)
    assert not missing, f"approximation metadata missing source IDs: {sorted(missing)}"
    return metadata


def _fields_by_name(schema):
    fields = schema.get("parameters")
    assert isinstance(fields, list) and fields, schema
    result = {}
    for field in fields:
        assert isinstance(field, dict), field
        name = field.get("name")
        assert isinstance(name, str) and name, field
        assert name not in result, (schema["species"], name)
        assert field.get("type") in {"number", "optional_number", "choice", "colour"}, field
        assert "default" in field and "inspector" in field, field
        result[name] = field
    return result


def _assert_parameter_schema(schema, row):
    fields = _fields_by_name(schema)
    values = row["parameters"]
    assert isinstance(values, dict) and values, row
    assert "meshQuality" in fields and fields["meshQuality"]["type"] == "choice", fields
    assert fields["meshQuality"].get("choices") == ["reference", "scatter"], fields["meshQuality"]
    for name, value in values.items():
        assert name in fields, (schema["species"], name)
        field = fields[name]
        if field["type"] == "colour":
            assert isinstance(value, str) and COLOUR.fullmatch(value), (name, value)
            continue
        assert field["type"] in {"number", "optional_number"}, (name, field)
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (name, value)
        if "min" in field:
            assert value >= field["min"] - EPSILON, (schema["species"], name, value, field)
        if "max" in field:
            assert value <= field["max"] + EPSILON, (schema["species"], name, value, field)
        if field.get("integer"):
            assert abs(value - round(value)) <= EPSILON, (name, value)
    return fields


def _assert_result(result, species, recipe=None):
    assert isinstance(result, dict)
    assert "asset" not in result
    assert result["recipe"]["species"] == species
    assert result["stats"]["triangles"] > 0
    assert result["stats"]["mesh_bytes"] > 0
    assert result.get("jpeg_hex", "").startswith("ffd8")
    assert result.get("jpeg_hex", "").endswith("ffd9")
    if recipe is not None:
        assert result["recipe"] == recipe


def _assert_protected_species(client):
    for name, category in (("Daisy", "flower"), ("Lady Fern", "fern")):
        result = client.call("vegetation.species", search=name, category=category, sort="name")
        assert name in result["species"], (name, result)
        assert "mapping" not in result["details"][name], (name, result)


def main():
    if sys.argv[1:]:
        raise SystemExit("Usage: test_vegetation_approx.py")
    source_ids = _load_ids()
    rows = _load_approx_rows(source_ids)
    metadata = _load_entry_metadata(source_ids)
    client = RtIpc()
    try:
        catalog = client.call("vegetation.species")
        assert isinstance(catalog.get("species"), list)
        _assert_protected_species(client)
        for source_id in sorted(source_ids):
            row = rows[source_id]
            entry = metadata[source_id]
            species = f"{row['displayName']} (Approx)"
            assert species in catalog["species"], (source_id, species)
            details = catalog["details"][species]
            assert details.get("mapping") == "approx", (species, details)
            assert details.get("source_id") == source_id, (species, details)
            assert details.get("base_species") == row["baseSpecies"], (species, details)
            assert details.get("botanical_name") == entry.get("botanicalName"), (species, details)
            assert isinstance(details.get("limitations"), list) and details["limitations"], details
            search = client.call("vegetation.species", search=row["displayName"])
            assert species in search["species"], (species, search)

            schema = client.call("vegetation.parameters", species=species)
            assert schema["species"] == species
            assert schema["growth_form"] == entry["kind"]
            fields = _assert_parameter_schema(schema, row)
            for key, value in row["parameters"].items():
                default = fields[key]["default"]
                if isinstance(value, str):
                    assert default.lower() == value.lower(), (species, key, default, value)
                else:
                    assert abs(default - value) <= EPSILON, (species, key, default, value)
            params = dict(seed=42, meshQuality="reference")
            full = client.call("vegetation.build", species=species, parameters=params,
                               save=False, preview={})
            _assert_result(full, species)
            assert full["recipe"]["meshQuality"] == "reference"
            restored = client.call("vegetation.build", species=species,
                                   parameters=full["recipe"], save=False, preview={})
            _assert_result(restored, species, full["recipe"])
            for key in ("triangles", "vertices", "bounds_min", "bounds_max"):
                assert restored["stats"][key] == full["stats"][key], (species, key)
            scatter = client.call("vegetation.build", species=species,
                                  parameters=dict(params, meshQuality="scatter"), save=False,
                                  preview={"impostor": True, "yaw": 90})
            _assert_result(scatter, species)
            assert scatter["recipe"]["meshQuality"] == "scatter"
            assert 0 < scatter["stats"]["triangles"] < full["stats"]["triangles"], species
            assert 0 < scatter["stats"]["mesh_bytes"] < full["stats"]["mesh_bytes"], species
            assert scatter["impostor"]["index"] == 2
            assert fields["meshQuality"]["choices"] == ["reference", "scatter"]
            print(species, "reference/scatter", full["stats"]["triangles"],
                  scatter["stats"]["triangles"])
        print(f"VEGETATION APPROX IPC PASSED {len(source_ids)} species")
    finally:
        client.close()


if __name__ == "__main__":
    main()
