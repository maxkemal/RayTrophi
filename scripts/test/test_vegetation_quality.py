"""Read-only IPC contract test for generated-plant mesh quality anchors.

Run from a separate terminal while RayTrophi Studio is open.  The test only
uses ``vegetation.parameters`` and ``vegetation.build(save=False)``; it does
not create scene objects or write assets.
"""
import json
import math
import sys

from rt_ipc import RtIpc, RtIpcError


ANCHORS = ("reference", "game", "scatter")


def fail_call(ipc, method, **params):
    try:
        ipc.call(method, **params)
    except RtIpcError:
        return
    raise AssertionError("expected %s to reject %r" % (method, params))


def finite_bounds(stats):
    for key in ("bounds_min", "bounds_max"):
        value = stats[key]
        assert isinstance(value, (list, tuple)) and len(value) == 3, stats
        assert all(math.isfinite(float(component)) for component in value), stats


def check_species(ipc, species, growth_form):
    schema = ipc.call("vegetation.parameters", species=species)
    assert schema["growth_form"] == growth_form
    fields = {f["name"]: f for f in schema["parameters"]}
    assert all(f["inspector"] in {"shape", "material"} for f in fields.values())
    for name in ("height", "meshQuality", "seed", "leafSize"):
        assert fields[name]["inspector"] == "shape", name
    for name in ("leaf", "bark", "roughness", "leafRoughness", "resolution"):
        assert fields[name]["inspector"] == "material", name
    field = fields["meshQuality"]
    assert field["default"] == "reference" and tuple(field["choices"]) == ANCHORS
    assert field.get("available", field["choices"]) == field["choices"]

    def build(**changes):
        return ipc.call("vegetation.build", species=species, save=False,
                        parameters={"seed": 1, **changes})

    baseline = build()
    assert "meshQuality" not in baseline["recipe"]
    results = {}
    for quality in ANCHORS:
        first = build(meshQuality=quality)
        again = build(meshQuality=quality)
        recipe = dict(first["recipe"])
        assert recipe.pop("meshQuality", "reference") == quality
        assert recipe == baseline["recipe"] == {k: v for k, v in again["recipe"].items()
                                               if k != "meshQuality"}
        stats = first["stats"]
        finite_bounds(stats)
        assert stats["mesh_quality"] == quality
        assert stats["wood_triangles"] + stats["leaf_triangles"] == stats["triangles"]
        assert stats["limbs"] == baseline["stats"]["limbs"]
        for key in ("triangles", "vertices", "leaves", "limbs", "bounds_min", "bounds_max"):
            assert stats[key] == again["stats"][key], (species, quality, key)
            if quality == "reference":
                assert stats[key] == baseline["stats"][key], (species, key)
        results[quality] = stats["triangles"]
    assert results["reference"] > results["game"] > results["scatter"] > 0, results
    assert results["scatter"] < results["reference"] * 0.35, results
    for invalid in ("invalid-quality", 7):
        fail_call(ipc, "vegetation.build", species=species,
                  parameters={"meshQuality": invalid}, save=False)
    return results


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable checks")
    ipc = RtIpc()
    try:
        expected = {"English Oak": "spreading", "Scots Pine": "conifer",
                    "Weeping Willow": "weeping"}
        catalog = ipc.call("vegetation.species")
        assert set(expected).issubset(catalog["species"])
        assert set(catalog["species"]) == set(catalog["growth_forms"])
        for name, form in expected.items():
            assert catalog["growth_forms"][name] == form
        results = {name: check_species(ipc, name, form) for name, form in expected.items()}
        print(json.dumps(results, indent=2))
    finally:
        ipc.close()


if __name__ == "__main__":
    main()
