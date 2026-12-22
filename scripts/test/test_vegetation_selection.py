"""Read-only Studio regression for four tree fixes, lilac and lavender."""
import math

from rt_ipc import RtIpc
from test_vegetation_catalog import _assert_tree_parity


TREES = {"Mountain Cabbage Tree", "Polylepis incana", "Polylepis pauta", "Polylepis reticulata"}


def check_blooms(client, catalog):
    assert catalog["generators"]["Large-leaved Lupine (Approx)"] == "flower-gen-v1"
    assert catalog["generators"]["Wild Rose"] == "shrub-gen-v1"
    for name, version, color in (
        ("Common Lilac (Approx)", "shrub-lilac-v2", "tipColor"),
        ("Lavender", "flower-lavender-v2", "petalColor"),
    ):
        assert catalog["generators"][name] == version
        schema = client.call("vegetation.parameters", species=name)
        assert schema["generator"] == version
        assert color in {field["name"] for field in schema["parameters"]}
        for seed in (1, 7, 42):
            def build(parameters):
                result = client.call("vegetation.build", species=name, parameters=parameters,
                                     preview={"yaw": 32}, save=False)
                assert "asset" not in result
                stats = result["stats"]
                assert 0 < stats["leaf_triangles"] < stats["triangles"]
                assert all(math.isfinite(x) for x in stats["bounds_min"] + stats["bounds_max"])
                assert result["jpeg_hex"].startswith("ffd8")
                return result

            full = build({"seed": seed, "meshQuality": "reference"})
            low = build({"seed": seed, "meshQuality": "scatter"})
            restored = build(full["recipe"])
            assert restored["jpeg_hex"] == full["jpeg_hex"]
            assert restored["recipe"] == full["recipe"]
            for key in ("mesh_bytes", "leaf_triangles", "triangles", "leaves"):
                assert 0 < low["stats"][key] < full["stats"][key], (name, seed, key)
            if name == "Lavender":
                assert full["stats"]["leaves"] == 12 + 12 * (11 + 6 * 4 + 1)
            else:
                assert full["stats"]["leaves"] > 12 * 7 * 26
            changed = build(dict(full["recipe"], **{color: "#ff4818"}))
            assert changed["stats"]["triangles"] == full["stats"]["triangles"]
            assert changed["jpeg_hex"] != full["jpeg_hex"]
            print(name, seed, "triangles", full["stats"]["triangles"], low["stats"]["triangles"])


if __name__ == "__main__":
    client = RtIpc()
    try:
        catalog = client.call("vegetation.species")
        errors = _assert_tree_parity(client, catalog, selected=TREES)
        check_blooms(client, catalog)
        assert not errors, errors
        print("VEGETATION SELECTION IPC PASSED")
    finally:
        client.close()
