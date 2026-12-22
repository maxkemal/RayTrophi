"""Garden selection IPC acceptance. Use an external process, never save to the scene."""
import math

from rt_ipc import RtIpc


SHRUBS = {
    "Bigleaf Hydrangea (Approx)": (106, "Hydrangea macrophylla", "shrub-hydrangea-v1"),
    "Rosemary (Approx)": (107, "Salvia rosmarinus", "shrub-rosemary-v1"),
}
FLOWERS = {
    "Daisy": "flower-daisy-v2",
    "Oxeye Daisy (Approx)": "flower-daisy-v2",
    "Poppy": "flower-poppy-v2",
    "Common Poppy (Approx)": "flower-poppy-v2",
}
GRASSES = {
    "Fountain Grass (Approx)": 23,
    "Chinese Silver Grass (Approx)": 16,
    "Pink Muhly (Approx)": 40,
    "Common Reed (Approx)": 12,
    "Pampas Grass (Approx)": 14,
}


def check(client):
    catalog = client.call("vegetation.species")
    versions = catalog["generators"]
    assert versions["Blue Fescue (Approx)"] == "grass-tuft-v1"
    assert versions["California Poppy (Approx)"] == "flower-gen-v1"
    assert versions["Large-leaved Lupine (Approx)"] == "flower-gen-v1"
    for name, (uid, botanical, version) in SHRUBS.items():
        info = catalog["details"][name]
        assert info["source_id"] == uid and info["botanical_name"] == botanical
        assert name in client.call("vegetation.species", category="shrub", search=botanical)["species"]
        assert versions[name] == version
    for name, version in FLOWERS.items():
        assert versions[name] == version
    for name in GRASSES:
        assert versions[name] == "grass-plume-v2"
    for name in (*SHRUBS, *FLOWERS, *GRASSES):
        schema = client.call("vegetation.parameters", species=name)
        assert schema["generator"] == versions[name]

        def build(params, card=False):
            preview = {"impostor": True, "yaw": 90} if card else {"yaw": 32}
            result = client.call("vegetation.build", species=name, parameters=params,
                                 preview=preview, save=False)
            assert "asset" not in result and result["recipe"]["species"] == name
            stats = result["stats"]
            assert stats["triangles"] == stats["leaf_triangles"] + stats["wood_triangles"]
            assert all(math.isfinite(x) for x in stats["bounds_min"] + stats["bounds_max"])
            assert result["jpeg_hex"].startswith("ffd8")
            if card:
                assert result["impostor"]["index"] == 2
            return result

        for seed in (1, 7, 42):
            full = build({"seed": seed, "meshQuality": "reference"})
            low = build({"seed": seed, "meshQuality": "scatter"}, True)
            recipe = full["recipe"]
            for field in ("vertices", "triangles", "mesh_bytes", "leaf_triangles"):
                assert 0 < low["stats"][field] < full["stats"][field], (name, field)
            if name in GRASSES:
                for model, blade_cost, head_cost in ((full, 9, 116), (low, 3, 32)):
                    expected = recipe["bladeCount"] * blade_cost + GRASSES[name] * head_cost
                    assert model["stats"]["leaf_triangles"] == expected, (name, expected)
            if seed == 1:
                repeat = build(recipe)
                assert repeat["recipe"] == recipe and repeat["jpeg_hex"] == full["jpeg_hex"]
                if name in GRASSES:
                    changed = build(dict(recipe, seasonDay=345))
                else:
                    field = "petalColor" if name in FLOWERS else "tipColor"
                    changed = build({**recipe, field: "#ff4217"})
                assert changed["jpeg_hex"] != full["jpeg_hex"], name
            print(name, seed, full["stats"]["triangles"], low["stats"]["triangles"])


if __name__ == "__main__":
    connection = RtIpc()
    try:
        check(connection)
        print("GARDEN IPC PASSED")
    finally:
        connection.close()
