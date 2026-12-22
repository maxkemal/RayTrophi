"""External Studio IPC only. No changes to the scene, user draft or library."""
from math import isclose, isfinite

from rt_ipc import RtIpc, RtIpcError


def check(call):
    def build(species="Silver Birch", **values):
        return call("vegetation.build", species=species, parameters={"seed": 1, **values},
                    save=False)

    fields = {f["name"]: f for f in call("vegetation.parameters",
                                        species="Silver Birch")["parameters"]}
    for key in ("heightCap", "widthCap", "depthCap"):
        assert fields[key]["group"] == "Volume pruning" and fields[key]["default"] == 0
    assert fields["growthAge"]["default"] == 0
    assert fields["cutHeight"]["default"] == 0
    assert fields["regrowthYears"]["default"] == 3
    assert fields["growthSoil"]["default"] == "loam"
    base = build()
    off = build(heightCap=0, widthCap=0, depthCap=0, growthAge=0)
    assert off["recipe"] == base["recipe"] and "growth" not in off["stats"]
    assert base["stats"]["triangles"] == off["stats"]["triangles"] == 153944
    # Expected values from scripts/vegetation/growth_table.mjs, upstream 3f0e5cf.
    cases = [
        ("Silver Birch", 3, {}, 1.7166405724567975, 0.013702672023113507, "Sapling"),
        ("Silver Birch", 35, {}, 10.653671092378246, 0.1489941075708679, "Young"),
        ("West Himalayan Spruce", 80,
         {"growthSoil": "rocky", "growthTerrain": "ridge", "growthWater": 9},
         9.043246932139617, 0.145394254865489, "Sapling"),
    ]
    for species, age, site, height, radius, stage in cases:
        out = build(species, growthAge=age, **site)
        report = out["stats"]["growth"]
        assert report["stage"] == stage and report["age"] == age
        assert isclose(report["height"], height, abs_tol=1e-9)
        assert isclose(report["radius"], radius, abs_tol=1e-9)
        history = report["annual_height"]
        assert len(history) == age and isclose(history[-1], height)
        assert all(a <= b for a, b in zip(history, history[1:]))
        assert isclose(history[-1] - history[-2], report["increment"], abs_tol=1e-9)
        if species == "Silver Birch":
            assert out["recipe"]["height"] == base["recipe"]["height"]
            if age == 3:
                first = history
            else:
                assert first == history[:3]
        for quality in ("reference", "game", "scatter"):
            kwargs = dict(site, meshQuality=quality, growthAge=age,
                          heightCap=1.0, widthCap=0.8, depthCap=0.6)
            capped = build(species, **kwargs)
            stats = capped["stats"]
            assert stats["growth"] == report and stats["triangles"] > 0
            lo, hi = stats["bounds_min"], stats["bounds_max"]
            assert all(isfinite(v) for v in lo + hi)
            assert hi[1] <= 1.000001 and lo[0] >= -0.400001 and hi[0] <= 0.400001
            assert lo[2] >= -0.300001 and hi[2] <= 0.300001
            again = build(species, **kwargs)["stats"]
            for key in ("triangles", "leaves", "bounds_min", "bounds_max", "growth"):
                assert stats[key] == again[key], key
        print("PASS", species, age, stage)
    for species in ("English Oak", "Paper Birch"):
        original = build(species)["stats"]
        inactive = build(species, cutHeight=0, regrowthYears=10)["stats"]
        assert original["triangles"] == inactive["triangles"]
        for height in (0.45, 2.0):
            stump = build(species, cutHeight=height, regrowthYears=0)["stats"]
            assert stump["leaves"] == 0 and stump["wood_triangles"] > 0
            assert abs(stump["bounds_max"][1] - height) < 0.25
            for years in (3, 10):
                params = dict(cutHeight=height, regrowthYears=years, heightCap=4)
                shoots = build(species, **params)["stats"]
                again = build(species, **params)["stats"]
                assert shoots["leaves"] > 0 and height < shoots["bounds_max"][1] <= 4.00001
                for field in ("bounds_min", "bounds_max", "triangles", "leaves"):
                    assert shoots[field] == again[field]
    for key, value in (("cutHeight", 9), ("regrowthYears", -1), ("regrowthYears", 21),
                       ("heightCap", -1), ("depthCap", True), ("growthAge", 501),
                       ("growthAge", 1.5), ("growthSoil", "mud"), ("growthTerrain", "sea"),
                       ("growthSunlight", 101), ("growthWind", -1)):
        try:
            build(**{key: value})
        except RtIpcError as exc:
            assert key in str(exc), exc
        else:
            raise AssertionError((key, value))


if __name__ == "__main__":
    check(RtIpc().call)
    print("PASS growth, volume pruning and legacy defaults")
