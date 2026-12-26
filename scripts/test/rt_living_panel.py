"""Offline Living World routing checks. --live checks a disposable open scene."""
import argparse
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio/source/src"
METHODS = {"insects": "fauna", "animals": "fauna.animals",
           "birds": "fauna.birds", "fish": "fauna.fish"}


def offline():
    def read(name):
        return (SRC / name).read_text(encoding="utf-8")

    panel = read("UI/LivingWorldPanel.inl")
    rail = read("UI/scene_ui.cpp")
    world = read("UI/scene_ui_world.cpp")
    catalog = read("Api/RtApiFauna.cpp")
    assert "drawTabButton(LivingWorldUI::tab" in rail
    assert "case LivingWorldUI::tab:" in rail
    assert world.index("Open Living World") < world.index("Environment Settings")
    assert 'CollapsingHeader("Living World")' not in world
    assert set(map(int, re.findall(r"case (\d+):", panel))) == set(range(15))
    for name in ("Fauna", "WorldTime", "WorldNight", "WorldMemory", "WorldEcosystem", "Inventory"):
        assert f"draw{name}UI(" in panel
    assert "drawAnimalSection(" in panel
    assert "faunaSceneGeneration()" in panel and "before != d.after" in panel
    assets = ROOT / "RayTrophiStudio/assets/fauna"
    biomes = json.loads((assets / "biome_presets.json").read_text(encoding="utf-8-sig"))["presets"]
    assert {"mountain", "meadow", "coast", "night"} <= biomes.keys()
    for group in METHODS:
        ids = {json.loads(path.read_text(encoding="utf-8-sig"))["id"]
               for path in (assets / group).glob("*.json")}
        assert f'pushPreset("{group}"' in catalog
        for biome in biomes.values():
            assert biome[group] and set(biome[group]) <= ids, (group, biome[group])
    descriptors = read("Api/RtIpcMethodDescriptors.cpp")
    for group, prefix in METHODS.items():
        for operation in ("get", "set", "status"):
            assert f'"{prefix}.{operation}"' in descriptors
        assert '{"' + group + '",' in panel
    for op in ("get", "set"):
        method = "fauna.habitat_regions." + op
        assert method in descriptors and method in read("Api/RtIpcFauna.cpp")
        assert method in read("Api/RtPlayerIpcPolicy.h")
        assert "faunaHabitatRegions" + op.title() in read("Api/RtPythonFauna.cpp")
    assert "rtapi::faunaSpecies" in read("Api/RtPythonFauna.cpp")
    assert "rtapi::faunaSpecies" in read("Api/RtIpcFauna.cpp")
    print("PASS 15 pages, biome assets, 4 groups, habitat Studio / Python / IPC routing")


def matches(actual, expected):
    if isinstance(expected, dict):
        return all(k in actual and matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=1e-5)
    return actual == expected


def live():
    from rt_ipc import RtIpc
    ipc = RtIpc()
    catalog = ipc.call("fauna.species")
    rows = catalog["presets"]
    assert len(rows) == len(catalog["biome_presets"]) * len(METHODS)
    habitat = "fauna.habitat_regions."
    saved = ipc.call(habitat + "get")["regions"]
    try:
        rules = {"animal.wolf": {"kind": "polygon", "polygon": [[0, 0], [5, 0], [0, 5]]}}
        assert ipc.call(habitat + "set", regions=rules)["regions"] == rules
        try:
            ipc.call(habitat + "set", regions={"animal.wolf": {"kind": "polygon"}})
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid polygon accepted")
        assert ipc.call(habitat + "get")["regions"] == rules
    finally:
        ipc.call(habitat + "set", regions=saved)
    for row in rows:
        group = row["group"]
        prefix = METHODS[group]
        biome = catalog["biome_presets"][row["id"].split(".")[0]]
        flags = row["patch"]["species"]
        assert {key for key, enabled in flags.items() if enabled} == set(biome[group])
        assert set(flags) == {item["id"] for item in catalog["groups"][group]}
        before = ipc.call(prefix + ".get")
        try:
            result = ipc.call(prefix + ".set", **row["patch"])
            assert matches(result, row["patch"]), row["id"]
            assert matches(ipc.call(prefix + ".get"), row["patch"])
        finally:
            ipc.call(prefix + ".set", **before)
            assert matches(ipc.call(prefix + ".get"), before)
        print("PASS", row["id"], "apply / restore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use a disposable Studio scene")
    args = parser.parse_args()
    offline()
    if args.live:
        live()
