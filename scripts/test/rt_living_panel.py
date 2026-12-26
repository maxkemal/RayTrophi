"""Offline Living World routing checks. --live checks a disposable open scene."""
import argparse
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
    assert set(map(int, re.findall(r"case (\d+):", panel))) == set(range(14))
    for name in ("Fauna", "WorldTime", "WorldNight", "WorldMemory", "WorldEcosystem", "Inventory"):
        assert f"draw{name}UI(" in panel
    assert "drawAnimalSection(" in panel
    assert "faunaSceneGeneration()" in panel and "before != d.after" in panel
    rows = re.findall(r'recipe\("(\w+)", "[^"]+", "(\w+)"', catalog)
    assert len({key for key, _ in rows}) == len(rows) == 5
    assert {group for _, group in rows} == set(METHODS)
    descriptors = read("Api/RtIpcMethodDescriptors.cpp")
    for group, prefix in METHODS.items():
        for operation in ("get", "set", "status"):
            assert f'"{prefix}.{operation}"' in descriptors
        assert '{"' + group + '",' in panel
    import json
    assets = SRC.parents[1] / "assets/fauna/insects"
    ids = {json.loads(path.read_text(encoding="utf-8-sig"))["id"] for path in assets.glob("*.json")}
    required = set(re.findall(r'"(insect\.\w+)", true', catalog))
    assert len(required) == 3 and required <= ids
    assert "rtapi::faunaSpecies" in read("Api/RtPythonFauna.cpp")
    assert "rtapi::faunaSpecies" in read("Api/RtIpcFauna.cpp")
    print("PASS 14 pages, 5 recipes, 4 groups, Studio / Python / IPC routing")


def matches(actual, expected):
    if isinstance(expected, dict):
        return all(k in actual and matches(actual[k], v) for k, v in expected.items())
    if isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=1e-5)
    return actual == expected


def live():
    from rt_ipc import RtIpc
    ipc = RtIpc()
    rows = ipc.call("fauna.species")["presets"]
    assert len(rows) == 5
    for row in rows:
        prefix = METHODS[row["group"]]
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
