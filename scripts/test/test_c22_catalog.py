"""Offline C22 catalog and fixture checks.

This test does not require Studio, a Windows build, or a named-pipe listener.  It
checks that the four catalog entries, native profile registrations, and pinned
seed references stay in sync after applying VEG_CONIFER_POPLAR.patch.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "RayTrophiStudio" / "source" / "src" / "Vegetation"
FIXTURES = ROOT / "tests" / "vegetation_fixtures"

C22 = {
    "Blue Spruce": {
        "botanical": "Picea pungens",
        "family": "needle/scaly",
        "fixture": FIXTURES / "custom_growth" / "blue_spruce",
        "profile": "blue_spruce",
        "markers": ("#508678", "#b2d1bc"),
    },
    "Norway Spruce": {
        "botanical": "Picea abies",
        "family": "needle/scaly",
        "fixture": FIXTURES / "custom_growth" / "norway_spruce",
        "profile": "norway_spruce",
        "markers": ("#163e26", "droop"),
    },
    "White Poplar": {
        "botanical": "Populus alba",
        "family": "maple/lenticel",
        "fixture": FIXTURES / "remaining_refs" / "white_poplar",
        "profile": "white_poplar",
        "markers": ("#eff1e9", "#d8d2bd"),
    },
    "European Aspen": {
        "botanical": "Populus tremula",
        "family": "round/lenticel",
        "fixture": FIXTURES / "remaining_refs" / "european_aspen",
        "profile": "european_aspen",
        "markers": ("#a19f83", "#5d8036"),
    },
}

SEEDS = (1, 7, 42)
STAGE_RECIPES = ROOT / "tests" / "vegetation_fixtures" / "c22_stage_recipes.json"
SUPPORTED_GROWTH_FIELDS = {
    "seed", "growthAge", "growthWater", "growthSunlight", "growthSoil", "growthTerrain"
}


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def main() -> None:
    catalog = read(SRC / "PlantCatalogData.inl")
    profiles = read(SRC / "TreeProfiles.h")
    pine = read(SRC / "PttPineCandidates.inl")
    broadleaf = read(SRC / "PttBroadleafProfiles.inl")
    presets = read(SRC / "PttRecipePresets.inl")

    for name, item in C22.items():
        assert f'"{name}",' in catalog, name
        assert f'"{item["botanical"]}"' in catalog, (name, item["botanical"])
        assert re.search(rf"\b{re.escape(item['profile'])}\b", profiles), name
        source = pine if name.endswith("Spruce") else broadleaf
        assert f'"{name}"' in source, name
        assert f'VEG_PRESET_BEGIN("{name}")' in presets, name
        for marker in item["markers"]:
            assert marker in presets or marker in source, (name, marker)

        for seed in SEEDS:
            summary = item["fixture"] / f'{item["profile"]}_seed{seed}.summary.json'
            payload = json.loads(summary.read_text(encoding="utf-8"))
            assert payload["species"] == name
            assert payload["seed"] == seed
            geometry = payload["geometry"]
            triangles = sum(part["triangles"] for part in geometry.values())
            assert triangles > 0
            assert payload["leaves"] > 0

    stage_recipes = json.loads(STAGE_RECIPES.read_text(encoding="utf-8"))
    assert len(stage_recipes) == 12
    assert {row["species"] for row in stage_recipes} == set(C22)
    assert {row["stage"] for row in stage_recipes} == {"young", "middle", "mature"}
    for row in stage_recipes:
        assert set(row["parameters"]) <= SUPPORTED_GROWTH_FIELDS
        assert 0 <= row["parameters"]["growthAge"] <= 500
        assert row["parameters"]["growthAge"] > 0

    print(f"PASS C22 catalog: {len(C22)} species, {len(C22) * len(SEEDS)} seed references")
    print(f"PASS C22 stages: {len(stage_recipes)} growth-age recipes")


if __name__ == "__main__":
    main()
