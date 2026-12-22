"""Offline contract checks for the generated plant season controls."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ROOT / "RayTrophiStudio/source/include/Vegetation/PlantGrowthFields.inl"
SEASON = ROOT / "RayTrophiStudio/source/include/Vegetation/PlantSeason.h"
BUILD = ROOT / "RayTrophiStudio/source/src/Vegetation/VegetationBuild.cpp"
RECIPE = ROOT / "RayTrophiStudio/source/src/Vegetation/Recipe.cpp"
TABLE = ROOT / "scripts/vegetation/season_table.mjs"


def main() -> None:
    fields = FIELDS.read_text(encoding="utf-8")
    season = SEASON.read_text(encoding="utf-8")
    build = BUILD.read_text(encoding="utf-8")
    recipe = RECIPE.read_text(encoding="utf-8")
    table = TABLE.read_text(encoding="utf-8")

    assert 'PLANT_NUMBER(seasonDay, 0, 365, true, 0, "Season")' in fields
    assert "Season::evaluate" in build
    assert "PlantGrowthFields.inl" in recipe
    assert "leafFrac" in season and "fallColour" in season
    assert "michigan-phenology.json" in table
    print("plant season contract passed")


if __name__ == "__main__":
    main()
