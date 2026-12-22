// Authored overrides only. Zero caps and age preserve legacy geometry and JSON.
PLANT_NUMBER(heightCap, 0, 100, false, 0, "Volume pruning")
PLANT_NUMBER(widthCap, 0, 200, false, 0, "Volume pruning")
PLANT_NUMBER(depthCap, 0, 200, false, 0, "Volume pruning")
PLANT_NUMBER(cutHeight, 0, 8, false, 0, "Volume pruning")
PLANT_NUMBER(regrowthYears, 0, 20, false, 3, "Volume pruning")
PLANT_NUMBER(growthAge, 0, 500, true, 0, "Growth")
PLANT_NUMBER(growthWater, 0, 80, true, 24, "Growth")
PLANT_NUMBER(growthSunlight, 0, 100, true, 85, "Growth")
PLANT_NUMBER(growthSunAngle, 0, 360, true, 30, "Growth")
PLANT_NUMBER(growthFertility, 0, 100, true, 80, "Growth")
PLANT_NUMBER(growthWind, 0, 100, true, 15, "Growth")
PLANT_NUMBER(seasonDay, 0, 365, true, 0, "Season")
PLANT_CHOICE(growthSoil, "loam", "loam", "sand", "clay", "peat", "rocky")
PLANT_CHOICE(growthTerrain, "level", "level", "slope", "ridge", "valley")
#undef PLANT_NUMBER
#undef PLANT_CHOICE
