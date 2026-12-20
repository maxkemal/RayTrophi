"""Motion path contracts. Run with python -B scripts/test/check_raster_motion.py."""
from pathlib import Path
import re

shaders = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"


def read(name):
    return (shaders / name).read_text(encoding="utf8")


def main():
    cull = read("raster_cull.comp")
    wind = read("foliage_wind.glsl")
    main_vs = read("material_preview.vert")
    # Hierarchical source + LOD match for the pair. Grass phase need not.
    assert re.search(r"float hw = packHierWind\(.*?\);\s*c3.w = hw;\s*p3.w = hw;", cull)
    assert main_vs.count("loadWindRecord(") == 1
    assert "applyFoliageWind(previousPosition, prevPackedWind)" in main_vs
    assert "previousPosition = inPreviousPosition" in main_vs
    assert "evalWindRecord(windPos, record, mat3(model), false" in main_vs
    assert "evalWindRecord(prevWindPos, record, mat3(previousModel), true" in main_vs
    assert main_vs.index("rayFusionFrame.motionMeta.x") < main_vs.index("vec3 prevWindPos")
    assert "vPreviousClip = vec4(0.0)" in main_vs
    # No second storage walk in either evaluation. Do not collapse the
    # previous phase, direction or load onto the current sample.
    body = wind.split("vec3 evalWindRecord(")[1].split("vec3 applyFoliageHier(")[0]
    assert "hwStatic[" not in body and "hwState[" not in body
    for fields in ("r.previous : r.current", "r.loads.y : r.loads.x",
                   "r.loads.w : r.loads.z", "r.directions.zw : r.directions.xy"):
        assert "prev ? " + fields in body
    assert "r.branch = RT_HWIND_NONE" in wind
    assert "if (r.branch != RT_HWIND_NONE)" in body
    assert "applyFoliageHier(" in read("material_preview_shadow.vert")
    assert "return evalWindRecord(pos, r, M, prev, nrm)" in wind
    print("PASS shared wind data, per-frame samples, grass, skinning and depth path")


if __name__ == "__main__":
    main()
