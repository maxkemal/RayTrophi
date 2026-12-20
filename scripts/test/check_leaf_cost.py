"""Check exact compacted wind lookups and visibility for raster consumers."""
from pathlib import Path
from struct import pack, unpack
import random

shaders = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source/shaders"


def read(name):
    return (shaders / name).read_text(encoding="utf8")


def compact(plant, rec, camera, shadow, same_mesh):
    if not (camera or shadow) and max(plant, rec) < 2**24 and same_mesh:
        return unpack("<ff", pack("<ff", -plant - 1, -rec - 1))
    return float(camera), float(shadow)


def main():
    rng = random.Random(25028)
    edges = [0, 1, 2**24-2, 2**24-1, 2**24, 0xffffffff]
    for _ in range(10000):
        p, r = (rng.choice(edges + [rng.randrange(2**24)]) for _ in range(2))
        camera, shadow, same = (bool(rng.getrandbits(1)) for _ in range(3))
        a, b = compact(p, r, camera, shadow, same)
        assert (a > .5, b > .5) == (camera, shadow)
        if a < 0 and b < 0:
            assert (int(-a)-1, int(-b)-1) == (p, r)
            assert same and not camera and not shadow
        else:
            assert camera or shadow or not same or max(p, r) >= 2**24
    cull = read("raster_cull.comp")
    assert "c1.w == 0.0 && c2.w == 0.0" in cull
    assert "plant < 0x1000000u" in cull and "rec < 0x1000000u" in cull
    assert "ws[ws[2] + src * 2u + 1u] == pc.meshIndex" in cull
    assert "c1.w = -float(plant + 1u)" in cull and "c2.w = -float(rec + 1u)" in cull
    wind = read("foliage_wind.glsl")
    assert "plant = uint(-lookup.x) - 1u" in wind and "rec = uint(-lookup.y) - 1u" in wind
    assert "rec = hwStatic[hwStatic[4] + mesh * 4u + (payload & 3u)]" in wind
    for name in ("material_preview.vert", "material_preview_shadow.vert"):
        assert "vec2(inModelCol1.w, inModelCol2.w)" in read(name)
    print("PASS 10000 wind address, visibility and fallback cases")


if __name__ == "__main__":
    main()
