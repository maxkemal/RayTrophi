"""Offline terrain sampling contract. Run from the repository root with Python 3."""
from pathlib import Path
import re

sh = Path("RayTrophiStudio/source/shaders")
lib = (sh / "terrain_layer_sampling.glsl").read_text(encoding="utf8")
assert "if (!p.enabled)" in lib and "return terrainFetch(tex, original, dx, dy);" in lib
assert "smoothstep(25.0, 110.0, distanceM)" in lib
assert "smoothstep(150.0, 600.0, distanceM)" in lib and "if (remote < 1.0) fine" in lib
assert "weight * weight * exp2(5.0 * (h - 0.5))" in lib

for file, count in [("material_preview_frag.frag", 8), ("closesthit.rchit", 10)]:
    text = (sh / file).read_text(encoding="utf8")
    samples = re.findall(r"terrainRead\(([lo]m)\.(\w+)_tex, ([lo]m), tp, .*?, (\w+),", text)
    assert len(samples) == count
    for m, channel, arg, uv in samples:
        assert m == arg
        assert uv == ("layerUV" if m == "lm" else "oUV" if count == 8 else "overlayUV")
    assert text.count("terrainRelief(") == 2


def smooth(a, b, x):
    t = max(0., min(1., (x-a)/(b-a)))
    return t*t*(3.-2.*t)


def score(w, h):
    return w*w*2**(5*(h-.5))


def layer(flags, distance, normal_y, base, side, macro):
    slope = 1-smooth(.45, .85, abs(normal_y)) if flags & 4 else 0.
    distant = smooth(25., 110., distance) if flags & 2 else 0.
    projected = base + slope*(side-base)
    # Same tone at every scale here, so handing the fine repeat to the huge one changes nothing.
    return projected + .52*distant*(macro-projected)


assert score(0, 1) == 0 and score(.35, .95) > score(.65, .1)
for flags in range(8):
    for distance in (0., 25., 60., 110., 500.):
        flat = layer(flags, distance, 1., .2, .6, .9)
        wall = layer(flags, distance, 0., .2, .6, .9)
        assert (wall > flat) == bool(flags & 4)
        assert (flat > .2) == (bool(flags & 2) and distance > 25)
for i in range(65536):
    base = (i % 256) / 255
    assert layer(0, i, (i // 256) / 255, base, .91, .37) == base
print("PASS 18 original UV paths, 8 policies x 5 distances, 65536 disabled reference samples")
