"""Conservative side-plane culling for the shared vegetation draw range."""
from pathlib import Path
from itertools import product
from math import hypot
from random import Random

root = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"
shader = (root / "shaders/raster_cull.comp").read_text(encoding="utf8")
assert "side < 4" in shader and "radius * length(rows * plane.xyz)" in shader
assert "mat3 rows = transpose(model)" in shader
assert "bandOutsideView(world, r, rows, extent)" in shader
assert "theta * (length(c - pivot) + r)" in shader
assert "if (!stable || !valid)" in shader


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def interval(visible):
    # Mirror writeBands: first surviving band from either end.
    first, last = 8, 0
    for step in range(8):
        top = first < 8
        index = 8 - (step - first) if top else step
        if not visible[index]:
            continue
        last = index + 1
        if top:
            break
        first = index
    return first, max(first, last)


for flags in product([False, True], repeat=8):
    start, end = interval(flags)
    expected = [i for i, v in enumerate(flags) if v]
    assert (start, end) == ((expected[0], expected[-1]+1) if expected else (8, 8))

rng = Random(6844)
rejected = 0
for _ in range(10000):
    # Model columns include mirroring, nonuniform scale and shear.
    columns = [[rng.uniform(-3, 3) for _ in range(3)] for _ in range(3)]
    n = [rng.uniform(-1, 1) for _ in range(3)]
    n = [x/hypot(*n) for x in n]
    radius = rng.uniform(.01, 10)
    support = radius * hypot(*(dot(n, column) for column in columns))
    dist = rng.uniform(-40, 40)
    extent = radius * max(hypot(*row) for row in zip(*columns)) + .05
    pad = .05 + 2 * (rng.uniform(0, 500) + 1.733*extent) / 730
    if dist >= -pad - support:
        continue
    rejected += 1
    # Check the most exposed point and each corner of an inscribed box.
    assert dist + support + pad < 0
    for signs in product([-1, 1], repeat=3):
        p = [s*radius / 3**.5 for s in signs]
        world = [dot(row, p) for row in zip(*columns)]
        assert dist + dot(n, world) + pad < 0
assert rejected > 1000
print("PASS 256 band masks and 10000 transformed bounds")
