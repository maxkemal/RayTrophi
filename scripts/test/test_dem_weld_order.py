"""Differential model of DEM shell welding. Unit cell width and tolerance."""
from itertools import product
from math import dist, floor
from random import Random


def weld(points, fast):
    cells = {}
    representatives = []
    result = []
    probes = 0
    for p in points:
        x, y, z = key = tuple(map(floor, p))
        match = None
        if fast:
            probes += 1
            match = next((i for i in cells.get(key, ()) if representatives[i] == p), None)
        if match is None:
            for dz, dy, dx in product(range(-1, 2), repeat=3):
                probes += 1
                ids = cells.get((x + dx, y + dy, z + dz), ())
                match = next((i for i in ids if dist(representatives[i], p) <= 1), None)
                if match is not None:
                    break
        if match is None:
            match = len(representatives)
            representatives.append(p)
            cells.setdefault(key, []).append(match)
        result.append(match)
    return result, probes


def test_weld_order():
    # A previously welded input can change its winner. Caching all inputs fails.
    seam = [(x, 0, 0) for x in (0.75, 0, -0.75, 0, 0.75)]
    assert weld(seam, True)[0] == weld(seam, False)[0] == [0, 0, 1, 1, 0]
    rng = Random(42)
    points = [tuple(rng.randrange(-80, 81) / 8 for _ in range(3)) for _ in range(3000)]
    points += rng.choices(points, k=15000)
    old, baseline = weld(points, False)
    new, optimized = weld(points, True)
    assert old == new and optimized < baseline
    print("Identical IDs, cell probes", baseline, "->", optimized)


if __name__ == "__main__":
    test_weld_order()
