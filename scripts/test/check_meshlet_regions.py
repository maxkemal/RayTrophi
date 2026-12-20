"""Offline v2 cache and regional LOD cut checker. Pass .rtmlt paths after a Player run."""
from collections import defaultdict
from pathlib import Path
from struct import Struct
import math
import sys


HEADER = Struct("<IIQ10I")
DESC = Struct("<4I8f2I2fI")


def check_regions(records):
    regions = defaultdict(dict)
    for index, (level, anchor, error, parent, triangles) in enumerate(records):
        assert 0 <= level < 6 and 0 < triangles <= 124
        assert 0 <= anchor < len(records) and records[anchor][:2] == (0, anchor)
        assert math.isfinite(parent) and 0 <= error < parent
        layer = regions[anchor].setdefault(level, [error, parent, 0])
        assert layer[:2] == [error, parent], (index, "inconsistent group threshold")
        layer[2] += triangles
    for anchor, levels in regions.items():
        assert sorted(levels) == list(range(len(levels)))
        assert levels[0][0] == 0 and levels[len(levels) - 1][1] >= 1e20
        for level in range(1, len(levels)):
            assert levels[level - 1][1] == levels[level][0], (anchor, "gap or overlap")
            assert levels[level][2] < levels[level - 1][2]
        for error, _, _ in levels.values():
            for threshold in (math.nextafter(error, 0), error, math.nextafter(error, math.inf)):
                assert sum(lo <= threshold < hi for lo, hi, _ in levels.values()) == 1
    return len(regions), max(map(len, regions.values()))


def projected_cut(groups, depth, stretch=1, focal=1, cap=6, old=(), capacity=None, ortho=False):
    # One group entry is (centre Z, radius, [(error, meshlets, triangles), ...]).
    selected = []
    for i, (center, radius, layers) in enumerate(groups):
        nearest = max(0, depth + stretch * (center - radius))
        budget = 1 if ortho else nearest
        previous = old[i] if old else 0
        level = 0
        for j, (error, _, _) in enumerate(layers[1:cap], 1):
            if error * stretch * focal > budget * (1 if j <= previous else .85):
                break
            level = j
        selected.append(level)
        if capacity is not None:
            capacity -= layers[level][1]
            if capacity < 0:
                return old
    return tuple(selected)


def test_projection():
    layers = [(0, 4, 100), (1, 2, 50), (2, 1, 25)]
    groups = [(0, 1, layers), (3, 1, layers)]
    assert projected_cut(groups, 1) == (0, 2)
    assert projected_cut(groups, 1, cap=2) == (0, 1)
    assert projected_cut(groups, 3, stretch=2)[0] == 0
    assert projected_cut(groups, 3)[0] == 1
    assert projected_cut(groups, 2.1)[0] == 0
    assert projected_cut(groups, 2.1, old=(1, 2))[0] == 1
    assert projected_cut(groups, 1.99, old=(1, 2))[0] == 0
    assert projected_cut(groups, 1, old=(2, 2), capacity=4) == (2, 2)
    assert projected_cut(groups, 0, focal=.75, ortho=True) == (1, 1)


def inspect_cache(path):
    raw = path.read_bytes()
    magic, version, _, vertices, uv, mat, unique, local, count, source, n0, n1, _ = (
        HEADER.unpack_from(raw))
    assert (magic, version) == (0x4C4D5452, 2), "expected a v2 .rtmlt"
    start = HEADER.size + vertices * (24 + uv * 8 + mat * 4) + unique * 4 + local
    assert count and start + count * DESC.size == len(raw)
    records = []
    spheres = defaultdict(list)
    layers = defaultdict(dict)
    for m in DESC.iter_unpack(memoryview(raw)[start:]):
        assert m[0] + m[1] <= unique and m[1] <= 64 and m[2] + 3 * m[3] <= local
        records.append((*m[12:16], m[3]))
        assert all(math.isfinite(x) for x in m[4:8]) and m[7] >= 0
        spheres[m[13]].append(m[4:8])
        layer = layers[m[13]].setdefault(m[12], [m[14], 0, 0])
        layer[1] += 1
        layer[2] += m[3]
    assert [sum(m[0] == level for m in records) for level in (0, 1)] == [n0, n1]
    assert sum(m[-1] for m in records if m[0] == 0) == source
    groups, depth = check_regions(records)
    data = []
    for anchor, bounds in spheres.items():
        center = tuple((min(b[k]-b[3] for b in bounds) + max(b[k]+b[3] for b in bounds))/2
                       for k in range(3))
        radius = max(math.dist(center, b[:3]) + b[3] for b in bounds)
        data.append((center[2], radius, [layers[anchor][j] for j in range(len(layers[anchor]))]))
    front = min(z-r for z, r, _ in data)
    for cap in (2, 4, 6):
        prev = source
        for distance in (0, 5, 50, 200):
            args = dict(depth=distance-front, focal=540*math.sqrt(3), cap=cap)
            cut = projected_cut(data, **args)
            assert projected_cut(data, old=cut, **args) == cut
            total = sum(g[2][j][2] for g, j in zip(data, cut))
            assert 0 < total <= prev
            prev = total
    print(path.name, "groups", groups, "max levels", depth)


if __name__ == "__main__":
    test_projection()
    sample = [(0, 0, 0, 1, 40), (0, 0, 0, 1, 40), (0, 2, 0, 1e30, 30),
              (1, 0, 1, 3, 38), (2, 0, 3, 1e30, 19)]
    assert check_regions(sample) == (2, 3)
    for wrong in (0.9, 1.1):
        try:
            check_regions(sample[:3] + [(1, 0, wrong, 3, 38)] + sample[4:])
        except AssertionError:
            continue
        raise AssertionError("accepted invalid transition")
    print("PASS synthetic cuts, equality, gap and overlap checks")
    for arg in sys.argv[1:]:
        inspect_cache(Path(arg))
