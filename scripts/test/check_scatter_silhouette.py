"""Reference for scatter card compensation. Optionally compare RoadValley .rtlod caches."""
import argparse
import math
from pathlib import Path
import random
import struct

AXES = [(1,0),(2,1),(1,1),(1,2),(0,1),(-1,2),(-1,1),(-2,1)]
AXES += [(-a,-b) for a,b in AXES]


def reference():
    rng = random.Random(62)
    reduced = interior = 0
    for height in range(16):
        radius = 16 - height
        cards = []
        for i in range(90):
            a = rng.random()*math.tau
            x, z = radius*math.cos(a)*rng.random(), radius*math.sin(a)*rng.random()
            cards.append([(x+u,z+v) for u in (-.4,.4) for v in (-.3,.3)])
        limits = [max(a*x+b*z for card in cards for x,z in card) for a,b in AXES]
        for target in (1.68,2.5):
            for card in cards:
                cx,cz = [sum(p)/4 for p in zip(*card)]
                scale = target
                for (a,b),limit in zip(AXES,limits):
                    for x,z in card:
                        delta = a*(x-cx)+b*(z-cz)
                        if delta>0:
                            scale = min(scale,1+(limit-(a*x+b*z))/delta)
                assert 1 <= scale <= target
                reduced += scale < target
                interior += scale == target
                for x,z in card:
                    for (a,b),limit in zip(AXES,limits):
                        assert a*(cx+scale*(x-cx))+b*(cz+scale*(z-cz)) <= limit+1e-9
    assert reduced and interior
    print("PASS bounded cards",reduced,"unchanged",interior)


def cache(directory):
    seen = {}
    for f in directory.glob("*.rtlod"):
        with f.open("rb") as h:
            header = struct.unpack("<IIQ8IffII",h.read(64))
            if header[7] not in (68514,27691):
                continue
            points = struct.iter_unpack("<fff",h.read(header[3]*12))
            axes = list(zip(*points))
            spans = [round(max(d)-min(d),4) for d in axes]
            print("version",header[1],"source",header[7],"tris",header[8],"xyz",spans)
            if header[1] == 3:
                assert abs(min(axes[1])) < .001, "RoadValley tree detached from root"
                seen.setdefault(header[7],set()).add(header[8])
    assert all(len(seen.get(n,())) >= 2 for n in (68514,27691)), "Run RoadValley with v3"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path)
    args = parser.parse_args()
    reference()
    if args.cache:
        cache(args.cache)
