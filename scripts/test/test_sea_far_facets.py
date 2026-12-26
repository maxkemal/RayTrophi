"""Analytical down-facing facet probe, no renderer required."""
import math


def smooth(a, b, x):
    t = max(0., min(1., (x-a)/(b-a)))
    return t*t*(3.-2.*t)


def filtered(raw, distance, footprint):
    return raw*(1-smooth(200, 500, distance)*smooth(2, 20, footprint))


# The synthetic 22% slope is before longMask, aligned against the camera.
# 60 degree vertical FOV assumption, centre pixel, 1080 lines.
for x in (3000, 4500, 6000):
    distance = math.hypot(x, 580)
    elevation = math.atan2(580, x)
    threshold = math.tan(elevation/2)
    slope = .22*math.exp(-distance*.0002)
    negative_y = math.sin(2*math.atan(slope)-elevation)
    footprint = 2*math.tan(math.pi/6)*distance**2/(1080*580)
    raw = smooth(0, .12, negative_y)
    result = filtered(raw, distance, footprint)
    print(x, "threshold, slope, m/px, dark mix before/after",
          *(round(v, 5) for v in (threshold, slope, footprint, .8*raw, .8*result)))
    assert 0 <= result < .1*raw
    assert filtered(raw, distance, 1.) == raw

checks = 0
for distance in range(201):
    for footprint in (0, 1, 5, 20, 100):
        for value in range(101):
            raw = value/100
            assert filtered(raw, distance, footprint) == raw
            checks += 1
print("Unchanged within 200m", checks)
