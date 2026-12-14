"""Offline numeric checks for local weather shading and drainage."""
import math
from pathlib import Path

source = Path(__file__).resolve().parents[2] / "RayTrophiStudio/source"
shader = lambda name: (source / "shaders" / name).read_text(encoding="utf-8")
field = (source / "src/Atmosphere/WeatherSurfaceField.cpp").read_text(encoding="utf-8")
assert "c.reliefMm - other.reliefMm" in field
assert "1.0f - c.reliefMm * 1.8f" in field


def retained(x, z):
    relief = (2.7 * math.sin(2.31*x + 1.06*z) * math.cos(1.78*z - 0.63*x)
              + 1.3 * math.sin(4.77*x - 3.51*z) + 0.6 * math.cos(8.1*z + 6.7*x))
    return min(9, max(0.2, 1 - relief * 1.8))


depths = [retained(x/10, z/10) for x in range(64) for z in range(64)]
assert min(depths) == 0.2 and max(depths) > 7
assert "weatherTrackSlope = vec2(dx, dz)" in shader("WeatherSurfaceField.glsl")
aa, ab, ba, bb = 1, 0.2, 0.9, 0.55


def height(x, z):
    return ((1-z) * ((1-x)*aa + x*ab) + z * ((1-x)*ba + x*bb))


x, z, h = 0.3, 0.65, 1e-5
dx = (1-z)*(ab-aa) + z*(bb-ba)
dz = height(x, 1) - height(x, 0)
assert abs(dx - (height(x+h, z)-height(x-h, z))/(2*h)) < 1e-8
assert abs(dz - (height(x, z+h)-height(x, z-h))/(2*h)) < 1e-8
assert "rainReceiverHeight(receiver, site, ground)" in shader("near_precip.glsl")
assert "0.60 * length(n)" in shader("cloud_scene.comp")
lens = shader("lens_water_sim.comp")
assert "d.b.z *= exp(-dt * shedding)" in lens
assert "liquid * exp(-dt * evaporation) + d.b.z + d.b.w" in lens


def remaining(fps, wind):
    snow, water, ice = 0.5, 0.3, 0.2
    for i in range(30*fps):
        t = min(1, max(0, (i/fps - 12)/5))
        weight = t*t*(3-2*t)
        snow *= math.exp(-weight*(0.13 + 0.19*wind)/fps)
        water *= math.exp(-(1/180 + weight*(0.055 + 0.065*wind))/fps)
        if i <= 12*fps:
            assert snow == 0.5
    return snow + water + ice


assert 0.2 < remaining(30, 1) < remaining(30, 0) < 0.45
assert abs(remaining(30, 1) - remaining(120, 1)) < 0.001
scene = shader("cloud_scene.comp")
assert "worldData.frameTail.length() - 20" in scene
assert "if (start < 0) return vec3(0.0)" in scene
assert "if (snow) particleLight += snowLampLight(o + d * s)" in shader("near_precip.glsl")
assert "sizeof(SnowLocalLights) == 320" in (
    source / "src/Backend/SnowLocalLights.h").read_text(encoding="utf-8")


def spot_factor(angle):
    cosine = lambda degrees: math.cos(math.radians(degrees))
    t = (cosine(angle) - cosine(30)) / (cosine(24) - cosine(30))
    return min(1, max(0, t)) ** 2


assert spot_factor(0) == 1 and spot_factor(35) == 0
assert 0 < spot_factor(27) < 1
print("Weather detail offline checks passed")
