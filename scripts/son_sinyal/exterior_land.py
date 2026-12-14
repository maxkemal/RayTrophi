"""Deterministic terrain fields, direct RTP v3 height payloads and native scatter."""
from pathlib import Path
import struct
import cv2
import numpy as np
from PIL import Image

N = 512
SIDE = 512.
STEP = SIDE / (N-1)
ORIGIN = (-240., -.22, -264.)
X, Z = np.meshgrid(ORIGIN[0]+np.arange(N)*STEP, ORIGIN[2]+np.arange(N)*STEP)


def fade(a, b, v):
    t = np.clip((v-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def road(z):
    t = np.maximum(z-44, 0)
    return 32 - 16*(1-np.cos(t/32)) + 4*np.sin(t/13)*fade(0, 60, t)


def fields(source):
    rng = np.random.default_rng(7084)
    def noise(n):
        return cv2.resize(rng.standard_normal((n, n)), (N, N), interpolation=cv2.INTER_CUBIC)
    if source:
        dem = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
        if dem is None or dem.ndim != 2 or dem.dtype != np.uint16 or not np.ptp(dem):
            raise ValueError("Expected a nonconstant single-channel 16-bit height field")
        # Turn Gaea's western ridge towards the approach, behind the radio tower.
        relief = cv2.resize(np.rot90(dem, -1).astype('f'), (N, N), interpolation=cv2.INTER_AREA)
        relief = (relief-relief.min()) / np.ptp(relief)
    else:
        relief = np.clip(.45-.36*np.abs(noise(6))+.09*noise(17), 0, 1)
    east = np.abs(X-16)
    bank = np.hypot(np.maximum(east-27, 0), np.maximum(np.abs(Z+7.5)-20, 0))
    detail = noise(38)*.68 + noise(98)*.21 + noise(216)*.05
    flank = fade(48, 240, east)
    ridge = 95*relief + flank*(23+11*noise(7)) + 1.9*detail
    terrain = np.maximum(ridge, 0)*fade(0, 138, bank)
    terrain += fade(0, 22, bank)*np.maximum(0, 1.4+.82*detail)
    t = np.maximum(Z-45, 0)
    axis = np.abs(X-road(Z))
    grade = .036*t + .32*(1-np.cos(t/24))
    # The level apron is part of the same heightfield as the access road.
    apron = np.hypot(np.maximum(np.abs(X-26)-17, 0), np.maximum(np.abs(Z-14)-8, 0))
    shoulder = fade(0, 1, np.minimum(apron/16, np.maximum(axis-4, 0)/24))
    terrain += (grade-terrain)*(1-shoulder)*fade(-4, 7, Z)
    terrain *= fade(0, 14, bank)
    terrain = np.maximum(0, terrain)
    slope = np.hypot(*np.gradient(terrain, STEP))
    lane = (1-fade(2.9, 4.35, axis+.13*detail))*fade(8, 15, Z)
    pad = 1-fade(0, 2.1, apron+.21*detail)
    service = np.maximum(lane, pad)
    stone = fade(.28, .87, slope+.08*detail) * (1-service)
    moss = (1-service-stone)*fade(1, 8, bank)*(1-fade(28, 60, terrain))
    moss *= fade(-1.3, .9, noise(54)+.65*detail+.55)
    soil = np.maximum(0, 1-stone-moss-service)
    weights = np.stack([moss, stone, soil, service], axis=-1)
    # Round cumulative boundaries so no channel underflows or loses a unit.
    bounds = np.rint(weights.cumsum(axis=2)*255)
    splat = np.diff(bounds, axis=2, prepend=0).astype('uint8')
    grass = (moss > .36) & (slope < .31) & (apron > 3) & (bank > 3)
    grass &= (axis > 5.6) | (Z < 0)
    return terrain, splat, grass


def save_fields(folder, height, splat, grass, swatches):
    folder.mkdir(exist_ok=True)
    scale = float(np.ceil(height.max()+1))
    encoded = struct.pack("<4sIII", b"RTHM", 1, N, N) + (height/scale).astype("<f4").tobytes()
    for name in ("relay_height", "relay_source"):
        (folder/(name+".rthm")).write_bytes(encoded)
    Image.fromarray(splat[::-1]).save(folder/"relay_splat.png")
    Image.fromarray(grass[::-1].astype('uint8')*255).save(folder/"relay_grass.png")
    rgb = (splat.astype(float)/255) @ np.asarray(swatches)
    rgb *= (1+.3*fade(8, 55, height))[:, :, None]
    sat = np.rint(255*np.clip(rgb, 0, 1)**(1/2.2)).astype('uint8')
    Image.fromarray(sat[::-1]).save(folder/"relay_sat.png")
    return dict(width=N, height=N, scale_xz=SIDE, scale_y=scale,
                binary_file="exterior/relay_height.rthm", source_binary_file="exterior/relay_source.rthm")


def scatter(height, grass):
    rng = np.random.default_rng(8407)
    # Plant directly at grid vertices to keep the support height exact after reload.
    select = grass & (((X-26)/72)**2+((Z-24)/62)**2 < 1)
    candidates = np.argwhere(select)
    rng.shuffle(candidates)
    instances = []
    for j, i in candidates:
        if len(instances) >= 430:
            break
        patch = len(instances) % 14 == 0
        source = 0 if patch else int(rng.integers(1, 3))
        scale = round(float(rng.uniform(.071, .103) if patch else rng.uniform(.78, 1.45)), 3)
        instances.append([round(X[j,i], 4), round(height[j,i]+ORIGIN[1]-.018, 4),
                          round(Z[j,i], 4), 0., round(float(rng.uniform(0, 360)), 2), 0.,
                          scale, scale, scale, source])
    names = ["Grass", "Rumex Longifolius", "Rumex_Crispus"]
    sources = [dict(name=n, asset_relative_path="vegetation/grass/"+n+".glb", weight=w,
                    settings=dict(scale_min=lo, scale_max=hi, rotation_random_y=360.,
                                  rotation_random_xz=4., align_to_normal=True))
               for n, w, lo, hi in zip(names, [.07,.46,.47], [.071,.78,.78], [.103,1.45,1.45])]
    return dict(id=1, name="ss_ext_verge", sources=sources, instances=instances,
                settings=dict(target_count=len(instances), seed=8407, min_distance=.95,
                              slope_max=18., align_to_normal=True))
