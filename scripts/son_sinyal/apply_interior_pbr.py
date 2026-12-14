"""Bake the RoadValley interior over flat RTP8 charts. Default is a dry run.

Generate the local maps with interior_pbr.py first. --apply saves the original
trio under local_assets before publishing. No game or Studio process required.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

from interior_pbr import OUT
from overhaul_pbr_textures import replace_or_append_texture

SCENE = Path(__file__).resolve().parents[2] / 'RayTrophiStudio/assets/scenes/son_sinyal'
sys.path.insert(0, str(SCENE))
from assemble_east_wing import read_groups
from author_ops_wall_damage import layout, PAD, SIZE, WALL_TARGETS

RTP = SCENE / 'Son_Sinyal_Highlands_RoadValley.rtp'
CHANNELS = ('albedo', 'normal', 'roughness', 'metallic')
# Smart UV on the long walls stores vertical distance in U. Rotate the finish only.
PLACEMENT = {
    101: ('deck', 2.75, 3.55, 0, .11, .22),
    102: ('wall', 2.77, 2.62, 90, .18, -.10),
    103: ('wall', 2.83, 2.80, 90, .59, -.04),
    104: ('wall', 2.16, 1.26, -90, .05, .04),
    105: ('wall', 2.16, 1.26, -90, .37, .04),
    111: ('wall', 3.65, 2.95, -90, .63, .16),
    112: ('wall', 1.35, 1.61, 0, .29, .33),
}


def room(blob, record, slot, tiles):
    _, _, _, count, length, start, faces = record
    pos = np.frombuffer(blob, '<f4', 3*count, start).reshape(-1, 3)
    uv = np.frombuffer(blob, '<f4', 2*count, start+24*count).reshape(-1, 2)
    ids = np.frombuffer(blob, '<u2', count, start+32*count)
    idx = np.frombuffer(blob, '<u4', length, faces).reshape(-1, 3)
    pairs = idx[ids[idx[:, 0]] == slot].reshape(-1, 6)
    assert np.array_equal(pairs[:, [0, 2]], pairs[:, [3, 4]])
    quads = pairs[:, [0, 1, 2, 5]]
    assert quads.size == len(np.unique(quads)) and np.all(ids[quads] == slot)
    source = uv[quads]
    corners = (source-source.min(1)[:, None])/np.ptp(source, axis=1)[:, None]
    assert np.allclose(corners, corners.round())
    # The two signed world axes per chart retain the original tangent frame.
    axes = (corners.transpose(0, 2, 1)-.5) @ pos[quads]
    size = np.linalg.norm(axes, axis=2)
    assert np.all(size > .001)
    if slot == 163:
        # The entry edit replaced three boxes with metre UVs outside the impact page.
        for i, (x, y, w, h) in layout(size/4).items():
            uv[quads[i]] = (corners[i]*[w-2*PAD, h-2*PAD] + [x+PAD, SIZE-y-h+PAD])/SIZE

    pages = {c: np.zeros((SIZE, SIZE, 3) if c in ('normal', 'albedo') else
                         (SIZE, SIZE), 'u1') for c in CHANNELS}
    pages['normal'][:] = (255, 128, 128)
    occupied = np.zeros((SIZE, SIZE), bool)
    rng = np.random.default_rng(slot)
    for chart, axis, meters in zip(uv[quads], axes, size):
        left, bottom = np.rint(chart.min(0)*SIZE).astype(int)
        right, top = np.rint(chart.max(0)*SIZE).astype(int)
        rect = np.s_[SIZE-top-PAD:SIZE-bottom+PAD, left-PAD:right+PAD]
        assert min(left, bottom, SIZE-right, SIZE-top) >= PAD and not occupied[rect].any()
        occupied[rect] = True
        direction = axis/meters[:, None]
        deck = abs(np.cross(*direction)[1]) > .95
        kind = 'deck' if deck else 'wall'
        span = meters / ([5.2, 5.2] if deck else [6.4, 4.5])
        u, v = [((np.arange(n+2*PAD, dtype='f')+.5-PAD)/n) for n in
                (right-left, top-bottom)]
        # Align the lower wall band to the floor, vary the phase between charts.
        x, y = np.meshgrid(u*span[0]+rng.random(), 1-span[1]+v*span[1])
        if deck:
            y += rng.random()
        elif direction[1, 1] < 0:
            y = 1-v[:, None]*span[1] + np.zeros_like(x)
        tint = rng.uniform(.93, 1.055)
        for c in CHANNELS:
            tile = tiles[kind, c]
            sample = cv2.remap(tile, (x*tile.shape[1]-.5).astype('f'),
                               (y*tile.shape[0]-.5).astype('f'), cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_WRAP)
            if c == 'normal' and not deck and direction[1, 1] < 0:
                sample[:, :, 1] = 255-sample[:, :, 1]
            if c == 'albedo':
                sample = cv2.convertScaleAbs(sample, alpha=tint)
            pages[c][rect] = sample
    return pages


def bake(root, shared, blob):
    mats = shared['materials']['materials']
    groups = dict(read_groups(blob)[2])
    tiles = {(kind, c): cv2.imread(str(OUT / f'{kind}_{c}.png'), -1)
             for kind in ('deck', 'wall') for c in (*CHANNELS, 'height')}
    assert all(a.shape[:2] == (2048, 2048) for a in tiles.values())
    layers = root['mesh_paint_layers']
    section = root['game_design']['impact_paint']
    targets = {row['material_id']: row for row in section['surfaces']+section['additional_surfaces']}
    if 163 not in targets:
        # The existing loading-room rule still addresses this private material.
        assert any(r.get('id') == 'son-sinyal-impact-paint-ss_ops_loading'
                   for r in root['game_design']['rules_v2'])
        assert len(targets) < 40
        targets[163] = dict(object='ss_ops_loading', material_id=163,
                            resolution=512, profile='painted_steel')
        section['additional_surfaces'].append(targets[163])
    cache = {}

    def bind(slot, name, maps):
        row = targets[slot]
        key = row['object']+'#'+str(slot)
        assert row['resolution'] == (512 if slot >= 157 else 256)
        if key in layers:
            stack = layers[key]['layers']
            if len(stack) != 1 or stack[0]['name'] != 'Background':
                raise ValueError('Refusing to discard custom paint layers on '+key)
            del layers[key]
        mat = mats[slot]
        for c, pixels in maps.items():
            suffix = '.jpg' if c == 'albedo' else '.png'
            path = f'assets/station/interior_{name}_{c}{suffix}'
            if path not in cache:
                cache[path] = replace_or_append_texture(shared, blob, path, c, pixels, root)
            mat[c+'Property']['texture'] = path
        if 'height' not in maps:
            mat['heightProperty'].pop('texture', None)
        mat.update(roughnessTexChannel=0, metallicTexChannel=0, normalStrength=1.0)

    for slot, (kind, sx, sy, rotation, dx, dy) in PLACEMENT.items():
        bind(slot, kind, {c: tiles[kind, c] for c in (*CHANNELS, 'height')})
        mats[slot]['uvTransform'].update(scale=[sx, sy], rotationDegrees=rotation, offset=[dx, dy])
    for slot, name in enumerate(WALL_TARGETS, 157):
        assert targets[slot]['object'] == name
        pages = room(blob, groups[name], slot, tiles)
        bind(slot, str(slot), pages)
    for path, entry in cache.items():
        raw = np.frombuffer(blob, 'u1', entry['size'], entry['offset'])
        img = cv2.imdecode(raw, -1)
        assert img.shape[:2] == (entry['height'], entry['width']), path
    print(len(cache), 'embedded maps verified;', len(layers), 'unrelated stacks retained')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    paths = [RTP, Path(str(RTP)+'.shared'), Path(str(RTP)+'.bin')]
    stamp = [p.stat().st_mtime_ns for p in paths]
    root, shared = [json.loads(p.read_bytes()) for p in paths[:2]]
    if 'interior_deck_' in shared['materials']['materials'][101]['albedoProperty']['texture']:
        raise SystemExit('Interior finish already applied')
    blob = bytearray(paths[2].read_bytes())
    bake(root, shared, blob)
    if not args.apply:
        return
    backup = OUT / 'before'
    backup.mkdir(exist_ok=False)
    for p in paths:
        shutil.copy2(p, backup/p.name)
    staged = [p.with_name(p.name+'.interior-tmp') for p in paths]
    staged[2].write_bytes(blob)
    for p, data, indent in zip(staged, (root, shared), (2, None)):
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=indent,
                          separators=(',', ': ') if indent else (',', ':'))
        assert json.loads(text) == data
        p.write_text(text, encoding='utf-8')
    if stamp != [p.stat().st_mtime_ns for p in paths]:
        raise RuntimeError('Scene changed during bake')
    published = []
    try:
        for src, dst in reversed(list(zip(staged, paths))):
            src.replace(dst)
            published.append(dst)
    except OSError:
        for dst in published:
            shutil.copy2(backup/dst.name, dst)
        raise
    print('Published', RTP, 'backup', backup)


if __name__ == '__main__':
    main()
