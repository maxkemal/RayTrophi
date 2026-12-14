"""Offline RTP8 check for the RoadValley finish and low-resolution impact UVs."""
import json
import mmap
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'son_sinyal'))
from apply_interior_pbr import CHANNELS, PLACEMENT, RTP, SIZE, WALL_TARGETS, read_groups


def verify_uv(blob, record, slot, resolution):
    _, _, _, count, length, start, faces = record
    uv = np.frombuffer(blob, '<f4', 2*count, start+24*count).reshape(-1, 2)
    ids = np.frombuffer(blob, '<u2', count, start+32*count)
    idx = np.frombuffer(blob, '<u4', length, faces).reshape(-1, 3)
    selected = idx[ids[idx[:, 0]] == slot]
    assert selected.size and np.all(ids[selected] == slot)
    triangles = uv[selected]
    assert triangles.min() >= 0 and triangles.max() <= 1
    occupied = np.zeros((resolution, resolution), bool)
    pixels = resolution-1
    for tri in triangles:
        a, b = tri[1:]-tri[0]
        area = a[0]*b[1]-a[1]*b[0]
        assert abs(area) >= 1.e-10
        x0, y0 = (tri.min(0)*pixels).astype(int)
        x1, y1 = (tri.max(0)*pixels).astype(int)
        x = np.arange(x0, x1+1, dtype='f')/pixels-tri[0, 0]
        y = np.arange(y0, y1+1, dtype='f')[:, None]/pixels-tri[0, 1]
        u = (x*b[1]-y*b[0])/area
        v = (a[0]*y-a[1]*x)/area
        inside = (u > .0001) & (v > .0001) & (u+v < .9999)
        cells = occupied[y0:y1+1, x0:x1+1]
        assert not (cells & inside).any(), (slot, 'overlapping impact UV')
        cells |= inside
    assert occupied.any()


def check(blob):
    root = json.loads(RTP.read_bytes())
    shared = json.loads(Path(str(RTP)+'.shared').read_bytes())
    textures = {t['original_name']: t for t in shared['textures']}
    groups = dict(read_groups(blob)[2])
    section = root['game_design']['impact_paint']
    rows = section['surfaces']+section['additional_surfaces']
    targets = {row['material_id']: row for row in rows}
    assert len(rows) == len(targets) <= 40
    assert root['next_texture_id'] > max(t['id'] for t in shared['textures'])
    verified = set()
    for slot in [*PLACEMENT, *range(157, 157+len(WALL_TARGETS))]:
        mat = shared['materials']['materials'][slot]
        row = targets[slot]
        name = row['object']
        assert row['resolution'] == (256 if slot in PLACEMENT else 512)
        verify_uv(blob, groups[name], slot, row['resolution'])
        dims = 2048 if slot in PLACEMENT else SIZE
        for channel in (*CHANNELS, 'height') if slot in PLACEMENT else CHANNELS:
            path = mat[channel+'Property']['texture']
            assert path.startswith('assets/station/interior_')
            if path in verified:
                continue
            entry = textures[path]
            assert entry['usage'] == channel and entry['mode'] == 'embed'
            buf = np.frombuffer(blob, 'u1', entry['size'], entry['offset'])
            img = cv2.imdecode(buf, -1)
            assert img.shape[:2] == (dims, dims) and img.std() > 1
            if channel == 'normal':
                assert np.all(img[:, :, 0] >= 127)
            verified.add(path)
        if slot in PLACEMENT:
            assert np.prod(mat['uvTransform']['scale']) < 11
        else:
            assert mat['uvTransform']['scale'] == [1, 1]
    print('PASS', len(verified), 'maps, 17 non-overlapping impact targets,', len(rows), 'total')


if __name__ == '__main__':
    with Path(str(RTP)+'.bin').open('rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
            check(data)
