"""Offline 32x32 occupancy probe for scatter components before optional wood QEM."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def read_oak():
    path = Path('x64/Release/assets/vegetation/island/forest_oak_a.glb')
    buf = path.read_bytes()
    end = 20 + struct.unpack_from('<I', buf, 12)[0]
    doc = json.loads(buf[20:end])
    assert doc['nodes'] == [{'mesh': 0, 'name': 'Tree_English_Oak_Forest_01_A'}]

    def read(i):
        a = doc['accessors'][i]
        view = doc['bufferViews'][a['bufferView']]
        assert 'byteStride' not in view
        dtype = {5126: '<f4', 5123: '<u2', 5125: '<u4'}[a['componentType']]
        offset = end + 8 + view.get('byteOffset', 0) + a.get('byteOffset', 0)
        return np.frombuffer(buf, dtype, a['count'] * (3 if a['type'] == 'VEC3' else 1), offset)

    leaves, bark = doc['meshes'][0]['primitives']
    assert doc['materials'][leaves['material']]['alphaMode'] == 'MASK'
    return [(read(p['attributes']['POSITION']).reshape(-1, 3),
             read(p['indices']).astype(np.int64).reshape(-1, 3)) for p in (leaves, bark)]


def mask(points, axis, ref):
    x = points @ axis
    y = points[:, 1]
    low, span = ref
    cells = np.clip(np.floor((np.stack([x, y], axis=1) - low) * 32 / span), 0, 31)
    return set((cells[:, 0] + 32 * cells[:, 1]).astype(int))


def measure(parts, plan=None):
    pos = np.concatenate([p for p, _ in parts])
    tri = np.concatenate([parts[0][1], parts[1][1] + len(parts[0][0])])
    lo, hi = pos.min(0), pos.max(0)
    cell = max(np.float32(np.linalg.norm(hi - lo) * 1e-5), 1e-7)
    key = np.floor((pos - lo) / cell + .5).astype(np.int64)
    _, weld = np.unique(key, axis=0, return_inverse=True)
    weld = weld.ravel()
    n = weld.max() + 1
    a, b, c = weld[tri].T
    graph = coo_matrix((np.ones(2 * len(a)), (np.r_[a, a], np.r_[b, c])), shape=(n, n))
    _, roots = connected_components(graph, directed=False)
    _, first, ids = np.unique(roots[a], return_index=True, return_inverse=True)
    ids = first.argsort().argsort()[ids.ravel()]
    count = len(first)
    vc = np.zeros(len(pos), int)
    vc[tri.ravel()] = np.repeat(ids, 3)
    xyz = pos[tri].astype(float)
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    weight = np.maximum(np.linalg.norm(cross, axis=1) / 2, 1e-12)
    area = np.bincount(ids, weight)
    centers = np.stack([np.bincount(ids, weight * x) / area for x in xyz.mean(1).T], axis=1)
    bottom, top = np.full(count, np.inf), np.full(count, -np.inf)
    np.minimum.at(bottom, ids, xyz[:, :, 1].min(1))
    np.maximum.at(top, ids, xyz[:, :, 1].max(1))
    anchor = (bottom <= lo[1] + cell) | (top - bottom >= (hi[1]-lo[1])*.25) | (area >= .08*area.sum())
    hashes = np.arange(count, dtype=np.uint32) ^ np.uint32(0x5CA77E2D ^ len(tri))
    hashes ^= hashes >> 16
    hashes *= np.uint32(0x7feb352d)
    hashes ^= hashes >> 15
    hashes *= np.uint32(0x846ca68b)
    hashes ^= hashes >> 16
    bands = np.minimum(15, ((pos[:, 1].astype(float)-lo[1])*16/(float(hi[1])-lo[1])).astype(int))
    limit = np.full(count, np.inf)
    for dx, dz in [(1,0),(2,1),(1,1),(1,2),(0,1),(-1,2),(-1,1),(-2,1)]:
        for sign in (-1, 1):
            axis = np.array([dx, 0, dz], float)*sign
            projection = pos @ axis
            hull = np.full(16, -np.inf)
            np.maximum.at(hull, bands, projection)
            delta = projection - (centers @ axis)[vc]
            ok = delta > 0
            np.minimum.at(limit, vc[ok], 1 + (hull[bands[ok]]-projection[ok])/delta[ok])
    for tree in ([False] if plan else [False, True]):
        keep_all = anchor | ((np.bincount(ids) > 4) & tree)
        order = np.flatnonzero(~keep_all)
        order = order[np.argsort(hashes[order])]
        running = area[order].cumsum()
        for keep in (.5, .2, .05):
            num = np.searchsorted(running, running[-1]*max(.32 if tree else 0, keep))+1
            kept = keep_all.copy()
            kept[order[:num]] = True
            scale = np.minimum(limit, min(2.5, (running[-1]/running[num-1])**(.5 if tree else .75)))
            scale[keep_all] = 1
            result = pos.astype(float).copy()
            for k in [0, 2]:
                center = centers[vc, k]
                result[:, k] = center + (pos[:, k]-center)*scale[vc]
            result = result[kept[vc]]
            scores = []
            for angle in np.deg2rad([0, 45, 90, 135]):
                axis = np.array([np.cos(angle), 0, np.sin(angle)])
                projected = np.stack([pos @ axis, pos[:, 1]], axis=1)
                frame = projected.min(0), np.ptp(projected, axis=0)
                ref, test = mask(pos, axis, frame), mask(result, axis, frame)
                scores.append(round(len(ref & test)/len(ref | test), 4))
            if plan:
                hosts = np.array([vc[r['vertices'][0]] for r in plan['branchRanges']])
                leaves = vc[len(parts[0][0])::6]
                parents = np.array(plan['leafOwners'][::2], int)
                lost = ~kept[hosts]
                details = (lost.sum(), (lost[parents] & kept[leaves]).sum())
            else:
                bark = np.unique(ids[len(parts[0][1]):])
                details = (len(bark), (~kept[bark]).sum())
            print('tree' if tree else 'old', keep, len(tri), kept[ids].sum(), details, scores)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        for path in sorted(Path(sys.argv[1]).glob('*/seed1_geometry.json')):
            data = json.loads(path.read_text())['lod0']
            print(path.parent.name)
            parts = []
            for name in ('bark', 'leaf'):
                base = path.parent / ('lod0_' + name)
                p = np.fromfile(base.with_suffix('.position.bin'), '<f4').reshape(-1, 3)
                indices = base.with_suffix('.index.bin')
                dtype = '<u2' if indices.stat().st_size == data[name]*6 else '<u4'
                parts.append((p, np.fromfile(indices, dtype).astype(np.int64).reshape(-1, 3)))
            measure(parts, data)
    print('forest_oak_a')
    measure(read_oak())
