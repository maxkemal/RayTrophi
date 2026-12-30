"""Body mesh from section data: one connected quad cage, Catmull-Clark subdivided, skinned to the rig.

    python body_cage.py BODY.json --out DIR [--levels 2]

The cage topology depends only on section counts, so every individual made from one body file has the
same vertex numbers. The left half is built and mirrored; midline vertices are shared.
"""
import argparse, json, pathlib
import numpy as np
import rig_motion as rm
import head_binding as hb

HALF = 8            # quads from the top midline to the bottom midline
LIP = 5             # row of the mouth line
LEG = (5, 7)        # rows of trunk faces replaced by a leg
LIFT = (.30, .40, .25)              # how far the lid rings lie over the eyeball, in eyeball radii
TUCK = (.0280, .0120, .0095, .0090, .0160)      # how far the lower lip rises behind the upper one, corner to front
SKIN = ("Body", "Mouth", "Nose")    # Mouth and Nose carry no fur; Nose is also the dark rim of the eye


class Cage:
    def __init__(self):
        self.points, self.weights, self.faces, self.soft = [], [], [], set()
        self.group, self.groups = 0, []            # part of the skin each face belongs to, an index into SKIN

    def add(self, p, w):
        self.points.append(np.array(p, float)); self.weights.append(dict(w)); return len(self.points) - 1

    def face(self, *ids):
        ids = [v for k, v in enumerate(ids) if v != ids[k - 1]]
        if len(ids) > 2:
            self.faces.append(ids); self.groups.append(self.group)

    def bridge(self, a, b):
        for k in range(len(a)):
            n = (k + 1) % len(a); self.face(a[k], a[n], b[n], b[k])


def section(row, j):
    tz, ty, bz, by, w, f, up, down = row
    a = np.pi * j / HALF; c, s = np.cos(a), max(np.sin(a), 0.0)
    if j <= HALF / 2:
        e = up; t = f * (1 - max(c, 0) ** e)
    else:
        e = down; t = f + (1 - f) * max(-c, 0) ** e
    x = 0.0 if j in (0, HALF) else w * s ** e
    return np.array([x, ty + (by - ty) * t, tz + (bz - tz) * t])


class Chain:
    """Smooth weights along a run of joints."""
    def __init__(self, rig, names):
        self.names = names; self.p = np.array([rig.rest[n] for n in names]); self.p[:, 0] = 0
        self.arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]

    def at(self, q, blend=0.45, below=0.0):
        """blend: half width of the change-over; below: moves it past the joint, in half widths."""
        q = np.array([0, q[1], q[2]]); best = (1e9, 0)
        for k in range(len(self.p) - 1):
            d = self.p[k + 1] - self.p[k]; t = np.clip((q - self.p[k]) @ d / (d @ d), 0, 1)
            gap = np.linalg.norm(q - self.p[k] - t * d)
            if gap < best[0]:
                best = (gap, self.arc[k] + t * np.linalg.norm(d))
        s = best[1]; seg = np.diff(self.arc); w = {}
        bone = min(np.searchsorted(self.arc, s, "right") - 1, len(seg) - 1)
        w[self.names[bone]] = 1.0
        for joint, a, b in ((bone, bone - 1, bone), (bone + 1, bone, bone + 1)):
            if 0 <= a and b < len(seg):
                r = blend * min(seg[a], seg[b]); u = np.clip((s - self.arc[joint] + r * (1 - below)) / (2 * r), 0, 1)
                u = u * u * (3 - 2 * u)
                if u <= 0 and joint == bone:
                    w = {self.names[a]: 1.0}
                elif 0 < u < 1:
                    w = {self.names[a]: 1 - u, self.names[b]: u}
        return w


def blend(a, b, u):
    out = {k: v * (1 - u) for k, v in a.items()}
    for k, v in b.items():
        out[k] = out.get(k, 0) + v * u
    return {k: v for k, v in out.items() if v > 1e-6}


def smooth(u):
    u = min(max(u, 0.0), 1.0); return u * u * (3 - 2 * u)


def build(rig, body):
    c = Cage(); trunk = body["trunk"]
    spine = Chain(rig, ["pelvis", "spine.1", "spine.2", "spine.3", "chest", "neck.1", "neck.2", "neck.3", "head", "head.tip"])
    tail = Chain(rig, ["pelvis", "tail.1", "tail.2", "tail.3", "tail.4", "tail.tip"])
    tails, bodies, heads = trunk["tail"][::-1], trunk["body"], trunk["head"]
    first, skull = len(tails), len(tails) + len(bodies)
    rows = tails + bodies + heads; last = len(rows) - 1; grid = []
    for i, row in enumerate(rows):
        ring = []
        for j in range(HALF + 1):
            p = section(row, j); middle = (section(row, 0) + section(row, HALF)) / 2
            w = tail.at(middle) if i < first else {"pelvis": 1.0} if i == first else spine.at(middle)
            w = hb.ring_weights(w, i-skull, j, body)
            ring.append(c.add(p, w))
        grid.append(ring)
    # Trunk skin near a limb root follows the limb: the shoulder blade above, the upper arm below it.
    for name, limb in body["legs"].items():
        a, b = (first + k for k in limb["faces"])
        # ONB-1B: author the shared coarse opening *before* subdivision and
        # root weight blending. The 12-vertex seam/face order is unchanged.
        if "seam_m" in limb:
            top, low = LEG
            loop = [grid[b][top+1]] + [grid[i][top] for i in range(b,a-1,-1)] + [grid[a][top+1]] + [grid[i][low] for i in range(a,b+1)]
            seam = np.asarray(limb["seam_m"],float)
            if seam.shape != (len(loop),3) or not np.isfinite(seam).all() or np.any(seam[:,0]<=0):
                raise ValueError("invalid_body_definition: leg seam_m")
            for v,p in zip(loop,seam): c.points[v]=p.copy()
        root, back, ahead, shares = {"front": (["scapula", "upper", "lower"], 1.2, 3.5, [0, .35, .65, .85, .9, .9, .75, .35]),
                               "hind": (["upper", "lower"], 2.0, 2.0, [0, 0, .08, .25, .45, .6, .5, .2])}[name]
        chain = Chain(rig, [f"left_{name}.{k}" for k in root])
        for i in range(a - 3, b + 4):
            along = smooth(1 - max(0, (a - i) / back, (i - b) / ahead))   # a long reach back folds the flank
            for j in range(1, HALF):
                v = grid[i][j]; c.weights[v] = blend(c.weights[v], chain.at(c.points[v]), shares[j] * along)

    c.soft = {v for ring in grid[first + 1:skull - 2] for v in ring}
    skip = set()
    for limb in body["legs"].values():
        a, b = (first + k for k in limb["faces"])
        skip |= {(i, j) for i in range(a, b) for j in range(*LEG)}
    ear = body["ear"]; row0, j0, j1 = ear["faces"]; row0 += skull
    skip |= {(row0, j) for j in range(j0, j1)}
    eye = body["eye"]; ei, ej = eye["face"]; ei += skull; skip |= {(ei + p, ej + q) for p in (0, 1) for q in (0, 1)}
    corner = skull + trunk["mouth"]["corner"]

    # Mouth: from the corner forward the lip row splits into an upper and a lower lip with a pocket inside.
    fine = trunk["mouth"]["rise"] / .006          # millimetre details of lips and nose, 1 on the wolf
    line = trunk["mouth"]["line"]; deep = min(fine, (line[-1][0] - line[0][0]) / .074)      # their depth, less in a short mouth
    seal = trunk["mouth"].get("seal", 0.0)        # 0: lower lip tucked straight up behind the upper one, 1: closed across a sloping mouth
    steep = (line[0][1] - line[-1][1]) / (line[-1][0] - line[0][0])
    upper, lower, palate, floor = {}, {}, {}, {}
    for k, (z, y) in enumerate(line):
        i = corner + k; v = grid[i][LIP]; x = c.points[v][0] * (1.0 if k else .98)
        c.points[v] = np.array([x, y, z]); upper[i] = lower[i] = v
        if k:
            up = (TUCK[min(k - 1, 3)] if k < len(line) - 1 else TUCK[-1]) * fine
            lower[i] = c.add([x * (.86 + .1 * seal), y + up, z + up * steep * seal - (.009 if k == len(line) - 1 else .003) * deep * (1 - seal)], {"jaw": 1.0})
            palate[i] = c.add([0, y + (trunk["mouth"]["rise"] if k < len(line) - 1 else -.002 * fine), z - .002 * deep], {"head": 1.0})
            floor[i] = c.add([0, y - .004 * fine, z - .006 * deep], {"jaw": 1.0})
        else:
            palate[i] = c.add([0, y + .004 * fine, z], {"head": 1.0}); floor[i] = c.add([0, y - .003 * fine, z], {"head": .5, "jaw": .5})
    for i in range(skull + 1, last + 1):         # the jaw bone carries everything under the mouth line
        for j in range(LIP, HALF + 1):
            v = grid[i][j]
            if i == corner and j == LIP:
                c.weights[v] = {"head": .55, "jaw": .45}
            elif j > LIP:
                share = smooth((i - skull) / (corner + 1 - skull)) * (.7 if j == LIP + 1 and i <= corner else 1)
                c.weights[v] = blend(c.weights[v], {"jaw": 1.0}, share)
            elif i > corner:
                c.weights[v] = {"head": 1.0}

    for i in range(last):
        for j in range(HALF):
            if (i, j) in skip:
                continue
            q = [grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]]
            if i >= corner and j == LIP:
                q[0], q[3] = lower[i], lower[i + 1]
            c.face(*q)
    for i in range(corner, last):
        c.group = 1 if i > corner else 2      # dark skin where the lips meet
        c.face(upper[i], palate[i], palate[i + 1], upper[i + 1]); c.face(floor[i], lower[i], lower[i + 1], floor[i + 1])
    c.group = 2; c.face(upper[corner], floor[corner], palate[corner]); c.group = 0

    # Snout end: a nose pad ring on the upper jaw, a plain cap on the chin.
    tz, ty, bz, by, w = trunk["nose"]; g = grid[last]; head = {"head": 1.0}
    hole = trunk["nostril"]; o = np.array(hole["center"])
    a, b = np.radians(hole.get("turn", [0.0, 0.0]))      # opening turned outward, then upward
    side, rise, inward = np.array([np.cos(a), 0, -np.sin(a)]), np.array([-np.sin(a) * np.sin(b), np.cos(b), -np.cos(a) * np.sin(b)]), -np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    n0 = c.add([0, ty, tz - .003 * fine], head); n1 = c.add([w * .85, ty - .001 * fine, tz - .003 * fine], head)
    n2 = c.add([w, (ty + by) / 2 + .002 * fine, (tz + bz) / 2 + .001 * fine], head); n3 = c.add([w * .55, by + .001 * fine, bz], head)
    if "turn" in hole:                                   # the wing of the nose follows an opening on the side
        for n, up in ((n1, 1.7), (n2, -1.7)):
            c.points[n] = o + side * hole["size"][0] * 2.2 + rise * hole["size"][1] * up
    n4 = c.add([0, by, bz + .001 * fine], head); m = c.add([0, (ty + by) / 2 + .001 * fine, tz + .004 * fine], head)
    c.face(g[0], g[1], n1, n0); c.face(g[1], g[2], n2, n1); c.face(g[2], g[3], n3, n2)
    c.face(g[3], g[4], n4, n3); c.face(g[4], upper[last], palate[last], n4)
    pad = 2 if trunk.get("nose_pad", True) else 0; c.group = pad; c.face(m, n2, n3, n4)      # without a pad only the nostrils are dark
    base = [n0, n1, n2, m]
    for scale, depth in ((1.5, 0), (1.0, .0005 * fine), (.8, hole["depth"])):
        ring = [c.add(o + side * hole["size"][0] * a * scale + rise * hole["size"][1] * b * scale + inward * depth, head) for a, b in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        c.group = 2 if scale == .8 else pad; c.bridge(base, ring); base = ring
    c.face(*base); c.group = 0
    d = c.add([0, (c.points[floor[last]][1] + c.points[g[HALF]][1]) / 2, c.points[lower[last]][2] + .004 * fine], {"jaw": 1.0})
    c.face(lower[last], g[6], d, floor[last]); c.face(g[6], g[7], g[8], d)

    z, y = trunk["tail_tip"]; t = c.add([0, y, z], {"tail.4": 1.0}); g = grid[0]
    for j in range(0, HALF, 2):
        c.face(g[j], g[j + 1], g[j + 2], t)

    # Ear: a flattened cup; the middle front vertex is pushed back to hollow it.
    loop = [grid[row0][j] for j in range(j0, j1 + 1)] + [grid[row0 + 1][j] for j in range(j1, j0 - 1, -1)]
    yaw = np.radians(ear["yaw"]); across = np.array([np.cos(yaw), -.25, -np.sin(yaw)]); front = np.array([np.sin(yaw), 0, np.cos(yaw)])
    for k, (x, y, z, wide, back, hollow) in enumerate(ear["rings"]):
        o = np.array([x, y, z]); s = [-1, 0, 1, 1, 0, -1]; f = [-.5, -1, -.5, .55, None, .55]
        w = {"left_ear": 1.0} if k == 0 else {"left_ear": .5, "left_ear.mid": .5} if k == 1 else {"left_ear.mid": 1.0}
        ring = [c.add(o + across * wide * a * (1 if b is not None and b < 0 else .92) +
                      front * (back * b if b is not None else back * .55 - hollow), w) for a, b in zip(s, f)]
        c.bridge(loop, ring); loop = ring
    t = c.add(ear["tip"], {"left_ear.mid": 1.0})
    for k in range(0, 6, 2):
        c.face(loop[k], loop[(k + 1) % 6], loop[(k + 2) % 6], t)
    for v in [grid[row0][j] for j in range(j0, j1 + 1)] + [grid[row0 + 1][j] for j in range(j0, j1 + 1)]:
        c.weights[v] = blend(c.weights[v], {"left_ear": 1.0}, .3)

    # Eye: four skin quads are replaced by rings of eight; the lids lie on the eyeball, a pocket sits behind it.
    o = np.array(eye["center"]); out = rm.unit(np.array([1, .10, eye["forward"]])); ahead = rm.unit(np.cross(out, [0, 1, 0]))
    ahead = ahead * np.sign(ahead[2]); upv = np.cross(ahead, out); upv = upv * np.sign(upv[1]); a = np.radians(eye["slant"])
    ax, ay = ahead * np.cos(a) - upv * np.sin(a), upv * np.cos(a) + ahead * np.sin(a)      # inner corner sits lower
    base = [grid[ei + p][ej + q] for p, q in ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1))]
    # GÖZ-1 (A): capture original head cage triangles before expanding the 8 eye-frame vertices.
    head_tris = []
    for i_g in range(skull, len(grid) - 1):
        row_a, row_b = grid[i_g], grid[i_g + 1]
        for j_g in range(len(row_a) - 1):
            p00, p10, p11, p01 = c.points[row_a[j_g]].copy(), c.points[row_b[j_g]].copy(), c.points[row_b[j_g + 1]].copy(), c.points[row_a[j_g + 1]].copy()
            head_tris.append((p00, p10, p11))
            head_tris.append((p00, p11, p01))

    def _project_along_out(pt_plane, fallback_depth):
        """Intersect line (pt_plane + t * out) with original head cage triangles; return (pt, hit)."""
        best_t = None; best_err = 1e9
        for ta, tb, tc in head_tris:
            e1, e2 = tb - ta, tc - ta
            h = np.cross(out, e2); det = float(e1 @ h)
            if abs(det) < 1e-10:
                continue
            inv = 1.0 / det
            s = pt_plane - ta
            u_b = float(s @ h) * inv
            if u_b < -1e-4 or u_b > 1.0 + 1e-4:
                continue
            q = np.cross(s, e1)
            v_b = float(out @ q) * inv
            if v_b < -1e-4 or u_b + v_b > 1.0 + 1e-4:
                continue
            t_hit = float(e2 @ q) * inv
            err = abs(t_hit - fallback_depth)
            if err < best_err:
                best_err = err; best_t = t_hit
        if best_t is None:
            return pt_plane + out * fallback_depth, False
        return pt_plane + out * best_t, True

    angles = (135, 90, 45, 0, -45, -90, -135, 180)
    r1_w, r1_h = eye["width"] * 1.22, eye["height"] * 1.50
    min_w, min_h = r1_w * 1.36, r1_h * 1.36  # ensures base >= 1.15 * ring0 where ring0 = mid(base, ring1)
    for k, d in enumerate(angles):
        u, v = np.cos(np.radians(d)), np.sin(np.radians(d))
        rel = c.points[base[k]] - o
        px0, py0, pd = float(rel @ ax), float(rel @ ay), float(rel @ out)
        px, py = px0, py0
        proj = (px / min_w) * u + (py / min_h) * v
        moved = False
        if proj < 1.0:
            px += (1.0 - proj) * u * min_w
            py += (1.0 - proj) * v * min_h
            moved = True
        e_norm = float(np.hypot(px / min_w, py / min_h))
        if e_norm < 1.0 and e_norm > 1e-9:
            px /= e_norm; py /= e_norm; moved = True
        if moved:
            # Stay on the original head cage surface and clear of the mirror plane (x >= 0.004).
            proj_pt, hit = _project_along_out(o + ax * px + ay * py, pd)
            if not hit or proj_pt[0] < 0.004:
                lo_s, hi_s = 0.0, 1.0
                best_pt = c.points[base[k]].copy()
                for _ in range(8):
                    ms = 0.5 * (lo_s + hi_s)
                    cand, ok = _project_along_out(o + ax * (px0 + (px - px0) * ms) + ay * (py0 + (py - py0) * ms), pd)
                    if ok and cand[0] >= 0.004:
                        best_pt = cand; lo_s = ms
                    else:
                        hi_s = ms
                proj_pt = best_pt
            c.points[base[k]] = proj_pt
    base_pts = [c.points[v].copy() for v in base]
    base_depths = [float((p - o) @ out) for p in base_pts]
    r2_depths = []
    for d in angles:
        f2 = ax * eye["width"] * np.cos(np.radians(d)) + ay * eye["height"] * np.sin(np.radians(d))
        r2_depths.append(np.sqrt(max((eye["radius"] * (1 + LIFT[2])) ** 2 - f2 @ f2, (eye["radius"] * .38) ** 2)))
    r1_pts = []
    for k, d in enumerate(angles):
        u, v = np.cos(np.radians(d)), np.sin(np.radians(d))
        flat1 = ax * r1_w * u + ay * r1_h * v
        d1 = 0.45 * base_depths[k] + 0.55 * r2_depths[k]
        r1_pts.append(o + flat1 + out * d1)
    r0_pts = [0.5 * (bp + p1) for bp, p1 in zip(base_pts, r1_pts)]
    has_lids = "left_lid.upper" in rig.names
    for ring_idx, (wide, high, lift, moves) in enumerate(((1.75, 2.3, LIFT[0], 0), (1.22, 1.5, LIFT[1], .45), (1.0, 1.0, LIFT[2], 1), (.96, .92, None, 1))):
        ring = []; c.group = 0 if lift else 2
        for k, d in enumerate(angles):
            u, v = np.cos(np.radians(d)), np.sin(np.radians(d))
            if ring_idx == 0:
                pt = r0_pts[k]
            elif ring_idx == 1:
                pt = r1_pts[k]
            else:
                flat = ax * eye["width"] * wide * u + ay * eye["height"] * high * v
                depth = -.004 if lift is None else np.sqrt(max((eye["radius"] * (1 + lift)) ** 2 - flat @ flat, (eye["radius"] * .38) ** 2))
                pt = o + flat + out * depth
            # The margins follow the lid bones, the two corners stay on the skull.
            lid = moves * min(1, abs(v) * 1.8) if has_lids else 0
            ring.append(c.add(pt, blend(head, {"left_lid.upper" if v > 0 else "left_lid.lower": 1.0}, lid)))
        c.bridge(base, ring); base = ring
    m = c.add(o - out * .005, head)
    for k in range(0, 8, 2):
        c.face(base[k], base[k + 1], base[(k + 2) % 8], m)
    c.group = 0

    for name, limb in body["legs"].items():
        leg = f"left_{name}"; a, b = (first + k for k in limb["faces"])
        names = [f"{leg}.{k}" for k in (["scapula"] if name == "front" else []) + ["upper", "lower", "wrist", "toe", "tip"]]
        chain = Chain(rig, names); top, low = LEG
        # front, lateral front to back, back, medial back to front
        loop = [grid[b][top + 1]] + [grid[i][top] for i in range(b, a - 1, -1)] + [grid[a][top + 1]] + [grid[i][low] for i in range(a, b + 1)]
        turn = np.radians(np.arange(12) * 30)
        front_x = np.asarray(limb.get("ring_front_x_m",np.zeros(len(limb["rings"]))),float)
        if front_x.shape != (len(limb["rings"]),) or not np.isfinite(front_x).all() or np.max(np.abs(front_x))>.15:
            raise ValueError("invalid_body_definition: ring_front_x_m")
        for k, (fz, fy, bz, by, cx, w) in enumerate(limb["rings"]):
            # Optional coarse ring skew: the side-bearing extensor mass shifts
            # the cranial endpoint, not individual refined surface vertices.
            f, r = np.array([cx+front_x[k], fy, fz]), np.array([cx, by, bz]); mid, half = (f + r) / 2, (f - r) / 2
            weight = chain.at(mid, .12, 1.2)   # a ring shared half and half goes flat when the wrist folds
            if k < 2:
                weight = blend(weight, {"chest" if name == "front" else "pelvis": 1.0}, {"front": (.05, 0), "hind": (.22, .06)}[name][k])
            ring = [c.add(mid + half * np.cos(t) + np.array([w * np.sin(t), 0, 0]), weight) for t in turn]
            c.bridge(loop, ring); loop = ring
            if k < 3:
                c.soft |= set(ring)
        toes = limb["toes"]; toe = {f"{leg}.toe": .35, f"{leg}.tip": .65}
        tip = {f"{leg}.tip": 1.0}
        if "hoof" in toes:                        # one horny wall from the coronet to the ground: front z, back z, half width
            fz, bz, w = toes["hoof"]; start = np.array([c.points[v] for v in loop]); c.group = 2
            ground = np.array([[start[0][0] + w * np.sin(t), .002, (fz + bz) / 2 + (fz - bz) / 2 * np.cos(t)] for t in turn])
            for out, down in ((.30, .12), (.97, .90), (.96, 1.0)):
                ring = [c.add(p + (q - p) * np.array([out, down, out]), tip) for p, q in zip(start, ground)]
                c.bridge(loop, ring); loop = ring
            c.face(*loop); c.group = 0; continue
        for k, ids in enumerate(([1, 2, 3, 4, 5], [0, 1, 5, 6], [11, 0, 6, 7], [11, 7, 8, 9, 10])):
            base = [loop[q] for q in ids]; start = np.array([c.points[v] for v in base]); o = start.mean(0)
            forward = np.array([toes["spread"] * (1.5 - k) / toes["length"][k] * 2, 0, 1]); size = toes["length"][k]
            for step, wide, high, lift, w in ((.30, 1.10, 1.12, .004, toe), (.78, 1.10, .92, .000, tip), (1.0, .86, .62, -.001, tip)):
                ring = []
                for p in start:
                    q = o + forward * size * step; q = q + np.array([(p[0] - o[0]) * wide, 0, 0])
                    tall = (p[1] - start[:, 1].min()) / np.ptp(start[:, 1])
                    q[1] = .002 + (toes["height"] + lift) * high * tall + (.004 if step == 1.0 else 0)
                    ring.append(c.add(q, w))
                c.bridge(base, ring); base = ring
            c.face(*base)
    return mirror(c)


def mirror(c):
    used = sorted({v for f in c.faces for v in f}); at = {v: k for k, v in enumerate(used)}  # drops skin replaced by legs
    c.points = [c.points[v] for v in used]; c.weights = [c.weights[v] for v in used]; c.faces = [[at[v] for v in f] for f in c.faces]; soft = {at[v] for v in c.soft if v in at}
    n = len(c.points); index, points, weights = [], list(c.points), list(c.weights)
    for v in range(n):
        if abs(c.points[v][0]) < 1e-9:
            index.append(v)
        else:
            index.append(len(points)); points.append(c.points[v] * [-1, 1, 1])
            weights.append({k.replace("left_", "right_", 1): w for k, w in c.weights[v].items()})
    faces = orient(c.faces)
    return np.array(points), weights, faces + [[index[v] for v in f[::-1]] for f in faces], soft | {index[v] for v in soft}, c.groups * 2


def orient(faces):
    """Consistent winding by walking over shared edges, outward decided by the caller's volume test."""
    edges = {}
    for k, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edges.setdefault((min(a, b), max(a, b)), []).append(k)
    done, faces = {0}, [list(f) for f in faces]; todo = [0]
    while todo:
        k = todo.pop(); f = faces[k]
        for a, b in zip(f, f[1:] + f[:1]):
            for o in edges[(min(a, b), max(a, b))]:
                if o not in done:
                    g = faces[o]
                    if (a, b) in set(zip(g, g[1:] + g[:1])):
                        g.reverse()
                    done.add(o); todo.append(o)
    assert len(done) == len(faces), "cage is not one piece"
    return faces


def volume(points, faces):
    return sum(np.dot(points[f[0]], np.cross(points[f[k]], points[f[k + 1]])) for f in faces for k in range(1, len(f) - 1)) / 6


def subdivide(points, weights, faces, lines=()):
    n = len(points); fp = np.array([points[f].mean(0) for f in faces]); fw = np.array([weights[f].mean(0) for f in faces])
    edges, use = {}, []
    for k, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            e = edges.setdefault((min(a, b), max(a, b)), len(edges))
            if e == len(use):
                use.append([])
            use[e].append(k)
    keys = np.array(list(edges)); assert all(len(u) == 2 for u in use), f"open or non-manifold edges {[(points[a], points[b], len(use[k])) for (a, b), k in edges.items() if len(use[k]) != 2][:6]}"
    pair = np.array(use)
    def step(v, f):
        mid = (v[keys[:, 0]] + v[keys[:, 1]]) / 2; ep = (v[keys[:, 0]] + v[keys[:, 1]] + f[pair[:, 0]] + f[pair[:, 1]]) / 4
        val = np.zeros(n); fs, ms = np.zeros_like(v), np.zeros_like(v)
        for side in (0, 1):
            np.add.at(val, keys[:, side], 1); np.add.at(ms, keys[:, side], mid)
        for k, g in enumerate(faces):
            fs[g] += f[k]
        val = val[:, None]
        return np.vstack([(fs / val + 2 * ms / val + (val - 3) * v) / val, f, ep])
    base = n + len(faces); out = []
    for k, f in enumerate(faces):
        e = [base + edges[(min(a, b), max(a, b))] for a, b in zip(f, f[1:] + f[:1])]
        out += [[f[q], e[q], n + k, e[q - 1]] for q in range(len(f))]
    split = [(a, base + edges[(min(a, b), max(a, b))], b) for a, b in lines]     # cage edges, for display
    return step(points, fp), step(weights, fw), out, [p for a, m, b in split for p in ((a, m), (m, b))]


def normals(points, faces):
    f = np.array(faces); d = np.cross(points[f[:, 2]] - points[f[:, 0]], points[f[:, 3]] - points[f[:, 1]]); out = np.zeros_like(points)
    for k in range(4):
        np.add.at(out, f[:, k], d)
    return out / np.maximum(np.linalg.norm(out, axis=1), 1e-12)[:, None]


def sculpt(points, faces, body):
    """Muscle and bone forms: a spindle between two points raises (or sinks) the skin along its normal."""
    n = normals(points, faces); push = np.zeros(len(points))
    for m in body["muscles"]:
        for flip in (1, -1):
            a, b = (np.array(m[k]) * [flip, 1, 1] for k in ("from", "to")); d = b - a
            t = np.clip((points - a) @ d / (d @ d), 0, 1); near = a + t[:, None] * d
            r = np.linalg.norm(points - near, axis=1) / m["radius"]
            side = np.clip((points[:, 0] * flip) / .012 + .5, 0, 1)
            belly = .35 + .65 * np.sin(np.pi * np.clip(t, .04, .96)) if m.get("spindle", True) else 1.0
            push += m["height"] * belly * np.where(r < 1, (1 - r * r) ** 2, 0) * side
    return points + n * push[:, None]


def claws(body):
    """Separate curved cones on the toe tips (their own material), weighted to the tip joint."""
    parts = []
    for name, limb in body["legs"].items():
        *_, cx, w = limb["rings"][-1]; z = (limb["rings"][-1][0] * .6 + limb["rings"][-1][2] * .4); long, thick = limb["toes"]["claw"]
        for k, size in enumerate(limb["toes"]["length"]):
            x = cx + w * (.74, .25, -.25, -.74)[k]; base = np.array([x, limb["toes"]["height"] * .36, z + size * .86])
            for flip in (1, -1):
                v, f = [], []
                for i in range(5):
                    u = i / 4; o = base + [0, -.0075 * u * u, long * u]; rr = thick * (1 - u) ** .7 + 1e-5
                    v += [(o + rr * np.array([np.cos(a) * .8, np.sin(a) * 1.2, 0])) * [flip, 1, 1] for a in np.arange(8) * np.pi / 4]
                f = [[i * 8 + s, i * 8 + (s + 1) % 8, i * 8 + 8 + (s + 1) % 8, i * 8 + 8 + s][::flip] for i in range(4) for s in range(8)]
                parts.append((np.array(v), f, ("left_" if flip > 0 else "right_") + name + ".tip"))
    return parts


def lids(body):
    """How the lids close: the left eye's hinge line and the two angles in degrees (rig file, "lids")."""
    e = body["eye"]; out = rm.unit(np.array([1, .10, e["forward"]])); ahead = rm.unit(np.cross(out, [0, 1, 0])); ahead = ahead * np.sign(ahead[2])
    up = np.cross(ahead, out); up = up * np.sign(up[1]); a = np.radians(e["slant"]); up = up * np.cos(a) + ahead * np.sin(a)
    gap = 2 * np.degrees(np.arcsin(min(.95, e["height"] / (e["radius"] * (1 + LIFT[2]))))) + 6
    return dict(axis=np.cross(up, out).round(4).tolist(), upper=round(gap * 1.04, 1), lower=round(gap * .26, 1))


def split(m, group):
    """Vertex numbers and faces of one part of the skin; the points keep their order."""
    faces = [f for f, g in zip(m["faces"], m["groups"]) if g == group]
    used = np.unique(np.array(faces)); at = np.full(len(m["points"]), -1); at[used] = np.arange(len(used))
    return used, at[np.array(faces)].tolist()


def cone(base, axis, long, side, thick, wide, curve):
    """A tooth: 5 rings of 8, elliptic, bent along curve, closed at the root and sharp at the tip."""
    v = []
    for i in range(5):
        u = i / 4; o = base + axis * long * u + curve * long * u * u; r = (1 - u) ** .75 + .02
        v += [o + side * thick * r * np.cos(a) + np.cross(axis, side) * wide * r * np.sin(a) for a in np.arange(8) * np.pi / 4]
    f = [[i * 8 + s, i * 8 + (s + 1) % 8, i * 8 + 8 + (s + 1) % 8, i * 8 + 8 + s] for i in range(4) for s in range(8)]
    return np.array(v), f + [[7 - k for k in range(8)], [32 + k for k in range(8)]]


# Hair length in metres on a wolf-sized animal (hips at 0.645 m), by the start of the joint name after its side.
FUR = (("lid", .002), ("ear", .010), ("eye", .002), ("head", .013), ("jaw", .014), ("neck", .060), ("chest", .050), ("spine", .045), ("pelvis", .045), ("tail", .060),
       ("front.scapula", .050), ("front.upper", .035), ("front.lower", .016), ("hind.upper", .035), ("hind.lower", .018), ("front", .007), ("hind", .007))


def fur(rig, body, m, normal):
    """Per point of the whole skin: hair length, direction along the skin from root to tip, coat colour."""
    names = rig.names; bare = lambda n: n.replace("left_", "").replace("right_", ""); coat = body.get("coat", {})
    size = rig.rest["pelvis"][1] / .645 * coat.get("length", 1.0); W, P = m["weights"], m["points"]
    length = np.array([next((v for k, v in FUR if bare(n).startswith(k)), 0) for n in names]) * size; flow = np.zeros((len(names), 3))
    for k, n in enumerate(names):                        # away from the nose, down the limbs, out along tail and ears
        b = bare(n); kids = [c for c in names if rig.parent[c] == n and "contact" not in c]
        if b.startswith(("tail", "ear", "front", "hind")):
            d = rig.rest[kids[0]] - rig.rest[n] if kids else rig.rest[n] - rig.rest[rig.parent[n]]
            flow[k] = rm.unit(d + np.array([0, 0, -.35 * np.linalg.norm(d)]) * b.startswith(("front", "hind")))
        else:
            flow[k] = rm.unit(np.array([0, -.35, -1.0]))
    eye, tip = body["eye"]["center"][2], body["trunk"]["nose"][0]; snout = np.clip((P[:, 2] - eye) / (tip - eye), 0, 1)
    long = W @ length * (1 - .75 * snout); d = W @ flow; d = d - normal * (d * normal).sum(1)[:, None]; size = np.linalg.norm(d, axis=1)
    d = np.where(size[:, None] > 1e-6, d / np.maximum(size, 1e-6)[:, None], 0)
    back, side, belly, leg = (np.array(coat.get(k, v), float) for k, v in (("back", [.16, .14, .12]), ("side", [.34, .29, .23]), ("belly", [.62, .56, .47]), ("leg", [.45, .37, .27])))
    def ease(u):
        u = np.clip(u, 0, 1)[:, None]; return u * u * (3 - 2 * u)
    colour = side + (back - side) * ease((normal[:, 1] - .25) / .6); colour = colour + (belly - colour) * ease((-normal[:, 1] - .05) / .5)
    limb = W @ np.array([float(bare(n).startswith(("front", "hind")) and "scapula" not in n) for n in names])
    if "leg_top" in coat and coat["leg_top"] > 1e-6:
        lt = float(coat["leg_top"])
        limb = limb * ease(1.0 - (P[:, 1] - lt) / (0.25 * lt))[:, 0]
    colour = colour + (leg - colour) * ease(limb)
    if "muzzle" in coat:
        mz = np.array(coat["muzzle"], float)
        colour = colour + (mz - colour) * ease((snout - 0.55) / 0.30)
    ec = np.array(body["eye"]["center"], float); er = float(body["eye"]["radius"]); nose_y = float(body["trunk"]["nose"][1])
    if "throat" in coat:
        th = np.array(coat["throat"], float)
        ncw = W @ np.array([float(bare(n).startswith(("neck", "chest"))) for n in names])
        w_mb = ease((P[:, 2] - (ec[2] - 2.0 * er)) / (2.0 * er))[:, 0] * ease((ec[1] - 0.2 * er - P[:, 1]) / (1.8 * er))[:, 0] * ease((0.25 - normal[:, 1]) / 0.45)[:, 0]
        w_nc = ncw * ease((-normal[:, 1] + 0.15) / 0.45)[:, 0] * ease((normal[:, 2] + 0.55) / 0.65)[:, 0]
        colour = colour + (th - colour) * ease(np.maximum(w_mb, w_nc))
    if "eye_line" in coat:
        el = np.array(coat["eye_line"], float); ax = np.abs(P[:, 0])
        d_eye = np.sqrt(((ax - ec[0]) * 0.65) ** 2 + (P[:, 1] - ec[1]) ** 2 + ((P[:, 2] - ec[2]) * 0.85) ** 2)
        w_ring = ease(1.0 - (d_eye - er * 1.15) / (er * 0.85))[:, 0]
        z0, z1 = ec[2] + er * 0.7, ec[2] + er * 3.8
        tt = np.clip((P[:, 2] - z0) / max(1e-6, z1 - z0), 0.0, 1.0)
        xt = ec[0] * (0.82 * (1.0 - tt) + 0.38 * tt); yt = (ec[1] - er * 0.25) * (1.0 - tt) + (nose_y + er * 0.25) * tt
        wt = er * (0.65 * (1.0 - tt) + 0.25 * tt)
        dt = np.hypot(ax - xt, P[:, 1] - yt)
        w_tear = ease(1.0 - dt / wt)[:, 0] * ease(tt / 0.15)[:, 0] * ease((1.0 - tt) / 0.25)[:, 0]
        colour = colour + (el - colour) * np.maximum(w_ring, w_tear)[:, None]
    if "ear_back" in coat or "ear_inside" in coat:
        ear_mask = np.array([float(bare(n).startswith("ear")) for n in names])
        ew = W @ ear_mask
        ey_vals = [rig.rest[n][1] for n in names if bare(n).startswith("ear")]
        emin_y = min(ey_vals) if ey_vals else 0.0; espan_y = max(0.02, (max(ey_vals) - emin_y) if ey_vals else 0.05)
        if "ear_back" in coat:
            eb = np.array(coat["ear_back"], float)
            w_eb = ew * ease((-normal[:, 2] + 0.15) / 0.45)[:, 0] * ease((P[:, 1] - emin_y) / (0.6 * espan_y))[:, 0]
            colour = colour + (eb - colour) * w_eb[:, None]
        if "ear_inside" in coat:
            ei = np.array(coat["ear_inside"], float)
            w_ei = ew * ease((normal[:, 2] - 0.15) / 0.45)[:, 0]
            colour = colour + (ei - colour) * w_ei[:, None]
    if "sock" in coat:
        sk = np.array(coat["sock"], float)
        fw = W @ np.array([float(bare(n).startswith("front") and "scapula" not in n) for n in names])
        hw = W @ np.array([float(bare(n).startswith("hind")) for n in names])
        ey_f = rig.rest["left_front.lower"][1]; hy_h = rig.rest["left_hind.wrist"][1]
        w_fs = fw * ease(1.0 - (P[:, 1] - ey_f * 0.72) / (ey_f * 0.45))[:, 0]
        w_hs = hw * ease(1.0 - (P[:, 1] - hy_h * 0.45) / (hy_h * 0.65))[:, 0] * np.where(P[:, 1] < hy_h * 0.35, 1.0, ease((normal[:, 2] + 0.3) / 0.6)[:, 0])
        colour = colour + (sk - colour) * np.maximum(w_fs, w_hs)[:, None]
    if "tail_tip" in coat:
        ttp = np.array(coat["tail_tip"], float)
        ttw = W @ np.array([1.0 if n == "tail.tip" else (0.5 if n == "tail.4" else 0.0) for n in names])
        colour = colour + (ttp - colour) * ease((ttw - 0.25) / 0.45)
    return long, d, colour


class Mouth:
    """Where the lips run; teeth and tongue are placed from it."""
    def __init__(self, body):
        t = body["trunk"]; line = np.array(t["mouth"]["line"]); rows = t["head"][t["mouth"]["corner"]:]
        self.z, self.y = line[:, 0], line[:, 1]; self.x = np.array([section(row, LIP)[0] for row in rows])
        self.long = self.z[-1] - self.z[0]

    def at(self, u):
        z = self.z[0] + self.long * u; return np.array([np.interp(z, self.z, self.x), np.interp(z, self.z, self.y), z])


# Place along the mouth 0..1, share of the lip width, length and thickness and width in canine lengths.
UPPER = ((.88, .14, .26, .10, .10), (.88, .31, .28, .10, .10), (.87, .46, .36, .12, .12), (.77, .50, .80, .15, .19),
         (.64, .60, .26, .09, .15), (.52, .62, .32, .09, .22), (.39, .63, .38, .10, .27), (.24, .60, .50, .12, .36), (.13, .52, .24, .12, .20))
LOWER = ((.81, .11, .24, .09, .09), (.81, .25, .26, .09, .09), (.80, .38, .30, .10, .10), (.79, .42, .74, .14, .17),
         (.63, .50, .22, .08, .14), (.51, .51, .30, .09, .22), (.38, .52, .36, .09, .26), (.23, .50, .46, .11, .34), (.12, .44, .22, .11, .19))


def teeth(body):
    """Upper teeth follow the skull, lower teeth the jaw; all sizes come from the canine."""
    lips = Mouth(body); canine = body.get("teeth", {}).get("canine", .23 * lips.long); out = []
    for table, bone, down in ((UPPER, "head", -1), (LOWER, "jaw", 1)):
        for u, across, long, thick, wide in table:
            p = lips.at(u); root = np.array([p[0] * across, p[1] + (.0045 if down < 0 else .0015) * lips.long / .1, p[2]])
            bend = np.array([0, 0, -.22 if long > .8 else -.08])
            for flip in (1, -1):
                v, f = cone(root * [flip, 1, 1], np.array([0, down, 0.]), canine * long, np.array([1., 0, 0]), canine * thick, canine * wide, bend)
                out.append((v, f, bone))
    return out


def tongue(rig, body):
    """A flat strip from the mouth corner to the front teeth, grooved along the middle."""
    lips = Mouth(body); names = ["tongue.1", "tongue.2", "tongue.tip"]; scale = lips.long / .1
    joints = np.array([rig.rest[n] for n in names]); start = lips.z[0] + .02 * lips.long; end = lips.z[0] + .80 * lips.long; v, w, f = [], [], []
    for i in range(12):
        u = i / 11; z = start + (end - start) * u; x, y, _ = lips.at(.02 + .78 * u)
        wide = x * (.50 - .06 * u) * (1 - max(0, (u - .72) / .28) ** 2.4 * .8); tall = .0032 * scale * (1 - .45 * u)
        for k in range(10):
            a = k * np.pi / 5; groove = .35 * tall * max(0, np.sin(a)) * (1 - abs(np.cos(a))) ** 2
            v.append([wide * np.cos(a), y - .0005 * scale + tall * np.sin(a) - groove, z])
        s = np.clip((z - joints[1][2]) / max(joints[1][2] - joints[0][2], 1e-6) + .5, 0, 1); t = np.clip((z - joints[2][2]) / max(joints[2][2] - joints[1][2], 1e-6) + .5, 0, 1)
        s, t = s * s * (3 - 2 * s), t * t * (3 - 2 * t); w.append({names[0]: (1 - s) * (1 - t), names[1]: s * (1 - t), names[2]: t})
        if i:
            b = 10 * (i - 1); f += [[b + k, b + (k + 1) % 10, b + 10 + (k + 1) % 10, b + 10 + k] for k in range(10)]
    f += [list(range(9, -1, -1)), [110 + k for k in range(10)]]
    return np.array(v), f, [w[k // 10] for k in range(120)]


def pupils(body):
    """A dark lens on each eyeball, looking where the lids open; "pupil" is its half width and height in eyeball radii."""
    e = body["eye"]; r = e["radius"]; wide, tall = e.get("pupil", [.36, .36]); out = []
    for s, bone in ((1, "left_eye"), (-1, "right_eye")):
        o = np.array(e["center"]) * [s, 1, 1]; look = rm.unit(np.array([s, .10, e["forward"]]))
        up = rm.unit(np.array([0, 1.0, 0]) - look * look[1]); across = np.cross(up, look); v = [o + look * r * 1.02]; f = []
        for q in (.5, 1.0):
            for k in range(20):
                a = k * np.pi / 10; v.append(o + rm.unit(look + across * wide * q * np.cos(a) + up * tall * q * np.sin(a)) * r * (1.02 if q < 1 else 1.005))
        v.append(o + look * r * .8)
        for k in range(20):
            n = (k + 1) % 20; f += [[0, 1 + k, 1 + n], [1 + k, 21 + k, 21 + n, 1 + n], [21 + n, 21 + k, 41]]
        out.append((np.array(v), f, bone))
    return out


def ball(center, radius, rings=12, segments=20):
    v = [center + radius * np.array([0, 1, 0])]
    for i in range(1, rings):
        a = np.pi * i / rings
        v += [center + radius * np.array([np.sin(a) * np.cos(b), np.cos(a), np.sin(a) * np.sin(b)]) for b in np.arange(segments) * 2 * np.pi / segments]
    v.append(center - radius * np.array([0, 1, 0])); f = []
    for s in range(segments):
        n = (s + 1) % segments; f.append([0, 1 + n, 1 + s]); e = len(v) - 1; q = 1 + (rings - 2) * segments; f.append([q + s, q + n, e])
        for i in range(rings - 2):
            a = 1 + i * segments; f.append([a + s, a + n, a + segments + n, a + segments + s])
    return np.array(v), f


def tight_joints(rig, points, weights, body):
    """KAVAL-1: narrow, rest-local joint bands; no geometric deformation here.

    The two distal bands are fractions of the adjacent bone lengths. Keep the
    existing toe/tip split so authored paws and hooves remain distinct and the
    operation can be applied again after a topology-only refinement.
    """
    config = body.get("joint_band")
    if config is None:
        return weights
    if not isinstance(config.get("enabled", True), bool):
        raise ValueError("invalid_body_definition: joint_band enabled")
    if not config.get("enabled", True):
        return weights
    w = weights.copy()
    for limb in rm.LEGS:
        hind = "hind" in limb
        pr, di, fr, ft, ca = config["hind" if hind else "front"]
        if not all(np.isfinite([pr, di, fr, ft, ca])) or not all(
                0 < x <= 1 for x in (pr, di, fr, ft)) or not 0 <= ca <= 4:
            raise ValueError("invalid_body_definition: joint_band")
        ids = [rig.names.index(f"{limb}.{key}") for key in ("lower", "wrist", "toe", "tip")]
        rest = np.array([rig.rest[rig.names[i]] for i in ids])
        d = np.diff(rest, axis=0)
        length = np.linalg.norm(d, axis=1)
        if np.min(length) < 1e-9:
            raise ValueError("invalid_body_definition: joint_band zero length")
        axis = d[1] / length[1]
        own = w[:, ids].sum(1) > .98
        q = points[own]
        a = (q - rest[1]) @ axis
        b = (q - rest[2]) @ axis
        # Bias the posterior hock prominence toward the cannon; the rest of
        # the band follows its own shaft coordinate, not mesh ring density.
        if hind:
            a += ca * np.maximum(0., rest[1, 2] - q[:, 2] - .04 * length[1])
        u = np.clip((a + pr * length[0]) / (pr * length[0] + di * length[1]), 0, 1)
        v = np.clip((b + fr * length[1]) / (fr * length[1] + ft * length[2]), 0, 1)
        u = u * u * (3 - 2 * u)
        v = v * v * (3 - 2 * v)
        old = w[own][:, ids]
        foot = old[:, 2] + old[:, 3]
        hoof = np.divide(old[:, 3], foot, out=np.zeros_like(foot), where=foot > 1e-12)
        new = np.zeros_like(w[own])
        new[:, ids[0]] = 1 - u
        new[:, ids[1]] = u * (1 - v)
        new[:, ids[2]] = u * v * (1 - hoof)
        new[:, ids[3]] = u * v * hoof
        w[own] = new
    return w


def make(rig, body, levels=2):
    points, sparse, faces, soft, groups = build(rig, body); groups = np.array(groups)
    if volume(points, faces) < 0:
        faces = [f[::-1] for f in faces]
    names = rig.names; weights = np.zeros((len(points), len(names)))
    for k, w in enumerate(sparse):
        for n, v in w.items():
            weights[k, names.index(n)] = v
    weights /= weights.sum(1, keepdims=True); near = {v: set() for v in soft}
    for f in faces:                                  # shoulders and hips share the bend with the skin around them
        for a, b in zip(f, f[1:] + f[:1]):
            for v, o in ((a, b), (b, a)):
                if v in near:
                    near[v].add(o)
    for _ in range(body.get("weight_smoothing", 0)):
        old = weights.copy()
        for v, around in near.items():
            weights[v] = .5 * old[v] + .5 * old[sorted(around)].mean(0)
    cage = (points.copy(), [list(f) for f in faces])
    lines = sorted({(min(a, b), max(a, b)) for f in faces for a, b in zip(f, f[1:] + f[:1])})
    for k in range(levels):
        groups = np.repeat(groups, [len(f) for f in faces])      # one quad per corner, in face order
        points, weights, faces, lines = subdivide(points, weights, faces, lines)
        if k == max(levels - 2, 0):
            points = sculpt(points, faces, body)     # before the last step, so the forms stay smooth
    weights = tight_joints(rig, points, weights, body)
    # Four influences: taking the fifth off all of them fades a bone out, cutting it off would leave a visible step.
    weights = np.maximum(weights - np.sort(weights, axis=1)[:, -5][:, None], 0)
    weights /= weights.sum(1, keepdims=True)
    return dict(points=points, faces=faces, weights=weights, cage=cage, lines=lines, groups=groups)


def write_obj(path, points, faces, extra=()):
    with open(path, "w") as f:
        base = 1
        for p, q in [(points, faces), *extra]:
            f.write("".join("v %.6f %.6f %.6f\n" % tuple(v) for v in p)); f.write("".join("f " + " ".join(str(v + base) for v in k) + "\n" for k in q)); base += len(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("body"); ap.add_argument("--out", required=True); ap.add_argument("--levels", type=int, default=2)
    a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    body = json.loads(pathlib.Path(a.body).read_text(encoding="utf-8"))
    rig = rm.Rig(json.loads((rm.ASSETS / f"rigs/{body['rig']}.json").read_text(encoding="utf-8")))
    m = make(rig, body, a.levels); e = body["eye"]
    eyes = [ball(np.array(e["center"]) * [s, 1, 1], e["radius"]) for s in (1, -1)]
    write_obj(out / "body.obj", m["points"], m["faces"], eyes + [q[:2] for q in claws(body)]); write_obj(out / "cage.obj", *m["cage"])
    print(json.dumps(dict(cage_points=len(m["cage"][0]), cage_faces=len(m["cage"][1]), points=len(m["points"]), quads=len(m["faces"]),
          litres=round(volume(m["points"], m["faces"]) * 1000, 1), low=m["points"].min(0).round(4).tolist(), high=m["points"].max(0).round(4).tolist())))


if __name__ == "__main__":
    main()
