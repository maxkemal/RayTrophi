"""blender -b body.blend -P sparrow.py -- out_dir      (body.blend: the bare body of the bought sparrow, see README)

The body, bill and feet are the source mesh; wings and tail are built here, one bone per flight feather.
The rest pose is the perched bird with closed wings, so the closed wing is exact and only flight is computed.
"""
import bpy, bmesh, functools, math, os, sys
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sparrow_paint as paint
out = os.path.abspath(sys.argv[sys.argv.index('--') + 1]); os.makedirs(out, exist_ok=True)
UNIT, FPS = .073, 30
V = lambda *a: Vector(a)
W = lambda k, t, p=0.: math.sin(2 * math.pi * (k * t + p))
R = lambda axis, deg: Matrix.Rotation(math.radians(deg), 4, axis)
T = lambda v: Matrix.Translation(v)
def ss(a, b, x): t = min(max((x - a) / (b - a), 0), 1); return t * t * (3 - 2 * t)
def ease(t): return ss(0, 1, t)
def bump(t, a, b): return math.sin(math.pi * (t - a) / (b - a)) ** 2 if a < t < b else 0.
def about(p, m): return T(p) @ m @ T(-Vector(p))
def frame(root, along, normal):
    y = Vector(along).normalized(); z = (Vector(normal) - y * y.dot(Vector(normal))).normalized(); x = y.cross(z)
    m = Matrix((x, y, z)).transposed().to_4x4(); m.translation = root; return m

HIP, NECK, HEAD, JAW, TAIL = V(0, .05, .55), V(0, -.27, 1.03), V(0, -.36, 1.24), V(0, -.585, 1.385), V(0, .52, .42)
LEGTOP, ANKLE, SHOULDER = V(.165, .0, .34), V(.175, -.13, .035), V(.17, -.24, 1.0)
SIDES = (('L', 1), ('R', -1)); N = 15

# ---------------------------------------------------------------- body
source = next(o for o in bpy.data.objects if o.type == 'MESH' and len(o.data.vertices) > 2000)
bm = bmesh.new(); bm.from_mesh(source.data)
bmesh.ops.delete(bm, geom=[v for v in bm.verts if abs(v.co.x) > .272 and v.co.z > .8], context='VERTS')      # arm stubs
rim = [e for e in bm.edges if e.is_boundary and e.verts[0].co.z > .8 and abs(e.verts[0].co.x) > .15]
bmesh.ops.holes_fill(bm, edges=rim, sides=0)
near = [v for v in bm.verts if .82 < v.co.z < 1.22 and abs(v.co.x) > .19 and v.co.y > -.45]
for v in bm.verts:                                                                 # close the bill
    a = ss(-.585, -.625, v.co.y) * (1 if v.co.z < 1.397 else 0) * ss(1.29, 1.32, v.co.z)
    if a: v.co = about(JAW, R('X', -19 * a)) @ v.co
bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
for _ in range(14): bmesh.ops.smooth_vert(bm, verts=near, factor=.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
bmesh.ops.triangulate(bm, faces=bm.faces); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
body = bpy.data.meshes.new('body'); bm.to_mesh(body)
from mathutils.bvhtree import BVHTree
skin = BVHTree.FromBMesh(bm)


def outside(p, gap):
    """Pushes a point out of the body."""
    q, n, _, d = skin.find_nearest(p)
    if q is None: return p
    if n.x * p.x < 0: n = -n
    h = (p - q).dot(n); return p + n * (gap - h) if h < gap else p


# ---------------------------------------------------------------- the closed wing (left side): a curved plate on the flank
P0, D, RAD = V(.235, -.345, 1.0), V(-.075, .755, -.65).normalized(), .33
CROSS = V(0, -.65, -.755); CROSS = (CROSS - D * D.dot(CROSS)).normalized(); OUT = CROSS.cross(D).normalized(); OUT = OUT if OUT.x > 0 else -OUT
def plate(s, w, h=0.):
    q = (w - .2) / RAD
    n = OUT * math.cos(q) + CROSS * math.sin(q)
    p = P0 + D * s + CROSS * (RAD * math.sin(q)) + OUT * (RAD * (math.cos(q) - 1))
    q, m, _, _ = skin.find_nearest(p); m = m if m.x > 0 else -m
    gap, near = (p - q).dot(m), .012 + .10 * ss(.40, 1.05, s)                      # lie on the flank in front, bridge to the tail behind
    rim = ss(-.12, .17, s) * (.12 + .88 * ss(.45, .30, w)) * ss(-.13, .02, w)          # the stack thins out towards its edges
    follow = 1 - ss(.35, .85, s); n = (n + m * 1.6 * follow).normalized()
    return p + m * (lerp(-.004, max(.012, min(gap, near)), rim) - gap) + n * (h * rim), n
def lerp(a, b, t): return a + (b - a) * t
def flight(k):
    """root (s, w), tip (s, w), half width of flight feather k: 0 = inner tertial, 14 = outer primary."""
    if k < 3: return (.24 - .03 * k, .035 + .03 * k), (.70 + .035 * k, .07 + .022 * k), .062
    if k < 7: j = (k - 3) / 3; return (.15 - .09 * j, .13 + .10 * j), (.78 + .02 * j, .135 + .03 * j), .050
    j = (k - 7) / 7; return (.05 + .03 * j, .25 + .11 * j), (.82 + .26 * min(j * 1.35, 1), .175 + .025 * j), .054
KIND = lambda k: 'tertial' if k < 3 else 'secondary' if k < 7 else 'primary'
def height(k): return .010 + .0034 * (N - 1 - k)

JOINT_FOLD = [plate(.05, .10, .0)[0], plate(.27, .06, .0)[0], plate(-.02, .20, .008)[0], plate(.15, .30, .004)[0]]
# the open wing: x out, y back, from the shoulder
JOINT_OPEN = [V(.0, .0, 0), V(.21, .10, 0), V(.50, -.05, 0), V(.68, -.03, 0)]
def open_root(k):
    if k < 7: t = k / 6; return JOINT_OPEN[1].lerp(JOINT_OPEN[2], t) + V(-.16 * (1 - t) ** 2, .03, 0)
    t = (k - 7) / 7; return JOINT_OPEN[2].lerp(JOINT_OPEN[3], t) + V(.01, .02 * (1 - t), 0)
def open_angle(k): return (-4, 2, 7, 10, 13, 16, 19)[k] if k < 7 else 25 + 55 * ((k - 7) / 7) ** .95


@functools.lru_cache(None)
def fold_frame(k):
    r, t, _ = flight(k); a, n = plate(*r, height(k)); b, _ = plate(lerp(r[0], t[0], .6), lerp(r[1], t[1], .6), height(k)); return frame(a, b - a, n)


def wing_world(k, pose):
    """World matrix of the open feather k (or of arm part 'arm','fore','hand') for the left wing at shoulder S."""
    up, tip, sweep, twist, flex = pose
    hand = k == 'hand' or (isinstance(k, int) and k >= 7)
    if isinstance(k, int):
        a = math.radians(open_angle(k)); m = frame(open_root(k), V(math.sin(a), math.cos(a), 0), V(0, 0, 1)) @ R('Y', 7)
        m.translation.z = .0016 * (N - k)
    else:
        i = ('arm', 'fore', 'hand').index(k); m = frame(JOINT_OPEN[i], JOINT_OPEN[i + 1] - JOINT_OPEN[i], V(0, 0, 1))
    if hand: m = about(JOINT_OPEN[2], R('Z', flex) @ R('Y', -tip) @ R('X', twist * .6)) @ m
    elif isinstance(k, int) and k >= 3: m = about(JOINT_OPEN[2], R('Z', flex * (k - 3) / 7)) @ m
    return R('Y', -up) @ R('Z', sweep) @ R('X', twist) @ m


# ---------------------------------------------------------------- skeleton
BONES = {'root': (None, V(0, 0, 0)), 'body': ('root', HIP), 'neck': ('body', NECK), 'head': ('neck', HEAD), 'jaw': ('head', JAW), 'tail': ('body', TAIL)}
TAILS = 10
for i in range(TAILS): BONES[f'rectrix{i}'] = ('tail', TAIL + V((i - 4.5) * .008, .02, 0))
for tag, s in SIDES:
    m = lambda p: V(p.x * s, p.y, p.z)
    BONES[f'shank.{tag}'] = ('body', m(LEGTOP)); BONES[f'foot.{tag}'] = (f'shank.{tag}', m(ANKLE))
    for i, b in enumerate(('arm', 'fore', 'hand')): BONES[f'{b}.{tag}'] = ('body', m(JOINT_FOLD[i]))
    for k in range(N): BONES[f'wing{k}.{tag}'] = (f'{"hand" if k > 6 else "fore"}.{tag}', m(fold_frame(k).translation))
bpy.context.scene.render.fps = FPS
arm = bpy.data.armatures.new('rig'); rig = bpy.data.objects.new('rig', arm); bpy.context.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode='EDIT')
for name, (parent, head) in BONES.items():
    b = arm.edit_bones.new(name); b.head = head * UNIT; b.tail = b.head + V(0, .004, 0); b.roll = 0
    if parent: b.parent = arm.edit_bones[parent]
bpy.ops.object.mode_set(mode='OBJECT')
for b in rig.pose.bones: b.rotation_mode = 'QUATERNION'


def body_weights(p):
    x, y, z = abs(p.x), p.y, p.z; tag = 'L' if p.x > 0 else 'R'
    leg = ss(.375, .30, z) * ss(.05, .09, x) * ss(.13, .07, y) if z > .28 else 1.
    if leg > .999 or z < .28:
        f = ss(.075, .04, z); return {f'foot.{tag}': f, f'shank.{tag}': 1 - f}
    q = z - y * .25
    head = ss(1.20, 1.38, q); neck = ss(1.0, 1.24, q) * (1 - head); tail = ss(.34, .54, y) * .9
    w = {'head': head, 'neck': neck, 'tail': tail, 'body': 1 - head - neck - tail}
    w = {k: v * (1 - leg) for k, v in w.items()}; w[f'shank.{tag}'] = leg
    if y < -.59 and z > 1.29:                                                       # bill: hard parts
        return {'jaw': 1.} if z < 1.394 and y < -.60 else {'head': 1.}
    w = {k: v for k, v in w.items() if v > .004}; w = dict(sorted(w.items(), key=lambda i: -i[1])[:4]); t = sum(w.values())
    return {k: v / t for k, v in w.items()}


# ---------------------------------------------------------------- mesh helper
class Mesh:
    def __init__(self): self.v, self.f, self.uv, self.fur, self.w = [], [], [], [], []
    def add(self, p, uv, w, fur=0.):
        self.v.append(Vector(p)); self.uv.append(uv); self.fur.append(fur); self.w.append(w if isinstance(w, dict) else {w: 1.}); return len(self.v) - 1


def card(m, kind, spot, half, rows, cols, bone, s=1, tip=.80, thick=.0009, under='under'):
    """A two-sided feather. spot(t, x) -> (point, normal) with t root..tip, x -1..1."""
    ts = [1 - (1 - i / rows) ** 1.45 for i in range(rows + 1)]
    for low in ((0, 1) if under else (0,)):
        ids = []
        for t in ts:
            wide = half * min(1, .35 + (t / .28) ** .8 * .65) * (math.sqrt(max(0, 1 - ((t - tip) / (1 - tip)) ** 2)) * .93 + .07 if t > tip else 1)
            row = []
            for c in range(cols + 1):
                x = 2 * c / cols - 1; p, n = spot(t, x * wide)
                p = p - n * (thick * low + abs(x) ** 2 * wide * .10)
                row.append(m.add(V(p.x * s, p.y, p.z), paint.feather_uv(under if low else kind, .5 + .5 * x * (wide / half), t), bone))
            ids.append(row)
        for a, b in zip(ids[:-1], ids[1:]):
            for c in range(cols):
                q = (a[c], a[c + 1], b[c + 1], b[c]); q = q if (s > 0) != bool(low) else q[::-1]
                m.f += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]


def on_plate(r, t, h, lift=0.):
    def spot(a, x):
        s, w = lerp(r[0], t[0], a), lerp(r[1], t[1], a); L = math.hypot(t[0] - r[0], t[1] - r[1])
        ds, dw = (t[0] - r[0]) / L, (t[1] - r[1]) / L
        return plate(s - dw * x, w + ds * x, h + lift * a)
    return spot


def tube(m, a, b, ra, rb, n, kind, bone, s, flat=.6):
    d = (b - a).normalized(); x = d.cross(OUT).normalized(); z = x.cross(d); rings = []
    for t, r in ((-.06, ra * .5), (.05, ra), (.5, (ra + rb) / 2), (.95, rb), (1.06, rb * .5)):
        c = a.lerp(b, t); rings.append([m.add(V((p := c + x * (math.cos(q) * r) + z * (math.sin(q) * r * flat)).x * s, p.y, p.z), paint.feather_uv(kind, .2 + .6 * i / n, .3 + .5 * t), bone)
                                        for i in range(n + 1) for q in [2 * math.pi * i / n]])
    for p, q in zip(rings[:-1], rings[1:]):
        for i in range(n):
            f = (p[i], p[i + 1], q[i + 1], q[i]); f = f if s > 0 else f[::-1]; m.f += [f[:3], (f[0], f[2], f[3])]


def unwrap(me):
    ob = bpy.data.objects.new('u', me); bpy.context.collection.objects.link(ob); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True)
    if not me.uv_layers: me.uv_layers.new(name='UVMap')
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.smart_project(angle_limit=math.radians(70), island_margin=.004)
    bpy.ops.object.mode_set(mode='OBJECT'); lo = paint.STRIP + .008
    for d in me.uv_layers[0].data: d.uv = (d.uv[0], lo + d.uv[1] * (1 - lo))
    return ob


bodyob = unwrap(body)


def atlas(size):
    """Colour of every body texel from its place in space; the strip below holds the feathers."""
    pos = np.zeros((size, size, 3)); hit = np.zeros((size, size), bool); uv = body.uv_layers[0].data; body.calc_loop_triangles()
    for t in body.loop_triangles:
        q = np.array([uv[l].uv for l in t.loops]) * size - .5; p = np.array([body.vertices[i].co for i in t.vertices])
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, size - 1)
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); e1, e2 = q[1] - q[0], q[2] - q[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-9: continue
        a = ((gx - q[0, 0]) * e2[1] - (gy - q[0, 1]) * e2[0]) / det; b = ((gy - q[0, 1]) * e1[0] - (gx - q[0, 0]) * e1[1]) / det
        margin = 2.2 / max(1., math.sqrt(abs(det))); inside = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        ok = inside | ((a > -margin) & (b > -margin) & (a + b < 1 + margin) & ~hit[y0:y1 + 1, x0:x1 + 1])
        a, b = np.clip(a, 0, 1), np.clip(b, 0, 1)
        pos[gy[ok], gx[ok]] = (p[0] + a[..., None] * (p[1] - p[0]) + b[..., None] * (p[2] - p[0]))[ok]; hit[gy[inside], gx[inside]] = True
    hit = np.abs(pos).sum(2) > 0
    im = np.ones((size, size, 4)); im[..., :3] = np.array((.52, .47, .41)); im[hit, :3] = paint.body(pos[hit])
    st = paint.strip(size); im[:st.shape[0], :st.shape[1], :3] = st
    return im


pixels = atlas(2048); EYE_UV = (.996, .996); pixels[-14:, -14:, :3] = np.array((.055, .035, .028))
def image(size):
    k = 2048 // size; px = pixels.reshape(size, k, size, k, 4).mean((1, 3)) if k > 1 else pixels
    im = bpy.data.images.new(f'sparrow_{size}', size, size); im.pixels.foreach_set(px.astype(np.float32).ravel())
    im.filepath_raw = os.path.join(out, f'sparrow_{size}.png'); im.file_format = 'PNG'; im.save(); im.pack(); return im


def build(lod):
    m = Mesh(); ob = bodyob.copy(); ob.data = body.copy(); bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True)
    toes = ob.vertex_groups.new(name='toes'); toes.add([v.index for v in ob.data.vertices if v.co.z < .10], 1, 'REPLACE')
    d = ob.modifiers.new('d', 'DECIMATE')
    if lod == 0: d.ratio, d.vertex_group, d.vertex_group_factor = .72, 'toes', 10.
    else: d.ratio = (0, .095, .0055)[lod]
    bpy.ops.object.modifier_apply(modifier='d'); me = ob.data; uv = me.uv_layers[0].data; seen = {}
    for p in me.polygons:
        q = []
        for l in p.loop_indices:
            i = me.loops[l].vertex_index; key = (i, round(uv[l].uv[0], 5), round(uv[l].uv[1], 5))
            if key not in seen:
                co = me.vertices[i].co; seen[key] = m.add(co, tuple(uv[l].uv), body_weights(co), float(paint.fluff(np.array([co]))[0]) if lod < 2 else 0)
            q.append(seen[key])
        m.f.append(tuple(q))
    normals = {}
    for (i, *_), j in seen.items(): normals[j] = me.vertices[i].normal.copy()
    bpy.data.objects.remove(ob)
    for tag, s in SIDES:
        if lod == 2:
            for a, b in ((0, 5), (6, 14)):
                ra, ta, _ = flight(a); rb, tb, _ = flight(b); r = (min(ra[0], rb[0]) - .03, (ra[1] + rb[1]) / 2); t = (max(ta[0], tb[0]) - .06, (ta[1] + tb[1]) / 2)
                card(m, KIND(a + 1), on_plate(r, t, .13), .17, 1, 1, f'wing{(a + b) // 2}.{tag}', s, tip=1.1)
            continue
        fine = lod == 0
        for k in range(N):
            r, t, half = flight(k); h = height(k)
            card(m, KIND(k), on_plate(r, t, h), half * (1 if fine else .85), 7 if fine else 2, 4 if fine else 1, f'wing{k}.{tag}', s, tip=.80 if fine else 1.1)
            # covert rows sit on the same bones, so they follow every fold
            for kind, end, wide, lift, start in (('greater', .43 - .10 * max(0, k - 6) / 8, .050, .054, .0), ('median', .235 - .05 * max(0, k - 6) / 8, .044, .074, -.03), ('lesser', .125 + .022 * (k % 2), .056, .086 + .004 * (k % 2), -.07)):
                if not fine and k % 2: continue
                a = max(0, (r[0] - .02 + start)); jit = math.sin(k * 12.9 + len(kind) * 4.1) * .013 * fine; end += jit; a0 = min(a, end - .13); w0 = .035 + .345 * k / 14; w1 = lerp(w0, .19, .10)
                card(m, kind, on_plate((a0, w0), (end, w1), h * .45 + lift), wide * (1 if fine else 1.35), 5 if fine else 1, 2 if fine else 1, f'wing{k}.{tag}', s, tip=.62 if fine else 1.1, under='under' if fine else None)
        if fine:
            for i, (b, ra, rb) in enumerate((('arm', .030, .028), ('fore', .028, .024), ('hand', .024, .012))): tube(m, JOINT_FOLD[i], JOINT_FOLD[i + 1], ra, rb, 8, 'lesser', f'{b}.{tag}', s)
            # shoulder feathers close the gap between back and wing
            for row in range(3):
                for c in range(4):
                    s0, w0 = -.10 + row * .10 + .03 * (c % 2), -.075 + c * .040
                    card(m, 'tertial' if row else 'lesser', on_plate((s0, w0), (s0 + .22 + .02 * math.sin(row * 5 + c * 9), w0 + .01), .080 - .010 * c + .006 * row, -.02), .044, 4, 2, 'body', s, tip=.6)
    axis = V(0, .90, -.43).normalized(); up = V(0, .43, .90).normalized()
    if lod == 2: card(m, 'tail', lambda a, x: (TAIL + V(x, 0, 0) + axis * (.72 * a), up), .10, 1, 1, 'tail', tip=1.1)
    else:
        for i in range(TAILS):
            c = i - 4.5; an = math.radians(c * 1.5); dr = axis * math.cos(an) + V(math.sin(an), 0, 0)
            def spot(a, x, c=c, dr=dr): return TAIL + V(c * .012, 0, 0) + dr * (a * (.80 - .02 * abs(abs(c) - 2.5))) + dr.cross(up) * x + up * (.022 - .004 * abs(c) + (0 if c < 0 else .001) - .02 * a * a), up
            card(m, 'tail', spot, .043, 7 if lod == 0 else 1, 4 if lod == 0 else 1, f'rectrix{i}', tip=.86 if lod == 0 else 1.1)
        for row, (n, L, h) in enumerate(((5, .34, .034), (4, .26, .044), (3, .22, .052)) if lod == 0 else ()):          # upper tail coverts
            for i in range(n):
                c = i - (n - 1) / 2; b0 = TAIL + V(c * .036, -.05 - .10 * row, .03 + .075 * row)
                card(m, 'rump', lambda a, x, c=c, b0=b0, L=L, h=h: (b0 + axis * (L * a) + V(c * .02 * a + x, 0, 0) + up * (h * (1 - .4 * a)), up), .034, 4, 2, 'tail', tip=.6)
    # eyes: a glossy ball with a thin pale lid ring
    for tag, s in SIDES:
        c, n, rr = V(.158 * s, -.52, 1.418), (14 if lod == 0 else 5), (9 if lod == 0 else 3)
        if lod == 2: continue
        q, nn, _, _ = skin.find_nearest(c); nn = nn if nn.x * s > 0 else -nn; c = q - nn * .017
        first = len(m.v)
        for i in range(rr + 1):
            for k in range(n + 1):
                a, b = math.pi * i / rr, 2 * math.pi * k / n; m.add(c + V(math.cos(a), math.sin(a) * math.cos(b), math.sin(a) * math.sin(b)) * .044, EYE_UV, 'head')
        for i in range(rr):
            for k in range(n):
                a, b = first + i * (n + 1) + k, first + (i + 1) * (n + 1) + k; m.f += [(a, b, b + 1), (a, b + 1, a + 1)]
        if lod == 0:
            f = nn.to_track_quat('Z', 'Y').to_matrix(); ring = []
            for k in range(17):
                a = 2 * math.pi * k / 16; dd = f @ V(math.cos(a), math.sin(a), 0)
                ring.append([m.add(c + dd * r + nn * h, paint.feather_uv('primary', .3, .5), 'head') for r, h in ((.052, .006), (.047, .023), (.040, .021))])
            for a, b in zip(ring[:-1], ring[1:]):
                for j in range(2): m.f += [(a[j], b[j], b[j + 1]), (a[j], b[j + 1], a[j + 1])]
    return m, normals


objects = []
for lod, size in enumerate((2048, 512, 128)):
    m, normals = build(lod); im = image(size); me = bpy.data.meshes.new(f'lod{lod}'); me.from_pydata([p * UNIT for p in m.v], [], m.f)
    u0, u1 = me.uv_layers.new(name='UVMap'), me.uv_layers.new(name='FurMetres')
    for l in me.loops: u0.data[l.index].uv = m.uv[l.vertex_index]; u1.data[l.index].uv = (m.fur[l.vertex_index], 1.)
    for p in me.polygons: p.use_smooth = True
    me.validate(); nn = [normals.get(i, me.vertices[i].normal) for i in range(len(me.vertices))]; me.normals_split_custom_set_from_vertices(nn)
    mat = bpy.data.materials.new('plumage'); mat.use_nodes = True; mat.use_backface_culling = True
    bs = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); tx = mat.node_tree.nodes.new('ShaderNodeTexImage'); tx.image = im
    mat.node_tree.links.new(tx.outputs[0], bs.inputs['Base Color']); bs.inputs['Roughness'].default_value = .62; me.materials.append(mat)
    if lod == 0:
        eye = bpy.data.materials.new('eye'); eye.use_nodes = True; eye.use_backface_culling = True; bs = next(n for n in eye.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        bs.inputs['Base Color'].default_value = (.010, .006, .004, 1); bs.inputs['Roughness'].default_value = .06; me.materials.append(eye)
        for p in me.polygons:
            if all(m.uv[i] == EYE_UV for i in p.vertices): p.material_index = 1
    ob = bpy.data.objects.new(f'lod{lod}', me); bpy.context.collection.objects.link(ob); objects.append(ob)
    for i, w in enumerate(m.w):
        for bone, x in w.items(): (ob.vertex_groups.get(bone) or ob.vertex_groups.new(name=bone)).add([i], x, 'REPLACE')
    ob.parent = rig; ob.modifiers.new('rig', 'ARMATURE').object = rig
    print('sparrow LOD', lod, 'triangles', len(me.polygons), 'vertices', len(me.vertices))
for o in list(bpy.data.objects):
    if o not in objects and o is not rig: bpy.data.objects.remove(o)

# ---------------------------------------------------------------- poses: every bone as a movement of rest space
MIRROR = Matrix.Diagonal((-1, 1, 1, 1))
def pose(move=(0, 0, 0), pitch=0., roll=0., yaw=0., neck=0., head=0., turn=0., tilt=0., jaw=0., tail=0., fan=0., open_=0., wing=(0, 0, 0, 0, 0), foot=(0, 0, 0), tuck=0., droop=0., sink=0.):
    D = {'root': Matrix.Identity(4)}
    D['body'] = T(V(*move)) @ about(HIP, R('Z', yaw) @ R('X', pitch) @ R('Y', roll))
    D['neck'] = D['body'] @ T(D_axis * -sink) @ about(NECK, R('X', neck) @ R('Z', turn * .35))
    D['head'] = D['neck'] @ about(HEAD, R('Z', turn * .65) @ R('X', head) @ R('Y', tilt)); D['jaw'] = D['head'] @ about(JAW, R('X', jaw))
    D['tail'] = D['body'] @ about(TAIL, R('X', tail))
    for i in range(TAILS): D[f'rectrix{i}'] = D['tail'] @ about(BONES[f'rectrix{i}'][1], R('Z', -(i - 4.5) * fan))
    for tag, s in SIDES:
        mir = MIRROR if s < 0 else Matrix.Identity(4); S = D['body'] @ V(SHOULDER.x * s, SHOULDER.y, SHOULDER.z)
        for name in ['arm', 'fore', 'hand'] + list(range(N)):
            i = ('arm', 'fore', 'hand').index(name) if isinstance(name, str) else 0
            rest = frame(JOINT_FOLD[i], JOINT_FOLD[i + 1] - JOINT_FOLD[i], OUT) if isinstance(name, str) else fold_frame(name)
            bone = f'{name}.{tag}' if isinstance(name, str) else f'wing{name}.{tag}'
            closed = D['body'] @ mir @ about(P0, R('X', -droop)) @ rest
            if open_ > 0:
                lev = T(S) @ R('Y', roll) @ mir @ wing_world(name, wing)
                a, b = closed, lev
                if open_ < 1:                                                         # mirror first: rotations must be proper
                    a, b = mir @ a, mir @ b; q = a.to_quaternion().slerp(b.to_quaternion(), open_).to_matrix().to_4x4(); q.translation = a.translation.lerp(b.translation, open_); b = mir @ q
                closed = b
            D[bone] = closed @ rest.inverted() @ mir
        top = D['body'] @ V(LEGTOP.x * s, LEGTOP.y, LEGTOP.z); base = V(ANKLE.x * s, ANKLE.y, ANKLE.z); rest = base - V(LEGTOP.x * s, LEGTOP.y, LEGTOP.z)
        if tuck:
            D[f'shank.{tag}'] = D['body'] @ about(V(LEGTOP.x * s, LEGTOP.y, LEGTOP.z), T(V(-.05 * s, 0, .05) * tuck) @ R('X', 92 * tuck)); D[f'foot.{tag}'] = D[f'shank.{tag}'] @ about(base, R('X', 62 * tuck))
        else:
            goal = base + V(*foot); q = rest.rotation_difference(goal - top).to_matrix().to_4x4(); D[f'shank.{tag}'] = T(goal) @ q @ T(-base)
            D[f'foot.{tag}'] = T(V(*foot)) @ about(base, R('X', foot[2] * 160))
    return D
D_axis = V(0, -.5, .85)


def beat(t):
    """Down stroke on a flat stiff wing, up stroke with the hand folded in."""
    a = 2 * math.pi * t; up = 16 + 50 * math.cos(a); back = max(0, -math.sin(a - .25)) ** 1.3                # back: 1 in the middle of the up stroke
    return dict(open_=1 - .12 * back, wing=(up, 14 * math.sin(a), 3 + 13 * math.cos(a), 13 * math.sin(a), 58 * back))
def look(t, *keys):
    """Quick bird-like glances: hold, snap, hold."""
    v = keys[-1][1]
    for (a, x) in keys: v = lerp(v, x, ease((t - a) / .035))
    return v
def hop_loop(t, high, stride, lean=0.):
    """Both feet: on the ground for 38 % of the time, sliding back with the ground."""
    g = .38
    if t < g: q = t / g; y = stride * g * (q - .5); z = 0.; c = math.sin(math.pi * q); lift = -.06 * c
    else: q = (t - g) / (1 - g); y = stride * g * (.5 - ss(0, 1, q)); z = high * .8 * math.sin(math.pi * q); lift = high * math.sin(math.pi * q)
    a = max(0, lift) / high
    return pose(move=(0, 0, lift), pitch=lean + 5 * (1 - a) - 6 * a, head=-lean * .8 - 4 * (1 - a) + 5 * a, tail=9 * a - 3, foot=(0, y, z))


STRIDE = .062 / UNIT
CLIPS = {
    'idle': (lambda t: pose(move=(0, 0, .006 * W(3, t)), pitch=1.0 * W(1, t), turn=look(t, (.08, 38), (.25, -14), (.42, -46), (.60, 8), (.74, 0)), tilt=look(t, (.25, 14), (.42, 0), (.60, -12), (.74, 0)),
                            head=look(t, (.25, 6), (.60, -5), (.90, 0)), tail=8 * bump(t, .43, .50) + 6 * bump(t, .51, .57), droop=1.0 * bump(t, .43, .5)), 4.),
    'rest': (lambda t: pose(move=(0, .02, -.085 + .006 * W(2, t)), pitch=-3, sink=.085, neck=-2, head=9 + .6 * W(2, t), turn=6, tail=9), 4.),
    'graze': (lambda t: (lambda p: pose(move=(0, .02, -.03 * p), pitch=66 * p, neck=24 * p, head=-14 * p + 4 * W(6, t) * (1 if .15 < t < .7 else 0), tail=-4 * p, jaw=5 + 5 * W(6, t) * p, turn=look(t, (.75, 26), (.92, 0)) if t > .7 else 0))
              (.86 * ease(t / .10) * (1 - ease((t - .66) / .08)) + .14 * (bump(t, .10, .24) + bump(t, .26, .40) + bump(t, .44, .58))), 2.4),
    'walk': (lambda t: hop_loop(t, .17, STRIDE), .30),
    'run': (lambda t: hop_loop(t, .26, STRIDE * 1.7, 8), .27),
    'alert': (lambda t: pose(move=(0, 0, .03), pitch=-9, sink=-.045, head=5, turn=look(t, (.3, -30), (.62, 0)), tail=8 + 9 * bump(t, .1, .24) + 9 * bump(t, .28, .4), jaw=14 * bump(t, .44, .52) + 14 * bump(t, .55, .63), droop=2 * bump(t, .1, .24)), 1.6),
    'fly': (lambda t: pose(move=(0, 0, .05 * W(1, t, .0)), pitch=36, neck=-9, head=-20, tail=-3 + 3 * W(1, t, .1), fan=2.2 + .8 * W(1, t, .3), tuck=1, **beat(t)), 1.),
    'glide': (lambda t: pose(pitch=37, neck=-9, head=-22, tail=-1, fan=1.6, tuck=1, open_=1, roll=1.5 * W(1, t), wing=(8 + 1.5 * W(2, t), 3, 4, 0, 0)), 1.5)}
rig.animation_data_create()
home = {b: T(BONES[b][1] * UNIT) for b in BONES}
def metres(m): m = m.copy(); m.translation = m.translation * UNIT; return m
for name, (at, seconds) in CLIPS.items():
    action = bpy.data.actions.new(name); rig.animation_data.action = action; frames = max(round(seconds * FPS), 9); last = {}
    for f in range(frames + 1):
        D = {k: metres(v) for k, v in at((f % frames) / frames).items()}
        for b in rig.pose.bones:
            parent = BONES[b.name][0]; m = home[b.name].inverted() @ (D[parent].inverted() if parent else Matrix.Identity(4)) @ D[b.name] @ home[b.name]
            q = m.to_quaternion(); q = -q if b.name in last and q.dot(last[b.name]) < 0 else q; last[b.name] = q
            b.rotation_quaternion = q; b.location = m.translation
            b.keyframe_insert('rotation_quaternion', frame=f); b.keyframe_insert('location', frame=f)
    track = rig.animation_data.nla_tracks.new(); track.name = name; track.strips.new(name, 0, action); track.mute = True
rig.animation_data.action = None
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, 'sparrow.blend'))
for lod, ob in enumerate(objects if '--draft' not in sys.argv else []):
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
    for t in rig.animation_data.nla_tracks: t.mute = False
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, 'sparrow' + (f'_lod{lod}' if lod else '') + '.glb'), export_format='GLB', use_selection=True, export_animation_mode='NLA_TRACKS',
                              export_yup=True, export_influence_nb=4, export_optimize_animation_size=False)
    for t in rig.animation_data.nla_tracks: t.mute = True
