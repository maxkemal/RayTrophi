"""Small tortoiseshell with three authored details, seven clips.

blender -b --factory-startup -P butterfly.py -- atlas.png out_dir
Writes butterfly.glb, butterfly_lod1.glb, butterfly_lod2.glb and butterfly.blend.
Metres, facing +z in the GLB (-y here), feet on the ground. `fly` is one wing beat.
UV set 2 = (hair length in metres, light through the wing 0..1).
"""
import bpy, math, os, random, sys
from mathutils import Matrix, Vector, Euler
from mathutils.geometry import delaunay_2d_cdt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from butterfly_shape import *

ATLAS_PNG, OUT = sys.argv[sys.argv.index('--') + 1:][:2]
MM, FPS = .001, 30
random.seed(3)
HEIGHT = 5.2                                            # of the thorax above the ground
JOINT = {'fore': (1.5, -1.6, HEIGHT + 1.5), 'hind': (1.5, .9, HEIGHT + 1.35)}
LEGS = [(-1.0, 7.0, -4.6), (.2, 7.6, 1.2), (1.4, 6.6, 7.2)]   # hip y, foot x, foot y: the walking pairs
V = lambda *a: Vector(a)


class Mesh:
    def __init__(self):
        self.v, self.f, self.uv, self.fur, self.w, self.n = [], [], [], [], [], []

    def add(self, p, uv, bones, fur=(0, 0)):
        self.v.append(Vector(p)); self.uv.append(uv); self.fur.append(fur)
        self.w.append(bones if isinstance(bones, dict) else {bones: 1.})
        return len(self.v) - 1

    def face(self, *i):
        self.f.append(i)

    def both(self, tri):
        self.face(*tri)
        self.face(*[self.add(self.v[i], self.uv[i], self.w[i], self.fur[i]) for i in tri[::-1]])

    def tube(self, path, radii, sides, uvs, bones, fur=None, flat=None, cap=True):
        """Rings along a path. uvs(u, v), bones(k), radii may be (side, up)."""
        rings, n = [], len(path)
        for k, p in enumerate(path):
            p = Vector(p)
            d = (Vector(path[min(k + 1, n - 1)]) - Vector(path[max(k - 1, 0)])).normalized()
            side = d.cross(V(0, 0, 1)) if abs(d.z) < .95 else d.cross(V(0, 1, 0))
            side.normalize(); up = side.cross(d)
            r = radii[k] if isinstance(radii[k], tuple) else (radii[k],) * 2
            ring = []
            for s in range(sides + 1):
                q = 2 * math.pi * s / sides
                # u = 0.5 on top
                offs = side * (-math.sin(q) * r[0]) + up * (-math.cos(q) * r[1])
                ring.append(self.add(p + offs, uvs(s / sides, k / (n - 1)), bones(k), (fur(k) if fur else 0, 0)))
            rings.append(ring)
        for a, b in zip(rings[:-1], rings[1:]):
            for s in range(sides):
                self.face(a[s], a[s + 1], b[s + 1], b[s])
        if cap:
            for ring, p, turn in ((rings[0], path[0], 1), (rings[-1], path[-1], 0)):
                c = self.add(p, self.uv[ring[0]], self.w[ring[0]], self.fur[ring[0]])
                for s in range(sides):
                    self.face(*((c, ring[s + 1], ring[s]) if turn else (c, ring[s], ring[s + 1])))


def flat_uv(key):
    px, py = FLAT[key][:2]
    return (px / ATLAS, py / ATLAS)


def body_uv(u, v):
    x, y, w, h = BODY
    return (x + 3 + u * (w - 6)) / ATLAS, (y + 3 + min(max(v, 0), 1) * (h - 6)) / ATLAS


def wing_height(name, x, y):
    """Camber, folds between the veins and raised veins, millimetres."""
    z = .055 * x * math.exp(-((y - 4) / 9) ** 2) if name == 'fore' else .035 * x
    z -= .0016 * x * x
    d = 9.
    for line in wing(name)['veins']:
        for a, b in zip(line[:-1], line[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            t = min(max(((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy), 0), 1)
            d = min(d, math.hypot(x - a[0] - t * dx, y - a[1] - t * dy))
    return z + .16 * math.exp(-(d / .7) ** 2)


def wing_sheet(m, name, side, lod):
    """Upper and lower sheet; the painted underside differs. LOD 2 is a single fan each."""
    step, grid = {0: (.55, 1.25), 1: (2.6, 5.5), 2: (7.5, 99.)}[lod]
    pts, a, b = outline(name, step)
    if lod == 2:
        w = wing(name)
        pts = [(0, 0), w['lead'][-1], w['outer'][3], w['outer'][-1]] if name == 'fore' else \
              [(0, 0), w['lead'][-1], w['outer'][4], w['outer'][-1]]
    pts = pts[:-1] if (Vector(pts[0]) - Vector(pts[-1])).length < step * .6 else pts
    n = len(pts)
    inner = []
    if lod < 2:
        polygon = [Vector(p) for p in pts]
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        for i in range(40):
            for j in range(40):
                q = V(x0 + (i + .5 * (j % 2)) * grid, y0 + j * grid * .87)
                inside = False
                for k in range(n):
                    p, r = polygon[k], polygon[k - 1]
                    if (p.y > q.y) != (r.y > q.y) and q.x < (r.x - p.x) * (q.y - p.y) / (r.y - p.y) + p.x:
                        inside = not inside
                if inside and min((q - p).length for p in polygon) > grid * .5:
                    inner.append(q)
    if lod < 2:
        co, _, faces, *_ = delaunay_2d_cdt([Vector(p) for p in pts] + inner,
                                           [(i, (i + 1) % n) for i in range(n)], [list(range(n))], 1, 1e-5)
    else:
        co, faces = [Vector(p) for p in pts], [(0, 1, 2), (0, 2, 3)]
    j, bone, gap = JOINT[name], f"{name}.{'L' if side > 0 else 'R'}", .04 if lod == 0 else 0.
    for under in (0, 1):
        first = len(m.v)
        for p in co:
            z = (wing_height(name, p.x, p.y) if lod < 2 else 0) + (-gap if under else gap)
            near = max(0., 1 - math.hypot(p.x, p.y) / 7)
            hair = (.0011 * near if name == 'hind' or under == 0 else 0.) if lod == 0 else 0.
            m.add((side * (j[0] + p.x), j[1] - p.y, j[2] + z), uv(name, under, p.x, p.y), bone, (hair, 1.))
        for f in faces:
            q = [co[i] for i in f[:3]]
            ccw = (q[1] - q[0]).cross(q[2] - q[0]) > 0      # +z in the wing frame (y flipped below)
            up = (ccw != (side > 0))                         # x and y mirrored into the scene
            idx = [first + i for i in f]
            m.face(*(idx if up != bool(under) else idx[::-1]))


def lerp(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def build(lod):
    m = Mesh()
    H = HEIGHT
    # body: y, z, half width, half height; -y is forward
    profile = [(-6.3, .10, .15, .15), (-6.1, .12, .75, .8), (-5.5, .15, 1.05, 1.1), (-4.7, .15, 1.0, 1.05),
               (-4.1, .2, .8, .85), (-3.6, .35, 1.25, 1.3), (-2.6, .6, 1.85, 1.95), (-1.2, .75, 2.1, 2.2), (.2, .65, 2.0, 2.05),
               (1.4, .4, 1.55, 1.55), (2.2, .2, 1.05, 1.1), (3.2, .1, 1.3, 1.35), (4.8, -.05, 1.5, 1.6),
               (6.6, -.25, 1.5, 1.55), (8.4, -.5, 1.3, 1.35), (10.2, -.8, 1.0, 1.05), (11.6, -1.05, .6, .7), (12.3, -1.2, .12, .15)]
    if lod == 1:
        profile = [profile[i] for i in (0, 2, 4, 7, 10, 13, 15, 17)]
    if lod == 2:
        profile = [profile[i] for i in (0, 7, 17)]

    def bone_at(k):
        y = profile[k][0]
        if lod == 2:
            return {'thorax': 1.}
        if y < -4.3: return {'head': 1.}
        if y < -3.8: return {'head': .5, 'thorax': .5}
        if y < 1.8: return {'thorax': 1.}
        if y < 2.8: return {'thorax': .5, 'abdomen1': .5}
        if y < 6: return {'abdomen1': 1.}
        if y < 8: return {'abdomen1': .5, 'abdomen2': .5}
        return {'abdomen2': 1.}
    lengths = [(p[0] + 6.3) / 18.6 for p in profile]
    fur = lambda k: {0: .0004, 1: .0006}.get(min(k, 2), .0014 if profile[k][0] < 2 else .0005) if lod == 0 else 0
    sides = (20, 6, 3)[lod]
    m.tube([(0, p[0], H + p[1]) for p in profile], [(p[2], p[3]) for p in profile], sides, lambda u, v: None, bone_at, fur, cap=lod < 2)
    count = len(profile) * (sides + 1)
    for i in range(len(m.v)):
        k = min(i // (sides + 1), len(profile) - 1) if i < count else (0 if i == count else len(profile) - 1)
        m.uv[i] = body_uv((i % (sides + 1)) / sides if i < count else .5, lengths[k])

    for side in (1, -1):
        for name in ('hind', 'fore'):
            wing_sheet(m, name, side, lod)
    if lod == 2:
        return m

    black, bone_c = flat_uv('black'), flat_uv('bone')
    for side in (1, -1):
        tag = 'L' if side > 0 else 'R'
        # compound eyes
        n, r = ((14, 9) if lod == 0 else (6, 4))
        ex, ey, ew, eh = FLAT['eye']
        first = len(m.v)
        for i in range(r + 1):
            for k in range(n + 1):
                a, b = math.pi * i / r, 2 * math.pi * k / n
                d = V(math.cos(a), math.sin(a) * math.cos(b), math.sin(a) * math.sin(b))
                m.add((side * (.55 + .72 * d.x), -5.55 + .85 * d.y, H + .28 + .95 * d.z),
                      ((ex + ew * (.5 + .48 * d.y)) / ATLAS, (ey + eh * (.5 - .48 * d.z)) / ATLAS), 'head')
        for i in range(r):
            for k in range(n):
                q = [first + i * (n + 1) + k, first + i * (n + 1) + k + 1, first + (i + 1) * (n + 1) + k + 1, first + (i + 1) * (n + 1) + k]
                m.face(*(q[::-1] if side > 0 else q))
        # antennae, clubbed and ringed
        ax, ay, aw, ah = FLAT['antenna']
        rings = 26 if lod == 0 else 5
        path, rad = [], []
        for k in range(rings):
            t = k / (rings - 1)
            path.append((side * (.35 + 5.6 * t), -6.0 - 9.6 * t, H + .95 + 5.4 * t - 2.0 * t * t))
            rad.append(.11 + .27 * max(0, 1 - ((t - .93) / .09) ** 2) if t > .8 else .11)
        if lod: rad = [.13, .12, .12, .13, .3]
        rad[-1] = .1 if lod == 0 else .3
        m.tube(path, rad, 6 if lod == 0 else 3, lambda u, v: ((ax + (.2 + .6 * u) * 40) / ATLAS, (ay + 2 + v * (ah - 4)) / ATLAS),
               lambda k: 'antenna.' + tag)
        # walking legs: hip, knee, ankle, foot
        for i, (hy, fx, fy) in enumerate(LEGS):
            hip, foot = V(side * .8, hy, H - .75), V(side * fx, fy, .12)
            knee = hip.lerp(foot, .42) + V(0, 0, 2.3)
            ankle = hip.lerp(foot, .8) + V(0, 0, -.05); ankle.z = 1.0
            b = lambda k, i=i, tag=tag: f'leg{i}.{tag}' if k < 3 else f'shin{i}.{tag}'
            if lod == 0:
                p = [hip, hip.lerp(knee, .5), knee.lerp(hip, .06), knee.lerp(ankle, .06), knee.lerp(ankle, .5), ankle,
                     ankle.lerp(foot, .35), ankle.lerp(foot, .7), foot + V(side * .5, 0, 0)]
                m.tube(p, [.26, .3, .2, .19, .17, .15, .13, .11, .07], 6, lambda u, v: bone_c if .3 < v < .62 else black, b)
                for _ in range(14):                       # bristles
                    t, along = random.random(), knee.lerp(ankle, random.random())
                    d = V(random.uniform(-1, 1), random.uniform(-1, 1), -.4).normalized()
                    q = [m.add(along + V(0, 0, .05), black, f'shin{i}.{tag}'), m.add(along - V(0, 0, .05), black, f'shin{i}.{tag}'),
                         m.add(along + d * .55 + (ankle - knee).normalized() * .4, black, f'shin{i}.{tag}')]
                    m.both(q)
            else:
                m.tube([hip, knee, knee.lerp(ankle, .02), foot], [.28, .2, .2, .1], 3, lambda u, v: black,
                       lambda k, i=i, tag=tag: f'leg{i}.{tag}' if k < 2 else f'shin{i}.{tag}', cap=False)
        if lod == 0:
            # brush-like front legs folded on the chest, and the palps
            m.tube([(side * .6, -3.2, H - .7), (side * .95, -4.4, H - 1.35), (side * .6, -3.0, H - 1.75)], [.26, .24, .12], 6,
                   lambda u, v: bone_c, lambda k: 'thorax', lambda k: .0006)
            m.tube([(side * .28, -6.0, H - .55), (side * .34, -6.9, H - .15), (side * .34, -7.6, H + .45)], [.24, .3, .08], 7,
                   lambda u, v: body_uv(.1, .32), lambda k: 'head', lambda k: .0004)
    if lod == 0:
        # tongue: a coil between the palps, its bone uncoils it by scaling the bones along the chain
        path, rad, turns = [], [], 2.3
        for k in range(46):
            t = k / 45
            a = 2 * math.pi * turns * t
            r = .78 * (1 - .8 * t)
            path.append((0, -6.45 - r * math.sin(a), H - 1.25 + r * math.cos(a)))
            rad.append(.12 - .06 * t)
        m.tube(path, rad, 5, lambda u, v: black, lambda k: 'tongue')
        # straight tongue, hidden inside the head until it is used
        m.tube([(0, -5.6, H - .2 - .05 * k) for k in range(12)], [.1 - .004 * k for k in range(12)], 5, lambda u, v: black,
               lambda k: 'probe')
        # loose long hairs that break the outline where fur shells are not drawn
        for _ in range(620):
            y = random.choice((random.uniform(-4.2, 1.6), random.uniform(-4.2, 1.6), random.uniform(-5.9, 3.0)))
            k = max(i for i in range(len(profile)) if profile[i][0] <= y)
            t = (y - profile[k][0]) / (profile[k + 1][0] - profile[k][0])
            z, w, h = (profile[k][j] + (profile[k + 1][j] - profile[k][j]) * t for j in (1, 2, 3))
            q = random.uniform(0, 2 * math.pi)
            d = V(math.sin(q), 0, math.cos(q))
            root = V(d.x * w * .96, y, H + z + d.z * h * .96)
            tip = root + (d + V(random.uniform(-.3, .3), random.uniform(.5, 1.3), random.uniform(-.2, .2))).normalized() * random.uniform(.7, 1.5)
            across = d.cross(tip - root).normalized() * .035
            c = body_uv(.5 + random.uniform(-.15, .15), random.uniform(.24, .36) if d.z > -.2 else .1)
            b = bone_at(k)
            i = [m.add(root - across, c, b), m.add(root + across, c, b), m.add(tip, c, b)]
            m.both(i)
    return m


BONES = {'root': (None, (0, 0, 0)), 'thorax': ('root', (0, 0, HEIGHT)), 'head': ('thorax', (0, -4.1, HEIGHT)),
         'abdomen1': ('thorax', (0, 2.0, HEIGHT + .3)), 'abdomen2': ('abdomen1', (0, 7.0, HEIGHT - .2)),
         'tongue': ('head', (0, -5.9, HEIGHT - .55)), 'probe': ('head', (0, -5.6, HEIGHT - .2))}
for tag, side in (('L', 1), ('R', -1)):
    for name, j in JOINT.items():
        BONES[f'{name}.{tag}'] = ('thorax', (side * j[0], j[1], j[2]))
    BONES['antenna.' + tag] = ('head', (side * .35, -6.0, HEIGHT + .95))
    for i, (hy, fx, fy) in enumerate(LEGS):
        hip, foot = V(side * .8, hy, HEIGHT - .75), V(side * fx, fy, .12)
        BONES[f'leg{i}.{tag}'] = ('root', tuple(hip))
        BONES[f'shin{i}.{tag}'] = (f'leg{i}.{tag}', tuple(hip.lerp(foot, .42) + V(0, 0, 2.3)))


def armature():
    data = bpy.data.armatures.new('rig'); rig = bpy.data.objects.new('butterfly_rig', data)
    bpy.context.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for name, (parent, head) in BONES.items():
        b = data.edit_bones.new(name)
        b.head = Vector(head) * MM; b.tail = b.head + V(0, .002, 0); b.roll = 0   # all along +y: same frame everywhere
        if parent: b.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    for b in rig.pose.bones: b.rotation_mode = 'QUATERNION'
    return rig


def material(size):
    """The far details are never larger on screen than their small texture."""
    mat = bpy.data.materials.new('butterfly'); mat.use_nodes = True
    mat.use_backface_culling = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(os.path.abspath(ATLAS_PNG), check_existing=False)
    if size < ATLAS:
        tex.image.scale(size, size)
        tex.image.filepath_raw = os.path.abspath(os.path.join(OUT, f'atlas_{size}.png')); tex.image.file_format = 'PNG'
        tex.image.save()
    mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = .72
    return mat


def to_object(m, name, rig, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([p * MM for p in m.v], [], m.f)
    uv0, uv1 = me.uv_layers.new(name='UVMap'), me.uv_layers.new(name='FurMetres')
    for loop in me.loops:
        a, b = m.uv[loop.vertex_index], m.fur[loop.vertex_index]
        uv0.data[loop.index].uv = (a[0], 1 - a[1]); uv1.data[loop.index].uv = (b[0], 1 - b[1])
    me.materials.append(mat)
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    for i, w in enumerate(m.w):
        for bone, value in w.items():
            (ob.vertex_groups.get(bone) or ob.vertex_groups.new(name=bone)).add([i], value, 'REPLACE')
    ob.parent = rig; ob.modifiers.new('rig', 'ARMATURE').object = rig
    return ob


def ease(t): return .5 - .5 * math.cos(math.pi * min(max(t, 0), 1))
def bump(t, a, b): return math.sin(math.pi * (t - a) / (b - a)) ** 2 if a < t < b else 0.
W = lambda k, t, p=0.: math.sin(2 * math.pi * (k * t + p))


def pose_defaults():
    return dict(wing=0., lag=0., twist=0., sweep=0., pitch=0., lift=0., head=0., turn=0., ant=(0., 0.), abdomen=0.,
                legs=0., probe=0., step=None, roll=0.)


# wing: degrees above the horizon (90 = closed over the back)
def fly(t):
    p = pose_defaults(); q = 2 * math.pi * t
    p.update(wing=30 + 56 * math.cos(q), lag=-13 * math.sin(q), twist=-15 * math.sin(q), sweep=5 * math.cos(q), pitch=9 + 9 * math.sin(q),
             lift=-2.6 * math.cos(q - .5), abdomen=-9 * math.sin(q - .6), legs=1., ant=(4 * math.sin(q), 0), head=-6)
    return p
def glide(t):
    p = pose_defaults()
    p.update(wing=17 + 2.5 * W(2, t) + 1.5 * W(5, t), lag=1.5 * W(2, t, .2), twist=2 * W(3, t), pitch=5 + 1.5 * W(1, t), roll=2.5 * W(1, t, .3), legs=1.)
    return p
def idle(t):          # basking: the wings open and close, never in step with the feelers
    p = pose_defaults(); o = .5 + .5 * W(2, t, -.25)
    p.update(wing=8 + 66 * o * o + 3 * bump(t, .3, .36) + 3 * bump(t, .36, .41), lag=5 * W(2, t, .1), ant=(5 * W(3, t), 5 * W(5, t, .3)), abdomen=1.5 * W(2, t), head=2 * W(1, t, .4), turn=3 * W(1, t))
    return p
def rest(t):          # closed over the back, dead leaf side out
    p = pose_defaults()
    p.update(wing=87.2 + .8 * W(1, t), sweep=-24, lag=0, ant=(18 + 2 * W(2, t), 3 * W(3, t)), abdomen=1.2 * W(1, t))
    return p
def graze(t):         # tongue out, probing the flower
    p = pose_defaults(); o = .5 + .5 * W(1, t, -.25)
    p.update(wing=46 + 36 * o, lag=4 * W(1, t, .1), probe=1 - .4 * bump(t, .46, .60) - .25 * bump(t, .80, .9), pitch=-8 - 2 * W(2, t), head=-14 + 5 * W(2, t), turn=7 * W(1, t),
             ant=(-8 + 4 * W(3, t), 4 * W(4, t)), abdomen=3)
    return p
def alert(t):         # a flash of the open wings
    p = pose_defaults(); o = ease(t / .12) * (1 - ease((t - .72) / .28))
    p.update(wing=84 - 82 * o, sweep=-10 * (1 - o) + 8 * o, ant=(14 - 22 * o, 3 * W(4, t)), pitch=3 * o)
    return p
STRIDE = 5.0          # millimetres per cycle
def walk(t):
    p = pose_defaults()
    p.update(wing=78 + 3 * W(2, t), sweep=-10, step=t, ant=(4 * W(1, t), 6 * W(1, t, .25)), lift=.15 * W(2, t), turn=2 * W(1, t))
    return p


CLIPS = dict(idle=(idle, 5.), rest=(rest, 4.), graze=(graze, 4.), alert=(alert, 1.6), walk=(walk, .8), fly=(fly, 1.), glide=(glide, 2.))


def rot(axis, degrees): return Matrix.Rotation(math.radians(degrees), 3, axis)


def apply(rig, p, frame):
    bones = rig.pose.bones
    # every rest frame is the armature frame, so a pose rotation is written in it directly
    def put(name, r=None, move=None, scale=None):
        b = bones[name]
        if r is not None: b.rotation_quaternion = r.to_quaternion(); b.keyframe_insert('rotation_quaternion', frame=frame)
        if move is not None: b.location = Vector(move) * MM; b.keyframe_insert('location', frame=frame)
        if scale is not None: b.scale = scale; b.keyframe_insert('scale', frame=frame)
    body = rot('Y', p['roll']) @ rot('X', p['pitch'])
    put('thorax', body, (0, 0, p['lift']))
    put('head', rot('Z', p['turn']) @ rot('X', p['head']))
    put('abdomen1', rot('X', p['abdomen'])); put('abdomen2', rot('X', p['abdomen'] * .8))
    out = p['probe']
    put('tongue', scale=(1, 1, 1) if out < .02 else (.02, .02, .02))
    put('probe', rot('X', -8), scale=(1, 1, 1 + 9.5 * out) if out > .02 else (.5, .5, .5))
    for tag, side in (('L', 1), ('R', -1)):
        for name, extra in (('fore', 0.), ('hind', p['lag'] - 4.)):
            a = min(p['wing'] + extra, 88. if name == 'fore' else 84.)
            r = rot('Y', -side * a) @ rot('Z', side * (-p['sweep'] if name == 'fore' else p['sweep'] * -.3)) @ rot('X', p['twist'] * (1. if name == 'fore' else .6))
            put(f'{name}.{tag}', r)
        put('antenna.' + tag, rot('X', -p['ant'][0]) @ rot('Z', side * p['ant'][1]))
        for i, (hy, fx, fy) in enumerate(LEGS):
            hip = Vector(BONES[f'leg{i}.{tag}'][1]); knee = Vector(BONES[f'shin{i}.{tag}'][1]); foot = V(side * fx, fy, .12)
            goal, base = foot.copy(), V(0, 0, 0)
            if p['step'] is not None:                       # tripod gait, three feet always hold
                q = (p['step'] + (.5 if (i + (side > 0)) % 2 else 0)) % 1
                s = q / .6 if q < .6 else 1 - (q - .6) / .4
                goal.y += STRIDE * .6 * (s - .5)
                if q >= .6: goal.z += 1.1 * math.sin(math.pi * (q - .6) / .4)
            if p['legs']:                                    # tucked under the thorax, trailing
                goal = V(side * 1.5, hy + 5.4, HEIGHT - 2.0); base = V(0, 0, p['lift'])
            L1, L2 = (knee - hip).length, (foot - knee).length
            reach = goal - hip; D = min(max(reach.length, abs(L1 - L2) + .05), L1 + L2 - .05); d = reach.normalized()
            up = V(0, 0, 1) if not p['legs'] else V(side * .7, 0, -1)
            up = (up - d * up.dot(d)).normalized()
            c = (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D)
            k = hip + d * (L1 * c) + up * (L1 * math.sqrt(max(0, 1 - c * c)))
            r1 = (knee - hip).rotation_difference(k - hip).to_matrix()
            r2 = (r1 @ (foot - knee)).rotation_difference(hip + d * D - k).to_matrix()
            put(f'leg{i}.{tag}', r1, base)
            put(f'shin{i}.{tag}', r1.inverted() @ r2 @ r1)


bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bpy.context.scene.render.fps = FPS
os.makedirs(OUT, exist_ok=True)
rig, mats = armature(), [material(size) for size in (ATLAS, 512, 128)]
objects = [to_object(build(lod), f'butterfly_lod{lod}', rig, mats[lod]) for lod in range(3)]
rig.animation_data_create()
for name, (shape, seconds) in CLIPS.items():
    action = bpy.data.actions.new(name); rig.animation_data.action = action
    frames = round(seconds * FPS)
    for f in range(frames + 1):
        apply(rig, shape((f % frames) / frames), f)
    track = rig.animation_data.nla_tracks.new(); track.name = name
    track.strips.new(name, 0, action); track.mute = True
rig.animation_data.action = None
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(OUT, 'butterfly.blend')))
for lod, ob in enumerate(objects):
    ob.data.calc_loop_triangles()
    print('LOD', lod, 'triangles', len(ob.data.loop_triangles), 'vertices', len(ob.data.vertices))
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    for t in rig.animation_data.nla_tracks: t.mute = False
    bpy.ops.export_scene.gltf(filepath=os.path.abspath(os.path.join(OUT, 'butterfly.glb' if lod == 0 else f'butterfly_lod{lod}.glb')),
                              export_format='GLB', use_selection=True, export_animation_mode='NLA_TRACKS', export_yup=True,
                              export_influence_nb=4, export_optimize_animation_size=False)
    for t in rig.animation_data.nla_tracks: t.mute = True
