"""Shared Blender parts of the insect models: meshes, skeleton, leg solver, clips, export.

Millimetres, facing -y, left = +x, feet at z = 0. A species module gives
  KIND, HEIGHT, BONES {name: (parent, head)}, LEGS [(hip, knee, foot)], TUCK(i, side) -> foot in flight,
  MATERIAL (roughness of the body), build(lod) -> Mesh, CLIPS {name: (pose(t), seconds)}
and a pose is {'bones': {name: Matrix}, 'move': {bone: mm}, 'scale': {bone: xyz}, 'tuck': 0/1, 'step': t or None}.
"""
import bpy, math, os, random, sys
from mathutils import Matrix, Vector
from mathutils.geometry import delaunay_2d_cdt
import insect_shape as shape

MM, FPS = .001, 30
V = lambda *a: Vector(a)
W = lambda k, t, p=0.: math.sin(2 * math.pi * (k * t + p))
def ease(t): return .5 - .5 * math.cos(math.pi * min(max(t, 0), 1))
def bump(t, a, b): return math.sin(math.pi * (t - a) / (b - a)) ** 2 if a < t < b else 0.
def rot(axis, degrees): return Matrix.Rotation(math.radians(degrees), 3, axis)


def flap(side, up, back=0., twist=0.):
    """Wing pose: degrees above the horizon, swept back, leading edge up."""
    return rot('Y', -side * up) @ rot('Z', side * back) @ rot('X', twist)


class Mesh:
    def __init__(self, kind, lod):
        self.kind, self.lod, self.mat = kind, lod, 0
        self.v, self.f, self.uv, self.fur, self.w, self.m = [], [], [], [], [], []

    def add(self, p, uv, bones, fur=(0, 0)):
        self.v.append(Vector(p)); self.uv.append(uv); self.fur.append(fur)
        self.w.append(bones if isinstance(bones, dict) else {bones: 1.})
        return len(self.v) - 1

    def face(self, *i):
        self.f.append(i); self.m.append(self.mat)

    def both(self, tri):
        self.face(*tri)
        self.face(*[self.add(self.v[i], self.uv[i], self.w[i], self.fur[i]) for i in tri[::-1]])

    def at(self, part, u, v): return shape.part_uv(self.kind, part, u, v)

    def tube(self, path, radii, sides, part, bones, v0=0., v1=1., fur=0., cap=True, by_length=True):
        """Rings along a path; radii are numbers or (side, up); u = 0.5 on top."""
        path = [Vector(p) for p in path]; n = len(path)
        run = [0.]
        for a, b in zip(path[:-1], path[1:]): run.append(run[-1] + (b - a).length)
        rings = []
        for k, p in enumerate(path):
            d = (path[min(k + 1, n - 1)] - path[max(k - 1, 0)]).normalized()
            side = d.cross(V(0, 0, 1)) if abs(d.z) < .95 else d.cross(V(0, 1, 0))
            side.normalize(); up = side.cross(d)
            r = radii[k] if isinstance(radii[k], tuple) else (radii[k],) * 2
            t = v0 + (v1 - v0) * (run[k] / run[-1] if by_length else k / (n - 1))
            b, f = (bones(k) if callable(bones) else bones), (fur(k) if callable(fur) else fur)
            rings.append([self.add(p - side * (math.sin(q) * r[0]) - up * (math.cos(q) * r[1]), self.at(part, q / 2 / math.pi, t), b, (f, 0))
                          for q in (2 * math.pi * s / sides for s in range(sides + 1))])
        for a, b in zip(rings[:-1], rings[1:]):
            for s in range(sides): self.face(a[s], a[s + 1], b[s + 1], b[s])
        if cap:
            for ring, p, first in ((rings[0], path[0], True), (rings[-1], path[-1], False)):
                c = self.add(p, self.uv[ring[sides // 2]], self.w[ring[0]], self.fur[ring[0]])
                for s in range(sides): self.face(*((c, ring[s + 1], ring[s]) if first else (c, ring[s], ring[s + 1])))

    def ball(self, centre, radii, part, bones, n=16, r=10, turn=None, fur=0., pole='x', power=1.):
        """Ellipsoid; pole 'y': u around the body axis (0.5 = top), v front to back; 'x': planar uv seen from the side."""
        first, turn = len(self.v), turn or Matrix.Identity(3)
        for i in range(r + 1):
            for k in range(n + 1):
                a, b = math.pi * i / r, 2 * math.pi * k / n
                s = math.sin(a) ** power
                if pole == 'y': d, uv = V(-math.sin(b) * s, -math.cos(a), -math.cos(b) * s), (k / n, i / r)
                else:
                    d = V(math.cos(a), s * math.cos(b), s * math.sin(b)); uv = (.5 + .48 * d.y, .5 - .48 * d.z)
                p = Vector(centre) + turn @ V(d.x * radii[0], d.y * radii[1], d.z * radii[2])
                self.add(p, self.at(part, *uv), bones, (fur, 0))
        for i in range(r):
            for k in range(n):
                q = [first + i * (n + 1) + k, first + i * (n + 1) + k + 1, first + (i + 1) * (n + 1) + k + 1, first + (i + 1) * (n + 1) + k]
                p = [self.v[j] for j in q]
                normal = (p[2] - p[0]).cross(p[3] - p[1])
                out = sum(p, V(0, 0, 0)) / 4 - Vector(centre)
                if (p[2] - p[0]).length < 1e-7: continue
                self.face(*(q if normal.dot(out) > 0 else q[::-1]))

    def leg(self, i, tag, hip, knee, foot, radii, part='leg', bristles=0, sides=6):
        side = 1 if tag == 'L' else -1
        hip, knee, foot = (V(side * p[0], p[1], p[2]) for p in (hip, knee, foot))
        a, b = f'leg{i}.{tag}', f'shin{i}.{tag}'
        if self.lod:
            self.tube([hip, knee, foot], [radii[0], radii[1], radii[2]], 3, part, lambda k: a if k < 2 else b, cap=False); return
        ankle = knee.lerp(foot, .68); ankle.z = max(ankle.z, foot.z + (knee.z - foot.z) * .13)
        toe = foot + V(side * radii[0] * 1.3, -radii[0] * .6, 0)
        path = [hip, hip.lerp(knee, .4), hip.lerp(knee, .93), knee.lerp(ankle, .05), knee.lerp(ankle, .5), ankle, ankle.lerp(foot, .5), foot, toe]
        r0, r1, r2 = radii
        self.tube(path, [r0 * .8, r0, r1 * .9, r1, r1 * .8, r1 * .75, r2 * 1.1, r2, r2 * .5], sides, part, lambda k: a if k < 3 else b)
        for _ in range(bristles):
            p = knee.lerp(ankle, random.random()); d = V(random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-.8, .3)).normalized()
            run = (ankle - knee).normalized()
            q = [self.add(p + run * r1 * .25, self.at(part, .5, .8), b), self.add(p - run * r1 * .25, self.at(part, .5, .8), b),
                 self.add(p + d * r1 * 2.2 + run * r1 * 1.6, self.at(part, .5, .8), b)]
            self.both(q)

    def hair(self, count, centre, radii, y0, y1, part, bones, length, width, below=.35):
        """Loose hairs on an ellipsoid between y0 and y1."""
        if self.lod: return
        c = Vector(centre)
        for _ in range(count):
            y = random.uniform(y0, y1); q = random.uniform(-math.pi, math.pi)
            if abs(q) > math.pi * (1 - below * .5) and random.random() < .7: continue
            r = math.sqrt(max(0, 1 - ((y - c.y) / radii[1]) ** 2))
            root = V(c.x + math.sin(q) * radii[0] * r * .97, y, c.z + math.cos(q) * radii[2] * r * .97)
            d = V((root.x - c.x) / radii[0] ** 2, (y - c.y) / radii[1] ** 2, (root.z - c.z) / radii[2] ** 2).normalized()
            tip = root + (d + V(random.uniform(-.3, .3), random.uniform(.1, .8), random.uniform(-.2, .2))).normalized() * length * random.uniform(.6, 1.2)
            across = d.cross(tip - root); across = (across.normalized() if across.length > 1e-6 else V(1, 0, 0)) * width
            uv = self.at(part, random.random(), random.random())
            self.both([self.add(root - across, uv, bones), self.add(root + across, uv, bones), self.add(tip, uv, bones)])

    def wing(self, name, side, joint, bone, camber=.03, relief=.05, clear=True, step=(.5, 2.4), grid=(1.1, 5.), scale_edge=1.):
        """Two sheets with the painted veins raised. LOD 2 is one quad per sheet."""
        lead, trail, veins = shape.WINGS[self.kind][name]
        if self.lod == 2:
            co = [Vector(p) for p in (lead[0], lead[-2], trail[1], trail[len(trail) * 2 // 3])]; faces = [(0, 1, 2), (0, 2, 3)]
        else:
            s, g = step[self.lod], grid[self.lod]
            pts = shape.spline(lead + trail, s)
            if (Vector(pts[0]) - Vector(pts[-1])).length < s * .6: pts = pts[:-1]
            poly, n, inner = [Vector(p) for p in pts], len(pts), []
            x0, y0 = min(p.x for p in poly), min(p.y for p in poly); x1, y1 = max(p.x for p in poly), max(p.y for p in poly)
            for j in range(int((y1 - y0) / g / .87) + 1):
                for i in range(int((x1 - x0) / g) + 1):
                    q = V(x0 + (i + .5 * (j % 2)) * g, y0 + (j + .5) * g * .87); inside = False
                    for k in range(n):
                        p, r = poly[k], poly[k - 1]
                        if (p.y > q.y) != (r.y > q.y) and q.x < (r.x - p.x) * (q.y - p.y) / (r.y - p.y) + p.x: inside = not inside
                    if inside and min((q - p).length for p in poly) > g * .45: inner.append(q)
            co, _, faces, *_ = delaunay_2d_cdt(poly + inner, [(i, (i + 1) % n) for i in range(n)], [list(range(n))], 1, 1e-5)

        def height(p):
            if self.lod == 2: return 0.
            d = 9.
            for line in veins:
                for a, b in zip(line[:-1], line[1:]):
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    t = min(max(((p.x - a[0]) * dx + (p.y - a[1]) * dy) / (dx * dx + dy * dy), 0), 1)
                    d = min(d, math.hypot(p.x - a[0] - t * dx, p.y - a[1] - t * dy))
            return camber * p.x * (1 - p.x / (2.2 * lead[-1][0])) + relief * math.exp(-(d / (relief * 5)) ** 2)
        z, was = [height(p) for p in co], self.mat
        self.mat = 1 if clear else 0
        for under in (0, 1):
            gap, first = (-.012 if under else .012), len(self.v)
            for p, h in zip(co, z):
                self.add((side * (joint[0] + p.x), joint[1] - p.y, joint[2] + h + gap), shape.wing_uv(self.kind, name, p.x, p.y), bone, (0., 1.))
            for f in faces:
                q = [co[i] for i in f[:3]]
                up = ((q[1] - q[0]).cross(q[2] - q[0]) > 0) != (side > 0)
                i = [first + k for k in f]
                self.face(*(i if up != bool(under) else i[::-1]))
        self.mat = was


def with_legs(bones, legs):
    """Adds the leg bones; the knee sits where build() bends the leg."""
    for tag, side in (('L', 1), ('R', -1)):
        for i, (hip, knee, foot) in enumerate(legs):
            bones[f'leg{i}.{tag}'] = ('root', (side * hip[0], hip[1], hip[2]))
            bones[f'shin{i}.{tag}'] = (f'leg{i}.{tag}', (side * knee[0], knee[1], knee[2]))
    return bones


def solve_legs(sp, pose, put):
    move = V(*pose.get('move', {}).get('thorax', (0, 0, 0)))
    for tag, side in (('L', 1), ('R', -1)):
        for i, leg in enumerate(sp.LEGS):
            hip, knee, foot = (V(side * p[0], p[1], p[2]) for p in leg)
            goal, up, base = foot.copy(), knee - hip.lerp(foot, .5), V(0, 0, 0)
            step = pose.get('step')
            if step is not None:                               # tripod gait: three feet always hold
                q = (step + (.5 if (i + (side > 0)) % 2 else 0)) % 1
                s = q / .6 if q < .6 else 1 - (q - .6) / .4
                goal.y += sp.STRIDE * .6 * (s - .5)
                if q >= .6: goal.z += sp.STRIDE * .22 * math.sin(math.pi * (q - .6) / .4)
            lift = pose.get('foot', {}).get(i)
            if lift: goal += V(side * lift[0], lift[1], lift[2])
            if pose.get('tuck'):
                goal, up = sp.TUCK(i, side); base = move
            elif move.length: base = move
            hip2 = hip + base
            if pose.get('tuck'): goal = goal + base
            L1, L2 = (knee - hip).length, (foot - knee).length
            reach = goal - hip2; D = min(max(reach.length, abs(L1 - L2) + .02 * L1), (L1 + L2) * .998); d = reach.normalized()
            up = (up - d * up.dot(d)).normalized()
            c = (L1 * L1 + D * D - L2 * L2) / (2 * L1 * D)
            bend = hip2 + d * (L1 * c) + up * (L1 * math.sqrt(max(0, 1 - c * c)))
            r1 = (knee - hip).rotation_difference(bend - hip2).to_matrix()
            r2 = (r1 @ (foot - knee)).rotation_difference(hip2 + d * D - bend).to_matrix()
            put(f'leg{i}.{tag}', r1, base); put(f'shin{i}.{tag}', r1.inverted() @ r2 @ r1)


def run(sp, atlas, out):
    random.seed(5); os.makedirs(out, exist_ok=True)
    bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
    bpy.context.scene.render.fps = FPS
    data = bpy.data.armatures.new('rig'); rig = bpy.data.objects.new('rig', data)
    bpy.context.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode='EDIT')
    for name, (parent, head) in sp.BONES.items():
        b = data.edit_bones.new(name); b.head = Vector(head) * MM; b.tail = b.head + V(0, .002, 0); b.roll = 0
        if parent: b.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    for b in rig.pose.bones: b.rotation_mode = 'QUATERNION'

    def materials(size):
        image = bpy.data.images.load(os.path.abspath(atlas), check_existing=False)
        image.alpha_mode = 'CHANNEL_PACKED'
        if size < image.size[0]:
            image.scale(size, size); image.filepath_raw = os.path.abspath(os.path.join(out, f'{sp.KIND}_{size}.png'))
            image.file_format = 'PNG'; image.save()
        result = []
        for name, rough in (('body', sp.MATERIAL), ('wing_clear', .22)):
            mat = bpy.data.materials.new(name); mat.use_nodes = True; mat.use_backface_culling = True
            bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
            tex = mat.node_tree.nodes.new('ShaderNodeTexImage'); tex.image = image
            mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); bsdf.inputs['Roughness'].default_value = rough
            if name == 'wing_clear':
                mat.node_tree.links.new(tex.outputs['Alpha'], bsdf.inputs['Alpha']); mat.surface_render_method = 'DITHERED'
            result.append(mat)
        return result

    objects = []
    for lod, size in enumerate((4096, 512, 128)):
        m = sp.build(lod); mats = materials(size)
        me = bpy.data.meshes.new(f'lod{lod}'); me.from_pydata([p * MM for p in m.v], [], m.f)
        uv0, uv1 = me.uv_layers.new(name='UVMap'), me.uv_layers.new(name='FurMetres')
        for loop in me.loops:
            a, b = m.uv[loop.vertex_index], m.fur[loop.vertex_index]
            uv0.data[loop.index].uv = (a[0], 1 - a[1]); uv1.data[loop.index].uv = (b[0], 1 - b[1])
        for mat in mats if any(m.m) else mats[:1]: me.materials.append(mat)
        for p, k in zip(me.polygons, m.m): p.use_smooth = True; p.material_index = k
        ob = bpy.data.objects.new(f'lod{lod}', me); bpy.context.collection.objects.link(ob); objects.append(ob)
        for i, w in enumerate(m.w):
            for bone, value in w.items(): (ob.vertex_groups.get(bone) or ob.vertex_groups.new(name=bone)).add([i], value, 'REPLACE')
        ob.parent = rig; ob.modifiers.new('rig', 'ARMATURE').object = rig
    rig.animation_data_create()
    for name, (shape_at, seconds) in sp.CLIPS.items():
        action = bpy.data.actions.new(name); rig.animation_data.action = action
        frames = round(seconds * FPS)
        for f in range(frames + 1):
            pose, seen = shape_at((f % frames) / frames), {}
            def put(bone, r=None, move=None): seen[bone] = (r, move)
            for bone, r in pose.get('bones', {}).items(): put(bone, r, pose.get('move', {}).get(bone))
            if 'thorax' not in seen: put('thorax', None, pose.get('move', {}).get('thorax'))
            solve_legs(sp, pose, put)
            for b in rig.pose.bones:
                r, move = seen.get(b.name, (None, None))
                b.rotation_quaternion = (r or Matrix.Identity(3)).to_quaternion(); b.location = V(*(move or (0, 0, 0))) * MM
                b.scale = pose.get('scale', {}).get(b.name, (1, 1, 1))
                for path in ('rotation_quaternion', 'location', 'scale'): b.keyframe_insert(path, frame=f)
        track = rig.animation_data.nla_tracks.new(); track.name = name; track.strips.new(name, 0, action); track.mute = True
    rig.animation_data.action = None
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(os.path.join(out, sp.KIND + '.blend')))
    for lod, ob in enumerate(objects):
        ob.data.calc_loop_triangles(); print(sp.KIND, 'LOD', lod, 'triangles', len(ob.data.loop_triangles), 'vertices', len(ob.data.vertices))
        bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); rig.select_set(True); bpy.context.view_layer.objects.active = rig
        for t in rig.animation_data.nla_tracks: t.mute = False
        bpy.ops.export_scene.gltf(filepath=os.path.abspath(os.path.join(out, sp.KIND + (f'_lod{lod}' if lod else '') + '.glb')), export_format='GLB',
                                  use_selection=True, export_animation_mode='NLA_TRACKS', export_yup=True, export_influence_nb=4, export_optimize_animation_size=False)
        for t in rig.animation_data.nla_tracks: t.mute = True
