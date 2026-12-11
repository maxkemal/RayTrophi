"""Build the Hayal Dünyası static environment in Blender 5.3."""
import argparse
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import interpolate_bezier

PI = math.pi
TAU = math.tau
RNG = random.Random(7453)
ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "local_assets" / "hayal_dunyasi"
CAPTURES = ROOT / "docs" / "dev" / ".captures"
COLLECTION = None
PRIMITIVES = {}


def linear(value):
    return value / 12.92 if value < 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def color(hex_code):
    return tuple(linear(int(hex_code[i:i + 2], 16) / 255) for i in (0, 2, 4))


def normal_image(name, stretch, amplitude):
    size = 128
    x, y = np.meshgrid(*(np.arange(size) * TAU / size for _ in range(2)))
    h = (np.sin(x * 7 * stretch + np.cos(y * 5)) * np.cos(y * 7)
         + 0.27 * np.sin(x * 21 * stretch + y * 23)
         + 0.16 * np.cos(y * 37 - x * 17))
    dx = (np.roll(h, 1, 1) - np.roll(h, -1, 1)) * amplitude
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * amplitude
    length = np.sqrt(1 + dx * dx + dy * dy)
    rgba = np.stack((.5 + .5 * dx / length, .5 + .5 * dy / length,
                     .5 + .5 / length, np.ones_like(h)), axis=-1).astype(np.float32)
    img = bpy.data.images.new(name, width=size, height=size, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def moss_color_map(mat):
    size=768
    x,y=np.meshgrid(*(np.linspace(0,TAU,size,endpoint=False) for _ in range(2)))
    patch=(.45*np.sin(x*4+y*3)+.23*np.cos(y*12-x*7)+.15*np.sin(x*17+y*13))
    speckle=np.random.default_rng(7453).normal(0,.14,(size,size))
    value=np.clip(1+patch*.20+speckle*.24,.79,1.20)
    rgba=np.ones((size,size,4),dtype=np.float32)
    base=np.array([121,166,67])/255
    rgba[:,:,:3]=np.clip(value[:,:,None]*base,0,1)
    image=bpy.data.images.new("Meadow pigment | packed",width=size,height=size,alpha=False)
    image.pixels.foreach_set(rgba.ravel())
    image.pack()
    node=mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image=image
    shader=mat.node_tree.nodes.get("Principled BSDF")
    mat.node_tree.links.new(node.outputs["Color"],shader.inputs["Base Color"])


def material(name, hex_code, rough=.43, coat=.12, emission=0, texture=None):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color(hex_code), 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    for socket, value in {
        "Base Color": mat.diffuse_color, "Roughness": rough,
        "Coat Weight": coat, "Coat Roughness": .3,
        "Emission Color": mat.diffuse_color, "Emission Strength": emission,
    }.items():
        shader.inputs[socket].default_value = value
    if texture:
        tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = texture
        normal = mat.node_tree.nodes.new("ShaderNodeNormalMap")
        normal.inputs["Strength"].default_value = .34
        mat.node_tree.links.new(tex.outputs["Color"], normal.inputs["Color"])
        mat.node_tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    return mat


def group(name, export=True):
    global COLLECTION
    COLLECTION = bpy.data.collections.new(name)
    COLLECTION["studio_export"] = export
    bpy.context.scene.collection.children.link(COLLECTION)
    return COLLECTION


def adopt(obj, name, mat):
    obj.name = name
    if obj.type == "MESH":
        obj.data.name = name
    if COLLECTION not in obj.users_collection:
        for coll in list(obj.users_collection):
            coll.objects.unlink(obj)
        COLLECTION.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    return obj


def mesh(name, points, faces, mat, uv=None, smooth=True, origin=None):
    center = Vector(origin) if origin else sum(map(Vector, points), Vector((0, 0, 0))) / len(points)
    data = bpy.data.meshes.new(name)
    data.from_pydata([Vector(p) - center for p in points], [], faces)
    data.update()
    out = bpy.data.objects.new(name, data)
    COLLECTION.objects.link(out)
    out.location = center
    layer = data.uv_layers.new(name="UVMap")
    ext = [max(p[i] for p in points) - min(p[i] for p in points) for i in range(3)]
    mins = [min(p[i] for p in points) for i in range(3)]
    for face in data.polygons:
        face.use_smooth = smooth
        axis = max(range(3), key=lambda i: abs(face.normal[i]))
        a, b = [(1, 2), (0, 2), (0, 1)][axis]
        # Give end caps planar UVs independently of the sidewall unwrap.
        mapped_side = uv is not None and len({uv[j][1] for j in face.vertices}) > 1
        for loop in face.loop_indices:
            vi = data.loops[loop].vertex_index
            if mapped_side:
                u, v = uv[vi]
                if u == 0 and any(uv[j][0] > .75 for j in face.vertices):
                    u = 1
                layer.data[loop].uv = (u, v)
            else:
                layer.data[loop].uv = ((points[vi][a] - mins[a]) / max(ext[a], .001),
                                       (points[vi][b] - mins[b]) / max(ext[b], .001))
    return adopt(out, name, mat)


def primitive(kind, name, loc, mat, detail=0):
    key = (kind, detail)
    if key not in PRIMITIVES:
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=detail, ring_count=detail // 2)
        else:
            bpy.ops.mesh.primitive_cube_add(size=1)
        temp = bpy.context.object
        PRIMITIVES[key] = temp.data.copy()
        bpy.data.objects.remove(temp, do_unlink=True)
    obj = bpy.data.objects.new(name, PRIMITIVES[key].copy())
    obj.location = loc
    COLLECTION.objects.link(obj)
    return adopt(obj, name, mat)


def ball(name, loc, size, mat, rot=(0, 0, 0), detail=24):
    obj = primitive("sphere", name, loc, mat, detail)
    for v in obj.data.vertices:
        for axis in range(3):
            v.co[axis] *= size[axis]
    obj.rotation_euler = rot
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def box(name, loc, size, mat, bevel=.12, angle=0):
    obj = primitive("box", name, loc, mat)
    for v in obj.data.vertices:
        for axis in range(3):
            v.co[axis] *= size[axis]
    obj.rotation_euler.z = angle
    mod = obj.modifiers.new("Rounded molding", "BEVEL")
    mod.width, mod.segments = bevel, 4
    mod = obj.modifiers.new("Face-weighted normals", "WEIGHTED_NORMAL")
    mod.keep_sharp = True
    return obj


def lathe(name, center, profiles, mat, elliptic=1, wave=0, n=56):
    x, y, z = center
    pts, uv = [], []
    for j, (radius, height) in enumerate(profiles):
        for i in range(n):
            a = TAU * i / n
            r = radius * (1 + wave * (math.cos(3 * a + .6) + .4 * math.sin(5 * a)))
            pts.append((x + r * math.cos(a), y + r * elliptic * math.sin(a),
                        z + height + wave * radius * math.sin(2 * a)))
            uv.append((i / n, j / (len(profiles)-1)))
    faces = [(j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i)
             for j in range(len(profiles)-1) for i in range(n)]
    faces.extend([tuple(range(n-1, -1, -1)), tuple(range(len(pts)-n, len(pts)))])
    return mesh(name, pts, faces, mat, uv, origin=center)


def spline(points, steps=8):
    points = [Vector(p) for p in points]
    result = []
    for i in range(len(points)-1):
        a, b = points[i:i+2]
        da = (b - points[max(0, i-1)]) / 6
        db = (points[min(len(points)-1, i+2)] - a) / 6
        result.extend(interpolate_bezier(a, a+da, b-db, b, steps)[:-1])
    result.append(points[-1])
    return result


def tube(name, points, radius, mat, res=10, reference=(0, 0, 1)):
    points = list(map(Vector, points))
    verts, uv, faces = [], [], []
    u = None
    for j, p in enumerate(points):
        direction = (points[min(j+1, len(points)-1)] - points[max(0, j-1)]).normalized()
        if u is None:
            up = Vector(reference)
            if abs(direction.dot(up)) > .96:
                up = Vector((1, 0, 0))
            u = direction.cross(up).normalized()
        else:
            u = (u - direction*u.dot(direction)).normalized()
        v = direction.cross(u).normalized()
        r = radius[j] if isinstance(radius, list) else radius
        for i in range(res):
            a = TAU * i / res
            verts.append(p + r * (math.cos(a) * u + math.sin(a) * v))
            uv.append((i / res, j / (len(points)-1)))
        if j:
            faces += [((j-1)*res+i, (j-1)*res+(i+1)%res, j*res+(i+1)%res, j*res+i)
                      for i in range(res)]
    faces += [tuple(range(res-1, -1, -1)), tuple(range(len(verts)-res, len(verts)))]
    return mesh(name, verts, faces, mat, uv, origin=points[0])


def bar(name, a, b, width, depth, mat):
    a, b = Vector(a), Vector(b)
    obj = box(name, (a+b)/2, (width, depth, (b-a).length), mat, min(width, depth)*.35)
    obj.rotation_euler = (b-a).to_track_quat("Z", "Y").to_euler()
    return obj


def pebble(name, outline, base, top, mat, inset=.10):
    x, y = (sum(p[i] for p in outline) / len(outline) for i in range(2))
    n = len(outline)
    pts = [(x+(a-x)*s, y+(b-y)*s, z) for s, z in
           ((.89, base), (1, base+.036), (1, top-.039), (1-inset, top))
           for a, b in outline]
    faces = [tuple(range(n-1, -1, -1)), tuple(range(3*n, 4*n))]
    faces += [(j*n+i, j*n+(i+1)%n, (j+1)*n+(i+1)%n, (j+1)*n+i)
              for j in range(3) for i in range(n)]
    obj = mesh(name, pts, faces, mat, smooth=False, origin=(x, y, base))
    bevel = obj.modifiers.new("Tumbled edges", "BEVEL")
    bevel.width, bevel.segments, bevel.angle_limit = .032, 3, .18
    obj.modifiers.new("Stone normals", "WEIGHTED_NORMAL")
    return obj


def arch_band(name, center, inner, outer, depth, mat, lo=0, hi=PI):
    x, y, z = center
    points = []
    count = max(12, round(64*(hi-lo)/PI))
    for i in range(count+1):
        a = lo + (hi-lo)*i/count
        points += [(x+math.cos(a)*r, y+d, z+math.sin(a)*r)
                   for r, d in ((inner,-depth/2), (outer,-depth/2),
                                (outer,depth/2), (inner,depth/2))]
    faces = [(i*4+j, (i+1)*4+j, (i+1)*4+(j+1)%4, i*4+(j+1)%4)
             for i in range(count) for j in range(4)]
    faces += [(0, 1, 2, 3), tuple(count*4+i for i in (3, 2, 1, 0))]
    # The extrusion winds in the XZ plane viewed from -Y.
    faces = [tuple(reversed(f)) for f in faces]
    obj = mesh(name, points, faces, mat, smooth=False, origin=center)
    bevel = obj.modifiers.new("Soft arch edge", "BEVEL")
    bevel.width, bevel.segments = min((outer-inner)*.32, depth*.29), 5
    obj.modifiers.new("Arch normals", "WEIGHTED_NORMAL")
    return obj


def leaf(name, start, end, width, mat, lift=.11, normal=(0, 0, 1)):
    a, b, normal = Vector(start), Vector(end), Vector(normal)
    side = (b-a).cross(normal).normalized()
    mid = (a+b)/2 + normal*lift
    obj = ball(name, mid, (width, width*.38, (b-a).length*.60), mat, detail=20)
    # Local X spans the blade and Z follows the stem.
    axis = (b-a).normalized()
    across = side
    up = axis.cross(across).normalized()
    from mathutils import Matrix
    obj.rotation_euler = Matrix((across, up, axis)).transposed().to_euler()
    for v in obj.data.vertices:
        t = v.co.z / ((b-a).length*.60)
        v.co.x *= 1 - .32*t
        v.co.y += .12 * (b-a).length * t*t
    return obj


def wall_flower(name, x, y, z, size, mat, yellow, face=(0, -1, 0)):
    face = Vector(face)
    center = Vector((x, y, z))
    hor = Vector((0, 0, 1)).cross(face)
    for i in range(5):
        a = TAU*i/5 + .2
        radial = hor*math.cos(a) + Vector((0, 0, math.sin(a)))
        p = center + radial*size*.55
        petal = ball(name + "_Petal", p, (size*.32, size*.21, size*.47), mat, detail=18)
        petal.rotation_euler = radial.to_track_quat("Z", "Y").to_euler()
    ball(name + "_Center", center + face*size*.17, (size*.31,)*3, yellow, detail=18)


def text_char(ch, loc, size, angle, mat, font):
    if ch == " ":
        return
    data = bpy.data.curves.new("Letter", "FONT")
    data.body, data.font, data.align_x = ch, font, "CENTER"
    data.size, data.extrude, data.bevel_depth, data.bevel_resolution = size, .014, .005, 3
    obj = bpy.data.objects.new("Gate lettering " + ch, data)
    COLLECTION.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = (PI/2, -angle, 0)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    obj.data.materials.append(mat)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project()
    bpy.ops.object.mode_set(mode="OBJECT")


def star(name, center, radius, mat, angle=0):
    x, y, z = center
    outline = [(x+math.cos(PI/2+i*PI/5+angle)*radius*(1 if i%2==0 else .53),
                z+math.sin(PI/2+i*PI/5+angle)*radius*(1 if i%2==0 else .53))
               for i in range(10)]
    pts = [(a, y+d, b) for d in (-.095, .095) for a, b in outline]
    faces = [tuple(range(10)), tuple(range(19, 9, -1))]
    faces.extend([(i, i+10, 10+(i+1)%10, (i+1)%10) for i in range(10)])
    obj = mesh(name, pts, faces, mat, smooth=False, origin=center)
    mod = obj.modifiers.new("Soft molded star", "BEVEL")
    mod.width, mod.segments = radius*.20, 5
    obj.modifiers.new("Star normals", "WEIGHTED_NORMAL")
    return obj


def lamp(name, x, y, z, face, m):
    face = Vector(face)
    p = Vector((x, y, z))
    f = p + face*.23
    bar(name+"_Sconce", p+Vector((0,0,.3)), f+Vector((0,0,.35)), .12, .13, m["bronze"])
    lathe(name+"_Canopy", f, [(.005,.23),(.18,.23),(.22,.28),(.16,.40),(.04,.44)], m["bronze"])
    lathe(name+"_Glass", f, [(.06,-.22),(.12,-.19),(.165,-.10),(.175,.17),(.14,.26)], m["lamp"])
    lathe(name+"_Cap", f, [(.07,-.24),(.10,-.23),(.11,-.19),(.08,-.17)], m["bronze"])
    for i in range(4):
        ang = i*PI/2+PI/4
        u = Vector((math.cos(ang), math.sin(ang), 0))
        tube(name+"_Rib", [f+u*r+Vector((0,0,h)) for r,h in
                          ((.097,-.19),(.172,-.095),(.18,.13),(.147,.25))],
             .018, m["bronze"], 8)


def palettes():
    grit = normal_image("Fine cast plaster and stone", 1, .25)
    grain = normal_image("Fine timber grain", 4, .27)
    return {
        "grass": material("Meadow | Soft moss", "79A643", .83, 0, texture=grit),
        "backgrass": material("Beyond the gate | Sage", "86AD57", .85, 0),
        "plaster": material("Walls | Peach white lime plaster", "F7C9AD", .69, .04, texture=grit),
        "plaster_alt": material("Walls | Peach ivory lime plaster", "F6D5B5", .67, .04, texture=grit),
        "coping": material("Walls | Terracotta coping", "D98B72", .62, .07, texture=grit),
        "foundation": material("Walls | Rose footing", "EBA98C", .65),
        "cream": material("Warm vanilla plaster", "FFDDB0", .48, .10, texture=grit),
        "butter": material("Buttercream edge", "FFE8AA", .43),
        "rose": material("Ceramic strawberry", "EF4C80", .32, .3),
        "rose_dark": material("Ceramic strawberry underside", "D23D62", .41, .2),
        "pink": material("Candy pink", "F481A7", .37, .26),
        "spot": material("Ceramic ivory spots", "FFE6DC", .40, .24),
        "lilac": material("Sugar lilac", "BCA6F3", .36, .24),
        "violet": material("Toy violet", "9353C4", .34, .26),
        "gold": material("Marigold enamel", "FFB82D", .34, .29),
        "gold2": material("Lemon enamel", "FFD35D", .31, .27),
        "blue": material("Pool blue enamel", "299CE4", .32, .22),
        "orange": material("Burnished orange trim", "E88230", .40, .22),
        "wood": material("Honey timber", "D98838", .52, .12, texture=grain),
        "wood_dark": material("Timber seams", "98512D", .62, .03),
        "bronze": material("Lantern aged gold", "AB6943", .43, .12),
        "lamp": material("Honey glass | Lit", "FFE08D", .25, .18, 2.6),
        "heart": material("Amber heart | Lit", "FFEAA2", .27, .19, 1.85),
        "ink": material("Licorice brown", "6C3334", .49),
        "text": [material("Gate lettering " + str(i), c, .45)
                 for i,c in enumerate(("8F2458", "622357", "B34224", "205492", "286142"))],
        "stone": [material("Path | Blush stone " + str(i), c, .69, .04, texture=grit)
                  for i,c in enumerate(("E9AF92","EFC6A5","CC9CA7","DCA898","E2B8AD","F4CEA9"))],
        "joint": material("Path | Recessed joint", "A67560", .86, 0, texture=grit),
        "curb": [material("Path | Fired edge " + str(i), c, .68, .04, texture=grit)
                 for i,c in enumerate(("C78367","DE9B7C","E8AB88"))],
        "leaves": [material("Ivy | Leaf " + str(i), c, .49, .15)
                   for i,c in enumerate(("83AE24","AFC63F","538C2C","6EA02C","396F32"))],
        "rock": [material("Garden | River rock " + str(i), c, .79, .03, texture=grit)
                 for i,c in enumerate(("A5999B","B1A29C","C2ACB0","899090"))],
    }


def paving(name, y0, y1, width, center_at, m, rows, columns, xyswap=False):
    def apply(u, v):
        half = width(v)
        x, y = center_at(v) + u*half, v
        return (y, -x) if xyswap else (x, y)

    subgrade=[]
    for i in range(rows*3+1):
        v=y0+(y1-y0)*i/(rows*3)
        subgrade.extend([(*apply(u,v),.011) for u in (-1.12,1.12)])
    mesh(name+"_Mortar",subgrade,[(i,i+1,i+3,i+2) for i in range(0,len(subgrade)-2,2)],
         m["joint"],smooth=False)
    dy = (y1-y0)/rows
    seeds = [(-1+(c+.5+RNG.uniform(-.25,.25))*2/columns,
              y0+(r+.5+RNG.uniform(-.30,.30))*dy, r, c)
             for r in range(rows) for c in range(columns)]
    sx = width((y0+y1)/2)
    for u, v, row, col in seeds:
        ring = [(-1,y0), (1,y0), (1,y1), (-1,y1)]
        for a, b, rr, cc in seeds:
            if (row, col) == (rr, cc) or abs(rr-row)>2 or abs(cc-col)>2:
                continue
            mid_u, mid_v = (u+a)/2, (v+b)/2
            dx, dy0 = (a-u)*sx*sx, b-v
            clipped = []
            for p, q in zip(ring, ring[1:]+ring[:1]):
                dp = (p[0]-mid_u)*dx+(p[1]-mid_v)*dy0
                dq = (q[0]-mid_u)*dx+(q[1]-mid_v)*dy0
                if dp <= 0:
                    clipped.append(p)
                if (dp < 0 < dq) or (dq < 0 < dp):
                    t = dp/(dp-dq)
                    clipped.append(tuple(p[i] + (q[i]-p[i])*t for i in range(2)))
            ring = clipped
        cu, cv = (sum(p[i] for p in ring)/len(ring) for i in (0,1))
        outline = [apply(cu+(a-cu)*.932, cv+(b-cv)*.932) for a,b in ring]
        pebble(f"{name}_Paver_{row:02}_{col:02}", outline, -.084,
               RNG.uniform(.041,.064), RNG.choice(m["stone"]))
    for side in (-1,1):
        count = rows*2
        for i in range(count):
            a,b = y0+(i+.045)*(y1-y0)/count, y0+(i+.955)*(y1-y0)/count
            inner, outer = 1.015, 1.20
            poly = [apply(side*inner,a), apply(side*outer,a),
                    apply(side*outer,b), apply(side*inner,b)]
            if side < 0:
                poly.reverse()
            pebble(f"{name}_Curb",poly,-.07,.11,RNG.choice(m["curb"]),.11)


def path_center(y):
    return .71*math.sin(.43*y+.1) - .14*math.sin(y*.82)


def walls(m):
    def build(name, a, b, face, panels):
        a,b,face = Vector(a),Vector(b),Vector(face)
        axis = (b-a).normalized()
        length = (b-a).length
        phi = math.atan2(axis.y,axis.x)
        for i in range(panels):
            p = a+(b-a)*(i+.5)/panels
            box(name+f"_PaintPanel_{i+1:02}", p+Vector((0,0,1.73)),
                (length/panels+.04,.35,3.46),m["plaster" if i%2 else "plaster_alt"],.085,phi)
            box(name+"_Footing",p+Vector((0,0,.24)),
                (length/panels+.05,.49,.35),m["foundation"],.08,phi)
            for j in range(3):
                u = p+axis*(j-1)*length/panels/3
                box(name+"_Coping",u+Vector((0,0,3.50)),
                    (length/panels/3-.020,.56,.27),m["coping"],.105,phi)
            if i in (0,panels-1) or (panels >= 5 and i == 2):
                q = p+face*.24
                lamp(name+"_Lantern",*q.xy,2.91,face,m)
        for j in range(panels+1):
            p = a+(b-a)*j/panels
            box(name+"_Pilaster",p+Vector((0,0,1.72)),(.38,.53,3.52),m["plaster"],.12,phi)
        vine_points = [a+(b-a)*i/25+face*.28+Vector((0,0,3.49-.105*math.sin(i*.77)))
                       for i in range(26)]
        tube(name+"_IvyRunners", spline(vine_points, 3), .044, m["leaves"][4], 8)
        for i in range(round(length/.27)):
            f = (i+.35)/round(length/.27)
            p = a+(b-a)*f+face*.30+Vector((0,0,3.53))
            q = p+axis*RNG.uniform(-.38,.38)+face*RNG.uniform(.04,.28)+Vector(
                (0,0,RNG.uniform(-.58,.12)))
            leaf(name+"_IvyLeaf",p,q,RNG.uniform(.12,.22),RNG.choice(m["leaves"]),.04,face)
        for f in (.04,.30,.62,.94):
            p=a+(b-a)*f+face*.61+Vector((0,0,3.46))
            wall_flower(name+"_IvyBlossom",*p,.32,m["pink"],m["gold2"],face)

    build("Wall_L", (-7.5,-7.5,0),(-6.9,6.4,0),(1,0,0),5)
    build("Wall_R", (7.5,-7.5,0),(6.9,6.4,0),(-1,0,0),5)
    build("Wall_Back_L",(-6.9,6.4,0),(-1.92,6.4,0),(0,-1,0),3)
    build("Wall_Back_R",(1.92,6.4,0),(6.9,6.4,0),(0,-1,0),3)


def gate(m):
    y = 6.28
    spring = 3.44
    for s in (-1,1):
        x = s*2.14
        box("Gate_Plinth", (x,y,.245),(1.05,1.02,.49),m["violet"],.17)
        box("Gate_Foot", (x,y,.56),(.98,.91,.29),m["lilac"],.12)
        lathe("Gate_Column", (x,y,0),[(.39,.49),(.45,.60),(.455,.88),(.41,1.10),(.398,2.83),
                                    (.42,3.17),(.48,3.34)], m["lilac"], .96)
        box("Gate_Capital", (x,y,3.41),(1.01,1.03,.59),m["gold2"],.23)
        pts = [(x+.16*math.sin(j*.70+s), y-.44, .65+j*.184) for j in range(14)]
        tube("Gate_IvyVine",spline(pts),.037,m["leaves"][3],8)
        for j,p in enumerate(pts):
            q = (p[0]+(-1)**j*RNG.uniform(.23,.45),p[1]-.17,p[2]+RNG.uniform(.13,.32))
            leaf("Gate_IvyLeaf",p,q,.17,RNG.choice(m["leaves"]),.045,(0,-1,0))
        for j, z in enumerate((1.15,2.08,2.86)):
            wall_flower("Gate_IvyBlossom",x+.24*(-1)**j,y-.69,z,.23,
                        m["pink" if j != 2 else "gold2"],m["gold"])
    arch_band("Gate_PeachArch", (0,y,spring),1.70,2.66,.66,m["cream"])
    arch_band("Gate_PinkReveal", (0,y-.10,spring),1.68,1.92,.69,m["rose"])
    arch_band("Gate_CoralBead", (0,y-.454,spring),1.70,1.77,.14,m["pink"])
    for s in (-1,1):
        lo,hi = (.04,.32) if s>0 else (PI-.32,PI-.04)
        arch_band("Gate_VioletShoulder", (0,y-.15,spring),1.91,2.66,.50,m["violet"],lo,hi)
        star("Gate_SideStar",(s*1.68,y-.425,4.73),.31,m["gold"],s*.22)
    ivypoints = [(2.68*math.cos(a),y-.05,spring+2.68*math.sin(a)) for a in
                 (.20+i*(PI-.40)/30 for i in range(31))]
    tube("Gate_ArchIvy",ivypoints,.058,m["leaves"][4])
    for i,p in enumerate(ivypoints):
        a=.20+i*(PI-.40)/30
        q=(p[0]+.24*math.sin(a)+.12*math.cos(a),p[1]-.30,
           p[2]-.24*math.cos(a)+RNG.uniform(-.12,.13))
        leaf("Gate_ArchLeaf",p,q,.16,RNG.choice(m["leaves"]),.058,(0,-1,0))
    crown=(0,y-.32,6.29)
    star("Gate_SmilingCrown",crown,.50,m["gold2"])
    for x in (-.106,.106):
        ball("Gate_CrownEye",(x,y-.439,6.32),(.038,.024,.055),m["ink"],detail=16)
        ball("Gate_CrownCheek",(x*1.70,y-.43,6.24),(.047,.018,.026),m["pink"],detail=16)
    tube("Gate_CrownSmile",spline([(-.057,y-.447,6.235),(0,y-.462,6.195),
                                  (.057,y-.447,6.235)]),.018,m["ink"],8)
    font=bpy.data.fonts.load("C:/Windows/Fonts/comicbd.ttf")
    for row,r,size,span in (("Hayal Dünyası",2.40,.421,1.13),("Boyama Parkı",2.10,.406,1.22)):
        for i,ch in enumerate(row):
            a=PI/2+span*(.5-i/(len(row)-1))
            text_char(ch,(math.cos(a)*r,y-.390,spring+math.sin(a)*r-.116),
                      size,a-PI/2,m["text"][(i//3)%5],font)
    bpy.data.fonts.remove(font)


def mushroom(name, x, y, scale, m, house=False, variant="rose"):
    def at(a,b,c):
        return x+a*scale,y+b*scale,c*scale

    def prof(values):
        return [(a*scale,b*scale) for a,b in values]

    capshape = [(1.56,2.24),(1.72,2.32),(1.76,2.44),(1.68,2.58),(1.47,2.80),
                (1.24,3.08),(.91,3.31),(.58,3.43),(.28,3.48),(.018,3.49)]
    body = [(1.12,.05),(1.30,.16),(1.39,.35),(1.39,.51),(1.28,.71),(1.22,1.04),
            (1.20,1.55),(1.19,1.93),(1.16,2.16),(1.06,2.34),(.55,2.38)]
    if not house:
        body=[(r*(.48 if z>.6 else .57),z) for r,z in body]
    lathe(name+"_Stem", at(0,0,0),prof(body),m["cream"],.88,.034)
    lathe(name+"_Gills",at(0,0,0),prof([(.51,2.22),(1.32,2.22),(1.58,2.24),
                                       (1.72,2.32),(1.69,2.38)]),m["rose_dark"],.90,.031)
    cap=lathe(name+"_Cap",at(0,0,0),prof(capshape),m[variant],.90,.031,72)
    cap["authoring_role"]="optional_paint_target"
    if house or scale > .32:
        lathe(name+"_MoldedFoot",at(0,0,0),prof([(1.16,.05),(1.31,.10),(1.40,.19),
                                              (1.38,.29),(1.31,.38)] if house else
                                              [(.46,.05),(.66,.12),(.71,.25),(.67,.40)]),
              m["butter"],.88,.024)
    spots=[(-1.10,-.68,2.83,.25),(-.73,-.92,2.97,.33),(.55,-1.16,2.83,.26),
           (1.09,-.62,2.94,.19),(-.40,-.34,3.43,.21),(.70,.48,3.32,.22),
           (-1.04,.52,3.10,.22),(1.32,.25,2.98,.14),(.03,.96,3.20,.24)]
    for a,b,_,r in spots:
        angle=math.atan2(b/.90,a)
        w=1+.031*(math.cos(3*angle+.6)+.4*math.sin(5*angle))
        rr=math.hypot(a,b/.90)/w
        for (u,z),(v,h) in zip(capshape,capshape[1:]):
            if u>=rr>=v and z>=2.44:
                top=z+(h-z)*(u-rr)/(u-v)
                break
        else:
            top=2.52
        normal=Vector((a*.82,b*.93,1)).normalized()
        obj=ball(name+"_IvorySpot",at(a,b,top+.015), (r*scale,r*.78*scale,.053*scale),
                 m["spot"])
        obj.rotation_euler=normal.to_track_quat("Z","Y").to_euler()

    if not house:
        return
    box(name+"_Doorstep",at(0,-1.15,.15),(1.42*scale,.66*scale,.26*scale),m["butter"],.12*scale)
    box(name+"_DoorstepUpper",at(0,-1.15,.29),(1.25*scale,.48*scale,.18*scale),
        m["cream"],.075*scale)
    arch_band(name+"_DoorMolding",at(0,-1.035,1.23),.54*scale,.70*scale,.24*scale,m["spot"])
    for s in (-1,1):
        box(name+"_DoorJamb",at(s*.626,-1.035,.77),(.16*scale,.24*scale,1.07*scale),
            m["spot"],.063*scale)
    for i in range(9):
        a=-.54+(i+.5)*1.08/9
        h=.95+math.sqrt(max(.0,.54**2-a**2))
        box(name+"_DoorTimber",at(a,-1.095,.27+h/2),(.123*scale,.15*scale,h*scale),
            m["wood"],.019*scale)
    ball(name+"_Doorknob", at(.33,-1.20,.91),(.068*scale,)*3,m["gold2"])
    # Convex rounded heart cutout, modeled as an enamel insert.
    ring=[]
    for i in range(64):
        t=TAU*i/64
        a=16*math.sin(t)**3/16
        z=(13*math.cos(t)-5*math.cos(2*t)-2*math.cos(3*t)-math.cos(4*t))/16
        ring.append((a*.19,z*.19))
    verts=[at(a,-1.183+d,1.33+z) for d in (-.024,.018) for a,z in ring]
    n=len(ring)
    faces=[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]
    faces += [(i,(i+1)%n,n+(i+1)%n,n+i) for i in range(n)]
    heart=mesh(name+"_Heart",verts,faces,m["heart"],smooth=False,origin=at(0,-1.18,1.33))
    mod=heart.modifiers.new("Rounded heart rim","BEVEL")
    mod.width,mod.segments=.025*scale,4
    for s in (-1,1):
        a=(x+s*.91*scale,y-.77*scale,1.36*scale)
        for suffix,size,mat,offset in (("WindowFrame",(.351,.142,.40),m["wood"],0),
                                       ("WindowGlass",(.274,.123,.319),m["lamp"],-.065)):
            ball(name+"_"+suffix,(a[0],a[1]+offset,a[2]),
                 tuple(v*scale for v in size),mat,rot=(0,0,s*.39))
        box(name+"_WindowMullion",(a[0],a[1]-.172*scale,a[2]),(.673*scale,.055*scale,.067*scale),
            m["gold"],.029*scale,s*.39)
        box(name+"_WindowTransom",(a[0],a[1]-.184*scale,a[2]),(.066*scale,.060*scale,.65*scale),
            m["gold"],.029*scale)
    box(name+"_Chimney",at(.75,.21,3.35),(.44*scale,.46*scale,1.12*scale),
        m["cream"],.085*scale,-.12)
    box(name+"_ChimneyCap",at(.75,.21,3.93),(.57*scale,.59*scale,.28*scale),
        m["coping"],.095*scale,-.12)


def slide(m):
    x, y = -3.34, 2.33
    for xx in (-.66,.66):
        for yy in (-.51,.55):
            box("Slide_TowerPost",(x+xx,y+yy,1.34),(.23,.24,2.69),m["wood"],.10)
            ball("Slide_PostFinial",(x+xx,y+yy,2.72),(.151,.151,.18),m["gold2"])
    box("Slide_Platform",(x,y,1.82),(1.54,1.42,.25),m["wood"],.105)
    for j in range(6):
        box("Slide_PlatformSlats",(x-.57+j*.228,y,1.95),(.216,1.26,.10),m["gold2"],.037)
    for s in (-1,1):
        for z in (2.12,2.49):
            bar("Slide_TowerGuard",(x+s*.68,y-.58,z),(x+s*.68,y+.58,z),.13,.16,m["violet"])
    lathe("Slide_MushroomCanopy",(x,y,0),[(.18,2.68),(1.04,2.68),(1.21,2.76),(1.26,2.87),
          (1.17,3.01),(.92,3.20),(.63,3.34),(.35,3.42),(.018,3.44)],m["rose"],.81,.049)
    for dx,dy,z,r in [(-.68,-.38,3.23,.18),(.25,-.58,3.22,.22),(.57,.38,3.24,.15),
                       (-.28,.35,3.39,.16),(.76,-.35,3.18,.14),(-.86,-.19,3.20,.13)]:
        normal=Vector((dx*.75,dy*1.1,1)).normalized()
        dot=ball("Slide_CanopySpot",(x+dx,y+dy,z),(r,r*.68,.052),m["spot"])
        dot.rotation_euler=normal.to_track_quat("Z","Y").to_euler()
    for yy in (y+.03,y+.53):
        bar("Slide_LadderStringer",(x-1.77,yy,.12),(x-.69,yy,1.92),.19,.20,m["violet"])
    for i in range(7):
        t=(i+.5)/7
        box("Slide_LadderTread",(x-1.77+1.08*t,y+.28,.13+1.79*t),
            (.26,.62,.14),m["pink"],.055)
    center=spline([(x,y-.36,1.97),(x+.14,y-.92,1.90),(x+.62,y-1.47,1.21),
                   (x+.97,y-2.06,.52),(x+1.17,y-2.65,.28),(x+1.29,y-3.18,.27)], 10)
    points=[]
    for p in center:
        for a,z in ((-.52,-.16),(.52,-.16),(.57,-.02),(.47,.14),(.40,.15),
                    (.33,.065),(.26,.018),(0,0),(-.26,.018),(-.33,.065),
                    (-.40,.15),(-.47,.14),(-.57,-.02)):
            points.append((p.x+a,p.y,p.z+z))
    n=13
    faces=[(i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j)
           for i in range(len(center)-1) for j in range(n)]
    faces.extend([tuple(reversed(range(n))),tuple(range(len(points)-n,len(points)))])
    out=mesh("Slide_Chute",points,faces,m["gold2"],origin=(x+1.29,y-3.18,0))
    out["authoring_role"]="optional_paint_target"
    for s in (-1,1):
        side=[(p.x+s*.48,p.y,p.z+.092) for p in center]
        tube("Slide_SafetyRail",side,.112,m["gold"],14)
        ball("Slide_RailEnd",side[-1],(.114,)*3,m["orange"])
        box("Slide_LandingFoot",(center[-1].x+s*.42,center[-1].y+.33,.14),
            (.27,.65,.28),m["violet"],.12)


def swing(m):
    x,y=-3.91,-1.45
    for s in (-1,1):
        top=(x+s*.97,y,2.15)
        for d in (-1,1):
            foot=(x+s*1.19,y+d*.62,.095)
            bar("Swing_AFrame",foot,top,.24,.24,m["wood"])
            box("Swing_RubberFoot",foot,(.30,.31,.18),m["orange"],.075)
        bar("Swing_Brace",(x+s*1.12,y-.49,.55),(x+s*1.12,y+.49,.55),.13,.14,m["wood"])
        ball("Swing_Hinge",top,(.205,.225,.235),m["violet"])
        ball("Swing_EndPlug",(x+s*1.13,y,2.15),(.092,.17,.17),m["gold2"])
    tube("Swing_TopBeam",[(x-1.02,y,2.15),(x+1.02,y,2.15)],.146,m["gold2"],24)
    root=(x,y-.24,.59)
    box("Swing_Seat",root,(.93,.46,.17),m["blue"],.082)
    for s in (-1,1):
        ball("Swing_Grip",(x+s*.43,y-.24,.64),(.085,.25,.087),m["blue"])
        collar=(x+s*.34,y,2.15)
        ball("Swing_Hanger",collar,(.086,.167,.163),m["bronze"])
        a=Vector((x+s*.35,y,2.02))
        b=Vector((x+s*.39,y-.24,.73))
        chain=spline([a,a.lerp(b,.5)+Vector((0,.040,0)),b])
        tube("Swing_Cord",chain,.036,m["butter"],10)
        for j in range(16):
            p=a.lerp(b,(j+.5)/16)
            ball("Swing_CordWrap",p,(.046,.041,.032),m["pink" if j%2 else "spot"],
                 detail=12)
        tube("Swing_SeatBridle",[(x+s*.39,y-.42,.63),b,(x+s*.39,y-.065,.63)],
             .027,m["bronze"],10)


def seesaw(m):
    x,y=-3.03,-2.67
    axis=Vector((.94,.342,0))
    base=Vector((x,y,.07))
    box("Seesaw_Footing",base,(1.05,.83,.14),m["orange"],.065)
    for s in (-1,1):
        box("Seesaw_Pedestal",base+Vector((s*.22,0,.29)),(.38,.68,.60),m["gold"],.18)
        ball("Seesaw_Axle",base+Vector((0,s*.34,.45)),(.145,.09,.145),m["gold2"])
    pivot=base+Vector((0,0,.53))
    board=box("Seesaw_Beam",pivot,(2.98,.44,.185),m["pink"],.092,
              math.atan2(axis.y,axis.x))
    board.rotation_euler.y=-.105
    for s in (-1,1):
        p=pivot+axis*(s*1.16)+Vector((0,0,s*.12))
        box("Seesaw_CushionBase",p+Vector((0,0,.07)),(.54,.56,.15),m["violet"],.070,.35)
        ball("Seesaw_Cushion",p+Vector((0,0,.16)),(.285,.28,.17),m["lilac"],(0,0,.35))
        seat=pivot+axis*(s*.68)+Vector((0,0,s*.071+.07))
        pts=[seat+axis*(.115*math.cos(a))+Vector((0,0,.13+.15*math.sin(a)))
             for a in (i*PI/16 for i in range(17))]
        tube("Seesaw_CandyHandle",pts,.065,m["rose"],14)
        for q in (pts[0],pts[-1]):
            ball("Seesaw_HandleMount",q,(.077,)*3,m["rose"],detail=16)


def garden(m):
    def cluster(x,y,scale):
        for k in range(RNG.randint(4,6)):
            a=TAU*k/6+RNG.uniform(-.22,.22)
            length=RNG.uniform(.31,.73)*scale
            leaf("Garden_BasalLeaf",(x,y,.035),(x+math.cos(a)*length,y+math.sin(a)*length,
                 .30*scale+RNG.uniform(.08,.25)),RNG.uniform(.105,.15)*scale,
                 RNG.choice(m["leaves"]),.035)
    # Planted edging frames open beds while preserving continuous live-bloom areas.
    for s in (-1,1):
        for j in range(18):
            y=-8.3+j*.87+RNG.uniform(-.19,.19)
            x=s*RNG.uniform(6.01,6.55)
            cluster(x,y,RNG.uniform(.82,1.4))
        for j in range(8):
            y=-7.8+j*.90+RNG.uniform(-.15,.15)
            x=path_center(y)+s*RNG.uniform(1.56,1.90)
            cluster(x,y,RNG.uniform(.63,1.0))
    for x,y,z in [(-4,-5.5,1.25),(3,-5.6,1.5),(4.44,-3.41,1.2),(-6.2,-4.02,1.25),
                  (-1.9,4.9,1.05),(6.25,2.18,1.1),(4.5,5.55,1.12),(-5.7,4.72,1.2)]:
        cluster(x,y,z)
        cluster(x+.38,y-.31,z*.70)
        for j in range(3):
            p=RNG.uniform(.13,.31)*z
            ball("Garden_SmoothPebble",(x+RNG.uniform(-.42,.42),y+RNG.uniform(-.50,.50),
                 .14*z),(p*1.53,p,p*.66),RNG.choice(m["rock"]),(.09,.13,RNG.random()))
    for index,(x,y,s) in enumerate([(5.54,.10,.43),(5.65,.83,.34),(-1.72,4.3,.42),(-1.40,8.75,.36),
                  (2.37,9.8,.36),(-2.22,7.7,.21),(1.20,8.10,.52)]):
        mushroom(f"Garden_Mushroom_{index:02}",x,y,s,m)
        cluster(x+.41,y-.17,s+.37)
    x,y=3.92,.38
    lathe("Garden_StumpBark",(x,y,0),[(.43,.02),(.46,.07),(.40,.17),(.33,.41),
                                     (.35,.48)],m["wood_dark"],.93,.11,44)
    lathe("Garden_StumpCut",(x,y,0),[(.29,.42),(.36,.43),(.37,.50),(.32,.55),
                                  (.02,.56)],m["wood"],.94,.07,44)
    for r in (.08,.17,.26):
        pts=[(x+math.cos(a)*r*(1+.06*math.sin(a*3)),y+math.sin(a)*r*.91,.559)
             for a in (j*TAU/40 for j in range(41))]
        tube("Garden_StumpGrowthRing",pts,.009,m["wood_dark"],6)


def backdrop(m):
    hill_mats=[material("Landscape | Hill "+str(i),c,.89,0) for i,c in
               enumerate(("739F80","6D9C8B","76A99E","77A5AB","92AF8C"))]
    for i,(x,y,rx,ry,h) in enumerate([(-19,32,16,9,7),(-8,38,16,9,8),(13,41,15,8,9),
                                     (25,31,15,10,8),(-27,51,24,11,13),(3,56,24,10,12),
                                     (28,57,25,12,15),(-16,22,11,8,4),(12,28,14,9,5)]):
        ball("Landscape_Hill",(x,y,-.6),(rx,ry,h),hill_mats[i%5],detail=40)
    tree=[material("Landscape | Canopy "+str(i),c,.57,.06) for i,c in
          enumerate(("67952B","8BAC38","51934D","367C58","9CBC4C"))]
    for i in range(66):
        x,y=RNG.uniform(-24,24),RNG.uniform(10,34)
        if abs(x)<4.8:
            continue
        s=RNG.uniform(.66,1.80)
        trunk=.22*s
        a=RNG.uniform(-.28,.28)
        tube(f"Landscape_Tree_{i:02}_Trunk",[(x,y,0),(x+a,y,1.24*s),(x+a*.3,y,2.17*s)],
             [trunk,trunk*.77,trunk*.31],m["wood_dark"],10)
        if i%3:
            for j in range(6):
                ang=j*TAU/6
                ball(f"Landscape_Tree_{i:02}_Canopy",(x+s*.48*math.cos(ang),y+s*.41*math.sin(ang),
                     s*(2.18+RNG.uniform(-.21,.37))),(s*.74,s*.69,s*.80),tree[(i+j//3)%5],
                     detail=16)
        else:
            for j in range(3):
                base=1.1+j*.67
                lathe(f"Landscape_Tree_{i:02}_Pine",(x,y,0),[(a*s,(z+base)*s) for a,z in
                      ((.35,.02),(.72,.09),(.71,.18),(.48,.48),(.25,.85),(.017,1.15))],
                      tree[(i+j//2)%5],n=20)
    for s in (-1,1):
        x=s*6.95
        y=-.40
        pts=spline([(x,y,-.01),(x+s*.12,y,1.55),(x,y,3.20),
                    (x-s*.39,y+.1,4.64),(x-s*1.03,y+.27,5.86)])
        r=[.48-.23*i/(len(pts)-1) for i in range(len(pts))]
        tube(f"FrameTree_{s}_Trunk",pts,r,m["wood"],22)
        for j in range(5):
            a=RNG.uniform(.28,2.65)
            u=Vector((x-s*(.35+j*.15),y,4.95+j*.27))
            v=u+Vector((-s*math.sin(a)*1.75,math.cos(a)*1.30,.86+RNG.random()))
            qq=spline([u,u.lerp(v,.56)+Vector((0,0,.12)),v],5)
            tube(f"FrameTree_{s}_Bough",qq,[.24-.155*i/(len(qq)-1) for i in range(len(qq))],
                 m["wood"],15)
            for k in range(8):
                angle=TAU*k/8
                p=v+Vector((math.cos(angle)*.78,math.sin(angle)*.61,RNG.uniform(-.41,.47)))
                ball(f"FrameTree_{s}_Canopy",p,(RNG.uniform(.54,.86),.65,RNG.uniform(.46,.74)),
                     tree[k%5],(0,.45*math.sin(angle),angle),detail=20)


def atmosphere():
    group("Preview | Lighting and sky", False)
    sky=material("Sky gradient control", "6FBFF6", 1, 0, .92)
    grad=sky.node_tree.nodes.new("ShaderNodeTexCoord")
    separate=sky.node_tree.nodes.new("ShaderNodeSeparateXYZ")
    sky.node_tree.links.new(grad.outputs["Generated"],separate.inputs[0])
    ramp=sky.node_tree.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position=.475
    ramp.color_ramp.elements[0].color=(*color("89CBF8"),1)
    ramp.color_ramp.elements[1].position=.625
    ramp.color_ramp.elements[1].color=(*color("358EE6"),1)
    sky.node_tree.links.new(separate.outputs["Z"],ramp.inputs[0])
    emit=sky.node_tree.nodes.new("ShaderNodeEmission")
    sky.node_tree.links.new(ramp.outputs[0],emit.inputs[0])
    sky.node_tree.links.new(emit.outputs[0],sky.node_tree.nodes.get("Material Output").inputs["Surface"])
    dome=ball("Sky dome",(0,0,0),(130,130,125),sky,detail=56)
    dome.visible_shadow=False
    dome.visible_diffuse=False
    dome.visible_glossy=False
    dome.visible_transmission=False
    # A translucent distant arc frames the crown in the hero camera.
    rainbow_colors=("EF95AA","F9B988","F5E39D","BFE29F","9BDBF4","BAB5EE")
    for i,hex_code in enumerate(rainbow_colors):
        mat=material(f"Sky | Arc band {i+1}",hex_code,.9,0)
        tree=mat.node_tree
        output=tree.nodes.get("Material Output")
        emission=tree.nodes.new("ShaderNodeEmission")
        emission.inputs[0].default_value=(*color(hex_code),1)
        transparent=tree.nodes.new("ShaderNodeBsdfTransparent")
        mix=tree.nodes.new("ShaderNodeMixShader")
        mix.inputs[0].default_value=.33
        tree.links.new(transparent.outputs[0],mix.inputs[1])
        tree.links.new(emission.outputs[0],mix.inputs[2])
        tree.links.new(mix.outputs[0],output.inputs[0])
        radius=10.8-i*.36
        points=[]
        for j in range(78):
            a=.03+PI*j/77
            for offset in (-.18,.18):
                r=radius+offset
                points.append((10+math.cos(a)*r,58,5.1+math.sin(a)*r))
        faces=[(j*2,(j+1)*2,(j+1)*2+1,j*2+1) for j in range(77)]
        band=mesh(f"Rainbow {i+1}",points,faces,mat,smooth=False)
        band.visible_shadow=False
        band.visible_diffuse=False
        band.visible_glossy=False
        band.visible_transmission=False
    cloud=material("Sky | Milk cloud","FFF4FA",.87,0,.21)
    for idx,(x,y,z,s) in enumerate([(-17,39,12,2.10),(17,44,11,1.82),(-8,46,11,.81),
                                 (5,56,10,.70),(25,52,14,1.3),(-27,45,10,.94)]):
        for j in range(5):
            puff=ball(f"Cloud {idx}",(x+(j-2)*s*.49,y+RNG.uniform(-.22,.22),
                                 z+(.91-abs(j-2)*.30)*s),
                 (s*.74,s*.57,(.9-abs(j-2)*.22)*s),cloud,detail=24)
            puff.visible_shadow=False
    world=bpy.data.worlds.new("Blue daylight")
    world.use_nodes=True
    world.node_tree.nodes.get("Background").inputs[0].default_value=(*color("B4D5FF"),1)
    world.node_tree.nodes.get("Background").inputs[1].default_value=.67
    bpy.context.scene.world=world
    def light(name,kind,position,target,energy,hex_code):
        data=bpy.data.lights.new(name,kind)
        obj=bpy.data.objects.new(name,data)
        COLLECTION.objects.link(obj)
        data.energy,data.color=energy,color(hex_code)
        obj.location=position
        obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()
        return data
    sun=light("Late morning sun","SUN",(-6,-8,13),(1,3,0),2.45,"FFF1D8")
    sun.angle=.095
    key=light("Soft warm fill","AREA",(-7,-5,10),(0,2,1),1120,"FFE9D0")
    key.shape,key.size="DISK",8.0
    fill=light("Sky fill","AREA",(8,0,9),(0,2,1),860,"D7E5FF")
    fill.shape,fill.size="DISK",9
    data=bpy.data.cameras.new("Park Hero")
    camera=bpy.data.objects.new("Park Hero",data)
    COLLECTION.objects.link(camera)
    camera.location=(.04,-9.78,3.05)
    camera.rotation_euler=(Vector((0,4.1,1.97))-camera.location).to_track_quat("-Z","Y").to_euler()
    data.lens=25
    data.clip_end=180
    bpy.context.scene.camera=camera


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    RNG.seed(7453)
    PRIMITIVES.clear()
    scene=bpy.context.scene
    scene.unit_settings.system="METRIC"
    m=palettes()
    group("01 | Ground and carved stone")
    ground=box("HD_Park_Floor",(0,-1.20,-.205),(15.45,16,.41),m["grass"],.16)
    ground["authoring_role"]="park_life.ground_object candidate"
    ground.data.materials[0]=m["grass"].copy()
    ground.data.materials[0].name="HD Paint | Meadow"
    moss_color_map(ground.data.materials[0])
    box("Landscape_Meadow",(0,26,-.30),(80,65,.40),m["backgrass"],.16)
    paving("Main_Path",-10.2,14.5,lambda y:1.29-.025*(y+7),path_center,m,31,3)
    paving("House_Path",1.12,4.47,lambda _: .52,lambda x:-1.81+.17*math.sin(x*1.3),
           m,5,2,True)

    group("02 | Blank paint walls and lanterns")
    walls(m)
    group("03 | Hayal Dünyası gate")
    gate(m)
    group("04 | Mushroom house")
    mushroom("HD_Playhouse",3.80,2.62,1.09,m,True)
    group("05 | Toy playground")
    slide(m)
    swing(m)
    seesaw(m)
    group("06 | Garden edges and little mushrooms")
    garden(m)
    group("07 | Valley and framing trees")
    backdrop(m)
    atmosphere()

    # Single-user paint materials and dedicated packed islands on candidate surfaces.
    for obj in list(bpy.data.objects):
        if obj.type != "MESH":
            continue
        paintable = any(s in obj.name for s in ("_PaintPanel_", "HD_Playhouse_Stem",
                                                "HD_Playhouse_Cap", "Slide_Chute",
                                                "Garden_Mushroom_02_Stem","Garden_Mushroom_02_Cap",
                                                "Slide_MushroomCanopy","Seesaw_Beam",
                                                "Gate_PeachArch", "Gate_Column")) or obj.name=="Swing_Seat"
        if paintable:
            mat=obj.data.materials[0].copy()
            mat.name="HD Paint | "+obj.name
            obj.data.materials[0]=mat
        if obj.name=="HD_Park_Floor" or paintable:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active=obj
            for mod in list(obj.modifiers):
                bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project(angle_limit=1.20, island_margin=.022,
                                     area_weight=.15, scale_to_bounds=True)
            bpy.ops.object.mode_set(mode="OBJECT")
    # X right, GLB Y up and front +Z. Rear gate at engine Z -4.27 m.
    # Scaling the entire stage keeps the preview camera and its fit consistent.
    fit=.68
    for obj in bpy.data.objects:
        obj.location*=fit
        if obj.type=="MESH":
            for vert in obj.data.vertices:
                vert.co*=fit
            for mod in obj.modifiers:
                if mod.type=="BEVEL":
                    mod.width*=fit
        if obj.type=="LIGHT":
            if obj.data.type!="SUN":
                obj.data.energy*=fit*fit
                obj.data.size*=fit
    scene["park_layout"]="GLB Y-up. Front +Z. Gate datum Z=-4.27 m. Floor top Y=0 m."
    scene["park_contents"]="Static environment. Live park life and hidden content are authored in Studio."
    scene.render.engine="CYCLES"
    scene.cycles.device="CPU"
    scene.cycles.use_denoising=True
    scene.cycles.samples=32
    scene.cycles.max_bounces=5
    scene.cycles.diffuse_bounces=3
    scene.cycles.transparent_max_bounces=12
    scene.render.resolution_x=1672
    scene.render.resolution_y=941
    scene.render.image_settings.file_format="PNG"
    scene.view_settings.view_transform="Khronos PBR Neutral"
    scene.view_settings.look="None"
    scene.view_settings.exposure=-.18
    scene.render.filepath="//hayal_dunyasi_render.png"
    for area in bpy.context.screen.areas:
        if area.type=="VIEW_3D":
            area.spaces.active.region_3d.view_perspective="CAMERA"
    return scene


def studio_mesh_assemblies():
    """Combine component meshes into individually selectable Studio objects."""
    fit=.68
    scene=bpy.context.scene
    graph=bpy.context.evaluated_depsgraph_get()
    rules=[
        ("HD_Playhouse_", "13_Park_Playhouse", (3.80,2.62,0)),
        ("Slide_", "13_Park_Slide", (-3.34,2.33,0)),
        ("Garden_Mushroom_02_", "13_Park_MushroomGarden", (-1.72,4.3,0)),
        ("Gate", "HD_Gate", (0,6.28,0)),
        ("Swing_", "HD_Swing", (-3.91,-1.45,0)),
        ("Seesaw_", "HD_Seesaw", (-3.03,-2.67,0)),
        ("Main_Path_", "HD_MainPath", (0,0,0)),
        ("House_Path_", "HD_HousePath", (3,1.7,0)),
        ("Garden_BasalLeaf", "HD_GardenEdging", (0,0,0)),
    ]
    for index in (0,1,3,4,5,6):
        rules.append((f"Garden_Mushroom_{index:02}_",f"HD_Mushroom_{index:02}",None))
    for side in ("L","R","Back_L","Back_R"):
        root=f"Wall_{side}_"
        for item in ("Ivy", "Lantern"):
            rules.append((root+item,root+item+"_Assembly",None))
    for index in range(66):
        prefix=f"Landscape_Tree_{index:02}_"
        rules.append((prefix,prefix.removesuffix("_"),None))
    for sign in (-1,1):
        prefix=f"FrameTree_{sign}_"
        rules.append((prefix,prefix.removesuffix("_"),None))
    objects=[obj for obj in scene.objects if obj.type=="MESH"]
    staged=[]
    for prefix,name,origin in rules:
        parts=[obj for obj in objects if obj.name.startswith(prefix)]
        if not parts:
            continue
        copies=[(obj,bpy.data.meshes.new_from_object(obj.evaluated_get(graph),
                     preserve_all_data_layers=True,depsgraph=graph)) for obj in parts if obj.modifiers]
        staged.append((name,origin,parts,copies))
    for name,origin,parts,copies in staged:
        for obj,data in copies:
            obj.modifiers.clear()
            obj.data=data
        bpy.ops.object.select_all(action="DESELECT")
        for obj in parts:
            obj.select_set(True)
        active=parts[0]
        bpy.context.view_layer.objects.active=active
        bpy.ops.object.join()
        active.name=name
        active.data.name=name
        if origin is None:
            points=[active.matrix_world @ Vector(corner) for corner in active.bound_box]
            minimum=Vector(tuple(min(p[i] for p in points) for i in range(3)))
            maximum=Vector(tuple(max(p[i] for p in points) for i in range(3)))
            scene.cursor.location=((minimum.x+maximum.x)/2,(minimum.y+maximum.y)/2,minimum.z)
        else:
            scene.cursor.location=Vector(origin)*fit
        bpy.ops.object.origin_set(type="ORIGIN_CURSOR")
    scene.objects["HD_Park_Floor"].name="Cube_1"
    scene.cursor.location=(0,0,0)


def bloom_context():
    """Render a placement study using the park's existing open-flower models."""
    source=ROOT / "local_assets" / "park_flowers" / "park_flowers.blend"
    if not source.is_file():
        return False
    collection=group("Preview | Existing Park Flower Models", False)
    with bpy.data.libraries.load(str(source),link=False) as (available, loaded):
        loaded.objects=[n for n in available.objects if n.startswith("Flower_")]
    templates=sorted((obj for obj in loaded.objects if obj is not None),key=lambda obj:obj.name)
    if not templates:
        return False
    rng=random.Random(20261209)
    centers=[(-4.9,-5.3,1),(-2.4,-5.6,3),(2.4,-5.4,1),(4.7,-5.2,2),(5.6,-3.0,4),
             (2.1,-2.8,3),(-5.7,-2.55,3),(-1.8,-1.3,1),(-5.2,.95,0),(1.28,-.45,2),
             (5.85,1.3,0),(-5.4,4.5,4),(-2.98,4.4,1),(1.76,4.62,3),(5.7,4.5,2),
             (-2.8,8.1,3),(2.85,7.3,0),(2.8,1.18,4),(4.8,-1.8,2),
             (2.35,-3.35,1),(3.5,-3.6,2),(4.0,-4.6,4),(-2.0,-4.15,2),
             (-1.75,.80,3),(1.90,-.69,1),(4.85,.66,1),(-4.77,3.10,2)]
    for index,(x,y,kind) in enumerate(centers):
        count=35 if y < 2 else 20
        for j in range(count):
            a=TAU*rng.random()
            r=1.09*rng.random()**.48
            u,v=x+r*math.cos(a),y+r*math.sin(a)
            if abs(u-path_center(v)) < (1.29-.025*(v+7))*1.28:
                continue
            if abs(v-1.5)<.66 and 1.08<u<4.5:
                continue
            template=templates[(kind+rng.randrange(1 if j%3 else len(templates)))%len(templates)]
            flower=bpy.data.objects.new(f"Existing flower study {index:02}-{j:02}",template.data)
            collection.objects.link(flower)
            flower.location=(u*.68,v*.68,.006)
            size=.68*rng.uniform(.85,2.0)*(1.48 if j%7==0 else 1)
            flower.scale=(size,size,size)
            flower.rotation_euler.z=TAU*rng.random()
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--bloom-preview",action="store_true")
    parser.add_argument("--export-only",action="store_true")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
    OUTPUT.mkdir(parents=True,exist_ok=True)
    print('Authoring park meshes', flush=True)
    scene=build()
    print(f'Park assembled: {len(bpy.data.objects)} objects', flush=True)
    if args.preview:
        CAPTURES.mkdir(parents=True,exist_ok=True)
        scene.render.resolution_percentage=53
        scene.cycles.samples=11
        scene.render.filepath=str(CAPTURES / "hayal_dunyasi_work.png")
    else:
        blend_path=OUTPUT / "hayal_dunyasi.blend"
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.preferences.filepaths.save_version=0
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path),compress=True)
        studio_mesh_assemblies()
        bpy.ops.object.select_all(action="DESELECT")
        for obj in bpy.data.objects:
            if obj.type=="MESH" and any(c.get("studio_export",False) for c in obj.users_collection):
                obj.select_set(True)
        for obj in bpy.context.selected_objects:
            if any(len(face.vertices) > 4 for face in obj.data.polygons) or obj.modifiers:
                triangulate=obj.modifiers.new("Triangulate GLB for tangent export","TRIANGULATE")
                triangulate.min_vertices=5
                triangulate.keep_custom_normals=True
        bpy.ops.export_scene.gltf(filepath=str(OUTPUT / "hayal_dunyasi.glb"),
                                  export_format="GLB", use_selection=True, export_apply=True,
                                  export_normals=True, export_texcoords=True, export_extras=True,
                                  export_tangents=True,
                                  export_cameras=False, export_lights=False, export_animations=False)
        if not args.export_only:
            bpy.ops.wm.open_mainfile(filepath=str(blend_path))
            scene=bpy.context.scene
            scene.render.filepath=str(OUTPUT / "hayal_dunyasi_render.png")
    if not args.export_only:
        bpy.ops.render.render(write_still=True)
        if args.bloom_preview and bloom_context():
            scene.render.filepath=str(OUTPUT / "hayal_dunyasi_cicek_yerlesimi.png")
            bpy.ops.render.render(write_still=True)


if __name__=="__main__":
    main()
