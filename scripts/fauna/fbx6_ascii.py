"""Old ASCII FBX (6.1) meshes into a .blend, which Blender's own importer refuses.
blender -b --factory-startup -P fbx6_ascii.py -- in.fbx out.blend"""
import bpy, re, sys
src, out = sys.argv[sys.argv.index('--') + 1:][:2]
text = open(src, encoding='latin-1').read()
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
number = r'[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?'


def array(block, key):
    m = re.search(r'\b%s:\s*((?:%s\s*,?\s*)+)' % (key, number), block)
    return [float(x) for x in re.findall(number, m.group(1))] if m else []


for m in re.finditer(r'\n\tModel: "Model::([^"]+)", "Mesh" \{(.*?)\n\t\}', text, re.S):
    name, block = m.groups()
    v, index = array(block, 'Vertices'), [int(i) for i in array(block, 'PolygonVertexIndex')]
    if not v or not index: continue
    faces, face = [], []
    for i in index:
        face.append(i if i >= 0 else -i - 1)
        if i < 0: faces.append(face); face = []
    me = bpy.data.meshes.new(name)
    me.from_pydata([v[i:i + 3] for i in range(0, len(v), 3)], [], faces)
    uv, uvi = array(block, 'UV'), [int(i) for i in array(block, 'UVIndex')]
    if uv:
        layer = me.uv_layers.new(name='UVMap')
        for loop in range(len(me.loops)):
            k = uvi[loop] if uvi else loop
            layer.data[loop].uv = uv[2 * k:2 * k + 2]
    me.materials.append(bpy.data.materials.new(name))
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    for key, attr in (('Lcl Translation', 'location'), ('Lcl Scaling', 'scale'), ('Lcl Rotation', 'rotation_euler')):
        p = re.search(r'Property: "%s", "[^"]*", "[^"]*",(%s),(%s),(%s)' % (key, number, number, number), block)
        if p: setattr(ob, attr, [float(x) * (.0174532925 if 'Rot' in key else 1) for x in p.groups()])
    print('MESH', name, len(me.vertices), 'faces', len(faces), 'uv', bool(uv), 'dim', tuple(ob.dimensions), 'loc', tuple(ob.location), 'rot', tuple(ob.rotation_euler), 'scale', tuple(ob.scale))
bpy.ops.wm.save_as_mainfile(filepath=out)
