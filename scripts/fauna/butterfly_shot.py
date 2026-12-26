"""Previews: blender -b butterfly.blend -P butterfly_shot.py -- out clip:t:azimuth:elevation:zoom_cm:lod ..."""
import bpy, math, sys
from mathutils import Vector
out, *shots = sys.argv[sys.argv.index('--') + 1:]
s = bpy.context.scene; rig = bpy.data.objects['butterfly_rig']; rig.scale = (100,) * 3
s.render.engine = 'BLENDER_EEVEE'; s.render.resolution_x = s.render.resolution_y = 640
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (.55, .68, .85, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .8
l = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); l.data.energy = 3.6; l.data.angle = .02
l.rotation_euler = (math.radians(42), 0, math.radians(35)); s.collection.objects.link(l)
bpy.ops.mesh.primitive_plane_add(size=400); g = bpy.data.materials.new('g'); g.use_nodes = True
next(n for n in g.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs[0].default_value = (.16, .20, .09, 1)
bpy.context.object.data.materials.append(g)
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); s.collection.objects.link(c); s.camera = c; c.data.lens = 70
for n, shot in enumerate(shots):
    clip, t, az, el, zoom, lod = shot.split(':')
    act = bpy.data.actions[clip]; rig.animation_data.action = act
    if act.slots: rig.animation_data.action_slot = act.slots[0]
    for i in range(3): bpy.data.objects[f'butterfly_lod{i}'].hide_render = str(i) != lod
    s.frame_set(round(act.frame_range[1] * float(t)))
    aim = Vector((0, -.1, .75)); a, e = math.radians(float(az)), math.radians(float(el))
    c.location = aim + Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e))) * float(zoom) * 1.95
    c.rotation_euler = (aim - c.location).to_track_quat('-Z', 'Y').to_euler()
    s.render.filepath = f'{out}_{n}.png'; bpy.ops.render.render(write_still=True)
