import bpy,sys,math
from mathutils import Vector
out=sys.argv[-1]; s=bpy.context.scene; rig=bpy.data.objects['Deer']
import os
clips=os.environ.get('CLIPS','idle,walk,run,graze').split(','); az=float(os.environ.get('AZ','90')); Z=float(os.environ.get('ZOOM','3.1'));TZ=float(os.environ.get('CZ','.95')); TY=float(os.environ.get('TY','-.35'))
s.render.engine='BLENDER_EEVEE' ; s.render.resolution_x=int(os.environ.get('W','420')); s.render.resolution_y=int(os.environ.get('H','400'))
w=bpy.data.worlds.new('w'); s.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(.55,.68,.85,1); w.node_tree.nodes['Background'].inputs[1].default_value=.7
l=bpy.data.objects.new('sun',bpy.data.lights.new('sun','SUN')); l.data.energy=3.5; l.rotation_euler=(math.radians(50),0,math.radians(50)); s.collection.objects.link(l)
bpy.ops.mesh.primitive_plane_add(size=40); g=bpy.data.materials.new('g'); g.use_nodes=True; g.node_tree.nodes['Principled BSDF'].inputs[0].default_value=(.12,.16,.06,1); bpy.context.object.data.materials.append(g)
c=bpy.data.objects.new('c',bpy.data.cameras.new('c')); s.collection.objects.link(c); s.camera=c; c.data.lens=50
t=Vector((0,TY,TZ)); a=math.radians(az); c.location=t+Vector((math.sin(a)*1,-math.cos(a),.16)).normalized()*Z*1.35; c.rotation_euler=(t-c.location).to_track_quat('-Z','Y').to_euler()
N=int(os.environ.get('N','4'))
for cl in clips:
    act=bpy.data.actions[cl]; rig.animation_data.action=act
    if act.slots: rig.animation_data.action_slot=act.slots[0]
    e=act.frame_range[1]
    for i in range(N):
        s.frame_set(int(e*i/N)); s.render.filepath='%s/s_%s_%d.png'%(out,cl,i); bpy.ops.render.render(write_still=True)
