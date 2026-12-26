import bpy,sys,math
from mathutils import Vector,Matrix
W=sys.argv[-1]; o=bpy.data.objects['Cube_001']; me=o.data
n=len(me.vertices); par=list(range(n))
def f(a):
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for e in me.edges:
    a,b=map(f,e.vertices); par[a]=b
c={}
for i in range(n): c[f(i)]=c.get(f(i),0)+1
big=max(c,key=c.get)
import bmesh
bm=bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
bmesh.ops.delete(bm,geom=[v for v in bm.verts if f(v.index)!=big],context='VERTS'); bm.transform(o.matrix_world); bm.to_mesh(me); o.matrix_world=Matrix()
import numpy as np
P=np.array([v.co for v in me.vertices]); z=P[:,2]
# axis: feet centres and symmetric trunk
trunk=P[(z>0.0)&(z<.45)]
for yaw in range(-120,-60,2):
    a=math.radians(yaw); R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]]); q=P[:,:2]@R.T
    # mirror score about best x
    pts=np.c_[q,z][(z>-.1)&(z<.4)]
    cx=(pts[:,0].min()+pts[:,0].max())/2
    from mathutils.kdtree import KDTree
    k=KDTree(len(pts)); [k.insert(p,i) for i,p in enumerate(pts)]; k.balance()
    s=np.mean([k.find((2*cx-p[0],p[1],p[2]))[2] for p in pts[::5]]); 
    if yaw==-120: best=(9,)
    best=min(best,(s,yaw,cx))
print('YAW',best)
a=math.radians(best[1]); M=Matrix.Rotation(a,4,'Z'); me.transform(M); me.transform(Matrix.Translation((-best[2],0,-min(v.co.z for v in me.vertices))))
P=np.array([v.co for v in me.vertices]); print('BOX',P.min(0),P.max(0))
for lo in np.arange(0,1.6,.1):
    q=P[(P[:,2]>=lo)&(P[:,2]<lo+.1)]
    if len(q): print('Z%.1f n%d x %.2f..%.2f y %.2f..%.2f'%(lo,len(q),q[:,0].min(),q[:,0].max(),q[:,1].min(),q[:,1].max()))
bpy.ops.wm.save_as_mainfile(filepath=W+'/body.blend')
s=bpy.context.scene; s.render.engine='BLENDER_WORKBENCH'; s.display.shading.show_cavity=True; s.view_settings.view_transform='Standard'
cam=bpy.data.objects.new('C',bpy.data.cameras.new('C')); s.collection.objects.link(cam); s.camera=cam; cam.data.type='ORTHO'; cam.data.ortho_scale=2.0
s.render.resolution_x=s.render.resolution_y=1000
c=Vector((0,(P[:,1].min()+P[:,1].max())/2,.8)); print('CENTER',c)
for i,(a,e) in enumerate(((0,89.9),(90,0),(0,0),(-90,0))):
    a,e=math.radians(a),math.radians(e); cam.location=c+Vector((math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e)))*10
    cam.rotation_euler=(c-cam.location).to_track_quat('-Z','Y').to_euler(); s.render.filepath=f'{W}/m_{i}.png'; bpy.ops.render.render(write_still=True)
