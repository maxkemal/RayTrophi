# Low poly rigged canid (Wolf.fbx, Fox.fbx) -> smooth body, painted coat, fur length, clean clips.
# blender -b --factory-startup -P canid.py -- wolf|fox out_dir
import bpy, bmesh, math, sys, numpy as np
from mathutils import Matrix, Vector, Quaternion
KIND,OUT=sys.argv[-2],sys.argv[-1]
SPEC={'wolf':dict(file='Wolf.fbx',shoulder=.80,coat=(.46,.42,.36),dark=(.13,.115,.10),light=(.74,.70,.62),leg=(.50,.43,.34),iris=(.55,.36,.12),slit=False,
        fur=dict(neck=.062,chest=.045,back=.042,tail=.062,thigh=.026,leg=.010,head=.012,ear=.008)),
      'fox':dict(file='Fox.fbx',shoulder=.38,coat=(.58,.28,.115),dark=(.075,.05,.04),light=(.86,.82,.76),leg=(.07,.05,.045),iris=(.50,.27,.07),slit=True,
        fur=dict(neck=.032,chest=.028,back=.022,tail=.048,thigh=.014,leg=.005,head=.007,ear=.005))}[KIND]
A='E:/3d model_arsiv/animals/'; RES=2048; scn=bpy.context.scene
bpy.ops.wm.read_factory_settings(use_empty=True); scn=bpy.context.scene
bpy.ops.import_scene.fbx(filepath=A+SPEC['file'])
sa=next(o for o in bpy.data.objects if o.type=='ARMATURE'); so=next(o for o in bpy.data.objects if o.type=='MESH')
skip=lambda n:n.endswith('_end') or n.startswith('PoleTarget') or n=='Body'
SR={b.name:sa.matrix_world@b.matrix_local for b in sa.data.bones}
order=[b.name for b in sa.data.bones if not skip(b.name)]
FOOT={'IKBackLeg':'BackLowerLeg','IKFrontLeg':'FrontLowerLeg'}
parent={}
for n in order:
    p=sa.data.bones[n].parent; parent[n]=p.name if p and not skip(p.name) else None
    for k,v in FOOT.items():
        if n.startswith(k): parent[n]=v+n[-2:]
seq=[]                               # parents first
while len(seq)<len(order): seq+= [n for n in order if n not in seq and (parent[n] is None or parent[n] in seq)]
order=seq
# --- body
me=so.data.copy(); me.transform(so.matrix_world)
names=[m.name for m in me.materials]
bpy.ops.object.select_all(action='DESELECT')
o=bpy.data.objects.new('Body0',me); scn.collection.objects.link(o)
for g in so.vertex_groups: o.vertex_groups.new(name=g.name)
sub=o.modifiers.new('s','SUBSURF'); sub.levels=2; sub.render_levels=2; sub.boundary_smooth='ALL'
dg=bpy.context.evaluated_depsgraph_get()
me2=bpy.data.meshes.new_from_object(o.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg)
wz=max(v.co.z for v in me2.vertices if abs(v.co.y-SR['Torso2'].translation.y)<.35); low=min(v.co.z for v in me2.vertices)
s=SPEC['shoulder']/(wz-low); X=Matrix.Scale(s,4)@Matrix.Translation((0,0,-low))
me2.transform(X); print('scale',s,'tris',sum(len(p.vertices)-2 for p in me2.polygons))
vg=[g.name for g in so.vertex_groups]
W=[[(vg[g.group],g.weight) for g in v.groups if g.weight>1e-3 and not skip(vg[g.group])] for v in me2.vertices]
nv=len(me2.vertices); P=np.empty(nv*3); me2.vertices.foreach_get('co',P); P=P.reshape(-1,3)
def wsum(*pre): return np.array([sum(w for n,w in l if n.startswith(pre)) for l in W])
nose_m=[i for i,n in enumerate(names) if n in('Nose','Black')]; eye_m=[i for i,n in enumerate(names) if n.startswith('Eyes')]; light_m=[i for i,n in enumerate(names) if n=='Main_Light']; grey_m=[i for i,n in enumerate(names) if n=='Grey']
def mask(ids,it):
    m=np.zeros(nv); c=np.zeros(nv)
    for p in me2.polygons:
        for v in p.vertices: c[v]+=1; m[v]+=p.material_index in ids
    m/=np.maximum(c,1); E=np.empty(len(me2.edges)*2,int); me2.edges.foreach_get('vertices',E); E=E.reshape(-1,2)
    d=np.bincount(E.ravel(),minlength=nv)
    for _ in range(it):
        a=np.bincount(E[:,0],m[E[:,1]],nv)+np.bincount(E[:,1],m[E[:,0]],nv); m=.4*m+.6*a/np.maximum(d,1)
    return m
nose,eye,light,grey=mask(nose_m,1),mask(eye_m,0),mask(light_m,6),mask(grey_m,5)
# eyes: a sphere behind each patch
eyes=[]
for sx in(1,-1):
    i=np.where((eye>.4)&(P[:,0]*sx>0))[0]; c=P[i].mean(0); r=np.linalg.norm(P[i]-c,axis=1).max(); eyes.append((c,r))
print('eyes',[(e[0].round(3),round(e[1],4)) for e in eyes])
f=SPEC['fur']; sc={n:x for n,x in f.items()}
head=wsum('Head'); ear=wsum('Ear'); tail=wsum('Tail'); neck=wsum('Neck'); chest=wsum('Torso3'); back=wsum('Torso','Back')-chest-wsum('BackShoulder','BackLeg','BackUpperLeg','BackLowerLeg')
thigh=wsum('BackLeg','BackShoulder','FrontShoulder','FrontUpperLeg'); lowleg=wsum('BackUpperLeg','BackLowerLeg','FrontLowerLeg','IK','FF')
fur=neck*sc['neck']+chest*sc['chest']+back*sc['back']+tail*sc['tail']+thigh*sc['thigh']+lowleg*sc['leg']+head*sc['head']+ear*sc['ear']
print('FUR max',fur.max())
# withers and mane: the source sags between neck and hips
k=SPEC['shoulder']; y0=P[np.argmax(chest)][1]; N0=np.empty(nv*3); me2.vertices.foreach_get('normal',N0); N0=N0.reshape(-1,3)
up=np.clip(N0[:,2],0,1)**.7*(1-head)*(1-ear)*(1-tail)*(1-lowleg)
P[:,2]+=k*up*(.075*np.exp(-((P[:,1]-y0-.02*k)/(.34*k))**2)+.035*np.exp(-((P[:,1]-y0+.42*k)/(.2*k))**2))
me2.vertices.foreach_set('co',P.ravel().astype(np.float32)); me2.update()
hy=(P[:,1]-P[head>.5][:,1].min())/max(1e-6,np.ptp(P[head>.5][:,1]))        # 0 nose .. 1 skull
fur=np.where(head>.3,fur*np.clip(.25+hy*1.6,.25,1.6),fur)
hock=np.clip(1-P[:,2]/(SPEC['shoulder']*.30),0,1); fur*=1-.55*hock*(lowleg>.5)
fur*=np.clip(1-3*nose,0,1)
for c,r in eyes: fur*=np.clip((np.linalg.norm(P-c,axis=1)-r*1.1)/(r*1.5),0,1)
# coat colour
N=np.empty(nv*3); me2.vertices.foreach_get('normal',N); N=N.reshape(-1,3)
C=lambda k:np.array(SPEC[k])[None]
col=np.repeat(C('coat'),nv,0); mix=lambda a,b,t:a+(b-a)*np.clip(t,0,1)[:,None]
hgt=P[:,2]/SPEC['shoulder']; trunk=np.clip(back+chest+neck+tail,0,1)
if KIND=='wolf':
    col=mix(col,C('leg'),lowleg+.4*thigh); col=mix(col,C('dark'),.62*trunk*np.clip((N[:,2]-.15)*1.5,0,1)); col=mix(col,C('light'),.85*light); col=mix(col,C('light'),.6*np.clip(-N[:,2]-.2,0,1)*(1-tail))
    ty=(P[:,1]-P[tail>.5][:,1].min())/np.ptp(P[tail>.5][:,1]); col=mix(col,C('dark'),(tail>.3)*np.clip((ty-.72)*6,0,1))
    col=mix(col,C('dark'),.35*head*np.clip(N[:,2],0,1)); col=mix(col,C('dark'),.35*ear)
else:
    col=mix(col,col*.72,.5*trunk*np.clip(N[:,2],0,1)); col=mix(col,C('light'),light); col=mix(col,C('leg'),grey)
    # the grey patches hold the socks and the ear backs; the tail tip is light in the source
col=mix(col,np.array([[.035,.03,.03]]),nose*1.5)
for c,r in eyes: col=mix(col,np.array([[.03,.025,.02]]),np.clip(1.6-np.linalg.norm(P-c,axis=1)/(r*1.15),0,1))
# hair direction
D=np.zeros((nv,3)); D[:]=(0,1,-.35); D=D*(1-lowleg-.6*thigh)[:,None]+np.array([[0,.12,-1]])*(lowleg+.6*thigh)[:,None]
D=np.where((tail>.4)[:,None],np.array([[0,1,.05]]),D); D=np.where((ear>.5)[:,None],np.array([[0,.35,1]]),D)
D-=N*(D*N).sum(1,keepdims=True); D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-9
# --- uv, leaving the bottom strip for the eye
b=bpy.data.objects.new(KIND.capitalize()+'Body',me2); scn.collection.objects.link(b); bpy.context.view_layer.objects.active=b; b.select_set(True)
while len(me2.uv_layers): me2.uv_layers.remove(me2.uv_layers[0])
me2.uv_layers.new(name='UVMap'); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(80),island_margin=.004,area_weight=.6,scale_to_bounds=False); bpy.ops.uv.pack_islands(rotate=True,margin=.004); bpy.ops.object.mode_set(mode='OBJECT')
nl=len(me2.loops); U=np.empty(nl*2); me2.uv_layers[0].data.foreach_get('uv',U); U=U.reshape(-1,2); U=U/U.max()*.93; U[:,1]+=.07
me2.uv_layers[0].data.foreach_set('uv',U.ravel())
LV=np.empty(nl,int); me2.loops.foreach_get('vertex_index',LV)
me2.calc_loop_triangles(); T=np.empty(len(me2.loop_triangles)*3,int); me2.loop_triangles.foreach_get('loops',T); T=T.reshape(-1,3)
# --- rasterise colour, flow and fur to the texture
img=np.zeros((RES,RES,8),np.float32); cov=np.zeros((RES,RES),bool)
att=np.concatenate([col,np.zeros((nv,2)),fur[:,None],P[:,:1],P[:,1:2]],1)
for t in T:
    v=LV[t]; uv=U[t]*RES; e1,e2=P[v[1]]-P[v[0]],P[v[2]]-P[v[0]]; M=np.array([uv[1]-uv[0],uv[2]-uv[0]])
    a=att[v].copy(); G=np.linalg.pinv(np.array([e1,e2]))       # world vector -> triangle coordinates
    for k in range(3): w=D[v[k]]@G; a[k,3:5]=w@M
    lo=np.maximum(np.floor(uv.min(0)).astype(int)-3,0); hi=np.minimum(np.ceil(uv.max(0)).astype(int)+3,RES-1)
    xs,ys=np.meshgrid(np.arange(lo[0],hi[0]+1),np.arange(lo[1],hi[1]+1)); q=np.stack([xs+.5,ys+.5],-1)-uv[0]
    det=M[0,0]*M[1,1]-M[0,1]*M[1,0]
    if abs(det)<1e-6: continue
    l1=(q[...,0]*M[1,1]-q[...,1]*M[1,0])/det; l2=(q[...,1]*M[0,0]-q[...,0]*M[0,1])/det; l0=1-l1-l2
    ins=(l0>=-1e-4)&(l1>=-1e-4)&(l2>=-1e-4); d=np.minimum(np.minimum(l0,l1),l2)*min(math.sqrt(abs(det)),50); pad=(d>-3)&~cov[ys,xs]&~ins
    for m_,mark in((ins,True),(pad,False)):
        if not m_.any(): continue
        L=np.clip(np.stack([l0,l1,l2],-1)[m_],0,1); L/=L.sum(-1,keepdims=True); img[ys[m_],xs[m_]]=L@a
        if mark: cov[ys[m_],xs[m_]]=True
F=img[...,3:5]; ln=np.linalg.norm(F,axis=-1,keepdims=True); F=F/np.maximum(ln,1e-6); has=ln[...,0]>0
rng=np.random.default_rng(3); yy,xx=np.mgrid[0:RES,0:RES].astype(np.float32)
def lic(noise,steps):
    acc=noise.copy(); cnt=np.ones_like(acc)
    for sg in(1,-1):
        px,py=xx.copy(),yy.copy()
        for k in range(steps):
            ix,iy=np.clip(px.astype(int),0,RES-1),np.clip(py.astype(int),0,RES-1); px+=sg*F[iy,ix,0]; py+=sg*F[iy,ix,1]
            ix,iy=np.clip(px.astype(int),0,RES-1),np.clip(py.astype(int),0,RES-1); g=has[iy,ix]; acc+=noise[iy,ix]*g; cnt+=g
    r=acc/cnt; r=(r-r[has].mean())/r[has].std(); return r
def soft(n):
    a=rng.random((n,n),np.float32); k=RES//n; a=np.kron(a,np.ones((k,k),np.float32))
    for _ in range(2):
        for ax in(0,1): a=(a+np.roll(a,k//2,ax)+np.roll(a,-(k//2),ax))/3
    return a
fine=lic(rng.random((RES,RES),np.float32),9); clump=lic(soft(1024),14); big=soft(64); big=(big-.5)*2
hgt_=np.clip(.55*fine+.6*clump,-2.5,2.5); furry=np.clip(img[...,5:6]/(.006 if KIND=='fox' else .01),0,1)
c=img[...,:3]*(1+furry*(.085*hgt_[...,None]+.10*big[...,None]))
if KIND=='wolf': # banded guard hairs
    tip=np.clip((lic(rng.random((RES,RES),np.float32),6)-.9)*.9,0,1)[...,None]*furry; c=c*(1-.38*tip)
c=np.clip(c,0,1); h=hgt_*furry[...,0]
gx=np.roll(h,-1,1)-np.roll(h,1,1); gy=np.roll(h,-1,0)-np.roll(h,1,0); n=np.stack([-gx*.22,-gy*.22,np.ones_like(h)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True); n=n*.5+.5
c[~has]=np.array(SPEC['coat']); n[~has]=(.5,.5,1)
e=int(RES*.06); Y,Xx=np.mgrid[0:e,0:e]; q=np.stack([Xx,Y],-1)/(e-1)*2-1; r=np.linalg.norm(q,axis=-1)     # eye patch
ec=np.full((e,e,3),(.05,.04,.035)); ang=np.arctan2(q[...,1],q[...,0]); ir=np.array(SPEC['iris'])*(1.05-.45*np.clip(r/.8,0,1)[...,None])*(1+.12*np.sin(ang*23))[...,None]
ec=np.where((r<.8)[...,None],ir,ec); pu=(np.hypot(q[...,0]*(3.2 if SPEC['slit'] else 1),q[...,1]*(.8 if SPEC['slit'] else 1))<.38); ec[pu]=.008; c[:e,:e]=np.clip(ec,0,1); n[:e,:e]=(.5,.5,1)
def save(name,a,data):
    im=bpy.data.images.new(name,RES,RES,alpha=False,float_buffer=False); im.colorspace_settings.name='Non-Color' if data else 'sRGB'
    im.pixels.foreach_set(np.concatenate([a,np.ones((RES,RES,1))],-1).astype(np.float32).ravel()); im.filepath_raw='%s/%s.png'%(OUT,name); im.file_format='PNG'; im.save(); im.pack(); return im
ci,ni=save(KIND+'_color',c,False),save(KIND+'_normal',n,True)
uf=me2.uv_layers.new(name='Fur'); fu=np.zeros((nl,2)); fu[:,0]=fur[LV]; uf.data.foreach_set('uv',fu.ravel()); me2.uv_layers.active=me2.uv_layers['UVMap']
# --- groups, material, eyes
b.vertex_groups.clear()
for n_ in order: b.vertex_groups.new(name=n_)
for i,l in enumerate(W):
    l=sorted(l,key=lambda x:-x[1])[:4]; t=sum(w for _,w in l) or 1
    for n_,w in l: b.vertex_groups[n_].add([i],w/t,'REPLACE')
mt=bpy.data.materials.new(KIND+'_coat'); mt.use_nodes=True; nt=mt.node_tree; bs=nt.nodes['Principled BSDF']; bs.inputs['Roughness'].default_value=.85; bs.inputs['Specular IOR Level'].default_value=.25
tx=nt.nodes.new('ShaderNodeTexImage'); tx.image=ci; tx.name='color'; nt.links.new(tx.outputs[0],bs.inputs['Base Color']); tn=nt.nodes.new('ShaderNodeTexImage'); tn.image=ni; nm=nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(tn.outputs[0],nm.inputs['Color']); nt.links.new(nm.outputs[0],bs.inputs['Normal'])
me2.materials.clear(); me2.materials.append(mt); me2.polygons.foreach_set('material_index',[0]*len(me2.polygons)); me2.shade_smooth()
dec=b.modifiers.new('d','DECIMATE'); dec.ratio=.5; bpy.context.view_layer.objects.active=b; bpy.ops.object.modifier_apply(modifier='d')
em=bpy.data.materials.new(KIND+'_eye'); em.use_nodes=True; et=em.node_tree; eb=et.nodes['Principled BSDF']; eb.inputs['Roughness'].default_value=.08; q_=et.nodes.new('ShaderNodeTexImage'); q_.image=ci; et.links.new(q_.outputs[0],eb.inputs['Base Color'])
parts=[b]
for c_,r_ in eyes:
    out=Vector((math.copysign(1,c_[0]),-.55,.12)).normalized(); R_=r_*.92
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=10,radius=R_,location=Vector(c_)-out*R_*.55); eo=bpy.context.object; bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
    m=eo.data; cen=Vector(c_)-out*R_*.55; r1=out.cross(Vector((0,0,1))).normalized(); u1=r1.cross(out)
    while len(m.uv_layers): m.uv_layers.remove(m.uv_layers[0])
    ul=m.uv_layers.new(name='UVMap'); m.uv_layers.new(name='Fur')
    for l in m.loops:
        d=(m.vertices[l.vertex_index].co-cen)/R_; x,y=d.dot(r1),d.dot(u1)
        if d.dot(out)<0: k=1/max(1e-6,math.hypot(x,y)); x,y=x*k*.98,y*k*.98
        ul.data[l.index].uv=((x*.5+.5)*.056+.002,(y*.5+.5)*.056+.002)
    for z in m.uv_layers['Fur'].data: z.uv=(0,0)
    m.materials.append(em); m.shade_smooth(); eo.vertex_groups.new(name='Head').add(range(len(m.vertices)),1,'REPLACE'); parts.append(eo)
bpy.ops.object.select_all(action='DESELECT')
for p in parts: p.select_set(True)
bpy.context.view_layer.objects.active=b; bpy.ops.object.join(); print('final tris',sum(len(p.vertices)-2 for p in b.data.polygons))
# --- clean skeleton
R={n_:X@SR[n_] for n_ in order}
for k in R: t=R[k].translation.copy(); R[k]=R[k].to_quaternion().to_matrix().to_4x4(); R[k].translation=t
ad=bpy.data.armatures.new(KIND); rig=bpy.data.objects.new('Rig',ad); scn.collection.objects.link(rig); bpy.context.view_layer.objects.active=rig; bpy.ops.object.mode_set(mode='EDIT')
for n_ in order:
    eb_=ad.edit_bones.new(n_); eb_.head=(0,0,0); eb_.tail=(0,max(.02,sa.data.bones[n_].length*s*.9),0); eb_.matrix=R[n_]
for n_ in order:
    if parent[n_]: ad.edit_bones[n_].parent=ad.edit_bones[parent[n_]]
bpy.ops.object.mode_set(mode='OBJECT'); md=b.modifiers.new('Armature','ARMATURE'); md.object=rig; b.parent=rig
R={n_:ad.bones[n_].matrix_local.copy() for n_ in order}
torso=[P[i][2] for i in range(nv) if back[i]+chest[i]>.6]; LIE=min(torso)-.012*SPEC['shoulder']/.8
def about(p,q): return Matrix.Translation(p)@q.to_matrix().to_4x4()@Matrix.Translation(-p)
def pose(lie):
    Q={}
    for n_ in order:
        S=X@sa.matrix_world@sa.pose.bones[n_].matrix; q=S.to_quaternion()@(X@SR[n_]).to_quaternion().inverted()@R[n_].to_quaternion(); m=q.to_matrix().to_4x4(); m.translation=S.translation; Q[n_]=m
    if lie:
        k=SPEC['shoulder']
        for n_ in order:
            if not n_.startswith(('IK','FF')): Q[n_].translation.z-=LIE
        for e_ in('.L','.R'):
            for a,c_,an,di,gy,pre in(('FrontUpperLeg','FrontLowerLeg','IKFrontLeg','FF',-.34*k,0),('BackUpperLeg','BackLowerLeg','IKBackLeg','FFB',.10*k,-48)):
                a,c_,an,di=a+e_,c_+e_,an+e_,di+e_
                if pre:
                    hip=Q['BackLeg'+e_].translation.copy(); T_=about(hip,Quaternion((1,0,0),math.radians(pre)))
                    for x in('BackLeg'+e_,a,c_): Q[x]=T_@Q[x]
                shift=Q[di].translation-Q[an].translation
                goal=Vector((R[an].translation.x*1.14,(Q[a].translation.y if not pre else hip.y)+gy,max(R[an].translation.z,.115*k) if not pre else max(R[an].translation.z,.095*k)))
                A_,B_,C_=Q[a].translation.copy(),Q[c_].translation.copy(),None
                C0=Q[c_]@R[c_].inverted()@R[an].translation; l1,l2=(B_-A_).length,(C0-B_).length; d=goal-A_; L=min(max(d.length,abs(l1-l2)*1.02),(l1+l2)*.999)
                ax=Vector((-1 if not pre else 1,0,0)); cur=(B_-A_).angle(C0-B_); want=math.pi-math.acos(max(-1,min(1,(l1*l1+l2*l2-L*L)/(2*l1*l2))))
                sg=1 if (B_-A_).cross(C0-B_).x>0 else -1
                if pre: # hock on the ground behind, metatarsus flat and forward
                    zh=.095*k; hk=Vector((goal.x,A_.y+math.sqrt(max(1e-6,l1*l1-(A_.z-zh)**2-(goal.x-A_.x)**2)),zh)); T_=about(A_,(B_-A_).rotation_difference(hk-A_)); Q[a]=T_@Q[a]; Q[c_]=T_@Q[c_]; B_=T_@B_; C0=T_@C0
                    T_=about(B_,(C0-B_).rotation_difference(Vector((0,-1,0.0)))); Q[c_]=T_@Q[c_]
                else:
                    T_=about(B_,Quaternion((sg,0,0),want-cur)); Q[c_]=T_@Q[c_]; C0=T_@C0; T_=about(A_,(C0-A_).rotation_difference(d)); Q[a]=T_@Q[a]; Q[c_]=T_@Q[c_]
                Q[an].translation=T_@C0
                tilt=Quaternion((1,0,0),math.radians(6 if not pre else -6)); 
                for x in(an,di): t=Q[x].translation.copy(); Q[x]=(tilt@Q[x].to_quaternion()).to_matrix().to_4x4(); Q[x].translation=t
                Q[di].translation=Q[an].translation+tilt@shift
        root_=Q['Tail1'].translation.copy(); tip=Q['Tail8'].translation-root_; want_=.145*k-root_.z
        T_=about(root_,Quaternion((1,0,0),max(0,math.asin(max(-1,min(1,want_/tip.length)))-math.atan2(tip.z,tip.y))))
        for x in order:
            if x.startswith('Tail'): Q[x]=T_@Q[x]
    return Q
acts={a.name.split('|')[-1]:a for a in bpy.data.actions}; CL={'idle':'Idle','walk':'Walk','run':'Gallop','graze':'Eating','rest':'Idle','alert':'Idle_2'}
scn.render.fps=30; rig.animation_data_create()
for pb in rig.pose.bones: pb.rotation_mode='QUATERNION'
feet=['IKFrontLeg.L','IKFrontLeg.R','IKBackLeg.L','IKBackLeg.R']
for name,sn in CL.items():
    act=acts[sn]; sa.animation_data.action=act
    if act.slots: sa.animation_data.action_slot=act.slots[0]
    f0,f1=[int(round(x)) for x in act.frame_range]; new=bpy.data.actions.new(name); new.use_fake_user=True; rig.animation_data.action=new; tr=[]
    for fr in range(f0,f1+1):
        scn.frame_set(fr); Q=pose(name=='rest'); tr.append([Q[x].translation.copy() for x in feet])
        for n_ in order:
            base=(Q[parent[n_]]@R[parent[n_]].inverted()@R[n_]) if parent[n_] else R[n_]; B=base.inverted()@Q[n_]; pb=rig.pose.bones[n_]
            pb.rotation_quaternion=B.to_quaternion(); pb.location=B.translation; pb.keyframe_insert('rotation_quaternion',frame=fr-f0)
            if B.translation.length>1e-5 or fr==f0 or not parent[n_] or n_.startswith('IK'): pb.keyframe_insert('location',frame=fr-f0)
    v=sorted((tr[i][j].y-tr[i-1][j].y)*30 for i in range(1,len(tr)) for j in [min(range(4),key=lambda j:tr[i][j].z-R[feet[j]].translation.z)]); sp=v[len(v)//2]
    print('CLIP',name,f1-f0,'speed',round(sp,2),'stride',round(sp*(f1-f0)/30,2))
for o_ in(sa,so,o): bpy.data.objects.remove(o_)
for a in list(bpy.data.actions):
    if a.name not in CL: bpy.data.actions.remove(a)
rig.name='Deer'  # shot.py looks for this name
bpy.ops.wm.save_as_mainfile(filepath='%s/%s.blend'%(OUT,KIND))
