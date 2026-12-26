# Realistic deer + the motions of the low poly stag, on a clean skeleton.
import bpy, math, sys
from mathutils import Matrix, Vector, Quaternion
import os; W=os.path.dirname(os.path.abspath(__file__)).replace('\\','/')
A='E:/3d model_arsiv/animals/'; SHOULDER=1.15
bpy.ops.wm.read_factory_settings(use_empty=True)
scn=bpy.context.scene
bpy.ops.import_scene.gltf(filepath=A+'realistic_deer_3d_model_2.0_demo_free_download.glb')
arm=next(o for o in bpy.data.objects if o.type=='ARMATURE'); scn.frame_set(0)
dg=bpy.context.evaluated_depsgraph_get(); ea=arm.evaluated_get(dg)
clean=lambda n:n.rsplit('_',1)[0]
heads={}; parent={}; order=[]
for pb in ea.pose.bones:
    if '_end_' in pb.name or pb.name in('_rootJoint','Root_01'): continue
    n=clean(pb.name); heads[n]=(arm.matrix_world@pb.matrix).translation.copy(); order.append(n)
    parent[n]=clean(pb.parent.name) if pb.parent and pb.parent.name!='Root_01' else None
meshes=[]
for o in [o for o in bpy.data.objects if o.type=='MESH' and o.name!='Icosphere']:
    me=bpy.data.meshes.new_from_object(o.evaluated_get(dg),preserve_all_data_layers=True,depsgraph=dg)
    me.transform(o.matrix_world); w=[]
    for v in o.data.vertices: w.append([(clean(o.vertex_groups[g.group].name),g.weight) for g in v.groups if g.weight>1e-4])
    meshes.append((me,w))
# face -Y, hooves on z=0, shoulder height
fwd=heads['Head']-heads['Pelvis']; rot=Matrix.Rotation(math.atan2(-1,0)-math.atan2(fwd.y,fwd.x),4,'Z')
zs=[(rot@v.co).z for me,w in meshes for v in me.vertices]; low=min(zs)
withers=(rot@heads['LegFRCollarbone']).z-low; s=SHOULDER/(withers*1.03)
mid=rot@heads['Pelvis']; X=Matrix.Scale(s,4)@Matrix.Translation(-Vector((mid.x,mid.y,low)))@rot
for me,w in meshes: me.transform(X)
heads={n:X@h for n,h in heads.items()}
print('NORM scale',s,'pelvis',heads['Pelvis'],'collar',heads['LegFRCollarbone'],'height',max((v.co).z for me,w in meshes for v in me.vertices))
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
for a in list(bpy.data.actions): bpy.data.actions.remove(a)
ad=bpy.data.armatures.new('Deer'); rig=bpy.data.objects.new('Deer',ad); scn.collection.objects.link(rig)
bpy.context.view_layer.objects.active=rig; bpy.ops.object.mode_set(mode='EDIT')
kids={n:[c for c in order if parent[c]==n] for n in order}
main={'Chest':'Neck1','Neck3':'Head','Pelvis':'Spine1'}
for n in order:
    b=ad.edit_bones.new(n); b.head=heads[n]
    c=main.get(n) or (kids[n][0] if len(kids[n])==1 else None)
    if n=='Head': t=heads['Nose']
    elif c: t=heads[c]
    else:
        d=(heads[n]-heads[parent[n]]) if parent[n] else Vector((0,0,.1)); t=heads[n]+d.normalized()*.04
    if (t-heads[n]).length<.004: t=heads[n]+Vector((0,0,.03))
    b.tail=t
for n in order:
    if parent[n]: ad.edit_bones[n].parent=ad.edit_bones[parent[n]]
bpy.ops.object.mode_set(mode='OBJECT')
objs=[]
for i,(me,w) in enumerate(meshes):
    o=bpy.data.objects.new('m%d'%i,me); scn.collection.objects.link(o)
    o.vertex_groups.clear()
    for n in order: o.vertex_groups.new(name=n)
    for k,l in enumerate(w or []):
        l=sorted(l,key=lambda x:-x[1])[:4] or [('Head',1.0)]; t=sum(x[1] for x in l)
        for n,x in l: o.vertex_groups[n].add([k],x/t,'REPLACE')
    objs.append(o)
for o in objs: o.select_set(True)
bpy.context.view_layer.objects.active=objs[0]
for o in objs:
    if len(o.data.uv_layers)>1:
        for u in [u.name for u in o.data.uv_layers][1:]: o.data.uv_layers.remove(o.data.uv_layers[u])
    o.data.uv_layers[0].name='UVMap'
bpy.ops.object.join(); body=bpy.context.view_layer.objects.active; body.name='DeerBody'
m=body.modifiers.new('Armature','ARMATURE'); m.object=rig; body.parent=rig
R={n:ad.bones[n].matrix_local.copy() for n in order}
# --- source
before=set(bpy.data.objects); bpy.ops.import_scene.fbx(filepath=A+'Stag.fbx')
src=[o for o in bpy.data.objects if o not in before]; sa=next(o for o in src if o.type=='ARMATURE')
SR={b.name:sa.matrix_world@b.matrix_local for b in sa.data.bones}
def Srest(n): return SR[n]
k=heads['LegFR1'].z/SR['FrontUpperLeg.R'].translation.z  # stag units to metres
print('unit',k)
MAP={'Pelvis':'Back','Spine1':'Torso','Spine2':'Torso2','Chest':'Torso3','Neck1':'Neck1','Neck2':'Neck2','Neck3':'Neck3','Head':'Head','Tail1':'Tail1','Tail2':'Tail2','Tail3':'Tail3'}
legs=[]
for side,x in(('L','L'),('R','R')):
    # the side whose x sign agrees
    sx='L' if (heads['LegF%s1'%side].x>0)==(SR['FrontUpperLeg.L'].translation.x>0) else 'R'
    MAP.update({'LegF%sCollarbone'%side:'FrontUpperLeg.'+sx,'LegF%s1'%side:'FrontUpperLeg.'+sx,'LegF%s2'%side:'FrontUpperLeg.'+sx,'LegF%s3'%side:'FrontLowerLeg.'+sx,'LegF%sAnkle'%side:'IKFrontLeg.'+sx,'LegF%sDigit11'%side:'FF.'+sx,
      'LegB%s1'%side:'BackLeg.'+sx,'LegB%s2'%side:'BackUpperLeg.'+sx,'LegB%s3'%side:'BackLowerLeg.'+sx,'LegB%sAnkle'%side:'IKBackLeg.'+sx,'LegB%sDigit11'%side:'FFB.'+sx})
    legs+= [('LegF%s1'%side,'LegF%s2'%side,'LegF%s3'%side,'LegF%sAnkle'%side,'LegF%sDigit11'%side,'IKFrontLeg.'+sx),('LegB%s1'%side,'LegB%s2'%side,'LegB%s3'%side,'LegB%sAnkle'%side,'LegB%sDigit11'%side,'IKBackLeg.'+sx)]
WEIGHT={'LegFLCollarbone':.35,'LegFRCollarbone':.35}
def about(p,q): return Matrix.Translation(p)@q.to_matrix().to_4x4()@Matrix.Translation(-p)
def solve(S,neck_down=0.0,lift=1.0,lie=False):
    P={}; D={}
    for n in order:
        base=(P[parent[n]]@R[parent[n]].inverted()@R[n]) if parent[n] else R[n].copy()
        if not parent[n]: base.translation=R[n].translation+(S['Back'].translation-SR['Back'].translation)*k
        if n in MAP:
            q=(S[MAP[n]].to_quaternion()@SR[MAP[n]].to_quaternion().inverted())
            if n in WEIGHT: q=Quaternion().slerp(q,WEIGHT[n])
            t=base.translation.copy(); base=(q@R[n].to_quaternion()).to_matrix().to_4x4(); base.translation=t
        if n in('Neck1','Neck2') and neck_down:
            t=base.translation.copy(); base=Matrix.Rotation(neck_down*.5,4,'X')@Matrix.Translation(-t)@base; base.translation=t
        if n=='Head' and neck_down:
            t=base.translation.copy(); base=Matrix.Rotation(-neck_down*.45,4,'X')@Matrix.Translation(-t)@base; base.translation=t
        if lie and not parent[n]: base.translation.z-=LIE
        P[n]=base
    for a,b,c,an,di,ik in legs:
        goal=R[an].translation+(S[ik].translation-SR[ik].translation)*k
        goal.z=R[an].translation.z+(goal.z-R[an].translation.z)*lift
        if lie: goal=Vector((R[an].translation.x*1.18,P[a].translation.y+(.22 if a.startswith('LegF') else .04),.145 if a.startswith('LegF') else .125))
        A_,B_,C_=P[a].translation,P[c].translation,P[an].translation
        l1,l2=(B_-A_).length,(C_-B_).length; d=goal-A_; L=min(max(d.length,abs(l1-l2)*1.02),(l1+l2)*.9995)
        ax=(B_-A_).cross(C_-B_); 
        if ax.length<1e-6 or abs(ax.normalized().x)<.5: ax=Vector((1 if a.startswith('LegB') else -1,0,0))
        ax.normalize()
        cur=(B_-A_).angle(C_-B_); want=math.pi-math.acos(max(-1,min(1,(l1*l1+l2*l2-L*L)/(2*l1*l2))))
        q=Quaternion(ax,want-cur); T=about(B_,q)
        hoof=[P[an].to_quaternion(),P[di].to_quaternion()]
        if lie:
            t=Quaternion((1,0,0),math.radians(18 if a.startswith('LegF') else -14)); hoof=[t@h for h in hoof]
        P[c]=T@P[c]; C_=T@C_
        q=(C_-A_).rotation_difference(d); T=about(A_,q)
        for n in(a,b,c): P[n]=T@P[n]
        for n,h in((an,hoof[0]),(di,hoof[1])):
            t=(P[parent[n]]@R[parent[n]].inverted()@R[n]).translation.copy(); P[n]=h.to_matrix().to_4x4(); P[n].translation=t
    return P
LIE=.545
CL={'rest':'Idle','idle':'Idle','walk':'Walk','run':'Gallop','graze':'Eating','alert':'Idle_2'}
acts={a.name.split('|')[-1]:a for a in bpy.data.actions}
scn.render.fps=30
for o in body,: pass
for pb in rig.pose.bones: pb.rotation_mode='QUATERNION'
rig.animation_data_create(); info={}
for name,sn in CL.items():
    act=acts[sn]; sa.animation_data.action=act
    if act.slots: sa.animation_data.action_slot=act.slots[0]
    f0,f1=[int(round(x)) for x in act.frame_range]
    new=bpy.data.actions.new(name); new.use_fake_user=True; rig.animation_data.action=new
    feet=[]
    noses={}
    if name=='graze':
        for f in range(f0,f1+1):
            scn.frame_set(f); noses[f]=solve({pb.name:sa.matrix_world@pb.matrix for pb in sa.pose.bones})['Nose'].translation.z
        top,low=max(noses.values()),min(noses.values()); print('nose',top,low)
    for f in range(f0,f1+1):
        scn.frame_set(f); S={pb.name:sa.matrix_world@pb.matrix for pb in sa.pose.bones}
        nd=0.0
        if name=='graze':
            goal=noses[f]-(low-.05)*((top-noses[f])/(top-low))
            z=lambda q:solve(S,q)['Nose'].translation.z
            for _ in range(8):
                e=z(nd)-goal; g=(z(nd+.02)-z(nd-.02))/.04
                if abs(e)<.002 or abs(g)<1e-3: break
                nd=max(-.9,min(.9,nd-e/g))
        P=solve(S,nd,.6 if name=='walk' else 1.0,name=='rest'); feet.append([P[l[3]].translation.copy() for l in legs])
        for n in order:
            base=(P[parent[n]]@R[parent[n]].inverted()@R[n]) if parent[n] else R[n]
            B=base.inverted()@P[n]; pb=rig.pose.bones[n]
            pb.rotation_quaternion=B.to_quaternion(); pb.keyframe_insert('rotation_quaternion',frame=f-f0)
            if not parent[n]: pb.location=B.translation; pb.keyframe_insert('location',frame=f-f0)
    # ground speed: backward speed of the lowest foot
    sp=[]
    for i in range(1,len(feet)):
        j=min(range(4),key=lambda j:feet[i][j].z-R[legs[j][3]].translation.z); sp.append((feet[i][j].y-feet[i-1][j].y)*30)
    sp.sort(); info[name]=(f1-f0,round(sp[len(sp)//2],2)); print('CLIP',name,info[name],'min foot dz',[round(min(x[j].z for x in feet)-R[legs[j][3]].translation.z,3) for j in range(4)])
for o in src: bpy.data.objects.remove(o)
for a in list(bpy.data.actions):
    if a.name not in CL: bpy.data.actions.remove(a)
mats=body.data.materials
for mt in mats:
    nt=mt.node_tree; b=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'); b.inputs['Roughness'].default_value=.85; b.inputs['Metallic'].default_value=0; b.inputs['Specular IOR Level'].default_value=.25
    if mt.name=='Deer_M':
        for n in list(nt.nodes):
            if n.type not in('BSDF_PRINCIPLED','OUTPUT_MATERIAL'): nt.nodes.remove(n)
        t=nt.nodes.new('ShaderNodeTexImage'); t.image=bpy.data.images.load(W+'/deer_color.png'); t.name='color'; nt.links.new(t.outputs[0],b.inputs['Base Color'])
        q=nt.nodes.new('ShaderNodeTexImage'); q.image=bpy.data.images.load(W+'/deer_normal.png'); q.image.colorspace_settings.name='Non-Color'
        k_=nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(q.outputs[0],k_.inputs['Color']); nt.links.new(k_.outputs[0],b.inputs['Normal'])
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
