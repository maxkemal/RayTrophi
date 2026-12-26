# Shell fur preview: the same layers an engine would draw.
import bpy,sys,os
from mathutils import Vector
N=int(os.environ.get('SHELLS','20')); body=bpy.data.objects['DeerBody']; me=body.data
if N:
    ng={g.index:g.name for g in body.vertex_groups}
    def base(n):
        if n.startswith('Neck') : return .042
        if n in('Chest','NeckFix1','NeckFix2','ChestL','ChestR'): return .026
        if n.startswith('Tail'): return .035
        if n.startswith(('Pelvis','Spine')): return .015
        if 'Collarbone' in n: return .018
        if n.startswith('LegF') or n.startswith('LegB'): return .014 if n[4:]=='1' or n[5:]=='1' else .007 if n[-1]=='2' else .004 if n[-1]=='3' else .0
        if n.startswith('Ear'): return .008
        if n=='Head': return .008
        return 0.
    ln=[sum(base(ng[g.group])*g.weight for g in v.groups) for v in me.vertices]
    skin=next(i for i,m in enumerate(me.materials) if m.name=='Deer_M')
    ok=set()
    for p in me.polygons:
        if p.material_index==skin: ok.update(p.vertices)
    import numpy as np
    comb=[]
    for v in me.vertices:
        n=v.normal; d=Vector((0,.8,-.6)) if v.co.z>.55 else Vector((0,.1,-1)); d=(d-n*d.dot(n)); comb.append(d.normalized() if d.length>1e-4 else Vector())
    mt=me.materials[skin].copy(); mt.surface_render_method='DITHERED'; nt=mt.node_tree; bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'); col=nt.nodes['color']
    def M(op,a,b=None):
        n=nt.nodes.new('ShaderNodeMath'); n.operation=op
        for k,x in enumerate((a,b)):
            if x is None: continue
            if isinstance(x,(int,float)): n.inputs[k].default_value=x
            else: nt.links.new(x,n.inputs[k])
        return n.outputs[0]
    at=nt.nodes.new('ShaderNodeAttribute'); at.attribute_name='fur_h'; h=at.outputs['Fac']
    uv=nt.nodes.new('ShaderNodeUVMap'); nz=nt.nodes.new('ShaderNodeTexNoise'); nz.inputs['Scale'].default_value=16; nz.inputs['Detail'].default_value=1
    add=nt.nodes.new('ShaderNodeVectorMath'); add.operation='MULTIPLY_ADD'; add.inputs[1].default_value=(.010,.010,0)
    nt.links.new(uv.outputs[0],nz.inputs['Vector']); nt.links.new(nz.outputs['Color'],add.inputs[0]); nt.links.new(uv.outputs[0],add.inputs[2])
    vo=nt.nodes.new('ShaderNodeTexVoronoi'); vo.voronoi_dimensions='2D'; vo.inputs['Scale'].default_value=620; nt.links.new(add.outputs[0],vo.inputs['Vector'])
    sep=nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(vo.outputs['Color'],sep.inputs[0])
    top=M('ADD',M('MULTIPLY',sep.outputs[0],.6),.4); left=M('SUBTRACT',1.,M('DIVIDE',h,top)); rad=M('MULTIPLY',M('POWER',M('MAXIMUM',left,0.),.6),.62)
    nt.links.new(M('LESS_THAN',vo.outputs['Distance'],rad),bs.inputs['Alpha'])
    sh=M('ADD',.55,M('MULTIPLY',h,.6)); sc=nt.nodes.new('ShaderNodeVectorMath'); sc.operation='SCALE'; nt.links.new(col.outputs[0],sc.inputs[0]); nt.links.new(sh,sc.inputs['Scale']); nt.links.new(sc.outputs[0],bs.inputs['Base Color'])
    if bs.inputs['Normal'].is_linked: nt.links.remove(bs.inputs['Normal'].links[0])
    import time; t0=time.time()
    nv=len(me.vertices); co=np.empty(nv*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); no=np.empty(nv*3); me.vertices.foreach_get('normal',no); no=no.reshape(-1,3)
    cb=np.array([list(c) for c in comb]); L=np.array([ln[i] if i in ok else 0 for i in range(nv)])[:,None]
    uvl=me.uv_layers[0].data; F=[p for p in me.polygons if p.material_index==skin and max(L[v][0] for v in p.vertices)>=.003]
    fv=[list(p.vertices) for p in F]; luv=np.array([uvl[l].uv[:] for p in F for l in p.loop_indices])
    V=[];H=[];FF=[]
    for i in range(1,N+1):
        h_=i/N; V.append(co+(no*(h_*(1-.35*h_))+cb*h_*h_*.75)*L); H.append(np.full(nv,h_)); FF+=[[x+(i-1)*nv for x in f] for f in fv]
    m=bpy.data.meshes.new('fur'); m.from_pydata(np.concatenate(V).tolist(),[],FF); m.uv_layers.new(name='UVMap').data.foreach_set('uv',np.tile(luv,(N,1)).ravel())
    m.attributes.new('fur_h','FLOAT','POINT').data.foreach_set('value',np.concatenate(H)); m.materials.append(mt); m.normals_split_custom_set_from_vertices(np.tile(no,(N,1)).tolist())
    o=bpy.data.objects.new('fur',m); bpy.context.collection.objects.link(o); o.visible_shadow=False
    tris=sum(len(f)-2 for f in FF); print('built',time.time()-t0,flush=True)
    print('SHELL tris',tris,flush=True)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'shot.py')).read())
