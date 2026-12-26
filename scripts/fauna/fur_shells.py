# Shell fur on any model whose second UV set ("Fur") holds the fur length in metres; follows the pose.
import bpy,os,sys,math,numpy as np
SH=int(os.environ.get('SHELLS','20')); CELL=float(os.environ.get('CELL','620')); s=bpy.context.scene
rig=bpy.data.objects['Deer']; body=next(o for o in bpy.data.objects if o.type=='MESH' and 'Fur' in o.data.uv_layers)
src=os.path.join(os.path.dirname(os.path.abspath(__file__)),'shot.py'); code=open(src).read()
def strands(skin):
    mt=skin.copy(); mt.surface_render_method='DITHERED'; nt=mt.node_tree; bs=next(n for n in nt.nodes if n.type=='BSDF_PRINCIPLED'); col=nt.nodes['color']
    def M(op,a,b=None):
        n=nt.nodes.new('ShaderNodeMath'); n.operation=op
        for k,x in enumerate((a,b)):
            if x is None: continue
            if isinstance(x,(int,float)): n.inputs[k].default_value=x
            else: nt.links.new(x,n.inputs[k])
        return n.outputs[0]
    at=nt.nodes.new('ShaderNodeAttribute'); at.attribute_name='fur_h'; h=at.outputs['Fac']; uv=nt.nodes.new('ShaderNodeUVMap'); uv.uv_map='UVMap'
    vo=nt.nodes.new('ShaderNodeTexVoronoi'); vo.voronoi_dimensions='2D'; vo.inputs['Scale'].default_value=CELL; nt.links.new(uv.outputs[0],vo.inputs['Vector'])
    sep=nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(vo.outputs['Color'],sep.inputs[0])
    top=M('ADD',M('MULTIPLY',sep.outputs[0],.6),.4); left=M('SUBTRACT',1.,M('DIVIDE',h,top)); rad=M('MULTIPLY',M('POWER',M('MAXIMUM',left,0.),.6),.62)
    nt.links.new(M('LESS_THAN',vo.outputs['Distance'],rad),bs.inputs['Alpha'])
    sc=nt.nodes.new('ShaderNodeVectorMath'); sc.operation='SCALE'; nt.links.new(col.outputs[0],sc.inputs[0]); nt.links.new(M('ADD',.55,M('MULTIPLY',h,.6)),sc.inputs['Scale']); nt.links.new(sc.outputs[0],bs.inputs['Base Color'])
    if bs.inputs['Normal'].is_linked: nt.links.remove(bs.inputs['Normal'].links[0])
    return mt
mat=strands(body.data.materials[0]); fo=None
def shells(*_):
    global fo
    if fo: m0=fo.data; bpy.data.objects.remove(fo); bpy.data.meshes.remove(m0)
    if not SH: fo=None; return
    dg=bpy.context.evaluated_depsgraph_get(); me=body.evaluated_get(dg).to_mesh(); nv=len(me.vertices)
    co=np.empty(nv*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3); no=np.empty(nv*3); me.vertices.foreach_get('normal',no); no=no.reshape(-1,3)
    L=np.zeros(nv); fu=me.uv_layers['Fur'].data; uv=me.uv_layers['UVMap'].data; lv=[l.vertex_index for l in me.loops]
    for i,v in enumerate(lv): L[v]=max(L[v],fu[i].uv[0])
    rest=np.empty(nv*3); body.data.vertices.foreach_get('co',rest); rest=rest.reshape(-1,3); H=rest[:,2].max()
    d=np.where((rest[:,2]<.42*H)[:,None],np.array([[0,.1,-1.]]),np.array([[0,1.,-.45]])); d=d-no*(d*no).sum(1,keepdims=True); d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-9
    print('L',L.max(),nv,flush=True)
    F=[p for p in me.polygons if max(L[v] for v in p.vertices)>.0015]; fv=[list(p.vertices) for p in F]; luv=np.array([uv[l].uv[:] for p in F for l in p.loop_indices]); V=[];Hh=[];FF=[]
    for i in range(1,SH+1):
        h=i/SH; V.append(co+(no*(h*(1-.45*h))+d*h*h*.8)*L[:,None]); Hh.append(np.full(nv,h)); FF+=[[x+(i-1)*nv for x in f] for f in fv]
    m=bpy.data.meshes.new('fur'); m.from_pydata(np.concatenate(V).tolist(),[],FF); m.uv_layers.new(name='UVMap').data.foreach_set('uv',np.tile(luv,(SH,1)).ravel()); m.attributes.new('fur_h','FLOAT','POINT').data.foreach_set('value',np.concatenate(Hh)); m.materials.append(mat); m.normals_split_custom_set_from_vertices(np.tile(no,(SH,1)).tolist())
    fo=bpy.data.objects.new('fur',m); bpy.context.collection.objects.link(fo); fo.visible_shadow=False; body.evaluated_get(dg).to_mesh_clear()
code=code.replace('s.render.filepath=','bpy.context.view_layer.update(); shells(); s.render.filepath=')
exec(code)
