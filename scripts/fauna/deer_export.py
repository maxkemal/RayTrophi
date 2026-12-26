# Fur length (metres) goes to the second UV set, then one GLB with every clip.
import bpy,sys
rig=bpy.data.objects['Deer']; body=bpy.data.objects['DeerBody']; me=body.data
ng={g.index:g.name for g in body.vertex_groups}
def base(n):
    if n.startswith('Neck') and not n.startswith('NeckFix'): return .042
    if n in('Chest','NeckFix1','NeckFix2','ChestL','ChestR'): return .026
    if n.startswith('Tail'): return .035
    if n.startswith(('Pelvis','Spine')): return .015
    if 'Collarbone' in n: return .018
    if n in('LegFL1','LegFR1','LegBL1','LegBR1'): return .014
    if n in('LegFL2','LegFR2','LegBL2','LegBR2'): return .007
    if n in('LegFL3','LegFR3','LegBL3','LegBR3'): return .004
    if n.startswith('Ear') or n=='Head': return .008
    return 0.
ln=[sum(base(ng[g.group])*g.weight for g in v.groups) for v in me.vertices]
skin=next(i for i,m in enumerate(me.materials) if m.name=='Deer_M')
uv=me.uv_layers.new(name='Fur')
for p in me.polygons:
    for l in p.loop_indices: uv.data[l].uv=(ln[me.loops[l].vertex_index] if p.material_index==skin else 0,0)
me.uv_layers.active=me.uv_layers['UVMap']
for i in bpy.data.images:
    if i.size[0]>=2048: i.scale(2048,2048)
bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); body.select_set(True)
bpy.ops.export_scene.gltf(filepath=sys.argv[-1],export_format='GLB',use_selection=True,export_animation_mode='ACTIONS',export_yup=True,export_image_format='AUTO',export_force_sampling=True,export_optimize_animation_size=True,export_all_influences=False,export_tangents=False)
