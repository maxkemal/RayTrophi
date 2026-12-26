import bpy,sys
rig=bpy.data.objects['Deer']; body=next(o for o in bpy.data.objects if o.type=='MESH' and 'Fur' in o.data.uv_layers); rig.name=body.name.replace('Body','')
bpy.ops.object.select_all(action='DESELECT'); rig.select_set(True); body.select_set(True)
bpy.ops.export_scene.gltf(filepath=sys.argv[-1],export_format='GLB',use_selection=True,export_animation_mode='ACTIONS',export_yup=True,export_image_format='AUTO',export_force_sampling=True,export_optimize_animation_size=True,export_all_influences=False,export_tangents=False)
