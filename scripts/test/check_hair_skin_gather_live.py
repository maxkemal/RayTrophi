#!/usr/bin/env python3
"""Check the new direct-GPU data route independently of still-open HIZ3 FPS/physics gates.
Use report produced by rt_hiz3_full_fur_ipc.py on a private Studio.
This is a route/counter gate, NOT visual acceptance: pair with
rt_hair_skin_gather_visual_ipc.py and actual GPU root readback."""
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('report',type=Path);a=p.parse_args()
j=json.loads(a.report.read_text('utf8'));assert 'error' not in j
def n(v,key):return v['perf'].get(key,{}).get('count',0)
def avg(v,key):return v['perf'].get(key,{}).get('total_ms',0)/max(1,v['perf_frames'])
all_full=j['full'];assert len(all_full)==4
def accepted(v):
    gather=n(v,'render.hair.raster_gpu_skin_gather')
    return gather>0 and gather==n(v,'render.hair.raster_gpu_dispatch') and n(v,'hair.surface.mesh_pose_demand')>0 and n(v,'hair.surface.mesh_pose_promote')==0 and n(v,'render.hair.raster_gpu_cold')==n(v,'render.hair.raster_gpu_fallback')==n(v,'render.hair.raster_transfer')==0
gates={'all_full_gather':all(accepted(v) for v in all_full),'hidden_no_gather_or_demand':n(j['hidden'],'render.hair.raster_gpu_skin_gather')==n(j['hidden'],'hair.surface.mesh_pose_demand')==0,'reappeared_gather':accepted(j['reappeared']),
       'all_root_samples':all(r['pass'] for r in j['roots']),'fixed_density':sum(sum(v) for v in j['counts'].values())==1111872}
for v in all_full:
 print(v['capture'],'FPS',round(v['fps'],2),'gather/dispatch',n(v,'render.hair.raster_gpu_skin_gather'),n(v,'render.hair.raster_gpu_dispatch'),'CPU demand ms',round(avg(v,'hair.surface.mesh_pose_demand'),3),'tuple ms',round(avg(v,'hair.surface.mesh_pose_tuples'),3))
print(json.dumps(gates,indent=2))
assert all(gates.values()),gates
