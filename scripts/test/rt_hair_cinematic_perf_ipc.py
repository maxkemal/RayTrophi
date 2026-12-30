#!/usr/bin/env python3
"""Real cinematic Vulkan RT baseline/candidate, identical scene and still pose."""
import argparse,json,os,time
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,perf,render,digest,NAMES,ACTOR
from rt_hair_gpu_full_ipc import process_cpu
from rt_cinematic_character_ipc import DEFAULT,read_asset,hair_root_snapshot
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--spp',type=int,default=8);p.add_argument('--fresh-disposable-instance',action='store_true');a=p.parse_args()
assert a.scene.is_file() and a.fresh_disposable_instance and os.environ.get("RAYTROPHI_IPC_INSTANCE")
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);report=D/'report.json';assert not report.exists()
r=RtIpc();out={}
def c(method,**kw):
 for attempt in range(3):
  try:return r.call(method,**kw)
  except Exception as e:
   if "request cancelled before execution" not in str(e) or attempt==2:raise
   time.sleep(2)
def save():report.write_text(json.dumps(out,indent=2),'utf8')
try:
 c('project.open',path=str(a.scene.resolve()));time.sleep(2);pose(c,15);time.sleep(2)
 c('viewport.capture',enabled=False);c('viewport.set_shading',mode='rendered');time.sleep(2)
 c('render.set_denoiser',render_enabled=False)
 g={x['name']:x for x in c('hair.list')};out['counts']={n:[g[n]['guide_count'],g[n]['child_count']] for n in NAMES};assert out['counts']['Sin1Coat']==[25000,975000]
 out['before']=digest(c);out['still']=render(c,D/'still.png',a.spp);out['after']=digest(c);out['pipeline_after']=c('render.rt_pipeline_status');save()
 c('render.set_gpu_timing',enabled=True)
 c('timeline.set_frame',frame=0);c('timeline.play');time.sleep(.7);c('perf.reset')
 a0=c('timeline.transport');cpu0=process_cpu();t=time.monotonic();time.sleep(8);a1=c('timeline.transport');dt=time.monotonic()-t;cpu=process_cpu()-cpu0
 out['rt_play']={'transport_start':a0,'transport_end':a1,'seconds':dt,'authored_fps':(a1['frame']-a0['frame'])/dt,'process_cpu_percent':100*cpu/dt/os.cpu_count(),'perf':perf(c),'vram':c('perf.get_gpu_memory'),'gpu_timing':c('render.gpu_timing_stats')};save()
 c('timeline.pause');time.sleep(.4)
 out['held_frame']=c('rig.anatomy.get',character=ACTOR)['timeline_frame']
 out['roots']=[hair_root_snapshot(r,ACTOR,read_asset(DEFAULT.read_bytes()),n,'after_rt_play') for n in NAMES[1:]]
 out['held']=digest(c)
 out['held_render']=render(c,D/'held.png',a.spp);out['held_after']=digest(c);out['held_gpu_timing']=c('render.gpu_timing_stats');c('render.set_gpu_timing',enabled=False);save()
 print(json.dumps({'still_seconds':out['still']['seconds'],'rt_play':{k:v for k,v in out['rt_play'].items() if k!='perf'},'held_seconds':out['held_render']['seconds'],'still_guide_equal':out['before']==out['after'],'held_guide_equal':out['held']==out['held_after'],'roots':[q['pass'] for q in out['roots']]},indent=2),flush=True)
except Exception as e:out['error']=repr(e);save();raise
finally:
 try:c('timeline.pause');c('viewport.capture',enabled=False);c('project.new')
 finally:r.close()
