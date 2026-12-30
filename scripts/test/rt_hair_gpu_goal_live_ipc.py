#!/usr/bin/env python3
"""Catch the real RayFusion guide goal location, not just CPU guides or the
isolated shader. Named disposable Studio only, original RTP never saved.
Canonical white-LDR hair fixture: same paused frame, same guide digest,
bright-hair mask location before (GPU gather) and after CPU mode switch.
Requires optional RAYTROPHI_HAIR_GATHER_VERIFY path for actual GPU sample log.
"""
import argparse,base64,json,os,re,time
from pathlib import Path
import numpy as np
from PIL import Image
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import ACTOR,pose,perf,digest

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True)
p.add_argument('--fresh-disposable-instance',action='store_true',required=True);a=p.parse_args()
assert os.getenv('RAYTROPHI_IPC_INSTANCE') and a.scene.is_file()
D=a.output.resolve();assert D.is_dir() and not (D/'report.json').exists()
r=RtIpc();out={}
def c(method,**kw):
    for attempt in range(3):
        try:return r.call(method,**kw)
        except Exception as exc:
            if 'request cancelled before execution' not in str(exc) or attempt==2:raise
            time.sleep(2)

def save(): (D/'report.json').write_text(json.dumps(out,indent=2),'utf8')
def shot(name):
    x=c('viewport.get_screenshot')['image_base64'].split(',')[-1]
    path=D/(name+'.jpg');assert not path.exists();path.write_bytes(base64.b64decode(x))
    with Image.open(path) as im: im.verify()
    st=c('rig.anatomy.get',character=ACTOR)
    out[name]={'pose':st['pose_source'],'frame':st['timeline_frame'],'timeline':c('timeline.transport'),'camera':c('camera.get'),'present':c('viewport.get_presentation_status'),'perf':perf(c)}
    save()
try:
    c('project.open',path=str(a.scene.resolve()));time.sleep(2);pose(c,15);time.sleep(2)
    c('viewport.set_shading',mode='material');time.sleep(2);c('viewport.set_presentation_tier',tier='hybrid_rayfusion_rt');c('viewport.set_preview_lighting',preset='scene');c('viewport.capture',enabled=True)
    time.sleep(1);shot('paused_cpu')
    c('perf.reset');c('timeline.play');time.sleep(3);shot('animated_gpu1');time.sleep(1);shot('animated_gpu2')
    c('timeline.pause');time.sleep(.35);shot('held_gpu');out['guides_held']=digest(c)
    c('viewport.set_shading',mode='rendered');time.sleep(.4);c('viewport.set_shading',mode='material');time.sleep(1);shot('held_cpu_mode_switch')
    out['guides_after']=digest(c)
    g,q=out['held_gpu'],out['held_cpu_mode_switch']
    x,y=(np.asarray(Image.open(D/(n+'.jpg')).convert('RGB'),np.int16) for n in ['held_gpu','held_cpu_mode_switch'])
    assert x.shape==y.shape
    # On canonical C LDR preview these are the white mane, forelock, tail
    # and pale short-coat pixels, not the grey floor or bay skin.
    masks=[np.min(z,axis=2)>210 for z in [x,y]]
    union=np.count_nonzero(masks[0]|masks[1]);intersection=np.count_nonzero(masks[0]&masks[1])
    counts=[int(np.count_nonzero(z)) for z in masks]
    cen=[np.argwhere(z).mean(0).tolist() if n else [float('nan')]*2 for z,n in zip(masks,counts)]
    out['visual']={'bright_counts':counts,'iou':intersection/max(1,union),'centroids_yx':cen,'centroid_error_px':float(np.linalg.norm(np.asarray(cen[0])-cen[1])),'mae_rgb8':float(np.abs(x-y).mean())}
    readback_path=os.getenv('RAYTROPHI_HAIR_GATHER_VERIFY')
    errors=[]
    if readback_path and Path(readback_path).is_file():
        for line in Path(readback_path).read_text().splitlines():
            m=re.match(r'^\d+ CPU ([^ ]+) GPU ([^ ]+) corner ([^ ]+) src ([^ ]+)',line)
            if m:
                cv,gv=[np.asarray([float(k) for k in m.group(i).split(',')]) for i in (1,2)]
                errors.append(float(np.linalg.norm(cv-gv)*1000))
    out['gpu_readback']={'samples':len(errors),'max_mm':max(errors) if errors else None}
    goal_path=os.getenv('RAYTROPHI_HAIR_GOAL_VERIFY');goal_samples=[]
    if goal_path and Path(goal_path).is_file():
        for line in Path(goal_path).read_text().splitlines():
            m=re.fullmatch(r'goal (\d+) count (\d+) samples (\d+) max_mm (.+)',line)
            if m:goal_samples.append({'count':int(m[2]),'samples':int(m[3]),'max_mm':float(m[4])})
    out['goal_readback']=goal_samples
    out['gates']={'held_frame':g['frame']==q['frame'] and not g['timeline']['playing'] and not q['timeline']['playing'],'same_guides':out['guides_held']==out['guides_after'],
                  'gpu_gather_used':g['perf'].get('render.hair.raster_gpu_skin_gather',{}).get('count',0)>0,
                  'visual_location':min(counts)>1000 and out['visual']['iou']>=.8 and out['visual']['centroid_error_px']<20,
                  'actual_gather_roots':not readback_path or (len(errors)>=24 and np.isfinite(errors).all() and max(errors)<=.3),
                  'actual_goal_dispatch':g['perf'].get('render.hair.raster_gpu_guide_goal',{}).get('count',0)>0,
                  'goal_readback_or_deferred':(len(goal_samples)>=2 and all(z['count']==25000 and z['samples']>=96 and np.isfinite(z['max_mm']) and z['max_mm']<=.03 for z in goal_samples)) if goal_path else g['perf'].get('sim.hair.gpu_goal_defer',{}).get('count',0)>0}
    if not goal_path:
        active=out['animated_gpu2']['perf'];out['gates']['resident_during_playback']=active.get('sim.hair.gpu_goal_materialize',{}).get('count',0)==0 and active.get('sim.hair.gpu_goal_duplicate_skip',{}).get('count',0)>0
    save();print(json.dumps({'gates':out['gates'],'visual':out['visual'],'gpu_readback':out['gpu_readback']},indent=2),flush=True)
    assert all(out['gates'].values()),out['gates']
except Exception as e:
    out['error']=repr(e);save();raise
finally:
    try:c('timeline.pause');c('viewport.capture',enabled=False);c('project.new')
    finally:r.close()
