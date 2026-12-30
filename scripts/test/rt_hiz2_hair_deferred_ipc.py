#!/usr/bin/env python3
"""HIZ-2 acceptance on NEW Studio only; no changes to original RTP.
Use a fresh private named Vulkan Studio, matching RAYTROPHI_IPC_INSTANCE.
The report deliberately fails if 30 FPS, no RT upload during Material,
root accuracy, cold fallback, first RT publication or image parity fail.
"""
import argparse,hashlib,json,os,time,struct
from pathlib import Path
import numpy as np
from PIL import Image
from rt_ipc import RtIpc
from rt_cinematic_character_ipc import DEFAULT,read_asset,hair_root_snapshot
ACTOR='Sin1Horse'
NAMES=('Sin1Coat','Sin1Mane','Sin1Forelock','Sin1Tail')
def pose(c,frame):
    c('timeline.pause');c('rig.set_mode',mode='scene')
    c('rig.set_mode',mode='pose',character=ACTOR)
    c('rig.select_pose_clip',character=ACTOR,clip='Sin1Gallop')
    c('rig.set_mode',mode='scene');c('rig.set_pose_view',character=ACTOR,mode='animated')
    c('timeline.set_frame',frame=frame)
def perf(c):return {x['name']:x for x in c('perf.list')}
def count(p,name):return p.get(name,{}).get('count',0)
def digest(c):
    out={}
    for name in NAMES:
        got=c('hair.get',name=name,include_strands=True)
        raw=b''.join(struct.pack('<fff',*p) for s in got['strands'] for p in s['points'])
        out[name]={'guide_count':got['guide_count'],'read_guides':len(got['strands']),'sha256':hashlib.sha256(raw).hexdigest()}
    return out
def render(c,path,spp):
    assert not path.exists(),path
    c('perf.reset');t=time.monotonic();c('render.start',output_path=str(path),spp=spp);peak=0
    while True:
        z=c('render.status');v=c('perf.get_gpu_memory');peak=max(peak,v['vram_usage_bytes'])
        if z['state']=='completed':break
        if z['state'] in ('failed','error','cancelled') or time.monotonic()-t>900:raise RuntimeError(z)
        time.sleep(.4)
    assert z['current_samples']>=spp
    with Image.open(path) as im:im.verify()
    return {'seconds':time.monotonic()-t,'peak_vram_bytes':peak,'perf':perf(c),'frame':c('rig.anatomy.get',character=ACTOR)['timeline_frame'],'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
def run(r,args,out):
    c=r.call;asset=read_asset(DEFAULT.read_bytes())
    c('project.open',path=str(args.scene.resolve()));pose(c,15)
    c('viewport.set_shading',mode='material');c('viewport.set_presentation_tier',tier='fast_raster')
    c('viewport.capture',enabled=True)
    g={x['name']:x for x in c('hair.list')};assert set(g)==set(NAMES),list(g)
    counts={n:[g[n]['guide_count'],g[n]['child_count']] for n in NAMES}
    assert counts['Sin1Coat']==[25000,975000] and sum(sum(counts[n]) for n in NAMES[1:])==111872,counts
    assert all(g[n]['visible'] for n in NAMES),g
    out['counts']=counts;out['runs']=[]
    for i in range(2):
        c('timeline.pause');c('timeline.set_frame',frame=0);c('timeline.play');time.sleep(.8)
        c('perf.reset');a=c('timeline.transport');f=c('viewport.frame_telemetry')['frames_submitted'];t=time.monotonic()
        time.sleep(4)
        e=c('viewport.frame_telemetry')['frames_submitted'];dt=time.monotonic()-t;b=c('timeline.transport')
        p=perf(c);state=c('rig.anatomy.get',character=ACTOR)
        out['runs'].append({'submitted':e-f,'seconds':dt,'fps':(e-f)/dt,'transport_start':a,'transport_end':b,'pose':state['pose_source'],'perf':p,'vram':c('perf.get_gpu_memory')})
        c('timeline.pause')
    out['roots']=[hair_root_snapshot(r,ACTOR,asset,n,'after_playback') for n in NAMES[1:]]
    held=c('rig.anatomy.get',character=ACTOR)['timeline_frame'];out['held_frame']=held
    c('viewport.capture',enabled=False);c('render.set_denoiser',render_enabled=False)
    # Preserve the actually played, paused state for a clean project-open
    # reference: no modification of the input scene, no visual data filtering.
    snapshot=args.output/'held_snapshot.rtp';assert not snapshot.exists()
    c('project.save',path=str(snapshot.resolve()));out['guides_before']=digest(c)
    out['first']=render(c,args.output/'first_after_material.png',args.spp);out['guides_after']=digest(c)
    # Fresh project lifecycle and same authored timeline pose. If simulation
    # history differs on reload, expose the guide mismatch, not a false pass.
    c('project.new');c('project.open',path=str(snapshot.resolve()))
    c('viewport.set_shading',mode='rendered');pose(c,held);c('render.set_denoiser',render_enabled=False)
    out['fresh']=render(c,args.output/'fresh_same_frame.png',args.spp);out['guides_fresh']=digest(c)
    a=np.asarray(Image.open(args.output/'first_after_material.png').convert('RGB'),dtype=np.int16)
    b=np.asarray(Image.open(args.output/'fresh_same_frame.png').convert('RGB'),dtype=np.int16)
    assert a.shape==b.shape
    diff=np.abs(a-b);out['image_diff']={'pixel_equal':bool(np.array_equal(a,b)),'mean_abs_8bit':float(diff.mean()),'p99_8bit':float(np.percentile(diff,99)),'changed_pixels':int(np.count_nonzero(np.any(diff,axis=2)))}
    out['gates']={
      'full_fur_fps_30':all(q['fps']>=30 and q['pose']=='authored_clip' and q['transport_start']['playing'] and q['transport_end']['playing'] and q['transport_start']['frame']!=q['transport_end']['frame'] for q in out['runs']),
      'material_rt_deferred':all(count(q['perf'],'render.hair.rt_upload')==0 and count(q['perf'],'render.hair.rt_deferred')>0 for q in out['runs']),
      'gpu_raster_no_cpu_lines':all(count(q['perf'],'render.hair.raster_gpu_dispatch')>0 and count(q['perf'],'render.hair.raster_transfer')==0 for q in out['runs']),
      'saved_shape_no_fallback':all(count(q['perf'],'accel.vulkan_shape.fallback')==0 and count(q['perf'],'accel.vulkan_shape.static_upload')==0 for q in out['runs']),
      'root_error':all(q['pass'] for q in out['roots']),
      'first_rt_publish_once':count(out['first']['perf'],'render.hair.rt_upload')==1,
      'same_frame':held==out['first']['frame']==out['fresh']['frame'],
      'same_guides':out['guides_before']==out['guides_after']==out['guides_fresh'],
      'same_pixels':out['image_diff']['pixel_equal'],
      'memory_6GB':max([out['first']['peak_vram_bytes'],out['fresh']['peak_vram_bytes']]+[q['vram']['vram_usage_bytes'] for q in out['runs']])<=6_000_000_000,
    }
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--spp',type=int,default=32);p.add_argument('--fresh-disposable-instance',action='store_true')
    args=p.parse_args();assert args.fresh_disposable_instance and os.environ.get('RAYTROPHI_IPC_INSTANCE') and args.scene.is_file()
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=True);report=args.output/'report.json';assert not report.exists()
    r=RtIpc();out={}
    try:run(r,args,out)
    except Exception as exc:out['error']=repr(exc);raise
    finally:
        report.write_text(json.dumps(out,indent=2),'utf8')
        try:r.call('timeline.pause');r.call('viewport.capture',enabled=False);r.call('project.new')
        finally:r.close()
    print(json.dumps(out.get('gates'),indent=2));assert all(out['gates'].values()),report
