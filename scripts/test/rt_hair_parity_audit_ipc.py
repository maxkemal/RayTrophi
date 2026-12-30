#!/usr/bin/env python3
"""Post-HIZ3 diagnostic, existing named disposable Studio only.
No input saves, no density changes, no acceptance extrapolation from hidden/off cases.
"""
import argparse,base64,json,os,time,subprocess,threading
from pathlib import Path
from PIL import Image
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import ACTOR,NAMES,pose,perf,count,digest,render
from rt_hiz3_full_fur_ipc import measure,validate_grooms

def observe(c):
    return {n:c('hair.get',name=n) for n in NAMES}
def show(c,names):
    for n in NAMES:
        c('hair.update',name=n,visible=n in names)
def set_mode(c,tier,shading='material'):
    c('viewport.set_shading',mode=shading)
    c('viewport.set_presentation_tier',tier=tier)
    if shading=='material':c('viewport.set_preview_lighting',preset='scene')
    return c('viewport.get_presentation_status')

def save(out,folder):
    (folder/'report.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),'utf8')

def sample(c,folder,label,exposure):
    c('post.set_exposure',exposure=exposure)
    c('viewport.capture',enabled=True)
    a=c('viewport.frame_telemetry')['frames_submitted']
    deadline=time.monotonic()+45
    while time.monotonic()<deadline:
        if c('viewport.frame_telemetry')['frames_submitted']>=a+4:break
        time.sleep(.2)
    else:raise RuntimeError('no fresh viewport frames')
    stat=c('viewport.status')
    shot=c('viewport.get_screenshot')['image_base64'].split(',')[-1]
    path=folder/(label+'.jpg')
    assert not path.exists()
    path.write_bytes(base64.b64decode(shot))
    with Image.open(path) as im:
        im.verify()
    return {'file':path.name,'status':stat,'presentation':c('viewport.get_presentation_status'),
            'preview':c('viewport.preview_lighting'),'post':c('post.get'),'exposure':c('post.get_exposure'),
            'probe':c('render.probe'),'frame':c('rig.anatomy.get',character=ACTOR)['timeline_frame'],
            'vram':c('perf.get_gpu_memory')}

def performance(r,a,out):
    c=r.call;folder=a.output
    c('project.open',path=str(a.gallop.resolve()));pose(c,15)
    set_mode(c,'fast_raster');c('viewport.capture',enabled=False)
    out['counts']=validate_grooms(c)
    out['initial_grooms']=observe(c);out['performance']={}
    for label,visible,mode in [
        ('full_a',NAMES,'fast_raster'),('coat_only',NAMES[:1],'fast_raster'),
        ('long_only',NAMES[1:],'fast_raster'),('hidden',(),'fast_raster'),
        ('full_b',NAMES,'fast_raster'),('hybrid_full',NAMES,'hybrid_rayfusion_rt')]:
        show(c,visible);set_mode(c,mode)
        result=measure(c,False,a.seconds)
        result['visible']=list(visible);result['presentation']=c('viewport.get_presentation_status')
        result['counts']={g['name']:[g['guide_count'],g['child_count']] for g in c('hair.list')}
        assert result['counts']==out['counts']
        out['performance'][label]=result;save(out,folder)
        print(label,round(result['fps'],3),'fps',flush=True)
    set_mode(c,'fast_raster')
    for n in NAMES:c('hair.update',name=n,use_dynamics=False)
    result=measure(c,False,a.seconds);result['presentation']=c('viewport.get_presentation_status')
    result['counts']={g['name']:[g['guide_count'],g['child_count']] for g in c('hair.list')}
    assert result['counts']==out['counts']
    out['performance']['all_dynamics_off']=result;save(out,folder)
    print('all_dynamics_off',round(result['fps'],3),'fps',flush=True)
    c('project.new')

def pcie(r,a,out):
    """Actual device-wide PCIe counters; 1s samples, not per-application counters.
    Independent run on the old/new exe. Thread only queries nvidia-smi, no IPC.
    """
    c=r.call;folder=a.output
    c('project.open',path=str(a.gallop.resolve()));pose(c,15);set_mode(c,'fast_raster')
    out['counts']=validate_grooms(c);out['pcie']={}
    for label,visible in [('full',NAMES),('hidden',()),('long_only',NAMES[1:]),('coat_only',NAMES[:1]),('full_repeat',NAMES)]:
        show(c,visible)
        # Start actual submissions; nvidia-smi captures device-wide PCIe traffic
        # while this same 4+ second animation window advances.
        stop=threading.Event();rows=[]
        def poll():
            while not stop.is_set():
                now=time.monotonic()
                pr=subprocess.run(['nvidia-smi','dmon','-s','t','-c','1'],capture_output=True,text=True)
                link=subprocess.run(['nvidia-smi','--query-gpu=pcie.link.gen.current,pcie.link.width.current,utilization.gpu,utilization.memory','--format=csv,noheader,nounits'],capture_output=True,text=True)
                rows.append({'t':now,'rx_tx_raw':pr.stdout,'rc':pr.returncode,'link_raw':link.stdout,'link_rc':link.returncode})
                stop.wait(max(0,1.0-(time.monotonic()-now)))
        th=threading.Thread(target=poll,daemon=True);th.start()
        try:
            result=measure(c,False,a.seconds)
        finally:stop.set();th.join(timeout=5)
        result['pcie_samples']=rows;result['visible']=list(visible)
        result['counts']={g['name']:[g['guide_count'],g['child_count']] for g in c('hair.list')}
        assert result['counts']==out['counts']
        out['pcie'][label]=result;save(out,folder)
        print('pcie',label,round(result['fps'],3),'fps',len(rows),'samples',flush=True)
    c('project.new')

def parity(r,a,out):
    c=r.call;folder=a.output
    c('project.open',path=str(a.head.resolve()));c('timeline.pause')
    out['head_pose']=c('rig.anatomy.get',character=ACTOR)
    # The saved head fixture is a rest view, not an editable gallop clip.
    out['head_camera']=c('camera.get');out['head_world']=c('world.get')
    out['head_grooms']=observe(c);out['head_digest_initial']=digest(c)
    c('post.configure_exposure',settings={'mode':'manual','ev':0.0,'locked':False})
    c('render.set_denoiser',render_enabled=False)
    out['captures']={}
    for mode in ['fast_raster','hybrid_rayfusion_rt']:
        set_mode(c,mode)
        for visible in [True,False]:
            show(c,NAMES if visible else ())
            for e in [1.0,.25]:
                label=mode+('_hair' if visible else '_bare')+('_gain1' if e==1 else '_gain025')
                out['captures'][label]=sample(c,folder,label,e);save(out,folder)
                print(label,flush=True)
    show(c,NAMES);c('viewport.capture',enabled=False)
    set_mode(c,'full_vulkan_rt','rendered')
    out['head_digest_before_rt']=digest(c)
    for visible in [True,False]:
        show(c,NAMES if visible else ())
        for e in [1.0,.25]:
            c('post.set_exposure',exposure=e)
            label='rt'+('_hair' if visible else '_bare')+('_gain1' if e==1 else '_gain025')
            out['captures'][label]=render(c,folder/(label+'.png'),a.spp)
            out['captures'][label].update(file=label+'.png',post=c('post.get'),exposure=c('post.get_exposure'),presentation=c('viewport.get_presentation_status'))
            save(out,folder);print(label,flush=True)
    show(c,NAMES);out['head_digest_after_rt']=digest(c);save(out,folder)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gallop',type=Path);p.add_argument('head',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=4)
    p.add_argument('--spp',type=int,default=32);p.add_argument('--fresh-disposable-instance',action='store_true',required=True)
    p.add_argument('--phase',choices=['performance','parity','both','pcie'],default='both')
    a=p.parse_args();assert os.getenv('RAYTROPHI_IPC_INSTANCE') and a.gallop.is_file() and a.head.is_file()
    a.output=a.output.resolve();assert a.output.is_dir() and not (a.output/'report.json').exists()
    r=RtIpc();out={}
    try:
        if a.phase in ('performance','both'):performance(r,a,out)
        if a.phase in ('parity','both'):parity(r,a,out)
        if a.phase=='pcie':pcie(r,a,out)
    except Exception as exc:out['error']=repr(exc);raise
    finally:
        save(out,a.output)
        try:
            r.call('timeline.pause');r.call('viewport.capture',enabled=False);r.call('project.new')
        finally:r.close()
