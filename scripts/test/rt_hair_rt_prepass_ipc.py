#!/usr/bin/env python3
"""RT2: GPU prepass timestamps plus fixed-pose coat material isolation.
Only a fresh disposable named Studio. The original project is never saved.
"""
import argparse,json,os,time,statistics
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render,digest,perf,NAMES,ACTOR
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--spp',type=int,default=8);p.add_argument('--fresh-disposable-instance',action='store_true');a=p.parse_args()
assert a.fresh_disposable_instance and os.environ.get('RAYTROPHI_IPC_INSTANCE') and a.scene.is_file()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);path=D/'report.json';assert not path.exists();out={'coat':{},'play':{}};r=RtIpc();c=r.call
coat=NAMES[0]
def save():path.write_text(json.dumps(out,indent=2),'utf8')
def show(names):
    now={g['name']:g['visible'] for g in c('hair.list')}
    for n in NAMES:
        if now[n]!=(n in names):c('hair.update',name=n,visible=n in names)
def still(label):
    before=digest(c);c('render.set_gpu_timing',enabled=True)
    try:row=render(c,D/(label+'.png'),a.spp);timing=c('render.gpu_timing_stats')
    finally:c('render.set_gpu_timing',enabled=False)
    samples=timing.get('samples',[]);runs=[samples[i:i+a.spp] for i in range(len(samples)-a.spp+1) if [x['sample_index'] for x in samples[i:i+a.spp]]==list(range(a.spp))];trace=[x['gpu_ms'] for x in runs[-1]] if runs else []
    row['sample_gpu_ms']=trace;row['mean_gpu_ms']=statistics.mean(trace) if trace else None;row['digest_before']=before;row['digest_after']=digest(c);row['coat_stable']=before[coat]==row['digest_after'][coat];assert row['frame']==15;out['coat'][label]=row;save();print(label,row['mean_gpu_ms'],row['seconds'],'stable',row['coat_stable'],flush=True)
def play(label,names):
    show(names);c('timeline.pause');c('timeline.set_frame',frame=0);c('timeline.play');time.sleep(.8);c('perf.reset');c('render.set_gpu_timing',enabled=True)
    try:
        start=c('timeline.transport');t=time.monotonic();time.sleep(5);end=c('timeline.transport');elapsed=time.monotonic()-t;p=perf(c);timing=c('render.gpu_timing_stats')
    finally:c('timeline.pause');c('render.set_gpu_timing',enabled=False)
    out['play'][label]={'start':start,'end':end,'seconds':elapsed,'pose_per_s':(end['frame']-start['frame'])/elapsed,'perf':p,'trace':timing,'vram':c('perf.get_gpu_memory')};save();print(label,'pose/s',out['play'][label]['pose_per_s'],flush=True)
try:
    c('project.open',path=str(a.scene.resolve()));pose(c,15);c('viewport.capture',enabled=False);c('viewport.set_shading',mode='rendered');c('render.set_denoiser',render_enabled=False)
    orig={n:c('hair.get',name=n) for n in NAMES};out['counts']={n:[g['guide_count'],g['child_count']] for n,g in orig.items()};assert out['counts'][coat]==[25000,975000]
    show([coat]);still('coat_A');out['pipeline']=c('render.rt_pipeline_status');save()
    baseline=orig[coat];bounces=baseline['cinematic_bounces'];shadow=baseline['material_params']['selfShadow'];assert bounces==3 and shadow==1
    c('hair.update',name=coat,cinematic_bounces=0);still('coat_bounce0_diagnostic');c('hair.update',name=coat,cinematic_bounces=bounces)
    c('hair.update',name=coat,material_params={'selfShadow':0.0});still('coat_shadow0_diagnostic');c('hair.update',name=coat,material_params={'selfShadow':shadow})
    still('coat_B_restored');out['same_coat_all'] = all(x['digest_before'][coat]==out['coat']['coat_A']['digest_before'][coat] and x['coat_stable'] for x in out['coat'].values());out['coat_restored']=c('hair.get',name=coat)['material_params']==baseline['material_params'] and c('hair.get',name=coat)['cinematic_bounces']==bounces;assert out['coat_restored'];save()
    play('full',NAMES);play('coat',NAMES[:1]);play('long',NAMES[1:]);play('full_repeat',NAMES);save()
except Exception as e:out['error']=repr(e);save();raise
finally:
    try:c('render.set_gpu_timing',enabled=False);c('timeline.pause');c('project.new')
    finally:r.close()
