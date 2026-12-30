#!/usr/bin/env python3
"""Diagnostic only: same-frame, same-spp cinematic RT visibility/material A/B.
No input save. A fresh named instance is required; the authored quality is restored.
"""
import argparse,json,os,time,statistics
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--spp',type=int,default=8);p.add_argument('--fresh-disposable-instance',action='store_true');a=p.parse_args()
assert a.scene.is_file() and a.fresh_disposable_instance and os.environ.get('RAYTROPHI_IPC_INSTANCE')
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);path=D/'report.json';assert not path.exists()
r=RtIpc();c=r.call;out={'cases':{}};original={}
def save():path.write_text(json.dumps(out,indent=2),'utf8')
def show(names):
    now={g['name']:g['visible'] for g in c('hair.list')}
    for n in NAMES:
        if now[n]!=(n in names):c('hair.update',name=n,visible=n in names)
def fresh():
    c('project.new');c('project.open',path=str(a.scene.resolve()));pose(c,15);c('viewport.capture',enabled=False);c('viewport.set_shading',mode='rendered');c('render.set_denoiser',render_enabled=False)
    return {n:c('hair.get',name=n) for n in NAMES},digest(c)
def measure(label,names,kind=None):
    baseline,guide_before=fresh();assert all(x['visible'] for x in baseline.values());assert {n:[x['guide_count'],x['child_count']] for n,x in baseline.items()}==out['counts']
    show(names)
    if kind=='shadow':
        for n in names:c('hair.update',name=n,material_params={'selfShadow':0.0})
    if kind=='bounce':
        for n in names:c('hair.update',name=n,cinematic_bounces=0)
    guide_ready=digest(c);time.sleep(.25)
    c('render.set_gpu_timing',enabled=True)
    try:
        row=render(c,D/(label+'.png'),a.spp);timing=c('render.gpu_timing_stats')
    finally:c('render.set_gpu_timing',enabled=False)
    row['timing']=timing;row['visible']=list(names);row['materials']={n:{'selfShadow':c('hair.get',name=n)['material_params']['selfShadow'],'cinematic_bounces':c('hair.get',name=n)['cinematic_bounces']} for n in names}
    # Select the actual contiguous explicit render run, not earlier viewport samples.
    samples=timing.get('samples',[]);runs=[samples[i:i+a.spp] for i in range(len(samples)-a.spp+1) if [x['sample_index'] for x in samples[i:i+a.spp]]==list(range(a.spp))]
    measured=[x['gpu_ms'] for x in runs[-1]] if runs else []
    row['render_sample_gpu_ms']=measured;row['render_mean_gpu_ms']=statistics.mean(measured) if measured else None
    row['guide_before']=guide_before;row['guide_ready']=guide_ready;row['visible_guide_equal']=all(guide_before[n]==guide_ready[n] for n in names);row['guide_after']=digest(c);row['guide_unchanged_during_render']=row['guide_ready']==row['guide_after']
    out['cases'][label]=row;save();print(label,'wall',round(row['seconds'],3),'RT GPU mean',row['render_mean_gpu_ms'],'visible guides equal',row['visible_guide_equal'],flush=True)
try:
    original,initial=fresh();out['counts']={n:[x['guide_count'],x['child_count']] for n,x in original.items()};assert out['counts']['Sin1Coat']==[25000,975000]
    out['digest_before']=initial
    measure('full_A',NAMES);out['pipeline']=c('render.rt_pipeline_status');save()
    measure('coat_only',NAMES[:1]);measure('long_only',NAMES[1:]);measure('no_hair',[])
    if any(x['material_params']['selfShadow']>0.001 for x in original.values()):measure('diagnostic_shadow_off',NAMES,'shadow')
    if any(x['cinematic_bounces']>0 for x in original.values()):measure('diagnostic_legacy_bounce',NAMES,'bounce')
    measure('full_B_fresh',NAMES);out['digest_after']=out['cases']['full_B_fresh']['guide_ready'];out['fresh_full_digest_equal']=out['cases']['full_A']['guide_ready']==out['digest_after'];save()
except Exception as e:out['error']=repr(e);save();raise
finally:
    try:
        c('render.set_gpu_timing',enabled=False);c('timeline.pause');c('project.new')
    finally:r.close()
