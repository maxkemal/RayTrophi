#!/usr/bin/env python3
"""Paused full/coat RT reference for quality-preserving shader A/B; no save."""
import argparse,json,os,statistics,shutil,hashlib,time
from pathlib import Path
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render,digest,NAMES
p=argparse.ArgumentParser();p.add_argument('scene',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--spp',type=int,default=8);p.add_argument('--baseline-spv',type=Path,required=True);p.add_argument('--candidate-spv',type=Path,required=True);p.add_argument('--isolated-shader-dir',type=Path,required=True);p.add_argument('--fresh-disposable-instance',action='store_true');a=p.parse_args();assert a.fresh_disposable_instance and os.environ.get('RAYTROPHI_IPC_INSTANCE') and a.scene.is_file()
shader_dir=a.isolated_shader_dir.resolve();assert shader_dir.name=='shaders' and shader_dir.parent.name=='shader_runtime';active=shader_dir/'hair_intersection.spv';assert active.is_file() and a.baseline_spv.is_file() and a.candidate_spv.is_file();assert active.resolve()!=a.baseline_spv.resolve() and active.resolve()!=a.candidate_spv.resolve()
D=a.output.resolve();D.mkdir(parents=True,exist_ok=True);path=D/'report.json';assert not path.exists();r=RtIpc();out={'runs':{}}
def c(method,**kw):
    for attempt in range(3):
        try:return r.call(method,**kw)
        except Exception as e:
            if 'request cancelled before execution' not in str(e) or attempt==2:raise
            time.sleep(2)
def save():path.write_text(json.dumps(out,indent=2),'utf8')
def run(label):
    before=digest(c);c('render.set_gpu_timing',enabled=True)
    try:row=render(c,D/(label+'.png'),a.spp);timing=c('render.gpu_timing_stats')
    finally:c('render.set_gpu_timing',enabled=False)
    samples=timing.get('samples',[]);runs=[samples[i:i+a.spp] for i in range(len(samples)-a.spp+1) if [x['sample_index'] for x in samples[i:i+a.spp]]==list(range(a.spp))];trace=[x['gpu_ms'] for x in runs[-1]] if runs else []
    row['sample_gpu_ms']=trace;row['mean_gpu_ms']=statistics.mean(trace) if trace else None;row['guide_before']=before;row['guide_after']=digest(c);assert row['frame']==15 and row['guide_before']==row['guide_after'];out['runs'][label]=row;save();print(label,row['mean_gpu_ms'],row['seconds'],flush=True)
def variant(label,spv):
    c('project.new');shutil.copyfile(spv,active)
    c('project.open',path=str(a.scene.resolve()));time.sleep(1);c('viewport.set_shading',mode='material');pose(c,15)
    # Freeze the guide pose for optical A/B, not an animation performance test.
    # Dynamics are disabled only in this disposable project, before evaluating
    # the same authored pose; all density and optical settings are untouched.
    for n in NAMES[1:]:c('hair.update',name=n,use_dynamics=False)
    pose(c,15);c('viewport.capture',enabled=False);c('viewport.set_shading',mode='rendered');c('render.set_denoiser',render_enabled=False)
    settings={n:{'guide_count':g['guide_count'],'child_count':g['child_count'],'cinematic_bounces':g['cinematic_bounces'],'selfShadow':g['material_params']['selfShadow']} for n in NAMES for g in [c('hair.get',name=n)]};assert all(v['cinematic_bounces']==3 and v['selfShadow']==1 for v in settings.values())
    out.setdefault('variants',{})[label]={'settings':settings,'spv_sha':hashlib.sha256(active.read_bytes()).hexdigest(),'initial_guides':digest(c)}
    run(label+'_full_A');out['variants'][label]['pipeline']=c('render.rt_pipeline_status');save();run(label+'_full_B')
    for n in NAMES[1:]:c('hair.update',name=n,visible=False)
    run(label+'_coat_A');run(label+'_coat_B');save()
try:
    variant('reference',a.baseline_spv);variant('candidate',a.candidate_spv);variant('reference_repeat',a.baseline_spv)
    ref=out['variants']['reference']['initial_guides'];out['fixed_guide_equal']=all(v['initial_guides']==ref for v in out['variants'].values());out['settings_equal']=all(v['settings']==out['variants']['reference']['settings'] for v in out['variants'].values());save()
except Exception as e:out['error']=repr(e);save();raise
finally:
    try:c('render.set_gpu_timing',enabled=False);c('timeline.pause');c('project.new')
    finally:shutil.copyfile(a.baseline_spv,active);r.close()
