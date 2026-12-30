"""Cold-process regression: saved C gallop direct to Material, no prior RT render.
Start a freshly launched unused private Studio (RAYTROPHI_IPC_INSTANCE must
match). This opens a project and ends with project.new, never saves the fixture.
"""
import argparse
import json
import os
import time
from pathlib import Path
from rt_ipc import RtIpc

def run(r, scene):
    c=r.call
    c('project.open',path=str(scene.resolve()));c('timeline.pause')
    actor='Sin1Horse';c('rig.set_mode',mode='scene')
    c('rig.set_mode',mode='pose',character=actor)
    c('rig.select_pose_clip',character=actor,clip='Sin1Gallop')
    c('rig.set_mode',mode='scene');c('rig.set_pose_view',character=actor,mode='animated')
    c('viewport.set_shading',mode='material')
    c('viewport.set_presentation_tier',tier='fast_raster')
    c('viewport.capture',enabled=True);c('timeline.set_frame',frame=15);c('timeline.play')
    def window(minimum):
        first=c('viewport.frame_telemetry')['frames_submitted'];deadline=time.monotonic()+70
        while time.monotonic()<deadline:
            time.sleep(.25)
            now=c('viewport.frame_telemetry')['frames_submitted']
            if now-first>=minimum:return now-first
        raise RuntimeError('No submitted frames')
    window(3);c('perf.reset');start=c('timeline.transport')['frame'];draws=window(6)
    end=c('timeline.transport')['frame']
    stats={x['name']:x for x in c('perf.list') if x['name'].startswith('accel.vulkan_shape.')}
    transport=c('rig.anatomy.get',character=actor);c('timeline.pause')
    result={'submitted':draws,'first':start,'last':end,'pose':transport['pose_source'],'shape':stats}
    print(json.dumps(result,indent=2))
    assert end!=start and result['pose']=='authored_clip',result
    for name in ('prepare','record'):assert stats['accel.vulkan_shape.'+name]['count']>0,result
    for name in ('fallback','static_upload'):assert stats.get('accel.vulkan_shape.'+name,{}).get('count',0)==0,result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene',type=Path);p.add_argument('--fresh-disposable-instance',action='store_true')
    args=p.parse_args()
    if not (args.fresh_disposable_instance and os.environ.get('RAYTROPHI_IPC_INSTANCE') and args.scene.is_file()):
        p.error('Use an explicit scene and fresh named disposable Studio; no prior render')
    r=RtIpc()
    try:run(r,args.scene)
    finally:
        try:r.call('timeline.pause');r.call('viewport.capture',enabled=False);r.call('project.new')
        finally:r.close()
