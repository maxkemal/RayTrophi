#!/usr/bin/env python3
"""HIZ-3/6: cold Material→RT sky versus same-process project.new→reopen→RT.
Use a fresh disposable named Studio and the fixed Sin1Horse C gallop camera.
Neither scene nor environment is edited/saved. Keep both raw images.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from rt_ipc import RtIpc
from rt_hiz2_hair_deferred_ipc import pose,render

def measure(r,scene,folder,spp,out):
    c=r.call
    c('viewport.set_shading',mode='material')
    c('project.open',path=str(scene.resolve()))
    pose(c,15)
    c('viewport.set_shading',mode='material')
    c('viewport.set_presentation_tier',tier='fast_raster')
    c('viewport.capture',enabled=False)
    time.sleep(3)
    out['first_world']=c('world.get')
    assert out['first_world']['mode']=='nishita'
    a=folder/'sky_after_material.png'
    out['first']=render(c,a,spp)
    c('project.new');c('project.open',path=str(scene.resolve()))
    pose(c,15)
    c('viewport.set_shading',mode='rendered')
    out['reopen_world']=c('world.get')
    b=folder/'sky_warm_reopen.png'
    out['reopen']=render(c,b,spp)
    assert out['first_world']==out['reopen_world']
    assert out['first']['frame']==out['reopen']['frame']==15
    ia,ib=(np.asarray(Image.open(p).convert('RGB'),dtype=float) for p in (a,b))
    assert ia.shape==ib.shape and ia.shape[0]>=200
    # Fixed C gallop camera: top 200 px were entirely sky in old-build check.
    ar,br=ia[:200],ib[:200]
    out['sky_mean_rgb']=[ar.mean((0,1)).tolist(),br.mean((0,1)).tolist()]
    out['sky_mae_8bit']=float(np.abs(ar-br).mean())
    out['sky_mean_channel_delta_8bit']=np.abs(ar.mean((0,1))-br.mean((0,1))).tolist()
    # One 8-bit level numerical tolerance for RT/denoiser sampling noise.
    # Report raw metrics and inspect both images too; no color correction.
    out['same_sky']=out['sky_mae_8bit']<=1 and max(out['sky_mean_channel_delta_8bit'])<=1

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scene',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--spp',type=int,default=32)
    ap.add_argument('--fresh-disposable-instance',action='store_true')
    a=ap.parse_args()
    assert a.scene.is_file() and os.getenv('RAYTROPHI_IPC_INSTANCE') and a.fresh_disposable_instance
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
    report=a.output/'sky_report.json';assert not report.exists()
    out={};r=RtIpc()
    try:measure(r,a.scene,a.output,a.spp,out)
    except Exception as exc:
        out['error']=repr(exc);raise
    finally:
        report.write_text(json.dumps(out,indent=2),encoding='utf8')
        try:r.call('timeline.pause');r.call('viewport.capture',enabled=False);r.call('project.new')
        finally:r.close()
    assert out['same_sky'],out
