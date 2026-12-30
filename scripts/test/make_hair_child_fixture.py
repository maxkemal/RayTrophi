"""Rebuild actual horse rest/roll geometry fixture for K-1A standalone Vulkan test."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/character'))
import body_viewer as bv,rig_motion as rm,soft_swing as ss,bake_cinematic_anatomy as bake
from horse_live_viewer import normals

def write(path,p,q,tri):
    # Synthetic test maps, NOT a production coat. Vary length, color and direction.
    n=normals(q,tri).astype('<f4'); norm0=normals(p,tri)
    dr=np.cross(n,[0,0,1]); l=np.linalg.norm(dr,axis=1,keepdims=True); dr=np.where(l>1e-6,dr/np.maximum(l,1e-6),n)
    length=np.clip(.45+.2*p[:,1]+.2*p[:,2],.2,1); length[p[:,1]<.1]=0
    col=np.clip(np.c_[.3+.1*p[:,2],.2+.1*p[:,1],.1+.08*p[:,0]],0,1)
    with path.open('wb') as f:
        f.write(np.asarray([len(p),len(tri)],'<u4').tobytes()); f.write(np.c_[p,q,n,dr,col,length].astype('<f4').tobytes()); f.write(tri.astype('<u4').tobytes())

if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    data=np.load(ROOT/'docs/dev/.captures/onb1b_review/kas2_viewer.npz');p=data['rest_effort0_points'].astype(float);t=data['rest_triangles'];w=data['rest_weights'].astype(float)
    rig=bv.Recorder(json.loads((rm.ASSETS/'rigs/horse.json').read_text('utf8')));body=json.loads((rm.ASSETS/'bodies/horse.json').read_text('utf8'));w=ss.tight_joints(rig,data['rest_base_points'],w,body)
    idx,weights=bake.top4(w); dense=np.zeros_like(w);np.put_along_axis(dense,idx,weights,axis=1)
    clips=bv.clips(rig,selected=['roll']);frames=clips['roll']['frames'];frame=len(frames)//2
    q=bv.skin(p,dense,bv.matrices(rig,frames[frame]));write(out/'horse_rest.bin',p,p,t);write(out/'horse_roll.bin',p,q,t)
    print(f'real authored horse {len(p)}v/{len(t)}tri; roll frame {frame}/{len(frames)}')
