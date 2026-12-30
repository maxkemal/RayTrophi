"""Small actual horse profile + M1 posed skin fixture for native guide tests.
Uses vertex-anchored sample roots (not the full live BodyMane groom), native
rig walk and roll, and identical data-backed capsules. No Studio/IPC.
"""
from pathlib import Path
import sys,json,struct
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/character'))
import body_viewer as bv
from rt_cinematic_character_ipc import read_asset
A=ROOT/'RayTrophiStudio/assets/characters'
body=json.loads((A/'bodies/horse.json').read_text('utf8'))
rig=bv.Recorder(json.loads((A/'rigs/horse.json').read_text('utf8')))
asset=read_asset((A/'cinematic/horse.rtanat').read_bytes())
skin=asset['parts']['skin'];p=skin['p0'].astype(float);n=skin['n0'].astype(float);w=skin['weights'].astype(float);j=skin['joint_indices'];tri=skin['triangles'];tree=cKDTree(p)
cfg=body['hair_collision_capsules']['capsules'];names=rig.names
ends=np.array([[c['a_m'],c['b_m']] for c in cfg]);slots=np.array([[names.index(c['a_role']),names.index(c['b_role'])] for c in cfg]);radii=np.array([c['radius_m'] for c in cfg])
P=8
roots=[];offset=[];faces=[];normals=[]
unit=lambda v:v/max(np.linalg.norm(v),1e-12)
# Crest and caudal tail positions from body.mane, nearest REAL dense skin vertex.
for q in body['mane']['crest'][::2]:
 for x in (.008,.019):
  target=[x,q[1]-.012,q[0]];_,idx=tree.query(target);roots.append(idx);fc=tri[np.where((tri==idx).any(1))[0][0]];faces.append(fc);normals.append(n[idx]);side=unit(np.array(body['mane']['side']));drape=unit(.48*side+np.array([0,-.88,0.]));lift=unit(np.array([.76,.65,0.]));off=[np.zeros(3)]
  for k in range(1,P):off.append(off[-1]+unit(lift*max(0.,1-k/(P-1)/.15)+drape*(1-max(0.,1-k/(P-1)/.15)))*q[2]/(P-1))
  offset.append(off)
for x in (-.015,-.005,.005,.015):
 _,idx=tree.query([x,1.33,-.785]);roots.append(idx);faces.append(tri[np.where((tri==idx).any(1))[0][0]]);normals.append(n[idx]);off=np.arange(P)[:,None]/(P-1)*float(body['mane']['tail_length'])*unit(np.array(body['mane']['tail_dir']));offset.append(off)
roots=np.asarray(roots);faces=np.asarray(faces);offset=np.asarray(offset);normals=np.asarray(normals)
G=len(roots);C=len(cfg)
def frame(M):
 ids=faces.reshape(-1);h=np.c_[p[ids],np.ones(len(ids))];posed=np.einsum('vki,vk->vi',np.einsum('vkij,vj->vki',M[j[ids]],h),w[ids]).reshape(G,3,3)
 # True per-vertex LBS roots, then rotate the rest guide from the actual face frame.
 root=np.array([posed[g,np.where(faces[g]==roots[g])[0][0]] for g in range(G)]);out=[];nn=[]
 for g,idx in enumerate(roots):
  n0=unit(normals[g]);t0=unit(p[faces[g,1]]-p[faces[g,0]]-n0*np.dot(p[faces[g,1]]-p[faces[g,0]],n0));b0=unit(np.cross(n0,t0));
  mat=np.einsum('kij,k->ij',M[j[idx],:,:3],w[idx]);n1=unit(np.linalg.pinv(mat).T@n0);edge=posed[g,1]-posed[g,0];t1=unit(edge-n1*np.dot(edge,n1));b1=unit(np.cross(n1,t1));R=np.column_stack((t1,b1,n1))@np.column_stack((t0,b0,n0)).T
  gg=root[g]+offset[g]@R.T;gg[:,1]-=.35*(np.linspace(0,1,P)**2)*np.linalg.norm(offset[g,-1]);out.append(gg);nn.append(n1)
 c=np.einsum('ckij,ckj->cki',M[slots],np.concatenate((ends,np.ones((C,2,1))),axis=2));return np.concatenate((np.asarray(out).ravel(),np.asarray(nn).ravel(),np.c_[c.reshape(C,6),radii].ravel())).astype('<f4')
clips=bv.clips(rig,{'walk','roll'});assert set(clips)=={'walk','roll'}
output=Path(sys.argv[1]);output.parent.mkdir(parents=True,exist_ok=True)
with output.open('wb') as f:
 f.write(struct.pack('<4I',len(clips),G,P,C))
 for name,clip in clips.items():
  mats=np.array([bv.matrices(rig,q) for q in clip['frames']]);duration=2. if clip['loop'] else clip['seconds'];N=round(duration*60)+1
  f.write(name.encode('ascii').ljust(8,b'\0'));f.write(struct.pack('<I',N))
  for k in range(N):
   t=k/60;phase=(t%clip['seconds'])/clip['seconds']*len(mats) if clip['loop'] else min(t/clip['seconds'],1)*(len(mats)-1);i=int(phase);g=min(i+1,len(mats)-1) if not clip['loop'] else (i+1)%len(mats);i=min(i,len(mats)-1);z=phase-int(phase);f.write(frame(mats[i]*(1-z)+mats[g]*z).tobytes())
print('PASS horse authored fixture',G,'guide roots',C,'capsules',[(k,v['seconds']) for k,v in clips.items()],output.stat().st_size,'bytes')
