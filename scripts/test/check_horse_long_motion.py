"""Test a stratified sample of actual SAÇ-1 guides against the archived gallop pose.
Uses the native fixed-tick solver, both true root faces and the same horse capsule rig.
Never launches a renderer. Full millimetre signed surface test at the measured keyframe."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys, json, struct, subprocess, shutil
import numpy as np
from scipy.spatial import cKDTree
root=Path(__file__).resolve().parents[2]; cap=root/'docs/dev/.captures';d=cap/'sac1'/('geometry' if len(sys.argv)<2 else sys.argv[1])
sys.path.insert(0,str(cap/'sin1'));import author_native_coat as me
sys.path.insert(0,str(cap/'sin1c'));import belly_probe as bp
src=root/'RayTrophiStudio/assets/characters';a=me.rt.read_asset((src/'cinematic/horse.rtanat').read_bytes())
s=a['parts']['skin'];p=s['p0'].astype(float);n=s['n0'].astype(float);t=s['triangles'];names=[j[0] for j in a['joints']]
rigcaps=json.loads((src/'bodies/horse.json').read_bytes())['hair_collision_capsules']['capsules'];ends=np.array([[c['a_m'],c['b_m']] for c in rigcaps]);slots=np.array([[names.index(c['a_role']),names.index(c['b_role'])] for c in rigcaps]);radii=np.array([c['radius_m'] for c in rigcaps])
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-14)
full='--full' in sys.argv; all_ticks='--all-ticks' in sys.argv;artifact=('all_ticks_' if all_ticks else 'full_') if full else ''
labels=[];rest=[];faces=[];b=[];tail_stats={}
for k,gn in enumerate(['Sin1Mane','Sin1Forelock','Sin1Tail']):
    sub=np.array(json.loads((d/(gn+'.json')).read_bytes())['boundFaceSubset']);gs,_=me.read_groom_block((d/(gn+'.bin')).read_bytes());ix=np.linspace(0,len(gs)-1,(88,24,48)[k]).astype(int)
    if full:ix=range(len(gs)) if k==0 else []
    for i in ix:
        g=gs[i];labels.append(k);rest.append(g['rest']);faces.append(t[sub[g['face']]]);b.append(g['bary'])
    if k==2:
        tail_ids=[i for i,x in enumerate(names) if 'tail' in x];tw=np.sum(s['weights']*np.isin(s['joint_indices'],tail_ids),1)[t[sub]]
        tail_stats={'tail_weight_face_median':float(np.median(tw.mean(1))),'tail_dominant_faces':int(np.sum(tw.mean(1)>.5)),'faces':len(sub),'minimum_vertex_weight':float(tw.min())}
faces=np.array(faces);b=np.array(b);rest=np.array(rest,dtype=float);G,P=rest.shape[:2];labels=np.array(labels)
v,rev=np.unique(faces,return_inverse=True);f=rev.reshape(faces.shape)
def mix(x):return np.einsum('ij,ijk->ik',b,x[f])
def basis(x,y):
    norm=unit(mix(y));edge=x[f[:,1]]-x[f[:,0]];T=unit(edge-(edge*norm).sum(1)[:,None]*norm);B=unit(np.cross(norm,T));return np.stack((T,B,norm),axis=2)
base=basis(p[v],n[v]);local=np.einsum('gji,gpj->gpi',base,rest-rest[:,0,None,:])
# Archived integer animation keys, bobbing body/neck rather than synthetic sinusoidal motion.
scene,keys=bp.loadscene();frame15=json.loads((cap/'sin1c/belly_frame15.json').read_bytes());refM=np.asarray(frame15['skin_matrices']).reshape(-1,3,4)
M0=np.stack([bp.mats(scene,keys,names,i) for i in range(25)]);motion_time=np.arange(61)*24/60;M=(M0[np.minimum(motion_time.astype(int),24)]*(1-motion_time%1)[:,None,None,None]+M0[np.minimum(motion_time.astype(int)+1,24)]*(motion_time%1)[:,None,None,None]);io=d/(artifact+'motion_input.bin');oo=d/(artifact+'motion_output.bin')
eff=np.asarray(frame15['effort_coefficients']);e=np.clip(.12+s['effort']@eff,0,1);bp0=p+(s['p1']-p)*e[:,None];bn=unit(n+(s['n1']-n)*e[:,None]);tailonly=np.array([names.index(c['a_role']) for c in rigcaps]);targets=[]
def deform(M,ids):
    J=s['joint_indices'][ids];W=s['weights'][ids];xf=np.einsum('ni,nijk->njk',W,M[J]);pt=np.einsum('nij,nj->ni',xf[:,:,:3],bp0[ids])+xf[:,:,3]
    return pt,unit(np.linalg.solve(xf[:,:,:3].transpose(0,2,1),bn[ids,:,None])[...,0])
eligible=np.flatnonzero((abs(p[:,0])<.40)&(p[:,1]>.96)&(p[:,2]>.08)&(p[:,2]<1.38))
tree=cKDTree(p[eligible]);nr=eligible[tree.query(rest)[1]];mid=eligible[tree.query((rest[:,1:]+rest[:,:-1])*.5)[1]]
midpos=np.concatenate((rest[:,0,None],.5*(rest[:,:-1]+rest[:,1:])),axis=1);dz=np.array([0,0,.045])
fields=[nr,np.column_stack((nr[:,0],mid))]+[eligible[tree.query(q)[1]] for q in (rest+dz,rest-dz,midpos+dz,midpos-dz)]
anchors=np.stack(fields,-1);skinId,compressed=np.unique(anchors,return_inverse=True)
anchors=compressed.reshape(G,P,6).astype('<u4');anchors[labels!=0]=0xffffffff;anchors[:,np.arange(P)*3<2*(P-1),2:]=0xffffffff
with io.open('wb') as fi:
    fi.write(struct.pack('<4I',len(M),G,P,len(rigcaps)))
    fi.write(struct.pack('<f',2*json.loads((d/'Sin1Mane.json').read_bytes())['params']['childRadius']));anchors.tofile(fi);fi.write(struct.pack('<I',len(skinId)))
    for i,m in enumerate(M):
        x,y=deform(m,v);R=basis(x,y);goal=mix(x)[:,None]+np.einsum('gij,gpj->gpi',R,local);targets.append(goal)
        capPose=np.einsum('ckij,ckj->cki',m[slots],np.concatenate((ends,np.ones((*ends.shape[:2],1))),axis=2))
        sx,sn=deform(m,skinId)
        for k in (goal,R[:,:,2],np.c_[capPose.reshape(len(rigcaps),6),radii],np.c_[sx,sn]):k.astype('<f4').tofile(fi)
env=os.environ.copy();vc=Path(os.environ['ProgramFiles'])/'Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat'
env.update(dict(z.split('=',1) for z in subprocess.check_output(f'"{vc}" >nul && set',shell=True,encoding='mbcs').splitlines() if '=' in z and not z.startswith('=')));env={k.upper():v for k,v in env.items()}
cl=shutil.which('cl.exe',path=env['PATH']);exe=d/'horse_long_motion.exe'
subprocess.run([cl,'/nologo','/std:c++20','/EHsc','/O2','/I'+str(root/'RayTrophiStudio/source/include'),str(root/'scripts/test/check_horse_long_motion.cpp'),str(root/'RayTrophiStudio/source/src/Math/Vec3.cpp'),'/Fe:'+str(exe)],cwd=d,env=env,check=True)
timing=subprocess.check_output([str(exe),str(io),str(oo)],text=True).split();timing=dict((timing[i],float(timing[i+1])) for i in range(0,len(timing),2));print(timing,flush=True)
actual=np.fromfile(oo,'<f4').reshape(len(M),G,P,3);targets=np.array(targets);lag=actual-targets;norm=np.linalg.norm(lag[:,:,-1],axis=-1)*1000
out={'tail_support':tail_stats,'fixture':'Actual mane only (all 1312 guides)' if full else 'Stratified sample: 160 real guides; 24 real primary clip intervals resampled 60Hz; shape effort fixed to captured frame15, 24 actual caps; no viewport','guides':G,'fixed_60hz_frames':len(M),'guide_mane_tip_lag_rms_mm':float(np.sqrt(np.mean(norm[1:,labels==0]**2))),'mane_lag_vector_dispersion_P50_mm':float(np.median(np.linalg.norm(lag[1:,labels==0,-1].std(axis=1),axis=1)*1000)),'root_error_mm':float(np.max(np.linalg.norm(lag[:,:,0],axis=-1))*1000)}
# Closest finite triangle (interior or clamped edge); oriented sign, nearest 20 centroid candidates.
# Reference skin, not capsules. Fatal/far hits are independently rechecked with 120 candidates.
def signed(X,pts,k):
    tr=X[t];c=tr.mean(1);tree=cKDTree(c);res=[]
    for arr in np.array_split(pts,max(1,len(pts)//320)):
        _,ii=tree.query(arr,k=k);a,b0,c0=tr[ii].transpose(2,0,1,3);A=b0-a;B=c0-a;Q=arr[:,None]-a
        dot=lambda u,v:(u*v).sum(-1)
        aa=dot(A,A);bb=dot(B,B);ab=dot(A,B);aq=dot(A,Q);bq=dot(B,Q);den=np.maximum(aa*bb-ab*ab,1e-26)
        u=(bb*aq-ab*bq)/den;w=(aa*bq-ab*aq)/den;dst=Q-A*u[:,:,None]-B*w[:,:,None]
        cost=dot(dst,dst);cost[(u<0)|(w<0)|(u+w>1)]=np.inf
        for start,end in [(a,b0),(b0,c0),(c0,a)]:
            E=end-start;D=arr[:,None]-start;z=np.clip(dot(E,D)/np.maximum(dot(E,E),1e-20),0,1);EE=D-E*z[:,:,None];val=dot(EE,EE);take=val<cost;dst[take]=EE[take];cost[take]=val[take]
        j=cost.argmin(1);v=dst[np.arange(len(arr)),j];faceN=np.cross(A,B)[np.arange(len(arr)),j];res.extend(np.sign(dot(v,faceN))*np.linalg.norm(v,axis=1))
    return np.array(res)*1000
# Non-root controls and mid-segments. Sample frozen/advancing gallop at key binnings.
checks={}
for frame in (range(len(M)) if all_ticks else [0,12,25,38,50,60]):
    x,_=deform(M[frame],slice(None));pts=actual[frame,labels==0]
    samples=np.concatenate((pts[:,1:],.5*(pts[:,1:]+pts[:,:-1])),axis=1).reshape(-1,3)
    v0=signed(x,samples,20);bad=v0<-.3
    if np.any(bad):v0[bad]=signed(x,samples[bad],100)
    checks[str(frame)]={'samples':len(v0),'inside_over_0.3mm':int(np.sum(v0<-.3)),'deepest_inside_mm':float(max(0,-v0.min()))}
out['native_ms']=timing;out['actual_skin_mane_signed_checks']=checks
(d/(artifact+'motion_checks.json')).write_text(json.dumps(out,indent=2),'utf8');print(json.dumps(out,indent=2))
