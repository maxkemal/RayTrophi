"""Export EXACT BodyMane C++ production curves on the canonical cinematic bind mesh.
Run at repo root. Writes only private QA fixtures; never launches Studio or changes a scene."""
from pathlib import Path
import argparse, json, os, shutil, struct, subprocess, sys
import numpy as np
root=Path(__file__).resolve().parents[2]
d=root/'docs/dev/.captures/sac1/geometry_selected'
d.mkdir(exist_ok=True,parents=True)
import rt_cinematic_character_ipc as rt
s=rt.read_asset((root/'RayTrophiStudio/assets/characters/cinematic/horse.rtanat').read_bytes())['parts']['skin']
p=s['p0'].astype(float);t=s['triangles'];META=struct.Struct('<IHifff2f3f3fffH');assert META.size==64
def verify_native(block,q,sub):
    mv=memoryview(block);at=4
    assert struct.unpack_from('<I',mv)[0]==len(q)
    for i,g in enumerate(q):
        h=META.unpack_from(mv,at);at+=META.size;assert h[0]==i and np.allclose(h[11:14],g['p'][0],atol=1e-8)
        for lanes in [5,3]:
            npt,=struct.unpack_from('<I',mv,at);at+=4;assert npt==16
            v=np.frombuffer(mv,dtype='<f4',count=npt*lanes,offset=at).reshape(npt,lanes);at+=npt*lanes*4
            assert np.array_equal(v[:,:3],g['p'])
        slot,u,w,npt=struct.unpack_from('<IffI',mv,at);at+=16;assert npt==16 and slot==g['slot'] and u==g['u'] and w==g['v']
        v=np.frombuffer(mv,dtype='<f4',count=npt*3,offset=at).reshape(npt,3);at+=npt*12;assert np.array_equal(v,g['p'])
        assert not struct.unpack_from('<B',mv,at)[0];at+=13
    assert len(mv)==at+4 and struct.unpack_from('<I',mv,at)[0]==0
raw=d/'surface.f32'
with raw.open('wb') as f:
    f.write(struct.pack('<I',len(t)))
    np.concatenate([p[t],s['n0'][t]],axis=1).astype('<f4').tofile(f)
vc=Path(os.environ["ProgramFiles"])/'Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat'
env=os.environ.copy()
env.update(dict(line.split('=',1) for line in subprocess.check_output(f'"{vc}" >nul && set',shell=True,encoding='mbcs').splitlines() if '=' in line and not line.startswith('=')))
env={k.upper():v for k,v in env.items()};cl=shutil.which('cl.exe',path=env['PATH'])
exe=d/'horse_long_fixture.exe'
subprocess.run([cl,'/nologo','/EHsc','/std:c++20','/O2',str(root/'scripts/test/horse_long_fixture.cpp'),'/Fe:'+str(exe),'/Fo:'+str(d/'horse_long_fixture.obj')],cwd=d,env=env,check=True)
subprocess.run([str(exe),str(raw),str(d/'guides')],cwd=d,check=True)
P=16
dtype=np.dtype([('slot','<u4'),('u','<f4'),('v','<f4'),('seed','<f4'),('r0','<f4'),('r1','<f4'),('len','<f4'),('layer','<f4'),('single','<u4'),('p','<f4',(P,3))])
stats={}
for k,(name,num) in enumerate(zip(('Sin1Mane','Sin1Forelock','Sin1Tail'),(1312,224,896))):
    a=(d/('guides'+str(k)+'.raw')).read_bytes();N,=struct.unpack_from('<I',a);sub=np.frombuffer(a,dtype='<u4',count=N,offset=4);q=np.frombuffer(a,dtype=dtype,offset=4+N*4);assert len(q)==num
    v=t[sub[q['slot']]];b=np.array([1.-q['u'].astype(float)-q['v'],q['u'],q['v']]).T
    def mix(a):return np.einsum('ij,ijk->ik',b,a[v])
    normals=mix(s['n0']);normals=normals/np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-16);uv=mix(s['uv']);r=q['p'][:,0]
    err=np.linalg.norm(r-mix(p),axis=1).max()*1000
    assert err<=.3 and np.isfinite(q['p']).all()
    ts=np.linspace(0,1,P).astype('<f4');parts=[struct.pack('<I',num)]
    for i,x in enumerate(q):
        pts=x['p'];rr=x['r0'];tt=x['r1'];xyz=pts.tobytes()
        radius=tt+(rr-tt)*(1-ts)**.85;five=np.column_stack((pts,radius,ts)).astype('<f4')
        parts.extend([META.pack(i,0,0,rr,tt,x['seed'],*uv[i],*normals[i],*r[i],x['len'],1.,0),struct.pack('<I',P),five.tobytes(),struct.pack('<I',P),xyz,struct.pack('<IffI',x['slot'],x['u'],x['v'],P),xyz,struct.pack('<B3f',0,0,0,0)])
    parts.append(struct.pack('<I',0));block=b''.join(parts);verify_native(block,q,sub)
    (d/(name+'.bin')).write_bytes(block)
    meta={'boundFaceSubset':sub.tolist(),'params':{'guideCount':num,'interpolatedPerGuide':45,'pointsPerStrand':16,'useMeshMap':False,'useDynamics':True,'useBSpline':True,'subdivisions':0,'rootRadius':.000088 if k==2 else .000079,'tipRadius':.000007,'length':float(np.median(q['len'])),'clumpiness':.33,'gravity':0.,'forceInfluence':0.,'childRadius':.012,'frizz':.003,'roughness':.005,'physicsDamping':.95,'physicsStiffness':.10,'physicsMass':1.,'curlFrequency':0.,'curlRadius':0.,'waveFrequency':0.,'waveAmplitude':0.},'material':{'colorMode':1,'melanin':.31,'melaninRedness':.12,'randomValue':.035,'randomHue':.018,'roughness':.16,'radialRoughness':.22,'specularTint':.10,'tint':0.,'ior':1.46,'diffuseSoftness':.33,'coat':0.,'emissionStrength':0.,'enableRootTipGradient':False,'cinematic_bounces':3}}
    (d/(name+'.json')).write_text(json.dumps(meta,separators=(',',':')),'utf8')
    stats[name]={'guides':num,'nominal':num*46,'root_error_mm':err,'subset':N,'root_x_quant_mm':np.quantile(r[:,0]*1000,[0,.01,.5,.99,1]).tolist(),'mid_x_span_mm':float(np.ptp(q['p'][:,8,0])*1000),'tip_x_span_mm':float(np.ptp(q['p'][:,-1,0])*1000),'singles':int(q['single'].sum()),'length_cm_p05_50_95':np.quantile(q['len']*100,[.05,.50,.95]).tolist()}
(d/'geometry_checks.json').write_text(json.dumps(stats,indent=2),'utf8')
print(json.dumps(stats,indent=2))
