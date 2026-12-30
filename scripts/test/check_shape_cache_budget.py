#!/usr/bin/env python3
'''HIZ-1 reference-size horse.rtanat cache sizing.
Uses actual asset data and the cinematic source thresholds, vectorized
float32 normal-correction accumulation (rounding/order may differ from C++).
Not an allocator, live GPU transfer, or FPS measurement.
'''
from pathlib import Path
import struct
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
PATH=ROOT/'RayTrophiStudio/assets/characters/cinematic/horse.rtanat'

def run():
    start=time.perf_counter();totals=np.zeros(5,np.int64)
    with PATH.open('rb') as f:
        def u():return struct.unpack('<I',f.read(4))[0]
        def string():return f.read(u()).decode()
        def arr(n,t):return np.fromfile(f,dtype=t,count=n)
        f.read(8);version=u();species=string();nj,np_=u(),u()
        for _ in range(nj):string();f.read(16)
        print('asset',species,'version',version,'joints',nj,'parts',np_)
        for _ in range(np_):
            name=string();n,ni,flags=u(),u(),u()
            tri=arr(ni,'<u4').reshape(-1,3)
            f.seek(n*8*4,1)
            p0=arr(n*3,'<f4').reshape(n,3)
            if flags:p1=arr(n*3,'<f4').reshape(n,3)
            n0=arr(n*3,'<f4').reshape(n,3)
            if flags:n1=arr(n*3,'<f4').reshape(n,3)
            f.seek(n*2*4,1)
            if flags:
                effort=arr(n*4,'<f4').reshape(n,4);flesh=arr(n*4,'<f4').reshape(n,4)
                abd=arr(n*12,'<f4').reshape(n,12)
            f.seek(n*3*4,1)
            if not flags:
                print(name,n,ni,'static, no shapes');continue
            a,b,c=tri.T;pa,pb,pc=p0[a],p0[b],p0[c]
            norm=np.cross(pb-pa,pc-pa);d=np.sum(norm*norm,axis=1);valid=d>=1e-16
            a,b,c=a[valid],b[valid],c[valid]
            pa,pb,pc=pa[valid],pb[valid],pc[valid];norm=norm[valid];d=d[valid]
            w=np.sqrt(d);g=w/d
            A=np.cross(norm,pc-pb)*g[:,None];B=np.cross(norm,pa-pc)*g[:,None]
            C=np.cross(norm,pb-pa)*g[:,None]
            area=np.zeros(n,np.float32)
            for v in [a,b,c]:np.add.at(area,v,w)
            def basis_count(field):
                corr=np.zeros((n,3),np.float32)
                for v in [a,b,c]:
                    nv=n0[v]
                    q=A*np.sum(nv*field[a],axis=1)[:,None]+B*np.sum(nv*field[b],axis=1)[:,None]+C*np.sum(nv*field[c],axis=1)[:,None]
                    np.add.at(corr,v,-q)
                corr[area>1e-12]/=area[area>1e-12,None]
                return int(np.count_nonzero((np.sum(field*field,axis=1)>1e-12)|(np.sum(corr*corr,axis=1)>1e-12)))
            counts=[]
            for k in range(5):
                q=np.ones(n,np.float32) if k==0 else effort[:,k-1]
                dp=(p1-p0)*q[:,None];dn=(n1-n0)*q[:,None]
                counts.append(int(np.count_nonzero((q>0)&((np.sum(dp*dp,axis=1)>1e-14)|(np.sum(dn*dn,axis=1)>1e-14)))))
            for k in range(4):
                for ax in range(3):
                    field=np.zeros((n,3),np.float32)
                    field[:,ax]=effort[:,k]*flesh[:,3]*.035
                    counts.append(basis_count(field))
            for k in range(4):counts.append(basis_count(abd[:,k*3:k*3+3]*.035))
            rbytes=ni*32+sum(counts)*28;tbytes=n*32+sum(counts)*28
            oldr=ni*32+counts[0]*28;oldt=n*32+counts[0]*28
            assert max(rbytes,tbytes)<=128*2**20
            totals+=np.array([rbytes,tbytes,len(counts)*4,oldr,oldt],np.int64)
            print(f'{name}: vertices={n}, corners={ni}, bases={len(counts)}, deltas~{sum(counts)}, raster={rbytes/2**20:.3f} MiB, rt={tbytes/2**20:.3f} MiB, weights={len(counts)*4} B per changed frame/device')
        assert f.tell()==PATH.stat().st_size
    print(f'PASS reference asset budget: raster static={totals[0]/2**20:.3f} MiB, rt static={totals[1]/2**20:.3f} MiB, weights={totals[2]} B/device, old effort0-only raster={totals[3]/2**20:.3f} MiB/RT={totals[4]/2**20:.3f} MiB, {time.perf_counter()-start:.2f}s')
if __name__=='__main__':run()
