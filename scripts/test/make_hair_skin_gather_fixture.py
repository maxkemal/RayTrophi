"""Real indexed RTANAT skin fixture; synthetic pose matrices in native test."""
import argparse
from pathlib import Path
import numpy as np
from rt_cinematic_character_ipc import read_asset,DEFAULT
p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--asset',type=Path,default=DEFAULT);a=p.parse_args()
asset=read_asset(a.asset.read_bytes());s=asset['parts']['skin'];n=len(s['p0']);idx=s['triangles'].reshape(-1)
with a.output.open('wb') as f:
    f.write(np.asarray([n,len(idx),len(asset['joints'])],dtype='<u4').tobytes())
    for k in ['p0','p1','n0','n1','joint_indices','weights']:
        f.write(np.ascontiguousarray(s[k]).tobytes())
    f.write(np.ascontiguousarray(idx,dtype='<u4').tobytes())
print(n,len(idx),len(asset['joints']),a.output.stat().st_size)
