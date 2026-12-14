"""Publish a plan drawing from the study's actual RTP terrain and roof geometry."""
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LightSource
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
from exterior import OUTPUT, ROOT
from assemble_east_wing import read_groups

root = json.loads(OUTPUT.read_bytes())
land = root["terrain_system"]["terrains"][0]
hm = land["heightmap"]
base = np.array(land["transform"]["position"])
raw = (OUTPUT.parent/hm["binary_file"]).read_bytes()
h = np.frombuffer(raw, "<f4", offset=16).reshape(hm["height"],-1)*hm["scale_y"]+base[1]
x = base[0]+np.linspace(0,512,len(h))
z = base[2]+np.linspace(0,512,len(h))
p = np.array(Image.open(OUTPUT.parent/land["splatmap_file"]))[::-1]/255.
ink, orange, pale = "#162e33", "#d85628", "#faf8ed"
fig, axes = plt.subplots(1,2, figsize=(14,8.2), facecolor=pale)
fig.subplots_adjust(left=.038, right=.962, bottom=.105, top=.887,wspace=.06)
fig.text(.038,.92,"SON SİNYAL    /    RÖLE 07",size=20,color=ink,weight="bold")
fig.text(.961,.924,"DIŞ DÜNYA     •     YERLEŞİM PLANI     /     01",ha="right",color=ink,size=11)
ramp = LinearSegmentedColormap.from_list("elevation", ["#acba9c","#7d9881","#57776c","#445f60","#293e4b"])
shade = LightSource(azdeg=318, altdeg=45).shade(h, ramp, vert_exag=.9, blend_mode="soft")
for i, ax in enumerate(axes):
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.imshow(shade if not i else p @ np.array([[.55,.66,.46],[.47,.51,.5],[.72,.68,.57],[.88,.84,.72]]),
              extent=[x[0], x[-1], z[-1], z[0]], origin="upper")
    ax.contour(x,z,h,levels=np.arange(2 if i else 10,120,2 if i else 10),
               linewidths=.48,colors=pale,alpha=.46)
    ax.contourf(x,z,p[...,3], levels=[.55,1.1], colors=["#ead9ae"])
    ax.text(.94,.93,"↑\nK",ha="center",va="center",color=ink if i else pale,
            transform=ax.transAxes,weight="bold",size=12)
    ax.text(.0,-.048,["01    /    Vadi    ·    512 × 512 m    ·    10 m eş yükselti","02    /    Yük avlusu    ·    100 × 100 m    ·    2 m eş yükselti"][i],
            transform=ax.transAxes,size=10,color=ink,weight="bold")
    ax.plot([.74,.94],[.055,.055],lw=2,c=pale,transform=ax.transAxes)
    ax.text(.84,.072,["102,4 m","20 m"][i],c=pale,ha="center",transform=ax.transAxes,weight="bold")
a,b = axes
a.add_patch(Rectangle((-30,-39),100,100,ec=pale,fill=False,lw=1.3,ls="--"))
a.add_patch(Rectangle((-3,-22),42,29,color=orange))
a.text(76,-16,"02",color=pale,weight="bold",size=12)
b.set(xlim=(-30,70),ylim=(61,-39))
plants=np.array(root["instances"][0]["instances"])
b.scatter(plants[:,0],plants[:,2],s=6,color="#42664f")
blob=Path(str(OUTPUT)+".bin").read_bytes()
group=dict(read_groups(blob)[2])["ss_ext_roofs"]
roofs=np.frombuffer(blob,"<f4",group[3]*3,group[5]).reshape(-1,5,24,3)
for slab in roofs[:,0]:
    x0, _, z0 = slab.min(0)
    w, _, d = np.ptp(slab,axis=0)
    b.add_patch(Rectangle((x0,z0),w,d,fc=ink,ec=pale,lw=.7))
for px,pz,tx,tz,label in [(13.6,-12,-24,-23,"Röle direği"),(33.4,1.8,43,-8,"Ana çanak"),
                           (32,7.55,42,18,"Yük kapısı"),(32,43,-3,43,"Başlangıç")]:
    b.scatter(px,pz,color=orange,s=46,zorder=6,edgecolor=pale)
    b.annotate(label,(px,pz),(tx,tz),bbox=dict(fc=pale,ec="none",pad=4),
               arrowprops=dict(arrowstyle="-",color=ink,lw=1.1),color=ink,weight="bold",fontsize=10)
fig.savefig(ROOT/"docs/dev/SON_SINYAL_SITE.png",dpi=120)
