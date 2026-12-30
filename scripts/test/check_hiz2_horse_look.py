"""HIZ-2 point-preservation and analytical R-lobe checks on the archived C and new look fixtures.
This is not a live render or a new shading model."""
from pathlib import Path
import json, math, struct
import numpy as np
from scipy.spatial import cKDTree
capture=Path(__file__).resolve().parents[2]/'docs/dev/.captures'
old=capture/'sac1/geometry_c';new=capture/'hiz2/look'
dtype=np.dtype([('slot','<u4'),('u','<f4'),('v','<f4'),('seed','<f4'),('r0','<f4'),('r1','<f4'),('len','<f4'),('layer','<f4'),('single','<u4'),('p','<f4',(16,3))])
def read(d,i):
    b=(d/f'guides{i}.raw').read_bytes();n=struct.unpack_from('<I',b)[0]
    return np.frombuffer(b,'<u4',n,4),np.frombuffer(b,dtype,offset=4+4*n)
def compare_look(a,b):
    # Existing hair_transport.glsl / hair_closesthit.rchit, R component at
    # normal incidence and center of the fiber, energy and peak. The dark
    # channel is deliberately not compensated by an increase in BRDF gain.
    vals=[]
    for x in [a,b]:
        m=x['melanin'];r=x['melaninRedness'];tint=x['specularTint'];br=x['roughness'];rr=x['radialRoughness']
        sigma=8*m*(np.array([.419,.697,1.37])*(1-r*.5)+np.array([.187,.4,1.05])*r)
        spec=(1-tint)+tint*np.exp(-sigma*.5)
        F=((x['ior']-1)/(x['ior']+1))**2
        # Longitudinal mean = 2*cuticle at normal incidence; variance=(1.2*br)^2.
        # Report exact FWHM in sin-theta-angle coordinates about that mean.
        mu=math.radians(2*x.get('cuticleAngle',2))
        half=math.sqrt(2*math.log(2))*1.2*br
        wl=math.degrees(math.asin(mu+half)-math.asin(mu-half))
        wa=math.degrees(4*.9*rr*math.acosh(math.sqrt(2)))
        integrated=F*float(spec@np.array([.2126,.7152,.0722]))
        vals.append(dict(sigma=sigma.tolist(),R_integrated_Y=integrated,R_peak_ref=integrated/((2*math.pi)**.5*1.2*br*4*.9*rr),R_long_FWHM_deg=wl,R_azim_FWHM_deg=wa))
    for k in ['R_integrated_Y','R_peak_ref','R_long_FWHM_deg','R_azim_FWHM_deg']:
        assert vals[1][k]<vals[0][k], k
    return vals
out={}
for i,name in enumerate(('Sin1Mane','Sin1Forelock','Sin1Tail')):
    s,a=read(old,i);ss,b=read(new,i);ma=json.loads((old/(name+'.json')).read_bytes());mb=json.loads((new/(name+'.json')).read_bytes())
    for k in ['slot','u','v','seed','r0','layer','single']:
        assert np.array_equal(a[k],b[k]), k
    assert np.array_equal(s,ss) and np.array_equal(a['p'][:,:6],b['p'][:,:6])
    assert len(a)==len(b) and np.all(b['r1']<a['r1']) and np.all(b['len']<a['len'])
    assert all(ma['params'][k]==mb['params'][k] for k in ['guideCount','interpolatedPerGuide','pointsPerStrand','useDynamics','childRadius','clumpiness','rootRadius'])
    _,ix=cKDTree(a['p'][:,0]).query(a['p'][:,0],k=9)
    before=float(np.median(a['len'][ix].std(1)*1000));after=float(np.median(b['len'][ix].std(1)*1000))
    ratio=float(np.ptp(b['p'][:,8,0])/np.ptp(a['p'][:,8,0]));assert .97<=ratio<=1.03 and after>before
    out[name]=dict(guides=len(a),root_and_first_six_CP_bit_equal=True,tip_radius_median_um=[float(np.median(a['r1'])*1e6),float(np.median(b['r1'])*1e6)],local9_guide_length_std_median_mm=[before,after],mid_cross_width_ratio=ratio,flyaway_length_retained_median=float(np.median((b['len']/a['len'])[b['single']>0])),material_R_reference=compare_look(ma['material'],mb['material']))
# Separate root sampler reference, all children (native PCG area sampling).
assert json.loads((old/'child_style.json').read_bytes())==json.loads((new/'child_style.json').read_bytes())
(new/'look_checks.json').write_text(json.dumps(out,indent=2),'utf8')
print(json.dumps(out,indent=2))
