"""Paint a bird head in the frame of templates/<name>_head_side.png: thousands of fine barbs laid from the nape forward.
   usage: paint_bird_head.py NAME OUT_DIR   -> paint_<name>_head_color.png, paint_<name>_head_height.png"""
import sys,os
import numpy as np, cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import bird_body as bb
name,out=sys.argv[1].lower(),sys.argv[2]; S=getattr(bb,name.upper()); B=bb.Bird(S); N=2048
Z0,Z1,Y0,Y1={'hawk':(.098,.208,-.045,.065),'crow':(.110,.235,-.0525,.0725)}[name]; K=N/(Z1-Z0); rng=np.random.default_rng(5)
px=lambda z,y:((Z1-np.asarray(z))*K,(Y1-np.asarray(y))*K)                     # front is on the left
T=np.array(S['trunk']); c_,u_,d_=(lambda z:np.interp(z,T[:,0],T[:,1])),(lambda z:np.interp(z,T[:,0],T[:,2])),(lambda z:np.interp(z,T[:,0],T[:,3]))
ez,ey,R=S['eye'][0][2],S['eye'][0][1],S['eye'][1]; b=S['bill']; zb=b['z']
sm=lambda x,a,c:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(c-a),0,1)); G=lambda x,m,s:np.exp(-((x-m)/s)**2)
def mix(a,c,t): t=np.asarray(t)[...,None]; return a*(1-t)+np.asarray(c,float)*t
gp=np.array([B.gape(t) for t in np.linspace(0,1,40)]); gy=lambda z:np.interp(z,gp[::-1,2],gp[::-1,1])
def noise(shape,cell,seed):
    q=np.random.default_rng(seed).normal(0,1,(int(shape[0]/cell[0])+3,int(shape[1]/cell[1])+3)).astype('f4'); return cv2.resize(q,(shape[1],shape[0]),interpolation=cv2.INTER_CUBIC)
def plumage(z,y):
    """Feather colour and streak colour/strength at a point (sRGB 0-255)."""
    v=(y-c_(z))/np.where(y>c_(z),u_(z),d_(z)); dz,dy=(z-ez)/R,(y-ey)/R; o=np.ones(np.shape(z)+(3,))
    if name=='crow': c=o*[50,52,60]; return mix(c,[66,68,80],sm(v,.1,.9)*.6),o*[24,25,31],.5*np.ones(np.shape(z))
    c=o*[126,99,86]; k=.80*np.ones(np.shape(z)); s=o*[50,33,28]                                            # cheek
    c=mix(c,[132,84,58],sm(v,.42,.62)); c=mix(c,[122,112,112],sm(z,ez+.4*R,ez+2.0*R)*sm(v,.42,.62))          # crown, greyer forehead
    c=mix(c,[190,172,156],.85*G(dy-.10*dz,1.42,.30)*sm(dz,-2.6,-1.2)*sm(-dz,-2.9,-1.6)); k=k*(1-.6*G(dy,1.42,.35)*G(dz,0,2.4))  # stripe over the eye
    c=mix(c,[62,43,37],.90*G(dy+.05*dz,.35,.55)*sm(-dz,.8,1.5)*sm(dz,-5.2,-3.6))                                # line behind the eye
    lo=sm(dz,.55,1.5)*G(dy,-.15,1.15); c=mix(c,[168,163,166],.92*lo); k=k*(1-.35*lo)                       # lores
    c=mix(c,[92,80,82],.65*G(dy,-1.0,.40)*G(dz,-.2,1.5))                                                   # shade under the eye
    ln=dy-(.60-.20*dz-.05*dz*dz); ex=np.exp(-(np.abs(dz-.15)/1.9)**4); c=mix(c,[44,31,28],.90*G(ln,-.12,.22)*ex); c=mix(c,[158,136,120],.55*G(ln,.42,.30)*ex)      # shadow line under the brow, light ridge above
    g=(y-gy(z))/.001; m=sm(-g,.4,2.2); c=mix(c,[112,99,100],.85*m*sm(z,.142,.158)); th=sm(-g,2.6,6.5); c=mix(c,[243,230,214],th*.97); k=k*(1-.45*th)
    ck=sm(-g,-4.,3.)*sm(-z,-.150,-.128); c=mix(c,[188,166,148],.6*ck); s=mix(s,[140,84,52],np.clip(th+ck*.5,0,1)); return c,s,k
def flow(z,y):
    v=(y-c_(z))/np.where(y>c_(z),u_(z),d_(z)); e=.0015; f=lambda q:c_(q)+v*np.where(v>0,u_(q),d_(q)); s=(f(z-e)-f(z))/e
    a=np.arctan2(s,np.ones_like(s)); dz,dy=(z-ez)/R,(y-ey)/R; r=np.hypot(dz,dy); near=np.exp(-((r-1)/.9)**2)*(r>.6); return a+near*np.sign(dy+1e-6)*np.clip(dz,-1,1)*.65
# --- skin and beak under the feathers
yy,xx=np.mgrid[0:N,0:N].astype('f4'); Z=Z1-(xx+.5)/K; Y=Y1-(yy+.5)/K
base,_,_=plumage(Z,Y); img=base*.50; H=np.full((N,N),120.,'f4'); fine=noise((N,N),(5,5),1)*.5+noise((N,N),(14,14),2)*.5
y2=(Y-b['y'])/b['size']; z2=(Z-zb)/b['size']; yel=np.array([236,176,22.]); st_=(.0002+.0030*np.clip(y2/.0185,0,1)) if name=='hawk' else np.full_like(z2,.0105); isb=z2>st_-.0006
if name=='hawk':
    front=.0052+.0062*np.clip(y2/.0185,0,1); cere=1-sm(z2,front-.0004,front+.0005); low=(y2<-.0008)&(z2<.0168+.25*np.maximum(-y2,0)); f_=sm(z2,.006,.021)
    grow=np.sin((z2*1.0+.35*y2)*2600+noise((N,N),(60,60),4)*1.4); hb=mix(np.ones((N,N,3))*[120,130,148],[26,27,32],np.clip(f_*1.05+sm(-y2,.001,.010)*.8*(~low),0,1))*(1+.025*grow+.035*fine)[...,None]
    lb=mix(np.ones((N,N,3))*[168,150,142],[88,88,96],sm(z2,.006,.0145))*(1+.04*fine)[...,None]; bill=np.where(low[...,None],lb,hb); cl=np.where(low,1-sm(z2,.0050,.0068),cere)
    skin=mix(np.ones((N,N,3))*yel,[204,128,14],.45*sm(fine,.2,1.4)+.35*sm(-y2,-.010,.002)); bill=mix(bill,skin,cl); no=np.hypot((z2-.0062)/.0014,(y2-.0098-.35*(z2-.0062))/.0009); bill=mix(bill,[38,24,12],.95*(1-sm(no,.75,1.15))); bill=mix(bill,[176,116,16],.6*G(no,1.35,.28))
else:
    grow=np.sin((z2+.3*y2)*2000+noise((N,N),(60,60),4)*1.4); bill=mix(np.ones((N,N,3))*[40,41,45],[70,70,74],.5*sm(z2,.03,.055))*(1+.05*grow+.07*fine)[...,None]
cover=np.zeros((N,N),'f4')
# --- barbs
def barbs(cv,ht,z,y,L,W,n,col,scol,k,lift):
    a=float(flow(np.array(z),np.array(y)))+rng.normal(0,.09); t=np.linspace(0,1,6); lum=1+rng.normal(0,.13); back=np.array([-np.cos(a),np.sin(a)]); side=np.array([np.sin(a),np.cos(a)])
    q=np.linspace(-1,1,n); q=q[np.argsort(-np.abs(q))]+rng.normal(0,.06,n); l=L*(1-.38*q*q)*(1+rng.normal(0,.10,n)); w=W*q[:,None]*(1-(1-t)**2.2*.75)*(1-.28*t*t)+rng.normal(0,.0001,(n,1))*t
    P=np.array([z,y])+(t*l[:,None])[...,None]*back+w[...,None]*side; X,Yp=px(P[...,0],P[...,1]); p=(np.stack([X,Yp],-1)*16).astype(int).tolist()
    tt=(np.arange(5)+.5)/5; sh=(k*np.exp(-(q/.36)**2))[:,None]*(.55+.45*tt); g=(lum*(1+rng.normal(0,.07,n)))[:,None]*(.58+.50*tt)
    c=np.clip((col*(1-sh[...,None])+scol*sh[...,None])*g[...,None],0,255).tolist(); h=np.clip(lift+52*tt-26*np.abs(q)[:,None]+8*rng.normal(size=(n,1)),0,255).tolist()
    for a_,c1,h1 in zip(p,c,h):
        for m in range(5): th=(3,3,2,2,1)[m]; cv2.line(cv,a_[m],a_[m+1],c1[m],th,cv2.LINE_AA,4); cv2.line(ht,a_[m],a_[m+1],h1[m],th,cv2.LINE_AA,4)
cv=np.ascontiguousarray(np.clip(img,0,255).astype('u1')); ht=np.ascontiguousarray(H.astype('u1')); pts=[]; z=Z0-.004; row=0
while z<zb+(.0030 if name=='hawk' else .0112):
    fr=np.clip((zb-z)/(zb-Z0),0,1)**.8; st=.00045+.00105*fr; y=c_(z)-d_(z)*1.36+rng.uniform(0,st)
    while y<c_(z)+u_(z)*1.36: pts.append((z+rng.normal(0,st*.45),y+rng.normal(0,st*.3),fr)); y+=st*.95
    z+=st*1.15; row+=1
pts=np.array(pts); C,Sc,Kk=plumage(pts[:,0],pts[:,1]); dl=np.hypot(pts[:,0]-ez,pts[:,1]-ey)/R; gd=(pts[:,1]-gy(pts[:,0]))/.001; t_g=(gp[0,2]-pts[:,0])/(gp[0,2]-gp[-1,2])
for i in np.argsort(pts[:,0]):
    z,y,fr=pts[i]
    if dl[i]<.80: continue
    if name=='hawk' and -.05<t_g[i]<1.02 and -1.2*(1.1-t_g[i]*.6)<gd[i]<1.6*(1.15-t_g[i]*.65): continue                                       # bare lip
    bris=1.-.45*np.exp(-((dl[i]-1.7)/.7)**2)*(z>ez)*0; L=(.0020+.0080*fr)*bris; barbs(cv,ht,z,y,L,L*(.15+.05*fr),int(6+7*fr),C[i],Sc[i],float(Kk[i]),110)
img=cv.astype('f4'); H=ht.astype('f4')
# --- bare skin is laid in softly: lip along the mouth, eyelid edge
def lay(m,c,h):
    global img,H; img=mix(img,c,m); H=H*(1-m)+h*m
if name=='hawk':
    tg=(gp[0,2]-Z)/(gp[0,2]-gp[-1,2]); g=(Y-gy(Z))/.001+.10*noise((N,N),(40,90),7); wd=np.clip(1.75-1.0*tg,.3,2); m=(1-sm(np.abs(g-.12),wd*.62,wd*.95))*sm(tg,-.10,-.02)*(1-sm(tg,.86,1.04)); col=mix(np.ones((N,N,3))*yel,[186,112,14],.55*sm(-g,-.1,.8)+.25*sm(fine,.3,1.5)); col=mix(col,[96,58,22],.85*G(g,-.30*wd,.10)); lay(m*.96,col,150)
rr=np.hypot((Z-ez)/R,(Y-ey)/R); hair=.05*noise((N,N),(6,6),9); lay((1-sm(rr+hair,0.72,0.86)),np.ones((N,N,3))*([74,56,46] if name=='hawk' else [34,34,38]),120)
m=isb*1.; e=sm(z2-st_+.0003*fine,-.0005,.0005); lay(e*m,bill,128+6*grow+3*fine)
os.makedirs(out,exist_ok=True); cv2.imwrite(f'{out}/paint_{name}_head_color.png',np.clip(img,0,255).astype('u1')[...,::-1]); cv2.imwrite(f'{out}/paint_{name}_head_height.png',np.clip(H,0,255).astype('u1')); print(len(pts),'feathers')
