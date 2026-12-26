import json,struct,io
from PIL import Image
b=open('E:/3d model_arsiv/animals/realistic_deer_3d_model_2.0_demo_free_download.glb','rb').read(); n=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+n]); o=20+n+8
for i,im in enumerate(j['images']):
    v=j['bufferViews'][im['bufferView']]; a=v.get('byteOffset',0); x=Image.open(io.BytesIO(b[o+a:o+a+v['byteLength']])); print(i,x.size,x.mode); x.convert('RGB').save('tex%d.png'%i)
print(json.dumps(j['materials'])[:900])

import numpy as np
from PIL import Image, ImageFilter
im=Image.open('tex2.png'); a=np.asarray(im,float)/255; L=a@[.3,.59,.11]
knots=[0,.18,.4,.65,.85,1]
rgb=np.array([[8,6,5],[48,31,21],[104,66,41],[158,105,66],[192,142,98],[222,186,146]])/255.
rgb=rgb*.8+(rgb@[.3,.59,.11])[:,None]*.2*np.array([1.03,1,.95])
brown=np.stack([np.interp(L,knots,rgb[:,c]) for c in range(3)],-1)
S=2048/700; px=np.zeros((2048,2048))
def r(x0,y0,x1,y1,v): px[int(y0*S):int(y1*S),int(x0*S):int(x1*S)]=v
r(0,0,700,700,1)
r(280,0,352,108,0); r(352,0,500,110,0); r(552,0,600,55,0); r(130,105,185,145,0)   # tongue, teeth, hooves
r(590,305,690,406,0); r(645,404,692,440,0); r(0,400,55,458,0); r(550,448,606,500,0); r(105,568,190,655,0)
r(500,60,672,235,.55)          # face keeps some grey
r(312,82,370,165,.15); r(255,120,430,205,.35) # pale rump and tail
for x,y in((604,93),(548,140)): r(x-14,y-11,x+14,y+11,0) # eyes
m=np.asarray(Image.fromarray((px*255).astype('uint8')).filter(ImageFilter.GaussianBlur(14)),float)[...,None]/255
Image.fromarray(((a*(1-m)+brown*m).clip(0,1)*255).astype('uint8')).save('deer_color.png')
h=np.asarray(Image.fromarray((L*255).astype('uint8')).filter(ImageFilter.GaussianBlur(1)),float)/255
h=h-np.asarray(Image.fromarray((h*255).astype('uint8')).filter(ImageFilter.GaussianBlur(24)),float)/255
gx=(np.roll(h,-1,1)-np.roll(h,1,1))*4; gy=(np.roll(h,1,0)-np.roll(h,-1,0))*4
n=np.stack([-gx,-gy,np.ones_like(h)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
Image.fromarray(((n*.5+.5)*255).astype('uint8')).save('deer_normal.png')
