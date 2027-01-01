"""Compare v1.1 versus continuous secondary-contact profile."""
import ctypes as C
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
D=Path(__file__).resolve().parent
libs={}
for k in ('reference-v11','candidate'):
    m=C.CDLL(str(D/(k+'.so')))
    f=m.celblur_cpu
    f.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_float,C.c_float,C.c_int,C.c_int,C.c_int,C.c_float,C.c_int,C.c_float,C.c_void_p,C.c_int]
    f.restype=C.c_int;libs[k]=f
A=np.array([.76,.55,.34,1],np.float32);B=np.array([.44,.28,.16,1],np.float32);C3=np.array([.27,.19,.15,1],np.float32)
D3=np.array([.08,.45,.62,1],np.float32);INK=np.array([.02,.015,.012,1],np.float32)
pair=np.ascontiguousarray([A[:3],B[:3]],np.float32)
def run(im,engine,r,mode=0):
    im=np.ascontiguousarray(im,np.float32);out=np.empty_like(im)
    code=libs[engine](im.ctypes.data,out.ctypes.data,im.shape[1],im.shape[0],r,0,1,1,mode,.015,1,.08,pair.ctypes.data,0)
    assert code==0;return out
def colorimg(im):
    y,x=np.indices(im.shape[:2]);k=np.where((x//10+y//10)%2==0,.68,.53)[...,None]
    return Image.fromarray((np.clip(im[:,:,:3]+(1-im[:,:,3:])*k,0,1)*255+.5).astype(np.uint8),'RGB')
cases=[];panels=[]
def maxd(a,b):return float(np.max(np.abs(a-b)))
# 3 flat colours with middle band narrower than boundary width.
for middle in [2,4,8,16,24,40,64]:
    h,w=110,320;x0=140;x1=x0+middle
    s=np.zeros((h,w,4),np.float32);s[12:98,10:x0]=A;s[12:98,x0:x1]=B;s[12:98,x1:310]=C3
    r=48.;old=run(s,'reference-v11',r);new=run(s,'candidate',r)
    a=old[h//2,:,0:3];b=new[h//2,:,0:3]
    oldsteps=np.abs(np.diff(a,axis=0));newsteps=np.abs(np.diff(b,axis=0))
    seamold=float(max(oldsteps[x0-1].max(),oldsteps[x1-1].max()))
    seamnew=float(max(newsteps[x0-1].max(),newsteps[x1-1].max()))
    maxold=float(oldsteps[10:309].max());maxnew=float(newsteps[10:309].max())
    monotone=bool(np.all(np.diff(b[11:308],axis=0)<=1e-6))
    cases.append({'case':'three_band_'+str(middle),'old_seam':seamold,'new_seam':seamnew,'old_max_step':maxold,'new_max_step':maxnew,'monotone':monotone,'alpha_equal':bool(np.array_equal(s[:,:,3],new[:,:,3]))})
    if middle in (8,24,40):panels.append((f'Three shades / middle {middle}px, width 48px',s,old,new,a,b))
# curved hair / narrower middle region, line and detached island.
h,w=208,358;yy,xx=np.indices((h,w));shape=((xx-172)/151)**2+((yy-104)/87)**2<=1
l1=115+12*np.sin(yy*.055);l2=l1+11+8*np.sin(yy*.043)
s=np.zeros((h,w,4),np.float32);s[shape&(xx<l1)]=A;s[shape&(xx>=l1)&(xx<l2)]=B;s[shape&(xx>=l2)]=C3
inner=((xx-172)/148)**2+((yy-104)/84)**2<=1;s[shape&~inner]=INK
island=((xx-334)/4)**2+((yy-104)/14)**2<=1;s[island]=D3
old=run(s,'reference-v11',42);new=run(s,'candidate',42)
cases.append({'case':'curved_three_shades','line_delta':maxd(new[shape&~inner],s[shape&~inner]),'island_delta':maxd(new[island],s[island]),'alpha_equal':bool(np.array_equal(s[:,:,3],new[:,:,3]))})
panels.append(('Curved narrow hair shade / detached island',s,old,new,None,None))
# Selected pair and no cross-gap.
s=np.zeros((120,320,4),np.float32);s[15:105,10:120]=A;s[15:105,120:190]=B;s[15:105,190:255]=C3;s[15:105,257:310]=D3
old=run(s,'reference-v11',42,1);new=run(s,'candidate',42,1)
cases.append({'case':'pair_and_gap','third_delta':maxd(new[15:105,190:255],s[15:105,190:255]),'island_delta':maxd(new[15:105,257:310],s[15:105,257:310]),'alpha_equal':bool(np.array_equal(s[:,:,3],new[:,:,3]))})
panels.append(('Selected Pair / third color and gap unchanged',s,old,new,None,None))
# Contact sheet plus RGB line trace for narrow bands.
cellw=400;rowh=213;H=74+rowh*len(panels);im=Image.new('RGB',(cellw*3,H),(24,25,30));dr=ImageDraw.Draw(im)
fontpath='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
boldpath='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
f=ImageFont.truetype(fontpath,15);title=ImageFont.truetype(boldpath,20)
dr.text((12,12),'AC CelBlur | continuous contact mixing (synthetic)',font=title,fill='white')
for j,t in enumerate(('Source','v1.1 overlap','v1.2 smooth overlap')):dr.text((j*cellw+12,45),t,font=f,fill=(215,220,226))
for k,(name,s,a,b,ta,tb) in enumerate(panels):
    y=74+rowh*k;dr.text((12,y),name,font=f,fill='white')
    for j,arr in enumerate((s,a,b)):
        show=colorimg(arr)
        if ta is None:
            zoom=min((cellw-20)/show.width,(rowh-30)/show.height)
        else:zoom=min((cellw-20)/show.width,116/show.height)
        show=show.resize((int(show.width*zoom),int(show.height*zoom)),Image.Resampling.NEAREST)
        im.paste(show,(cellw*j+(cellw-show.width)//2,y+22))
    if ta is not None:
        for j,trace in enumerate((ta,tb),1):
            xoff=j*cellw+15;yoff=y+140;ww=cellw-30;hh=59
            dr.rectangle((xoff,yoff,xoff+ww,yoff+hh),outline=(100,100,100))
            # Crop the boundary neighborhood; identical scales old/new.
            sub=trace[90:240]
            for c,col in enumerate(((255,105,100),(120,240,135),(106,175,255))):
                pts=[(xoff+i*(ww-1)/(len(sub)-1),yoff+hh*(1-float(v))) for i,v in enumerate(sub[:,c])]
                dr.line(pts,fill=col,width=2)
im.save(D/'smooth-contact-comparison.png')
res={'cases':cases,'passed':all(c['alpha_equal'] for c in cases) and all(c.get('line_delta',0)==0 and c.get('island_delta',0)==0 and c.get('third_delta',0)==0 for c in cases) and all(c.get('monotone',True) and c.get('new_seam',0)<=0.0002 for c in cases) and all(c['new_max_step']<=c['old_max_step'] for c in cases if c['case'].startswith('three_band_') and c['case']!='three_band_64')}
(D/'smooth-results.json').write_text(json.dumps(res,indent=2))
print(json.dumps(res))
assert res['passed']
