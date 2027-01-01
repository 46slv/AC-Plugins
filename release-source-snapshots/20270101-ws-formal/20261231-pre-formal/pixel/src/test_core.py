import ctypes as C, numpy as np, pathlib, time, json, os, math
from PIL import Image, ImageDraw, ImageFont
root=pathlib.Path(__file__).resolve().parent; build=root/'build'
lib=C.CDLL(str(build/'ACPixelSortCandidate.ofx'))
class Params(C.Structure):
 _fields_=[('direction',C.c_float),('low',C.c_float),('high',C.c_float),('mix',C.c_float),('mode',C.c_int),('maxSegment',C.c_int),('centerX',C.c_float),('centerY',C.c_float),('sizeX',C.c_float),('sizeY',C.c_float)]
 def __init__(self, **kw):
  super().__init__(0,.25,1,1,0,96,.5,.5,1,1)
  for k,v in kw.items():setattr(self,k,v)
f=lib.acps_render
f.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.POINTER(Params),C.c_int,C.c_float,C.c_float,C.c_float]
f.restype=C.c_int
def render(x,p,mask=None,pm=False,scale=(1,1),par=1,inplace=False):
 x=np.ascontiguousarray(x,np.float32);out=x.copy() if inplace else np.zeros_like(x)
 if inplace:x=out
 if mask is not None:mask=np.ascontiguousarray(mask,np.float32)
 assert f(x.ctypes.data,out.ctypes.data,None if mask is None else mask.ctypes.data,x.shape[1],x.shape[0],C.byref(p),int(pm),*scale,par)==1
 return out
checks=[]
def ck(ok, name):
 assert bool(ok),name
 checks.append(name)
def equal(a,b):return np.array_equal(a,b,equal_nan=(a.dtype.kind in "fc" and b.dtype.kind in "fc"))
x=np.array([[[v,v,v,1] for v in [0.9,.3,.7,.1,.8,.4,.6,.2]]],np.float32)
p=Params(low=.2,high=1,maxSegment=3)
o=render(x,p)
ck(np.allclose(o[0,:,0],[.3,.7,.9,.1,.4,.6,.8,.2]),'bounded horizontal runs')
rev=render(x,Params(direction=180,low=-1,high=1,maxSegment=8))
ck(np.allclose(rev[0,:,0],sorted(x[0,:,0],reverse=True)),'reverse direction')
v=render(x.transpose(1,0,2),Params(direction=90,low=-1,high=1,maxSegment=8))
ck(np.allclose(v[:,0,0],sorted(x[0,:,0])),'vertical direction')
a=x.copy();a[0,3]=[99,-7,4,0]
o=render(a,Params(low=-1,high=10,maxSegment=8))
ck(equal(o[0,3],a[0,3]),'transparent barrier / hidden RGB untouched')
mask=np.array([[1,1,0,1,.5,1,1,0]],np.float32)
o=render(x,Params(low=-1,high=1,maxSegment=8),mask)
ck(equal(o[:,mask[0]==0],x[:,mask[0]==0]),'hard mask exclusions exact')
ck(np.allclose(o[0,4,0],(.8+.4)*.5),'soft mask controls individual destination mix')
p=Params(low=-1,high=10,maxSegment=8,mix=0);ck(equal(render(a,p),a),'zero Mix exact')
ck(equal(render(a,Params(low=2,high=1)),a),'reversed thresholds identity')
ck(equal(render(a,Params(low=-1,high=10,sizeX=0)),a),'empty region identity')
p=Params(low=-1,high=2,centerX=.5,sizeX=.5)
o=render(x,p);ck(equal(o[0,[0,1,6,7]],x[0,[0,1,6,7]]),'local rectangle exact outside')
# Tie-breaking must keep original order when brightness keys are equal but hues differ.
t=np.array([[[1,0,0,1],[0,1,0,1],[0,0,1,1]]],np.float32)
ck(equal(render(t,Params(mode=2,low=0,high=2)),t),'stable ties')
pm=np.array([[[4,2,-1,.5],[.2,.1,.1,.25],[3,-1,0,1]]],np.float32)
o=render(pm,Params(mode=2,low=-10,high=20,maxSegment=8),pm=True)
ck(equal(o[...,3],pm[...,3]),'premultiplied alpha exactly preserved')
ck(np.allclose(o[0,0,:3],pm[0,1,:3]/.25*.5),'straight color re-associated with destination alpha')
ck(o[:,:,:3].max()>1 and o[:,:,:3].min()<0,'signed HDR not clamped')
bad=pm.copy();bad[0,1,0]=np.nan
ck(np.isnan(render(bad,Params(low=-64,high=64),pm=True)[0,1,0]),'invalid source never migrates or leaks')
rng=np.random.default_rng(23);r=rng.uniform(-.2,2,(31,53,4)).astype(np.float32);r[...,3]=rng.uniform(.05,1,(31,53))
for di in [0,29,45,78,135,181,-40,-90,315]:
 pp=Params(direction=di,low=-64,high=64,maxSegment=64)
 rr=render(r,pp)
 ck(equal(rr[...,3],r[...,3]),f'alpha fixed {di}')
 # Every RGB triple appears once, despite arbitrary angle; alpha is intentionally independent.
 src=np.sort(np.ascontiguousarray(r[...,:3]).view(np.dtype((np.void,12))).ravel())
 dst=np.sort(np.ascontiguousarray(rr[...,:3]).view(np.dtype((np.void,12))).ravel())
 ck(equal(src,dst),f'no duplicated/lost RGB {di}')
 ck(equal(rr,render(r,pp)),f'deterministic {di}')
 ck(equal(rr,render(r,pp,inplace=True)),f'in-place parity {di}')
# Full-frame FHD and UHD benchmark. Fixture uses varied, including ineligible runs.
bench=[]
for h,w in [(1080,1920),(2160,3840)]:
 y,xg=np.mgrid[:h,:w];b=np.empty((h,w,4),np.float32);b[...,0]=(np.sin(xg/19)+1)*.5;b[...,1]=(np.cos(y/47)+1)*.5;b[...,2]=(xg%211)/211;b[...,3]=1
 del y,xg
 for d,lim in [(0,48),(33,96),(90,256)]:
  pp=Params(direction=d,maxSegment=lim)
  _=render(b,pp)
  ts=[]
  for i in range(5 if h==1080 else 3):
   t=time.perf_counter();out=render(b,pp);ts.append((time.perf_counter()-t)*1000)
  bench.append(dict(resolution=f'{w}x{h}',angle=d,max_segment=lim,min_ms=min(ts),median_ms=float(np.median(ts)),max_ms=max(ts)))
  ck(equal(out[...,3],b[...,3]),f'large alpha {w} {d}')
 del b,out
# Original synthetic graphic-montage fixture, no external art.
w,h=720,400;im=Image.new('RGB',(w,h),'#10192b');dr=ImageDraw.Draw(im)
for j in range(h):
 t=j/h;dr.line((0,j,w,j),fill=(int(19+40*t),int(24+40*t),int(48+60*t)))
dr.ellipse((430,-75,760,255),fill='#ffbf88')
for n in range(18):
 bx=n*44-20; top=220+(n*73)%110
 dr.rectangle((bx,top,bx+37,h),fill=('#243649' if n%3 else '#1e222f'))
 for yy in range(top+8,h-9,14):
  for xx in range(bx+5,bx+32,9):
   if (xx+yy+n)%5:dr.rectangle((xx,yy,xx+3,yy+6),fill=('#4ad1d9' if n%2 else '#ff835d'))
dr.polygon([(35,350),(220,65),(325,245),(408,90),(590,370)],fill='#6aa0be')
dr.polygon([(124,342),(220,65),(247,162),(220,207),(180,195)],fill='#e6e3de')
for k in range(24):dr.line((0,150+k*8,400,70+k*12),fill=(150+k*3,70+k*4,125+k*3),width=2)
dr.rectangle((0,372,719,399),fill='#050e1d')
raw=np.asarray(im,np.float32)/255
lin=np.where(raw<=.04045,raw/12.92,((raw+.055)/1.055)**2.4)
img=np.concatenate([lin,np.ones((h,w,1),np.float32)],axis=-1)
xg,yg=np.meshgrid(np.arange(w),np.arange(h))
m=np.clip((1-np.sqrt(((xg-420)/360)**2+((yg-195)/220)**2))*4,0,1).astype(np.float32)
def display(z):
 a=np.clip(z[...,:3],0,1)
 a=np.where(a<=.0031308,a*12.92,1.055*a**(1/2.4)-.055)
 return Image.fromarray(np.uint8(np.clip(a*255+.5,0,255)),mode='RGB')
samples=[('SOURCE',img),('HORIZONTAL / LUMA',render(img,Params(low=.035,high=.92,maxSegment=104))),('ANGLE 32° / SATURATION',render(img,Params(direction=32,mode=1,low=.2,high=.95,maxSegment=88))),('LOCAL MASK / MIX 0.8',render(img,Params(direction=-10,low=.03,high=1,mix=.8,maxSegment=160),m))]
panel=Image.new('RGB',(w*2,h*2+76),'#11151c');draw=ImageDraw.Draw(panel)
try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18)
except:font=None
for i,(label,s) in enumerate(samples):
 col=i%2;row=i//2;xx=col*w;yy=row*(h+38)
 draw.text((xx+12,yy+7),label,fill='#eeeeee',font=font)
 panel.paste(display(s),(xx,yy+38))
panel.save(build/'comparison.png')
report=dict(checks=len(checks),details=checks,benchmarks=bench,thread_count=os.environ.get('OMP_NUM_THREADS','default'),timing_scope='ctypes call + output allocation + CPU core; no Resolve host or GPU',fixture='synthetic graphic only')
(build/'cpu-report.json').write_text(json.dumps(report,indent=2))
print(f'CPU PASS {len(checks)} checks')
print(json.dumps(bench,indent=2))
