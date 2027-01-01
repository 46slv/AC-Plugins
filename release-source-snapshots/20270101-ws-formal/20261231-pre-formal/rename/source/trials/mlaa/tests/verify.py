from pathlib import Path
from zipfile import ZipFile
import hashlib,ctypes as C,numpy as np,json,time,statistics,io
from PIL import Image
D=Path(__file__).resolve().parent.parent
reference=D.parent/'ac-aa-detail-protect-20261230'
# Only use already-authorized peer's exact scene/resize helper definitions.
import os
wd=Path.cwd();os.chdir(reference)
ns={};exec((reference/'evaluate.py').read_text().split('results=')[0],ns);os.chdir(wd)
scene,area_sample,resize,assoc=map(ns.get,['scene','area_sample','resize','assoc'])
o=C.CDLL(str(D/'build/libfuseoracle.so')).preserve_filter;o.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int]
o.restype=None
f=C.CDLL(str(D/'build/libpreserve.so')).mlaa_preserve_render;f.argtypes=o.argtypes;f.restype=C.c_int
def exact(a,b):return np.array_equal(a.view('u4'),b.view('u4'))
def render(a,protect,show,oracle=False):
 a=np.ascontiguousarray(a,np.float32);q=np.empty_like(a);h,w=a.shape[:2]
 t=time.perf_counter();res=(o if oracle else f)(a.ctypes.data,q.ctypes.data,w,h,protect,show);ms=(time.perf_counter()-t)*1000
 if not oracle:assert res==1
 return q,ms
def check(a,p,show):
 e,t=render(a,p,show,True);q,ms=render(a,p,show)
 assert exact(q,e),(p,show,np.max(abs(q-e)))
 assert exact(q[...,3],a[...,3])
 return q,ms,t
cases=[]
for cname in ['taper','black_slope','opaque_lines','third_junction','equiluma','diagonal_fill','semi_ink']:
 for dx,dy in [(0,0),(.25,.4),(.5,.25),(.75,.75)]:
  y,x=np.indices((96,100),dtype=np.float32);raw,roles=scene(x+.5,y+.5,cname,dx,dy)
  native=area_sample(cname,120,116,1.2,16,dx,dy,True)
  for tag,a in [('hard',raw),('linear',resize(native,100,96))]:
   for p in [0,1]:
    q,ms,t=check(a,p,0)
    cases.append({'fixture':cname,'phase':[dx,dy],'kind':tag,'protect':p,'exact':True,'changed_rgb':int((np.max(abs(q[...,:3]-a[...,:3]),axis=2)>1e-6).sum())})
   check(a,1,1);cases.append({'fixture':cname,'phase':[dx,dy],'kind':tag,'showEdges':1,'exact':True})
rng=np.random.default_rng(445)
for i in range(50):
 a=rng.choice(np.array([0.,.15,.45,.63,.75,1.],np.float32),(rng.integers(5,45),rng.integers(5,48),4));a[...,:3]*=a[...,3:]
 for p in [0,1]:
  check(a,p,0);check(a,p,1)
  cases.append({'random':i,'protect':p,'both_render_and_debug_exact':True})
# Exact small dots and thin line, alongside a clearly smoothable large diagonal.
a=np.zeros((80,110,4),np.float32);a[...,:3]=[.22,.17,.14];a[...,3]=1
Y,X=np.mgrid[:80,:110];a[X>50+Y//3,:3]=[.82,.65,.45]
a[18,15,:3]=[.95,.89,.78];a[30,23:25,:3]=[.95,.89,.78];a[21:38,30,:3]=[.91,.9,.78];a[42:60,30:32,:3]=[.91,.9,.78]
on,_,_=check(a,1,0);off,_,_=check(a,0,0)
dots=np.zeros(a.shape[:2],bool);dots[18,15]=True;dots[30,23:25]=True;dots[21:38,30]=True;dots[42:60,30:32]=True
assert exact(on[dots],a[dots]);assert np.any(np.max(abs(off[dots]-a[dots]),axis=1)>1e-5)
detail={'seeds':int(dots.sum()),'on_changed':int((np.max(abs(on[dots]-a[dots]),axis=1)>1e-6).sum()),'off_changed':int((np.max(abs(off[dots]-a[dots]),axis=1)>1e-6).sum()),'large_diagonal_change_on':int((np.max(abs(on[:,40:]-a[:,40:]),axis=-1)>1e-6).sum())}
# Nonfinite/hidden/HDR normal pass exact. Show-edges diagnostic is deliberately not normal image output.
bad=np.ones((16,19,4),np.float32);bad[...,:3]=[.3,.25,.17];bad[3,3]=[np.nan,.2,.3,1];bad[7,7]=[2,-1,.3,1];bad[11,11]=[9,-2,3,0];bad[14,4,3]=np.nan;bad[12,2,3]=.2
for p in [0,1]:
 q,_,_=check(bad,p,0);assert exact(q,bad)
print('synthetic',len(cases),'record rows',detail,flush=True)
# Existing authorized original PNGs in the fixed portable QA archive; no extracted files.
portable=reference/'portable.zip';assert hashlib.sha256(portable.read_bytes()).hexdigest()=='058943e2078674b312dcc30cc556783ca0477ca63c5690482a9665caa318bffc'
aa=C.CDLL(str(D.parent/'ac-colorkey-region-v12-20261230/real_bridge.so')).aaa_premul;aa.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int]
real=[]
with ZipFile(portable) as z:
 for frame in ['0003','0008','0011']:
  name=next(x for x in z.namelist() if x.endswith(frame+'.png'));raw=z.read(name);a=np.asarray(Image.open(io.BytesIO(raw)).convert('RGBA'),np.float32)/255
  pm=np.ascontiguousarray(assoc(a));key=np.empty_like(pm);aa(pm.ctypes.data,key.ctypes.data,key.shape[1],key.shape[0]);assert exact(pm[...,3],key[...,3])
  s=resize(key,1920,1080);r={'frame':frame,'source_sha':hashlib.sha256(raw).hexdigest(),'dimensions':[1920,1080],'settings':[]}
  for p in [0,1]:
   q,ms,t=check(s,p,0);changed=int((np.max(abs(q[...,:3]-s[...,:3]),axis=2)>1e-6).sum())
   times=[render(s,p,0)[1] for _ in range(3)] if frame=='0003' else []
   r['settings'].append({'protect':p,'bitExactFuseCPU':True,'alphaExact':True,'changed_rgb_gt1e-6':changed,'initial_cpu_ms':ms,'direct_fuse_cpu_ms':t,'warm_cpu_ms':times,'warm_median':statistics.median(times) if times else None})
  q,_,_=check(s,1,1);r['diagnostic_exact']=True
  real.append(r);print(r,flush=True)
h,w=1080,1920;Y,X=np.mgrid[:h,:w];lab=(X//16+(Y*3//2)//16)%3
pal=np.array([[.22,.18,.14],[.85,.68,.42],[.4,.7,.28]],np.float32)
dense=np.concatenate([pal[lab],np.ones((h,w,1),np.float32)],axis=2)
perf=[]
for protect in [0,1]:
 _,t,u=check(dense,protect,0);ms=[render(dense,protect,0)[1]for _ in range(3)]
 perf.append({'protect':protect,'dense_FHD_cpu_ms':ms,'median':statistics.median(ms),'fixed_fuse_initial_ms':u})
print('dense CPU',perf,flush=True)
(D/'proof/fuse-parity-ofx.json').write_text(json.dumps({'case_rows':len(cases),'cases':cases,'intentional_test':detail,'real_FHD':real,'dense_FHD':perf,'scope':'Cloud CPU port vs literal fixed Fuse CPU oracle; no Resolve or native CUDA execution; synthetic and original PNGs already authorized; exact image pixel grid.'},indent=2))
