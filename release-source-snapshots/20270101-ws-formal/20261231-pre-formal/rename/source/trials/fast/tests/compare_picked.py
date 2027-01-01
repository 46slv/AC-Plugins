from pathlib import Path
import ctypes as C,numpy as np,json,hashlib,time
from PIL import Image
D=Path(__file__).resolve().parent.parent;R=D.parent/'cel-palette-trial'
n={'__file__':str(R/'tests/real_cell_compare.py')};exec(compile((R/'tests/real_cell_compare.py').read_text().split('frames=json.loads')[0],n['__file__'],'exec'),n)
peer=n['peer'];ptr=n['ptr'];old=C.CDLL(str(D.parent/'cel-palette-canonical-trial/proof/libcelpalette.so')).cel_palette_render_boundary;new=C.CDLL(str(D/'proof/libpicked.so')).cel_palette_render_boundary
for f in (old,new):f.argtypes=n['pal'].argtypes+[C.c_float];f.restype=C.c_int
def run(s,a,b,f,guard):
 h,w=s.shape[:2];ma=None if a is None else np.ascontiguousarray(a,np.float32);mb=None if b is None else np.ascontiguousarray(b,np.float32);o=np.empty_like(s);dm=np.zeros((h,w),np.uint8);st=n['Stats']();t=time.perf_counter()
 assert f(ptr(s),ptr(o),w,h,1,ptr(ma),ptr(mb),ptr(n['cols']),5,2,3,23.6,1,.02,1,.08,2,1,1,1,1,dm.ctypes.data_as(C.POINTER(C.c_ubyte)),C.byref(st),guard)==1
 return o,dm,(time.perf_counter()-t)*1000
# Exact palette swatches synthetic, no ambiguity.
X,Y=np.meshgrid(np.arange(240),np.arange(96));h,w=X.shape;lab=np.where(Y<70,np.minimum(4,X//48),5+(X>=120));s=np.concatenate([n['cols'][lab],np.ones((h,w,1),np.float32)],axis=2);q0,d0,_=run(s,None,None,old,0);q1,d1,_=run(s,None,None,new,0)
print('Exact picked palette fixture max difference',n['md'](q0,q1),flush=True);assert np.max(np.abs(q0-q1))<1e-6 and np.array_equal(d0,d1)
rows=[];seen=set()
for fr in json.loads((peer/'media/manifest.json').read_text()):
 if fr['sha'] in seen:continue
 seen.add(fr['sha']);p=peer/'media'/f"{fr['sha']}.png";assert hashlib.sha256(p.read_bytes()).hexdigest()==fr['sha']
 raw=np.asarray(Image.open(p).convert('RGBA'),np.float32)/255;raw[...,:3]*=raw[...,3:4];s=n['aa'](np.ascontiguousarray(raw));a=n['key'](s,n['hair'],4);b=n['key'](s,n['brown'],4);ma=a[...,3];mb=b[...,3];sel=(ma>0)|(mb>0)
 ref,d0,t0=run(s,ma,mb,old,0);q,d1,t1=run(s,ma,mb,new,0);protected,_,_=run(s,ma,mb,old,.5)
 assert np.array_equal(d0,d1)and n['exact'](q[...,3],s[...,3])and n['exact'](q[~sel],s[~sel])and n['exact'](q[d0==0],s[d0==0])
 r={'frame':fr['frame'],'source_sha':fr['sha'],'same_unprotected_mean_vs_picked':n['md'](q[...,:3],ref[...,:3],sel),'prior_default_half_protect_vs_picked':n['md'](q[...,:3],protected[...,:3],sel),'scope_alpha_exact':True,'old_ms':t0,'picked_ms':t1};rows.append(r);print(r,flush=True)
(D/'proof/real-private/picked-actual-four.json').write_text(json.dumps(rows,indent=2));assert len(rows)==4
