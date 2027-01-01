from pathlib import Path
import ctypes as C,json,numpy as np,os,time,hashlib
from PIL import Image
D=Path(__file__).resolve().parent.parent
A=D.parent/'cel-palette-trial'
ns={'__file__':str(A/'tests/real_cell_compare.py')}
exec(compile((A/'tests/real_cell_compare.py').read_text().split('frames=json.loads')[0],ns['__file__'],'exec'),ns)
F=ns['F'];ptr=ns['ptr'];peer=ns['peer'];aa=ns['aa'];key=ns['key'];hair=ns['hair'];brown=ns['brown'];exact=ns['exact'];pal0=ns['pal']
pal1=C.CDLL(str(D/'proof/libcelpalette.so')).cel_palette_render;pal1.argtypes=pal0.argtypes;pal1.restype=C.c_int
def run(real,fn,mode):ns['pal']=fn;t=time.perf_counter();o,dm,st=ns['palette'](*real,mode);return o,dm,st,(time.perf_counter()-t)*1000
def compare_real():
 rows=[];frames=json.loads((peer/'media/manifest.json').read_text());seen=set()
 for fr in frames:
  if fr['sha'] in seen:continue
  seen.add(fr['sha']);p=peer/'media'/f"{fr['sha']}.png";assert hashlib.sha256(p.read_bytes()).hexdigest()==fr['sha']
  orig=np.asarray(Image.open(p).convert('RGBA'),np.float32)/255.;orig[...,:3]*=orig[...,3:4];orig=np.ascontiguousarray(orig)
  s=aa(orig);a=key(s,hair,4);b=key(s,brown,4);r=[]
  for mode in range(3):
   # Alternate identical CPU work, static thread budget; median 3 samples.
   tm0=[];tm1=[]
   for i in range(3):
    q0,m0,st0,t0=run((s,a,b),pal0,mode);q1,m1,st1,t1=run((s,a,b),pal1,mode)
    assert exact(q0,q1) and np.array_equal(m0,m1) and st0==st1,(fr['frame'],mode,ns['md'](q0,q1),st0,st1)
    tm0.append(t0);tm1.append(t1)
   x={'mode':mode,'exact':True,'domain_exact':True,'stats_exact':True,'old_ms':tm0,'new_ms':tm1,'median_speedup':float(np.median(tm0)/np.median(tm1)),'old_median':float(np.median(tm0)),'new_median':float(np.median(tm1))};r.append(x)
   print(fr['frame'],x,flush=True)
  rows.append({'frame':fr['frame'],'sha':fr['sha'],'dimensions':[s.shape[1],s.shape[0]],'stats':st0,'modes':r})
 return rows
# Independent synthetic layouts, including sparse edge-connected fields, internal
# holes, isolated points, overlapping bounding boxes and fractional masks.
verify={'__file__':str(D/'tests/verify_palette.py'),'__name__':'compare'}
exec(compile((D/'tests/verify_palette.py').read_text(),verify['__file__'],'exec'),verify)
def synthetic():
 s0=C.CDLL(str(A/'proof/libcelpalette.so')).cel_palette_render;s1=C.CDLL(str(D/'proof/libcelpalette.so')).cel_palette_render
 for f in (s0,s1):f.argtypes=verify['f'].argtypes;f.restype=C.c_int
 rows=[];rng=np.random.default_rng(72);h,w=280,480;Y,X=np.mgrid[:h,:w]
 for i in range(14):
  if i==0:lab=np.where(X<240,0,1);active=np.ones_like(X,dtype=bool) # fallback dense
  else:
   active=np.zeros((h,w),bool);lab=np.zeros((h,w),int)
   for j in range(1+i%6):
    cx=int(rng.integers(0,w));cy=int(rng.integers(0,h));rx=int(rng.integers(12,80));ry=int(rng.integers(8,45))
    field=((X-cx)/rx)**2+((Y-cy)/ry)**2<1
    active|=field;lab[field]=np.where(X[field]<cx,0,1)
   active&=~((X-250)**2+(Y-100)**2<20**2)
  alp=np.where(active,np.where((X+Y)%17==0,.5,1.),0).astype(np.float32)
  im=verify['cell'](w,h,lab,alp);mask=np.where((Y%3==0)&active,alp*.77,alp).astype(np.float32)
  for mode in range(3):
   kw={'mode':mode,'width':[4,16,24,64,128][i%5],'ma':mask,'aa':i%5,'scale':(1 if i%2 else .5,1),'par':1 if i%3 else 1.25}
   verify['f']=s0;q0,m0,st0=verify['run'](im,**kw)
   verify['f']=s1;q1,m1,st1=verify['run'](im,**kw)
   assert exact(q0,q1) and np.array_equal(m0,m1) and st0==st1,(i,mode,verify['diff'](q0,q1),st0,st1)
   rows.append({'layout':i,'mode':mode,'bitExact':True,'stats':st0})
 print('Synthetic layouts',len(rows),'bit exact',flush=True);return rows
s=synthetic();r=compare_real();(D/'proof/sparse-exact-compare.json').write_text(json.dumps({'threads':os.environ.get('AC_CELBLUR_THREADS'),'synthetic':s,'actual_four':r},indent=2))
