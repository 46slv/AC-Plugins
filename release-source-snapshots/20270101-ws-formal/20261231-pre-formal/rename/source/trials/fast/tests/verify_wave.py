from pathlib import Path
import ctypes as C,numpy as np,json,hashlib,time
from PIL import Image
D=Path(__file__).resolve().parent.parent;R=D.parent/'cel-palette-trial'
v={'__file__':str(R/'tests/verify_palette.py'),'__name__':'compare'};exec(compile((R/'tests/verify_palette.py').read_text(),v['__file__'],'exec'),v)
F=v['F'];ptr=v['ptr'];Stats=v['Stats'];A=v['A'];ref=C.CDLL(str(D/'proof/libpicked.so')).cel_palette_render_boundary;ref.argtypes=v['f'].argtypes+[C.c_float];ref.restype=C.c_int
wave=C.CDLL(str(D/'proof/libwave.so')).fg_wave_cpu;wave.argtypes=[F,F,C.c_int,C.c_int,C.c_int,F,F,F,C.c_int,C.c_int,C.c_float,C.c_float,C.c_float,C.c_int,C.c_float,C.c_float,C.c_float,C.c_float];wave.restype=C.c_int
def run(im,colors,first,second,width,ma=None,mb=None,sx=1,sy=1,par=1,pm=1,amount=1):
 im=np.ascontiguousarray(im,np.float32);colors=np.ascontiguousarray(colors,np.float32);ma=None if ma is None else np.ascontiguousarray(ma,np.float32);mb=None if mb is None else np.ascontiguousarray(mb,np.float32)
 h,w=im.shape[:2];q=np.empty_like(im);r=np.empty_like(im);dom=np.zeros((h,w),np.uint8);st=Stats()
 assert ref(ptr(im),ptr(q),w,h,pm,ptr(ma),ptr(mb),ptr(colors),first,second,3,width,amount,.015,1,.08,0,1,sx,sy,par,dom.ctypes.data_as(C.POINTER(C.c_ubyte)),C.byref(st),0.)==1
 assert wave(ptr(im),ptr(r),w,h,pm,ptr(ma),ptr(mb),ptr(colors),first,second,width,amount,.015,1,.08,sx,sy,par)==1
 err=float(np.max(np.abs(q-r)));assert np.array_equal(q,r),(err,st.selected,st.changed)
 assert v['exact'](im[...,3],r[...,3]) and v['exact'](im[dom==0],r[dom==0]);return {'max_abs':err,'bitExact':True,'selected':st.selected,'changed':st.changed}
rows=[];rng=np.random.default_rng(77);h,w=96,160;Y,X=np.mgrid[:h,:w]
for i in range(12):
 label=np.where(Y<60,np.minimum(4,X//32),5+(X>=80))
 alpha=np.ones((h,w),np.float32);alpha[(X+Y)%7==0]=.5
 if i%3==1:alpha[(X>40)&(X<55)&(Y<50)]=0
 if i%3==2:alpha[((X-90)**2+(Y-45)**2)<260]=0
 im=v['cell'](w,h,label,alpha);im[5:8,15:20,:3]=[.01,.02,.015];im[10,10]=[8.,-2.,.5,0.]
 m0=np.where(Y<60,alpha,0).astype(np.float32);m1=np.where(Y>=60,alpha,0).astype(np.float32)
 if i%2:m0[:,20:30]*=.4
 sx,sy,par=[(1,1,1),(.5,1,2),(1,.5,1),(.75,.5,1.2)][i%4]
 r=run(im,A,5,2,[4,16,24,48][i%4],m0,m1,sx,sy,par,1,.75 if i%2 else 1);rows.append({'case':i,**r})
print('wave synthetic',len(rows),'bit exact',flush=True)
n={'__file__':str(R/'tests/real_cell_compare.py')};exec(compile((R/'tests/real_cell_compare.py').read_text().split('frames=json.loads')[0],n['__file__'],'exec'),n)
peer=n['peer'];seen=set();rr=[]
for fr in json.loads((peer/'media/manifest.json').read_text()):
 if fr['sha'] in seen:continue
 seen.add(fr['sha']);p=peer/'media'/f"{fr['sha']}.png";assert hashlib.sha256(p.read_bytes()).hexdigest()==fr['sha']
 raw=np.asarray(Image.open(p).convert('RGBA'),np.float32)/255.;raw[...,:3]*=raw[...,3:4];s=n['aa'](np.ascontiguousarray(raw));a=n['key'](s,n['hair'],4);b=n['key'](s,n['brown'],4)
 ys,xs=np.where(a[...,3]>0);# hair ROI; identical input region in both tests.
 y0=max(0,int(ys.min())-4);x0=max(0,int(xs.min())-4);y1=min(s.shape[0],y0+400);x1=min(s.shape[1],x0+400)
 t=time.perf_counter();r=run(s[y0:y1,x0:x1],n['cols'],5,2,23.6,a[y0:y1,x0:x1,3],b[y0:y1,x0:x1,3]);r['frame']=fr['frame'];r['source_sha']=fr['sha'];r['crop']=[x0,y0,x1,y1];r['combined_cpu_ms']=(time.perf_counter()-t)*1000;rr.append(r);print(r,flush=True)
(D/'proof/wave-parity.json').write_text(json.dumps({'synthetic':rows,'actual_same_crop':rr,'scope':'Local explicit swatches, AA bridge0, narrow protection0, tone0; CPU emulation of same scalar wavefront vs fixed picked-mean Dijkstra. No CUDA executed.'},indent=2))
