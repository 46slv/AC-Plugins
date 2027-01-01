from pathlib import Path
import ctypes as C,numpy as np,time,json,hashlib
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent;R=D.parent/'cel-palette-trial'
v={'__file__':str(R/'tests/verify_palette.py'),'__name__':'compare'}
exec(compile((R/'tests/verify_palette.py').read_text(),v['__file__'],'exec'),v)
F=v['F'];ptr=v['ptr'];Stats=v['Stats'];A=v['A']
ref=C.CDLL(str(D/'proof/libcanonical.so')).cel_palette_render_boundary;ref.argtypes=v['f'].argtypes+[C.c_float];ref.restype=C.c_int
lib=C.CDLL(str(D/'proof/libregionwave.so'))
wave=lib.fg_wave_cpu;wave.argtypes=[F,F,C.c_int,C.c_int,C.c_int,F,F,F,C.c_int,C.c_int,C.c_float,C.c_float,C.c_float,C.c_int,C.c_float,C.c_float,C.c_float,C.c_float];wave.restype=C.c_int
region=lib.fg_region_cpu;region.argtypes=wave.argtypes+[C.POINTER(C.c_ulonglong)];region.restype=C.c_int
def render(im,colors,first,second,width,ma,mb,sx=1,sy=1,par=1,pm=1,amount=1,full=False,guard=0,aaBridge=0):
 im=np.ascontiguousarray(im,np.float32);colors=np.ascontiguousarray(colors,np.float32);ma=None if ma is None else np.ascontiguousarray(ma,np.float32);mb=None if mb is None else np.ascontiguousarray(mb,np.float32)
 h,w=im.shape[:2];q=np.empty_like(im);r=np.empty_like(im);dom=np.zeros((h,w),np.uint8);st=Stats()
 t=time.perf_counter();assert ref(ptr(im),ptr(q),w,h,pm,ptr(ma),ptr(mb),ptr(colors),first,second,3,width,amount,.015,1,.08,aaBridge,1,sx,sy,par,dom.ctypes.data_as(C.POINTER(C.c_ubyte)),C.byref(st),guard)==1
 refms=(time.perf_counter()-t)*1000
 if guard or aaBridge:return q,{'cpu_core_ms':refms,'selected':st.selected,'changed':st.changed,'bridge':st.bridge}
 stats=(C.c_ulonglong*5)()
 t=time.perf_counter();assert region(ptr(im),ptr(r),w,h,pm,ptr(ma),ptr(mb),ptr(colors),first,second,width,amount,.015,1,.08,sx,sy,par,stats)==1
 rms=(time.perf_counter()-t)*1000
 if not v['exact'](q,r):raise AssertionError((float(np.max(np.abs(q-r))),st.selected,st.changed,width,sx,sy,par,pm))
 fullms=None
 if full:
  t=time.perf_counter();z=np.empty_like(im);assert wave(ptr(im),ptr(z),w,h,pm,ptr(ma),ptr(mb),ptr(colors),first,second,width,amount,.015,1,.08,sx,sy,par)==1
  fullms=(time.perf_counter()-t)*1000;assert v['exact'](z,r)
 assert v['exact'](im[...,3],r[...,3]) and v['exact'](im[dom==0],r[dom==0])
 row={'bitExact':True,'selected':st.selected,'changed':st.changed,'width':width,'scale':[sx,sy,par],'pm':pm,'region_area':stats[0],'full_color_area':stats[1],'active_colors':stats[2],'early_cpu_visited':stats[3],'fixed_step_count':stats[4],'area_ratio':float(stats[0]/stats[1])if stats[1] else 0,'cpu_region_ms':rms,'cpu_dijkstra_ms':refms,'cpu_full_wave_ms':fullms}
 return r,row
rows=[];rng=np.random.default_rng(547)
for i in range(32):
 h,w=91,157;Y,X=np.mgrid[:h,:w]
 if i%4==0:label=np.where(Y<56,np.minimum(4,X//31),5+(X>=78))
 elif i%4==1:label=np.where(Y<56,(X//5+Y//7)%5,5+(X>=78))
 elif i%4==2:label=np.where(Y<56,np.where((X-72)**2+(Y-30)**2<300,1,0),5+(X>=78));label[22:31,40:62]=2
 else:label=np.where(X<75,0,5);label[20:24,30:35]=1
 alpha=np.ones((h,w),np.float32);alpha[(X+Y)%7==0]=.5;alpha[(X>37)&(X<40)&(Y<44)]=0
 if i%3==0:alpha[((X-90)**2+(Y-45)**2)<260]=0
 im=v['cell'](w,h,label,alpha);im[5:8,15:20,:3]=[.01,.02,.015];im[10,10]=[8.,-2.,.5,0.]
 m0=np.where(label<5,alpha,0).astype(np.float32);m1=np.where(label>=5,alpha,0).astype(np.float32)
 if i%2:m0[:,20:30]*=.4
 sx,sy,par=[(1,1,1),(.5,1,2),(1,.5,1),(.75,.5,1.2),(1,1,2),(.25,.25,1),(.5,1,1.3),(1,.8,.8)][i%8]
 width=[4,16,23.6,32,64,100,128,1.25][(i//4+i)%8];pm=1
 if i%5==0:pm=0;im[...,:3]=np.divide(im[...,:3],im[...,3:4],out=im[...,:3].copy(),where=im[...,3:4]>0)
 _,r=render(im,A,5,2,width,m0,m1,sx,sy,par,pm,.75 if i%2 else 1,True);rows.append({'case':i,**r})
print('SYNTH',len(rows),'exact old full and Dijkstra',flush=True)
# Private actual approved copies. Correct packed layout is hair 5 then brown 2 then unused.
n={'__file__':str(R/'tests/real_cell_compare.py')};exec(compile((R/'tests/real_cell_compare.py').read_text().split('frames=json.loads')[0],n['__file__'],'exec'),n)
peer=n['peer'];seen=set();rr=[]
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',18);small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
sheet=Image.new('RGB',(1490,1616),(24,24,27));dr=ImageDraw.Draw(sheet)
dr.text((12,8),'CORRECTED PALETTE | Cloud CPU reference, same 4 native frames | Width 23.6px',font=font,fill='white')
for j,s in enumerate(['AAA source','Contact v1.3 core + RGB replacement','Signed CPU / guard 0.5','Fast CPU / no narrow guard']):dr.text((12+j*372,41),s,font=small,fill='white')
for fr in json.loads((peer/'media/manifest.json').read_text()):
 if fr['sha'] in seen:continue
 seen.add(fr['sha']);p=peer/'media'/f"{fr['sha']}.png";assert hashlib.sha256(p.read_bytes()).hexdigest()==fr['sha']
 raw=np.asarray(Image.open(p).convert('RGBA'),np.float32)/255.;raw[...,:3]*=raw[...,3:4];s=n['aa'](np.ascontiguousarray(raw));a=n['key'](s,n['hair'],4);b=n['key'](s,n['brown'],4)
 # Actual Contact core comparison, and independently corrected Signed palette.
 fast,r=render(s,n['cols'],5,2,23.6,a[...,3],b[...,3],full=False)
 signed,sr=render(s,n['cols'],5,2,23.6,a[...,3],b[...,3],guard=.5,aaBridge=2)
 old=n['replace'](s,n['blur'](a),n['blur'](b))
 mask=(a[...,3]>0)|(b[...,3]>0)
 dark=(s[...,3]>0)&(np.max(np.divide(s[...,:3],s[...,3:4],out=np.zeros_like(s[...,:3]),where=s[...,3:4]>0),axis=2)<=.08)
 for z in [fast,signed,old]:
  assert v['exact'](s[...,3],z[...,3]) and v['exact'](s[~mask],z[~mask]) and v['exact'](s[dark],z[dark])
 def summary(z):
  e=np.max(np.abs(z[...,:3]-s[...,:3]),axis=2);return {'changed_px':int(np.count_nonzero(np.any(z[...,:3].view(np.uint32)!=s[...,:3].view(np.uint32),axis=2))),'max':float(e.max()),'mean_pixel_max':float(e.mean())}
 def differ(a,b):
  e=np.max(np.abs(a[...,:3]-b[...,:3]),axis=2);return {'max':float(e.max()),'mean_pixel_max':float(e.mean()),'gt1e-6':int((e>1e-6).sum())}
 r.update({'frame':fr['frame'],'source_sha':fr['sha'],'selected_union':int(mask.sum()),'signed_corrected_stats':sr,'signed_vs_source':summary(signed),'fast_vs_source':summary(fast),'old_contact_reference_vs_source':summary(old),'fast_vs_signed_corrected':differ(fast,signed)})
 rr.append(r);print('ACTUAL',fr['frame'],'area ratio',r['area_ratio'],'changed fast/signed/old',r['fast_vs_source']['changed_px'],r['signed_vs_source']['changed_px'],r['old_contact_reference_vs_source']['changed_px'],flush=True)
 # Same crop as prior SS Note visual sheet. Corrected CPU reference comparison,
 # not the original exact GPU screenshots; transparent alpha over fixed gray.
 for j,z in enumerate([s,old,signed,fast]):
  crop=z[180:540,1260:1620];im=np.clip(np.rint((crop[...,:3]+.25*(1-crop[...,3:4]))*255),0,255).astype(np.uint8)
  sheet.paste(Image.fromarray(im),(12+j*372,72+(len(rr)-1)*386))
 dr.text((12,434+(len(rr)-1)*386),fr['frame']+' | 360 x 360 | same source coords, no MLAA',font=small,fill='white')
 if len(rr)==1:
  f=s[108:1188,192:2112];ma=a[108:1188,192:2112,3];mb=b[108:1188,192:2112,3]
  for width in [4,16,32,64,100]:
   _,r2=render(f,n['cols'],5,2,width,ma,mb,full=False);r2.update({'frame':'0006-fhd-center'});rows.append(r2);print('FHD',width,'ratio',r2['area_ratio'],flush=True)
assert len(rr)==4
sheet.save(D/'proof/PRIVATE-Signed-palette-corrected-review.jpg',quality=95,subsampling=0)
# Full-density FHD same two groups/straight planes as SS Note workload.
h,w=1080,1920;Y,X=np.mgrid[:h,:w];labels=np.where(Y<810,np.minimum(4,X*5//w),5+(X>=960))
alpha=np.where((X+Y)%5,.85,.5).astype(np.float32)
im=np.concatenate([n['cols'][labels]*alpha[...,None],alpha[...,None]],axis=2).astype(np.float32)
ma=np.where(Y<810,alpha,0);mb=np.where(Y>=810,alpha,0)
dense=[]
for width in [4,16,32,64,100]:
 _,r=render(im,n['cols'],5,2,width,ma,mb,full=False);dense.append(r);print('DENSE',width,r['area_ratio'],flush=True)
(D/'proof/region-parity.json').write_text(json.dumps({'synthetic_and_fhd_crop':rows,'actual_native':rr,'dense_fhd':dense,'scope':'CPU emulation vs fixed picked Dijkstra; GPU dispatch area ratios (no native GPU timing). Corrected Signed guard and 5+2 contiguous palette. Original SS Note Signed column/timing was not the right B palette, all Fast and old Contact native measurements unchanged.'},indent=2))
