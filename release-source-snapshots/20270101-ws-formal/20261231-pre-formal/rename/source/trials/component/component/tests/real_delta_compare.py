from pathlib import Path
import ctypes as C, json, numpy as np, time, hashlib
from PIL import Image
D=Path(__file__).resolve().parent.parent
ref=D.parent/'cel-palette-trial/tests/real_cell_compare.py'
ns={'__file__':str(ref)}
exec(compile(ref.read_text().split('frames=json.loads')[0],str(ref),'exec'),ns)
F=ns['F'];ptr=ns['ptr'];peer=ns['peer'];aa=ns['aa'];key=ns['key'];blur=ns['blur'];rep=ns['replace'];hair=ns['hair'];brown=ns['brown'];exact=ns['exact']
delta=C.CDLL(str(D/'proof/libceldelta.so')).cel_delta_render
delta.argtypes=[F]*6+[C.c_int]*8+[C.c_float];delta.restype=C.c_int
def run(s,a0,a1,b0,b1):
 o=np.empty_like(s);h,w=s.shape[:2];t=time.perf_counter()
 assert delta(ptr(s),ptr(a0),ptr(a1),ptr(b0),ptr(b1),ptr(o),w,h,1,1,1,1,1,1,1.)==1
 return o,(time.perf_counter()-t)*1000
frames=json.loads((peer/'media/manifest.json').read_text());seen=set();rows=[]
for fr in frames:
 if fr['sha'] in seen:continue
 seen.add(fr['sha']);name=fr['frame'];p=peer/'media'/f"{fr['sha']}.png";assert hashlib.sha256(p.read_bytes()).hexdigest()==fr['sha']
 orig=np.asarray(Image.open(p).convert('RGBA'),np.float32)/255.;orig[...,:3]*=orig[...,3:4];orig=np.ascontiguousarray(orig)
 s=aa(orig);ka=key(s,hair,4);kb=key(s,brown,4);ba=blur(ka);bb=blur(kb)
 assert exact(ka[...,3],ba[...,3]) and exact(kb[...,3],bb[...,3])
 a=ka[...,3]>0;b=kb[...,3]>0;sel=a|b
 assert not (a&b).any()
 assert np.max(np.abs(ka[...,3][a]-s[...,3][a]))==0 and np.max(np.abs(kb[...,3][b]-s[...,3][b]))==0
 o,ms=run(s,ka,ba,kb,bb)
 identity,ims=run(s,ka,ka,kb,kb)
 normal=rep(s,ba,bb);expected=s[sel,:3].astype(np.float64)+(ba[sel,:3].astype(np.float64)-ka[sel,:3])+(bb[sel,:3].astype(np.float64)-kb[sel,:3])
 err=np.abs(o[sel,:3].astype(np.float64)-expected)
 line=np.max(np.divide(s[...,:3],s[...,3:4],out=np.zeros_like(s[...,:3]),where=s[...,3:4]>1e-6),axis=2)<=.08
 assert exact(o[...,3],s[...,3]) and exact(o[~sel],s[~sel])and exact(identity,s) and err.max()<1e-6
 row={'frame':name,'source_sha':fr['sha'],'selected_A':int(a.sum()),'selected_B':int(b.sum()),'pair_coverage_exact':True,'component_oracle_maxAbs':float(err.max()),'component_vs_RGBReplace_maxAbs':float(np.max(np.abs(o-normal))),'component_vs_RGBReplace_changed_pixels':int(np.count_nonzero(np.any(o!=normal,axis=-1))),'alpha_exact':True,'nonselected_exact':True,'all_identity_exact':True,'dark_rgb_exact':bool(exact(o[line],s[line])),'cpu_ms_single':ms,'cpu_identity_ms_single':ims,'selected_partial_alpha_px':int(np.count_nonzero(sel&(s[...,3]<1)))}
 rows.append(row);print(name,row,flush=True)
(D/'proof/actual-four-frame-delta.json').write_text(json.dumps({'scope':'Existing flattened ColorKey branch-defined coverage (full source coverage where selected); NOT ground truth of true mixed paint/ink components. No Resolve or final AA. Source preserved.','frames':rows},indent=2));assert len(rows)==4
