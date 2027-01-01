from pathlib import Path
import ctypes as C, hashlib,json,time,os,numpy as np
from PIL import Image
D=Path(__file__).resolve().parent.parent;A=D.parent/'cel-palette-trial'
ns={'__file__':str(A/'tests/real_cell_compare.py')};exec(compile((A/'tests/real_cell_compare.py').read_text().split('frames=json.loads')[0],ns['__file__'],'exec'),ns)
pal0=ns['pal'];pal1=C.CDLL(str(D/'proof/libcelpalette.so')).cel_palette_render;pal1.argtypes=pal0.argtypes;pal1.restype=C.c_int
peer=ns['peer'];fr=json.loads((peer/'media/manifest.json').read_text())[0]
p=peer/'media'/f"{fr['sha']}.png";assert hashlib.sha256(p.read_bytes()).hexdigest()==fr['sha']
# Nearest resize preserves actual palette classes; it is a 1080p proxy, not
# true Resolve scaling or live playback.
im=np.asarray(Image.open(p).convert('RGBA').resize((1920,1080),Image.Resampling.NEAREST),np.float32)/255;im[...,:3]*=im[...,3:4];im=np.ascontiguousarray(im)
s=ns['aa'](im);a=ns['key'](s,ns['hair'],4);b=ns['key'](s,ns['brown'],4)
rows=[]
for t in (1,4,8):
 os.environ['AC_CELBLUR_THREADS']=str(t)
 for mode in range(3):
  samples=[[],[]];ref=None
  for rep in range(4):
   for j,fn in enumerate((pal0,pal1)):
    ns['pal']=fn;st=time.perf_counter();q,dm,stats=ns['palette'](s,a,b,mode);ms=(time.perf_counter()-st)*1000
    if ref is None:ref=(q.copy(),dm.copy(),stats)
    assert ns['exact'](q,ref[0]) and np.array_equal(dm,ref[1]) and stats==ref[2]
    if rep:samples[j].append(ms) # one warmup
  row={'threads':t,'mode':mode,'old_ms':samples[0],'new_ms':samples[1],'old_median_ms':float(np.median(samples[0])),'new_median_ms':float(np.median(samples[1])),'bitExact':True}
  rows.append(row);print(row,flush=True)
(D/'proof/fhd-nearest-proxy-bench.json').write_text(json.dumps({'scope':'Actual user frame nearest resized FHD proxy; Cloud CPU, includes Python wrapper copy/alloc. Not Resolve playback.','source_sha':fr['sha'],'rows':rows},indent=2))
