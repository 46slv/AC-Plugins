"""Bitwise comparison against specified serial reference; no user footage."""
import ctypes as C
import json, os, time
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
reference=os.environ.get('CELBLUR_REFERENCE','serial-v12')
output=os.environ.get('CELBLUR_TILE_REPORT','tile-results.json')
libs={}
for k in (reference,'candidate'):
    m=C.CDLL(str(D/(k+'.so')))
    f=m.celblur_cpu
    f.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_float,C.c_float,C.c_int,C.c_int,C.c_int,C.c_float,C.c_int,C.c_float,C.c_void_p,C.c_int]
    f.restype=C.c_int
    libs[k]=f
palette=np.array([[.75,.55,.34,1],[.44,.28,.16,1],[.27,.19,.15,1],[.08,.45,.62,1],[.02,.015,.012,1],[0,0,0,0],[.18,.16,.12,.45],[1.4,-.1,.35,1]],np.float32)
pair=np.ascontiguousarray(palette[:2,:3])
def evaluate(arr,eng,r,mode=0,dark=True,tol=.015,edge=0,straight=False):
    arr=np.ascontiguousarray(arr,dtype=np.float32);out=np.empty_like(arr)
    if libs[eng](arr.ctypes.data,out.ctypes.data,arr.shape[1],arr.shape[0],float(r),float(edge),1,1,mode,tol,int(dark),.08,pair.ctypes.data,int(straight))!=0:
        raise RuntimeError('bridge failed')
    return out
cases=[];rng=np.random.default_rng(314159)
def check(name,im,r,mode=0,dark=True,tol=.015,edge=0,straight=False):
    a=evaluate(im,reference,r,mode,dark,tol,edge,straight)
    b=evaluate(im,'candidate',r,mode,dark,tol,edge,straight)
    d=np.abs(a-b)
    item={'case':name,'width':im.shape[1],'height':im.shape[0],'radius':r,'mode':mode,'max_abs':float(d.max()),'identical':bool(np.array_equal(a,b)),'alpha_equal':bool(np.array_equal(a[:,:,3],b[:,:,3])),'changed_samples':int(np.count_nonzero(d))}
    cases.append(item)
    if not item['alpha_equal'] or item['max_abs']>1e-7:
        print('FAIL',item,flush=True)
# non-square and odd dimensions; contact/lines traverse tile seams.
h,w=531,767; yy,xx=np.indices((h,w))
labels=np.zeros((h,w),np.int32)
labels[xx>256+70*np.sin(yy*.04)]=1
labels[xx>512+35*np.cos(yy*.02)]=2
labels[abs(yy-266)<2]=5
labels[(xx>=380)&(xx<384)&(yy>290)]=4
labels[(xx-510)**2+(yy-180)**2<9**2]=3
s=palette[labels]
for r in (1,4,8.1,16,32,64,100):
    check('curves_gap_line',s,r)
    check('curves_pair',s,r,1)
# Same-color almost-touching labyrinth; realistic geodesic detours and long thin barriers.
h,w=521,841;yy,xx=np.indices((h,w))
labels=np.ones((h,w),np.int32)
labels[:,:90]=0
for x in range(100,w-50,51):
    labels[0:440 if (x//51)%2 else 80,x:x+3]=5
    if (x//51)%2==0:labels[80:h,x:x+3]=4
labels[300:,w//2:]=2
labels[143:146,103:290]=5
s=palette[labels]
for r in (4,16,64,100):check('labyrinth',s,r)
# Fragmented flat-colors and curves, 30 deterministic random fixtures.
for k in range(30):
    h,w=319+k%3*5,511+k%5*7
    yy,xx=np.indices((h,w)); labels=np.full((h,w),rng.integers(0,3),np.int32)
    for j in range(20):
        cx,cy=rng.integers(0,w),rng.integers(0,h)
        rx,ry=rng.integers(2,130),rng.integers(2,90)
        c=int(rng.integers(0,8))
        labels[((xx-cx)/rx)**2+((yy-cy)/ry)**2<1]=c
    for j in range(5):
        x=int(rng.integers(0,w));y=int(rng.integers(0,h));labels[y:y+2,x:x+int(rng.integers(20,200))]=5
    s=palette[labels]
    r=(1,4,12,24,40,64)[k%6]
    check('random_%02d'%k,s,r,k%2,dark=(k%3!=0),edge=(.25 if k%5==0 else 0))
# Dense junctions, determinism, HDR and straight alpha. Every tile gets many seed labels.
h,w=383,641;yy,xx=np.indices((h,w))
labels=((xx//4+yy//5)%5);s=palette[labels]
for r in (4,16):check('dense_junctions',s,r,dark=False)
s=palette[((xx//96+yy//80)%8)]
check('straight_HDR_alpha',s,32,straight=True)
# 1080p and 4K wide radius, same whole-frame topology.
rows=[]
for h,w in [(1080,1920),(2160,3840)]:
    yy,xx=np.indices((h,w)); s=np.zeros((h,w,4),np.float32)
    shape=((xx-w*.48)/(w*.44))**2+((yy-h*.50)/(h*.43))**2<=1
    l1=w*.34+w*.036*np.sin(yy*.012);l2=w*.57+w*.031*np.sin(yy*.014)
    s[shape&(xx<l1)]=palette[0];s[shape&(xx>=l1)&(xx<l2)]=palette[1];s[shape&(xx>=l2)]=palette[2]
    s[int(h*.49):int(h*.51),int(w*.44):int(w*.56)]=0
    if h==2160:check('4K_curve',s,100)
    for r in (() if os.environ.get("CELBLUR_QA_ONLY") else (4,16,32,64,100)):
        rec={'dimensions':[w,h],'radius':r}
        for eng in (reference,'candidate'):
            evaluate(s,eng,r);ts=[]
            for i in range(5):
                t=time.perf_counter();evaluate(s,eng,r);ts.append((time.perf_counter()-t)*1000)
            rec[eng+'_ms']=list(map(lambda x:round(x,3),ts))
            rec[eng+'_median']=round(float(np.median(ts)),3)
        rows.append(rec)
        print('BENCH',rec,flush=True)
ok=[c for c in cases if c['alpha_equal'] and c['max_abs']<=1e-7]
report={'omp_threads':os.environ.get('OMP_NUM_THREADS'),'cases':len(cases),'pass':len(ok),'bit_exact':sum(c['identical'] for c in cases),'maximum_delta':max(c['max_abs'] for c in cases),'tests':cases,'timings':rows}
(D/output).write_text(json.dumps(report,indent=2))
print({k:v for k,v in report.items() if k not in ('tests','timings')})
if len(ok)!=len(cases) or not all(c['identical'] for c in cases):raise SystemExit(1)
