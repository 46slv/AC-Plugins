"""Independent synthetic boundary QA and timing (not user's real material)."""
import ctypes as C
import json, math, os, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
libs={}
for name in ("baseline","candidate"):
    lib=C.CDLL(str(ROOT/(name+".so")))
    f=lib.celblur_cpu
    f.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_float,C.c_float,C.c_int,C.c_int,C.c_int,C.c_float,C.c_int,C.c_float,C.c_void_p,C.c_int]
    f.restype=C.c_int
    libs[name]=f
A=np.array([.76,.55,.34,1],np.float32)
B=np.array([.44,.28,.16,1],np.float32)
C3=np.array([.27,.19,.15,1],np.float32)
D=np.array([.08,.45,.62,1],np.float32)
INK=np.array([.02,.015,.012,1],np.float32)

def run(a, engine="candidate", radius=20, mode=0, colors=(A[:3],B[:3]), edge=0, dark=True, protect=True, iters=1, tol=.015, straight=False):
    s=np.ascontiguousarray(a,dtype=np.float32)
    out=np.empty_like(s)
    col=np.ascontiguousarray(colors,dtype=np.float32).reshape(6)
    code=libs[engine](s.ctypes.data,out.ctypes.data,s.shape[1],s.shape[0],radius,edge,int(protect),iters,mode,tol,int(dark),.08,col.ctypes.data,int(straight))
    if code!=0:raise RuntimeError("core bridge failure")
    return out
def empty(h=150,w=220):return np.zeros((h,w,4),np.float32)
def mx(a,b,mask=None):
    d=np.abs(a-b)
    return float(np.max(d if mask is None else d[mask])) if (mask is None or np.any(mask)) else 0.0
def alpha_ok(a,b):return np.array_equal(a[...,3],b[...,3])
def image(a):
    bg=np.indices(a.shape[:2]).sum(0)//10  # checker shown only in display, not actual test data
    yy,xx=np.indices(a.shape[:2])
    k=np.where(((yy//12+xx//12)%2)==0,.70,.55)[...,None]
    rgb=np.clip(a[...,:3]+(1-a[...,3:])*k,0,1)
    return Image.fromarray((rgb*255+.5).astype(np.uint8),"RGB")
metrics={};panels=[]
def check(label,condition,details):
    if not condition:raise AssertionError(f"{label}: {details}")
    metrics[label]=details
def show(name,s,legacy,new):
    panels.append((name,s,legacy,new))
# Separate rectangles, measured over every source pixel.
for gap in [1,2,6,15]:
    s=empty()
    s[25:125,15:105]=A
    s[25:125,105+gap:195+gap]=D
    old=run(s,"baseline",radius=24)
    new=run(s,radius=24)
    check(f"gap_{gap}",np.array_equal(new,s),{"old_max_delta":mx(old,s),"new_max_delta":mx(new,s),"alpha_equal":alpha_ok(s,new)})
    if gap==2:show("2 px transparent gap",s,old,new)
# Truly touching colors: expected continuous transition, bounded within radius.
s=empty(140,240)
s[20:120,10:120]=A;s[20:120,120:230]=B
r=24
old=run(s,"baseline",radius=r);new=run(s,radius=r)
line=new[70,:,0]
m=np.abs(new-s).max(2)>1e-6
outside=np.ones(m.shape,bool);outside[:,120-r:120+r]=False
check("touch_bounded",not np.any(m&outside) and alpha_ok(s,new),{"changed_pixels":int(m.sum()),"outer_delta":mx(new,s,outside),"alpha_equal":True})
check("touch_smooth",np.all(np.diff(line[95:145])<=1e-6) and line[119]>line[120] and line[119]<A[0] and line[120]>B[0],{"samples_r":line[112:128].tolist(),"max_boundary_step":float(np.abs(line[119]-line[120]))})
show("Touching two-color cel",s,old,new)
# 3 colors and extra joined third color: explicit pair must preserve other colors exactly.
s=empty(140,250);s[15:125,10:90]=A;s[15:125,90:160]=B;s[15:125,160:235]=C3
old=run(s,"baseline",radius=35);new=run(s,radius=35,mode=1)
other=np.all(s==C3,axis=2)
check("pair_reject_other",np.array_equal(new[other],s[other]) and alpha_ok(s,new),{"old_other_delta":mx(old,s,other),"candidate_other_delta":mx(new,s,other)})
show("Selected A/B: third tone stays flat",s,old,new)
# 3-tone hair shading, narrow middle stripe, curved boundaries.
s=empty(192,280);yy,xx=np.indices(s.shape[:2])
shape=((xx-140)/119)**2+((yy-97)/78)**2<=1
line1=94+9*np.sin(yy*.045)
line2=line1+35+6*np.sin(yy*.055)
s[shape&(xx<line1)]=A
s[shape&(xx>=line1)&(xx<line2)]=B
s[shape&(xx>=line2)]=C3
# black silhouette/line art
inner=((xx-140)/116)**2+((yy-97)/75)**2<=1
s[shape&~inner]=INK
# isolated sliver separated by transparent gap
island=((xx-266)/5)**2+((yy-96)/18)**2<=1
s[island]=D
old=run(s,"baseline",radius=28);new=run(s,radius=28)
check("three_tones_outline_island",np.array_equal(new[island],s[island]) and np.array_equal(new[shape&~inner],s[shape&~inner]) and alpha_ok(s,new),{"old_island_delta":mx(old,s,island),"new_island_delta":mx(new,s,island),"old_ink_delta":mx(old,s,shape&~inner),"new_ink_delta":mx(new,s,shape&~inner)})
show("Curved 3-tone hair + isolated sliver",s,old,new)
# Opaque ink strip fully separates colors.
s=empty(150,240);s[20:130,15:119]=A;s[20:130,119:121]=INK;s[20:130,121:224]=D
old=run(s,"baseline",radius=20);new=run(s,radius=20)
check("ink_barrier",np.array_equal(new,s),{"old_ink_delta":mx(old,s,np.all(s==INK,axis=2)),"new_all_delta":mx(new,s)})
show("Opaque black line is a barrier",s,old,new)
# A diagonal-only contact must not seed.
s=empty(100,100);s[10:45,10:45]=A;s[45:80,45:80]=D
new=run(s,radius=30)
check("diagonal_only",np.array_equal(new,s),{"delta":mx(new,s)})
# Partially transparent boundary, normal premultiplied. All alpha immutable.
s=empty(100,160);s[15:85,10:80]=A;s[15:85,80:150]=B
for row,alpha in [(15,.15),(16,.35),(17,.70),(18,.95)]:
    s[row,10:150,:3]*=alpha;s[row,10:150,3]=alpha
new=run(s,radius=20)
low=(s[...,3]>0)&(s[...,3]<.5)
check("alpha_fringe",alpha_ok(s,new) and np.array_equal(s[low],new[low]),{"alpha_equal":True,"low_alpha_delta":mx(s,new,low)})
# Pair mode A/B separated by a different flat-color strip must have no effect.
s=empty(100,160);s[15:85,10:68]=A;s[15:85,68:70]=D;s[15:85,70:150]=B
new=run(s,radius=32,mode=1)
check("pair_third_barrier",np.array_equal(s,new),{"delta":mx(new,s)})
# Tiny unconnected fragments.
s=empty(100,160);s[15:85,10:75]=A;s[30:32,76:78]=D;s[50,80]=B
new=run(s,radius=30)
check("tiny_islands",np.array_equal(new,s),{"delta":mx(new,s)})
# Finite signed HDR flat data passes unchanged (core path).
s=empty(80,95);s[15:65,15:80]=[-.1,2.4,.6,1]
new=run(s,radius=20)
check("hdr_flat",np.array_equal(new,s),{"delta":mx(new,s)})
s[3,4]=[np.nan,np.inf,-np.inf,0]
new=run(s,radius=20)
check("sanitation",np.isfinite(new).all() and np.all(new[3,4]==0),{"finite":True})
# Identity, deterministic, legacy regression.
s=empty(120,180);s[10:110,15:90]=A;s[10:110,90:165]=B
check("zero_identity",np.array_equal(run(s,radius=0),s),{})
check("strength_zero",np.array_equal(run(s,radius=20,edge=1),s),{})
check("determinism",np.array_equal(run(s,radius=23),run(s,radius=23)),{})
leg=[]
for rad,edge,protect,iters in [(8,0,True,1),(5,.3,True,1),(5,0,False,2)]:
    b=run(s,"baseline",radius=rad,edge=edge,protect=protect,iters=iters)
    c=run(s,radius=rad,edge=edge,protect=protect,iters=iters,mode=2)
    leg.append(mx(b,c))
check("legacy_exact",max(leg)==0,{"max_deltas":leg})
# Input straight alpha, expected output premultiplied.
s=empty(100,120);s[10:90,10:110]=[.7,.4,.3,.3]
expected=s.copy();expected[:,:,:3]*=expected[:,:,3:]
new=run(s,radius=20,straight=True)
check("straight_alpha",np.allclose(new,expected,atol=1e-7,rtol=0),{"max_delta":mx(new,expected)})
# Render a QA contact sheet.
scale=1.5
cellw=440;cellh=220
canvas=Image.new("RGB",(cellw*3,80+len(panels)*(cellh+40)),(23,24,29))
d=ImageDraw.Draw(canvas)
try:
    f=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    title=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",21)
except OSError:f=title=ImageFont.load_default()
d.text((14,12),"AC CelBlur | Contact boundary QA (synthetic)",font=title,fill="white")
for c,t in enumerate(["Source","Legacy gaussian","Contact-only candidate"]):d.text((c*cellw+15,52),t,font=f,fill=(200,210,218))
for i,(name,src,old,new) in enumerate(panels):
    y=80+i*(cellh+40)
    d.text((15,y+4),name,font=f,fill=(230,230,230))
    for j,img in enumerate([src,old,new]):
        im=image(img);ratio=min((cellw-20)/im.width,(cellh-10)/im.height)
        im=im.resize((int(im.width*ratio),int(im.height*ratio)),Image.Resampling.NEAREST)
        canvas.paste(im,(j*cellw+(cellw-im.width)//2,y+30))
canvas.save(ROOT/"contact-comparison.png")
# Isolated CPU benchmark: FHD 3 flat regions with curved edges, transparent gap.
h,w=1080,1920;yy,xx=np.indices((h,w));s=np.zeros((h,w,4),np.float32)
shape=((xx-930)/840)**2+((yy-540)/470)**2<=1
l1=660+70*np.sin(yy*.012);l2=1100+60*np.sin(yy*.014)
s[shape&(xx<l1)]=A;s[shape&(xx>=l1)&(xx<l2)]=B;s[shape&(xx>=l2)]=C3
s[530:550,850:1050]=0
timings=[]
for rad in (4,16,32,64,100):
    row={"radius":rad}
    for eng in ("baseline","candidate"):
        run(s,eng,radius=rad)
        ts=[]
        for k in range(3):
            st=time.perf_counter();o=run(s,eng,radius=rad);ts.append((time.perf_counter()-st)*1000)
        row[eng+"_median_ms"]=round(float(np.median(ts)),3)
        row[eng+"_all_ms"]=[round(x,3) for x in ts]
    timings.append(row)
result={"tests":len(metrics),"pass":len(metrics),"metrics":metrics,"benchmark":{"shape":[h,w,4],"omp_threads":os.environ.get("OMP_NUM_THREADS"),"note":"Linux CPU C ABI end-to-end including copies; not Resolve or CUDA","timings":timings}}
(ROOT/"qa-results.json").write_text(json.dumps(result,indent=2))
print(json.dumps({"tests":len(metrics),"pass":len(metrics),"timings":timings}))
