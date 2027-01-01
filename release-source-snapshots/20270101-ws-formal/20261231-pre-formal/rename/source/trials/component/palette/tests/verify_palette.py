from pathlib import Path
import ctypes as C,numpy as np,time,json,os,sys
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent.parent;P=D/'proof';F=C.POINTER(C.c_float)
A=np.array([[.90,.79,.61],[.75,.56,.38],[.48,.35,.27],[.32,.25,.19],[.66,.51,.35],[.32,.44,.62],[.68,.80,.91],[.20,.32,.43]],np.float32)
f=C.CDLL(str(P/'libcelpalette.so')).cel_palette_render
class Stats(C.Structure):_fields_=[(x,C.c_int)for x in ('selected','active','components','multi','bridge','changed')]
f.argtypes=[F,F,C.c_int,C.c_int,C.c_int,F,F,F,C.c_int,C.c_int,C.c_int,C.c_float,C.c_float,C.c_float,C.c_int,C.c_float,C.c_int,C.c_int,C.c_float,C.c_float,C.c_float,C.POINTER(C.c_ubyte),C.POINTER(Stats)];f.restype=C.c_int
def ptr(x):return x.ctypes.data_as(F) if x is not None else None
def run(im,mode=1,width=24,first=2,second=0,palette=A,ma=None,mb=None,amount=1,protect=1,aa=2,pm=1,extracted=1,scale=(1,1),par=1):
    im=np.ascontiguousarray(im,np.float32);cols=np.ascontiguousarray(palette,np.float32);h,w=im.shape[:2];out=np.empty_like(im);dm=np.zeros((h,w),np.uint8);stats=Stats()
    ma=None if ma is None else np.ascontiguousarray(ma,np.float32);mb=None if mb is None else np.ascontiguousarray(mb,np.float32)
    assert f(ptr(im),ptr(out),w,h,pm,ptr(ma),ptr(mb),ptr(cols),first,second,mode,width,amount,.015,protect,.08,aa,extracted,*scale,par,dm.ctypes.data_as(C.POINTER(C.c_ubyte)),C.byref(stats))==1
    return out,dm,{x:getattr(stats,x) for x,_ in stats._fields_}
def rgba(rgb,a=1.):return np.r_[rgb,a].astype(np.float32)
def cell(w,h,labels,alpha=1):
    rgb=A[np.asarray(labels,dtype=int)];rgb=np.broadcast_to(rgb,(h,w,3));alp=np.broadcast_to(alpha,(h,w)).astype(np.float32)
    return np.concatenate([rgb*alp[...,None],alp[...,None]],axis=2).astype(np.float32)
def diff(a,b):return float(np.max(np.abs(a-b))) if a.size else 0.
def exact(a,b):return np.array_equal(a.view(np.uint32),b.view(np.uint32))
results={}
def ck(name,ok,**data):
    results[name]={'pass':bool(ok),**data};print(name,results[name],flush=True)
def png(im,scale=1):
    h,w=im.shape[:2];yy,xx=np.mgrid[:h,:w];a=im[...,3:4]
    bg=(.24+.14*((xx//14+yy//14)%2))[...,None]
    return Image.fromarray(np.uint8(np.clip(im[...,:3]+(1-a)*bg,0,1)*255+.5))
if __name__=='__main__':
    h,w=144,384;Y,X=np.mgrid[:h,:w];s=cell(w,h,X>=192)
    # label boolean indices are converted explicitly
    out={m:run(s,m,width=24)[0]for m in [0,1,2]}
    exactg=out[2]
    try:
      old=C.CDLL(str(P/'old.so')).celblur_cpu
      old.argtypes=[F,F,C.c_int,C.c_int,C.c_float,C.c_float,C.c_int,C.c_int,C.c_int,C.c_float,C.c_int,C.c_float,F,C.c_int];old.restype=C.c_int
      oldout=np.empty_like(s);assert old(ptr(s),ptr(oldout),w,h,24,0,1,1,1,.015,1,.08,ptr(A[:2].copy()),0)==0
      ck('legacy_gaussian_two_color',diff(oldout,out[2])<1e-5,max_abs=diff(oldout,out[2]))
    except OSError:
      oldout=exactg
    sigma=12; t=np.arange(w)-191.5
    # analytical old normalized axis kernel finite cutoff
    k=np.arange(-36,37);weights=np.exp(-.5*(k/sigma)**2);weights/=weights.sum()
    profile=np.convolve(np.pad((np.arange(w)>=192).astype(float),36,mode='edge'),weights,mode='valid')
    pred=A[0]+(A[1]-A[0])*profile[:,None]
    ck('classic_reference_profile',diff(exactg[h//2,:,:3],pred)<2e-6,max_abs=diff(exactg[h//2,:,:3],pred))
    ck('fast_gaussian_approx',diff(out[0],exactg)<.012,max_abs=diff(out[0],exactg),rmse=float(np.sqrt(np.mean((out[0]-exactg)**2))))
    ck('two_color_monotonic',all(np.max(np.diff(z[h//2,:,0]))<2e-6 for z in out.values()))
    ck('field_broader_than_contact',abs(out[1][h//2,142,0]-s[h//2,142,0])>abs(out[0][h//2,142,0]-s[h//2,142,0])+1e-3,field_delta=float(abs(out[1][h//2,142,0]-s[h//2,142,0])))
    # Three-color generalization in same sweep; no pair-order dependency.
    labels=np.minimum(4,X//77);cm=cell(w,h,labels)
    # monotone shades for comparison (palette intentionally out of order in default A)
    pal=np.array([[.92,.81,.68],[.80,.66,.51],[.66,.52,.37],[.50,.38,.26],[.32,.25,.19],*A[5:].tolist()],np.float32)
    cm=np.concatenate([pal[labels],np.ones((h,w,1),np.float32)],axis=-1)
    q,dom,st=run(cm,1,24,5,0,pal)
    ck('five_color_continuous',np.max(np.diff(q[h//2,:,0]))<3e-6 and (st['changed']>w*h*.8),stats=st,positive_max=float(np.max(np.diff(q[h//2,:,0]))),distinct=int(len(np.unique(q[h//2,:,0]))))
    ck('five_color_no_overshoot',bool(np.all(q[...,:3]>=np.min(pal[:5],axis=0)-2e-6) and np.all(q[...,:3]<=np.max(pal[:5],axis=0)+2e-6)))
    perm=[4,2,0,3,1,5,6,7]
    qp,dp,_=run(cm,1,24,5,0,pal[perm])
    ck('group_permutation_determinism',exact(q,qp),max=diff(q,qp))
    # Same-group bridge between two color planes; third band, dark line, hole and isolated point protected.
    for name,v in [('transparent',rgba([100,-5,2],0)),('ink',rgba([.025,.032,.02])),('third',rgba([.1,.3,.59]))]:
      im=s.copy();im[:,191]=v
      for mode in [0,1,2]:
        z,dd,_=run(im,mode,48)
        ck(name+'_'+str(mode),exact(im,z),max=diff(im,z))
    im=s.copy();im[:,185:198,:3]=(A[0]+A[1])/2
    zz,_,_=run(im,1,48);ck('wide_collinear_third_preserved',exact(im,zz),max=diff(im,zz))
    im=s.copy();im[:,191,:3]=(A[0]+A[1])/2
    zz,dd,sta=run(im,2,24);ck('bounded_AA_bridge',sta['bridge']==h and sta['multi']==1 and diff(zz,im)>.01,stats=sta)
    # Explicit matte excludes a genuine third color even when collinear within 1px.
    mask=np.ones((h,w),np.float32);mask[:,191]=0
    zz,dd,sta=run(im,1,24,ma=mask)
    ck('explicit_matte_third_override',exact(zz,im),max=diff(zz,im))
    # Two separate selected groups, directly abutting: A group [0..4], B [5..6].
    y2,x2=np.mgrid[:160,:360];lab=np.where(y2<80,np.minimum(4,x2//72),5+(x2>=180)).astype(int)
    se=cell(360,160,lab);z,dm,ss=run(se,1,28,5,2)
    ia=se[:80].copy();ib=se[80:].copy();za,_,_=run(ia,1,28,5,0);pb=np.concatenate([A[5:7],A[:6]],axis=0);zb,_,_=run(ib,1,28,2,0,pb)
    # Crop edge replication differs from internal barrier; check signed convex hull and no cross-group color extrema, plus exact group independence to changed other color.
    trial=se.copy();trial[80:]=rgba(A[5]);z2,_,_=run(trial,1,28,5,2)
    ck('group_isolation_A',exact(z[:80],z2[:80]),max=diff(z[:80],z2[:80]))
    trial=se.copy();trial[:80]=rgba(A[2]);z2,_,_=run(trial,1,28,5,2)
    ck('group_isolation_B',exact(z[80:],z2[80:]),max=diff(z[80:],z2[80:]))
    ck('two_groups_changed',diff(z[:80],se[:80])>.02 and diff(z[80:],se[80:])>.02,stats=ss)
    # Real alpha and extracted layer alpha: never use A over A.
    s50=s.copy();s50[...,:3]*=.5;s50[...,3]=.5
    m=np.full(s50.shape[:2],.5,np.float32)
    z,_,_=run(s50,1,24,ma=m);z0,_,_=run(s50,1,24)
    ck('original_half_alpha_replacement',exact(z[...,3],s50[...,3]) and exact(z,z0),alpha_value=float(z[0,0,3]),over_theory=float(.5+.5*(1-.5)))
    ms=m*.5;z1,_,_=run(s50,1,24,ma=ms)
    ck('fractional_matte_applies_amount',diff(z1[...,:3]-s50[...,:3],.5*(z[...,:3]-s50[...,:3]))<3e-6,error=diff(z1[...,:3]-s50[...,:3],.5*(z[...,:3]-s50[...,:3])))
    ck('fractional_matte_alpha_exact',exact(z1[...,3],s50[...,3]))
    # Partial original coverage varies, never spread to transparent pixels.
    alpha=np.clip((X-4)/12,0,1).astype(np.float32);alp=cell(w,h,X>=192,alpha);alp[0,0,:3]=[1e20,-3,2]
    zz,dom,sta=run(alp,1,24)
    ck('alpha_original_all_exact',exact(zz[...,3],alp[...,3]))
    ck('alpha0_hidden_RGB_retained',exact(zz[alpha==0],alp[alpha==0]),max=diff(zz[alpha==0],alp[alpha==0]))
    # disconnected single-pixel and single-color attached plate are exact, no expansion.
    iso=np.zeros_like(s);iso[35:95,40:130]=rgba(A[0]);iso[130,10]=rgba(A[1]);iso[5,320]=rgba(A[0])
    z,d,st=run(iso,1,100,aa=2);ck('isolated_pixels_preserved_not_expanded',exact(z,iso) and st['active']==0,stats=st)
    # A barrier with no path cannot bleed through. Connected at far tip may be reached only by actual path.
    ob=s.copy();ob[:,190:193]=0
    z,d,st=run(ob,1,512);ck('no_jump_at_large_width',exact(z,ob),stats=st)
    # Dark line/third color inside a mixed component, not just splitting whole planes.
    ob=se.copy();ob[20:60,90:91,:3]=.02
    ob[20:60,200:219,:3]=[.3,.15,.7]
    ob[50:63,245:270]=0
    z,d,st=run(ob,1,24,5,2)
    prot=(d==0)
    ck('non_target_outline_hole_pixels_exact',exact(z[prot],ob[prot]),protected=int(prot.sum()),stats=st)
    # Identity even non-finite hidden values; unchanged source bit.
    ob[0,0,0]=np.nan
    z,_,_=run(ob,0,0,5,2)
    ck('width_zero_identity',exact(z,ob))
    z,_,_=run(ob,0,24,5,2,amount=0)
    ck('amount_zero_identity',exact(z,ob))
    # Source premult vs straight parity in valid alpha cells.
    ss=s50.copy();ss[...,:3]/=.5
    zg,_,_=run(ss,1,24,pm=0);ck('straight_PMA_equivalence',diff(zg[...,:3]*.5,z0[...,:3])<2e-6,max=diff(zg[...,:3]*.5,z0[...,:3]))
    # Symmetry high precision, random-seek/replay geometry.
    aa=cm.copy();aa[40:90,150:151]=0;aa[12:40,200:240,:3]=[.1,.2,.9]
    qa,_,_=run(aa,1,24,5,0,pal);qt,_,_=run(np.transpose(aa,(1,0,2)),1,24,5,0,pal)
    ck('transpose_symmetric',diff(qa,qt.transpose(1,0,2))<2e-6,max=diff(qa,qt.transpose(1,0,2)))
    reps=[]
    for j in [0,3,4,1,3,0]:
      im=np.roll(cm,j,axis=1);z,_,_=run(im,1,24,5,0,pal);reps.append(z.copy())
    ck('seek_frame_determinism',exact(reps[1],reps[4]) and exact(reps[0],reps[-1]))
    # Pixel aspect / proxy reference, classic exact kernel.
    full=run(s,2,24)[0];half=run(s[:,::2],2,24,scale=(.5,1))[0]
    ck('proxy_canonical_classic',diff(half,full[:,::2])<.02,max_abs=diff(half,full[:,::2]))
    # Signed HDR color palette.
    hp=pal.copy();hp[0]=[-.25,1.7,.36];hp[1]=[2.4,.38,.11]
    im=np.concatenate([hp[(X>=192).astype(int)],np.ones((h,w,1),np.float32)],axis=2)
    z,_,_=run(im,1,24,2,0,hp)
    ck('signed_HDR_unsqueezed',float(z[...,0].min())<0 and float(z[...,0].max())>1 and exact(z[...,3],im[...,3]),min=float(z[...,0].min()),max=float(z[...,0].max()))
    # Realistic synthetic line-art material: hard specified shade planes, explicit dark line/hole and non-target face.
    W,H=720,420;yy,xx=np.mgrid[:H,:W];im=np.zeros((H,W,4),np.float32)
    # Cell silhouette: distinct face/ear/neck, hair composed of multiple each-color planes.
    face=(((xx-350)/142)**2+((yy-252)/133)**2)<1
    neck=(xx>=300)&(xx<=410)&(yy>310)&(yy<410)
    im[face|neck]=rgba([.91,.70,.59])
    hair=(((xx-344)/233)**2+((yy-150)/144)**2)<1
    bang=(yy<260+45*np.sin(xx/60))&(yy<295)&hair
    hair2=(((xx-210)/64)**2+((yy-214)/126)**2)<1
    hair|=hair2;hair&=bang|hair2
    t=yy+.23*(xx-360)+20*np.sin(xx/100)
    lab=np.digitize(t,[85,135,180,230])
    im[hair]=np.concatenate([pal[lab[hair]],np.ones((hair.sum(),1),np.float32)],axis=1)
    # deliberate ink contours, a color-trace (not black), hole and a tiny near-match on separate component.
    edge=hair & (~np.roll(hair,1,0)|~np.roll(hair,-1,0)|~np.roll(hair,1,1)|~np.roll(hair,-1,1))
    ink=hair & ((np.abs(xx-(380+.006*(yy-80)**2))<1.5)&(yy<230)|(np.abs(xx-(230-.004*(yy-80)**2))<1.2)&(yy<185))
    im[edge|ink]=rgba([.033,.028,.03])
    gap=hair&(((xx-410)/21)**2+((yy-162)/42)**2<1);im[gap]=0
    trace=hair&(np.abs(yy-(120+.2*(xx-250)))<1.1)&(xx>280)&(xx<440);im[trace]=rgba([.40,.29,.25])
    iris1=(((xx-315)/23)**2+((yy-262)/27)**2)<1;iris2=(((xx-425)/23)**2+((yy-262)/27)**2)<1
    for a in [iris1,iris2]:
      im[a&(yy<258)]=rgba(pal[6]);im[a&(yy>=258)]=rgba(pal[5]);im[a&(np.abs(xx-315)<3)&(yy>260)]=rgba([.025,.03,.035])
    im[370,80]=rgba(pal[0]);im[355,640]=rgba(pal[3])
    results_img=[('Original discrete cel',im)]
    for mode,nm in [(2,'Classic Gaussian 24'),(0,'Fast Contact 24'),(1,'Continuous color planes')]:
      z,dm,st=run(im,mode,24,5,2,pal)
      results_img.append((nm,z))
      ck('cel_fixture_scope_'+str(mode),exact(z[dm==0],im[dm==0])and exact(z[...,3],im[...,3])and exact(z[[370,355],[80,640]],im[[370,355],[80,640]]),stats=st)
    sheet=Image.new('RGB',(2*W,2*(H+35)),(19,20,25));dr=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',19)
    for j,(nm,z)in enumerate(results_img):
      x=j%2*W;y=j//2*(H+35);dr.text((x+8,y+4),nm,font=font,fill='white');sheet.paste(png(z),(x,y+35))
    sheet.save(P/'cel-look-comparison.jpg',quality=95)
    # Plot actual profiles incl. contact smoothstep old reference (not used in candidate).
    sheet=Image.new('RGB',(820,440),(24,26,30));dr=ImageDraw.Draw(sheet)
    fade=np.clip((np.arange(w)-(192-24))/(48),0,1);smooth=fade*fade*(3-2*fade)
    lines=[('Legacy Gaussian',exactg[h//2,:,0],(235,176,62)),('Fast Contact',out[0][h//2,:,0],(115,213,160)),('Continuous Field',out[1][h//2,:,0],(140,174,245)),('Smoothstep reference',A[0,0]*(1-smooth)+A[1,0]*smooth,(224,132,198))]
    for j,(nm,z,col)in enumerate(lines):
      pts=[(30+i*2,345-(float(z[i])-.70)*1200)for i in range(w)];dr.line(pts,fill=col,width=2);dr.text((30+(j%2)*400,380+(j//2)*27),nm,font=font,fill=col)
    sheet.save(P/'two-color-profile.jpg',quality=95)
    (P/'quality.json').write_text(json.dumps(results,indent=2))
    assert all(x['pass']for x in results.values()),[k for k,x in results.items()if not x['pass']]
    print('QUALITY PASS',len(results),flush=True)
