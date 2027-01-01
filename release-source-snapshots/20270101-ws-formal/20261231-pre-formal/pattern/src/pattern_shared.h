// Shared deterministic cellular/weave arithmetic for CPU and the exact CUDA source.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifndef __CUDACC__
#include <cmath>
#endif
#ifdef __CUDACC__
#define PF_INLINE __device__ __forceinline__
#else
#define PF_INLINE inline
#endif
namespace pf {
PF_INLINE float mn(float a,float b){return a<b?a:b;}
PF_INLINE float mx(float a,float b){return a>b?a:b;}
PF_INLINE float sat(float x){return mn(1.f,mx(0.f,x));}
PF_INLINE float smooth(float x){x=sat(x);return x*x*(3.f-2.f*x);}
PF_INLINE float mix(float a,float b,float t){return a+(b-a)*t;}
PF_INLINE float ss(float a,float b,float t){return smooth((t-a)/(b-a));}
PF_INLINE unsigned hash(unsigned v){v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;return v;}
PF_INLINE float h(int i,int j,int z,unsigned seed){
 return float(hash(seed^unsigned(i)*0x9e3779b9u^unsigned(j)*0x85ebca6bu^unsigned(z)*0xc2b2ae35u)>>8)*(1.f/16777215.f);
}
PF_INLINE float animated(int i,int j,int z0,int z1,float t,unsigned seed){return mix(h(i,j,z0,seed),h(i,j,z1,seed),t);}
// A render-local CPU scan cache. It only caches mathematical values for the
// current fixed seed and temporal slice, not image/host history. CUDA passes null;
// arithmetic and outputs are identical either way.
struct LatticeCache {int x=0,y=0;bool ready=false;float a=0,b=0,c=0,d=0;};
struct SiteCache {int x=0,y=0;bool ready=false;float px[9],py[9],tone[9],denom[9][9];};
struct FieldCache { LatticeCache grain[6]; SiteCache sites; };
PF_INLINE float grain(double x,double y,int z0,int z1,float t,unsigned seed,int octaves,float gain,FieldCache* cache){
 // Weak banded yarn/pigment variation, never another hard cell boundary.
 float s=0.f,w=1.f,ws=0.f;
 for(int n=0;n<octaves;++n){
  if(n){x*=2.;y*=2.;}int ix=int(floor(x)),iy=int(floor(y));
  float ax=smooth(float(x-ix)),ay=smooth(float(y-iy));
  unsigned q=seed^unsigned(n)*0x27d4eb2du;
  float ca,cb,cc,cd;
  if(cache){LatticeCache& k=cache->grain[n];
   if(!k.ready||k.x!=ix||k.y!=iy){k.ready=true;k.x=ix;k.y=iy;
    k.a=animated(ix,iy,z0,z1,t,q);k.b=animated(ix+1,iy,z0,z1,t,q);
    k.c=animated(ix,iy+1,z0,z1,t,q);k.d=animated(ix+1,iy+1,z0,z1,t,q);}
   ca=k.a;cb=k.b;cc=k.c;cd=k.d;
  }else{ca=animated(ix,iy,z0,z1,t,q);cb=animated(ix+1,iy,z0,z1,t,q);
   cc=animated(ix,iy+1,z0,z1,t,q);cd=animated(ix+1,iy+1,z0,z1,t,q);}
  float a=mix(ca,cb,ax),b=mix(cc,cd,ax);
  s+=mix(a,b,ay)*w;ws+=w;w*=gain;if(w==0)break;
 }
 return ws>1e-6f?(s/ws-.5f)*mn(1.f,ws):0.f;
}
PF_INLINE float evaluate(int pattern,double u,double v,int z0,int z1,float phase,unsigned seed,int octaves,float gain,float softness,float pitchRatio,FieldCache* cache=nullptr){
 int ix=int(floor(u)),iy=int(floor(v));float fx=float(u-ix),fy=float(v-iy);
 // The original fixed canonical grid remains the source of samples at any ROI.
 // Soft boundary ramps avoid discontinuous value changes across adjacent Voronoi ownership.
 float mean=pattern==4?.25f:pattern==5?.43f:.52f;
 if(pitchRatio>=.63f)return mean;
 float aa=mx(.0075f,mn(.25f,pitchRatio*.58f));
 float g=grain(u,v,z0,z1,phase,seed^0x65d1837bu,octaves,gain,cache);
 float out;
 if(pattern==3||pattern==4){
  float nearest=100.f;float lx[9],ly[9],dd[9];int best=0,k=0;
  // One moving site per lattice tile. Jitter restricted to [0.2,0.8]:
  // nearest is provably among the local 3x3 (outside min distance >1.2).
  float* px=lx;float* py=ly;
  if(cache){auto& c=cache->sites;px=c.px;py=c.py;
   if(!c.ready||c.x!=ix||c.y!=iy){c.x=ix;c.y=iy;c.ready=true;
    for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx,++k){
     int i=ix+dx,j=iy+dy;
     px[k]=float(dx)+.2f+.6f*animated(i,j,z0,z1,phase,seed^0x296ae2du);
     py[k]=float(dy)+.2f+.6f*animated(i,j,z0,z1,phase,seed^0x9e1a343bu);
     c.tone[k]=animated(i,j,z0,z1,phase,seed^0x198abc25u);
    }
    for(int i=0;i<9;i++)for(int j=0;j<9;j++){float ax=px[i]-px[j],ay=py[i]-py[j];c.denom[i][j]=4.f*(ax*ax+ay*ay);}
   }
  }else for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx,++k){
   int i=ix+dx,j=iy+dy;
   px[k]=float(dx)+.2f+.6f*animated(i,j,z0,z1,phase,seed^0x296ae2du);
   py[k]=float(dy)+.2f+.6f*animated(i,j,z0,z1,phase,seed^0x9e1a343bu);
  }
  for(int i=0;i<9;i++){float a=px[i]-fx,b=py[i]-fy,d=a*a+b*b;dd[i]=d;if(d<nearest){nearest=d;best=i;}}
  // Exact perpendicular distance to the nearest relevant Voronoi bisector,
  // rather than F2-F1 whose line weight changes with site spacing.
  float e2=100.f;for(int i=0;i<9;i++)if(i!=best){
    float ax=px[i]-px[best],ay=py[i]-py[best],num=mx(0.f,dd[i]-nearest);
    float ratio=num*num/(cache?cache->sites.denom[i][best]:4.f*(ax*ax+ay*ay));
    e2=mn(e2,ratio);
  }
  float delta=sqrtf(e2);
  float tone=pattern==3?(cache?cache->sites.tone[best]:animated(ix+best%3-1,iy+best/3-1,z0,z1,phase,seed^0x198abc25u)):0.f;
  float width=.027f+(.007f*g), feather=aa+.075f*softness;
  float interior=ss(mx(0.f,width-feather),width+feather,delta);
  if(pattern==4)out=1.f-interior;
  else {
    float pigment=mx(.12f,mn(1.f,.48f+.48f*tone-.19f*nearest+.33f*g));
    out=interior*pigment;
  }
 }else{
  // Plain weave. Alternating over/under crossings, round thread profile,
  // no crossings become additive/HDR. Weft and warp retain their orientation.
  float dx=fabsf(fx-.5f),dy=fabsf(fy-.5f);
  float feather=aa+.115f*softness,half=.385f;
  float cx=1.f-ss(half-feather,mn(.5f,half+feather),dx);
  float cy=1.f-ss(half-feather,mn(.5f,half+feather),dy);
  float rx=sqrtf(mx(0.f,1.f-(dx/half)*(dx/half)));
  float ry=sqrtf(mx(0.f,1.f-(dy/half)*(dy/half)));
  // Fine longitudinal yarn fibres, not glossy plastic cylinders. Only visible
  // when sufficiently wide on the canonical grid, Detail/Roughness control them.
  float freq=.65f*float(octaves+1);
  float ribStrength=.07f*gain*(1.f-ss(.085f,.19f,pitchRatio*freq));
  float ribX=cosf(6.283185307f*(fx-.5f)*freq),ribY=cosf(6.283185307f*(fy-.5f)*freq);
  float sx=.25f+.56f*rx+.20f*g+ribStrength*ribX,sy=.22f+.52f*ry+.20f*g+ribStrength*ribY;
  // Shade an underpass only where opposing thread physically overlaps.
  bool verticalTop=(unsigned(ix)^unsigned(iy))&1u;
  float base=.028f+.020f*g;
  if(verticalTop)out=mix(mix(base,sy*(1.f-.36f*cx),cy),sx,cx);
  else out=mix(mix(base,sx*(1.f-.36f*cy),cx),sy,cy);
 }
 // Tiny patterns approach a neutral average below the canonical lattice Nyquist limit.
 float weight=1.f-ss(.30f,.63f,pitchRatio);
 return sat(mix(mean,out,weight));
}
} // namespace pf
#undef PF_INLINE
