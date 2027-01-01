#pragma once
#include <stdint.h>
#include <math.h>
#ifndef __CUDACC__
#include <cmath>
#endif
#ifdef __CUDACC__
#define ACPS_HD __host__ __device__ __forceinline__
#else
#define ACPS_HD inline
#endif
namespace acps {
struct Pixel { float r,g,b,a; };
enum KeyMode { Luma=0, Saturation=1, Brightness=2, Alpha=3 };
struct Params {
  float direction=0, low=.25f, high=1.f, mix=1.f;
  int mode=0, maxSegment=96;
  float centerX=.5f,centerY=.5f,sizeX=1.f,sizeY=1.f;
};
struct Geometry { int w,h,vertical,reverse,slope,major,minor,firstLine,numLines,limit; };
ACPS_HD float mn(float a,float b){return a<b?a:b;}
ACPS_HD float mx(float a,float b){return a>b?a:b;}
ACPS_HD float cl(float v,float lo,float hi){return mn(mx(v,lo),hi);}
ACPS_HD bool fin(float v){
#ifdef __CUDACC__
 return isfinite(v);
#else
 return std::isfinite(v);
#endif
}
ACPS_HD int skew(int major,int slope){
  int64_t n=(int64_t)major*slope+32768LL;
  return n>=0?int(n/65536LL):-int((-n+65535LL)/65536LL);
}
ACPS_HD int position(const Geometry& g,int line,int step){
  int t=g.reverse?g.major-1-step:step;
  int q=line+skew(t,g.slope);
  if(q<0||q>=g.minor)return -1;
  return g.vertical?t*g.w+q:q*g.w+t;
}
// A sheared raster line intersects the rectangle in one contiguous interval.
ACPS_HD void steps(const Geometry& g,int line,int& first,int& last){
 if(g.slope==0){first=0;last=(line>=0&&line<g.minor)?g.major:0;return;}
 int a=0,b=g.major;
 while(a<b){int t=a+(b-a)/2;int q=line+skew(t,g.slope);
  if(g.slope>0?q>=0:q<g.minor)b=t;else a=t+1;
 }
 int lo=a;a=lo;b=g.major;
 while(a<b){int t=a+(b-a)/2;int q=line+skew(t,g.slope);
  if(g.slope>0?q>=g.minor:q<0)b=t;else a=t+1;
 }
 int hi=a;
 first=g.reverse?g.major-hi:lo;last=g.reverse?g.major-lo:hi;
}
ACPS_HD bool validColor(Pixel x){return fin(x.r)&&fin(x.g)&&fin(x.b)&&fin(x.a)&&x.a>1e-7f&&x.a<=1.f;}
ACPS_HD Pixel straight(Pixel v,int premul){
  if(premul){v.r/=v.a;v.g/=v.a;v.b/=v.a;}
  return v;
}
ACPS_HD float key(Pixel s,int mode){
  float maximum=mx(s.r,mx(s.g,s.b)), minimum=mn(s.r,mn(s.g,s.b));
  if(mode==Alpha)return s.a;
  if(mode==Brightness)return maximum;
  if(mode==Saturation)return maximum>1e-7f?cl((maximum-minimum)/maximum,0.f,1.f):0.f;
  return .2126f*s.r+.7152f*s.g+.0722f*s.b;
}
ACPS_HD float weight(int index,const Geometry& g,const Params& p,const float* mask){
  if(p.sizeX<=0.f||p.sizeY<=0.f)return 0.f;
  if(p.sizeX<1.f||p.sizeY<1.f||p.centerX!=.5f||p.centerY!=.5f){
   int x=index%g.w,y=index/g.w;float u=(x+.5f)/g.w, v=(y+.5f)/g.h;
   if(fabsf(u-p.centerX)>p.sizeX*.5f||fabsf(v-p.centerY)>p.sizeY*.5f)return 0.f;
  }
  float m=mask?mask[index]:1.f;
  return fin(m)?cl(m,0.f,1.f):0.f;
}
ACPS_HD bool eligible(const Pixel* in,const float* mask,int idx,const Geometry& g,const Params& p,int pm,float& k){
  if(idx<0||!validColor(in[idx])||weight(idx,g,p,mask)<=0.f)return false;
  Pixel s=straight(in[idx],pm);
  if(!fin(s.r)||!fin(s.g)||!fin(s.b))return false;
  k=key(s,p.mode);
  return fin(k)&&k>=p.low&&k<=p.high;
}
ACPS_HD Pixel blend(Pixel current,Pixel sorted,float amount,int premul){
  if(amount<=0.f)return current;
  if(amount>=1.f&&!premul)return Pixel{sorted.r,sorted.g,sorted.b,current.a};
  Pixel s=straight(sorted,premul);
  if(premul){s.r*=current.a;s.g*=current.a;s.b*=current.a;}
  if(amount>=1.f)return Pixel{s.r,s.g,s.b,current.a};
  return Pixel{current.r*(1.f-amount)+s.r*amount,current.g*(1.f-amount)+s.g*amount,
               current.b*(1.f-amount)+s.b*amount,current.a};
}
}
#undef ACPS_HD
