// AC Cel RGB Replace: source alpha is authoritative. CPU/GPU share the same scalar math.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if !defined(__CUDACC__) && !defined(__CUDACC_RTC__)
#include <cmath>
#define CPHD inline
inline bool cp_finite(float x){return std::isfinite(x);}
#else
#define CPHD __device__ __forceinline__
CPHD bool cp_finite(float x){return isfinite(x);}
#endif
struct CPFloat4 {float r,g,b,a;};
struct CPView {unsigned long long p; long long stride; int x1,y1,x2,y2; int premult,present;};
struct CPWindow {int x1,y1,x2,y2;};
struct CPReplace {float amount,lineThreshold;int darkProtect,overlap;}; // overlap 0=preserve source, 1=normalize
CPHD float cp_min(float a,float b){return a<b?a:b;}
CPHD float cp_max(float a,float b){return a>b?a:b;}
CPHD float cp_sat(float x){return cp_finite(x)?cp_min(1.f,cp_max(0.f,x)):0.f;}
CPHD bool cp_valid(CPFloat4 v){return cp_finite(v.r)&&cp_finite(v.g)&&cp_finite(v.b)&&cp_finite(v.a)&&v.a>1e-6f&&v.a<=1.f;}
CPHD bool cp_inside(CPView v,int x,int y){return v.present&&x>=v.x1&&x<v.x2&&y>=v.y1&&y<v.y2;}
CPHD CPFloat4 cp_read(CPView v,int x,int y){
 if(!cp_inside(v,x,y))return {0,0,0,0};
 return *reinterpret_cast<const CPFloat4*>(v.p+(long long)(y-v.y1)*v.stride+(long long)(x-v.x1)*16);
}
CPHD void cp_write(CPView v,int x,int y,CPFloat4 c){
 *reinterpret_cast<CPFloat4*>(v.p+(long long)(y-v.y1)*v.stride+(long long)(x-v.x1)*16)=c;
}
CPHD CPFloat4 cp_associate(CPFloat4 p,int inPM,int outPM){
 if(inPM==outPM)return p;
 if(!cp_finite(p.a)||p.a<=0.f){p.r=p.g=p.b=0.f;return p;}
 if(inPM){p.r/=p.a;p.g/=p.a;p.b/=p.a;}
 else{p.r*=p.a;p.g*=p.a;p.b*=p.a;}
 return p;
}
CPHD CPFloat4 cp_replace_pixel(CPFloat4 src,CPFloat4 a,CPFloat4 b,int sp,int ap,int bp,int dp,CPReplace p){
 CPFloat4 out=cp_associate(src,sp,dp);
 if(!cp_valid(src)||!(p.amount>0))return out; // no alpha expansion; unchanged association if the original is invalid
 CPFloat4 base=cp_associate(src,sp,0);
 if(p.darkProtect&&cp_max(cp_max(base.r,base.g),base.b)<=p.lineThreshold)return out;
 // Branch is an extracted layer, alpha already includes Source coverage.
 // Divide by original alpha, not by 1. No standard Over (which would increase alpha).
 float wa=cp_valid(a)?cp_sat(a.a/src.a):0.f,wb=cp_valid(b)?cp_sat(b.a/src.a):0.f;
 if(wa<=1e-6f)wa=0;if(wb<=1e-6f)wb=0;
 if(wa==0&&wb==0)return out;
 if(p.overlap==0&&wa>0&&wb>0)return out; // semantic groups conflict: don't silently decide a color
 float denom=cp_max(1.f,wa+wb);wa=wa/denom;wb=wb/denom;
 float scale=cp_sat(p.amount)*(dp?src.a:1.f);
 if(wa>0){CPFloat4 ca=cp_associate(a,ap,0);out.r+=(ca.r-base.r)*wa*scale;out.g+=(ca.g-base.g)*wa*scale;out.b+=(ca.b-base.b)*wa*scale;}
 if(wb>0){CPFloat4 cb=cp_associate(b,bp,0);out.r+=(cb.r-base.r)*wb*scale;out.g+=(cb.g-base.g)*wb*scale;out.b+=(cb.b-base.b)*wb*scale;}
 if(!cp_finite(out.r)||!cp_finite(out.g)||!cp_finite(out.b))return cp_associate(src,sp,dp);
 out.a=src.a;
 return out;
}
