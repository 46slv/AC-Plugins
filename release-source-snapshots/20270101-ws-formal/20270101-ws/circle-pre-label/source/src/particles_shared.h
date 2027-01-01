// SPDX-License-Identifier: Apache-2.0
#pragma once
#if !defined(__CUDACC__) && !defined(__CUDACC_RTC__)
#include <cmath>
#define CPHD inline
CPHD float cp_sqrt(float x){return std::sqrt(x);}
#else
#define CPHD __device__ __forceinline__
CPHD float cp_sqrt(float x){return sqrtf(x);}
#endif
struct CPView {unsigned long long p; long long stride; int x1,y1,x2,y2; int premult,present;};
struct CPWindow {int x1,y1,x2,y2;};
struct CPFloat4{float r,g,b,a;};
struct CPParticle {float cx,cy,r; int x1,y1,x2,y2;float opacity=1.f;};
struct CPMetric {float sx,sy,aa;};
CPHD int cp_mini(int a,int b){return a<b?a:b;}
CPHD int cp_maxi(int a,int b){return a>b?a:b;}
CPHD float cp_min(float a,float b){return a<b?a:b;}
CPHD float cp_max(float a,float b){return a>b?a:b;}
CPHD CPFloat4* cp_ptr(CPView v,int x,int y){
 return reinterpret_cast<CPFloat4*>(v.p+(long long)(y-v.y1)*v.stride+(long long)(x-v.x1)*16);
}
CPHD float cp_coverage(CPParticle p,CPMetric m,int x,int y){
 float dx=(float(x)+.5f-p.cx)*m.sx,dy=(float(y)+.5f-p.cy)*m.sy;
 float d2=dx*dx+dy*dy,half=m.aa*.5f,inner=p.r-half,outer=p.r+half;
 if(p.opacity<=0.f||d2>=outer*outer)return 0.f;
 if(inner>0.f&&d2<=inner*inner)return p.opacity;
 return cp_min(1.f,cp_max(0.f,.5f+(p.r-cp_sqrt(d2))/m.aa))*p.opacity;
}
