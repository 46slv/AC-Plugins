// SPDX-License-Identifier: Apache-2.0
#include "particles.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <algorithm>
#include <cstring>
namespace circle {
namespace{
constexpr double PI=3.1415926535897932384626433832795;
constexpr unsigned MAX_COUNT=1024u;
constexpr int MAX_DIM=16384;
uint32_t hash(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}
double random(uint32_t i,uint32_t lane){return double(hash(i*0x9e3779b9u+0x6ac690c5u+lane*0x85ebca6bu)>>8)*(1.0/16777216.0);}
double wrap(double x,double span){double r=std::fmod(x,span);return r<0?r+span:r;}
double smooth(double a){a=std::clamp(a,0.,1.);return a*a*(3.-2.*a);}
bool finite(double x){return std::isfinite(x);}
bool metricValid(CPMetric m){return std::isfinite(m.sx)&&std::isfinite(m.sy)&&std::isfinite(m.aa)&&m.sx>0.f&&m.sy>0.f&&m.aa>0.f;}
}
bool validView(CPView v){
 long long w=(long long)v.x2-v.x1,h=(long long)v.y2-v.y1;
 if(!v.present||!v.p||v.p%4||v.stride==std::numeric_limits<long long>::min()||v.stride%4||w<=0||h<=0||w>MAX_DIM||h>MAX_DIM||w*h>67108864||std::llabs(v.stride)<16*w||std::llabs(v.stride)>2147483647LL||(v.premult!=0&&v.premult!=1))return false;
 auto off=(unsigned long long)std::llabs(v.stride)*(unsigned long long)(h-1);auto row=(unsigned long long)w*16;
 if(v.stride<0)return v.p>=off&&v.p<=UINT64_MAX-row;
 return v.p<=UINT64_MAX-off&&v.p+off<=UINT64_MAX-row;
}
bool contains(CPView v,CPWindow w){return w.x1>=v.x1&&w.y1>=v.y1&&w.x2<=v.x2&&w.y2<=v.y2&&w.x1<=w.x2&&w.y1<=w.y2;}
bool makeParticles(const Geometry& g,const Params& par,double frame,std::vector<CPParticle>& dest,CPMetric&m){
 dest.clear();
 if(!finite(g.x1)||!finite(g.y1)||!finite(g.x2)||!finite(g.y2)||!finite(g.scaleX)||!finite(g.scaleY)||!finite(g.par)||!finite(g.fps)||!finite(frame)||std::abs(frame)>1e10||g.x2<=g.x1||g.y2<=g.y1||g.scaleX<=0||g.scaleY<=0||g.par<=0||g.fps<=0||g.fps>1000||g.scaleX>16||g.scaleY>16||g.par>16)return false;
 if(par.count<0||par.count>int(MAX_COUNT)||!finite(par.speed)||!finite(par.dir)||!finite(par.dirRandom)||!finite(par.size)||!finite(par.sizeRandom)||par.speed<0||par.speed>2000||par.dir<-360||par.dir>360||par.dirRandom<0||par.dirRandom>100||par.size<.5||par.size>256||par.sizeRandom<0||par.sizeRandom>100)return false;
 if(!finite(par.lifetime)||!finite(par.fade)||!finite(par.gap)||!finite(par.maxSpeed)||par.lifetime<0||par.lifetime>60||par.fade<0||par.fade>5||par.gap<0||par.gap>10||par.maxSpeed<0||par.maxSpeed>2500)return false;
 const double w=g.x2-g.x1,h=g.y2-g.y1,unit=h/1080.,px=g.par/g.scaleX,py=1./g.scaleY;
 if(w/h>64||h/w>64||w>262144||h>262144||px>262144||py>262144||std::abs(g.x1/px)>1e7||std::abs(g.y1/py)>1e7||std::abs(g.x2/px)>1e7||std::abs(g.y2/py)>1e7)return false;
 m={float(px),float(py),float(std::max(px,py))};if(!metricValid(m))return false;
 const double t=frame/g.fps,spread=par.dirRandom*.01,sizeRand=par.sizeRandom*.01;
 // Bound the total reference-pixel speed, including the lateral derivative.
 const double capped=par.maxSpeed>0?std::min(par.speed,par.maxSpeed/std::sqrt(1.+(.48*spread)*(.48*spread))):par.speed;
 const double vel=capped*unit,margin=unit*(par.size*.5*(1.+sizeRand)*(par.sizeChange?1.25:1.)+8.);
 const double spanX=w+2*margin,spanY=h+2*margin;
 dest.reserve(par.count);
 for(uint32_t i=0;i<uint32_t(par.count);++i){
  // Fixed per-index seed: count changes only add/remove particles; seek order never enters the state.
  double theta=(par.dir+(random(i,2)*2-1)*45*spread)*PI/180.;
  double co=std::cos(theta),si=std::sin(theta);
  double omega=2*PI*(.22+.30*random(i,3));
  double phase=2*PI*random(i,4);
  // Lateral sinusoidal movement is continuous and bounded; no jitter from frame-to-frame random draws.
  double lateral=vel*.48*spread/omega*(std::sin(std::remainder(omega*t,2*PI)+phase)-std::sin(phase));
  double x=g.x1-margin+wrap(spanX*random(i,0)+vel*t*co-lateral*si,spanX);
  double y=g.y1-margin+wrap(spanY*random(i,1)+vel*t*si+lateral*co,spanY);
  double radius=unit*.5*std::max(.25,par.size*(1.+(random(i,5)*2-1)*sizeRand));
  if(par.sizeChange){const double omegaSize=2.*PI*(.35+.45*random(i,8));radius*=1.+.25*std::sin(std::remainder(omegaSize*t,2.*PI)+2.*PI*random(i,9));}
  double opacity=1.;
  if(par.lifetime>0.){
   // Each persistent particle index has its own lifetime and cycle phase. No previous frame state.
   const double life=par.lifetime*(.75+.5*random(i,6)),period=life+par.gap;
   const double age=wrap(t+period*random(i,7),period),edge=std::min(life*.5,par.fade);
   if(age>=life)opacity=0.;
   else if(edge>0.)opacity=smooth(age/edge)*smooth((life-age)/edge);
  }
  float cx=float(x/px),cy=float(y/py),r=float(radius);
  double padX=(double(r)+.5*m.aa)/m.sx,padY=(double(r)+.5*m.aa)/m.sy;
  CPParticle p{cx,cy,r,int(std::floor(cx-padX)),int(std::floor(cy-padY)),int(std::ceil(cx+padX)),int(std::ceil(cy+padY)),float(opacity)};
  dest.push_back(p);
 }
 return true;
}
bool cpu(CPView dst,CPWindow w,const std::vector<CPParticle>&particles,CPMetric m){
 if(!validView(dst)||!contains(dst,w)||!metricValid(m)||particles.size()>MAX_COUNT)return false;
 if(w.x1==w.x2||w.y1==w.y2)return true;
 for(int y=w.y1;y<w.y2;++y)std::memset(cp_ptr(dst,w.x1,y),0,size_t(w.x2-w.x1)*sizeof(CPFloat4));
 for(const auto&p:particles){
  int x1=cp_maxi(p.x1,w.x1),x2=cp_mini(p.x2,w.x2),y1=cp_maxi(p.y1,w.y1),y2=cp_mini(p.y2,w.y2);
  if(x2<=x1||y2<=y1)continue;
  for(int y=y1;y<y2;++y){
   auto*row=cp_ptr(dst,x1,y);
   for(int x=x1;x<x2;++x,++row){
    if(row->a>=1.f)continue;
    float a=cp_coverage(p,m,x,y);
    if(a>row->a){float rgb=dst.premult?a:1.f;*row={rgb,rgb,rgb,a};}
   }
  }
 }
 return true;
}
}
