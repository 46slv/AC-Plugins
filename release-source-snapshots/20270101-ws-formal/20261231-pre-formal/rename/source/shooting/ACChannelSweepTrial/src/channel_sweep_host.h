#pragma once
#include "gpu_abi.h"
#include "noise_core.h"
#include "channel_sweep_shared.h"
namespace anf {
struct ShootingSettings{
 int mode=0,routeMode=0,chR=0,chG=1,chB=2,chA=3,preset=0,blend=0,loop=0;
 double mix=1,intensity=.6,edgeIntensity=.25,edgeWidth=3,width=180,feather=.85,angle=25,position=.5,speed=0,time=0,fps=24;
 std::array<float,3> color{1.f,.91f,.72f};
};
inline ShootingSettings clean(ShootingSettings p){
 p.mode=!!p.mode;p.routeMode=!!p.routeMode;p.chR=std::clamp(p.chR,0,11);p.chG=std::clamp(p.chG,0,11);p.chB=std::clamp(p.chB,0,11);p.chA=std::clamp(p.chA,0,11);p.preset=std::clamp(p.preset,0,3);p.blend=!!p.blend;p.loop=!!p.loop;
 if(p.preset){p.routeMode=0;
  if(p.preset==1){p.chR=p.chG=p.chB=3;p.chA=6;}
  else if(p.preset==2){p.chR=0;p.chG=1;p.chB=2;p.chA=4;}
  else{p.chR=2;p.chG=1;p.chB=0;p.chA=3;}
 }
 p.mix=clampFinite(p.mix,0,1,1);p.intensity=clampFinite(p.intensity,0,4,.6);p.edgeIntensity=clampFinite(p.edgeIntensity,0,4,.25);p.edgeWidth=clampFinite(p.edgeWidth,0,64,3);
 p.width=clampFinite(p.width,1,4096,180);p.feather=clampFinite(p.feather,0,1,.85);p.angle=clampFinite(p.angle,-360,360,25);
 p.position=clampFinite(p.position,-2,3,.5);p.speed=clampFinite(p.speed,-10,10,0);p.time=clampFinite(p.time,-10000000,10000000,0);p.fps=clampFinite(p.fps,1,240,24);
 for(float&c:p.color)c=float(clampFinite(c,0,4,1));return p;
}
inline ImgSpec imgSpec(const Image&i){return{i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,int(i.association),static_cast<long long>(i.rowBytes),i.par,i.scaleX,i.scaleY};}
inline ShootingSpec spec(ShootingSettings p,Rect r,ImgSpec s){
 p=clean(p);double theta=p.angle*3.14159265358979323846/180.,nx=std::cos(theta),ny=std::sin(theta);
 double a=nx*s.rodx1*s.par/s.sx,b=nx*s.rodx2*s.par/s.sx,c=ny*s.rody1/s.sy,d=ny*s.rody2/s.sy;
 double lo=std::min(a,b)+std::min(c,d),hi=std::max(a,b)+std::max(c,d);
 double phase=p.position+(p.time/p.fps)*p.speed;if(p.loop)phase-=std::floor(phase);
 double center=lo-p.width*.5+(hi-lo+p.width)*phase;
 return{r.x1,r.y1,r.x2,r.y2,p.mode,p.routeMode,p.chR,p.chG,p.chB,p.chA,p.preset,p.blend,p.mix,p.intensity,p.edgeIntensity,p.edgeWidth,p.width,p.feather,nx,ny,center,p.color[0],p.color[1],p.color[2]};
}
inline void renderCPU(const Image&src,const Image&dst,Rect win,ShootingSettings p,const Parallel&parallel=serial){
 auto s=imgSpec(src),d=imgSpec(dst);auto f=spec(p,win,s);
 if(f.mode==0)parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;y++)for(int x=win.x1;x<win.x2;x++)routeAt(src.data,dst.data,s,d,f,x,y);});
 else parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;y++)for(int x=win.x1;x<win.x2;x++)sweepAt(src.data,dst.data,s,d,f,x,y);});
}
}
