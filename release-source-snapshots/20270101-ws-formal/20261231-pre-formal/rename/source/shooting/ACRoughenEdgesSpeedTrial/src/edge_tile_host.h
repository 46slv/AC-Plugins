#pragma once
#include "gpu_abi.h"
#include "noise_core.h"
#include "edge_tile_shared.h"
#include "rough_plan.h"
namespace anf {
struct FXSettings {
 int mode=0,seed=1,detail=2,frameEdge=0,mirrorX=1,mirrorY=1;
 double amount=9,size=48,irregularity=.8,phase=0,speed=.15,loop=0,mix=1;
 double scaleX=.75,scaleY=.75,offsetX=0,offsetY=0,speedX=0,speedY=0,gapX=0,gapY=0,canvasX=1,canvasY=1;
 double time=0,fps=24;
};
inline FXSettings clean(FXSettings s){
 auto c=[](double v,double lo,double hi,double d){return clampFinite(v,lo,hi,d);};
 s.mode=!!s.mode;s.seed=std::clamp(s.seed,0,99999);s.detail=std::clamp(s.detail,1,3);s.frameEdge=!!s.frameEdge;s.mirrorX=!!s.mirrorX;s.mirrorY=!!s.mirrorY;
 s.amount=c(s.amount,0,96,9);s.size=c(s.size,4,1024,48);s.irregularity=c(s.irregularity,0,1,.8);s.phase=c(s.phase,-100000,100000,0);s.speed=c(s.speed,-10,10,0);s.loop=c(s.loop,0,600,0);if(s.loop>0&&s.loop<.01)s.loop=.01;s.mix=c(s.mix,0,1,1);
 s.scaleX=c(s.scaleX,.1,4,.75);s.scaleY=c(s.scaleY,.1,4,.75);s.offsetX=c(s.offsetX,-100000,100000,0);s.offsetY=c(s.offsetY,-100000,100000,0);s.speedX=c(s.speedX,-10000,10000,0);s.speedY=c(s.speedY,-10000,10000,0);
 s.gapX=c(s.gapX,0,1,0);s.gapY=c(s.gapY,0,1,0);s.canvasX=c(s.canvasX,1,4,1);s.canvasY=c(s.canvasY,1,4,1);s.time=c(s.time,-10000000,10000000,0);s.fps=c(s.fps,1,240,24);return s;
}
inline FxSpec fxSpec(FXSettings a,Rect r){
 a=clean(a);double t=a.time/a.fps,phase=0;
 if(a.loop>0){phase=a.phase+t/a.loop;phase=(phase-std::floor(phase))*4.;}else phase=a.phase+t*a.speed;
 return{r.x1,r.y1,r.x2,r.y2,a.mode,a.seed,a.detail,a.frameEdge,a.mirrorX,a.mirrorY,int(a.loop>0),
 a.amount,a.size,a.irregularity,phase,a.mix,a.scaleX,a.scaleY,a.offsetX+t*a.speedX,a.offsetY+t*a.speedY,a.gapX,a.gapY};
}
inline ImgSpec imgSpec(const Image&i){return{i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,int(i.association),static_cast<long long>(i.rowBytes),i.par,i.scaleX,i.scaleY};}
inline bool fullOpaqueBlock(const char*p,ImgSpec s,ImgSpec d,FxSpec f,int x1,int y1,int x2,int y2){
 if(!sameGeom(s,d)||f.mode!=0||identityFx(f))return false;
 int hx=int(std::ceil(f.amount*s.sx/s.par))+2,hy=int(std::ceil(f.amount*s.sy))+2;
 int l=x1-hx,b=y1-hy,r=x2+hx,t=y2+hy;
 if(f.frameEdge&&(l<s.rodx1||b<s.rody1||r>s.rodx2||t>s.rody2))return false;
 l=std::max(l,s.rodx1);b=std::max(b,s.rody1);r=std::min(r,s.rodx2);t=std::min(t,s.rody2);
 if(l>=r||b>=t||int64_t(r-l)*(t-b)>16384)return false;
 if(s.assoc==2)return true;
 for(int y=b;y<t;y++)for(int x=l;x<r;x++)if(addr(p,s,x,y)[3]!=1.f)return false;
 return true;
}
inline void renderCPU(const Image&src,const Image&dst,Rect win,FXSettings p,const Parallel&parallel=serial){
 auto s=imgSpec(src),d=imgSpec(dst);auto f=fxSpec(p,win);
 // For expanded Tile canvas, identity in the original rectangle, tiled outside.
 if(f.mode==1){
  std::vector<Axis>a(win.w());for(int x=win.x1;x<win.x2;x++)a[x-win.x1]=axis(canX(d,x),f.offsetX,f.scaleX,f.gapX,s.rodx1,s.rodx2,s.par/s.sx,d.par/d.sx,f.mirrorX);
  parallel(win.y1,win.y2,[&](int b,int e){for(int y=b;y<e;y++){
   Axis ay=axis(canY(d,y),f.offsetY,f.scaleY,f.gapY,s.rody1,s.rody2,1./s.sy,1./d.sy,f.mirrorY);
   for(int x=win.x1;x<win.x2;x++){
    if(f.mix==0||(identityFx(f)&&sameGeom(s,d)&&inside(s,x,y)))copyAt(src.data,dst.data,s,d,x,y);
    else tileAt(src.data,dst.data,s,d,f,x,y,a[x-win.x1],ay);
   }
  }});
 }else{
  if(!identityFx(f)){RoughPlan plan;if(plan.build(src,s,d,f,win,parallel)){plan.render(src,dst,win,parallel);return;}}
  // CPU-only exact optimization: if EVERY alpha in a conservative halo is 1,
  // erosion cannot change coverage. All mixed blocks share the CUDA scalar formula.
  constexpr int B=32;
  parallel(0,(win.h()+B-1)/B,[&](int b,int e){
   for(int j=b;j<e;j++){int y1=win.y1+j*B,y2=std::min(y1+B,win.y2);for(int x1=win.x1;x1<win.x2;x1+=B){
    int x2=std::min(x1+B,win.x2);bool uniform=fullOpaqueBlock(src.data,s,d,f,x1,y1,x2,y2);
    for(int y=y1;y<y2;y++)for(int x=x1;x<x2;x++)roughAt(src.data,dst.data,s,d,f,x,y,uniform);
   }}
  });
 }
}
}
