#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

namespace acl {
constexpr double PI=3.14159265358979323846;
struct Color{float r=.99f,g=1.f,b=.90f;};
struct Controls {
 double sx=122.3, sy=206.5, direction=238.5, spread=29., length=265., width=.48, speed=24.;
 int count=7, breaks=4, seed=754;
 double strength=1.06, drift=0., gapSize=100., angleDrift=.70, angleRate=.28;
 Color color{};
 bool only=false;
};
struct Window{int x1,y1,x2,y2;};
struct Canvas{double x0,y0,w,h,rx,ry,par;};
struct V{double x,y;};
struct Ray{
 V origin,d; double length,width,offset,energy;
 std::array<double,13> enter{},exit{},light{};
 int spans=0;
};
inline double clean(double v,double lo,double hi,double def){return std::isfinite(v)?std::clamp(v,lo,hi):def;}
inline float cleanColor(float v){return float(clean(v,0.,16.,0.));}
inline double mix(double a,double b,double t){return a+(b-a)*t;}
inline double fract(double x){return x-std::floor(x);}
inline double smooth(double x){x=std::clamp(x,0.,1.);return x*x*(3.-2.*x);}
inline uint32_t hash(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
inline double rnd(uint32_t key,uint32_t slot){return (hash(key^hash(slot+0x9e3779b9u))>>8)*(1./16777216.);}
inline Controls sanitize(Controls a){
 a.sx=clean(a.sx,-400.,500.,122.3); a.sy=clean(a.sy,-400.,500.,206.5);
 a.direction=clean(a.direction,-3600.,3600.,238.5); a.spread=clean(a.spread,0.,180.,29.);
 a.length=clean(a.length,0.,600.,265.);a.width=clean(a.width,0.,12.,.48);
 a.speed=clean(a.speed,-600.,600.,24.);a.count=std::clamp(a.count,0,64);a.breaks=std::clamp(a.breaks,0,12);
 a.strength=clean(a.strength,0.,16.,1.06);a.drift=clean(a.drift,0.,8.,0.);
 a.gapSize=clean(a.gapSize,0.,300.,100.);
 a.angleDrift=clean(a.angleDrift,0.,30.,.70);a.angleRate=clean(a.angleRate,0.,8.,.28);
 a.color={cleanColor(a.color.r),cleanColor(a.color.g),cleanColor(a.color.b)};return a;
}
inline bool valid(Canvas c){
 return std::isfinite(c.x0)&&std::isfinite(c.y0)&&std::abs(c.x0)<1.e6&&std::abs(c.y0)<1.e6&&
        c.w>=1.&&c.w<=65536.&&c.h>=1.&&c.h<=65536.&&c.rx>=1./128.&&c.rx<=16.&&c.ry>=1./128.&&c.ry<=16.&&c.par>=.05&&c.par<=20.;
}
inline bool empty(const Controls&p){return !p.count||p.width<=1.e-6||p.length<=1.e-6||p.strength<=0.;}
inline Ray ray(const Controls&p,int i,double h,double w,double seconds,const Canvas&c){
 const auto key=hash(uint32_t(p.seed)^hash(uint32_t(i+1)));
 const double q=p.count==1?.5:double(i)/(p.count-1);
 // Angle/length profiles retain the uneven depth layers seen in the supplied clip.
 const double tt=q*6.; const int j0=std::min(5,int(tt)); const double j1=tt-j0;
 const double angles[]={0.,.085,.303,.415,.616,.761,1.};
 const double reach[]={.895,.992,.75,.71,.789,.899,.964};
 const double k=mix(angles[j0],angles[j0+1],j1)+.10*(rnd(key,1)-.5)*(p.count==1?0.:1./(p.count-1));
 // Rotate each ray about its own anchored start; this is separate from along-ray
 // travel, gap displacement and optional perpendicular translation.
 const double f=p.angleRate*mix(.71,1.31,rnd(key,104));
 const double ph=fract(seconds*f+rnd(key,101));
 const double ph2=fract(seconds*f*2.+rnd(key,102));
 const double wobble=(p.angleDrift>0.&&p.angleRate>0.)?
   p.angleDrift*mix(.34,1.,rnd(key,103))*(.78*std::sin(2*PI*ph)+.22*std::sin(2*PI*ph2)):0.;
 const double theta=(p.direction+p.spread*(k-.5)+wobble)*PI/180.;
 const V d{std::cos(theta),std::sin(theta)}, n{-d.y,d.x};
 // Move the pattern and a small independent transverse wobble, not the scene.
 const double vel=(i==0?.045:mix(.18,1.55,rnd(key,2)))*p.speed*h*.01;
 const double motionGate=std::min(1.,std::abs(p.speed)/12.);
 const double phase=fract(seconds*mix(.18,.55,rnd(key,3))+rnd(key,4));
 const double slant=p.drift*h*.01*motionGate*std::sin(2*PI*phase)*(i==0?.15:mix(.25,1.,k));
 Ray r; r.origin={c.x0+w*p.sx*.01+n.x*slant,c.y0+h*p.sy*.01+n.y*slant};
 r.d=d;
 r.length=h*p.length*.01*mix(reach[j0],reach[j0+1],j1)*mix(.98,1.02,rnd(key,5));
 r.width=h*p.width*.01*mix(.33,1.90,k)*mix(.72,1.26,rnd(key,6));
 r.offset=r.length*mix(.025,.12,rnd(key,7));
 r.energy=mix(.10,.98,std::pow(std::clamp(k,0.,1.),1.24))*mix(.72,1.,rnd(key,8));
 const double span=r.length-r.offset;
 if(!p.breaks||p.gapSize<=0.){const double delta=span*.06*motionGate*std::sin(2.*PI*phase)*(i==0?.18:1.);r.enter[0]=r.offset+span*.09+delta;r.exit[0]=r.length-span*.08+delta;r.light[0]=1.;r.spans=1;return r;}
 // A circular partition gives exactly N seeded slots. Irregular weights preserve
 // an occasional very short dash and a larger dead area without overlapping gaps.
 std::array<double,12> bw{},gw{};double bsum=0.,gsum=0.;
 for(int j=0;j<p.breaks;++j){
  bw[j]=.04+std::pow(rnd(key,20u+j),1.8);gw[j]=.09+std::pow(rnd(key,40u+j),1.5);
  bsum+=bw[j];gsum+=gw[j];
 }
 const double gapTotal=std::clamp(mix(.11,.30,rnd(key,9))*p.gapSize*.01,0.,.84);
 const double move=fract(rnd(key,10)+vel*seconds/span);
 double x=0.;
 for(int j=0;j<p.breaks;++j){
  const double luminous=(1.-gapTotal)*bw[j]/bsum;
  const double s=fract(x+move), e=s+luminous;
  const double lum=mix(.54,1.16,rnd(key,70u+j));
  r.light[r.spans]=lum;
  r.enter[r.spans]=r.offset+s*span;
  r.exit[r.spans++]=r.offset+std::min(e,1.)*span;
  if(e>1.){r.light[r.spans]=lum;r.enter[r.spans]=r.offset;r.exit[r.spans++]=r.offset+(e-1.)*span;}
  x+=luminous+gapTotal*gw[j]/gsum;
 }
 return r;
}
// Sparse scanlines; every location is computed from absolute coordinates.
// PixelUnits are canonical units per delivered pixel (supports proxy and non-square PAR).
template<class Pixel,class Abort>
bool draw(Canvas c,Window win,Controls raw,double seconds,Pixel pixel,Abort abort){
 if(!valid(c)||!std::isfinite(seconds)||win.x1>=win.x2||win.y1>=win.y2)return false;
 auto p=sanitize(raw); if(empty(p))return true;
 seconds=std::clamp(seconds,-1.e7,1.e7);
 const double px=c.par/c.rx,py=1./c.ry;
 const double slop=std::max(px,py);
 auto clipint=[](double x,int lo,int hi){return int(std::clamp(x,double(lo),double(hi)));};
 for(int i=0;i<p.count;++i){
  if(abort())return false;
  const Ray r=ray(p,i,c.h,c.w,seconds,c);
  const double aaN=.5*(std::abs(r.d.y)*px+std::abs(r.d.x)*py);
  const double aaT=.5*(std::abs(r.d.x)*px+std::abs(r.d.y)*py);
  const double edge=.5*r.width+slop;
  for(int j=0;j<r.spans;++j){
   const double lo=r.enter[j],hi=r.exit[j],len=hi-lo;
   if(len<=0.)continue;
   const double x1=r.origin.x+r.d.x*lo,x2=r.origin.x+r.d.x*hi;
   const double y1=r.origin.y+r.d.y*lo,y2=r.origin.y+r.d.y*hi;
   const int ymin=clipint(std::floor((std::min(y1,y2)-edge)/py),win.y1,win.y2);
   const int ymax=clipint(std::ceil((std::max(y1,y2)+edge)/py),win.y1,win.y2);
   const int bx1=clipint(std::floor((std::min(x1,x2)-edge)/px),win.x1,win.x2);
   const int bx2=clipint(std::ceil((std::max(x1,x2)+edge)/px),win.x1,win.x2);
   if(bx1>=bx2)continue;
   const bool choppedLo=lo<=r.offset+1e-9,choppedHi=hi>=r.length-1e-9;
   const double tip=std::min(len*.37,std::max(2.5*r.width,c.h*.025));
   const double blunt=std::max(aaT,std::min(tip*.49,c.h*.010));
   for(int y=ymin;y<ymax;++y){
    if((y&63)==0&&abort())return false;
    const double dy=(double(y)+.5)*py-r.origin.y;
    int xmin=bx1,xmax=bx2;
    if(std::abs(r.d.y)>.05){
      const double mid=r.origin.x+dy*r.d.x/r.d.y;
      const double b=edge/std::abs(r.d.y);
      xmin=clipint(std::floor((mid-b)/px),bx1,bx2);
      xmax=clipint(std::ceil((mid+b)/px),bx1,bx2);
    }
    for(int x=xmin;x<xmax;++x){
     const double dx=(double(x)+.5)*px-r.origin.x;
     const double t=dx*r.d.x+dy*r.d.y, dist=std::abs(dx*r.d.y-dy*r.d.x);
     if(t<lo-aaT||t>hi+aaT||dist>=edge)continue;
     const double hitA=std::clamp((t-lo+aaT)/(2.*aaT),0.,1.);
     const double hitB=std::clamp((hi-t+aaT)/(2.*aaT),0.,1.);
     const double u0=std::max(t-lo,0.),u1=std::max(hi-t,0.);
     const double feather0=std::max(blunt,choppedLo?tip:blunt);
     const double feather1=std::max(blunt,choppedHi?tip:blunt);
     const double taper=(.12+.88*smooth(u0/feather0))*(.12+.88*smooth(u1/feather1));
     const double localW=r.width*taper*(.86+.14*smooth((t-r.offset)/(c.h*.38)));
     // Integrating the side profile across a pixel keeps subpixel rays from vanishing.
     const double cover=std::clamp((std::min(dist+aaN,localW*.5)-std::max(dist-aaN,-localW*.5))/(2.*aaN),0.,1.);
     const double endEnvelope=(.18+.82*smooth((t-r.offset)/(c.h*.21)))*(.25+.75*smooth((r.length-t)/(c.h*.16)));
     const float alpha=float(std::min(1.,cover*hitA*hitB*r.energy*r.light[j]*endEnvelope));
     if(alpha>0.f)pixel(x,y,alpha);
    }
   }
  }
 }
 return true;
}
struct RGBA{float r,g,b,a;};
inline RGBA over(RGBA s,RGBA under,bool straight){
 const float inv=1.f-s.a, u=straight ? under.a : 1.f;
 RGBA o{s.r+under.r*u*inv,s.g+under.g*u*inv,s.b+under.b*u*inv,s.a+under.a*inv};
 if(straight&&o.a!=0.f){o.r/=o.a;o.g/=o.a;o.b/=o.a;}
 return o;
}
}

