#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>
#include "sparkle_abi.h"
#include "sparkle_shared.h"
namespace acspark {
using Pixel=SparkPixel;
struct Rect{int x1,y1,x2,y2;int w()const{return x2-x1;}int h()const{return y2-y1;}};
inline bool valid(Rect a){return a.x1<a.x2&&a.y1<a.y2;}
inline Rect intersect(Rect a,Rect b){return {std::max(a.x1,b.x1),std::max(a.y1,b.y1),std::min(a.x2,b.x2),std::min(a.y2,b.y2)};}
enum class Association{Premul=0,Straight=1,Opaque=2};
struct Image{char*data=nullptr;Rect bounds{},rod{};ptrdiff_t rowBytes=0;Association assoc=Association::Premul;double par=1,sx=1,sy=1;};
inline ImgSpec spec(const Image&i){return {i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,int(i.assoc),static_cast<long long>(i.rowBytes),i.par,i.sx,i.sy};}
inline bool containsRoD(const Image&i){return i.bounds.x1<=i.rod.x1&&i.bounds.y1<=i.rod.y1&&i.bounds.x2>=i.rod.x2&&i.bounds.y2>=i.rod.y2;}
inline bool good(const Image&i){
 auto w=int64_t(i.bounds.x2)-i.bounds.x1,h=int64_t(i.bounds.y2)-i.bounds.y1;
 auto rw=int64_t(i.rod.x2)-i.rod.x1,rh=int64_t(i.rod.y2)-i.rod.y1;
 return i.data&&reinterpret_cast<uintptr_t>(i.data)%4==0&&i.rowBytes%4==0&&w>0&&h>0&&rw>0&&rh>0&&w<=16384&&h<=16384&&rw<=16384&&rh<=16384&&w*h<=67108864&&std::abs(int64_t(i.rowBytes))>=w*16&&std::isfinite(i.par)&&i.par>0&&std::isfinite(i.sx)&&i.sx>0&&std::isfinite(i.sy)&&i.sy>0;
}
inline bool overlaps(const Image&a,const Image&b){
 auto ext=[](const Image&i){auto p=reinterpret_cast<uintptr_t>(i.data),q=reinterpret_cast<uintptr_t>(i.data+ptrdiff_t(i.bounds.h()-1)*i.rowBytes);return std::pair<uintptr_t,uintptr_t>{std::min(p,q),std::max(p,q)+uintptr_t(i.bounds.w())*16u};};
 auto x=ext(a),y=ext(b);return x.first<y.second&&y.first<x.second;
}
inline bool sameAlias(const Image&a,const Image&b){return a.data==b.data&&a.rowBytes==b.rowBytes&&a.bounds.x1==b.bounds.x1&&a.bounds.y1==b.bounds.y1&&a.bounds.x2==b.bounds.x2&&a.bounds.y2==b.bounds.y2;}
struct Settings{
 double threshold=.68,length=42,cross=.72,width=2.1,rotation=25,strength=.82,halo=.18,sizeWiggle=.14,strengthWiggle=.18,twinkleHz=.85,mix=1,time=0,fps=24;
 int seed=17,quality=1;double flashRate=0,flashDuration=.12,flashRandom=.85;
};
inline double cleanD(double v,double lo,double hi,double fallback){return std::isfinite(v)?std::clamp(v,lo,hi):fallback;}
inline Settings clean(Settings p){
 p.threshold=cleanD(p.threshold,0,8,.68);p.length=cleanD(p.length,1,256,42);p.cross=cleanD(p.cross,0,1,.72);p.width=cleanD(p.width,.4,24,2.1);p.rotation=cleanD(p.rotation,-360,360,25);p.strength=cleanD(p.strength,0,8,.82);p.halo=cleanD(p.halo,0,2,.18);p.sizeWiggle=cleanD(p.sizeWiggle,0,.6,.14);p.strengthWiggle=cleanD(p.strengthWiggle,0,.8,.18);p.twinkleHz=cleanD(p.twinkleHz,0,8,.85);p.mix=cleanD(p.mix,0,1,1);p.time=cleanD(p.time,-10000000,10000000,0);p.fps=cleanD(p.fps,1,240,24);p.quality=std::clamp(p.quality,0,2);p.flashRate=cleanD(p.flashRate,0,12,0);p.flashDuration=cleanD(p.flashDuration,.025,1,.12);p.flashRandom=cleanD(p.flashRandom,0,1,.85);return p;
}
inline uint32_t hash(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}
inline double lattice(int x,int y,uint32_t seed){return double(hash(uint32_t(x)*0x9e3779b9u^uint32_t(y)*0x85ebca6bu^seed)>>8)/16777215.;}
inline double field(double x,double y,uint32_t seed){double u=x/24.,v=y/24.;int a=int(std::floor(u)),b=int(std::floor(v));double fx=u-a,fy=v-b;fx=fx*fx*(3-2*fx);fy=fy*fy*(3-2*fy);double m=lattice(a,b,seed),n=lattice(a+1,b,seed),q=lattice(a,b+1,seed),r=lattice(a+1,b+1,seed);return (m+(n-m)*fx)*(1-fy)+(q+(r-q)*fx)*fy;}
// Deterministic pulse train in a continuous local field. No temporal state or inferred permanent particle IDs.
inline double flashGain(double x,double y,double sec,const Settings&p){
 if(p.flashRate<=0.)return 1.;
 const uint32_t sd=uint32_t(p.seed)^0x3a9c756bu;const double sx=x*.45,sy=y*.45;
 const double phase=p.flashRandom*field(sx,sy,sd);const double u=sec*p.flashRate+phase;
 const int64_t k=int64_t(std::floor(u));const double half=.5*std::min(.88,p.flashDuration*p.flashRate);
 double best=0.;for(int n=-1;n<=1;++n){const int64_t cycle=k+n;const uint32_t lane=hash(uint32_t(cycle)^sd^0x83da59b1u);
  const double jitter=.54*p.flashRandom*(field(sx+17.,sy-29.,lane)-.5);
  const double d=std::abs(u-(double(cycle)+.5+jitter));
  const double a=std::clamp(1.-d/half,0.,1.);best=std::max(best,a*a*(3.-2.*a));
 }
 return best;
}
struct Stats{
 double w=0,x=0,y=0,r=0,g=0,b=0;float peak=0;unsigned area=0;
 void add(const Stats&s){w+=s.w;x+=s.x;y+=s.y;r+=s.r;g+=s.g;b+=s.b;peak=std::max(peak,s.peak);area+=s.area;}
};
struct Run{int lo,hi;unsigned id;};
struct Cluster{unsigned parent;Stats s;};
inline unsigned root(std::vector<Cluster>&v,unsigned a){unsigned r=a;while(v[r].parent!=r)r=v[r].parent;while(v[a].parent!=a){auto b=v[a].parent;v[a].parent=r;a=b;}return r;}
inline void join(std::vector<Cluster>&v,unsigned a,unsigned b){a=root(v,a);b=root(v,b);if(a==b)return;if(a>b)std::swap(a,b);v[b].parent=a;v[a].s.add(v[b].s);}
inline float highlight(Pixel z, Association a){
 if(a!=Association::Opaque&&(!(z.a>0)||!spfinite(z.a)))return 0.f;
 float al=a==Association::Straight?spsat(z.a):1.f;
 float r=spfinite(z.r)?std::max(0.f,z.r):0.f,g=spfinite(z.g)?std::max(0.f,z.g):0.f,b=spfinite(z.b)?std::max(0.f,z.b):0.f;
 return (.2126f*r+.7152f*g+.0722f*b)*al;
}
struct Detected{std::vector<Seed> seeds;size_t components=0;};
inline Detected detect(const Image&i,Settings p){
 p=clean(p);Detected result;if(p.mix==0||p.strength==0)return result;
 std::vector<Cluster> cs;std::vector<Run> prev,cur;
 cs.reserve(2048);prev.reserve(i.rod.w()/2+1);cur.reserve(i.rod.w()/2+1);
 float th=float(p.threshold);double energyDenom=std::max(.10,1.-p.threshold);
 for(int y=i.rod.y1;y<i.rod.y2;y++){
   const auto* row=reinterpret_cast<const Pixel*>(i.data+ptrdiff_t(y-i.bounds.y1)*i.rowBytes)+i.rod.x1-i.bounds.x1;
   cur.clear();size_t cursor=0;int k=0;
   while(k<i.rod.w()){
     float lum=highlight(row[k],i.assoc);
     if(!(lum>th)){++k;continue;}
     int lo=k;Stats stat;
     do{
       auto px=spPM(row[k],int(i.assoc));
       double e=std::min(64.0,double(lum-th)/energyDenom);
       // Weighted centroid and source chromaticity; highlights are measured
       // in associated luminance, including their true input coverage.
       stat.w+=e;stat.x+=e*(double(i.rod.x1+k)+.5);stat.y+=e*(double(y)+.5);
       double inv=e/std::max(double(lum),1e-12);
       stat.r+=std::max(0.f,px.r)*inv;stat.g+=std::max(0.f,px.g)*inv;stat.b+=std::max(0.f,px.b)*inv;
       stat.peak=std::max(stat.peak,float(e));++stat.area;++k;
       if(k==i.rod.w())break;lum=highlight(row[k],i.assoc);
     }while(lum>th);
     unsigned id=unsigned(cs.size());cs.push_back({id,stat});cur.push_back({lo,k-1,id});
     while(cursor<prev.size()&&prev[cursor].hi<lo)++cursor;
     for(size_t j=cursor;j<prev.size()&&prev[j].lo<=k-1;++j)join(cs,id,prev[j].id);
   }
   prev.swap(cur);
 }
 std::vector<unsigned> roots;
 for(unsigned n=0;n<cs.size();++n)if(cs[n].parent==n&&cs[n].s.w>0)roots.push_back(n);
 result.components=roots.size();size_t cap= size_t(p.quality==0?256:p.quality==1?1024:4096);
 auto stronger=[&](unsigned a,unsigned b){if(cs[a].s.peak!=cs[b].s.peak)return cs[a].s.peak>cs[b].s.peak;if(cs[a].s.w!=cs[b].s.w)return cs[a].s.w>cs[b].s.w;return a<b;};
 if(roots.size()>cap){std::nth_element(roots.begin(),roots.begin()+cap,roots.end(),stronger);roots.resize(cap);}
 std::sort(roots.begin(),roots.end());
 double sec=p.time/p.fps;constexpr double tau=6.28318530717958647693;
 for(auto id:roots){
   const auto& s=cs[id].s;double x=s.x/s.w*i.par/i.sx,y=s.y/s.w/i.sy;
   double phase=field(x,y,uint32_t(p.seed))*tau, variation=field(x+9,y-13,uint32_t(p.seed)^0xa24baed4u);
   double oscillator=p.twinkleHz>0?std::sin(tau*sec*p.twinkleHz*(.85+.30*variation)+phase):0.;
   double size=1.+p.sizeWiggle*oscillator;double gain=1.+p.strengthWiggle*oscillator;
   if(p.flashRate>0){gain*=flashGain(x,y,sec,p);if(gain<=0)continue;}
   float core=float(std::clamp(std::sqrt(s.area*i.par/(i.sx*i.sy)/3.141592653589793),.45,18.));
   float l=float(p.length*size),w=float(p.width*std::sqrt(size));
   Seed z{float(x),float(y),core,l,float(l*p.cross),w,core+std::max(4.f,l*.24f),float(s.peak*p.strength*gain),float(s.r/s.w),float(s.g/s.w),float(s.b/s.w)};
   result.seeds.push_back(z);
 }
 return result;
}
struct Bins{RenderSpec params{};std::vector<unsigned> offset,indices;};
inline Bins bins(const Image&o,Rect win,const std::vector<Seed>&seeds,Settings p){
 p=clean(p);Bins b;const int tile=32,cols=(win.w()+tile-1)/tile,rows=(win.h()+tile-1)/tile;double a=p.rotation*3.141592653589793/180.;
 b.params={win.x1,win.y1,win.x2,win.y2,tile,cols,rows,float(std::cos(a)),float(std::sin(a)),float(p.halo),float(p.mix)};
 std::vector<unsigned> counts(size_t(cols)*rows,0);
 auto visit=[&](const Seed& z,auto&&fn){
   float R=std::max(std::max(z.major,z.minor)+z.core+z.width,z.halo);
   double dx=o.par/o.sx,dy=1./o.sy;
   auto clampPix=[](double v,int lo,int hi){return int(std::clamp(v,double(lo),double(hi)));};
   int x0=clampPix(std::floor((z.cx-R)/dx-.5),win.x1,win.x2),x1=clampPix(std::ceil((z.cx+R)/dx-.5)+1,win.x1,win.x2);
   int y0=clampPix(std::floor((z.cy-R)/dy-.5),win.y1,win.y2),y1=clampPix(std::ceil((z.cy+R)/dy-.5)+1,win.y1,win.y2);
   if(x0>=x1||y0>=y1)return;
   // Old broad circle is only the candidate search. Reject tiles that cannot touch
   // either tapered arm or (when enabled) the halo. Conservative bounds of pixel
   // centers in the *same canonical coordinate system* as spAt; do not reorder seeds.
   // Padding covers conversion of global canonical positions to float and rounding
   // in the two dot products. Large coordinates get proportionally larger slack.
   const double c=b.params.c, sn=b.params.s;
   const double ac=std::abs(c), as=std::abs(sn);
   for(int y=(y0-win.y1)/tile;y<=(y1-1-win.y1)/tile;y++)for(int x=(x0-win.x1)/tile;x<=(x1-1-win.x1)/tile;x++){
      const int px0=win.x1+x*tile,px1=std::min(win.x2-1,px0+tile-1);
      const int py0=win.y1+y*tile,py1=std::min(win.y2-1,py0+tile-1);
      const double mx=((double(px0)+double(px1))*.5+.5)*dx;
      const double my=((double(py0)+double(py1))*.5+.5)*dy;
      const double hx=(double(px1)-px0)*.5*dx,hy=(double(py1)-py0)*.5*dy;
      const double xx=mx-z.cx,yy=my-z.cy;
      const double eps=0.001 + 16.*std::numeric_limits<float>::epsilon()*(std::abs(mx)+std::abs(my)+std::abs(double(z.cx))+std::abs(double(z.cy))+hx+hy+R+1.);
      const double u=c*xx+sn*yy,v=-sn*xx+c*yy;
      const double du=ac*hx+as*hy+eps,dv=as*hx+ac*hy+eps;
      const bool major=z.major>0 && std::abs(u)<=double(z.core)+z.major+du && std::abs(v)<=double(z.width)+dv;
      const bool minor=z.minor>0 && std::abs(v)<=double(z.core)+z.minor+dv && std::abs(u)<=double(z.width)*.88+du;
      const double qx=std::max(0.,std::abs(xx)-hx-eps),qy=std::max(0.,std::abs(yy)-hy-eps);
      const double hr=double(z.halo)+eps;
      const bool halo=b.params.haloAmount>0 && qx*qx+qy*qy<=hr*hr;
      if(major||minor||halo)fn(size_t(y)*cols+x);
   }
 };
 for(auto&z:seeds)visit(z,[&](size_t i){++counts[i];});
 b.offset.resize(counts.size()+1);for(size_t i=0;i<counts.size();i++){uint64_t n=uint64_t(b.offset[i])+counts[i];if(n>32*1024*1024)throw std::bad_alloc();b.offset[i+1]=unsigned(n);}
 b.indices.resize(b.offset.back());auto cursor=b.offset;
 for(unsigned id=0;id<seeds.size();++id)visit(seeds[id],[&](size_t i){b.indices[cursor[i]++]=id;});
 return b;
}
using Rows=std::function<void(int,int)>;using Parallel=std::function<void(int,int,const Rows&)>;
inline void serial(int a,int b,const Rows&f){f(a,b);}
inline void renderPrepared(const Image&i,const Image&o,Rect win,const Detected&d,const Bins&b,const Parallel&parallel=serial){
 auto is=spec(i),os=spec(o);parallel(win.y1,win.y2,[&](int a,int e){for(int y=a;y<e;y++)for(int x=win.x1;x<win.x2;x++)spAt(i.data,o.data,is,os,b.params,d.seeds.data(),b.offset.data(),b.indices.data(),x,y);});
}
inline size_t renderCPU(Image i,const Image&o,Rect win,Settings p,const Parallel&parallel=serial){
 if(!good(i)||!good(o)||!containsRoD(i))throw std::invalid_argument("image metadata");
 win=intersect(win,intersect(o.bounds,o.rod));if(!valid(win))return 0;
 if(i.par!=o.par||i.sx!=o.sx||i.sy!=o.sy)throw std::invalid_argument("mismatched source/output geometry");
 std::vector<Pixel> snap;
 if(overlaps(i,o)&&!sameAlias(i,o)){
   snap.resize(size_t(i.bounds.w())*i.bounds.h());for(int y=0;y<i.bounds.h();++y)std::memcpy(snap.data()+size_t(y)*i.bounds.w(),i.data+ptrdiff_t(y)*i.rowBytes,size_t(i.bounds.w())*16);
   i.data=reinterpret_cast<char*>(snap.data());i.rowBytes=ptrdiff_t(i.bounds.w())*16;
 }
 auto d=detect(i,p);auto b=bins(o,win,d.seeds,p);renderPrepared(i,o,win,d,b,parallel);return d.seeds.size();
}
}
