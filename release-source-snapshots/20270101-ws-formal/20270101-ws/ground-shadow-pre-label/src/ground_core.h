#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>
#include "ground_abi.h"
#include "ground_shared.h"
namespace acground {
struct Rect {int x1,y1,x2,y2; int w()const{return x2-x1;} int h()const{return y2-y1;}};
inline bool valid(Rect r){return r.x2>r.x1&&r.y2>r.y1;}
inline Rect intersect(Rect a,Rect b){return {std::max(a.x1,b.x1),std::max(a.y1,b.y1),std::min(a.x2,b.x2),std::min(a.y2,b.y2)};}
enum class Association{Premul=0,Straight=1,Opaque=2};
struct Image {char*data=nullptr;Rect bounds{},rod{};ptrdiff_t rowBytes=0;Association assoc=Association::Premul;double par=1,sx=1,sy=1;};
inline ImgSpec spec(const Image&i){return {i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,int(i.assoc),static_cast<long long>(i.rowBytes),i.par,i.sx,i.sy};}
inline bool containsRoD(const Image&i){return i.bounds.x1<=i.rod.x1&&i.bounds.y1<=i.rod.y1&&i.bounds.x2>=i.rod.x2&&i.bounds.y2>=i.rod.y2;}
inline bool good(const Image&i){
 auto w=int64_t(i.bounds.x2)-i.bounds.x1,h=int64_t(i.bounds.y2)-i.bounds.y1,rw=int64_t(i.rod.x2)-i.rod.x1,rh=int64_t(i.rod.y2)-i.rod.y1;
 // Leave room for fixed-size tile increments and Gaussian halo. Sample coordinates are bounded by gsBilinear.
 auto coord=[](Rect r){return r.x1>=-999998000&&r.y1>=-999998000&&r.x2<=999998000&&r.y2<=999998000;};
 return coord(i.bounds)&&coord(i.rod)&&i.data&&reinterpret_cast<uintptr_t>(i.data)%4==0&&i.rowBytes%4==0&&w>0&&h>0&&rw>0&&rh>0&&w<=32768&&h<=32768&&rw<=32768&&rh<=32768&&w*h<=134217728&&std::abs(int64_t(i.rowBytes))>=w*16&&std::isfinite(i.par)&&i.par>0&&std::isfinite(i.sx)&&i.sx>0&&std::isfinite(i.sy)&&i.sy>0;
}
inline bool overlaps(const Image&a,const Image&b){
 auto ext=[](const Image&i){auto p=reinterpret_cast<uintptr_t>(i.data),q=reinterpret_cast<uintptr_t>(i.data+ptrdiff_t(i.bounds.h()-1)*i.rowBytes);return std::pair<uintptr_t,uintptr_t>{std::min(p,q),std::max(p,q)+uintptr_t(i.bounds.w())*16};};
 auto x=ext(a),y=ext(b);return x.first<y.second&&y.first<x.second;
}
struct Settings{double pivotX=.5,pivotY=.20,length=.55,direction=305,width=1.,tip=.75,skew=0,softness=3,opacity=.68,r=.055,g=.08,b=.14;int mode=0;bool expand=false;};
inline double cleanD(double v,double lo,double hi,double fallback){return std::isfinite(v)?std::clamp(v,lo,hi):fallback;}
inline Settings clean(Settings p){p.pivotX=cleanD(p.pivotX,-1,2,.5);p.pivotY=cleanD(p.pivotY,-1,2,.2);p.length=cleanD(p.length,0,3,.55);p.direction=cleanD(p.direction,-360,360,305);p.width=cleanD(p.width,.05,3,1);p.tip=cleanD(p.tip,.05,2,.75);p.skew=cleanD(p.skew,-1.5,1.5,0);p.softness=cleanD(p.softness,0,48,3);p.opacity=cleanD(p.opacity,0,1,.68);p.r=cleanD(p.r,0,16,.055);p.g=cleanD(p.g,0,16,.08);p.b=cleanD(p.b,0,16,.14);p.mode=std::clamp(p.mode,0,1);return p;}
inline bool active(Settings p){return p.length>0&&p.opacity>0;}
inline Projection projection(double x0,double y0,double x1,double y1,Settings p){
 double a=p.direction*3.14159265358979323846/180.,dx=std::cos(a),dy=std::sin(a);if(std::abs(dx)<1e-12)dx=0;if(std::abs(dy)<1e-12)dy=0;
 // The ground contact line stays horizontal. A direction with exactly zero vertical
 // component is singular, so clamp only the near-horizontal 4.6 degree endpoints.
 if(std::abs(dy)<.08){dy=dy>0?.08:-.08;dx=std::copysign(std::sqrt(1.-dy*dy),dx);}
 double X=x0+(x1-x0)*p.pivotX,Y=y0+(y1-y0)*p.pivotY;double scale=std::min(p.length*std::abs(dy),p.width*std::min(1.,p.tip));int n=scale<.34?4:scale<.8?2:1;
 return {X,Y,dx,dy,p.length,p.width,p.tip,p.skew,std::max(y1-Y,std::max(1.,y1-y0)*.05),n};
}
inline Projection projection(const Image&i,Settings p){return projection(i.rod.x1*i.par/i.sx,i.rod.y1/i.sy,i.rod.x2*i.par/i.sx,i.rod.y2/i.sy,p);}
inline std::pair<double,double> forward(const Projection&p,double x,double y){double u=x-p.px,v=y-p.py,l=p.length*v,side=gsTaper(p,v)*u+p.skew*v;return {p.px+p.dx*l+side,p.py+p.dy*l};}
struct BoundsD{double x1,y1,x2,y2;};
inline BoundsD projectedBounds(BoundsD src,Settings p){auto m=projection(src.x1,src.y1,src.x2,src.y2,p);BoundsD b{1e30,1e30,-1e30,-1e30};for(double x:{src.x1,src.x2})for(double y:{src.y1,src.y2,std::clamp(m.py,src.y1,src.y2),std::clamp(m.py+m.refH,src.y1,src.y2)}){auto z=forward(m,x,y);b.x1=std::min(b.x1,z.first);b.x2=std::max(b.x2,z.first);b.y1=std::min(b.y1,z.second);b.y2=std::max(b.y2,z.second);}double pad=p.softness+2;b.x1-=pad;b.y1-=pad;b.x2+=pad;b.y2+=pad;return b;}
inline Blur blur(const Image&o,Settings p){Blur b{};auto weights=[](float*dst,double r)->int{if(!(r>0)){dst[0]=1;return 0;}int n=r>=64.0?64:int(std::ceil(r));double sig=std::max(.33,r/2.7),sum=0;for(int k=-n;k<=n;k++){double w=std::exp(-.5*k*k/(sig*sig));dst[k+n]=float(w);sum+=w;}for(int k=0;k<=2*n;k++)dst[k]=float(dst[k]/sum);return n;};b.rx=weights(b.wx,p.softness*o.sx/o.par);b.ry=weights(b.wy,p.softness*o.sy);return b;}
inline OutputSpec outSpec(Settings p){return {p.mode,!active(p)&&p.mode==0,float(p.opacity),float(p.r),float(p.g),float(p.b)};}
using Rows=std::function<void(int,int)>;using Parallel=std::function<void(int,int,const Rows&)>;inline void serial(int a,int b,const Rows&f){f(a,b);}
inline Box box(Rect r){return {r.x1,r.y1,r.x2,r.y2};}
inline void renderCPU(Image i,const Image&o,Rect w,Settings p,const Parallel&parallel=serial){
 if(!good(i)||!good(o)||!containsRoD(i)||i.par!=o.par||i.sx!=o.sx||i.sy!=o.sy)throw std::invalid_argument("image geometry");
 w=intersect(w,intersect(o.bounds,o.rod));if(!valid(w))return;p=clean(p);if(o.assoc==Association::Opaque&&(p.mode!=0||i.assoc!=Association::Opaque||w.x1<i.rod.x1||w.y1<i.rod.y1||w.x2>i.rod.x2||w.y2>i.rod.y2))throw std::invalid_argument("opaque output");
 std::vector<Pixel> snap;if(overlaps(i,o)){snap.resize(size_t(i.bounds.w())*i.bounds.h());for(int y=0;y<i.bounds.h();y++)std::memcpy(snap.data()+size_t(y)*i.bounds.w(),i.data+ptrdiff_t(y)*i.rowBytes,size_t(i.bounds.w())*16);i.data=reinterpret_cast<char*>(snap.data());i.rowBytes=ptrdiff_t(i.bounds.w())*16;}
 auto is=spec(i),os=spec(o);auto pmap=projection(i,p);auto f=outSpec(p);Blur b=blur(o,p);
 if(!active(p)||(!b.rx&&!b.ry)){parallel(w.y1,w.y2,[&](int a,int z){for(int y=a;y<z;y++)for(int x=w.x1;x<w.x2;x++){float v=active(p)?gsProject(i.data,is,os,pmap,x,y):0;gsOutput(i.data,o.data,is,os,f,v,x,y);}});return;}
 // Bounded tiles, each evaluates its full Gaussian support. Tile-origin independent.
 for(int ty=w.y1;ty<w.y2;ty+=512)for(int tx=w.x1;tx<w.x2;tx+=1024){Rect t{tx,ty,std::min(tx+1024,w.x2),std::min(ty+512,w.y2)};int MW=t.w()+2*b.rx,MH=t.h()+2*b.ry;std::vector<float> m(size_t(MW)*MH),h(size_t(t.w())*MH);
  parallel(0,MH,[&](int a,int z){for(int y=a;y<z;y++)for(int x=0;x<MW;x++)m[size_t(y)*MW+x]=gsProject(i.data,is,os,pmap,t.x1-b.rx+x,t.y1-b.ry+y);});
  parallel(0,MH,[&](int a,int z){for(int y=a;y<z;y++)for(int x=0;x<t.w();x++){float v=0;for(int k=0;k<=2*b.rx;k++)v+=m[size_t(y)*MW+x+k]*b.wx[k];h[size_t(y)*t.w()+x]=v;}});
  parallel(0,t.h(),[&](int a,int z){for(int y=a;y<z;y++)for(int x=0;x<t.w();x++){float v=0;for(int k=0;k<=2*b.ry;k++)v+=h[size_t(y+k)*t.w()+x]*b.wy[k];gsOutput(i.data,o.data,is,os,f,v,t.x1+x,t.y1+y);}});
 }
}
}
