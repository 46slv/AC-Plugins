#pragma once
#include <limits>
#include <cstdio>
#include <chrono>
#include <cstdlib>
namespace anf {
struct RAxis {int i,j;float t;};
inline int roughFloor(double v){int q=static_cast<int>(v);return double(q)>v?q-1:q;}
inline RAxis roughAxis(double v){int q=roughFloor(v);return {q,q+1,float(v-q)};}
struct RFieldAxis{int i;float t;};
struct RFieldPair{float z,z1;};
struct RFieldOctave{
 int x0=0,y0=0,w=0,h=0;
 std::vector<RFieldAxis>x,y;
 std::vector<RFieldPair>v;
 const RFieldPair&at(int a,int b)const{return v[size_t(b-y0)*w+(a-x0)];}
};
class RoughPlan{
 ImgSpec s{},d{};FxSpec f{};
 int w=0,h=0,hx=0,hy=0;
 std::vector<float>plane;
 RFieldOctave oct[3];
 float az=0;
 bool noise=false;
public:
 bool build(const Image&src,ImgSpec S,ImgSpec D,FxSpec F,Rect win,const Parallel&parallel){
  s=S;d=D;f=F;w=s.rodx2-s.rodx1;h=s.rody2-s.rody1;
  if(!sameGeom(s,d)||f.mode!=0||identityFx(f)||s.assoc==2||win.w()<64||win.h()<64||int64_t(w)*h>16*1024*1024)return false;
  // Pure dispatch heuristic: sparse/opaque cels keep the old exact halo path.
  uint64_t n=0,partial=0;
  for(int y=s.rody1;y<s.rody2;y+=16)for(int x=s.rodx1;x<s.rodx2;x+=16){
    const float a=alpha(src.data,s,x,y,0);n++;partial+=a>0.f&&a<1.f;
  }
  if(n==0||partial*4<n)return false;
  constexpr double safe=double(std::numeric_limits<int>::max()/4);
  double maxRadiusX=f.amount*s.sx/s.par,maxRadiusY=f.amount*s.sy;
  if(maxRadiusX>safe||maxRadiusY>safe)return false;
  for(double v:{canX(d,win.x1),canX(d,win.x2-1),canY(d,win.y1),canY(d,win.y2-1),srcX(s,canX(d,win.x1)),srcX(s,canX(d,win.x2-1)),srcY(s,canY(d,win.y1)),srcY(s,canY(d,win.y2-1))})if(!std::isfinite(v)||std::abs(v)>safe)return false;
  hx=int(std::ceil(maxRadiusX))+2;hy=int(std::ceil(maxRadiusY))+2;
  const bool trace=win.w()>=1900&&std::getenv("AET_CPU_PROFILE");auto t=std::chrono::steady_clock::now();
  plane.resize(size_t(w)*h);std::vector<unsigned char> done(h);
  parallel(0,h,[&](int lo,int hi){for(int y=lo;y<hi;y++){
   auto*dst=plane.data()+size_t(y)*w;for(int x=0;x<w;x++)dst[x]=alpha(src.data,s,s.rodx1+x,s.rody1+y,0);done[y]=1;
  }});
  if(std::find(done.begin(),done.end(),0)!=done.end())throw std::runtime_error("incomplete rough alpha plane");
  double alphaMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();t=std::chrono::steady_clock::now();
  noise=f.irregularity>0.;if(noise){
   double phase=f.phase;int z=roughFloor(phase),z1=z+1;az=sm(float(phase-z));if(f.cycle){z=wrapF(z,4);z1=wrapF(z1,4);}
   uint64_t used=0;
   for(int k=0;k<f.detail;k++){
    auto&o=oct[k];o.x.resize(win.w());o.y.resize(win.h());
    for(int i=0;i<win.w();i++){double u=canX(d,win.x1+i)/f.size;for(int j=0;j<k;j++)u*=2.;if(!std::isfinite(u)||std::abs(u)>safe)return false;int a=roughFloor(u);o.x[i]={a,sm(float(u-a))};}
    for(int i=0;i<win.h();i++){double v=canY(d,win.y1+i)/f.size;for(int j=0;j<k;j++)v*=2.;if(!std::isfinite(v)||std::abs(v)>safe)return false;int b=roughFloor(v);o.y[i]={b,sm(float(v-b))};}
    o.x0=o.x.front().i;o.y0=o.y.front().i;o.w=o.x.back().i-o.x0+2;o.h=o.y.back().i-o.y0+2;
    if(o.w<=0||o.h<=0)return false;
    used+=uint64_t(o.w)*o.h*sizeof(RFieldPair);if(used>32ull*1024*1024)return false;
    o.v.resize(size_t(o.w)*o.h);unsigned seed=unsigned(f.seed)^unsigned(k)*0x27d4eb2du;std::vector<unsigned char> complete(o.h);
    parallel(0,o.h,[&](int lo,int hi){for(int y=lo;y<hi;y++){
      for(int x=0;x<o.w;x++)o.v[size_t(y)*o.w+x]={h3(x+o.x0,y+o.y0,z,seed),h3(x+o.x0,y+o.y0,z1,seed)};complete[y]=1;
    }});
    if(std::find(complete.begin(),complete.end(),0)!=complete.end())throw std::runtime_error("incomplete rough noise lattice");
   }
  }
  if(trace)std::fprintf(stderr,"ROUGH_STAGE alpha_ms=%.3f lattice_ms=%.3f\n",alphaMs,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
  return true;
 }
 float fieldAt(int x,int y,Rect win)const{
  if(!noise)return 1.f;
  float out=0,ws=0,weight=1;
  for(int k=0;k<f.detail;k++){const auto&o=oct[k];auto a=o.x[x-win.x1],b=o.y[y-win.y1];
   auto v00=o.at(a.i,b.i),v10=o.at(a.i+1,b.i),v01=o.at(a.i,b.i+1),v11=o.at(a.i+1,b.i+1);
   float p=lf(lf(v00.z,v10.z,a.t),lf(v01.z,v11.z,a.t),b.t);
   float q=lf(lf(v00.z1,v10.z1,a.t),lf(v01.z1,v11.z1,a.t),b.t);
   out+=lf(p,q,az)*weight;ws+=weight;weight*=.5f;
  }return out/ws;
 }
 float tap(int x,int y)const{
  if(f.frameEdge){if(x<s.rodx1||x>=s.rodx2||y<s.rody1||y>=s.rody2)return 0.f;}
  else {x=std::clamp(x,s.rodx1,s.rodx2-1);y=std::clamp(y,s.rody1,s.rody2-1);}
  return plane[size_t(y-s.rody1)*w+(x-s.rodx1)];
 }
 template<bool Interior> float bilerp(RAxis x,RAxis y)const{
  if constexpr(Interior){
   const float*a=plane.data()+size_t(y.i-s.rody1)*w+(x.i-s.rodx1);
   const float*b=a+w;
   return lf(lf(a[0],a[1],x.t),lf(b[0],b[1],x.t),y.t);
  }else return lf(lf(tap(x.i,y.i),tap(x.j,y.i),x.t),lf(tap(x.i,y.j),tap(x.j,y.j),x.t),y.t);
 }
 template<bool Interior> float eros(float a,double px,double py,double rx,double ry)const{
  RAxis xc=roughAxis(px),yc=roughAxis(py);
  auto apply=[&](RAxis x,RAxis y){if(a>0){float q=bilerp<Interior>(x,y);if(q<a)a=q;}};
  constexpr double k=.7071067811865475244;
  for(int ring=1;ring<=2&&a>0;ring++){
   double u=rx*ring*.5,v=ry*ring*.5;
   RAxis xp=roughAxis(px+u),xm=roughAxis(px-u),yp=roughAxis(py+v),ym=roughAxis(py-v);
   apply(xp,yc);apply(xm,yc);apply(xc,yp);apply(xc,ym);
   RAxis xdp=roughAxis(px+u*k),xdm=roughAxis(px-u*k),ydp=roughAxis(py+v*k),ydm=roughAxis(py-v*k);
   apply(xdp,ydp);apply(xdp,ydm);apply(xdm,ydp);apply(xdm,ydm);
  }return a;
 }
 void render(const Image&src,const Image&dst,Rect win,const Parallel&parallel)const{
  auto t=std::chrono::steady_clock::now();
  parallel(win.y1,win.y2,[&](int lo,int hi){for(int y=lo;y<hi;y++){
   const double cy=canY(d,y),py=srcY(s,cy);
   for(int x=win.x1;x<win.x2;x++){
    FPixel old=original(src.data,s,d,x,y);
    if(old.a<=0){writePM(dst.data,d,x,y,old);continue;}
    double cx=canX(d,x),px=srcX(s,cx);
    double n=fieldAt(x,y,win),r=f.amount*(1-f.irregularity+f.irregularity*(.08+.92*n)),rx=r*s.sx/s.par,ry=r*s.sy;
    bool inner=px>=s.rodx1+hx&&px<s.rodx2-hx&&py>=s.rody1+hy&&py<s.rody2-hy;
    float a=inner?eros<true>(old.a,px,py,rx,ry):eros<false>(old.a,px,py,rx,ry);
    float na=lf(old.a,a,float(f.mix)),ratio=na/old.a;writePM(dst.data,d,x,y,{old.r*ratio,old.g*ratio,old.b*ratio,na});
   }
  }});
  if(win.w()>=1900&&std::getenv("AET_CPU_PROFILE"))std::fprintf(stderr,"ROUGH_STAGE render_ms=%.3f\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
 }
};
}
