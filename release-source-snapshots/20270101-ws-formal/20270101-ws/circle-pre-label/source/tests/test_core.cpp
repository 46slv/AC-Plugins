#include "particles.h"
#include <cstdio>
#include <stdexcept>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <vector>
#include <string>
#include <limits>
using namespace circle;
int n=0;
void must(bool ok,const char*s){if(!ok)throw std::runtime_error(s);++n;printf("PASS %s\n",s);}
struct Image{
 int w,h,x,y,pitch;bool reverse;std::vector<CPFloat4> a;
 Image(int W,int H,int X=0,int Y=0,bool rev=false):w(W),h(H),x(X),y(Y),pitch(W+3),reverse(rev),a(size_t(pitch)*H,{-.375f,-.375f,-.375f,-.375f}){}
 CPFloat4& at(int i,int j){return a[size_t(reverse?h-1-j:j)*pitch+i];}
 CPView view(bool p=true){return {reinterpret_cast<unsigned long long>(&at(0,0)),16LL*pitch*(reverse?-1:1),x,y,x+w,y+h,int(p),1};}
 CPWindow win(){return{x,y,x+w,y+h};}
 bool guard(){for(int j=0;j<h;j++)for(int i=w;i<pitch;i++)if(at(i,j).a!=-.375f)return false;return true;}
 bool same(Image&b){for(int j=0;j<h;j++)for(int i=0;i<w;i++)if(memcmp(&at(i,j),&b.at(i,j),16))return false;return true;}
};
std::vector<CPParticle> make(Geometry g,Params p,double t,CPMetric&m){std::vector<CPParticle>a;if(!makeParticles(g,p,t,a,m))throw std::runtime_error("make");return a;}
void visual(Image&i,bool pm){
 unsigned nz=0,frac=0,zero=0;
 for(int y=0;y<i.h;y++)for(int x=0;x<i.w;x++){
  auto v=i.at(x,y);if(!std::isfinite(v.a)||v.a<0||v.a>1||v.r!=v.g||v.r!=v.b||v.r!=(pm?v.a:(v.a>0?1:0)))throw std::runtime_error("invalid RGBA");
  nz+=v.a>0;frac+=v.a>0&&v.a<1;zero+=v.a==0;
 }
 must(nz>0&&frac>0&&zero>0,"positive, antialiased, transparent PMA/straight pixels");
}
int main(int argc,char**argv){
 try{
  Geometry g{0,0,1920,1080,1,1,1,24};
  Params p{96,100,90,30,14,60};CPMetric m{};
  if(argc==2&&std::string(argv[1])=="preview"){
   // Silent raw RGB stream; black background shows generated white particle coverage.
   g.scaleX=g.scaleY=2./3.;Image im(1280,720);
   for(int f=0;f<96;f++){
    auto a=make(g,p,f,m);if(!cpu(im.view(),im.win(),a,m))return 1;
    std::vector<unsigned char> rgb(size_t(im.w)*im.h*3);
    for(int y=0;y<im.h;y++)for(int x=0;x<im.w;x++){float a=im.at(x,im.h-1-y).a;size_t q=(size_t(y)*im.w+x)*3;
     rgb[q]=static_cast<unsigned char>(12+231*a+.5f);rgb[q+1]=static_cast<unsigned char>(17+230*a+.5f);rgb[q+2]=static_cast<unsigned char>(26+229*a+.5f);}
    fwrite(rgb.data(),1,rgb.size(),stdout);
   }return 0;
  }
  auto a=make(g,p,3.25,m),b=make(g,p,80,m),c=make(g,p,3.25,m);
  must(a.size()==96&&memcmp(a.data(),c.data(),a.size()*sizeof(CPParticle))==0&&memcmp(a.data(),b.data(),a.size()*sizeof(CPParticle)),"absolute-time seek order deterministic");
  Params life=p;life.lifetime=.75;life.gap=.2;life.fade=.16;size_t absent=0,faded=0,full=0;bool sameCenter=true,seek=true;
  for(int f=-24;f<72;++f){auto q=make(g,life,f,m),raw=make(g,p,f,m),again=make(g,life,f,m);
   seek&=!memcmp(q.data(),again.data(),q.size()*sizeof(CPParticle));
   for(size_t i=0;i<q.size();++i){const auto&z=q[i];absent+=z.opacity==0;faded+=z.opacity>0&&z.opacity<1;full+=z.opacity==1;
    sameCenter&=z.cx==raw[i].cx&&z.cy==raw[i].cy&&z.r==raw[i].r;}}
  must(absent>0&&faded>0&&full>0&&seek&&sameCenter,"independent lifetimes with clear gap, smooth fades, unchanged trajectories, seek exact");
  printf("Lifetime sample states absent=%zu faded=%zu full=%zu\n",absent,faded,full);
  auto hard=life;hard.fade=0;auto h0=make(g,hard,3.25,m);must(std::all_of(h0.begin(),h0.end(),[](const auto&z){return z.opacity==0||z.opacity==1;}),"fade zero is hard disappearance");
  auto sz=p;sz.sizeChange=true;auto z0=make(g,sz,3.25,m),z1=make(g,sz,40,m);bool radiusChanges=false,bounded=true;
  for(size_t i=0;i<a.size();++i){radiusChanges|=z0[i].r!=z1[i].r;bounded&=z0[i].r>=.75f*a[i].r-1e-5f&&z0[i].r<=1.25f*a[i].r+1e-5f;}
  must(radiusChanges&&bounded,"size change off/on and +/-25% bound");
  auto cap=p;cap.speed=500;cap.maxSpeed=63;auto ca=make(g,cap,3.25,m),cb=make(g,cap,4.25,m);double vmax=0;unsigned count=0;
  for(size_t i=0;i<ca.size();++i){double v=std::hypot(double(cb[i].cx-ca[i].cx),double(cb[i].cy-ca[i].cy))*24.;if(v<1000.){vmax=std::max(vmax,v);++count;}}
  must(count>30&&vmax<=63.05,"actual total speed cap including sway (excludes wraps)");printf("Speed cap measured max=%g count=%u\n",vmax,count);
  Params p2=p;p2.count=120;auto more=make(g,p2,3.25,m);must(!memcmp(a.data(),more.data(),a.size()*sizeof(CPParticle)),"stable particle prefix with count");
  p2=p;p2.speed=0;auto f0=make(g,p2,-9,m),f1=make(g,p2,300,m);must(!memcmp(f0.data(),f1.data(),f0.size()*sizeof(CPParticle)),"speed zero freezes field");
  p2=p;p2.dirRandom=0;p2.sizeRandom=0;p2.dir=0;
  auto right0=make(g,p2,3.25,m),right1=make(g,p2,4.25,m);
  int stable=0;for(size_t j=0;j<right0.size();++j){if(std::abs(right1[j].cx-right0[j].cx)<10){must(std::abs(right1[j].cx-right0[j].cx-100./24)<.001&&right1[j].cy==right0[j].cy,"rightward constant speed");++stable;break;}}
  must(stable>0,"nonwrapping track exists");
  p2.dir=90;auto up0=make(g,p2,3.25,m),up1=make(g,p2,4.25,m);stable=0;
  for(size_t j=0;j<up0.size();++j)if(std::abs(up1[j].cy-up0[j].cy)<10){must(std::abs(up1[j].cy-up0[j].cy-100./24)<.001&&up1[j].cx==up0[j].cx,"upward constant speed");++stable;break;}
  must(stable>0,"nonwrapping upward track exists");
  must(std::all_of(up0.begin(),up0.end(),[](auto a){return a.r==7.f;}),"diameters uniform at random 0");
  p2.sizeRandom=100;auto random=make(g,p2,3.25,m);float lo=100,hi=0;for(auto z:random){lo=std::min(lo,z.r);hi=std::max(hi,z.r);}must(lo>=.125&&hi<=14&&lo<2&&hi>12,"100 percent size randomness bounded and broad");
  p2.dirRandom=100;double step=.001;auto q0=make(g,p2,3.25,m),q1=make(g,p2,3.25+step,m),q2=make(g,p2,3.25+2*step,m);
  bool smooth=true;for(size_t j=0;j<q0.size();++j){auto A=q0[j],B=q1[j],C=q2[j];if(std::abs(B.cx-A.cx)<3&&std::abs(C.cx-B.cx)<3&&std::abs(B.cy-A.cy)<3&&std::abs(C.cy-B.cy)<3)smooth&=std::abs((C.cx-B.cx)-(B.cx-A.cx))<.001&&std::abs((C.cy-B.cy)-(B.cy-A.cy))<.001;}
  must(smooth,"random heading uses smooth subframe trajectory");
  auto base=make(g,p,12.5,m);Geometry scaled=g;scaled.scaleX=scaled.scaleY=.5;CPMetric sm{};auto half=make(scaled,p,12.5,sm);
  must(base.size()==half.size()&&half[0].cx==base[0].cx*.5f&&half[0].cy==base[0].cy*.5f&&half[0].r==base[0].r,"canonical proxy geometry invariant");
  Geometry offset{-50,-20,670,440,.75,.5,1.25,23.976};Image f(432,230,-30,-10,true),tile(432,230,-30,-10,false),straight(432,230,-30,-10);
  auto ss=make(offset,p,12.5,m);must(cpu(f.view(),f.win(),ss,m),"CPU signed stride / nonzero origin / PAR");visual(f,true);
  for(int y=f.y;y<f.y+f.h;y+=45)for(int x=f.x;x<f.x+f.w;x+=63)if(!cpu(tile.view(),{x,y,std::min(x+63,f.x+f.w),std::min(y+45,f.y+f.h)},ss,m))throw std::runtime_error("ROI");
  must(f.same(tile)&&f.guard()&&tile.guard(),"tile union exact and row padding untouched");
  must(cpu(straight.view(false),straight.win(),ss,m),"straight negotiation");visual(straight,false);bool ae=true;for(int y=0;y<f.h;y++)for(int x=0;x<f.w;x++)ae&=f.at(x,y).a==straight.at(x,y).a;must(ae,"alpha invariant to association");
  p2=p;p2.count=0;auto empty=make(offset,p2,8,m);must(empty.empty()&&cpu(tile.view(),tile.win(),empty,m),"count zero");bool z=true;for(int y=0;y<tile.h;y++)for(int x=0;x<tile.w;x++)z&=tile.at(x,y).a==0&&tile.at(x,y).r==0;must(z,"zero transparent RGBA");
  auto bad=p;bad.dirRandom=101;std::vector<CPParticle> temp;must(!makeParticles(g,bad,0,temp,m),"out of range rejected");bad=p;bad.speed=std::numeric_limits<double>::quiet_NaN();must(!makeParticles(g,bad,0,temp,m),"nonfinite rejected");must(!cpu(f.view(),{f.x-1,f.y,f.x+f.w,f.y+f.h},ss,m),"invalid ROI rejected");
  for(auto test:std::vector<Params>{p,{360,150,90,55,24,90},{1024,100,90,30,64,60}}){
   Image im(1920,1080);std::vector<double> ts;
   for(int i=0;i<16;++i){auto st=std::chrono::steady_clock::now();auto ps=make(g,test,double(i),m);if(!cpu(im.view(),im.win(),ps,m))return 1;auto en=std::chrono::steady_clock::now();if(i)ts.push_back(std::chrono::duration<double,std::milli>(en-st).count());}
   std::sort(ts.begin(),ts.end());printf("BENCH CPU FHD count=%d diameter=%g median_ms=%.3f max_ms=%.3f\n",test.count,test.size,ts[ts.size()/2],ts.back());
  }
  printf("CORE PASS %d\n",n);return 0;
 }catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
