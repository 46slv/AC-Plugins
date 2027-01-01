// CPU execution of the SAME CUDA C++ source after replacing execution qualifiers.
// This verifies arithmetic and argument layout only, not PTX dispatch or GPU numerical/driver parity.
#include "gpu_bridge.h"
#include <cstdio>
#include <cstring>
#include <limits>
#include <cmath>
#define __device__
#define __global__
struct float4{float x,y,z,w;};
inline float4 make_float4(float x,float y,float z,float w){return{x,y,z,w};}
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{16,16,1};
using std::min;using std::max;using std::isfinite;
#include "noise_cuda_candidate.cu"
#undef __device__
#undef __global__
using namespace anf;
using namespace anf::gpu;
struct Buf{
 std::vector<float> storage;Image im;int pitch,w,h;
 Buf(int W,int H,int X,int Y,bool neg,Association association,double par,double sx,double sy):storage(size_t(W*4+3)*H+2),pitch(W*4+3),w(W),h(H){
  im.data=reinterpret_cast<char*>(storage.data()+1+(neg?size_t(H-1)*pitch:0));im.bounds=im.rod={X,Y,X+W,Y+H};im.rowBytes=ptrdiff_t(neg?-pitch:pitch)*4;im.association=association;im.par=par;im.scaleX=sx;im.scaleY=sy;
 }
 void fill(float v){std::fill(storage.begin(),storage.end(),v);}
 Pixel at(int x,int y){return im.raw(x+im.bounds.x1,y+im.bounds.y1);}
 void art(){
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
   float a=x<w/5?0:x<w/2?.25f:1.f;
   float r=((x/6+y/5)%2)?5.f:-.35f,g=(float(y)/h)*1.8f,b=(x==w/2||y==h/2)?12.f:float(x)/w;
   if(im.association==Association::Premul){r*=a;g*=a;b*=a;}
   if(im.association==Association::Opaque)a=1;
   im.putRaw(x+im.bounds.x1,y+im.bounds.y1,{r,g,b,a});
  }
 }
};
void launch2(int w,int h,const std::function<void()>&fn){for(int by=0;by<(h+15)/16;by++)for(int bx=0;bx<(w+15)/16;bx++)for(int ty=0;ty<16;ty++)for(int tx=0;tx<16;tx++){blockIdx={bx,by,0};threadIdx={tx,ty,0};fn();}}
void emulate(bool warp,Buf*src,Buf&dst,Rect win,Settings p){
 auto d=fromMetadata(dst.im);DeviceImage s{};if(src)s=fromMetadata(src->im);
 auto work=makeWork(p,win,src!=nullptr);p=sanitize(p);
 if((p.mix==0)||(warp&&p.amount==0)){
  launch2(win.w(),win.h(),[&]{anf_copy(src?src->im.data:nullptr,dst.im.data,s.spec,d.spec,work);});return;
 }
 auto ns=makeNoise(p,d.spec,win,warp?2:1);std::vector<float>g(size_t(ns.gw)*ns.gh*ns.channels);
 launch2(ns.gw,ns.gh,[&]{anf_grid(g.data(),ns);});
 launch2(win.w(),win.h(),[&]{if(warp)anf_warp(src->im.data,dst.im.data,g.data(),s.spec,d.spec,ns,work);else anf_noise(src?src->im.data:nullptr,dst.im.data,g.data(),s.spec,d.spec,ns,work);});
}
int checks=0,fail=0;double maxdiff=0,maxrel=0;
void ck(bool v,const char*s){checks++;if(!v){fail++;printf("FAIL %s\n",s);}}
void compare(Buf&a,Buf&b,const char*name,bool exact=false){
 size_t err=0;double local=0,rel=0;
 for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){
  Pixel p=a.at(x,y),q=b.at(x,y);float v[4],w[4];memcpy(v,&p,16);memcpy(w,&q,16);
  for(int i=0;i<4;i++){
   double delta=std::abs(double(v[i])-w[i]),r=delta/std::max(1.,std::max(std::abs(double(v[i])),std::abs(double(w[i]))));local=std::max(local,delta);rel=std::max(rel,r);
   if(exact){if(memcmp(&v[i],&w[i],4))err++;}else if(!std::isfinite(delta)||r>1e-4)err++;
  }
 }
 maxdiff=std::max(maxdiff,local);maxrel=std::max(maxrel,rel);
 if(err)printf("case %s err=%zu max=%g rel=%g\n",name,err,local,rel);
 ck(err==0,name);
}
int main(){
 for(Association a:{Association::Premul,Association::Straight,Association::Opaque}){
 for(int variant=0;variant<2;variant++){
  Buf src(137,93,-17,11,true,a,1.25,.75,.5);
  Buf cpu(137,93,-17,11,false,Association::Premul,variant?1.5:1.25,.75,.5);
  Buf gpu(137,93,-17,11,true,Association::Premul,variant?1.5:1.25,.75,.5);
  src.art();Settings p;p.size=35;p.octaves=4;p.stretch=.65;p.angle=23;p.dx=2.2;p.dy=-4.5;p.amount=17;p.time=13.25;p.fps=23.976;p.loopSeconds=2;p.pin=8;p.mix=.8;p.seed=42;
  for(int pat=0;pat<6;pat++)for(int mode=0;mode<3;mode++)for(int output=0;output<3;output++){p.output=output;
   p.pattern=pat;p.mode=mode;p.preserve=mode==0;
   noiseRender(&src.im,cpu.im,cpu.im.bounds,p);emulate(false,&src,gpu,gpu.im.bounds,p);compare(cpu,gpu,"noise pattern/composite/association/PAR");
  }
  p.output=0;for(int edge=0;edge<4;edge++)for(int dir=0;dir<4;dir++){
   p.edge=edge;p.direction=dir;p.pattern=1;
   warpRender(src.im,cpu.im,cpu.im.bounds,p);emulate(true,&src,gpu,gpu.im.bounds,p);compare(cpu,gpu,"warp edge/direction/association/PAR");
  }
  p.mix=0;noiseRender(&src.im,cpu.im,cpu.im.bounds,p);emulate(false,&src,gpu,gpu.im.bounds,p);compare(cpu,gpu,"identity or assoc conversion");
  p.mix=1;p.amount=0;warpRender(src.im,cpu.im,cpu.im.bounds,p);emulate(true,&src,gpu,gpu.im.bounds,p);compare(cpu,gpu,"amount=0 conversion");
 }
 }
 Buf a(97,61,-10,3,false,Association::Premul,1.3,.5,.75),b(97,61,-10,3,true,Association::Premul,1.3,.5,.75);
 Settings p;p.size=31;p.octaves=3;p.seed=5;p.loopSeconds=2;p.fps=23.976;p.time=4.5;p.mix=.7;
 noiseRender(nullptr,a.im,a.im.bounds,p);emulate(false,nullptr,b,b.im.bounds,p);compare(a,b,"generator alpha and PAR");
 p.time+=p.loopSeconds*p.fps;emulate(false,nullptr,b,b.im.bounds,p);compare(a,b,"periodic endpoint");
 p.time-=p.loopSeconds*p.fps;b.fill(-888);
 for(int y=0;y<b.h;y+=17)for(int x=0;x<b.w;x+=29){Rect r{b.im.bounds.x1+x,b.im.bounds.y1+y,b.im.bounds.x1+std::min(x+29,b.w),b.im.bounds.y1+std::min(y+17,b.h)};emulate(false,nullptr,b,r,p);}
 compare(a,b,"partition exact-ish");
 b.fill(-888);Rect r{-7,6,12,18};emulate(false,nullptr,b,r,p);
 bool guard=true;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){int X=x+b.im.bounds.x1,Y=y+b.im.bounds.y1;if(X<r.x1||X>=r.x2||Y<r.y1||Y>=r.y2)guard&=b.at(x,y).r==-888;}
 ck(guard,"kernel ROI guard");
 p.mix=0;emulate(false,nullptr,b,b.im.bounds,p);bool transparent=true;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){auto z=b.at(x,y);transparent&=z.r==0&&z.g==0&&z.b==0&&z.a==0;}ck(transparent,"generator mix zero no grid");
 printf("CUDA SOURCE CPU EMULATION %d checks / %d fail; max_abs=%g max_relative=%g tolerance=1e-4 normalized; NOT GPU execution\n",checks,fail,maxdiff,maxrel);
 return fail?1:0;
}
