// Same CUDA C++ per-pixel code under CPU-emulated thread index. Cooperative CUDA
// block optimization is deliberately not emulated; reference verifies exact CPU skip
// and scalar GPU arithmetic. No PTX, CUDA driver, or numerical GPU execution claimed.
#include "edge_tile_host.h"
#include <cstdio>
#include <cstring>
#include <limits>
#define __device__
#define __global__
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{16,16,1};
#include "edge_tile_cuda.cu"
#undef __device__
#undef __global__
using namespace anf;
struct Buf{
 std::vector<float>storage;Image im;int pitch,w,h;
 Buf(int W,int H,int X,int Y,bool neg,Association a,double par,double sx,double sy):storage(size_t(W*4+3)*H+2),pitch(W*4+3),w(W),h(H){
  im.data=reinterpret_cast<char*>(storage.data()+1+(neg?size_t(H-1)*pitch:0));im.bounds=im.rod={X,Y,X+W,Y+H};im.rowBytes=ptrdiff_t(neg?-pitch:pitch)*4;im.association=a;im.par=par;im.scaleX=sx;im.scaleY=sy;
 }
 void fill(float v){std::fill(storage.begin(),storage.end(),v);}
 Pixel at(int x,int y){return im.raw(x+im.bounds.x1,y+im.bounds.y1);}
 void art(int kind){
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
   float a=kind==0?(x<w/6?0:x<w/3?.35f:1.f):kind==1?float((x*13+y*7)%31)/30.f:1.f;
   if(im.association==Association::Opaque)a=1;
   float r=((x/6+y/5)%2)?5.f:-.35f,g=(float(y)/h)*1.8f,b=(x==w/2||y==h/2)?12.f:float(x)/w;
   if(im.association==Association::Premul){r*=a;g*=a;b*=a;}
   im.putRaw(x+im.bounds.x1,y+im.bounds.y1,{r,g,b,a});
  }
 }
};
void emulate(Buf&s,Buf&d,Rect win,FXSettings p){
 auto si=imgSpec(s.im),di=imgSpec(d.im);auto f=fxSpec(p,win);
 for(int by=0;by<(win.h()+15)/16;by++)for(int bx=0;bx<(win.w()+15)/16;bx++)for(int ty=0;ty<16;ty++)for(int tx=0;tx<16;tx++){
  blockIdx={bx,by,0};threadIdx={tx,ty,0};aet_effect(s.im.data,d.im.data,si,di,f);
 }
}
int checks=0,fail=0;double maxdiff=0,maxrel=0;
void ck(bool v,const char*s){checks++;if(!v){fail++;printf("FAIL %s\n",s);}}
void compare(Buf&a,Buf&b,const char*name){
 double local=0,rel=0;size_t err=0;
 for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){
  Pixel p=a.at(x,y),q=b.at(x,y);float v[4],w[4];memcpy(v,&p,16);memcpy(w,&q,16);
  for(int i=0;i<4;i++){double delta=std::abs(double(v[i])-w[i]),r=delta/std::max(1.,std::max(std::abs(double(v[i])),std::abs(double(w[i]))));local=std::max(local,delta);rel=std::max(rel,r);if(!std::isfinite(delta)||r>1e-6)err++;}
 }
 maxdiff=std::max(maxdiff,local);maxrel=std::max(maxrel,rel);if(err)printf("case %s error=%zu max=%g rel=%g\n",name,err,local,rel);ck(err==0,name);
}
int main(){
 for(auto a:{Association::Premul,Association::Straight,Association::Opaque})for(auto dstAssoc:{Association::Premul,Association::Straight})for(int var=0;var<2;var++){
  Buf s(137,93,-17,11,true,a,1.25,.75,.5),cpu(137,93,-17,11,false,dstAssoc,var?1.5:1.25,.75,.5),gpu(137,93,-17,11,true,dstAssoc,var?1.5:1.25,.75,.5);
  FXSettings p;p.time=13.25;p.fps=23.976;p.loop=2;p.seed=42;p.amount=12;p.size=35;p.mix=.8;
  for(int kind=0;kind<3;kind++){
   s.art(kind);p.mode=0;
   for(int edge=0;edge<2;edge++){p.frameEdge=edge;renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"roughen coverage/frame/association/PAR");}
   p.mode=1;p.scaleX=.65;p.scaleY=.37;p.offsetX=-63;p.offsetY=27;p.speedX=5;p.speedY=-2;
   for(int mirror=0;mirror<4;mirror++)for(int gap=0;gap<2;gap++){p.mirrorX=mirror&1;p.mirrorY=mirror>>1;p.gapX=gap*.1;p.gapY=gap*.04;renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"tile gap/mirror/association/PAR");}
  }
  p.mix=0;for(int m=0;m<2;m++){p.mode=m;renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"identity association conversion");}
 }
 Buf s(71,43,-10,3,false,Association::Premul,1.3,.5,.75),a(151,93,-50,-20,false,Association::Premul,1.3,.5,.75),b(151,93,-50,-20,true,Association::Premul,1.3,.5,.75);
 s.art(0);FXSettings p;p.mode=1;p.scaleX=.6;p.scaleY=.8;p.gapY=.07;p.offsetX=-11;p.mix=.7;
 renderCPU(s.im,a.im,a.im.bounds,p);emulate(s,b,b.im.bounds,p);compare(a,b,"expanded canvas");
 b.fill(-999);for(int y=0;y<b.h;y+=17)for(int x=0;x<b.w;x+=29){Rect r{b.im.bounds.x1+x,b.im.bounds.y1+y,b.im.bounds.x1+std::min(x+29,b.w),b.im.bounds.y1+std::min(y+17,b.h)};emulate(s,b,r,p);}
 compare(a,b,"expanded partition");
 b.fill(-999);Rect r{-7,6,12,18};emulate(s,b,r,p);bool guard=true;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){int X=x+b.im.bounds.x1,Y=y+b.im.bounds.y1;if(X<r.x1||X>=r.x2||Y<r.y1||Y>=r.y2)guard&=b.at(x,y).r==-999;}ck(guard,"ROI guard");
 // One-pixel repeat/mirror cannot divide by zero or read out of bounds.
 Buf one(1,1,12,-5,false,Association::Premul,1,1,1),big(30,31,-4,-8,false,Association::Premul,1,1,1),g(30,31,-4,-8,true,Association::Premul,1,1,1);
 one.im.putRaw(12,-5,{5,-.25,.2,1});p.gapX=p.gapY=0;p.mix=1;p.scaleX=.2;p.scaleY=2;renderCPU(one.im,big.im,big.im.bounds,p);emulate(one,g,g.im.bounds,p);compare(big,g,"one-pixel texture");
 printf("CUDA SOURCE CPU EMULATION %d checks / %d fail; max_abs=%g max_relative=%g; no GPU/PTX execution\n",checks,fail,maxdiff,maxrel);return fail?1:0;
}
