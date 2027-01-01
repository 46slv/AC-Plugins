// CPU-only arithmetic emulation of CUDA per-pixel code and its row scan order.
// Cooperative CUDA barriers, driver/JIT, actual GPU FP are not executed.
#include "map_host.h"
#include <cstdio>
#include <cstring>
#include <limits>
#define __device__
#define __global__
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{16,16,1};
#include "map_cuda.cu"
#undef __device__
#undef __global__
using namespace anf;
struct Buf{
 std::vector<float>storage;Image im;int pitch,w,h;
 Buf(int W,int H,int X,int Y,bool neg,Association a,double par,double sx,double sy):storage(size_t(W*4+3)*H+2),pitch(W*4+3),w(W),h(H){im.data=reinterpret_cast<char*>(storage.data()+1+(neg?size_t(H-1)*pitch:0));im.bounds=im.rod={X,Y,X+W,Y+H};im.rowBytes=ptrdiff_t(neg?-pitch:pitch)*4;im.association=a;im.par=par;im.scaleX=sx;im.scaleY=sy;}
 void fill(float v){std::fill(storage.begin(),storage.end(),v);}
 Pixel at(int x,int y){return im.raw(x+im.bounds.x1,y+im.bounds.y1);}
 void art(bool map=false,int kind=0){
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){float a=kind==1?float((x*13+y*7)%31)/30.f:(x<w/6?0:x<w/3?.35f:1.f);
   if(im.association==Association::Opaque)a=1;
   float r=map?float(x)/w:((x/6+y/5)%2?5.f:-.35f),g=map?float(y)/h:float(y)/h*1.8f,b=map?.5f:((x==w/2||y==h/2)?12.f:float(x)/w);
   if(im.association==Association::Premul){r*=a;g*=a;b*=a;}im.putRaw(x+im.bounds.x1,y+im.bounds.y1,{r,g,b,a});}
 }
};
// Exactly emulate 128-lane CUDA inclusive scan arithmetic (tree order), not actual device scheduling.
std::vector<DSum> treeSat(Buf&src){
 auto s=imgSpec(src.im);int w=src.w,h=src.h;size_t pitch=w+1;std::vector<DSum>t(pitch*(h+1));
 for(int y=0;y<h;y++){DSum carry{};
  for(int j=0;j<w;j+=128){DSum v[128]{},prev[128]{};
   for(int lane=0;lane<128;lane++)if(j+lane<w)v[lane]=toD(associated(raw(src.im.data,s,s.rodx1+j+lane,s.rody1+y),s.assoc));
   for(int step=1;step<128;step*=2){memcpy(prev,v,sizeof(v));for(int lane=0;lane<128;lane++)v[lane]=plusD(prev[lane],lane>=step?prev[lane-step]:DSum{});}
   for(int lane=0;lane<128&&j+lane<w;lane++)t[size_t(y+1)*pitch+j+lane+1]=plusD(carry,v[lane]);carry=plusD(carry,v[127]);
  }
 }
 for(int x=0;x<=w;x++){DSum a{};for(int y=1;y<=h;y++){auto i=size_t(y)*pitch+x;a=plusD(a,t[i]);t[i]=a;}}
 return t;
}
void emulate(Buf&s,Buf*map,Buf&d,Rect win,MapSettings p){
 auto si=imgSpec(s.im),di=imgSpec(d.im);ImgSpec m{};if(map)m=imgSpec(map->im);auto f=mapSpec(p,win,map!=nullptr);
 std::vector<DSum>sat;if(!identityMap(f)&&f.mode==1)sat=treeSat(s);
 for(int by=0;by<(win.h()+15)/16;by++)for(int bx=0;bx<(win.w()+15)/16;bx++)for(int ty=0;ty<16;ty++)for(int tx=0;tx<16;tx++){
  blockIdx={bx,by,0};threadIdx={tx,ty,0};auto kernel=f.mode?(f.quality?aem_blur_soft:aem_blur_box):aem_displace;
  kernel(s.im.data,map?map->im.data:nullptr,d.im.data,sat.data(),si,m,di,f);
 }
}
int checks=0,fail=0;double maxdiff=0,maxrel=0,oracleMax=0;
void ck(bool v,const char*s){checks++;if(!v){fail++;printf("FAIL %s\n",s);}}
void compare(Buf&a,Buf&b,const char*name){
 double local=0,rel=0;size_t err=0;
 for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){auto p=a.at(x,y),q=b.at(x,y);float v[4],w[4];memcpy(v,&p,16);memcpy(w,&q,16);
  for(int i=0;i<4;i++){double delta=std::abs(double(v[i])-w[i]),r=delta/std::max(1.,std::max(std::abs(double(v[i])),std::abs(double(w[i]))));local=std::max(local,delta);rel=std::max(rel,r);if(!std::isfinite(delta)||r>1e-4)err++;}
 }
 maxdiff=std::max(maxdiff,local);maxrel=std::max(maxrel,rel);if(err)printf("case %s error=%zu max=%g rel=%g\n",name,err,local,rel);ck(err==0,name);
}
// Independent brute-force fractional overlap, not summed-area lookup.
FPixel oracle(Buf&src,double px,double py,double radius,int boundary){
 auto s=imgSpec(src.im);double x=px-s.rodx1+.5,y=py-s.rody1+.5,rx=radius*s.sx/s.par+.5,ry=radius*s.sy+.5;
 double l=x-rx,r=x+rx,b=y-ry,t=y+ry,den=boundary?0.:4*rx*ry,rr=0,gg=0,bb=0,aa=0;
 for(int j=0;j<src.h;j++)for(int i=0;i<src.w;i++){
  double dx=std::max(0.,std::min(r,i+1.)-std::max(l,double(i))),dy=std::max(0.,std::min(t,j+1.)-std::max(b,double(j))),w=dx*dy;
  if(w<=0)continue;auto v=src.at(i,j);double a=s.assoc==2?1:std::clamp(double(v.a),0.,1.),f=a<=0?0:(s.assoc==1?a:1);
  rr+=w*v.r*f;gg+=w*v.g*f;bb+=w*v.b*f;aa+=w*a;if(boundary)den+=w;
 }
 return den>0?FPixel{float(rr/den),float(gg/den),float(bb/den),float(aa/den)}:FPixel{};
}
int main(){
 for(auto a:{Association::Premul,Association::Straight,Association::Opaque})for(auto ma:{Association::Premul,Association::Straight,Association::Opaque})for(int variant=0;variant<2;variant++){
  Buf s(139,87,-17,11,true,a,1.25,.75,.5),m(51,29,7,-14,true,ma,1.7,.75,.5);
  Buf cpu(139,87,-17,11,false,Association::Premul,variant?1.5:1.25,.75,.5),gpu(139,87,-17,11,true,Association::Premul,variant?1.5:1.25,.75,.5);
  s.art(false,variant);m.art(true,variant);MapSettings p;p.amountX=18;p.amountY=-7;p.mix=.8;p.pin=12;p.pinMode=1;
  for(int edge=0;edge<4;edge++)for(int align=0;align<2;align++){p.mode=0;p.sourceEdge=edge;p.align=align;p.range=align;p.mapEdge=edge&1;p.useAlpha=edge&1;p.chX=edge;p.chY=4;
   renderCPU(s.im,&m.im,cpu.im,cpu.im.bounds,p);emulate(s,&m,gpu,gpu.im.bounds,p);compare(cpu,gpu,"map displace association/PAR/edge/alignment");}
  p.mode=1;p.radius=12;p.chX=4;p.range=0;
  for(int edge=0;edge<2;edge++)for(int q=0;q<2;q++)for(int preserve=0;preserve<2;preserve++){p.sourceEdge=edge;p.quality=q;p.preserve=preserve;p.invert=q;p.useAlpha=preserve;p.align=0;p.mapEdge=0;
   renderCPU(s.im,&m.im,cpu.im,cpu.im.bounds,p);emulate(s,&m,gpu,gpu.im.bounds,p);compare(cpu,gpu,"compound integral scan order / association/PAR/profile");}
  p.mix=0;for(int mode=0;mode<2;mode++){p.mode=mode;renderCPU(s.im,nullptr,cpu.im,cpu.im.bounds,p);emulate(s,nullptr,gpu,gpu.im.bounds,p);compare(cpu,gpu,"identity no map");}
 }
 // Fractional area oracle on unusual PAR and half-res sampling, signed HDR.
 for(auto a:{Association::Premul,Association::Straight,Association::Opaque}){
  Buf s(19,13,-4,7,true,a,1.6,.65,.4);s.art(false,1);auto si=imgSpec(s.im);auto t=treeSat(s);
  for(double r:{.01,.5,1.2,3.3,28.})for(int edge=0;edge<2;edge++)for(int y=0;y<13;y+=3)for(int x=0;x<19;x+=4){
   double px=x-4+.17,py=y+7-.23;auto z=boxBlur(t.data(),si,px,py,r,edge),q=oracle(s,px,py,r,edge);
   float v[4]={z.r,z.g,z.b,z.a},w[4]={q.r,q.g,q.b,q.a};double e=0;for(int i=0;i<4;i++)e=std::max(e,std::abs(double(v[i])-w[i]));oracleMax=std::max(oracleMax,e);ck(e<3e-5,"fractional box brute oracle");
  }
 }
 Buf s(71,43,-10,3,false,Association::Premul,1.3,.5,.75),m(21,19,4,-7,true,Association::Premul,1.7,.5,.75),a(71,43,-10,3,false,Association::Premul,1.3,.5,.75),b(71,43,-10,3,true,Association::Premul,1.3,.5,.75);
 s.art();m.art(true);MapSettings p;p.mode=1;p.radius=20;p.chX=0;p.quality=1;p.mix=.7;renderCPU(s.im,&m.im,a.im,a.im.bounds,p);b.fill(-999);
 for(int y=0;y<b.h;y+=17)for(int x=0;x<b.w;x+=29){Rect r{b.im.bounds.x1+x,b.im.bounds.y1+y,b.im.bounds.x1+std::min(x+29,b.w),b.im.bounds.y1+std::min(y+17,b.h)};emulate(s,&m,b,r,p);}compare(a,b,"compound partition");
 b.fill(-999);Rect r{-7,6,12,18};emulate(s,&m,b,r,p);bool guard=true;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){int X=x+b.im.bounds.x1,Y=y+b.im.bounds.y1;if(X<r.x1||X>=r.x2||Y<r.y1||Y>=r.y2)guard&=b.at(x,y).r==-999;}ck(guard,"ROI guard");
 printf("CUDA SCALAR/SCAN CPU EMULATION + independent fractional oracle %d checks / %d fail; max_abs=%g max_relative=%g oracle_max_abs=%g; no GPU/PTX execution\n",checks,fail,maxdiff,maxrel,oracleMax);return fail?1:0;
}
