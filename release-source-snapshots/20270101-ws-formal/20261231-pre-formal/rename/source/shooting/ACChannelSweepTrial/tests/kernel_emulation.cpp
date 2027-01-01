// CPU-only execution of the exact CUDA scalar code; not a GPU driver/PTX run.
#include "channel_sweep_host.h"
#include <cstdio>
#include <cstring>
#include <limits>
#define __device__
#define __global__
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{16,16,1};
#include "channel_sweep_cuda.cu"
#undef __device__
#undef __global__
using namespace anf;
struct Buf{
 std::vector<float>storage;Image im;int pitch,w,h;
 Buf(int W,int H,int X,int Y,bool neg,Association a,double par,double sx,double sy):storage(size_t(W*4+3)*H+2),pitch(W*4+3),w(W),h(H){im.data=reinterpret_cast<char*>(storage.data()+1+(neg?size_t(H-1)*pitch:0));im.bounds=im.rod={X,Y,X+W,Y+H};im.rowBytes=ptrdiff_t(neg?-pitch:pitch)*4;im.association=a;im.par=par;im.scaleX=sx;im.scaleY=sy;}
 void fill(float v){std::fill(storage.begin(),storage.end(),v);}
 Pixel at(int x,int y){return im.raw(x+im.bounds.x1,y+im.bounds.y1);}
 void art(int kind){
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){float a=kind==1?float((x*13+y*7)%31)/30.f:(x<w/6?0:x<w/3?.35f:1.f);
   if(im.association==Association::Opaque)a=1;
   float r=((x/6+y/5)%2?5.f:-.35f),g=float(y)/h*1.8f,b=(x==w/2||y==h/2)?12.f:float(x)/w;
   if(im.association==Association::Premul){r*=a;g*=a;b*=a;}im.putRaw(x+im.bounds.x1,y+im.bounds.y1,{r,g,b,a});}
 }
};
void emulate(Buf&s,Buf&d,Rect win,ShootingSettings p){
 auto si=imgSpec(s.im),di=imgSpec(d.im);auto f=spec(p,win,si);
 for(int by=0;by<(win.h()+15)/16;by++)for(int bx=0;bx<(win.w()+15)/16;bx++)for(int ty=0;ty<16;ty++)for(int tx=0;tx<16;tx++){
  blockIdx={bx,by,0};threadIdx={tx,ty,0};auto fn=f.mode?asc_sweep:asc_route;fn(s.im.data,d.im.data,si,di,f);
 }
}
int checks=0,fail=0;double maxdiff=0,maxrel=0,oracleMax=0;
void ck(bool v,const char*s){checks++;if(!v){fail++;printf("FAIL %s\n",s);}}
void compare(Buf&a,Buf&b,const char*name){
 double local=0,rel=0;size_t err=0;
 for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){auto p=a.at(x,y),q=b.at(x,y);float v[4],w[4];memcpy(v,&p,16);memcpy(w,&q,16);
  for(int i=0;i<4;i++){double delta=std::abs(double(v[i])-w[i]),r=delta/std::max(1.,std::max(std::abs(double(v[i])),std::abs(double(w[i]))));local=std::max(local,delta);rel=std::max(rel,r);if(!std::isfinite(delta)||r>1e-6)err++;}
 }
 maxdiff=std::max(maxdiff,local);maxrel=std::max(maxrel,rel);if(err)printf("case %s err=%zu max=%g rel=%g\n",name,err,local,rel);ck(err==0,name);
}
void near4(Pixel a,Pixel b,const char*name){
 float u[4]={a.r,a.g,a.b,a.a},v[4]={b.r,b.g,b.b,b.a};double e=0;
 for(int i=0;i<4;i++)e=std::max(e,std::abs(double(u[i])-v[i]));oracleMax=std::max(oracleMax,e);ck(e<2e-5,name);
}
int main(){
 for(auto a:{Association::Premul,Association::Straight,Association::Opaque})for(auto b:{Association::Premul,Association::Straight})for(int variant=0;variant<2;variant++){
  Buf s(111,69,-17,11,true,a,1.25,.75,.5),cpu(111,69,-17,11,false,b,variant?1.5:1.25,.75,.5),gpu(111,69,-17,11,true,b,variant?1.5:1.25,.75,.5);
  s.art(variant);ShootingSettings p;p.mix=.63;
  for(int data=0;data<2;data++)for(int k=0;k<12;k++){
   p.mode=0;p.preset=0;p.routeMode=data;p.chR=k;p.chG=(k+4)%12;p.chB=(k+7)%12;p.chA=(k+3)%12;
   renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"all channels/raw/color/PAR/assoc");
  }
  for(int preset=1;preset<=3;preset++){p.preset=preset;p.routeMode=1;renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"presets override");}
  p.preset=0;p.mode=1;p.time=13.25;p.fps=23.976;p.speed=.5;p.loop=1;p.width=80;p.feather=.8;p.position=.3;p.intensity=1.5;p.edgeIntensity=.8;p.edgeWidth=5;
  for(double angle:{0.,45.,120.,-90.})for(int blend=0;blend<2;blend++){
   p.angle=angle;p.blend=blend;renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"sweep phase/angle/edge/transfer");
  }
  p.mix=0;for(int mode=0;mode<2;mode++){p.mode=mode;renderCPU(s.im,cpu.im,cpu.im.bounds,p);emulate(s,gpu,gpu.im.bounds,p);compare(cpu,gpu,"identity association");}
 }
 // Independent channel oracle with direct arithmetic, excluding unspecified PMA RGB at alpha zero.
 for(auto a:{Association::Premul,Association::Straight,Association::Opaque}){
  Buf s(1,1,-3,7,true,a,1,1,1),o(1,1,-3,7,false,Association::Premul,1,1,1);
  for(float cov:{0.f,.25f,.7f,1.f}){
   Pixel z={3,-.3f,1.5f,cov};if(a==Association::Premul){z.r*=cov;z.g*=cov;z.b*=cov;}s.im.putRaw(-3,7,z);
   double alpha=a==Association::Opaque?1:cov;
   for(int data=0;data<2;data++)for(int k=0;k<12;k++){
    double r=z.r,g=z.g,b=z.b;
    if(!data&&a==Association::Premul){if(alpha>1e-8){r/=alpha;g/=alpha;b/=alpha;}else r=g=b=0;}
    double l=.2126*r+.7152*g+.0722*b,choices[]={r,g,b,alpha,l,0,1,1-r,1-g,1-b,1-alpha,1-l};
    int cr=k,cg=(k+2)%12,cb=(k+5)%12,ca=(k+1)%12;
    ShootingSettings p;p.routeMode=data;p.chR=cr;p.chG=cg;p.chB=cb;p.chA=ca;p.mix=1;
    renderCPU(s.im,o.im,o.im.bounds,p);
    double oa=data?1:std::clamp(choices[ca],0.,1.);
    near4(o.at(0,0),{float(choices[cr]*oa),float(choices[cg]*oa),float(choices[cb]*oa),float(oa)},"independent channel oracle");
   }
  }
 }
 // Independent band profile at canonical X pixels, no edge term, exact PMA alpha.
 Buf s(100,32,0,0,false,Association::Premul,2.,.5,.5),o(100,32,0,0,true,Association::Premul,2.,.5,.5);
 for(int y=0;y<32;y++)for(int x=0;x<100;x++)s.im.putRaw(x,y,{1,-.25,.4,.5});
 ShootingSettings p;p.mode=1;p.angle=0;p.width=80;p.feather=1;p.position=.5;p.intensity=1.3;p.edgeIntensity=0;p.color={1,.3,.8};p.mix=.75;
 renderCPU(s.im,o.im,o.im.bounds,p);
 for(int x=0;x<100;x++){
  double coord=(x+.5)*4,center=200,dist=std::abs(coord-center),u=std::clamp(dist/40.,0.,1.),k=(1-u*u*(3-2*u))*1.3*.75*.5;
  near4(o.at(x,16),{float(1+k),float(-.25+k*.3),float(.4+k*.8),.5f},"independent canonical feather/profile");
 }
 Buf r(77,43,-10,3,false,Association::Premul,1.3,.5,.75),a(77,43,-10,3,false,Association::Premul,1.3,.5,.75),b(77,43,-10,3,true,Association::Premul,1.3,.5,.75);
 r.art(0);p.edgeIntensity=1;p.edgeWidth=6;p.angle=30;p.width=100;p.speed=.5;p.loop=1;p.time=4.25;p.fps=23.976;renderCPU(r.im,a.im,a.im.bounds,p);b.fill(-999);
 for(int y=0;y<b.h;y+=17)for(int x=0;x<b.w;x+=29){Rect z{b.im.bounds.x1+x,b.im.bounds.y1+y,b.im.bounds.x1+std::min(x+29,b.w),b.im.bounds.y1+std::min(y+17,b.h)};emulate(r,b,z,p);}compare(a,b,"partition equivalent");
 b.fill(-999);Rect z{-7,6,12,18};emulate(r,b,z,p);bool guard=true;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){int X=x+b.im.bounds.x1,Y=y+b.im.bounds.y1;if(X<z.x1||X>=z.x2||Y<z.y1||Y>=z.y2)guard&=b.at(x,y).r==-999;}ck(guard,"ROI guard");
 printf("CUDA SOURCE CPU EMULATION + independent math oracle %d checks / %d fail; max_abs=%g max_relative=%g oracle_max_abs=%g; no GPU/PTX execution\n",checks,fail,maxdiff,maxrel,oracleMax);return fail?1:0;
}
