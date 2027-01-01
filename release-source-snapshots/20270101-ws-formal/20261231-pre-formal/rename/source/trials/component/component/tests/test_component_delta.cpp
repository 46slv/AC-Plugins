#include "cel_component_delta.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <algorithm>
#include <vector>
#include <random>
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{16,16,1};
#define __global__
#include "cel_component_delta_cuda.cu"
#undef __global__
using namespace celpalette;
static int n=0,fail=0;
void ck(bool ok,const char* why){++n;if(!ok){++fail;printf("FAIL %s\n",why);}}
bool eq(CPFloat4 a,CPFloat4 b){return std::memcmp(&a,&b,16)==0;}
bool near(float a,double b,double tol=1e-6){return std::abs(double(a)-b)<=tol;}
struct Buf{int w,h,x,y,pitch;bool neg;std::vector<CPFloat4>d;
 Buf(int W,int H,int X,int Y,bool N=false):w(W),h(H),x(X),y(Y),pitch(W+3),neg(N),d(size_t(W+3)*H){}
 CPFloat4& at(int i,int j){return d[size_t(neg?h-1-j:j)*pitch+i];}
 CPView view(int pm=1){return {reinterpret_cast<uintptr_t>(&at(0,0)),int64_t(neg?-pitch:pitch)*16,x,y,x+w,y+h,pm,1};}
 void fill(CPFloat4 p){std::fill(d.begin(),d.end(),p);}
};
void emu(CPView s,CPView a0,CPView a1,CPView b0,CPView b1,CPView d,CPWindow r,CPDelta p){
 for(int by=0;by<(r.y2-r.y1+15)/16;++by)for(int bx=0;bx<(r.x2-r.x1+15)/16;++bx){blockIdx={bx,by,0};for(int j=0;j<16;++j)for(int i=0;i<16;++i){threadIdx={i,j,0};cp_delta(s,a0,a1,b0,b1,d,r,p);}}
}
int main(){
 CPFloat4 s{.1375f,.1375f,.1375f,.5f},a0{.8f,.8f,.8f,.125f},a1{.4f,.4f,.4f,.125f},z{0,0,0,0};
 auto get=[&](CPFloat4 b,CPFloat4 c,CPFloat4 d,CPFloat4 e,CPDelta p=CPDelta{1.f}){return cp_delta_pixel(s,b,c,d,e,1,0,0,0,0,1,p);};
 auto o=get(a0,a1,z,z);ck(near(o.r,.0875)&&o.a==.5f,"independent line+fill oracle P=.0875");
 // Naive color replacement uses entire flattened straight RGB .275.
 const double naive=.1375+.125*(.4-.275);ck(near(float(naive),.153125)&&o.r<s.r&&naive>s.r,"naive wrong direction");
 ck(eq(get(a0,a0,z,z),s),"old/new identity bit");ck(eq(get(a0,a1,z,z,{0}),s),"zero amount identity bit");
 ck(near(get(a0,a1,z,z,{.5f}).r,.1125),"half amount");
 auto grow=a1;grow.a=.2f;ck(eq(get(a0,grow,z,z),s),"coverage mismatch hold");
 auto over=a0;over.a=.45f;ck(eq(get(a0,a1,over,over),s),"sum coverage > A hold even B identity");
 auto tiny=a1;tiny.a=0;ck(eq(get(a0,tiny,z,z),s),"component disappears no rewrite");
 auto nan=a1;nan.r=std::numeric_limits<float>::quiet_NaN();ck(eq(get(a0,nan,z,z),s),"nonfinite component hold");
 auto neg=a0;neg.a=-.01f;ck(eq(get(neg,a1,z,z),s),"negative coverage hold");
 auto slight=a1;slight.a+=1e-8f;ck(near(get(a0,slight,z,z).r,.0875),"tiny numeric coverage difference");
 CPFloat4 hidden{3.f,-4.f,9.f,0.f};ck(eq(cp_delta_pixel(hidden,a0,a1,z,z,1,0,0,0,0,1,{1}),hidden),"zero alpha hidden same");
 ck(near(cp_delta_pixel(s,a0,a1,z,z,1,0,0,0,0,0,{1}).r,.175),"straight output");
 // Independently composed oracle known decomposition, randomized coverage and HDR values.
 std::mt19937 rng(72417);std::uniform_real_distribution<double> u(0,1),col(-.5,2.0);
 double maxDiff=0.;unsigned count=0;
 for(int i=0;i<1600;++i){
  double A=.01+.99*u(rng),ca=A*u(rng),cb=(A-ca)*u(rng),cc=A-ca-cb;
  double c0=col(rng),c1=col(rng),d0=col(rng),d1=col(rng),ink=col(rng);
  float pf=float(ca*c0+cb*d0+cc*ink),fa=float(ca),fb=float(cb),af=float(A);
  CPFloat4 src{pf,pf,pf,af};CPFloat4 a{float(c0),float(c0),float(c0),fa},aa{float(c1),float(c1),float(c1),fa},b{float(d0),float(d0),float(d0),fb},bb{float(d1),float(d1),float(d1),fb};
  for(int sp=0;sp<2;++sp)for(int ap=0;ap<2;++ap)for(int bp=0;bp<2;++bp)for(int dp=0;dp<2;++dp){
   auto q=cp_delta_pixel(cp_associate(src,1,sp),cp_associate(a,0,ap),cp_associate(aa,0,1-ap),cp_associate(b,0,bp),cp_associate(bb,0,1-bp),sp,ap,1-ap,bp,1-bp,dp,{1});
   double expect=(ca*c1+cb*d1+cc*ink)/(dp?1:A);maxDiff=std::max(maxDiff,std::abs(double(q.r)-expect));++count;
   if(!near(q.r,expect,4e-6)||q.a!=af||!near(q.g,expect,4e-6)||!near(q.b,expect,4e-6)){ck(false,"random known-component oracle");return 1;}
  }
 }
 ck(true,"all randomized independently assembled oracle combinations");
 printf("Known component oracle %u cases max abs %.9g\n",count,maxDiff);
 // Signed stride, negative origin, clipped branch bounds, independent channel
 // associations, ROI sentinel outside and device-source emulation.
 Buf ss(157,93,-13,7,true),a(69,42,5,13,true),aa(69,42,5,13,false),b(57,49,47,21,false),bb(57,49,47,21,true),dst(157,93,-13,7,true),gpu(157,93,-13,7,false);
 CPFloat4 sentinel{-999,-999,-999,-999};ss.fill(sentinel);a.fill(sentinel);aa.fill(sentinel);b.fill(sentinel);bb.fill(sentinel);
 for(int y=0;y<ss.h;++y)for(int x=0;x<ss.w;++x){float al=float((x+y)%6)/5.f;ss.at(x,y)={float(x)*.003f*al,1.2f*al,-.3f*al,al};}
 for(int y=0;y<a.h;++y)for(int x=0;x<a.w;++x){float al=.1f*float((x+y)%5);a.at(x,y)={.3f*al,.6f*al,-.2f*al,al};aa.at(x,y)={.8f,1.3f,-.1f,al};}
 for(int y=0;y<b.h;++y)for(int x=0;x<b.w;++x){float al=.1f*float((x+y)%5);b.at(x,y)={.3f,.6f,-.2f,al};bb.at(x,y)={.8f*al,1.3f*al,-.1f*al,al};}
 CPWindow rw{-8,11,133,95};CPDelta p{.84f};
 for(int op=0;op<2;++op){
  dst.fill(sentinel);gpu.fill(sentinel);
  ck(delta_cpu(ss.view(),a.view(),aa.view(0),b.view(0),bb.view(),dst.view(op),rw,p),"CPU real render");
  emu(ss.view(),a.view(),aa.view(0),b.view(0),bb.view(),gpu.view(op),rw,p);
  bool same=true,scope=true,alpha=true;
  for(int y=0;y<dst.h;++y)for(int x=0;x<dst.pitch;++x){same&=eq(dst.at(x,y),gpu.at(x,y));int X=x+dst.x,Y=y+dst.y;bool in=x<dst.w&&X>=rw.x1&&X<rw.x2&&Y>=rw.y1&&Y<rw.y2;if(in)alpha&=dst.at(x,y).a==ss.at(x,y).a;else scope&=eq(dst.at(x,y),sentinel);}
  ck(same,"exact CUDA scalar emulation");ck(scope,"ROI padding exact");ck(alpha,"source alpha exact");
 }
 dst.fill(sentinel);CPWindow full{ss.x,ss.y,ss.x+ss.w,ss.y+ss.h};
 ck(!delta_cpu(ss.view(),a.view(),{},b.view(0),bb.view(),dst.view(),full,p),"missing one partner rejects frame");
 ck(std::all_of(dst.d.begin(),dst.d.end(),[&](CPFloat4 q){return eq(q,sentinel);}),"reject leaves output unmodified");
 ck(delta_cpu(ss.view(),a.view(),aa.view(0),b.view(0),bb.view(),dst.view(),full,p),"alias reference");
 ck(delta_cpu(ss.view(),a.view(),aa.view(0),b.view(0),bb.view(),ss.view(),full,p),"exact alias");
 bool same=true;for(int y=0;y<ss.h;++y)for(int x=0;x<ss.w;++x)same&=eq(ss.at(x,y),dst.at(x,y));ck(same,"inplace exact");
 auto bad=ss.view();bad.stride=12;ck(!delta_cpu(bad,a.view(),aa.view(0),b.view(0),bb.view(),dst.view(),full,p),"invalid stride reject");
 printf("COMPONENT DELTA CPU + CUDA EMULATION %d checks / %d failures\n",n,fail);return fail?1:0;
}
