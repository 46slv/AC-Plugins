#include "fast_signed_shared.h"
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{128,1,1};
#define __global__
#include "fast_signed_cuda.cu"
#undef __global__
extern "C" int fg_wave_cpu(const float*,float*,int,int,int,const float*,const float*,const float*,int,int,float,float,float,int,float,float,float,float);
struct Buf{
 int w,h,x,y,pitch;bool rev;std::vector<CPFloat4> d;
 Buf(int W,int H,int X,int Y,bool R):w(W),h(H),x(X),y(Y),pitch(W+3),rev(R),d(size_t(W+3)*H){}
 CPFloat4& at(int X,int Y){return d[size_t(rev?h-1-Y:Y)*pitch+X];}
 CPView v(int pm=1){return {reinterpret_cast<uintptr_t>(&at(0,0)),int64_t(rev?-pitch:pitch)*16,x,y,x+w,y+h,pm,1};}
 void fill(CPFloat4 x){std::fill(d.begin(),d.end(),x);}
};
int checks=0,fail=0;
void ck(bool v,const char*s){++checks;if(!v){++fail;printf("FAIL %s\n",s);}}
template<class F>void launch(int n,F fn){for(int b=0;b<(n+127)/128;++b){blockIdx={b,0,0};for(int t=0;t<128;++t){threadIdx={t,0,0};fn();}}}
void emulate(CPView src,FGMask a,FGMask b,CPView dst,CPWindow rw,FGParams p){
 int w=src.x2-src.x1,h=src.y2-src.y1,n=w*h;
 std::vector<FGLabel> lab(n);std::vector<FGAccum> acc(n);std::vector<unsigned short>x(n),y(n);
 launch(n,[&]{fg_class(src,a,b,lab.data(),acc.data(),p);});
 for(int k=0;k<p.first+p.second&&p.amount>0;++k){
  launch(n,[&]{fg_seed_dist(lab.data(),x.data(),w,h,k,p);});
  for(int j=0;j<=p.cutoff/std::min(p.dx,p.dy);++j){launch(n,[&]{fg_wave(lab.data(),x.data(),y.data(),w,h,k,p);});x.swap(y);}
  launch(n,[&]{fg_add(lab.data(),x.data(),acc.data(),w,h,k,p);});
 }
 launch((rw.x2-rw.x1)*(rw.y2-rw.y1),[&]{fg_output(src,dst,rw,lab.data(),acc.data(),p);});
}
void emulateRegion(CPView src,FGMask a,FGMask b,CPView dst,CPWindow rw,FGParams p){
 int w=src.x2-src.x1,h=src.y2-src.y1,n=w*h;
 std::vector<FGLabel> lab(n);std::vector<FGAccum> acc(n);std::vector<unsigned short>x(n),y(n);
 launch(n,[&]{fg_class(src,a,b,lab.data(),acc.data(),p);});
 FGBox boxes[8];for(auto&b:boxes)b=fg_empty_box(w,h);
 for(int i=0;i<n;i++){unsigned m=fg_seed_color_mask(lab.data(),i,w,h,p);for(int k=0;k<p.first+p.second;k++)if(m&(1u<<k))fg_box_point(boxes[k],i%w,i/w);}
 // Assert footprint mask matches the original finite positive-face seeds.
 for(int k=0;k<p.first+p.second;k++){
   FGBox exact=fg_empty_box(w,h);
   for(int i=0;i<n;i++){auto dist=fg_seed(lab.data(),i,w,h,k,p);if(dist>0&&dist!=fg_inf)fg_box_point(exact,i%w,i/w);}
   ck(memcmp(&exact,&boxes[k],sizeof(FGBox))==0,"region metadata face-seed bounds exact");
 }
 for(int k=0;k<p.first+p.second&&p.amount>0;++k){
  FGBox box=fg_expand_box(boxes[k],w,h,p);if(fg_box_empty(box))continue;
  int area=(box.x2-box.x1)*(box.y2-box.y1);
  launch(area,[&]{fg_seed_region(lab.data(),x.data(),w,h,box,k,p);});
  for(int j=0;j<=p.cutoff/std::min(p.dx,p.dy);++j){launch(area,[&]{fg_wave_region(lab.data(),x.data(),y.data(),w,box,k,p);});x.swap(y);}
  launch(area,[&]{fg_add_region(lab.data(),x.data(),acc.data(),w,box,k,p);});
 }
 launch((rw.x2-rw.x1)*(rw.y2-rw.y1),[&]{fg_output(src,dst,rw,lab.data(),acc.data(),p);});
}
bool same(CPFloat4 a,CPFloat4 b){return memcmp(&a,&b,16)==0;}
int main(){
 static_assert(sizeof(CPView)==40&&sizeof(FGMask)==40&&sizeof(FGParams)==144&&sizeof(FGLabel)==8&&sizeof(FGAccum)==24&&sizeof(CPWindow)==16);
 const int w=157,h=93;Buf src(w,h,-13,7,true),dst(w,h,-13,7,false),alias(w,h,-13,7,true),maskB(w,h,-13,7,true);
 std::vector<float> maskA(size_t(w)*h),ma(size_t(w)*h),mb(size_t(w)*h);
 std::vector<CPFloat4> contiguous(size_t(w)*h),ref(size_t(w)*h);FGColor cols[7]={{.92f,.8f,.7f},{.81f,.65f,.52f},{.58f,.45f,.32f},{.41f,.32f,.25f},{.28f,.24f,.2f},{.53f,.42f,.38f},{.34f,.29f,.27f}};
 float palette[24]{};for(int i=0;i<7;++i){palette[i*3]=cols[i].r;palette[i*3+1]=cols[i].g;palette[i*3+2]=cols[i].b;}
 for(int y=0;y<h;++y)for(int x=0;x<w;++x){
  int j=y<60?std::min(4,x/31):5+(x>=80);float a=(x+y)%5?1.f:.5f;CPFloat4 p{cols[j].r*a,cols[j].g*a,cols[j].b*a,a};
  if(x>40&&x<45&&y<20)p={9,-2,5,0};if(x==90&&y>20&&y<60)p={.01f,.02f,.02f,1};
  src.at(x,y)=alias.at(x,y)=contiguous[size_t(y)*w+x]=p;
  float m0=y<60?p.a*(x%7?.8f:1.f):0,m1=y>=60?p.a:0;
  ma[size_t(y)*w+x]=m0;mb[size_t(y)*w+x]=m1;maskA[size_t(h-1-y)*w+x]=m0;maskB.at(x,y)={0,0,0,m1};
 }
 FGMask a{reinterpret_cast<uintptr_t>(maskA.data()+size_t(h-1)*w),-int64_t(w)*4,src.x,src.y,src.x+w,src.y+h,1,1};
 FGMask b{maskB.v().p,maskB.v().stride,src.x,src.y,src.x+w,src.y+h,4,1};
 FGParams p{};for(int i=0;i<7;++i)p.colors[i]=cols[i];auto order=[](FGColor a,FGColor b){if(a.r!=b.r)return a.r<b.r;if(a.g!=b.g)return a.g<b.g;return a.b<b.b;};std::sort(p.colors,p.colors+5,order);std::sort(p.colors+5,p.colors+7,order);p.first=5;p.second=2;p.tolerance=.015f;p.lineThreshold=.08f;p.amount=.8f;p.protect=1;p.extracted=1;
 p.radius=236.f;p.cutoff=236;p.dx=40;p.dy=20;p.dc=44;
 ck(fg_wave_cpu(reinterpret_cast<float*>(contiguous.data()),reinterpret_cast<float*>(ref.data()),w,h,1,ma.data(),mb.data(),palette,5,2,23.6f,.8f,.015f,1,.08f,.5f,1.f,1.f)==1,"independent compact CPU reference");
 CPWindow full{src.x,src.y,src.x+w,src.y+h},rw{-7,13,126,88};CPFloat4 sentinel{-999,-999,-999,-999};dst.fill(sentinel);
 emulate(src.v(),a,b,dst.v(),rw,p);bool ok=true,alpha=true,guard=true;
 for(int y=0;y<h;++y)for(int x=0;x<dst.pitch;++x){int X=x+dst.x,Y=y+dst.y;if(x<w&&X>=rw.x1&&X<rw.x2&&Y>=rw.y1&&Y<rw.y2){ok&=same(dst.at(x,y),ref[size_t(y)*w+x]);alpha&=src.at(x,y).a==dst.at(x,y).a;}else guard&=same(dst.at(x,y),sentinel);}
 ck(ok,"actual CUDA kernel source emulation vs reference");ck(alpha,"alpha exact");ck(guard,"ROI/padding unmodified");
 emulate(alias.v(),a,b,alias.v(),full,p);ok=true;for(int y=0;y<h;++y)for(int x=0;x<w;++x)ok&=same(alias.at(x,y),ref[size_t(y)*w+x]);ck(ok,"actual kernel source exact alias");
 dst.fill(sentinel);emulate(src.v(),a,b,dst.v(0),full,p);
 ok=true;for(int y=0;y<h;++y)for(int x=0;x<w;++x)ok&=same(dst.at(x,y),cp_associate(ref[size_t(y)*w+x],1,0));
 ck(ok,"PM to straight exact conversion after local result");
 dst.fill(sentinel);emulateRegion(src.v(),a,b,dst.v(),rw,p);ok=alpha=guard=true;
 for(int y=0;y<h;++y)for(int x=0;x<dst.pitch;++x){int X=x+dst.x,Y=y+dst.y;if(x<w&&X>=rw.x1&&X<rw.x2&&Y>=rw.y1&&Y<rw.y2){ok&=same(dst.at(x,y),ref[size_t(y)*w+x]);alpha&=src.at(x,y).a==dst.at(x,y).a;}else guard&=same(dst.at(x,y),sentinel);}
 ck(ok&&alpha&&guard,"region negative origin/ROI/cropped mask/padding exact");
 for(int y=0;y<h;++y)for(int x=0;x<w;++x)alias.at(x,y)=src.at(x,y);
 emulateRegion(alias.v(),a,b,alias.v(),full,p);ok=true;
 for(int y=0;y<h;++y)for(int x=0;x<w;++x)ok&=same(alias.at(x,y),ref[size_t(y)*w+x]);
 ck(ok,"region exact alias");
 emulateRegion(src.v(),a,b,dst.v(0),full,p);ok=true;for(int y=0;y<h;++y)for(int x=0;x<w;++x)ok&=same(dst.at(x,y),cp_associate(ref[size_t(y)*w+x],1,0));ck(ok,"region PM to straight exact");
 // Off, empty, separated colors and radius below half-step are intentionally unchanged.
 p.amount=0;emulateRegion(src.v(),a,b,dst.v(),full,p);ok=true;for(int y=0;y<h;++y)for(int x=0;x<w;++x)ok&=same(src.at(x,y),dst.at(x,y));ck(ok,"region amount zero exact");
 p.amount=0;emulate(src.v(),a,b,dst.v(),full,p);ok=true;for(int y=0;y<h;++y)for(int x=0;x<w;++x)ok&=same(dst.at(x,y),src.at(x,y));ck(ok,"amount zero exact");
 printf("WAVE CUDA SOURCE EMULATION %d checks / %d failures\n",checks,fail);return fail?1:0;
}
