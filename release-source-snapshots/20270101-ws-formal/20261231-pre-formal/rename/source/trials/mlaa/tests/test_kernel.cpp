#include "mlaa_preserve_shared.h"
#include "mlaa_preserve.h"
#include <vector>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <cmath>
extern "C" void preserve_filter(const float*,float*,int,int,int,int);
struct Dim{int x,y,z;};static Dim blockIdx,threadIdx,blockDim{128,1,1};
#define __global__
#include "mlaa_preserve_cuda.cu"
#undef __global__
struct Buf{int w,h,x,y,pitch;bool rev;std::vector<CPFloat4>d;
 Buf(int W,int H,int X,int Y,bool R):w(W),h(H),x(X),y(Y),pitch(W+3),rev(R),d(size_t(W+3)*H){}
 CPFloat4& at(int x,int y){return d[size_t(rev?h-1-y:y)*pitch+x];}
 CPView view(int pm=1){return {reinterpret_cast<uintptr_t>(&at(0,0)),(rev?-1:1)*int64_t(pitch)*16,x,y,x+w,y+h,pm,1};}
 void fill(CPFloat4 c){std::fill(d.begin(),d.end(),c);}
};
int checks=0,fail=0;
void ck(bool q,const char*s){checks++;if(!q){fail++;printf("FAIL %s\n",s);}}
bool eq(CPFloat4 a,CPFloat4 b){return std::memcmp(&a,&b,16)==0;}
template<class F>void launch(int n,F fn){for(int b=0;b<(n+127)/128;b++){blockIdx={b,0,0};for(int t=0;t<128;t++){threadIdx={t,0,0};fn();}}}
void emulate(CPView src,CPView dst,CPWindow win,MPParams p){
 int w=src.x2-src.x1,h=src.y2-src.y1,ow=win.x2-win.x1,oh=win.y2-win.y1;
 std::vector<MPPlane>plane(size_t(w)*h);std::vector<CPFloat4>temp;
 bool alias=src.p==dst.p;CPView out=dst;
 if(alias){temp.resize(size_t(ow)*oh);out={reinterpret_cast<uintptr_t>(temp.data()),int64_t(ow)*16,win.x1,win.y1,win.x2,win.y2,dst.premult,1};}
 launch(w*h,[&]{mp_plane(src,plane.data());});launch(ow*oh,[&]{mp_render(src,out,win,plane.data(),p);});
 if(alias)launch(ow*oh,[&]{mp_copy(out,dst,win);});
}
void compare(Buf&src,Buf&dst,CPWindow win,const std::vector<CPFloat4>&oracle,int dp,CPFloat4 sentinel,const char*tag){
 bool ok=true;
 for(int y=0;y<dst.h;y++)for(int x=0;x<dst.pitch;x++){int X=dst.x+x,Y=dst.y+y;bool inside=x<dst.w&&X>=win.x1&&X<win.x2&&Y>=win.y1&&Y<win.y2;
  CPFloat4 q=inside?oracle[size_t(Y-src.y)*src.w+X-src.x]:sentinel;if(inside&&dp!=1)q=cp_associate(q,1,dp);
  ok&=eq(dst.at(x,y),q);
 }
 ck(ok,tag);
}
int main(){
 static_assert(sizeof(MPParams)==8&&sizeof(MPPlane)==8&&sizeof(CPView)==40);
 int w=137,h=91;Buf src(w,h,-13,7,true),dst(w,h,-13,7,false),alias(w,h,-13,7,true);
 std::vector<CPFloat4>raw(size_t(w)*h),oracle(raw.size());std::mt19937 rng(22);CPFloat4 sentinel{-999,-999,-999,-999};
 for(int test=0;test<10;test++){
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){
   bool b=test%2?x<30+y/2:y>20+x/2;CPFloat4 q=b?CPFloat4{.8f,.68f,.44f,1}:CPFloat4{.22f,.18f,.16f,1};
   if(test%3==0&&x>88&&x<92)q={.1f,.6f,.1f,1};
   if(test%3==1&&x<5)q={.1f,.1f,.1f,.5f};
   if(test%3==2&&x>130)q={2,-1,.4f,1};
   if(test>=7&&x%13==0&&y%11==0)q={float(rng()%100)/100.f,float(rng()%100)/100.f,.5f,1};
   if(x==64&&y==50)q={.95f,.95f,.8f,1};
   src.at(x,y)=alias.at(x,y)=raw[size_t(y)*w+x]=q;
  }
  for(int protect:{0,1})for(int show:{0,1}){
   preserve_filter(reinterpret_cast<float*>(raw.data()),reinterpret_cast<float*>(oracle.data()),w,h,protect,show);
   CPWindow win{-8,10,111,83},full{src.x,src.y,src.x+w,src.y+h};MPParams p{show,protect};
   dst.fill(sentinel);ck(mlpreserve::cpu(src.view(),dst.view(),win,p),"CPU partial returned");compare(src,dst,win,oracle,1,sentinel,"CPU negative stride ROI bit exact fixed Fuse");
   dst.fill(sentinel);emulate(src.view(),dst.view(),win,p);compare(src,dst,win,oracle,1,sentinel,"CUDA source emu partial negative stride exact");
   dst.fill(sentinel);emulate(src.view(),dst.view(0),full,p);compare(src,dst,full,oracle,0,sentinel,"CUDA source emu conversion exact");
   alias.fill(sentinel);for(int y=0;y<h;y++)for(int x=0;x<w;x++)alias.at(x,y)=src.at(x,y);
   emulate(alias.view(),alias.view(),full,p);compare(src,alias,full,oracle,1,sentinel,"CUDA source exact alias");
   for(int y=0;y<h;y++)for(int x=0;x<w;x++)alias.at(x,y)=src.at(x,y);
   ck(mlpreserve::cpu(alias.view(),alias.view(),full,p),"CPU alias returned");compare(src,alias,full,oracle,1,sentinel,"CPU alias exact");
  }
 }
 // Shifted overlap rejects before writes, and nonfinite/hidden/HDR input preserved.
 for(int y=0;y<h;y++)for(int x=0;x<w;x++)alias.at(x,y)=src.at(x,y);
 CPView a=alias.view(),shift=a;shift.p+=16;
 auto old=alias.d;ck(!mlpreserve::cpu(a,shift,{a.x1,a.y1,a.x2,a.y2},{0,1})&&!memcmp(old.data(),alias.d.data(),old.size()*16),"shift alias reject no write");
 src.at(5,5)={8,-2,3,0};src.at(7,7)={.1f,.2f,.3f,.25f};src.at(9,9)={std::numeric_limits<float>::quiet_NaN(),.2f,.3f,1};src.at(11,11)={3,-1,.4f,1};
 emulate(src.view(),dst.view(),{src.x,src.y,src.x+w,src.y+h},{0,0});
 ck(eq(src.at(5,5),dst.at(5,5))&&eq(src.at(7,7),dst.at(7,7))&&eq(src.at(9,9),dst.at(9,9))&&eq(src.at(11,11),dst.at(11,11)),"normal transparent, partial alpha, nonfinite, HDR bit preserve");
 printf("MLAA PRESERVE CPU / CUDA SOURCE EMULATION %d checks / %d failures\n",checks,fail);return fail?1:0;
}
