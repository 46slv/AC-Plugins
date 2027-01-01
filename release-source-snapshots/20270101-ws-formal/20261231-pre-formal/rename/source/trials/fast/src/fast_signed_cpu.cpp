#include "fast_signed_shared.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
// Independent deterministic wavefront emulation, full-frame inputs for now.
extern "C" int fg_wave_cpu(const float* src,float* out,int w,int h,int pm,const float* ma,const float* mb,const float* colors,int first,int second,float width,float amount,float tol,int protect,float line,float sx,float sy,float par){
 if(!src||!out||!colors||w<=0||h<=0||int64_t(w)*h>16777216||first<0||second<0||first+second>8||first+second<2||sx<=0||sy<=0||par<=0||width<0||width>128)return 0;
 const int n=w*h;FGParams p{};p.first=first;p.second=second;
 for(int j=0;j<first+second;++j)p.colors[j]={colors[j*3],colors[j*3+1],colors[j*3+2]};
 auto order=[](FGColor a,FGColor b){if(a.r!=b.r)return a.r<b.r;if(a.g!=b.g)return a.g<b.g;return a.b<b.b;};
 std::sort(p.colors,p.colors+first,order);std::sort(p.colors+first,p.colors+first+second,order);
 p.tolerance=std::clamp(tol,.00001f,.25f);p.lineThreshold=line;p.amount=cp_sat(amount);p.protect=protect;p.extracted=1;
 const float px=std::clamp(par/sx,.125f,32.f),py=std::clamp(1.f/sy,.125f,32.f);
 p.dx=2*std::max(1,int(std::round(px*10)));p.dy=2*std::max(1,int(std::round(py*10)));p.dc=std::max({p.dx,p.dy,2*int(std::round(std::hypot(px,py)*10))});
 p.radius=std::max(.5f,width*.5f)*20;p.cutoff=int(std::ceil(p.radius));
 if(width==0||p.amount==0){std::copy(src,src+size_t(n)*4,out);return 1;}
 CPView s{reinterpret_cast<uintptr_t>(src),int64_t(w)*16,0,0,w,h,pm,1},d{reinterpret_cast<uintptr_t>(out),int64_t(w)*16,0,0,w,h,pm,1};
 FGMask a{reinterpret_cast<uintptr_t>(ma),int64_t(w)*4,0,0,w,h,1,int(ma!=nullptr)},b{reinterpret_cast<uintptr_t>(mb),int64_t(w)*4,0,0,w,h,1,int(mb!=nullptr)};
 try{
  std::vector<FGLabel> labels(n);std::vector<FGAccum> acc(n);std::vector<unsigned short>x(n),y(n);
  for(int i=0;i<n;++i)labels[i]=fg_classify(cp_read(s,i%w,i/w),pm,a,b,i%w,i/w,p);
  for(int k=0;k<first+second;++k){
   if(std::none_of(labels.begin(),labels.end(),[&](FGLabel a){return a.anchor==k;}))continue;
   for(int i=0;i<n;++i)x[i]=fg_seed(labels.data(),i,w,h,k,p);
   for(int step=0;step<=p.cutoff/std::min(p.dx,p.dy);++step){
    bool changed=false;for(int i=0;i<n;++i){y[i]=fg_relax(labels.data(),x.data(),i,w,h,k,p);changed|=y[i]!=x[i];}
    x.swap(y);if(!changed)break;
   }
   for(int i=0;i<n;++i)fg_accum(acc[i],labels[i],x[i],k,p);
  }
  for(int i=0;i<n;++i)cp_write(d,i%w,i/w,fg_finish(cp_read(s,i%w,i/w),labels[i],acc[i],pm,pm,p));
 }catch(...){return 0;}
 return 1;
}
