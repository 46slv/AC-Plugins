#include "fast_signed_shared.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdint>
// CPU emulation of exact active region wavefront. Early stop only in CPU emulation; GPU uses fixed steps.
extern "C" int fg_region_cpu(const float* src,float* out,int w,int h,int pm,const float* ma,const float* mb,const float* colors,int first,int second,float width,float amount,float tol,int protect,float line,float sx,float sy,float par,unsigned long long* stats){
 if(!src||!out||!colors||w<=0||h<=0||int64_t(w)*h>16777216||first<0||second<0||first+second>8||first+second<2||sx<=0||sy<=0||par<=0||width<0||width>128)return 0;
 const int n=w*h;FGParams p{};p.first=first;p.second=second;
 for(int j=0;j<first+second;++j)p.colors[j]={colors[j*3],colors[j*3+1],colors[j*3+2]};
 auto order=[](FGColor a,FGColor b){if(a.r!=b.r)return a.r<b.r;if(a.g!=b.g)return a.g<b.g;return a.b<b.b;};
 std::sort(p.colors,p.colors+first,order);std::sort(p.colors+first,p.colors+first+second,order);
 p.tolerance=std::clamp(tol,.00001f,.25f);p.lineThreshold=line;p.amount=cp_sat(amount);p.protect=protect;p.extracted=1;
 const float px=std::clamp(par/sx,.125f,32.f),py=std::clamp(1.f/sy,.125f,32.f);
 p.dx=2*std::max(1,int(std::round(px*10)));p.dy=2*std::max(1,int(std::round(py*10)));p.dc=std::max({p.dx,p.dy,2*int(std::round(std::hypot(px,py)*10))});
 p.radius=std::max(.5f,width*.5f)*20;p.cutoff=int(std::ceil(p.radius));
 if(stats)std::fill(stats,stats+5,0);
 if(width==0||p.amount==0){std::copy(src,src+size_t(n)*4,out);return 1;}
 CPView s{reinterpret_cast<uintptr_t>(src),int64_t(w)*16,0,0,w,h,pm,1},d{reinterpret_cast<uintptr_t>(out),int64_t(w)*16,0,0,w,h,pm,1};
 FGMask a{reinterpret_cast<uintptr_t>(ma),int64_t(w)*4,0,0,w,h,1,int(ma!=nullptr)},b{reinterpret_cast<uintptr_t>(mb),int64_t(w)*4,0,0,w,h,1,int(mb!=nullptr)};
 try{
  std::vector<FGLabel> labels(n);std::vector<FGAccum> acc(n);std::vector<unsigned short>x(n),y(n);
  for(int i=0;i<n;++i)labels[i]=fg_classify(cp_read(s,i%w,i/w),pm,a,b,i%w,i/w,p);
  FGBox boxes[8];for(auto&b:boxes)b=fg_empty_box(w,h);
  for(int i=0;i<n;++i){unsigned m=fg_seed_color_mask(labels.data(),i,w,h,p);for(int k=0;k<first+second;++k)if(m&(1u<<k))fg_box_point(boxes[k],i%w,i/w);}
  unsigned long long work=0,visited=0,active=0;
  for(int k=0;k<first+second;++k){
   FGBox box=fg_expand_box(boxes[k],w,h,p);if(fg_box_empty(box))continue;
   int bw=box.x2-box.x1,bh=box.y2-box.y1,area=bw*bh;
   work+=area;active++;
   for(int i=0;i<area;++i){int j=(box.y1+i/bw)*w+box.x1+i%bw;x[i]=fg_seed(labels.data(),j,w,h,k,p);}
   for(int step=0;step<=p.cutoff/std::min(p.dx,p.dy);++step){
    bool changed=false;for(int i=0;i<area;++i){y[i]=fg_region_relax(labels.data(),x.data(),i,w,box,k,p);changed|=y[i]!=x[i];}
    visited+=area;x.swap(y);if(!changed)break;
   }
   for(int i=0;i<area;++i){int j=(box.y1+i/bw)*w+box.x1+i%bw;fg_accum(acc[j],labels[j],x[i],k,p);}
  }
  if(stats){stats[0]=work;stats[1]=static_cast<unsigned long long>(n)*(first+second);stats[2]=active;stats[3]=visited;stats[4]=1+p.cutoff/std::min(p.dx,p.dy);}
  for(int i=0;i<n;++i)cp_write(d,i%w,i/w,fg_finish(cp_read(s,i%w,i/w),labels[i],acc[i],pm,pm,p));
 }catch(...){return 0;}
 return 1;
}
