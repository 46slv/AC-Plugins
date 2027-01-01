// CPU path: validates input, writes only requested window, snapshots non-corresponding aliases.
#include "cel_component_delta.h"
#include "animecomp/cel_blur_render_pool.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>
#include <cmath>
namespace celpalette{
struct Range{uint64_t lo,hi;};
static bool range(CPView v,Range& r){
 if(!v.present){r={0,0};return true;}
 int64_t w=int64_t(v.x2)-v.x1,h=int64_t(v.y2)-v.y1;
 if(!v.p||w<=0||h<=0||w>16384||h>16384||w*h>16777216||v.stride==std::numeric_limits<int64_t>::min()||std::llabs(v.stride)<16*w||std::llabs(v.stride)>2147483647LL||v.stride%4||v.p%4)return false;
 uint64_t off=uint64_t(std::llabs(v.stride))*uint64_t(h-1),row=uint64_t(w)*16;
 if(v.stride<0){if(v.p<off||v.p>UINT64_MAX-row)return false;r={v.p-off,v.p+row};}
 else{if(v.p>UINT64_MAX-off||v.p+off>UINT64_MAX-row)return false;r={v.p,v.p+off+row};}
 return true;
}
bool validView(const CPView& v,bool required){if(!v.present)return !required;Range r;return range(v,r);}
bool contains(const CPView&v,CPWindow w){return v.present&&w.x1>=v.x1&&w.y1>=v.y1&&w.x2<=v.x2&&w.y2<=v.y2&&w.x2>=w.x1&&w.y2>=w.y1;}
bool safeOverlap(CPView in,CPView out){
 if(!in.present)return true;
 Range a,b;if(!range(in,a)||!range(out,b))return false;
 if(a.hi<=b.lo||b.hi<=a.lo)return true;
 return in.p==out.p&&in.stride==out.stride&&in.x1==out.x1&&in.y1==out.y1&&in.x2==out.x2&&in.y2==out.y2;
}
static CPView copyView(CPView v,std::vector<CPFloat4>&storage){
 if(!v.present)return v;int w=v.x2-v.x1,h=v.y2-v.y1;storage.resize(size_t(w)*h);
 for(int y=v.y1;y<v.y2;++y)std::memcpy(storage.data()+size_t(y-v.y1)*w,reinterpret_cast<const void*>(v.p+(int64_t(y-v.y1)*v.stride)),size_t(w)*16);
 v.p=reinterpret_cast<uintptr_t>(storage.data());v.stride=int64_t(w)*16;return v;
}

bool delta_cpu(CPView src,CPView a0,CPView a1,CPView b0,CPView b1,CPView dst,CPWindow win,CPDelta p){
 if(!validView(src,true)||!validView(dst,true)||!contains(src,win)||!contains(dst,win)||!std::isfinite(p.amount)||a0.present!=a1.present||b0.present!=b1.present)return false;
 for(auto v:{a0,a1,b0,b1})if(!validView(v,false))return false;
 if(win.x2==win.x1||win.y2==win.y1)return true;
 std::vector<CPFloat4> ss,as0,as1,bs0,bs1;
 try{
  if(!safeOverlap(src,dst))src=copyView(src,ss);
  if(!safeOverlap(a0,dst))a0=copyView(a0,as0);
  if(!safeOverlap(a1,dst))a1=copyView(a1,as1);
  if(!safeOverlap(b0,dst))b0=copyView(b0,bs0);
  if(!safeOverlap(b1,dst))b1=copyView(b1,bs1);
  animecomp::adjacent_detail::RenderPool pool(int64_t(win.x2-win.x1)*(win.y2-win.y1)>=65536);
  pool.ranges(win.y2-win.y1,true,[&](int64_t st,int64_t en){
   for(int y=win.y1+int(st);y<win.y1+int(en);++y)for(int x=win.x1;x<win.x2;++x){
    CPFloat4 v=cp_delta_pixel(cp_read(src,x,y),cp_read(a0,x,y),cp_read(a1,x,y),cp_read(b0,x,y),cp_read(b1,x,y),src.premult,a0.premult,a1.premult,b0.premult,b1.premult,dst.premult,p);
    cp_write(dst,x,y,v);
   }
  });
 }catch(...){return false;}
 return true;
}
}
extern "C" int cel_delta_render(const float* src,const float* a0,const float* a1,const float* b0,const float* b1,float* dst,int w,int h,int sp,int a0p,int a1p,int b0p,int b1p,int dp,float amount){
 auto v=[&](const float* p,int pm){return CPView{reinterpret_cast<uintptr_t>(p),int64_t(w)*16,0,0,w,h,pm,int(p!=nullptr)};};
 return celpalette::delta_cpu(v(src,sp),v(a0,a0p),v(a1,a1p),v(b0,b0p),v(b1,b1p),v(dst,dp),{0,0,w,h},{amount})?1:0;
}
