// CPU path: validates input, writes only requested window, snapshots non-corresponding aliases.
#include "cel_replace.h"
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
bool replace_cpu(CPView src,CPView a,CPView b,CPView dst,CPWindow win,CPReplace p){
 if(!validView(src,true)||!validView(dst,true)||!validView(a,false)||!validView(b,false)||!contains(src,win)||!contains(dst,win)||!std::isfinite(p.amount)||!std::isfinite(p.lineThreshold)||p.overlap<0||p.overlap>1)return false;
 if(win.x2==win.x1||win.y2==win.y1)return true;
 std::vector<CPFloat4> ss,aa,bb;
 try{
  if(!safeOverlap(src,dst))src=copyView(src,ss);
  if(!safeOverlap(a,dst))a=copyView(a,aa);
  if(!safeOverlap(b,dst))b=copyView(b,bb);
  animecomp::adjacent_detail::RenderPool pool(int64_t(win.x2-win.x1)*(win.y2-win.y1)>=65536);
  pool.ranges(win.y2-win.y1,true,[&](int64_t st,int64_t en){for(int y=win.y1+int(st);y<win.y1+int(en);++y)for(int x=win.x1;x<win.x2;++x){
    CPFloat4 v=cp_replace_pixel(cp_read(src,x,y),cp_read(a,x,y),cp_read(b,x,y),src.premult,a.premult,b.premult,dst.premult,p);
    cp_write(dst,x,y,v);
  }});
 }catch(...){return false;}
 return true;
}
}
extern "C" int cel_replace_render(const float* src,const float* a,const float* b,float* dst,int w,int h,int sp,int ap,int bp,int dp,float amount,int protect,float line,int overlap){
 auto v=[&](const float* p,int pm){return CPView{reinterpret_cast<uintptr_t>(p),int64_t(w)*16,0,0,w,h,pm,int(p!=nullptr)};};
 return celpalette::replace_cpu(v(src,sp),v(a,ap),v(b,bp),v(dst,dp),{0,0,w,h},{amount,line,protect,overlap})?1:0;
}
