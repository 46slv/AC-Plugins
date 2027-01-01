// Independent CPU backend. Pixel storage follows the host association.
#include "mlaa_preserve.h"
#include "animecomp/cel_blur_render_pool.h"
#include <vector>
#include <cstring>
#include <limits>
namespace mlpreserve{
bool cpuRun(CPView src,CPView dst,CPWindow win,MPParams p,bool cached,bool choose=false){
 using namespace celpalette;
 if(!validView(src,true)||!validView(dst,true)||!contains(src,win)||!contains(dst,win)||!safeOverlap(src,dst)||
  p.showEdgesOnly<0||p.showEdgesOnly>1||p.protectDetails<0||p.protectDetails>1)return false;
 if(win.x1==win.x2||win.y1==win.y2)return true;
 const int w=src.x2-src.x1,h=src.y2-src.y1,ow=win.x2-win.x1,oh=win.y2-win.y1;
 if(choose&&!p.showEdgesOnly){
  // Same exact kernel, different read-cache route only. Sparse/transparent
  // cel direct reads avoid a full image plane; dense opaque samples favor it.
  size_t total=0,opaque=0;int dx=std::max(1,w/64),dy=std::max(1,h/64);
  MPTex s{src,nullptr};
  for(int y=0;y<h;y+=dy)for(int x=0;x<w;x+=dx){opaque+=opaque_cel(read_rgba_clamped(s,x,y,w,h));total++;}
  cached=opaque*10>total*7;
 }
 try{
  std::vector<MPPlane> plane;if(cached)plane.resize(size_t(w)*h);
  bool alias=src.p==dst.p;std::vector<CPFloat4> temp;
  CPView out=dst;
  if(alias){temp.resize(size_t(ow)*oh);out={reinterpret_cast<uintptr_t>(temp.data()),int64_t(ow)*16,win.x1,win.y1,win.x2,win.y2,dst.premult,1};}
  MPTex source{src,nullptr},in{src,cached?plane.data():nullptr};
  animecomp::adjacent_detail::RenderPool pool(int64_t(w)*h>=65536);
  if(cached)pool.ranges(h,true,[&](int64_t a,int64_t b){for(int y=int(a);y<int(b);++y)for(int x=0;x<w;++x)plane[size_t(y)*w+x]=mp_make_plane(source,x,y,w,h);});
  pool.ranges(oh,true,[&](int64_t a,int64_t b){for(int y=win.y1+int(a);y<win.y1+int(b);++y)for(int x=win.x1;x<win.x2;++x){
   MPColor c=mp_pixel(in,x-src.x1,y-src.y1,w,h,p);cp_write(out,x,y,cp_associate({c.x,c.y,c.z,c.w},src.premult,out.premult));
  }});
  if(alias)for(int y=0;y<oh;++y)std::memcpy(reinterpret_cast<void*>(dst.p+int64_t(win.y1+y-dst.y1)*dst.stride+int64_t(win.x1-dst.x1)*16),temp.data()+size_t(y)*ow,size_t(ow)*16);
 }catch(...){return false;}
 return true;
}
bool cpu(CPView src,CPView dst,CPWindow win,MPParams p){return cpuRun(src,dst,win,p,p.showEdgesOnly!=0,true);}
}
extern "C" int mlaa_preserve_render(const float*src,float*dst,int w,int h,int protect,int show){
 CPView a{reinterpret_cast<uintptr_t>(src),int64_t(w)*16,0,0,w,h,1,1},b{reinterpret_cast<uintptr_t>(dst),int64_t(w)*16,0,0,w,h,1,1};
 return mlpreserve::cpu(a,b,{0,0,w,h},{show,protect})?1:0;
}

extern "C" int mlaa_preserve_cached(const float*src,float*dst,int w,int h,int protect,int show){
 CPView a{reinterpret_cast<uintptr_t>(src),int64_t(w)*16,0,0,w,h,1,1},b{reinterpret_cast<uintptr_t>(dst),int64_t(w)*16,0,0,w,h,1,1};
 return mlpreserve::cpuRun(a,b,{0,0,w,h},{show,protect},true)?1:0;
}
