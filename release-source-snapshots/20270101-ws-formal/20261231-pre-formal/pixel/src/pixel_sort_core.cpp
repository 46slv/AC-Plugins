#include "pixel_sort_core.h"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <array>
#include <vector>
#include <limits>
#include <stdexcept>
namespace acps {
float bounded(float v,float lo,float hi,float fallback){
 return std::isfinite(v)?std::clamp(v,lo,hi):fallback;
}
Params normalize(Params p){
 p.direction=std::isfinite(p.direction)?std::fmod(p.direction,360.f):0.f;
 p.low=bounded(p.low,-64,64,.25);p.high=bounded(p.high,-64,64,1);
 p.mix=bounded(p.mix,0,1,1);p.mode=std::clamp(p.mode,0,3);p.maxSegment=std::clamp(p.maxSegment,2,256);
 p.centerX=bounded(p.centerX,0,1,.5);p.centerY=bounded(p.centerY,0,1,.5);
 p.sizeX=bounded(p.sizeX,0,1,1);p.sizeY=bounded(p.sizeY,0,1,1);
 return p;
}
Geometry geometry(int w,int h,Params p,float sx,float sy,float par){
 if(w<=0||h<=0||int64_t(w)*h>std::numeric_limits<int>::max())throw std::invalid_argument("invalid dimensions");
 if(!(std::isfinite(sx)&&std::isfinite(sy)&&std::isfinite(par)&&sx>0&&sy>0&&par>0))throw std::invalid_argument("invalid scale/PAR");
 p=normalize(p);
 double theta=p.direction*3.14159265358979323846/180.;
 double dx=cos(theta)*sx/par,dy=sin(theta)*sy;
 bool vertical=std::abs(dy)>std::abs(dx);
 double a=vertical?dy:dx,b=vertical?dx:dy;
 int major=vertical?h:w,minor=vertical?w:h;
 // Fixed point shearing is anchored to the full source raster; label every pixel exactly once.
 int slope=int(std::lround(std::clamp(b/a,-1.,1.)*65536.0));
 int end=skew(major-1,slope),first=-std::max(0,end),last=minor-1-std::min(0,end);
 int limit=std::clamp(int(std::lround(p.maxSegment*(vertical?sy:sx))),1,256);
 return Geometry{w,h,int(vertical),int(a<0),slope,major,minor,first,last-first+1,limit};
}
void process(const Pixel* input,Pixel* out,const float* mask,Geometry g,Params p,int pm){
 if(!input||!out)throw std::invalid_argument("null buffer");
 p=normalize(p);
 size_t n=size_t(g.w)*size_t(g.h);
 // In-place exact alias supported; all reads use stable immutable source.
 std::vector<Pixel> alias;
 if(input==out){alias.assign(input,input+n);input=alias.data();}
 memcpy(out,input,n*sizeof(Pixel));
 if(p.mix<=0||p.low>p.high||p.sizeX<=0||p.sizeY<=0||g.limit<2)return;
 // Vertical/diagonal scans otherwise repeatedly read strided RGBA. Precompute
 // compact keys in raster order; horizontal is already cache-local.
 std::vector<float> keys;
 if(g.vertical||g.slope!=0){
   keys.resize(n);
   #pragma omp parallel for schedule(static) if(n>=65536)
   for(int i=0;i<int(n);++i){float k=0;
     keys[i]=eligible(input,mask,i,g,p,pm,k)?k:std::numeric_limits<float>::quiet_NaN();
   }
 }
 struct Entry{float score;int index,ordinal;};
 #pragma omp parallel for schedule(static) if(n>=65536)
 for(int nline=0;nline<g.numLines;++nline){
  int line=g.firstLine+nline;
  std::array<int,256> dst{}; std::array<Entry,256> e{};
  int size=0; bool needsSort=false;
  auto flush=[&](){
   if(size>1&&needsSort){
    std::sort(e.begin(),e.begin()+size,[](const Entry&a,const Entry&b){return a.score<b.score||(a.score==b.score&&a.ordinal<b.ordinal);});
    for(int j=0;j<size;++j){int di=dst[j],si=e[j].index;
     if(di!=si)out[di]=blend(input[di],input[si],p.mix*weight(di,g,p,mask),pm);
    }
   }
   size=0;needsSort=false;
  };
  int begin=0,end=0;steps(g,line,begin,end);
  for(int step=begin;step<end;++step){
   int index=position(g,line,step);float k=0;
   bool ok=index>=0&&(keys.empty()?eligible(input,mask,index,g,p,pm,k):(k=keys[index],fin(k)));
   if(!ok){if(size)flush();continue;}
   if(size&&k<e[size-1].score)needsSort=true;
   dst[size]=index;e[size]={k,index,size};++size;
   if(size==g.limit)flush();
  }
  if(size)flush();
 }
}
}
int acps_render(const acps::Pixel* in,acps::Pixel* out,const float* mask,int w,int h,const acps::Params* p,int pm,float sx,float sy,float par){
 try {
   if(!p)return 0;
   acps::process(in,out,mask,acps::geometry(w,h,*p,sx,sy,par),*p,pm);
   return 1;
 }catch(...){return 0;}
}
