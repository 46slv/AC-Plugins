#pragma once
#include "gpu_abi.h"
#include "noise_core.h"
#include "map_shared.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#ifdef _WIN32
#include <intrin.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MAP_AVX2 1
#endif
namespace anf{
#if MAP_AVX2
#ifdef _WIN32
__attribute__((target("xsave"))) inline unsigned long long mapXcr0(){return _xgetbv(0);}
inline bool mapHasAVX2(){
 int r[4];__cpuid(r,0);if(r[0]<7)return false;__cpuid(r,1);
 if((r[2]&((1<<27)|(1<<28)))!=((1<<27)|(1<<28))||(mapXcr0()&6)!=6)return false;
 __cpuidex(r,7,0);return (r[1]&(1<<5))!=0;
}
#else
inline bool mapHasAVX2(){return __builtin_cpu_supports("avx2");}
#endif
#endif
inline double mapMs(std::chrono::steady_clock::time_point t){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();}

struct MapSettings{
 int mode=0,chX=0,chY=1,range=0,align=0,mapEdge=0,sourceEdge=1,useAlpha=0,invert=0,preserve=0,quality=1,pinMode=0;
 double amountX=32,amountY=32,radius=24,mix=1,pin=0;
};
inline MapSettings clean(MapSettings s){
 s.mode=!!s.mode;s.chX=std::clamp(s.chX,0,s.mode?4:5);s.chY=std::clamp(s.chY,0,5);s.range=!!s.range;s.align=!!s.align;s.mapEdge=!!s.mapEdge;
 s.sourceEdge=std::clamp(s.sourceEdge,0,s.mode?1:3);s.useAlpha=!!s.useAlpha;s.invert=!!s.invert;s.preserve=!!s.preserve;s.quality=!!s.quality;s.pinMode=std::clamp(s.pinMode,0,3);
 s.amountX=clampFinite(s.amountX,-600,600,32);s.amountY=clampFinite(s.amountY,-600,600,32);
 s.radius=clampFinite(s.radius,0,256,24);s.mix=clampFinite(s.mix,0,1,1);s.pin=clampFinite(s.pin,0,1000,0);return s;
}
inline MapSpec mapSpec(MapSettings p,Rect r,bool hasMap){p=clean(p);return{r.x1,r.y1,r.x2,r.y2,p.mode,p.chX,p.chY,p.range,p.align,p.mapEdge,p.sourceEdge,p.useAlpha,p.invert,p.preserve,p.quality,int(hasMap),p.pinMode,p.amountX,p.amountY,p.radius,p.mix,p.pin};}
inline ImgSpec imgSpec(const Image&i){return{i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,int(i.association),static_cast<long long>(i.rowBytes),i.par,i.scaleX,i.scaleY};}
inline size_t satCount(ImgSpec s){uint64_t w=uint64_t(s.rodx2-s.rodx1)+1,h=uint64_t(s.rody2-s.rody1)+1;if(w*h>512ull*1024*1024/sizeof(DSum))throw std::bad_alloc();return size_t(w*h);}
// One bounded reusable CPU scratch buffer per module, never a cached image.
// Each lease is exclusive; concurrent renders allocate independent memory.
// Reuse avoids decommitting and faulting ~66 MiB for every FHD callback.
struct SatPool{std::mutex lock;std::unique_ptr<DSum[]> cached;size_t count=0;};
inline SatPool& cpuSatPool(){static SatPool p;return p;}
inline bool retainSat(size_t n){return n>=8*1024*1024/sizeof(DSum)&&n<=96*1024*1024/sizeof(DSum);}
inline void clearCpuSatPool(){auto&p=cpuSatPool();std::lock_guard<std::mutex> g(p.lock);p.cached.reset();p.count=0;}
struct SatRecycle{size_t count=0;void operator()(DSum*q)const noexcept{
 if(!q)return;std::unique_ptr<DSum[]> own(q);if(!retainSat(count))return;
 try{auto&p=cpuSatPool();std::lock_guard<std::mutex> g(p.lock);if(!p.cached){p.cached=std::move(own);p.count=count;}}catch(...){}
}};
using SatPtr=std::unique_ptr<DSum[],SatRecycle>;
inline SatPtr leaseSat(size_t n){
 if(retainSat(n)){auto&p=cpuSatPool();std::lock_guard<std::mutex> g(p.lock);
   if(p.cached&&p.count==n){auto*q=p.cached.release();p.count=0;return SatPtr(q,SatRecycle{n});}}
 return SatPtr(new DSum[n],SatRecycle{n});
}
inline SatPtr makeSat(const Image&src,const Parallel&parallel=serial){
 auto s=imgSpec(src);int w=s.rodx2-s.rodx1,h=s.rody2-s.rody1;size_t pitch=w+1;
 const bool trace=w>=1900&&std::getenv("AEM_CPU_PROFILE");auto t0=std::chrono::steady_clock::now();
 // No zero-fill of all 66.5 MB at FHD. Every non-top cell is written by a
 // completed row job before the column pass; guard against aborted host jobs.
 auto sat=leaseSat(satCount(s));
 std::fill_n(sat.get(),pitch,DSum{});
 std::vector<unsigned char> rowDone(h),colDone(w+1);
 double memms=mapMs(t0);t0=std::chrono::steady_clock::now();
 parallel(0,h,[&](int a,int b){for(int y=a;y<b;y++){
  DSum v{};auto* row=sat.get()+size_t(y+1)*pitch;row[0]={};
  for(int x=0;x<w;x++){v=plusD(v,toD(associated(raw(src.data,s,s.rodx1+x,s.rody1+y),s.assoc)));row[x+1]=v;} rowDone[y]=1;
 }});
 if(std::find(rowDone.begin(),rowDone.end(),0)!=rowDone.end())throw std::runtime_error("incomplete SAT row pass");
 double rowms=mapMs(t0);t0=std::chrono::steady_clock::now();
 // Process contiguous column bands: vectorizable and cache-local compared with x-outer traversal.
 parallel(0,w+1,[&](int a,int b){for(int y=1;y<=h;y++){
  auto* r=sat.get()+size_t(y)*pitch;const auto*prev=r-pitch;
  for(int x=a;x<b;x++)r[x]=plusD(r[x],prev[x]);
 }for(int x=a;x<b;x++)colDone[x]=1;});
 if(std::find(colDone.begin(),colDone.end(),0)!=colDone.end())throw std::runtime_error("incomplete SAT column pass");
 if(trace)std::fprintf(stderr,"PROFILE SAT alloc_ms=%.3f rows_ms=%.3f cols_ms=%.3f\n",memms,rowms,mapMs(t0));
 return sat;
}
struct AxisCache{MapAxis axis;double can,pix;};
inline FPixel fastSource(const Image&i,ImgSpec s,double x,double y,int edge){
#ifdef ANF_SSE2
 int ix=int(std::floor(x)),iy=int(std::floor(y));
 if(ix>=s.rodx1&&iy>=s.rody1&&ix+1<s.rodx2&&iy+1<s.rody2){
  Pixel z=bilinearPM(i,ix,iy,float(x-ix),float(y-iy));return {z.r,z.g,z.b,z.a};
 }
#endif
 return sourceSample(i.data,s,x,y,edge);
}
#if MAP_AVX2
#define MAP_AVX_INLINE __attribute__((target("avx2"),always_inline)) inline
MAP_AVX_INLINE __m256d mixAVX(__m256d a,__m256d b,double t){return _mm256_add_pd(a,_mm256_mul_pd(_mm256_sub_pd(b,a),_mm256_set1_pd(t)));}
struct SatAxis {int i,j;double t;};
inline SatAxis satAxis(double x,int max){x=dc(x,0,max);int i=(int)x;return {i,i<max?i+1:i,x-i};}
// Factor the repeated clamp/floor/fraction work; evaluate the same four
// bilinear summed-area corners with identical double operation order.
MAP_AVX_INLINE __m256d satAtAVX(const DSum*t,long long pitch,SatAxis x,SatAxis y){
 auto L=[&](int X,int Y){return &t[Y*pitch+X].r;};
 __m256d a=mixAVX(_mm256_loadu_pd(L(x.i,y.i)),_mm256_loadu_pd(L(x.j,y.i)),x.t),
 b=mixAVX(_mm256_loadu_pd(L(x.i,y.j)),_mm256_loadu_pd(L(x.j,y.j)),x.t);
 return mixAVX(a,b,y.t);
}
template<bool Unit> MAP_AVX_INLINE FPixel boxAVX(const DSum*t,const ImgSpec&s,double px,double py,double r,int mode){
 int w=s.rodx2-s.rodx1,h=s.rody2-s.rody1;double x=px-s.rodx1+.5,y=py-s.rody1+.5;
 double rx,ry;if constexpr(Unit){rx=ry=r+.5;}else{rx=r*s.sx/s.par+.5;ry=r*s.sy+.5;}double l=x-rx,q=x+rx,b=y-ry,u=y+ry,den=4*rx*ry;
 if(mode==1){l=dc(l,0,w);q=dc(q,0,w);b=dc(b,0,h);u=dc(u,0,h);den=(q-l)*(u-b);}
 if(den<=1e-15)return {};
 SatAxis L=satAxis(l,w),Q=satAxis(q,w),B=satAxis(b,h),U=satAxis(u,h);long long pitch=w+1ll;
 __m256d a=satAtAVX(t,pitch,L,B),z=satAtAVX(t,pitch,Q,U),c=satAtAVX(t,pitch,L,U),v=satAtAVX(t,pitch,Q,B);
 __m256d sum=_mm256_sub_pd(_mm256_sub_pd(_mm256_add_pd(a,z),c),v);
 __m128 o=_mm256_cvtpd_ps(_mm256_mul_pd(sum,_mm256_set1_pd(1./den)));FPixel p;_mm_storeu_ps(&p.r,o);p.a=satF(p.a);return p;
}
template<bool Soft,bool Unit> MAP_AVX_INLINE void blurAVX(const char*p,char*q,const DSum*sat,const ImgSpec&s,const ImgSpec&d,const MapSpec&f,int x,int y,double px,double py,MVal v){
 double r=f.radius*v.x;if(r<=1e-7){copyAt(p,q,s,d,x,y);return;}
 FPixel out=boxAVX<Unit>(sat,s,px,py,r,f.sourceEdge);
 if constexpr(Soft){auto a=boxAVX<Unit>(sat,s,px,py,r*.33,f.sourceEdge),b=boxAVX<Unit>(sat,s,px,py,r*.67,f.sourceEdge);
 out={.25f*a.r+.5f*b.r+.25f*out.r,.25f*a.g+.5f*b.g+.25f*out.g,.25f*a.b+.5f*b.b+.25f*out.b,.25f*a.a+.5f*b.a+.25f*out.a};}
 if(f.preserve||f.mix<1){FPixel orig=original(p,s,d,x,y);if(f.preserve){if(out.a>1e-8f){float w=orig.a/out.a;out={out.r*w,out.g*w,out.b*w,orig.a};}else out=orig;}if(f.mix<1)out=lp(orig,out,(float)f.mix);}
 writePM(q,d,x,y,out);
}
// Enter AVX2 once per worker band, rather than dispatching a large-by-value
// argument list and a dynamic profile at every pixel. Preserve scalar fallback.
template<bool Soft,bool Unit> __attribute__((target("avx2"))) void blurRowsAVX(const char*p,char*q,const DSum*sat,const ImgSpec&s,const ImgSpec&m,const ImgSpec&d,const MapSpec&f,Rect win,const AxisCache*ax,const AxisCache*ay,const MVal*data,int mw,int lo,int hi){
 for(int y=lo;y<hi;y++){
   const auto&Y=ay[y-win.y1];const MVal*row0=Y.axis.valid?data+size_t(Y.axis.a-m.rody1)*mw:nullptr;const MVal*row1=Y.axis.valid?data+size_t(Y.axis.b-m.rody1)*mw:nullptr;
   for(int x=win.x1;x<win.x2;x++){const auto&X=ax[x-win.x1];MVal v{};
     if(X.axis.valid&&Y.axis.valid){int i=X.axis.a-m.rodx1,j=X.axis.b-m.rodx1;v=lmp(lmp(row0[i],row0[j],X.axis.frac),lmp(row1[i],row1[j],X.axis.frac),Y.axis.frac);}
     blurAVX<Soft,Unit>(p,q,sat,s,d,f,x,y,X.pix,Y.pix,v);
   }
 }
}
#undef MAP_AVX_INLINE
#endif
inline void renderCPU(const Image&src,const Image*map,const Image&dst,Rect win,MapSettings p,const Parallel&parallel=serial){
 auto s=imgSpec(src),d=imgSpec(dst);ImgSpec m{};if(map)m=imgSpec(*map);auto f=mapSpec(p,win,map!=nullptr);
 if(identityMap(f)){parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;y++)for(int x=win.x1;x<win.x2;x++)copyAt(src.data,dst.data,s,d,x,y);});return;}
 if(!map)throw std::invalid_argument("map not connected");
 const bool trace=f.mode==1&&src.rod.w()>=1900&&std::getenv("AEM_CPU_PROFILE");auto t0=std::chrono::steady_clock::now();
 // Cache map's normalized data (not source pixels) once per render, never across frame requests.
 int mw=m.rodx2-m.rodx1,mh=m.rody2-m.rody1;
 if(uint64_t(mw)*mh>512ull*1024*1024/sizeof(MVal))throw std::bad_alloc();
 std::vector<MVal> data(size_t(mw)*mh);
 parallel(0,mh,[&](int a,int b){for(int y=a;y<b;y++)for(int x=0;x<mw;x++)data[size_t(y)*mw+x]=mapTap(map->data,m,f,x+m.rodx1,y+m.rody1);});
 if(std::all_of(data.begin(),data.end(),[](MVal z){return z.x==0&&z.y==0;})){
  parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;y++)for(int x=win.x1;x<win.x2;x++)copyAt(src.data,dst.data,s,d,x,y);});return;
 }

 std::vector<AxisCache> ax(win.w()),ay(win.h());
 for(int x=win.x1;x<win.x2;x++){double c=canX(d,x);ax[x-win.x1]={mapAxis(c,s,m,f,true),c,srcX(s,c)};}
 for(int y=win.y1;y<win.y2;y++){double c=canY(d,y);ay[y-win.y1]={mapAxis(c,s,m,f,false),c,srcY(s,c)};}
 double mapms=mapMs(t0);t0=std::chrono::steady_clock::now();
 SatPtr sat;if(f.mode==1)sat=makeSat(src,parallel);double satms=mapMs(t0);t0=std::chrono::steady_clock::now();
#if MAP_AVX2
 bool avx=mapHasAVX2();
 if(f.mode==1&&avx){
  const bool unit=s.sx==1&&s.sy==1&&s.par==1;
  parallel(win.y1,win.y2,[&](int lo,int hi){
   if(f.quality==1){if(unit)blurRowsAVX<true,true>(src.data,dst.data,sat.get(),s,m,d,f,win,ax.data(),ay.data(),data.data(),mw,lo,hi);
    else blurRowsAVX<true,false>(src.data,dst.data,sat.get(),s,m,d,f,win,ax.data(),ay.data(),data.data(),mw,lo,hi);}
   else{if(unit)blurRowsAVX<false,true>(src.data,dst.data,sat.get(),s,m,d,f,win,ax.data(),ay.data(),data.data(),mw,lo,hi);
    else blurRowsAVX<false,false>(src.data,dst.data,sat.get(),s,m,d,f,win,ax.data(),ay.data(),data.data(),mw,lo,hi);}
  });
  if(trace)std::fprintf(stderr,"PROFILE frame quality=%d map_ms=%.3f sat_ms=%.3f render_ms=%.3f\n",f.quality,mapms,satms,mapMs(t0));
  return;
 }
#endif
 parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;y++){
  const auto&Y=ay[y-win.y1];const MVal*row0=Y.axis.valid?data.data()+size_t(Y.axis.a-m.rody1)*mw:nullptr;const MVal*row1=Y.axis.valid?data.data()+size_t(Y.axis.b-m.rody1)*mw:nullptr;
  for(int x=win.x1;x<win.x2;x++){
   const auto&X=ax[x-win.x1];MVal v{};
   if(X.axis.valid&&Y.axis.valid){int i=X.axis.a-m.rodx1,j=X.axis.b-m.rodx1;v=lmp(lmp(row0[i],row0[j],X.axis.frac),lmp(row1[i],row1[j],X.axis.frac),Y.axis.frac);}
   if(f.mode==1){
   blurValue(src.data,dst.data,sat.get(),s,d,f,x,y,X.pix,Y.pix,v);continue;}
   float pin=pinWeight(s,f,X.can,Y.can);double dx=f.amountX*v.x*pin,dy=f.amountY*v.y*pin;
   if(dx==0&&dy==0){copyAt(src.data,dst.data,s,d,x,y);continue;}
   FPixel z=fastSource(src,s,X.pix+dx*s.sx/s.par,Y.pix+dy*s.sy,f.sourceEdge);
   if(f.mix<1)z=lp(original(src.data,s,d,x,y),z,(float)f.mix);
   writePM(dst.data,d,x,y,z);
  }
 }});
 if(trace)std::fprintf(stderr,"PROFILE frame quality=%d map_ms=%.3f sat_ms=%.3f render_ms=%.3f\n",f.quality,mapms,satms,mapMs(t0));
}
}

