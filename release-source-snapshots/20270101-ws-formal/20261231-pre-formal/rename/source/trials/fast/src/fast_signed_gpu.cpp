// Native CUDA wavefront, host device context only; no CPU image staging.
// SPDX-License-Identifier: Apache-2.0
#include "fast_signed_gpu.h"
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include "fast_signed_ptx.h"
namespace celpalette{
namespace{
using DP=unsigned long long;using H=void*;
template<class... A>using P=int(__stdcall*)(A...);
struct Driver{
 HMODULE lib=nullptr;bool ok=false;
 P<H*> ctx=nullptr;P<int*> dev=nullptr;P<H,unsigned long long*> ctxid=nullptr;P<int*,int,int> attr=nullptr;
 P<void*,int,DP> ptrAttrib=nullptr;P<DP*,size_t*,DP> range=nullptr;
 P<H*,const void*,unsigned,int*,void**> moduleLoad=nullptr;P<H*,H,const char*> getFn=nullptr;P<H> moduleUnload=nullptr;
 P<void*,DP,size_t,H> copyDtoHAsync=nullptr;P<void**,size_t> pinnedAlloc=nullptr;P<void*> pinnedFree=nullptr;
 P<H,H*> streamCtx=nullptr;P<H> sync=nullptr;P<DP*,size_t> alloc=nullptr;P<DP> free=nullptr;
 P<H,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,H,void**,void**> launch=nullptr;
 template<class T>bool sym(T& f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return f!=nullptr;}
 Driver(){lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return;
  ok=sym(ctx,"cuCtxGetCurrent")&&sym(dev,"cuCtxGetDevice")&&sym(ctxid,"cuCtxGetId")&&sym(attr,"cuDeviceGetAttribute")&&sym(ptrAttrib,"cuPointerGetAttribute")&&sym(range,"cuMemGetAddressRange_v2")&&sym(moduleLoad,"cuModuleLoadDataEx")&&sym(getFn,"cuModuleGetFunction")&&sym(moduleUnload,"cuModuleUnload")&&sym(streamCtx,"cuStreamGetCtx")&&sym(sync,"cuStreamSynchronize")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(launch,"cuLaunchKernel");
  // Optional optimized backend. If unavailable, retain verified full-frame path.
  if(ok){sym(copyDtoHAsync,"cuMemcpyDtoHAsync_v2");sym(pinnedAlloc,"cuMemAllocHost_v2");sym(pinnedFree,"cuMemFreeHost");}
 }
};
Driver& driver(){static auto*d=new Driver;return *d;}
struct Module{H mod=nullptr;std::array<H,10> fn{};};
struct Cache{std::mutex m;std::map<unsigned long long,Module> data;};
Cache& cache(){static auto*c=new Cache;return*c;}
Module loadModule(Driver&d,const void* data){
 Module m;if(d.moduleLoad(&m.mod,data,0,nullptr,nullptr)||!m.mod)return {};
 const char* names[]={"fg_class","fg_seed_dist","fg_wave","fg_add","fg_output","fg_box_init","fg_box_seed","fg_seed_region","fg_wave_region","fg_add_region"};
 for(int j=0;j<10;++j)if(d.getFn(&m.fn[j],m.mod,names[j])||!m.fn[j]){d.moduleUnload(m.mod);return {};}
 return m;
}
Module moduleFor(Driver&d,unsigned long long id,int dev){
 int major=0,minor=0;if(d.attr(&major,75,dev)||d.attr(&minor,76,dev)||major!=8||(minor!=6&&minor!=9))return {};
 auto&c=cache();std::lock_guard<std::mutex> lock(c.m);auto it=c.data.find(id);if(it!=c.data.end())return it->second;
 if(c.data.size()>=16)return {};
 const bool trace=std::getenv("AC_CELFAST_GPU_TRACE")!=nullptr;auto start=std::chrono::steady_clock::now();
 Module m=loadModule(d,minor==6?static_cast<const void*>(fg_cubin_86):static_cast<const void*>(fg_cubin_89));bool aot=m.mod!=nullptr;
 if(!m.mod)m=loadModule(d,minor==6?static_cast<const void*>(fg_ptx_86):static_cast<const void*>(fg_ptx_89));
 if(trace)std::fprintf(stderr,"Fast Boundary module sm8%d %s load_ms=%.3f success=%d\n",minor,aot?"AOT cubin":"PTX fallback",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),m.mod?1:0);
 if(m.mod)c.data.emplace(id,m);return m; // don't permanently cache transient failure
}
bool deviceBounds(Driver&d,DP ptr,int64_t stride,int64_t w,int64_t h,int ch,H ctx){
 if(!ptr||ptr%4||w<=0||h<=0||w>16384||h>16384||w*h>16777216||stride==std::numeric_limits<int64_t>::min()||std::llabs(stride)<4LL*ch*w||std::llabs(stride)>2147483647LL||stride%4||(ch!=1&&ch!=4))return false;
 uint64_t off=uint64_t(std::llabs(stride))*uint64_t(h-1),row=uint64_t(w)*ch*4,lo,hi;
 if(stride<0){if(ptr<off||ptr>UINT64_MAX-row)return false;lo=ptr-off;hi=ptr+row;}
 else{if(ptr>UINT64_MAX-off||ptr+off>UINT64_MAX-row)return false;lo=ptr;hi=ptr+off+row;}
 int type=0;H owner=nullptr;if(d.ptrAttrib(&owner,1,ptr)||owner!=ctx||d.ptrAttrib(&type,2,ptr)||type!=2)return false;
 DP base=0;size_t size=0;if(d.range(&base,&size,ptr)||!size||base>lo||hi<lo||hi-base>size)return false;
 return true;
}
bool device(Driver&d,CPView v,H ctx){return v.present&&validView(v,true)&&deviceBounds(d,v.p,v.stride,int64_t(v.x2)-v.x1,int64_t(v.y2)-v.y1,4,ctx);}
bool device(Driver&d,FGMask v,H ctx){return !v.present||deviceBounds(d,v.p,v.stride,int64_t(v.x2)-v.x1,int64_t(v.y2)-v.y1,v.ch,ctx);}
struct PinnedBox{Driver&d;void* p=nullptr;explicit PinnedBox(Driver&x):d(x){}~PinnedBox(){if(p)d.pinnedFree(p);}};
struct Scratch{
 Driver&d;H stream;std::array<DP,5> ptr{};bool synced=false;
 Scratch(Driver&x,H s):d(x),stream(s){}
 bool alloc(size_t n){return !d.alloc(&ptr[0],n*sizeof(FGLabel))&&!d.alloc(&ptr[1],n*sizeof(FGAccum))&&!d.alloc(&ptr[2],n*sizeof(unsigned short))&&!d.alloc(&ptr[3],n*sizeof(unsigned short));}
 ~Scratch(){if(!synced)d.sync(stream);for(auto x:ptr)if(x)d.free(x);}
};
}
bool fast_gpu_available(){return driver().ok;}
bool fast_gpu(CPView src,FGMask a,FGMask b,CPView dst,CPWindow rw,FGParams p,void* stream){
 if(!validView(src,true)||!validView(dst,true)||!contains(src,rw)||!contains(dst,rw)||!safeOverlap(src,dst)||p.first<0||p.second<0||p.first+p.second>8||p.dx<1||p.dy<1||p.dc<1||p.cutoff<1||p.cutoff>=fg_inf||!std::isfinite(p.radius)||p.radius<=0||!std::isfinite(p.amount)||!std::isfinite(p.tolerance)||!std::isfinite(p.lineThreshold))return false;
 for(int i=0;i<p.first+p.second;++i)if(!std::isfinite(p.colors[i].r)||!std::isfinite(p.colors[i].g)||!std::isfinite(p.colors[i].b))return false;
 if(rw.x1==rw.x2||rw.y1==rw.y2)return true;
 int w=src.x2-src.x1,h=src.y2-src.y1;size_t n=size_t(w)*h;
 if(n>4194304)return false; // independent first trial: FHD/2304x1296 bounded, 4K not yet accepted
 auto&d=driver();if(!d.ok)return false;H ctx=nullptr;int dev=0;unsigned long long id=0;
 if(d.ctx(&ctx)||!ctx||d.ctxid(ctx,&id)||!id||d.dev(&dev))return false;
 if(stream){H st=nullptr;if(d.streamCtx(stream,&st)||st!=ctx)return false;}
 if(!device(d,src,ctx)||!device(d,dst,ctx)||!device(d,a,ctx)||!device(d,b,ctx))return false;
 auto mod=moduleFor(d,id,dev);if(!mod.mod)return false;
 const bool trace=std::getenv("AC_CELFAST_GPU_TRACE")!=nullptr;auto start=std::chrono::steady_clock::now();
 // Declare pinned memory before Scratch, so error-path scratch synchronization
 // completes before host memory is released.
 PinnedBox hostBox(d);
 Scratch scratch(d,stream);if(!scratch.alloc(n))return false;
 const int steps=1+p.cutoff/std::min(p.dx,p.dy);
 // Narrow kernels already need very few launches; defer the metadata sync.
 bool region=p.amount>0&&p.first+p.second>=2&&steps>=12&&n>=65536&&p.dc>=p.dx&&p.dc>=p.dy&&d.copyDtoHAsync&&d.pinnedAlloc&&d.pinnedFree;
 if(region&&(d.pinnedAlloc(&hostBox.p,8*sizeof(FGBox))||!hostBox.p))region=false;
 if(region&&d.alloc(&scratch.ptr[4],8*sizeof(FGBox)))region=false;
 auto allocated=std::chrono::steady_clock::now();
 DP lab=scratch.ptr[0],acc=scratch.ptr[1],x=scratch.ptr[2],y=scratch.ptr[3];unsigned block=128,grid=unsigned((n+block-1)/block);
 auto launch=[&](int k,unsigned gx,void** args){return d.launch(mod.fn[k],gx,1,1,block,1,1,0,stream,args,nullptr)==0;};
 void* cls[]={&src,&a,&b,&lab,&acc,&p};if(!launch(0,grid,cls))return false;
 size_t work=0;int activeColors=0;
 if(region){DP box=scratch.ptr[4];void* init[]={&box,&w,&h};if(!launch(5,1,init))return false;
  void* mark[]={&lab,&box,&w,&h,&p};if(!launch(6,grid,mark))return false;
  if(d.copyDtoHAsync(hostBox.p,box,8*sizeof(FGBox),stream)||d.sync(stream))return false;
 }
 auto metadataDone=std::chrono::steady_clock::now();
 if(p.amount>0){
  for(int k=0;k<p.first+p.second;++k){
   if(region){
    FGBox box=static_cast<const FGBox*>(hostBox.p)[k];
    if(fg_box_empty(box)){if(box.x1!=w||box.y1!=h||box.x2!=0||box.y2!=0)return false;continue;}
    if(box.x1<0||box.y1<0||box.x2>w||box.y2>h)return false;
    box=fg_expand_box(box,w,h,p);
    size_t area=size_t(box.x2-box.x1)*(box.y2-box.y1);work+=area;activeColors++;
    unsigned rg=unsigned((area+block-1)/block);
    void* seeds[]={&lab,&x,&w,&h,&box,&k,&p};if(!launch(7,rg,seeds))return false;
    for(int j=0;j<steps;++j){void* wave[]={&lab,&x,&y,&w,&box,&k,&p};if(!launch(8,rg,wave))return false;std::swap(x,y);}
    void* add[]={&lab,&x,&acc,&w,&box,&k,&p};if(!launch(9,rg,add))return false;
   }else{
    work+=n;activeColors++;
    void* seeds[]={&lab,&x,&w,&h,&k,&p};if(!launch(1,grid,seeds))return false;
    for(int j=0;j<steps;++j){void* wave[]={&lab,&x,&y,&w,&h,&k,&p};if(!launch(2,grid,wave))return false;std::swap(x,y);}
    void* add[]={&lab,&x,&acc,&w,&h,&k,&p};if(!launch(3,grid,add))return false;
   }
  }
 }
 unsigned outGrid=unsigned((size_t(rw.x2-rw.x1)*(rw.y2-rw.y1)+block-1)/block);
 void* out[]={&src,&dst,&rw,&lab,&acc,&p};if(!launch(4,outGrid,out))return false;
 // Initial native candidate: synchronize only the supplied host stream before
 // freeing its own temporary allocations; no private stream/context.
 auto submitted=std::chrono::steady_clock::now();if(d.sync(stream))return false;scratch.synced=true;
 if(trace)std::fprintf(stderr,"Fast Boundary region=%d active_colors=%d wave_area=%llu full_area=%llu steps=%d metadata_ms=%.3f\n",region?1:0,activeColors,(unsigned long long)work,(unsigned long long)(n*(p.first+p.second)),steps,std::chrono::duration<double,std::milli>(metadataDone-allocated).count());
 if(trace)std::fprintf(stderr,"Fast Boundary n=%llu scratch_B=%llu alloc_ms=%.3f submit_ms=%.3f wait_ms=%.3f\n",static_cast<unsigned long long>(n),static_cast<unsigned long long>(n*(sizeof(FGLabel)+sizeof(FGAccum)+2*sizeof(unsigned short))),std::chrono::duration<double,std::milli>(allocated-start).count(),std::chrono::duration<double,std::milli>(submitted-allocated).count(),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-submitted).count());return true;
}
static_assert(sizeof(CPView)==40&&sizeof(FGMask)==40&&sizeof(FGParams)==144&&sizeof(FGLabel)==8&&sizeof(FGAccum)==24&&sizeof(CPWindow)==16&&sizeof(FGBox)==16,"Win64 CUDA ABI");
}
#else
namespace celpalette{
bool fast_gpu_available(){return false;}
bool fast_gpu(CPView,FGMask,FGMask,CPView,CPWindow,FGParams,void*){return false;}
}
#endif
