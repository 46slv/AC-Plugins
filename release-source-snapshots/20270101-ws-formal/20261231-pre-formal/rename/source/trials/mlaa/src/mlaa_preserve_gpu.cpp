// Native CUDA morphological plane and render, host stream/context only.
// SPDX-License-Identifier: Apache-2.0
#include "mlaa_preserve.h"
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
#include "mlaa_preserve_ptx.h"
namespace mlpreserve{
using namespace celpalette;
namespace{
using DP=unsigned long long;using H=void*;
template<class... A>using P=int(__stdcall*)(A...);
struct Driver{
 HMODULE lib=nullptr;bool ok=false;
 P<H*> ctx=nullptr;P<int*> dev=nullptr;P<H,unsigned long long*> ctxid=nullptr;P<int*,int,int> attr=nullptr;
 P<void*,int,DP> ptrAttrib=nullptr;P<DP*,size_t*,DP> range=nullptr;
 P<H*,const void*,unsigned,int*,void**> moduleLoad=nullptr;P<H*,H,const char*> getFn=nullptr;P<H> moduleUnload=nullptr;
 P<H,H*> streamCtx=nullptr;P<H> sync=nullptr;P<DP*,size_t> alloc=nullptr;P<DP> free=nullptr;
 P<H,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,H,void**,void**> launch=nullptr;
 template<class T>bool sym(T& f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return f!=nullptr;}
 Driver(){lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return;
  ok=sym(ctx,"cuCtxGetCurrent")&&sym(dev,"cuCtxGetDevice")&&sym(ctxid,"cuCtxGetId")&&sym(attr,"cuDeviceGetAttribute")&&sym(ptrAttrib,"cuPointerGetAttribute")&&sym(range,"cuMemGetAddressRange_v2")&&sym(moduleLoad,"cuModuleLoadDataEx")&&sym(getFn,"cuModuleGetFunction")&&sym(moduleUnload,"cuModuleUnload")&&sym(streamCtx,"cuStreamGetCtx")&&sym(sync,"cuStreamSynchronize")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(launch,"cuLaunchKernel");
 }
};
Driver& driver(){static auto*d=new Driver;return *d;}
struct Module{H mod=nullptr;std::array<H,3> fn{};};
struct Cache{std::mutex m;std::map<unsigned long long,Module> data;};
Cache& cache(){static auto*c=new Cache;return*c;}
Module loadModule(Driver&d,const void* data){
 Module m;if(d.moduleLoad(&m.mod,data,0,nullptr,nullptr)||!m.mod)return {};
 const char* names[]={"mp_plane","mp_render","mp_copy"};
 for(int j=0;j<3;++j)if(d.getFn(&m.fn[j],m.mod,names[j])||!m.fn[j]){d.moduleUnload(m.mod);return {};}
 return m;
}
Module moduleFor(Driver&d,unsigned long long id,int dev){
 int major=0,minor=0;if(d.attr(&major,75,dev)||d.attr(&minor,76,dev)||major!=8||(minor!=6&&minor!=9))return {};
 auto&c=cache();std::lock_guard<std::mutex> lock(c.m);auto it=c.data.find(id);if(it!=c.data.end())return it->second;
 if(c.data.size()>=16)return {};
 const bool trace=std::getenv("AC_MLAA_PRESERVE_GPU_TRACE")!=nullptr;auto start=std::chrono::steady_clock::now();
 Module m=loadModule(d,minor==6?static_cast<const void*>(mp_cubin_86):static_cast<const void*>(mp_cubin_89));bool aot=m.mod!=nullptr;
 if(!m.mod)m=loadModule(d,minor==6?static_cast<const void*>(mp_ptx_86):static_cast<const void*>(mp_ptx_89));
 if(trace)std::fprintf(stderr,"MLAA Preserve module sm8%d %s load_ms=%.3f success=%d\n",minor,aot?"AOT cubin":"PTX fallback",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count(),m.mod?1:0);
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
struct Scratch{
 Driver&d;H stream;DP plane=0,temp=0;bool synced=false;
 Scratch(Driver&x,H s):d(x),stream(s){}
 ~Scratch(){if(!synced)d.sync(stream);if(temp)d.free(temp);if(plane)d.free(plane);}
};
}
bool gpu_available(){return driver().ok;}
bool gpu(CPView src,CPView dst,CPWindow win,MPParams p,void* stream){
 if(!validView(src,true)||!validView(dst,true)||!contains(src,win)||!contains(dst,win)||!safeOverlap(src,dst)||
    p.showEdgesOnly<0||p.showEdgesOnly>1||p.protectDetails<0||p.protectDetails>1)return false;
 if(win.x1==win.x2||win.y1==win.y2)return true;
 const int w=src.x2-src.x1,h=src.y2-src.y1,ow=win.x2-win.x1,oh=win.y2-win.y1;
 size_t n=size_t(w)*h,m=size_t(ow)*oh;bool alias=src.p==dst.p;
 auto&d=driver();if(!d.ok)return false;H ctx=nullptr;int dev=0;unsigned long long id=0;
 if(d.ctx(&ctx)||!ctx||d.ctxid(ctx,&id)||!id||d.dev(&dev))return false;
 if(stream){H st=nullptr;if(d.streamCtx(stream,&st)||st!=ctx)return false;}
 if(!device(d,src,ctx)||!device(d,dst,ctx))return false;
 auto mod=moduleFor(d,id,dev);if(!mod.mod)return false;
 const bool trace=std::getenv("AC_MLAA_PRESERVE_GPU_TRACE")!=nullptr;auto start=std::chrono::steady_clock::now();
 Scratch scratch(d,stream);
 if(d.alloc(&scratch.plane,n*sizeof(MPPlane)))return false;
 CPView out=dst;
 if(alias){if(d.alloc(&scratch.temp,m*sizeof(CPFloat4)))return false;out={scratch.temp,int64_t(ow)*16,win.x1,win.y1,win.x2,win.y2,dst.premult,1};}
 auto allocated=std::chrono::steady_clock::now();
 unsigned block=128,grid=unsigned((n+block-1)/block),ogrid=unsigned((m+block-1)/block);
 auto launch=[&](int k,unsigned gx,void** args){return d.launch(mod.fn[k],gx,1,1,block,1,1,0,stream,args,nullptr)==0;};
 void* pre[]={&src,&scratch.plane};if(!launch(0,grid,pre))return false;
 void* render[]={&src,&out,&win,&scratch.plane,&p};if(!launch(1,ogrid,render))return false;
 if(alias){void* copy[]={&out,&dst,&win};if(!launch(2,ogrid,copy))return false;}
 auto submitted=std::chrono::steady_clock::now();if(d.sync(stream))return false;scratch.synced=true;
 if(trace)std::fprintf(stderr,"MLAA Preserve n=%llu plane_B=%llu alias=%d alloc_ms=%.3f submit_ms=%.3f wait_ms=%.3f\n",(unsigned long long)n,(unsigned long long)(n*sizeof(MPPlane)),alias?1:0,std::chrono::duration<double,std::milli>(allocated-start).count(),std::chrono::duration<double,std::milli>(submitted-allocated).count(),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-submitted).count());return true;
}
static_assert(sizeof(CPView)==40&&sizeof(CPWindow)==16&&sizeof(MPParams)==8&&sizeof(MPPlane)==8,"Win64 CUDA ABI");
}
#else
namespace mlpreserve{
using namespace celpalette;
bool gpu_available(){return false;}
bool gpu(CPView,CPView,CPWindow,MPParams,void*){return false;}
}
#endif
