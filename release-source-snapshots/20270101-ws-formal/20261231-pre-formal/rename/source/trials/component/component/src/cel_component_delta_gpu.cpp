// Native GPU replacement route; no staging, no runtime NVRTC, no private CUDA context.
// SPDX-License-Identifier: Apache-2.0
#include "cel_component_delta.h"
#include <cmath>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <map>
#include <mutex>
#include <cstdint>
#include "cel_component_delta_ptx.h"
namespace celpalette {
namespace{
using DP=unsigned long long;using H=void*;using Result=int;
template<class...A>using P=Result(__stdcall*)(A...);
struct Driver{
 HMODULE lib=nullptr;
 P<H*> ctx=nullptr;P<int*> dev=nullptr;P<H,unsigned long long*> ctxid=nullptr;P<int*,int,int> attr=nullptr;
 P<void*,int,DP> ptrAttrib=nullptr;P<DP*,size_t*,DP> range=nullptr;
 P<H*,const void*,unsigned,int*,void**> moduleLoad=nullptr;P<H*,H,const char*> getFn=nullptr;P<H> moduleUnload=nullptr;
 P<H,H*> streamCtx=nullptr;P<H> sync=nullptr;
 P<H,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,H,void**,void**> launch=nullptr;
 bool ok=false;
 template<class T>bool sym(T& f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return f!=nullptr;}
 Driver(){
  lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return;
  ok=sym(ctx,"cuCtxGetCurrent")&&sym(dev,"cuCtxGetDevice")&&sym(ctxid,"cuCtxGetId")&&sym(attr,"cuDeviceGetAttribute")&&sym(ptrAttrib,"cuPointerGetAttribute")&&sym(range,"cuMemGetAddressRange_v2")&&sym(moduleLoad,"cuModuleLoadDataEx")&&sym(getFn,"cuModuleGetFunction")&&sym(moduleUnload,"cuModuleUnload")&&sym(streamCtx,"cuStreamGetCtx")&&sym(sync,"cuStreamSynchronize")&&sym(launch,"cuLaunchKernel");
 }
};
Driver& driver(){static auto*d=new Driver;return *d;} // never in DLL shutdown
struct Mod{H module=nullptr,fn=nullptr;};
struct Cache{std::mutex m;std::map<unsigned long long,Mod> mods;};
Cache& cache(){static auto*c=new Cache;return *c;}
bool deviceView(Driver&d,CPView v,H ctx){
 if(!v.present)return true;
 if(!validView(v,true))return false;
 int type=0; H owner=nullptr;
 // CUDA Pointer attributes: context=1, memory type=2; device memory only.
 if(d.ptrAttrib(&owner,1,v.p)||owner!=ctx||d.ptrAttrib(&type,2,v.p)||type!=2)return false;
 DP base=0;size_t size=0;if(d.range(&base,&size,v.p)||!size)return false;
 uint64_t off=uint64_t(v.y2-v.y1-1)*uint64_t(std::llabs(v.stride)),row=uint64_t(v.x2-v.x1)*16;
 uint64_t lo=v.stride<0?v.p-off:v.p,hi=v.stride<0?v.p+row:v.p+off+row;
 if(base>lo||hi<lo||hi-base>size)return false;
 return true;
}
H moduleFor(Driver&d,H ctx,unsigned long long id,int dev){
 int major=0,minor=0;if(d.attr(&major,75,dev)||d.attr(&minor,76,dev)||major!=8||(minor!=6&&minor!=9))return nullptr;
 auto& c=cache();std::lock_guard<std::mutex> lk(c.m);
 auto it=c.mods.find(id);if(it!=c.mods.end())return it->second.fn;
 if(c.mods.size()>=16)return nullptr; // bounded context cache, never unload another live host context
 Mod m;
 const void* ptx=minor==6?static_cast<const void*>(delta_ptx_86):static_cast<const void*>(delta_ptx_89);
 if(!d.moduleLoad(&m.module,ptx,0,nullptr,nullptr)&&m.module){
  if(d.getFn(&m.fn,m.module,"cp_delta")){d.moduleUnload(m.module);m={};}
 }
 c.mods.emplace(id,m);return m.fn;
}
}
bool delta_gpu_available(){return driver().ok;}
bool delta_gpu(CPView src,CPView a0,CPView a1,CPView b0,CPView b1,CPView dst,CPWindow rw,CPDelta p,void* stream){
 if(!validView(src,true)||!validView(dst,true)||a0.present!=a1.present||b0.present!=b1.present||!validView(a0,false)||!validView(a1,false)||!validView(b0,false)||!validView(b1,false)||!contains(src,rw)||!contains(dst,rw)||!std::isfinite(p.amount))return false;
 if(rw.x2==rw.x1||rw.y2==rw.y1)return true;
 // Same-coordinate exact alias is safe: each thread reads its own pixel before writing.
 // Reject partial/shifted overlap before enqueue; no unsafe CPU dereference or fallback.
 if(!safeOverlap(src,dst)||!safeOverlap(a0,dst)||!safeOverlap(a1,dst)||!safeOverlap(b0,dst)||!safeOverlap(b1,dst))return false;
 auto& d=driver();if(!d.ok)return false;H ctx=nullptr;
 unsigned long long id=0;int dev=0;if(d.ctx(&ctx)||!ctx||d.ctxid(ctx,&id)||!id||d.dev(&dev))return false;
 if(stream){H st=nullptr;if(d.streamCtx(stream,&st)||st!=ctx)return false;}
 if(!deviceView(d,src,ctx)||!deviceView(d,a0,ctx)||!deviceView(d,a1,ctx)||!deviceView(d,b0,ctx)||!deviceView(d,b1,ctx)||!deviceView(d,dst,ctx))return false;
 H fn=moduleFor(d,ctx,id,dev);if(!fn)return false;
 unsigned bx=16,by=16,gx=(unsigned(rw.x2-rw.x1)+bx-1)/bx,gy=(unsigned(rw.y2-rw.y1)+by-1)/by;
 void* args[]={&src,&a0,&a1,&b0,&b1,&dst,&rw,&p};if(d.launch(fn,gx,gy,1,bx,by,1,0,stream,args,nullptr))return false;
 // SDK does not distinguish omitted and explicit null stream. Conservative default sync.
 return stream||d.sync(nullptr)==0;
}
static_assert(sizeof(CPView)==40&&sizeof(CPWindow)==16&&sizeof(CPDelta)==4,"Win64 CUDA ABI");
}
#else
namespace celpalette{
bool delta_gpu_available(){return false;}
bool delta_gpu(CPView,CPView,CPView,CPView,CPView,CPView,CPWindow,CPDelta,void*){return false;}
}
#endif
