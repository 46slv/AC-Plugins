// SPDX-License-Identifier: Apache-2.0
// Host CUDA stream/context, no CUDA Runtime dependency; particle staging is pinned and ordered on the host stream.
#include "particles.h"
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <cmath>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <array>
#include <map>
#include <mutex>
#include "particles_ptx.h"
namespace circle { namespace {
using DP=unsigned long long;using H=void*;
template<class... A>using P=int(__stdcall*)(A...);
struct Driver {
 HMODULE lib=nullptr;bool ok=false;
 P<H*> ctx=nullptr;P<int*> dev=nullptr;P<H,unsigned long long*> ctxid=nullptr;P<int*,int,int> attr=nullptr;
 P<void*,int,DP> ptrAttrib=nullptr;P<DP*,size_t*,DP> range=nullptr;
 P<H*,const void*,unsigned,int*,void**> moduleLoad=nullptr;P<H*,H,const char*> getFn=nullptr;P<H> moduleUnload=nullptr;
 P<H,H*> streamCtx=nullptr;P<H> sync=nullptr;P<DP*,size_t> alloc=nullptr;P<DP> free=nullptr;
 P<DP,const void*,size_t,H> uploadAsync=nullptr;P<void**,size_t,unsigned> hostAlloc=nullptr;P<void*> hostFree=nullptr;
 P<H,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,H,void**,void**> launch=nullptr;
 template<class T>bool sym(T&f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return f!=nullptr;}
 Driver(){
  lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return;
  ok=sym(ctx,"cuCtxGetCurrent")&&sym(dev,"cuCtxGetDevice")&&sym(ctxid,"cuCtxGetId")&&sym(attr,"cuDeviceGetAttribute")&&sym(ptrAttrib,"cuPointerGetAttribute")&&sym(range,"cuMemGetAddressRange_v2")&&sym(moduleLoad,"cuModuleLoadDataEx")&&sym(getFn,"cuModuleGetFunction")&&sym(moduleUnload,"cuModuleUnload")&&sym(streamCtx,"cuStreamGetCtx")&&sym(sync,"cuStreamSynchronize")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(uploadAsync,"cuMemcpyHtoDAsync_v2")&&sym(hostAlloc,"cuMemHostAlloc")&&sym(hostFree,"cuMemFreeHost")&&sym(launch,"cuLaunchKernel");
 }
};
Driver& driver(){static auto*d=new Driver;return*d;}
struct Module{H mod=nullptr;std::array<H,3> fn{};};
struct Cache{std::mutex m;std::map<unsigned long long,Module> modules;};
Cache& cache(){static auto*c=new Cache;return *c;}
Module load(Driver& d,const void* bits){
 Module m;if(d.moduleLoad(&m.mod,bits,0,nullptr,nullptr)||!m.mod)return {};
 const char* names[]={"cp_clear","cp_draw","cp_finish"};
 for(int i=0;i<3;i++)if(d.getFn(&m.fn[i],m.mod,names[i])||!m.fn[i]){d.moduleUnload(m.mod);return {};}
 return m;
}
Module forDevice(Driver& d,unsigned long long id,int dev){
 int major=0,minor=0;if(d.attr(&major,75,dev)||d.attr(&minor,76,dev))return {};
 int sm=10*major+minor;if(sm<75)return {};
 auto&c=cache();std::lock_guard<std::mutex> lk(c.m);auto it=c.modules.find(id);if(it!=c.modules.end())return it->second;
 if(c.modules.size()>=32)return {};
 Module m;
 if(sm==75)m=load(d,cp_cubin_75);
 if(sm==86)m=load(d,cp_cubin_86);
 if(sm==89)m=load(d,cp_cubin_89);
 if(!m.mod)m=load(d,sm>=89?static_cast<const void*>(cp_ptx_89):sm>=86?static_cast<const void*>(cp_ptx_86):static_cast<const void*>(cp_ptx_75));
 if(m.mod)c.modules.emplace(id,m);
 return m;
}
bool devptr(Driver&d,CPView v,H ctx){
 if(!validView(v))return false;
 auto w=static_cast<unsigned long long>(v.x2-v.x1),h=static_cast<unsigned long long>(v.y2-v.y1);
 auto off=static_cast<unsigned long long>(std::llabs(v.stride))*(h-1),row=w*16,lo=v.stride<0?v.p-off:v.p,hi=v.stride<0?v.p+row:v.p+off+row;
 int type=0;H own=nullptr;if(d.ptrAttrib(&own,1,v.p)||own!=ctx||d.ptrAttrib(&type,2,v.p)||type!=2)return false;
 DP base=0;size_t size=0;if(d.range(&base,&size,v.p)||!size||base>lo||hi<lo||hi-base>size)return false;
 return true;
}
struct Scratch{
 Driver&d;H s;DP p=0;void*host=nullptr;bool submitted=false,done=false;
 Scratch(Driver&dr,H st):d(dr),s(st){}
 ~Scratch(){if(submitted&&!done)d.sync(s);if(p)d.free(p);if(host)d.hostFree(host);}
};
}
bool gpu_available(){return driver().ok;}
bool gpu(CPView v,CPWindow w,const std::vector<CPParticle>&ps,CPMetric m,void*stream){
 if(!validView(v)||!contains(v,w)||ps.size()>1024||!std::isfinite(m.sx)||!std::isfinite(m.sy)||!std::isfinite(m.aa)||m.sx<=0||m.sy<=0||m.aa<=0)return false;
 if(w.x1==w.x2||w.y1==w.y2)return true;
 auto&d=driver();if(!d.ok)return false;
 H ctx=nullptr;int dev=0;unsigned long long id=0;
 if(d.ctx(&ctx)||!ctx||d.ctxid(ctx,&id)||!id||d.dev(&dev))return false;
 if(stream){H other=nullptr;if(d.streamCtx(stream,&other)||other!=ctx)return false;}
 if(!devptr(d,v,ctx))return false;
 auto mod=forDevice(d,id,dev);if(!mod.mod)return false;
 Scratch s(d,stream);
 if(!ps.empty()){
  const size_t bytes=ps.size()*sizeof(CPParticle);
  if(d.alloc(&s.p,bytes)||d.hostAlloc(&s.host,bytes,0))return false;
  std::memcpy(s.host,ps.data(),bytes);
  s.submitted=true;
  if(d.uploadAsync(s.p,s.host,bytes,stream))return false;
 }
 const unsigned block=128,N=unsigned(w.x2-w.x1)*unsigned(w.y2-w.y1),grid=(N+block-1)/block;
 auto launch=[&](int k,unsigned gx,void** args){return d.launch(mod.fn[k],gx,1,1,block,1,1,0,stream,args,nullptr)==0;};
 void* clear[]={&v,&w};s.submitted=true;if(!launch(0,grid,clear))return false;
 if(!ps.empty()){void* args[]={&v,&w,&s.p,&m};if(!launch(1,unsigned(ps.size()),args))return false;}
 if(!launch(2,grid,clear)||d.sync(stream))return false;
 s.done=true;return true;
}
static_assert(sizeof(CPView)==40&&sizeof(CPWindow)==16&&sizeof(CPParticle)==32&&sizeof(CPMetric)==12,"CUDA ABI");
}
#else
namespace circle {
bool gpu_available(){return false;}
bool gpu(CPView,CPWindow,const std::vector<CPParticle>&,CPMetric,void*){return false;}
}
#endif
