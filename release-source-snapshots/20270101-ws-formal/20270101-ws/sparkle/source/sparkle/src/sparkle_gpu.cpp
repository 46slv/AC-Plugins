#include "sparkle_gpu.h"
#include "embedded_sparkle.h"
#include <chrono>
#include <mutex>
#include <map>
#include <cstdio>
#include <cstdlib>
#include <memory>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#undef small
namespace acspark {
namespace {
using H=void*;using DP=unsigned long long;template<class...A>using FN=int(__stdcall*)(A...);
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
struct Copy2D{
 size_t srcXInBytes,srcY;unsigned srcMemoryType;const void*srcHost;DP srcDevice;H srcArray;size_t srcPitch;
 size_t dstXInBytes,dstY;unsigned dstMemoryType;void*dstHost;DP dstDevice;H dstArray;size_t dstPitch;
 size_t WidthInBytes,Height;
};
struct Error{const char*stage;int code;};
void ck(int x,const char*s){if(x)throw Error{s,x};}
struct Module {H ctx=nullptr,mod=nullptr,kernel=nullptr;unsigned long long id=0;};
struct Driver {
 HMODULE lib=nullptr;bool good=false;std::once_flag once;std::mutex m;
 FN<H*> context=nullptr;FN<H,unsigned long long*>ctxId=nullptr;FN<int*>dev=nullptr;FN<int*,int,int>attr=nullptr;FN<H,H*>streamCtx=nullptr;
 FN<void*,int,DP>ptrAttr=nullptr;FN<H*,const void*,unsigned,int*,void**>load=nullptr;FN<H*,H,const char*>func=nullptr;FN<H>unload=nullptr;
 FN<DP*,size_t>alloc=nullptr;FN<DP>free=nullptr;FN<const Copy2D*>copy2d=nullptr;FN<DP,const void*,size_t,H>uploadAsync=nullptr;FN<void**,size_t,unsigned>hostAlloc=nullptr;FN<void*>hostFree=nullptr;
 FN<H,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,H,void**,void**>launch=nullptr;FN<H>sync=nullptr;
 std::map<unsigned long long,Module> modules;
 template<class T>bool sym(T&f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return f!=nullptr;}
 bool ready(){std::call_once(once,[&]{
   lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return;
   good=sym(context,"cuCtxGetCurrent")&&sym(ctxId,"cuCtxGetId")&&sym(dev,"cuCtxGetDevice")&&sym(attr,"cuDeviceGetAttribute")&&sym(streamCtx,"cuStreamGetCtx")&&sym(ptrAttr,"cuPointerGetAttribute")&&sym(load,"cuModuleLoadDataEx")&&sym(func,"cuModuleGetFunction")&&sym(unload,"cuModuleUnload")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(copy2d,"cuMemcpy2D_v2")&&sym(uploadAsync,"cuMemcpyHtoDAsync_v2")&&sym(hostAlloc,"cuMemHostAlloc")&&sym(hostFree,"cuMemFreeHost")&&sym(launch,"cuLaunchKernel")&&sym(sync,"cuStreamSynchronize");
 });return good;}
 Module& module(H c,unsigned long long id,int major,int minor){
   auto it=modules.find(id);if(it!=modules.end()&&it->second.ctx==c)return it->second;
   H mod=nullptr;const void*image=nullptr;
   if(major==8&&minor==9)image=sparkleSm89;
   else if(major==8&&minor==6)image=sparkleSm86;
   if(image){auto r=load(&mod,image,0,nullptr,nullptr);if(r)mod=nullptr;}
   if(!mod)ck(load(&mod,sparklePtx75,0,nullptr,nullptr),"module-ptx");
   H kernel=nullptr;auto r=func(&kernel,mod,"ac_sparkle");if(r){unload(mod);ck(r,"function");}
   if(modules.size()>=32){unload(mod);throw Error{"context-cache-limit",-1};}
   return modules.emplace(id,Module{c,mod,kernel,id}).first->second;
 }
 bool pointer(DP p,H c){
   H owner=nullptr;unsigned type=0;
   return ptrAttr(&owner,1,p)==0&&ptrAttr(&type,2,p)==0&&owner==c&&type==2;
 }
};
Driver& driver(){static auto*d=new Driver;return *d;}
struct Buffer {Driver&d;DP p=0;Buffer(Driver&v,size_t n):d(v){ck(d.alloc(&p,std::max<size_t>(n,16)),"device-alloc");}~Buffer(){if(p)d.free(p);}Buffer(const Buffer&)=delete;};
// CUDA HtoD with pageable memory may return once staging completes; a kernel
// on a nonblocking host stream is not ordered behind the legacy default stream.
// Pinned staging and the exact host-provided stream make the upload-to-kernel
// dependency explicit. An exception also waits before freeing staging.
struct PinnedUpload {
 Driver&d; H stream;std::unique_ptr<Buffer> device;void*host=nullptr;bool pending=false;
 PinnedUpload(Driver&v,H st,const void*source,size_t n):d(v),stream(st){
  device=std::make_unique<Buffer>(d,n);
  ck(d.hostAlloc(&host,std::max<size_t>(n,16),0),"host-pinned-alloc");
  std::memcpy(host,source,n);
  auto rc=d.uploadAsync(device->p,host,n,stream);
  if(rc){d.hostFree(host);host=nullptr;ck(rc,"stream-upload");}
  pending=true;
 }
 DP ptr() const{return device->p;}
 void complete(){pending=false;}
 ~PinnedUpload(){if(pending)d.sync(stream);if(host)d.hostFree(host);}
 PinnedUpload(const PinnedUpload&)=delete;
};

}
GpuResult renderGPU(const Image&src,const Image&dst,Rect win,Settings p,void*stream,bool supplied){
 GpuResult result;auto begin=Clock::now();auto&d=driver();
 try{
  if(!good(src)||!good(dst)||!containsRoD(src)||src.par!=dst.par||src.sx!=dst.sx||src.sy!=dst.sy)throw Error{"geometry",-1};
  win=intersect(win,intersect(dst.bounds,dst.rod));if(!valid(win)){result.ok=true;result.stage="empty";return result;}
  if(!d.ready())throw Error{"cuda-driver",-1};
  std::lock_guard<std::mutex> guard(d.m);H ctx=nullptr;unsigned long long id=0;int dev=0,major=0,minor=0;
  ck(d.context(&ctx),"context");if(!ctx)throw Error{"no-context",-1};ck(d.ctxId(ctx,&id),"context-id");ck(d.dev(&dev),"device");ck(d.attr(&major,75,dev),"device-major");ck(d.attr(&minor,76,dev),"device-minor");if(major<7||(major==7&&minor<5))throw Error{"compute-capability",-1};
  if(supplied&&stream){H own=nullptr;ck(d.streamCtx(stream,&own),"stream-context");if(own!=ctx)throw Error{"wrong-stream-context",-1};}
  DP srcp=DP(reinterpret_cast<uintptr_t>(src.data)),dstp=DP(reinterpret_cast<uintptr_t>(dst.data));
  if(!d.pointer(srcp,ctx)||!d.pointer(dstp,ctx))throw Error{"device-pointer-context",-1};
  auto&mod=d.module(ctx,id,major,minor);
  p=clean(p);Detected seeds;
  std::vector<Pixel> host;
  bool copyNeeded=p.mix>0&&p.strength>0;bool alias=overlaps(src,dst)&&!sameAlias(src,dst);
  Image input=src;
  auto t0=Clock::now();ck(d.sync(stream),"source-stream-sync");
  if(copyNeeded||alias){
    size_t row=size_t(src.bounds.w())*16,h=src.bounds.h();
    host.resize(size_t(src.bounds.w())*h);
    DP low=srcp;
    if(src.rowBytes<0)low=DP(reinterpret_cast<uintptr_t>(src.data+ptrdiff_t(h-1)*src.rowBytes));
    Copy2D c{};c.srcMemoryType=2;c.srcDevice=low;c.srcPitch=size_t(std::abs(src.rowBytes));c.dstMemoryType=1;c.dstHost=host.data();c.dstPitch=row;c.WidthInBytes=row;c.Height=h;
    ck(d.copy2d(&c),"source-dtoh");
    input.data=reinterpret_cast<char*>(host.data());input.rowBytes=ptrdiff_t(row);
    if(src.rowBytes<0){input.data+=ptrdiff_t(h-1)*ptrdiff_t(row);input.rowBytes=-ptrdiff_t(row);}
  }
  auto t1=Clock::now();result.copyMs=ms(t0,t1);
  if(copyNeeded)seeds=detect(input,p);auto b=bins(dst,win,seeds.seeds,p);result.seeds=seeds.seeds.size();result.components=seeds.components;
  auto t2=Clock::now();result.detectMs=ms(t1,t2);
  // Single allocation for immutable per-frame seed list and tile CSR.
  auto align=[](size_t x){return (x+15)&~size_t(15);};
  size_t seedBytes=seeds.seeds.size()*sizeof(Seed),off=align(seedBytes),off2=align(off+b.offset.size()*sizeof(unsigned)),bytes=off2+b.indices.size()*sizeof(unsigned);
  std::vector<unsigned char> packed(std::max<size_t>(bytes,16),0);
  if(seedBytes)std::memcpy(packed.data(),seeds.seeds.data(),seedBytes);
  std::memcpy(packed.data()+off,b.offset.data(),b.offset.size()*sizeof(unsigned));if(!b.indices.empty())std::memcpy(packed.data()+off2,b.indices.data(),b.indices.size()*sizeof(unsigned));
  PinnedUpload scratch(d,stream,packed.data(),packed.size());
  std::unique_ptr<PinnedUpload> snapshot;
  auto is=spec(src),os=spec(dst);
  if(alias){
    snapshot=std::make_unique<PinnedUpload>(d,stream,host.data(),host.size()*16);
    srcp=snapshot->ptr();
    if(src.rowBytes<0){srcp+=uint64_t(src.bounds.h()-1)*src.bounds.w()*16;is.stride=-static_cast<long long>(src.bounds.w())*16;}
    else is.stride=static_cast<long long>(src.bounds.w())*16;
  }
  DP ps=scratch.ptr(),po=scratch.ptr()+off,pi=scratch.ptr()+off2;auto f=b.params;
  void*args[]={&srcp,&dstp,&is,&os,&f,&ps,&po,&pi};
  ck(d.launch(mod.kernel,unsigned((win.w()+15)/16),unsigned((win.h()+15)/16),1,16,16,1,0,stream,args,nullptr),"sparkle-kernel");
  ck(d.sync(stream),"render-stream-sync");scratch.complete();if(snapshot)snapshot->complete();auto t3=Clock::now();result.kernelMs=ms(t2,t3);
  result.ok=true;result.stage="complete";result.wallMs=ms(begin,t3);return result;
 }catch(Error e){result.stage=e.stage;result.code=e.code;return result;}catch(std::bad_alloc&){result.stage="host-memory";result.code=-1;return result;}catch(...){result.stage="unknown";result.code=-1;return result;}
}
void cleanupGPU(){auto&d=driver();if(!d.ready())return;std::lock_guard<std::mutex>g(d.m);H c=nullptr;unsigned long long id=0;if(d.context(&c)||!c||d.ctxId(c,&id))return;auto i=d.modules.find(id);if(i!=d.modules.end()&&i->second.ctx==c){d.unload(i->second.mod);d.modules.erase(i);}}
}
