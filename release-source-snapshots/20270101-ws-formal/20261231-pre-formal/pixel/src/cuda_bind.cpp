#include "cuda_bind.h"
#include "acps_ptx.h"
#include "cuda_driver_abi.h"
#include <algorithm>
#include <array>
#include <mutex>
#include <map>
#include <vector>
#include <memory>
#include <stdexcept>
#include <cstring>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif
namespace acps {
namespace {
#ifdef _WIN32
using Lib=HMODULE;
void* symbol(Lib h,const char*n){return reinterpret_cast<void*>(GetProcAddress(h,n));}
Lib openDriver(){if(auto h=GetModuleHandleW(L"nvcuda.dll"))return h;return LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);}
#else
using Lib=void*;
void* symbol(Lib h,const char*n){return dlsym(h,n);}
Lib openDriver(){return dlopen("libcuda.so.1",RTLD_LAZY|RTLD_LOCAL);}
#endif
struct Driver{
 Lib lib=nullptr;bool ok=false;
 decltype(&cuCtxGetCurrent) ctx=nullptr;decltype(&cuCtxGetDevice) device=nullptr;
 decltype(&cuDeviceGetAttribute) attribute=nullptr;decltype(&cuCtxGetId) ctxid=nullptr;decltype(&cuStreamGetCtx) streamCtx=nullptr;decltype(&cuPointerGetAttribute) ptrAttr=nullptr;
 decltype(&cuModuleLoadData) loadModule=nullptr;decltype(&cuModuleGetFunction) getFunc=nullptr;decltype(&cuModuleUnload) unloadModule=nullptr;
 decltype(&cuCtxPushCurrent) push=nullptr;decltype(&cuCtxPopCurrent) pop=nullptr;
 decltype(&cuMemAlloc) alloc=nullptr;decltype(&cuMemFree) free=nullptr;
 decltype(&cuMemAllocAsync) allocAsync=nullptr;decltype(&cuMemFreeAsync) freeAsync=nullptr;
 decltype(&cuMemsetD32Async) clear32=nullptr;decltype(&cuLaunchKernel) launch=nullptr;
 decltype(&cuStreamSynchronize) sync=nullptr;decltype(&cuMemcpyDtoH) dtoh=nullptr;
 decltype(&cuGetErrorName) errName=nullptr;
 template<class T> void load(T& f,const char*s){f=reinterpret_cast<T>(symbol(lib,s));}
 Driver(){
  lib=openDriver();if(!lib)return;
  load(ctx,"cuCtxGetCurrent");load(device,"cuCtxGetDevice");load(attribute,"cuDeviceGetAttribute");load(ctxid,"cuCtxGetId");load(streamCtx,"cuStreamGetCtx");load(ptrAttr,"cuPointerGetAttribute");
  load(loadModule,"cuModuleLoadData");load(getFunc,"cuModuleGetFunction");load(unloadModule,"cuModuleUnload");
  load(push,"cuCtxPushCurrent_v2");load(pop,"cuCtxPopCurrent_v2");
  load(alloc,"cuMemAlloc_v2");load(free,"cuMemFree_v2");load(allocAsync,"cuMemAllocAsync");load(freeAsync,"cuMemFreeAsync");
  load(clear32,"cuMemsetD32Async");load(launch,"cuLaunchKernel");load(sync,"cuStreamSynchronize");load(dtoh,"cuMemcpyDtoH_v2");load(errName,"cuGetErrorName");
  ok=ctx&&device&&attribute&&ctxid&&streamCtx&&ptrAttr&&loadModule&&getFunc&&unloadModule&&push&&pop&&alloc&&free&&clear32&&launch&&sync&&dtoh;
 }
 void must(CUresult rc,const char* where){
  if(rc==CUDA_SUCCESS)return;const char* n=nullptr;if(errName)errName(rc,&n);
  throw std::runtime_error(std::string(where)+": "+(n?n:std::to_string(int(rc))));
 }
};
Driver& drv(){static Driver d;return d;}
enum K{Copy,Scan,Sort,Pack,PackMask,Unpack,Count};
struct Module{CUcontext context=nullptr;unsigned long long id=0;CUmodule m=nullptr;std::array<CUfunction,Count> f{};};
std::mutex modMutex;std::map<unsigned long long,Module> modules;
Module module(Driver& d){
 CUcontext c=nullptr;d.must(d.ctx(&c),"cuCtxGetCurrent");if(!c)throw std::runtime_error("no host CUDA context");
 unsigned long long id=0;d.must(d.ctxid(c,&id),"context ID");
 std::lock_guard<std::mutex> lock(modMutex);
 auto it=modules.find(id);if(it!=modules.end()&&it->second.context==c)return it->second;
 CUdevice dev;d.must(d.device(&dev),"cuCtxGetDevice");int major=0,minor=0;d.must(d.attribute(&major,75,dev),"capability major");d.must(d.attribute(&minor,76,dev),"capability minor");
 if(major<8||(major==8&&minor<6))throw std::runtime_error("GPU below compute capability 8.6 not qualified");
  Module m;m.context=c;m.id=id;
 const void* image=major==8&&minor==9?static_cast<const void*>(kAcpsSm89):major==8&&minor==6?static_cast<const void*>(kAcpsSm86):nullptr;
 if(image&&d.loadModule(&m.m,image)!=CUDA_SUCCESS)m.m=nullptr;
 if(!m.m)d.must(d.loadModule(&m.m,kAcpsPtx86),"load PTX fallback");
 try{const char*names[Count]={"acps_copy","acps_scan_warp","acps_sort","acps_pack","acps_mask_pack","acps_unpack"};
  for(int i=0;i<Count;i++)d.must(d.getFunc(&m.f[i],m.m,names[i]),names[i]);
 }catch(...){d.unloadModule(m.m);throw;}
 modules.emplace(id,m);return m;
}
class Scratch{
 Driver& d;CUstream s;std::vector<CUdeviceptr> items;bool asynchronous;bool released=false;
 public:
 size_t bytes=0;
 Scratch(Driver& d_,CUstream s_):d(d_),s(s_),asynchronous(d.allocAsync&&d.freeAsync){}
 bool isAsync()const{return asynchronous;}
 CUdeviceptr make(size_t n){
  CUdeviceptr p=0;CUresult rc=CUDA_SUCCESS;
  if(asynchronous){
   rc=d.allocAsync(&p,n,s);
   // Fall back only before any stream-order allocation succeeded, on a device
   // whose allocator does not support that API. OOM is surfaced, not retried.
   if(rc==CUDA_ERROR_NOT_SUPPORTED&&items.empty()){asynchronous=false;rc=d.alloc(&p,n);}
  }else rc=d.alloc(&p,n);
  d.must(rc,"device scratch allocation");items.push_back(p);bytes+=n;return p;
 }
 void release(bool syncRequired){
  if(released)return;released=true;CUresult first=CUDA_SUCCESS;
  if(!asynchronous){first=d.sync(s);for(auto p:items){auto rc=d.free(p);if(first==CUDA_SUCCESS)first=rc;}}
  else{for(auto p:items){auto rc=d.freeAsync(p,s);if(first==CUDA_SUCCESS)first=rc;}
       if(syncRequired){auto rc=d.sync(s);if(first==CUDA_SUCCESS)first=rc;}}
  d.must(first,"release scratch");
 }
 ~Scratch(){try{release(false);}catch(...){}}
};
CUdeviceptr devicePtr(const void* p){return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));}
unsigned up(unsigned n,unsigned d){return(n+d-1)/d;}
bool fullWin(Window w,DeviceImage s){return w.x1==s.rx1&&w.y1==s.ry1&&w.x2==s.rx2&&w.y2==s.ry2;}
bool covers(DeviceImage i){return i.x1<=i.rx1&&i.y1<=i.ry1&&i.x2>=i.rx2&&i.y2>=i.ry2;}
bool packed(DeviceImage i,int w,int h){return i.x1==i.rx1&&i.y1==i.ry1&&i.x2==i.rx2&&i.y2==i.ry2&&i.stride==(long long)w*16&&i.ry2-i.ry1==h;}
bool overlaps(CUdeviceptr a,size_t an,CUdeviceptr b,size_t bn){return a<=b?(b-a<an):(a-b<bn);}
void launch(Driver& d,Module m,K k,CUstream s,unsigned gx,unsigned gy,unsigned bx,unsigned by,void** args){
 d.must(d.launch(m.f[k],gx,gy,1,bx,by,1,0,s,args,nullptr),"cuLaunchKernel");
}
void validate(DeviceImage a){
 if(!a.data||a.x2<=a.x1||a.y2<=a.y1||a.stride<=0||static_cast<long long>(a.stride)<(long long)(a.x2-a.x1)*a.channels*4||!covers(a))
  throw std::runtime_error("invalid CUDA bounds/stride or truncated source");
}
} // anonymous
bool cuda_available() noexcept{try{return drv().ok;}catch(...){return false;}}
void cuda_cleanup() noexcept{
 try{auto& d=drv();if(!d.ok)return;std::lock_guard<std::mutex> lock(modMutex);
  for(auto&kv:modules){CUcontext c=kv.second.context;if(d.push(c)==CUDA_SUCCESS){unsigned long long id=0;if(d.ctxid(c,&id)==CUDA_SUCCESS&&id==kv.first)(void)d.unloadModule(kv.second.m);CUcontext popped;(void)d.pop(&popped);}}
  modules.clear();
 }catch(...){}
}
bool cuda_render(DeviceImage src,DeviceOutput dst,const DeviceImage* mask,Window win,Geometry g,Params p,void* stream,bool streamProvided,bool syncForTest,GPUReport& rep,std::string& error){
 try{
  rep=GPUReport{};auto& d=drv();if(!d.ok)throw std::runtime_error("CUDA driver unavailable");
  validate(src);if(src.channels!=4)throw std::runtime_error("float RGBA source required");
  if(mask){validate(*mask);if(mask->channels!=1&&mask->channels!=4)throw std::runtime_error("invalid CUDA matte components");}
  if(!dst.data||dst.stride<=0||static_cast<long long>(dst.stride)<(long long)(dst.x2-dst.x1)*16||
    win.x1<dst.x1||win.y1<dst.y1||win.x2>dst.x2||win.y2>dst.y2||win.x2<=win.x1||win.y2<=win.y1)throw std::runtime_error("invalid CUDA output window");
  if(g.w!=src.rx2-src.rx1||g.h!=src.ry2-src.ry1)throw std::runtime_error("source geometry mismatch");
  p=normalize(p);CUstream s=reinterpret_cast<CUstream>(stream);
  CUcontext current=nullptr;d.must(d.ctx(&current),"host context");if(!current)throw std::runtime_error("missing host CUDA context");
  if(s){CUcontext owner=nullptr;d.must(d.streamCtx(s,&owner),"host stream context");if(owner!=current)throw std::runtime_error("stream context mismatch");}
  auto pointerCheck=[&](const void* p){CUcontext owner=nullptr;unsigned type=0;
   d.must(d.ptrAttr(&owner,1,devicePtr(p)),"device pointer context");
   d.must(d.ptrAttr(&type,2,devicePtr(p)),"device pointer memory type");
   if(owner!=current||type!=2)throw std::runtime_error("not a CUDA device pointer in host context");
  };
  pointerCheck(src.data);pointerCheck(dst.data);if(mask)pointerCheck(mask->data);
  Module m=module(d);Scratch scratch(d,s);
  int n=g.w*g.h,capacity=n/2;size_t pixelBytes=size_t(n)*sizeof(Pixel);int x0=src.rx1,y0=src.ry1;
  if(packed(src,g.w,g.h))rep.directInput=true;
  CUdeviceptr in=rep.directInput?devicePtr(src.data):scratch.make(pixelBytes);
  if(!rep.directInput){void* args[]={&src,&in,&x0,&y0,&g.w,&g.h};launch(d,m,Pack,s,up(g.w,16),up(g.h,16),16,16,args);}
  CUdeviceptr rawOut=devicePtr(dst.data);
  rep.directOutput=fullWin(win,src)&&dst.x1==src.rx1&&dst.y1==src.ry1&&dst.x2==src.rx2&&dst.y2==src.ry2&&
      dst.stride==(long long)g.w*16&&dst.premul==src.premul&&!overlaps(in,pixelBytes,rawOut,pixelBytes)&&
      // Reject aliases with the original source even when the source was packed.
      !overlaps(devicePtr(src.data),size_t(src.stride)*(src.y2-src.y1-1)+size_t(src.x2-src.x1)*16,rawOut,pixelBytes);
  CUdeviceptr result=rep.directOutput?rawOut:scratch.make(pixelBytes);
  CUdeviceptr matte=0;
  bool active=p.mix>0&&p.low<=p.high&&p.sizeX>0&&p.sizeY>0&&g.limit>1&&capacity>0;
  if(mask&&active){matte=scratch.make(size_t(n)*sizeof(float));DeviceImage mk=*mask;
   void* args[]={&mk,&matte,&x0,&y0,&g.w,&g.h};launch(d,m,PackMask,s,up(g.w,16),up(g.h,16),16,16,args);}
  {void* args[]={&in,&result,&n};launch(d,m,Copy,s,std::min(4096u,up(n,256)),1,256,1,args);}
  CUdeviceptr count=0,overflow=0;
  if(active){
   CUdeviceptr segments=scratch.make(size_t(capacity)*12);count=scratch.make(4);overflow=scratch.make(4);
   d.must(d.clear32(count,0,1,s),"clear segment count");d.must(d.clear32(overflow,0,1,s),"clear overflow");
   {void* args[]={&in,&matte,&g,&p,&src.premul,&segments,&capacity,&count,&overflow};
    unsigned blocks=std::min(4096u,up(g.numLines,8));launch(d,m,Scan,s,blocks,1,256,1,args);}
   {void* args[]={&in,&result,&matte,&g,&p,&src.premul,&segments,&capacity,&count,&overflow};
    launch(d,m,Sort,s,std::min(4096,capacity),1,256,1,args);}
  }
  if(!rep.directOutput){void* args[]={&result,&dst,&win,&x0,&y0,&g.w,&g.h,&src.premul};
   launch(d,m,Unpack,s,up(win.x2-win.x1,16),up(win.y2-win.y1,16),16,16,args);}
  rep.scratchBytes=scratch.bytes;rep.asyncAlloc=scratch.isAsync();
  if(syncForTest){d.must(d.sync(s),"test stream sync");if(count){
   d.must(d.dtoh(&rep.segments,count,sizeof(rep.segments)),"read segment count");
   d.must(d.dtoh(&rep.overflow,overflow,sizeof(rep.overflow)),"read overflow");
   if(rep.overflow)throw std::runtime_error("segment capacity overflow");
  }}
  // No device-wide synchronisation or CPU reads of host image pointers. If no
  // host stream property was supplied the OFX specification requires wait.
  scratch.release(!streamProvided||syncForTest);return true;
 }catch(const std::exception&e){error=e.what();return false;}catch(...){error="unclassified CUDA failure";return false;}
}
}
