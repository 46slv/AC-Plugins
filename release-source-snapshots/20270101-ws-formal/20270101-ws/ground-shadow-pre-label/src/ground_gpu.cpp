#include "ground_gpu.h"
#include "embedded_ground.h"
#include <chrono>
#include <mutex>
#include <cstdio>
#include <memory>
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
namespace acground {
namespace {
using H=void*;using DP=unsigned long long;template<class...A>using FN=int(__stdcall*)(A...);
struct Copy2D {size_t srcXInBytes,srcY;unsigned srcMemoryType;const void*srcHost;DP srcDevice;H srcArray;size_t srcPitch;size_t dstXInBytes,dstY;unsigned dstMemoryType;void*dstHost;DP dstDevice;H dstArray;size_t dstPitch;size_t WidthInBytes,Height;};
struct Error{const char*stage;int code;};void ck(int x,const char*s){if(x)throw Error{s,x};}
struct Module {H ctx=nullptr,mod=nullptr,k[3]{};unsigned long long id=0;};
struct Driver {
 HMODULE lib=nullptr;bool good=false,checked=false;std::mutex m;
 FN<H*>context=nullptr;FN<H,unsigned long long*>ctxId=nullptr;FN<int*>dev=nullptr;FN<int*,int,int>attr=nullptr;FN<H,H*>streamCtx=nullptr;
 FN<void*,int,DP>ptrAttr=nullptr;FN<H*,const void*,unsigned,int*,void**>load=nullptr;FN<H*,H,const char*>func=nullptr;FN<H>unload=nullptr;
 FN<DP*,size_t>alloc=nullptr;FN<DP>free=nullptr;FN<const Copy2D*,H>copy2d=nullptr;FN<DP*,size_t*,DP>range=nullptr;
 FN<H,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,H,void**,void**>launch=nullptr;FN<H>sync=nullptr;
 template<class T>bool sym(T&f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return f!=nullptr;}
 bool ready(){if(checked)return good;checked=true;
 lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return false;
 good=sym(context,"cuCtxGetCurrent")&&sym(ctxId,"cuCtxGetId")&&sym(dev,"cuCtxGetDevice")&&sym(attr,"cuDeviceGetAttribute")&&sym(streamCtx,"cuStreamGetCtx")&&sym(ptrAttr,"cuPointerGetAttribute")&&sym(load,"cuModuleLoadDataEx")&&sym(func,"cuModuleGetFunction")&&sym(unload,"cuModuleUnload")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(copy2d,"cuMemcpy2DAsync_v2")&&sym(range,"cuMemGetAddressRange_v2")&&sym(launch,"cuLaunchKernel")&&sym(sync,"cuStreamSynchronize");
 return good;}
 void close(){good=false;checked=false;if(lib){FreeLibrary(lib);lib=nullptr;}}
 Module module(H c,unsigned long long id,int major,int minor){
 H mod=nullptr;const void*image=nullptr;if(major==8&&minor==9)image=groundSm89;else if(major==8&&minor==6)image=groundSm86;
 if(image&&load(&mod,image,0,nullptr,nullptr))mod=nullptr;if(!mod)ck(load(&mod,groundPtx75,0,nullptr,nullptr),"module-ptx");
 Module v;v.ctx=c;v.mod=mod;v.id=id;const char*names[]={"ground_mask","ground_horizontal","ground_output"};
 for(int k=0;k<3;k++){int err=func(&v.k[k],mod,names[k]);if(err){unload(mod);ck(err,"module-functions");}}
 return v;
 }
 bool pointer(const Image&i,H c){DP p=DP(reinterpret_cast<uintptr_t>(i.data));H owner=nullptr;unsigned type=0;if(ptrAttr(&owner,1,p)||ptrAttr(&type,2,p)||owner!=c||type!=2)return false;DP base=0;size_t bytes=0;if(range(&base,&bytes,p)||!bytes)return false;auto off=static_cast<unsigned long long>(std::abs(i.rowBytes))*static_cast<unsigned long long>(i.bounds.h()-1);DP lo=i.rowBytes<0?p-off:p,hi=i.rowBytes<0?p+DP(i.bounds.w())*16:p+off+DP(i.bounds.w())*16;return lo>=base&&hi>=lo&&hi-base<=bytes;}
};
Driver&driver(){static Driver d;return d;}
// The host owns CUDA contexts and may destroy them between render calls. Never
// retain module handles past a synchronized render. Context destruction during
// a render remains the host's responsibility.
struct ScopedModule{Driver&d;Module value;ScopedModule(Driver&driver,H c,unsigned long long id,int ma,int mi):d(driver),value(d.module(c,id,ma,mi)){}~ScopedModule(){if(value.mod)d.unload(value.mod);}ScopedModule(const ScopedModule&)=delete;};
struct Buffer{Driver&d;H stream;DP p=0;bool busy=false;Buffer(Driver&x,H s,size_t n):d(x),stream(s){ck(d.alloc(&p,std::max<size_t>(n,16)),"device-alloc");}~Buffer(){if(busy)d.sync(stream);if(p)d.free(p);}Buffer(const Buffer&)=delete;};
}
GpuResult renderGPU(const Image&src,const Image&dst,Rect win,Settings p,void*stream,bool supplied){
 GpuResult result;auto begin=std::chrono::steady_clock::now();auto&d=driver();
 try{if(!good(src)||!good(dst)||!containsRoD(src)||src.par!=dst.par||src.sx!=dst.sx||src.sy!=dst.sy)throw Error{"geometry",-1};win=intersect(win,intersect(dst.bounds,dst.rod));if(!valid(win)){result.ok=true;result.stage="empty";return result;}p=clean(p);
 if(dst.assoc==Association::Opaque&&(p.mode!=0||src.assoc!=Association::Opaque||win.x1<src.rod.x1||win.y1<src.rod.y1||win.x2>src.rod.x2||win.y2>src.rod.y2))throw Error{"opaque-output",-1};
 std::lock_guard<std::mutex>guard(d.m);if(!d.ready())throw Error{"cuda-driver",-1};H ctx=nullptr;unsigned long long id=0;int dev=0,major=0,minor=0;ck(d.context(&ctx),"context");if(!ctx)throw Error{"no-context",-1};ck(d.ctxId(ctx,&id),"context-id");ck(d.dev(&dev),"device");ck(d.attr(&major,75,dev),"device-major");ck(d.attr(&minor,76,dev),"device-minor");if(major<7||(major==7&&minor<5))throw Error{"compute-capability",-1};if(supplied&&stream){H own=nullptr;ck(d.streamCtx(stream,&own),"stream-context");if(own!=ctx)throw Error{"wrong-stream-context",-1};}
 if(!d.pointer(src,ctx)||!d.pointer(dst,ctx))throw Error{"device-pointer-range",-1};DP srcp=DP(reinterpret_cast<uintptr_t>(src.data)),dstp=DP(reinterpret_cast<uintptr_t>(dst.data));ScopedModule scoped(d,ctx,id,major,minor);auto&mod=scoped.value;auto is=spec(src),os=spec(dst);auto proj=projection(src,p);auto b=blur(dst,p);auto f=outSpec(p);
 auto launch=[&](int k,int w,int h,void**args){ck(d.launch(mod.k[k],unsigned((w+15)/16),unsigned((h+15)/16),1,16,16,1,0,stream,args,nullptr),"ground-kernel");};std::unique_ptr<Buffer>snap;
 if(overlaps(src,dst)){size_t row=size_t(src.bounds.w())*16,h=src.bounds.h();snap=std::make_unique<Buffer>(d,stream,row*h);Copy2D c{};c.srcMemoryType=2;c.dstMemoryType=2;c.srcDevice=srcp;c.dstDevice=snap->p;c.srcPitch=size_t(std::abs(src.rowBytes));c.dstPitch=row;c.WidthInBytes=row;c.Height=h;if(src.rowBytes<0)c.srcDevice=DP(reinterpret_cast<uintptr_t>(src.data+ptrdiff_t(h-1)*src.rowBytes));snap->busy=true;ck(d.copy2d(&c,stream),"alias-device-copy");srcp=snap->p;if(src.rowBytes<0){srcp+=(h-1)*row;is.stride=-static_cast<long long>(row);}else is.stride=static_cast<long long>(row);}
 for(int ty=win.y1;ty<win.y2;ty+=512)for(int tx=win.x1;tx<win.x2;tx+=1024){Rect tile{tx,ty,std::min(tx+1024,win.x2),std::min(ty+512,win.y2)};auto t=box(tile);DP hp=0;std::unique_ptr<Buffer>mask,horiz;
  if(active(p)&&(b.rx||b.ry)){int mw=tile.w()+2*b.rx,mh=tile.h()+2*b.ry;mask=std::make_unique<Buffer>(d,stream,size_t(mw)*mh*4);horiz=std::make_unique<Buffer>(d,stream,size_t(tile.w())*mh*4);mask->busy=true;horiz->busy=true;void*args[]={&srcp,&is,&os,&proj,&t,&b,&mask->p};launch(0,mw,mh,args);void*a[]={&mask->p,&horiz->p,&t,&b};launch(1,tile.w(),mh,a);hp=horiz->p;}
  void*a[]={&srcp,&dstp,&is,&os,&proj,&t,&b,&f,&hp};launch(2,tile.w(),tile.h(),a);ck(d.sync(stream),"ground-stream-sync");if(mask)mask->busy=false;if(horiz)horiz->busy=false;
 }
 if(snap)snap->busy=false;result.ok=true;result.stage="complete";result.wallMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();return result;
 }catch(Error e){result.stage=e.stage;result.code=e.code;return result;}catch(std::bad_alloc&){result.stage="memory";result.code=-1;return result;}catch(...){result.stage="unknown";result.code=-1;return result;}
}
void cleanupGPU(){auto&d=driver();std::lock_guard<std::mutex>g(d.m);d.close();}
}
