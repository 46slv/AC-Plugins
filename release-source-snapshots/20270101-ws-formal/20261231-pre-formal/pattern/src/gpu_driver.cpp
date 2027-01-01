#include "gpu_driver.h"
#include "embedded_ptx.h"
#include <cstdio>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define API __stdcall
#else
#include <dlfcn.h>
#define API
#endif
namespace anf::gpu {
namespace {
using R=int;
template<typename... A> using Fn=R(API*)(A...);
class CudaDriver final:public Driver{
    void* lib_=nullptr;bool ok_=false;std::once_flag once_;
    Fn<Handle*> ctxCurrent=nullptr;
    Fn<Handle,unsigned long long*> ctxId=nullptr;
    Fn<int*> ctxDevice=nullptr;
    Fn<int*,int,int> devAttr=nullptr;
    Fn<Handle,Handle*> streamCtx=nullptr;
    Fn<void*,int,Ptr> ptrAttr=nullptr;
    Fn<Handle*,const void*,unsigned,int*,void**> modLoad=nullptr;
    Fn<Handle*,Handle,const char*> modFunction=nullptr;
    Fn<Handle> modUnload=nullptr;
    Fn<Ptr*,size_t,Handle> allocAsync=nullptr;
    Fn<Ptr,Handle> freeAsync=nullptr;
    Fn<Handle,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,Handle,void**,void**> launchKernel=nullptr;
    Fn<Handle*,unsigned> evCreate=nullptr;
    Fn<Handle,Handle> evRecord=nullptr;
    Fn<Handle> evQuery=nullptr,evDestroy=nullptr,streamSync=nullptr;
    template<typename T>bool sym(T&f,const char*n){
#ifdef _WIN32
        f=reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(lib_),n));
#else
        f=reinterpret_cast<T>(dlsym(lib_,n));
#endif
        return f!=nullptr;
    }
    void init(){
#ifdef _WIN32
        // System DLL only; no current-directory/host arbitrary DLL search.
        lib_=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
        lib_=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
        if(!lib_)return;
        ok_=sym(ctxCurrent,"cuCtxGetCurrent")&&sym(ctxId,"cuCtxGetId")&&sym(ctxDevice,"cuCtxGetDevice")&&sym(devAttr,"cuDeviceGetAttribute")&&sym(streamCtx,"cuStreamGetCtx")&&sym(ptrAttr,"cuPointerGetAttribute")&&sym(modLoad,"cuModuleLoadDataEx")&&sym(modFunction,"cuModuleGetFunction")&&sym(modUnload,"cuModuleUnload")&&sym(allocAsync,"cuMemAllocAsync")&&sym(freeAsync,"cuMemFreeAsync")&&sym(launchKernel,"cuLaunchKernel")&&sym(evCreate,"cuEventCreate")&&sym(evRecord,"cuEventRecord")&&sym(evQuery,"cuEventQuery")&&sym(evDestroy,"cuEventDestroy_v2")&&sym(streamSync,"cuStreamSynchronize");
    }
public:
    bool ready()override{std::call_once(once_,[&]{init();});return ok_;}
    int current(Context&c)override{int r;if((r=ctxCurrent(&c.handle))||!c.handle)return r?r:-1;
        if((r=ctxId(c.handle,&c.id))||(r=ctxDevice(&c.dev))||(r=devAttr(&c.major,75,c.dev))||(r=devAttr(&c.minor,76,c.dev)))return r;
        int pool=0;if((r=devAttr(&pool,115,c.dev))||!pool)return r?r:-1; // MEMORY_POOLS_SUPPORTED (CUDA Driver enum)
        return 0;}
    int streamContext(Handle s,Handle&c)override{return streamCtx(s,&c);}
    int pointerContext(Ptr p,Handle&c,int&mt)override{int r=ptrAttr(&c,1,p);return r?r:ptrAttr(&mt,2,p);}
    int moduleLoad(Handle&m,const char*p)override{return modLoad(&m,p,0,nullptr,nullptr);}
    int function(Handle m,Handle&fn,const char*n)override{return modFunction(&fn,m,n);}
    int moduleUnload(Handle m)override{return modUnload(m);}
    int alloc(Ptr&p,size_t n,Handle s)override{return allocAsync(&p,n,s);}
    int free(Ptr p,Handle s)override{return freeAsync(p,s);}
    int launch(Handle f,unsigned gx,unsigned gy,unsigned bx,unsigned by,Handle s,void**args)override{return launchKernel(f,gx,gy,1,bx,by,1,0,s,args,nullptr);}
    int eventCreate(Handle&e)override{return evCreate(&e,2);}
    int eventRecord(Handle e,Handle s)override{return evRecord(e,s);}
    int eventQuery(Handle e)override{return evQuery(e);}
    int eventDestroy(Handle e)override{return evDestroy(e);}
    int sync(Handle s)override{return streamSync(s);}
};
}
Driver& systemDriver(){static CudaDriver* d=new CudaDriver;return *d;}
Bridge& bridge(){static Bridge*b=new Bridge(systemDriver(),{ptx86,ptx89});return *b;}
}
