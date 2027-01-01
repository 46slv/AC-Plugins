#pragma once
#include "gpu_bridge.h"
#include <map>
#include <set>
#include <string>
#include <vector>
#include <cstring>
namespace mockgpu {
using namespace anf::gpu;
struct Call{std::string name;Handle stream=nullptr;Ptr a=0,b=0;size_t bytes=0;};
struct Fake final:Driver{
    std::vector<Call> calls;Context ctx{reinterpret_cast<void*>(0x1001),1,0,8,6};
    bool available=true,noContext=false,complete=true,badPointer=false,badStream=false;
    std::string failStage;int failNth=1,seen=0;uint64_t next=0x200000000000ull;uintptr_t handle=0x8000;
    std::map<Handle,std::string> funcs;std::map<Ptr,size_t> allocations;
    std::set<Handle> events;std::map<Handle,bool> recorded;int loads=0,unloads=0;
    NoiseSpec gridSpec{};WorkSpec work{};ImgSpec inSpec{},outSpec{}; Ptr input=0,output=0;
    static constexpr Ptr sourceBase=0x100000000000ull,destBase=0x100004000000ull;
    bool fail(std::string s){if(failStage==s&&++seen==failNth)return true;return false;}
    void log(std::string s,Handle stream=nullptr,Ptr a=0,Ptr b=0,size_t n=0){calls.push_back({s,stream,a,b,n});}
    int count(const std::string&s)const{int k=0;for(auto&c:calls)if(c.name==s)k++;return k;}
    bool allStream(Handle h)const{for(auto&c:calls)if(c.name=="alloc"||c.name=="free"||c.name.rfind("anf_",0)==0||c.name=="record"||c.name=="sync")if(c.stream!=h)return false;return true;}
    bool ready()override{return available;}
    int current(Context&c)override{log("context");c=noContext?Context{}:ctx;return 0;}
    int streamContext(Handle,Handle&c)override{log("streamContext");c=badStream?reinterpret_cast<void*>(0x2222):ctx.handle;return 0;}
    int pointerContext(Ptr p,Handle&c,int&mt)override{log("pointer",nullptr,p);c=ctx.handle;mt=(!badPointer&&p>=sourceBase&&p<sourceBase+0x100000000ull)?2:1;return 0;}
    int moduleLoad(Handle&m,const char*)override{log("moduleLoad");if(fail("moduleLoad"))return 218;m=reinterpret_cast<void*>(++handle);loads++;return 0;}
    int function(Handle,Handle&f,const char*n)override{log("function");if(fail("function"))return 500;f=reinterpret_cast<void*>(++handle);funcs[f]=n;return 0;}
    int moduleUnload(Handle)override{log("unload");if(fail("unload"))return 1;unloads++;return 0;}
    int alloc(Ptr&p,size_t n,Handle s)override{log("alloc",s,0,0,n);if(fail("alloc"))return 2;p=next;next+=(n+255)&~255ull;allocations[p]=n;return 0;}
    int free(Ptr p,Handle s)override{log("free",s,p);if(fail("free"))return 999;if(!allocations.erase(p))return 1;return 0;}
    int launch(Handle f,unsigned gx,unsigned gy,unsigned bx,unsigned by,Handle s,void**a)override{
        std::string fn=funcs[f];log(fn,s,0,0,size_t(gx)*gy*bx*by);
        if(fn=="anf_grid"){gridSpec=*static_cast<NoiseSpec*>(a[1]);}
        else if(fn=="anf_noise"||fn=="anf_warp"){input=*static_cast<Ptr*>(a[0]);output=*static_cast<Ptr*>(a[1]);inSpec=*static_cast<ImgSpec*>(a[3]);outSpec=*static_cast<ImgSpec*>(a[4]);gridSpec=*static_cast<NoiseSpec*>(a[5]);work=*static_cast<WorkSpec*>(a[6]);}
        else if(fn=="anf_copy"){input=*static_cast<Ptr*>(a[0]);output=*static_cast<Ptr*>(a[1]);inSpec=*static_cast<ImgSpec*>(a[2]);outSpec=*static_cast<ImgSpec*>(a[3]);work=*static_cast<WorkSpec*>(a[4]);}
        if(fail(fn))return 719;return 0;
    }
    int eventCreate(Handle&e)override{log("eventCreate");if(fail("eventCreate"))return 2;e=reinterpret_cast<void*>(++handle);events.insert(e);recorded[e]=false;return 0;}
    int eventRecord(Handle e,Handle s)override{log("record",s);if(fail("record"))return 1;if(!events.count(e))return 400;recorded[e]=true;return 0;}
    int eventQuery(Handle e)override{log("query");if(fail("query"))return 999;if(!events.count(e))return 400;return complete?0:600;}
    int eventDestroy(Handle e)override{log("eventDestroy");if(fail("eventDestroy"))return 1;return events.erase(e)?0:400;}
    int sync(Handle s)override{log("sync",s);return fail("sync")?999:0;}
};
inline DeviceImage image(uint64_t address,bool negative=false,int origin=-17){
    ImgSpec s{origin,9,origin+193,9+77,origin,9,origin+193,86,0,193*16+4,1.5,.75,.5};
    if(negative){address+=uint64_t(76)*s.stride;s.stride=-s.stride;}return {address,s};
}
} // namespace mockgpu
