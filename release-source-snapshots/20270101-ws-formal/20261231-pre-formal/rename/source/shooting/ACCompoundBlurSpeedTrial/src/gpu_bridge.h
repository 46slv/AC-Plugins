#pragma once
#include "gpu_abi.h"
#include "map_host.h"
#include <mutex>
#include <map>
#include <vector>
#include <string>
#include <limits>
#include <cstddef>
#include <cstdint>
namespace anf::gpu {
using Ptr=uint64_t; using Handle=void*;
static_assert(offsetof(ImgSpec,stride)==40&&offsetof(MapSpec,amountX)==72,"PTX member offsets");
struct Context { Handle handle=nullptr; unsigned long long id=0; int dev=-1,major=0,minor=0; };
struct Stream { Handle handle=nullptr; bool supplied=false; };
struct DeviceImage { Ptr address=0; ImgSpec spec{}; };
struct Span { Ptr begin=0,end=0; bool ok=false; };
struct Result {
    bool ok; const char* stage; int code;
    static Result pass(){return {true,"ok",0};}
    static Result fail(const char*s,int code=-1){return {false,s,code};}
};
// No API in this layer maps a device pointer into a CPU pointer.
struct Driver {
    virtual ~Driver()=default;
    virtual bool ready()=0;
    virtual int current(Context&)=0;
    virtual int streamContext(Handle,Handle&)=0;
    virtual int pointerContext(Ptr,Handle&,int&memoryType)=0;
    virtual int moduleLoad(Handle&,const char*)=0;
    virtual int function(Handle,Handle&,const char*)=0;
    virtual int moduleUnload(Handle)=0;
    virtual int alloc(Ptr&,size_t,Handle)=0;
    virtual int free(Ptr,Handle)=0;
    virtual int launch(Handle,unsigned,unsigned,unsigned,unsigned,Handle,void**)=0;
    virtual int eventCreate(Handle&)=0;
    virtual int eventRecord(Handle,Handle)=0;
    virtual int eventQuery(Handle)=0;
    virtual int eventDestroy(Handle)=0;
    virtual int sync(Handle)=0;
};
inline Span span(DeviceImage a){
    auto&s=a.spec;int64_t w=int64_t(s.x2)-s.x1,h=int64_t(s.y2)-s.y1;
    if(!a.address||w<=0||h<=0||w>16384||h>16384||s.stride%4||a.address%4||s.stride==std::numeric_limits<long long>::min())return {};
    uint64_t width=uint64_t(w)*16, stride=uint64_t(s.stride<0?-s.stride:s.stride);
    if(stride<width||stride>uint64_t(std::numeric_limits<int32_t>::max())||uint64_t(h-1)>UINT64_MAX/std::max<uint64_t>(1,stride))return {};
    uint64_t offset=uint64_t(h-1)*stride,begin=a.address,end=a.address;
    if(s.stride<0){if(begin<offset)return {};begin-=offset;}else{if(end>UINT64_MAX-offset)return {};end+=offset;}
    if(end>UINT64_MAX-width)return {};end+=width;return {begin,end,true};
}
inline bool containsRoD(ImgSpec s){return s.rodx1<s.rodx2&&s.rody1<s.rody2&&s.x1<=s.rodx1&&s.y1<=s.rody1&&s.x2>=s.rodx2&&s.y2>=s.rody2;}
inline bool goodGeometry(ImgSpec s){
    if(!std::isfinite(s.par)||!std::isfinite(s.sx)||!std::isfinite(s.sy)||s.par<.01||s.par>100||s.sx<.01||s.sx>8||s.sy<.01||s.sy>8||s.assoc<0||s.assoc>2)return false;
    // Keep canonical coordinate and lattice casts in representable ranges.
    double m=std::max({std::abs((s.x1+.5)*s.par/s.sx),std::abs((s.x2-.5)*s.par/s.sx),std::abs((s.y1+.5)/s.sy),std::abs((s.y2-.5)/s.sy)});
    return std::isfinite(m)&&m<1000000.;
}
inline DeviceImage fromMetadata(const Image&i){
    return {uint64_t(reinterpret_cast<uintptr_t>(i.data)),{i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,int(i.association),static_cast<long long>(i.rowBytes),i.par,i.scaleX,i.scaleY}};
}
struct Ptx { const char* arch86;const char* arch89; };
class Bridge {
    struct Ticket{Handle event=nullptr;size_t bytes=0;};
    struct Module{
        Context context{};Handle module=nullptr;Handle displacement=nullptr,blurBox=nullptr,blurSoft=nullptr,snapshot=nullptr,satRows=nullptr,satCols=nullptr;
        std::vector<Ticket> tickets;size_t pendingBytes=0;bool poisoned=false;
    };
    Driver& d_; Ptx ptx_; std::mutex mu_;std::map<unsigned long long,Module> cache_;
    static constexpr size_t limitBytes=512ull*1024*1024;
    static constexpr size_t maxPending=64,maxContexts=16;
    static constexpr int CUDA_NOT_READY=600,CUDA_MEMORYTYPE_DEVICE=2;
    bool validPointer(Span sp,Context c){
        for(Ptr p:{sp.begin,sp.end-1}){Handle ctx=nullptr;int mt=0;if(d_.pointerContext(p,ctx,mt)!=0||ctx!=c.handle||mt!=CUDA_MEMORYTYPE_DEVICE)return false;}
        return true;
    }
    Result reap(Module&m){
        for(auto it=m.tickets.begin();it!=m.tickets.end();){
            int r=d_.eventQuery(it->event);
            if(r==0){if(d_.eventDestroy(it->event)!=0){m.poisoned=true;return Result::fail("event destroy");}m.pendingBytes-=it->bytes;it=m.tickets.erase(it);}
            else if(r==CUDA_NOT_READY)++it;
            else{m.poisoned=true;return Result::fail("event query",r);}
        }return Result::pass();
    }
    Result getModule(Context c,Module*&m){
        auto it=cache_.find(c.id);
        if(it!=cache_.end()){m=&it->second;if(m->context.handle!=c.handle||m->context.dev!=c.dev||m->poisoned)return Result::fail("context or failed module");return reap(*m);}
        if(cache_.size()>=maxContexts)return Result::fail("context cache limit");
        // sm_86 / sm_89 are the supported hardware of this trial. Other contexts stay CPU fallback in normal CPU requests.
        const char*ptx=(c.major==8&&c.minor==6)?ptx_.arch86:(c.major==8&&c.minor==9)?ptx_.arch89:nullptr;
        if(!ptx||!*ptx)return Result::fail("unsupported device architecture");
        Module t;t.context=c;t.tickets.reserve(maxPending); // allocate before submitting work
        int st=d_.moduleLoad(t.module,ptx);
        if(st||!t.module)return Result::fail("PTX JIT",st);
        for(auto pair:{std::pair<Handle*,const char*>{&t.displacement,"aem_displace"},{&t.blurBox,"aem_blur_box"},{&t.blurSoft,"aem_blur_soft"},{&t.snapshot,"aem_snapshot"},{&t.satRows,"aem_sat_rows"},{&t.satCols,"aem_sat_cols"}}){
            st=d_.function(t.module,*pair.first,pair.second);
            if(st||!*pair.first){d_.moduleUnload(t.module);return Result::fail("kernel function",st);}
        }
        try{m=&cache_.emplace(c.id,std::move(t)).first->second;}catch(...){d_.moduleUnload(t.module);throw;}
        return Result::pass();
    }
public:
    explicit Bridge(Driver& d,Ptx p):d_(d),ptx_(p){}
    Result render(const DeviceImage* source,const DeviceImage* map,DeviceImage dest,Rect win,MapSettings p,Stream stream){
        std::lock_guard<std::mutex> lock(mu_);
        if(!d_.ready())return Result::fail("CUDA driver/stream allocator unavailable");
        Context c;int st=d_.current(c);if(st||!c.handle||!c.id)return Result::fail("no current host context",st);
        if(stream.supplied&&stream.handle){Handle ctx=nullptr;st=d_.streamContext(stream.handle,ctx);if(st||ctx!=c.handle)return Result::fail("stream/context mismatch",st);}
        Span dstSpan=span(dest);if(!dstSpan.ok||!goodGeometry(dest.spec)||!validPointer(dstSpan,c))return Result::fail("output device buffer/geometry");
        if(!source)return Result::fail("source missing");
        DeviceImage src=*source;Span srcSpan=span(src);
        if(!srcSpan.ok||!goodGeometry(src.spec)||!containsRoD(src.spec)||!validPointer(srcSpan,c))return Result::fail("source device buffer/geometry");
        win=intersect(win,{dest.spec.x1,dest.spec.y1,dest.spec.x2,dest.spec.y2});if(!valid(win))return Result::pass();
        MapSpec work=mapSpec(p,win,map!=nullptr);
        bool identity=identityMap(work);
        DeviceImage mp{};Span mapSpan{};
        if(!identity){
            if(!map)return Result::fail("required map missing");
            mp=*map;mapSpan=span(mp);if(!mapSpan.ok||!goodGeometry(mp.spec)||!containsRoD(mp.spec)||!validPointer(mapSpan,c))return Result::fail("map device buffer/geometry");
        }
        bool srcAlias=srcSpan.begin<dstSpan.end&&dstSpan.begin<srcSpan.end;
        bool mapAlias=!identity&&mapSpan.begin<dstSpan.end&&dstSpan.begin<mapSpan.end;
        auto snapSize=[](DeviceImage x){return size_t(int64_t(x.spec.x2)-x.spec.x1)*size_t(int64_t(x.spec.y2)-x.spec.y1)*16;};
        size_t srcBytes=srcAlias?snapSize(src):0,mapBytes=mapAlias?snapSize(mp):0,satBytes=0;
        if(!identity&&work.mode==1){uint64_t count=uint64_t(src.spec.rodx2-src.spec.rodx1+1)*uint64_t(src.spec.rody2-src.spec.rody1+1);if(count>limitBytes/sizeof(DSum))return Result::fail("integral image limit");satBytes=size_t(count)*sizeof(DSum);}
        if(srcBytes>limitBytes||mapBytes>limitBytes-srcBytes||satBytes>limitBytes-srcBytes-mapBytes)return Result::fail("scratch limit");
        size_t reserved=srcBytes+mapBytes+satBytes;
        Module*m=nullptr;auto res=getModule(c,m);if(!res.ok)return res;
        if(m->tickets.size()>=maxPending||reserved>limitBytes-m->pendingBytes)return Result::fail("pending scratch limit");
        Handle fence=nullptr;
        if(stream.supplied){st=d_.eventCreate(fence);if(st||!fence)return Result::fail("event create",st);}
        Ptr snapSrc=0,snapMap=0,sat=0;bool didWork=false;Result result=Result::pass();
        auto fail=[&](const char*where,int code){if(result.ok)result=Result::fail(where,code);};
        auto launch=[&](Handle fn,unsigned gx,unsigned gy,unsigned bx,unsigned by,void**args,const char*stage){
            int code=d_.launch(fn,gx,gy,bx,by,stream.handle,args);didWork=true;if(code)fail(stage,code);
        };
        auto snapshot=[&](DeviceImage& im,Ptr&temp,size_t n,const char*label){
            st=d_.alloc(temp,n,stream.handle);didWork=true;if(st||!temp)fail(label,st);
            if(result.ok){ImgSpec unpack=im.spec;unpack.stride=(int64_t(im.spec.x2)-im.spec.x1)*16;
                void*args[]={&im.address,&temp,&im.spec,&unpack};
                launch(m->snapshot,unsigned((im.spec.x2-im.spec.x1+15)/16),unsigned((im.spec.y2-im.spec.y1+15)/16),16,16,args,"snapshot launch");
                if(result.ok){im.address=temp;im.spec=unpack;}
            }
        };
        if(srcAlias)snapshot(src,snapSrc,srcBytes,"source snapshot allocation");
        if(mapAlias&&result.ok)snapshot(mp,snapMap,mapBytes,"map snapshot allocation");
        if(satBytes&&result.ok){
            st=d_.alloc(sat,satBytes,stream.handle);didWork=true;if(st||!sat)fail("integral allocation",st);
            if(result.ok){void*args[]={&src.address,&sat,&src.spec};launch(m->satRows,1,unsigned(src.spec.rody2-src.spec.rody1),128,1,args,"integral row scan");}
            if(result.ok){void*args[]={&sat,&src.spec};launch(m->satCols,unsigned((src.spec.rodx2-src.spec.rodx1+1+127)/128),1,128,1,args,"integral column scan");}
        }
        if(result.ok){
            void*args[]={&src.address,&mp.address,&dest.address,&sat,&src.spec,&mp.spec,&dest.spec,&work};
            launch(work.mode?(work.quality?m->blurSoft:m->blurBox):m->displacement,unsigned((win.w()+15)/16),unsigned((win.h()+15)/16),16,16,args,"image launch");
        }
        for(Ptr temp:{sat,snapMap,snapSrc})if(temp){int code=d_.free(temp,stream.handle);if(code){m->poisoned=true;fail("stream free",code);}}
        if(stream.supplied){
            if(didWork){st=d_.eventRecord(fence,stream.handle);if(st){m->poisoned=true;fail("event record",st);}
                else{m->tickets.push_back({fence,reserved});m->pendingBytes+=reserved;fence=nullptr;}}
            if(fence){st=d_.eventDestroy(fence);if(st){m->poisoned=true;fail("event destroy",st);}}
        }else if(didWork){st=d_.sync(stream.handle);if(st){m->poisoned=true;fail("default stream synchronize",st);}}
        return result;
    }
    // Unload only a module in its owning CURRENT context with known completed events.
    // No context switch/no device synchronize. If context no longer exists, its CUDA-owned resources are reclaimed by its owner.
    void cleanupCurrent(){
        std::lock_guard<std::mutex> lock(mu_);if(!d_.ready())return;
        Context c;if(d_.current(c)||!c.handle||!c.id)return;
        auto it=cache_.find(c.id);if(it==cache_.end()||it->second.context.handle!=c.handle)return;
        Module&m=it->second;if(m.poisoned)return;
        auto res=reap(m);if(!res.ok||!m.tickets.empty())return;
        if(d_.moduleUnload(m.module)==0)cache_.erase(it);
    }
};
} // namespace anf::gpu
