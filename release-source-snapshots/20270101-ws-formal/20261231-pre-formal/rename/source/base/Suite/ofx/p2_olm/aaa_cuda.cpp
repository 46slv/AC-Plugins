#include "aaa_cuda.h"
#include "aaa_cuda_kernels.h"
#ifdef _WIN32
#include "aaa_cuda_sm86.h"
#include <windows.h>
#endif
#include "ofx_cuda_runtime.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include <mutex>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace celrestore::gpu {
namespace cu=animecomp::ofx::cuda;
namespace {
// Optional host-wall stage trace. No extra device synchronizations; unset by default.
enum Stage { Validate, Context, Module, Slot, PreAlloc, Prepare, ScanAlloc, Scan,
             StatusWait, RecordsWait, PaletteCPU, PostAlloc, PaletteUpload, Classify,
             Compose, FinalWait, StageCount };
struct Profile {
    const char* path=std::getenv("AC_AAA_STAGE_TRACE");
    double frame=-1; int w=0,h=0;
    bool ok=false; const char* module="runtime"; unsigned count=0;
    using Clock=std::chrono::steady_clock;
    Clock::time_point started{},last{};
    std::array<double,StageCount> ms{};
    Profile(double t,int width,int height):frame(t),w(width),h(height){
        if(path&&*path)started=last=Clock::now();else path=nullptr;
    }
    void mark(Stage s) {
        if(path){auto now=Clock::now();ms[s]+=std::chrono::duration<double,std::milli>(now-last).count();last=now;}
    }
    ~Profile(){
        if(!path)return;
        double total=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
        static std::mutex mu;std::lock_guard<std::mutex> guard(mu);
        if(FILE* f=std::fopen(path,"ab")){
            std::fprintf(f,"%.6f,%d,%d,%s,%d,%u,%.6f",frame,w,h,module,ok?1:0,count,total);
            for(double v:ms)std::fprintf(f,",%.6f",v);
            std::fputc('\n',f);std::fclose(f);
        }
    }
};
struct Candidate { Color c; unsigned pos,flags; };
static_assert(sizeof(Color)==16 && sizeof(Candidate)==24);
constexpr unsigned kRecordLimit=1048576;
constexpr size_t kMaxGpuPixels=16777216;
constexpr int kMaxGpuPalette=256;
#ifdef _WIN32
// The emitted binary is derived exclusively from the kernel string below.
// Compilation fails rather than silently retaining stale device instructions
// if that string changes without regenerating the embedded cubin.
constexpr unsigned long long kernel_fnv(const char* p){
    unsigned long long h=14695981039346656037ULL;
    while(*p){h^=static_cast<unsigned char>(*p++);h*=1099511628211ULL;}
    return h;
}
static_assert(kernel_fnv(kAAAKernels)==kAAA_sm86_source_fnv,
              "AAA kernel changed; regenerate aaa_cuda_sm86.h");
// Borrow only the host CUDA context. No context creation, no environment or
// clock manipulation, no driver setup changes. Only exact SM86 is selected.
// Other devices or any failed module load retain the qualified NVRTC path.
cu::CompiledModule* embedded_module(void* ctx,int dev,bool& first) {
    using Attribute=int(__stdcall*)(int*,int,int);
    using Load=int(__stdcall*)(void**,const void*,unsigned,int*,void**);
    using Function=int(__stdcall*)(void**,void*,const char*);
    using Unload=int(__stdcall*)(void*);
    HMODULE h=GetModuleHandleW(L"nvcuda.dll");
    if(!h)return nullptr;
    auto attr=reinterpret_cast<Attribute>(GetProcAddress(h,"cuDeviceGetAttribute"));
    if(!attr)return nullptr;
    int maj=0,min=0;
    if(attr(&maj,75,dev)!=0||attr(&min,76,dev)!=0||maj!=8||min!=6)return nullptr;
    // Bounded by the caller's 4 context/stream slots; exit-safe exactly as the
    // shared runtime. A failed load remains a cached failure (then NVRTC).
    static auto* cache=new std::map<std::pair<void*,int>,cu::CompiledModule>();
    static auto* mu=new std::mutex;
    std::lock_guard<std::mutex> guard(*mu);
    auto key=std::make_pair(ctx,dev);
    auto it=cache->find(key);
    if(it!=cache->end()){first=false;return it->second.ok?&it->second:nullptr;}
    first=true;
    auto& entry=(*cache)[key];
    auto load=reinterpret_cast<Load>(GetProcAddress(h,"cuModuleLoadDataEx"));
    auto fn=reinterpret_cast<Function>(GetProcAddress(h,"cuModuleGetFunction"));
    auto unload=reinterpret_cast<Unload>(GetProcAddress(h,"cuModuleUnload"));
    if(!load||!fn||!unload)return nullptr;
    void* module=nullptr;
    if(load(&module,kAAA_sm86_cubin,0,nullptr,nullptr)!=0||!module)return nullptr;
    for(const char* name:{"prepare","scanFlags","collect","classify","compose"}){
        void* func=nullptr;
        if(fn(&func,module,name)!=0||!func){entry.funcs.clear();(void)unload(module);return nullptr;}
        entry.funcs.push_back(func);
    }
    entry.module=module;entry.ok=true;return &entry;
}
#endif
// Within the existing bounded per-context/per-stream scratch cache, group
// buffers by lifetime. Two allocations rather than up to seven. A no-palette
// pass never allocates the classifier plane. Align each subrange well beyond
// CUDA vector-load requirements. N<=16M bounds the total below 512MiB.
struct ScratchPlan {
    size_t bytes=0;
    size_t add(size_t size){
        const size_t off=(bytes+255u)&~size_t(255u);
        bytes=off+size;return off;
    }
};
void* at_offset(void* base,size_t offset) {
    return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(base)+offset);
}
bool finite(Color c){return std::isfinite(c.r)&&std::isfinite(c.g)&&std::isfinite(c.b)&&std::isfinite(c.a);}
float clean(float v){return std::isfinite(v)?v:0;}
bool approx(Color a,Color b,float t){return std::fabs(a.r-b.r)<=t&&std::fabs(a.g-b.g)<=t&&std::fabs(a.b-b.b)<=t&&std::fabs(a.a-b.a)<=t;}
void append_unique(std::vector<Color>& dst,Color c,int cap,float tol) {
    if((int)dst.size()>=cap)return;
    for(Color e:dst)if(approx(c,e,tol))return;
    c.a=1;dst.push_back(c);
}
struct ThinEntry {Color color;unsigned count;unsigned first;};
bool auto_colors(std::vector<Candidate>& records,const Params& p,std::vector<Color>& out){
    std::sort(records.begin(),records.end(),[](const auto& a,const auto& b){return a.pos<b.pos;});
    float tol=std::max(.0002f,p.autoColorTolerance);
    std::vector<Color> autos;
    // Uniform scan results are sorted by original pixel position. Exact
    // duplicate candidate elimination is safe with monotonic palette dedupe.
    for(const auto& r:records){
        if(!(r.flags&1))continue;
        append_unique(autos,r.c,p.maxAutoColors,tol);
        if((int)autos.size()+(int)out.size()>kMaxGpuPalette)return false;
    }
    if(p.thinLineAutoColors && (int)autos.size()<p.maxAutoColors){
        // CPU's per-band limit is 8192 exact colors. With >=8192 total
        // unique colors we cannot infer that no band discarded any entries;
        // defer to the CPU rather than approximate its histogram.
        std::map<std::array<uint32_t,3>,ThinEntry> lines;
        for(const auto& r:records){
            if(!(r.flags&2))continue;
            std::array<uint32_t,3> key{};std::memcpy(key.data(),&r.c,12);
            auto it=lines.find(key);
            if(it==lines.end()){
                if(lines.size()>=8192)return false;
                lines.emplace(key,ThinEntry{r.c,1,r.pos});
            }else ++it->second.count;
        }
        std::vector<ThinEntry> ranks;
        for(const auto& e:lines)ranks.push_back(e.second);
        std::sort(ranks.begin(),ranks.end(),[](auto a,auto b){
            return a.count!=b.count?a.count>b.count:a.first<b.first;
        });
        int added=0;
        float thinTol=std::max(.05f,p.autoColorTolerance);
        for(auto e:ranks){
            if(added>=8||(int)autos.size()>=p.maxAutoColors)break;
            auto before=autos.size();append_unique(autos,e.color,p.maxAutoColors,thinTol);
            added+=(autos.size()!=before);
        }
    }
    if(autos.size()+out.size()>kMaxGpuPalette)return false;
    out.insert(out.end(),autos.begin(),autos.end());
    return true;
}
int bpp(BitDepth d){return d==BitDepth::F32?16:(d==BitDepth::U16?8:4);}
// Conservative bounding address intervals include row padding; overlapping
// source/output must stage the source before any device write. Otherwise a
// failure after partial composition could leave the CPU fallback reading
// modified input. Signed pitch and numeric pointer arithmetic are checked.
bool address_range(const Image& im,uintptr_t& lo,uintptr_t& hi) {
    if(!im.ptr||im.width<=0||im.height<=0)return false;
    const uintptr_t base=reinterpret_cast<uintptr_t>(im.ptr);
    const int64_t last=int64_t(im.height-1)*im.rowBytes;
    const uint64_t below=last<0?uint64_t(-last):0,above=last>0?uint64_t(last):0;
    const uint64_t bytes=uint64_t(im.width)*bpp(im.depth);
    const uintptr_t max=(std::numeric_limits<uintptr_t>::max)();
    if(below>base || above>uint64_t(max-base) || bytes>uint64_t(max-base)-above)return false;
    lo=base-static_cast<uintptr_t>(below);
    hi=base+static_cast<uintptr_t>(above)+static_cast<uintptr_t>(bytes);
    return true;
}
bool valid(const Image& im){
    if(!im.ptr||im.width<=0||im.height<=0)return false;
    int64_t rb=im.rowBytes;if(rb<0)rb=-rb;uintptr_t lo=0,hi=0;
    return rb>=int64_t(im.width)*bpp(im.depth) && int64_t(im.width)*im.height<=INT32_MAX &&
           int64_t(im.x1)+im.width<=INT32_MAX && int64_t(im.y1)+im.height<=INT32_MAX &&
           address_range(im,lo,hi);
}
bool overlaps(const Image& src,const Image& dst) {
    uintptr_t sl=0,sh=0,dl=0,dh=0;
    if(!address_range(src,sl,sh)||!address_range(dst,dl,dh))return true;
    return sl<dh && dl<sh;
}
Window crop(const Image& src,const Image& dst,Window rw){
    return {std::max({src.x1,dst.x1,rw.x1}),std::max({src.y1,dst.y1,rw.y1}),
        std::min({src.x1+src.width,dst.x1+dst.width,rw.x2}),std::min({src.y1+src.height,dst.y1+dst.height,rw.y2})};
}
// The shared runtime caches scratch by context/stream. Bound the AAA-specific
// new keys since other plugins and global cache ownership are out of scope.
bool known_slot(void* ctx,void* stream){
    static std::mutex mu;
    static std::set<std::pair<uintptr_t,uintptr_t>> slots;
    std::lock_guard<std::mutex> lock(mu);
    auto key=std::make_pair(reinterpret_cast<uintptr_t>(ctx),reinterpret_cast<uintptr_t>(stream));
    if(slots.count(key))return true;
    if(slots.size()>=4)return false;
    slots.insert(key);return true;
}
const char* row(const Image& im,int y){return static_cast<const char*>(im.ptr)+(ptrdiff_t)y*im.rowBytes;}
float read(const char* p,BitDepth d,int c){
    if(d==BitDepth::F32){float v;std::memcpy(&v,p+c*4,4);return v;}
    if(d==BitDepth::U16){uint16_t v;std::memcpy(&v,p+c*2,2);return v/65535.f;}
    return (unsigned char)p[c]/255.f;
}
void write(char* p,BitDepth d,int c,float value){
    float v=clean(value);
    if(d==BitDepth::F32){std::memcpy(p+c*4,&v,4);return;}
    v=std::max(0.f,std::min(1.f,v));
    if(d==BitDepth::U16){uint16_t u=(uint16_t)std::lround((double)v*65535.0);std::memcpy(p+c*2,&u,2);}
    else p[c]=(char)(unsigned char)std::lround((double)v*255.0);
}
}
bool available(){return cu::is_available();}
bool render(void* stream,const Image& src,const Image& dst,Window rw,const Params& p,float strength,double frameTime){
    Profile prof(frameTime,src.width,src.height);
    // GPU optimization only for the new line-preservation + blend-gate behavior.
    // Legacy, mixed/integer depth, fractional strength, exotic geometry or
    // unsupported palette size use the unchanged CPU algorithm via safe staging.
    if(!valid(src)||!valid(dst))return false;
    if(src.depth!=BitDepth::F32||dst.depth!=BitDepth::F32||strength!=1.0f||
       !p.blendGate||!p.linePreserve||p.colors.size()>kMaxGpuPalette||
       src.rowBytes%16||dst.rowBytes%16||
       reinterpret_cast<uintptr_t>(src.ptr)%16||reinterpret_cast<uintptr_t>(dst.ptr)%16)
        return false;
    Window w=crop(src,dst,rw);
    if(w.x2<=w.x1||w.y2<=w.y1){prof.ok=true;return true;}
    if(overlaps(src,dst))return false;
    int cols=w.x2-w.x1,rows=w.y2-w.y1;
    int W=src.width,H=src.height;size_t N=(size_t)W*H;if(N>kMaxGpuPixels)return false;
    prof.mark(Validate);
    void* ctx=nullptr;int dev=-1;if(!cu::get_current_ctx_and_dev(ctx,dev)||!known_slot(ctx,stream))return false;
    prof.mark(Context);
    cu::CompiledModule* mod=nullptr;
#ifdef _WIN32
    bool first=false;
    mod=embedded_module(ctx,dev,first);
    if(mod)prof.module=first?"sm86-cubin-load":"sm86-cubin-hit";
#endif
    if(!mod){
        prof.module="nvrtc-fallback";
        mod=cu::get_or_compile(ctx,dev,"aaa_item219_line_preserve_gpu_v2",kAAAKernels,
            {"prepare","scanFlags","collect","classify","compose"});
    }
    prof.mark(Module);
    if(!mod||!mod->ok)return false;
    auto* slot=cu::get_scratch_slot(ctx,stream,"aaa_item219_line_preserve_gpu_slab_v3");if(!slot)return false;
    std::lock_guard<std::recursive_mutex> lock(slot->mutex);
    prof.mark(Slot);
    ScratchPlan prePlan;
    const size_t rgbaOff=prePlan.add(N*16);
    const size_t statusOff=prePlan.add(8);
    size_t flagsOff=0,recOff=0;unsigned cap=0;
    if(p.useAutoColors){
        cap=(unsigned)std::min<size_t>(N,kRecordLimit);
        flagsOff=prePlan.add(N);recOff=prePlan.add((size_t)cap*sizeof(Candidate));
    }
    void* preBase=cu::ensure_bytes(*slot,stream,0,prePlan.bytes);
    if(!preBase)return false;
    void* rgba=at_offset(preBase,rgbaOff);
    void* status=at_offset(preBase,statusOff);
    if(!cu::memset_d32_async(status,0,2,stream))return false;
    prof.mark(PreAlloc);
    auto launch=[&](int k,int width,int height,void** arg){
       return cu::launch(mod->funcs[k],(unsigned)((width+31)/32),(unsigned)((height+7)/8),1,32,8,1,stream,arg);
    };
    void* sb=src.ptr;int rb=src.rowBytes,pre=src.premult;
    void* prep[]={&sb,&rb,&W,&H,&pre,&rgba,&status};
    if(!launch(0,W,H,prep))return false;
    std::vector<Color> pal=p.colors;for(auto& c:pal){c.a=1;if(!finite(c))return false;}
    prof.mark(Prepare);
    if(p.useAutoColors){
        void* flags=at_offset(preBase,flagsOff);
        void* rec=at_offset(preBase,recOff);
        prof.mark(ScanAlloc);
        float tol=p.autoColorTolerance;int thin=p.thinLineAutoColors;
        void* scan[]={&rgba,&W,&H,&tol,&thin,&flags};
        if(!launch(1,W,H,scan))return false;
        void* gather[]={&rgba,&W,&H,&flags,&rec,&cap,&status};
        if(!launch(2,W,H,gather))return false;
        prof.mark(Scan);
        unsigned result[2]={};
        if(!cu::memcpy_dtoh_sync(result,status,sizeof result,stream)||result[1]||result[0]>cap)return false;
        prof.count=result[0];prof.mark(StatusWait);
        std::vector<Candidate> cand(result[0]);
        if(!cand.empty()&&!cu::memcpy_dtoh_sync(cand.data(),rec,cand.size()*sizeof(Candidate),stream))return false;
        prof.mark(RecordsWait);
        if(!auto_colors(cand,p,pal))return false;
        prof.mark(PaletteCPU);
    }else{
        unsigned result[2]={};
        if(!cu::memcpy_dtoh_sync(result,status,sizeof result,stream)||result[1])return false;
        prof.mark(StatusWait);
    }
    int n=(int)pal.size();int pass=n==0||(n==1&&pal[0].r==0&&pal[0].g==0&&pal[0].b==0);
    void* dpal=nullptr;void* A=nullptr;void* nearA=nullptr;
    if(!pass){
        ScratchPlan postPlan;
        const size_t dpalOff=postPlan.add(kMaxGpuPalette*sizeof(Color));
        const size_t aOff=postPlan.add(N*4), nearOff=postPlan.add(N*4);
        void* postBase=cu::ensure_bytes(*slot,stream,1,postPlan.bytes);
        if(!postBase)return false;
        dpal=at_offset(postBase,dpalOff);A=at_offset(postBase,aOff);nearA=at_offset(postBase,nearOff);
        prof.mark(PostAlloc);
        if(!cu::memcpy_htod_sync(dpal,pal.data(),pal.size()*sizeof(Color),stream))return false;
        prof.mark(PaletteUpload);
        float tol=p.autoColorTolerance;int autoColor=p.useAutoColors;
        void* classify[]={&rgba,&W,&H,&dpal,&n,&tol,&autoColor,&A,&nearA};
        if(!launch(3,W,H,classify))return false;
        prof.mark(Classify);
    }
    void* db=dst.ptr;int drb=dst.rowBytes,dx=dst.x1,dy=dst.y1,sx=src.x1,sy=src.y1;
    int dstPre=dst.premult,thin=p.thinLineProtection,hard=p.hardenAlpha;float threshold=p.alphaThreshold;
    void* comp[]={&rgba,&W,&H,&dpal,&n,&A,&nearA,&db,&drb,&dx,&dy,&sx,&sy,
        &w.x1,&w.y1,&cols,&rows,&dstPre,&thin,&hard,&threshold,&pass};
    if(!launch(4,cols,rows,comp))return false;
    prof.mark(Compose);
    prof.ok=cu::stream_synchronize(stream);
    prof.mark(FinalWait);
    return prof.ok;
}
bool device_cpu_fallback(void* stream,const Image& src,const Image& dst,Window rw,const Params& params,float strength){
    if(!valid(src)||!valid(dst))return false;
    try{
      if(!cu::stream_synchronize(stream))return false;
      Window w=crop(src,dst,rw);
      if(w.x2<=w.x1||w.y2<=w.y1)return true;
      int cols=w.x2-w.x1,rows=w.y2-w.y1;
      int W=src.width,H=src.height;size_t N=(size_t)W*H;
      if(N>16777216)return false;
      int sbpp=bpp(src.depth),dbpp=bpp(dst.depth);size_t sourceRow=(size_t)W*sbpp;
      std::vector<char> raw(sourceRow*(size_t)H);
      if(src.rowBytes==int(sourceRow)){
        if(!cu::memcpy_dtoh_sync(raw.data(),src.ptr,raw.size(),stream))return false;
      }else for(int y=0;y<H;++y)if(!cu::memcpy_dtoh_sync(raw.data()+y*sourceRow,row(src,y),sourceRow,stream))return false;
      std::vector<float> input(N*4),output(N*4);
      for(size_t i=0;i<N;++i){
        const char* s=raw.data()+i*sbpp;float* d=input.data()+i*4;
        for(int k=0;k<4;++k)d[k]=clean(read(s,src.depth,k));
        if(src.premult){if(d[3]>0){for(int k=0;k<3;++k)d[k]=clean(d[k]/d[3]);}else d[0]=d[1]=d[2]=0;}
      }
      if(strength>0)celrestore::Render(input.data(),W*4,output.data(),W*4,W,H,params,src.depth);
      else output=input;
      bool blend=strength>0&&strength<1;float inv=1-strength;
      size_t bytes=(size_t)cols*dbpp;std::vector<char> packed(bytes*(size_t)rows);
      for(int y=w.y1;y<w.y2;++y)for(int x=w.x1;x<w.x2;++x){
        size_t i=((size_t)(y-src.y1)*W+(x-src.x1))*4;
        // Match CPU wrapper sanitize BEFORE blend/premultiplication as
        // well as on write. Finite double palette values can overflow float.
        float v[4]={clean(output[i]),clean(output[i+1]),clean(output[i+2]),clean(output[i+3])};
        if(blend){
          float sa=input[i+3],ca=v[3],a=strength*ca+inv*sa;
          for(int c=0;c<3;++c){float prem=strength*v[c]*ca+inv*input[i+c]*sa;
             v[c]=dst.premult?prem:(a>0?prem/a:0);}
          v[3]=a;
        }else if(dst.premult){
          if(v[3]==0)v[0]=v[1]=v[2]=0;else for(int c=0;c<3;++c)v[c]*=v[3];
        }
        char* o=packed.data()+(size_t)(y-w.y1)*bytes+(size_t)(x-w.x1)*dbpp;
        for(int c=0;c<4;++c)write(o,dst.depth,c,v[c]);
      }
      char* dest=static_cast<char*>(dst.ptr)+(ptrdiff_t)(w.y1-dst.y1)*dst.rowBytes+(ptrdiff_t)(w.x1-dst.x1)*dbpp;
      if(dst.rowBytes==int(bytes)&&w.x1==dst.x1){
        return cu::memcpy_htod_sync(dest,packed.data(),packed.size(),stream);
      }
      for(int y=0;y<rows;++y)if(!cu::memcpy_htod_sync(dest+(ptrdiff_t)y*dst.rowBytes,packed.data()+y*bytes,bytes,stream))return false;
      return true;
    }catch(...){return false;}
}
}
