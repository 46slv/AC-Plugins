// Item219 independent CUDA vs fixed CPU core probe. No Resolve or global changes.
// Input: RGBA8 raw frames on stdin, or deterministic synthetic cases.
#include "aaa_cuda.h"
#include "ofx_cuda_runtime.h"
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace celrestore;
namespace cu=animecomp::ofx::cuda;
using CUdeviceptr=unsigned long long;
using CUresult=int;
using CUcontext=void*;
using CUstream=void*;
struct Drv {
    HMODULE dll=LoadLibraryExA("nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    template<class T> T get(const char* name){return reinterpret_cast<T>(GetProcAddress(dll,name));}
    using Init=CUresult(__stdcall*)(unsigned);using Dev=CUresult(__stdcall*)(int*,int);
    using Ctx=CUresult(__stdcall*)(CUcontext*,unsigned,int);using Destroy=CUresult(__stdcall*)(CUcontext);
    using Stream=CUresult(__stdcall*)(CUstream*,unsigned);using StreamDestroy=CUresult(__stdcall*)(CUstream);
    using Alloc=CUresult(__stdcall*)(CUdeviceptr*,size_t);using Free=CUresult(__stdcall*)(CUdeviceptr);
    Init init=get<Init>("cuInit");Dev dev=get<Dev>("cuDeviceGet");
    Ctx ctxCreate=get<Ctx>("cuCtxCreate_v2");Destroy ctxDestroy=get<Destroy>("cuCtxDestroy_v2");
    Stream streamCreate=get<Stream>("cuStreamCreate");StreamDestroy streamDestroy=get<StreamDestroy>("cuStreamDestroy_v2");
    Alloc alloc=get<Alloc>("cuMemAlloc_v2");Free release=get<Free>("cuMemFree_v2");
    CUcontext context=nullptr;CUstream stream=nullptr;CUdeviceptr in=0,out=0;
    bool start(size_t bytes){
        int d=0;return dll&&init&&dev&&ctxCreate&&ctxDestroy&&streamCreate&&streamDestroy&&alloc&&release&&
          !init(0)&&!dev(&d,0)&&!ctxCreate(&context,0,d)&&!streamCreate(&stream,1)&&
          !alloc(&in,bytes)&&!alloc(&out,bytes);
    }
    ~Drv(){if(in)release(in);if(out)release(out);if(stream)streamDestroy(stream);if(context)ctxDestroy(context);if(dll)FreeLibrary(dll);}
};
using Clock=std::chrono::steady_clock;
double ms(Clock::time_point a,Clock::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
Params defaults(){
 Params p;p.useAutoColors=true;p.thinLineAutoColors=true;p.blendGate=true;p.linePreserve=true;p.thinLineProtection=true;return p;
}
void premultiply(std::vector<float>& a){for(size_t i=0;i<a.size();i+=4){float f=a[i+3];for(int c=0;c<3;++c)a[i+c]=f==0?0:a[i+c]*f;}}
void fill_pattern(std::vector<float>& a,int W,int H,int variant){
    float cols[][3]={{.12f,.12f,.12f},{.84f,.7f,.5f},{.21f,.48f,.62f},{1,1,1},{0,0,0},{.35f,.25f,.15f}};
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        int k=(y/9+x/12)%6;size_t i=((size_t)y*W+x)*4;
        for(int c=0;c<3;++c)a[i+c]=cols[k][c];
        a[i+3]=1;
        if((x+2*y)%13==0)for(int c=0;c<3;++c)a[i+c]=.5f*(cols[k][c]+cols[(k+1)%6][c]);
        if(variant==1 && x%11>=7){a[i+3]=(x%4==0?0.f:x%4==1?.499f:x%4==2?.5f:.75f);}
        if(variant==2 && x%4)a[i+0]+=.003f*(x%4);
        if(variant==3 && x%6==0)a[i+1]=-.5f;
    }
}

// Independent exact CPU-wrapper reference for real device edge/fallback cases.
// The GPU implementation is not used by the reference, and every byte of the
// destination (padding and out-of-window sentinels included) is compared.
struct EdgeSpec {
    int sw=61,sh=35,dw=67,dh=39,sx=-4,sy=7,dx=-6,dy=5;
    int spad=32,dpad=48; bool sn=false,dn=false,sp=false,dp=false,alias=false;
    BitDepth sd=BitDepth::F32,dd=BitDepth::F32;
    gpu::Window win{-1,10,43,39};
    Params p=defaults();float strength=1;
    bool native=true;int content=0;
};
int edgeBpp(BitDepth d){return d==BitDepth::F32?16:d==BitDepth::U16?8:4;}
int edgePitch(int w,BitDepth d,int pad){return w*edgeBpp(d)+pad;}
size_t edgeBase(int height,int pitch,bool neg){return neg?(size_t)(height-1)*pitch:0;}
size_t edgeRow(int y,int height,int pitch,bool neg){return neg?(size_t)(height-1-y)*pitch:(size_t)y*pitch;}
float edgeClean(float v){return std::isfinite(v)?v:0;}
void edgeWrite(char* p,BitDepth d,int c,float v){
    v=edgeClean(v);
    if(d==BitDepth::F32){std::memcpy(p+c*4,&v,4);return;}
    v=(std::max)(0.f,(std::min)(1.f,v));
    if(d==BitDepth::U16){uint16_t x=(uint16_t)std::lround((double)v*65535.0);std::memcpy(p+2*c,&x,2);}
    else p[c]=(char)(unsigned char)std::lround((double)v*255.0);
}
float edgeRead(const char* p,BitDepth d,int c){
    float v=0;
    if(d==BitDepth::F32)std::memcpy(&v,p+4*c,4);
    else if(d==BitDepth::U16){uint16_t x;std::memcpy(&x,p+2*c,2);v=x/65535.f;}
    else v=(unsigned char)p[c]/255.f;
    return edgeClean(v);
}
std::vector<char> edgeInput(const EdgeSpec& q){
    int sb=edgeBpp(q.sd),sp=edgePitch(q.sw,q.sd,q.spad);
    std::vector<float> src((size_t)q.sw*q.sh*4);fill_pattern(src,q.sw,q.sh,1);
    if(q.sp)premultiply(src);
    std::vector<char> raw((size_t)sp*q.sh,(char)0x6b);
    for(int y=0;y<q.sh;++y)for(int x=0;x<q.sw;++x){
        char* d=raw.data()+edgeRow(y,q.sh,sp,q.sn)+(size_t)x*sb;
        float* s=src.data()+((size_t)y*q.sw+x)*4;
        for(int k=0;k<4;++k)edgeWrite(d,q.sd,k,s[k]);
    }
    if(q.sd==BitDepth::F32 && q.content){
        char* d=raw.data()+edgeRow(q.sh/2,q.sh,sp,q.sn)+8*sb;
        float v=q.content==1?-0.f:q.content==2?(std::numeric_limits<float>::quiet_NaN)():.123f;
        std::memcpy(d,&v,4);
    }
    return raw;
}
void edgeReference(const EdgeSpec& q,const std::vector<char>& src,std::vector<char>& expected){
    int sb=edgeBpp(q.sd),db=edgeBpp(q.dd),sp=edgePitch(q.sw,q.sd,q.spad),dp=edgePitch(q.dw,q.dd,q.dpad);
    size_t N=(size_t)q.sw*q.sh;std::vector<float> straight(N*4),core(N*4);
    for(int y=0;y<q.sh;++y)for(int x=0;x<q.sw;++x){
        const char* s=src.data()+edgeRow(y,q.sh,sp,q.sn)+(size_t)x*sb;
        float* d=straight.data()+((size_t)y*q.sw+x)*4;
        for(int k=0;k<4;++k)d[k]=edgeRead(s,q.sd,k);
        if(q.sp){if(d[3]>0){for(int k=0;k<3;++k)d[k]=edgeClean(d[k]/d[3]);}
                 else d[0]=d[1]=d[2]=0;}
    }
    if(q.strength>0)Render(straight.data(),q.sw*4,core.data(),q.sw*4,q.sw,q.sh,q.p,q.sd);
    else core=straight;
    // Normal clipped coordinates, or empty crop. Input/output dimensions are
    // kept small; coordinates may be far apart in the empty-window case.
    const int x1=(std::max)({q.sx,q.dx,q.win.x1}),y1=(std::max)({q.sy,q.dy,q.win.y1});
    const int x2=(std::min)({q.sx+q.sw,q.dx+q.dw,q.win.x2}),y2=(std::min)({q.sy+q.sh,q.dy+q.dh,q.win.y2});
    if(x1>=x2||y1>=y2)return;
    for(int y=y1;y<y2;++y)for(int x=x1;x<x2;++x){
        size_t i=((size_t)(y-q.sy)*q.sw+x-q.sx)*4;
        float v[4]={edgeClean(core[i]),edgeClean(core[i+1]),edgeClean(core[i+2]),edgeClean(core[i+3])};
        if(q.strength>0 && q.strength<1){
            const float a=q.strength*v[3]+(1-q.strength)*straight[i+3];
            for(int c=0;c<3;++c){
                const float z=q.strength*v[c]*v[3]+(1-q.strength)*straight[i+c]*straight[i+3];
                v[c]=q.dp?z:a>0?z/a:0;
            }
            v[3]=a;
        }else if(q.dp){
            if(v[3]==0)v[0]=v[1]=v[2]=0;else for(int c=0;c<3;++c)v[c]*=v[3];
        }
        char* dst=expected.data()+edgeRow(y-q.dy,q.dh,dp,q.dn)+(size_t)(x-q.dx)*db;
        for(int k=0;k<4;++k)edgeWrite(dst,q.dd,k,v[k]);
    }
}
int edgeMain(){
    Drv d;constexpr size_t cap=1024*1024;
    if(!d.start(cap)||!cu::is_available())return 3;
    int cases=0;
    auto test=[&](const char* name,EdgeSpec q,CUstream stream){
        int sp=edgePitch(q.sw,q.sd,q.spad),dp=edgePitch(q.dw,q.dd,q.dpad);
        auto src=edgeInput(q);std::vector<char> initial((size_t)dp*q.dh,(char)0x5a);
        if(q.alias)initial=src;
        auto expected=initial;edgeReference(q,src,expected);
        CUdeviceptr out=q.alias?d.in:d.out;
        if(!cu::memcpy_htod_sync(reinterpret_cast<void*>(out),initial.data(),initial.size(),stream)||
           !cu::memcpy_htod_sync(reinterpret_cast<void*>(d.in),src.data(),src.size(),stream))return false;
        gpu::Image in{reinterpret_cast<void*>(d.in+edgeBase(q.sh,sp,q.sn)),q.sn?-sp:sp,q.sx,q.sy,q.sw,q.sh,q.sd,q.sp};
        gpu::Image dst{reinterpret_cast<void*>(out+edgeBase(q.dh,dp,q.dn)),q.dn?-dp:dp,q.dx,q.dy,q.dw,q.dh,q.dd,q.dp};
        bool native=gpu::render(stream,in,dst,q.win,q.p,q.strength);
        bool ok=native||gpu::device_cpu_fallback(stream,in,dst,q.win,q.p,q.strength);
        std::vector<char> got(initial.size());
        ok=ok&&cu::memcpy_dtoh_sync(got.data(),reinterpret_cast<void*>(out),got.size(),stream);
        size_t diffs=0;
        for(size_t i=0;i<got.size();++i)if(got[i]!=expected[i])++diffs;
        bool agree=ok&&native==q.native&&diffs==0;
        std::printf("{\"case\":\"%s\",\"native\":%s,\"expected_native\":%s,\"byte_diffs\":%zu,\"pass\":%s}\n",
                   name,native?"true":"false",q.native?"true":"false",diffs,agree?"true":"false");fflush(stdout);
        ++cases;return agree;
    };
    EdgeSpec q;
    if(!test("cropped_origin_with_padding",q,d.stream))return 10;
    q.sn=q.dn=true;q.sp=q.dp=true;
    if(!test("negative_pitch_premul",q,d.stream))return 11;
    q=EdgeSpec{};q.p.hardenAlpha=false;q.p.thinLineProtection=false;q.p.autoColorTolerance=.018f;
    if(!test("soft_alpha_tolerance",q,d.stream))return 12;
    q=EdgeSpec{};q.sd=BitDepth::U8;q.dd=BitDepth::U16;q.native=false;
    if(!test("integer_mixed_depth_staging",q,d.stream))return 13;
    q=EdgeSpec{};q.sd=BitDepth::F32;q.dd=BitDepth::U8;q.native=false;q.sp=q.dp=true;q.strength=.5f;
    q.p.useAutoColors=false;q.p.colors={{0,0,0,1},{1,1,1,1},{.2f,.3f,.4f,1}};
    if(!test("fractional_strength_mixed_staging",q,d.stream))return 14;
    q=EdgeSpec{};q.native=false;q.content=1;
    if(!test("signed_zero_fallback",q,d.stream))return 15;
    q.content=2;
    if(!test("nonfinite_input_fallback",q,d.stream))return 16;
    q=EdgeSpec{};q.native=false;q.strength=.5f;q.p.useAutoColors=false;
    q.p.colors={{0,0,0,1},{(std::numeric_limits<float>::infinity)(),.2f,.3f,1}};
    if(!test("nonfinite_palette_blend_staging",q,d.stream))return 17;
    q=EdgeSpec{};q.alias=true;q.native=false;q.dx=q.sx;q.dy=q.sy;q.dw=q.sw;q.dh=q.sh;
    q.dpad=q.spad;q.sp=q.dp=true;
    if(!test("overlapping_src_dst_staging",q,d.stream))return 18;
    q=EdgeSpec{};q.sx=(std::numeric_limits<int>::min)()+32;q.dx=(std::numeric_limits<int>::max)()-100;
    q.win={(std::numeric_limits<int>::min)(),0,(std::numeric_limits<int>::max)(),80};
    if(!test("extreme_empty_crop_no_write",q,d.stream))return 19;
    q=EdgeSpec{};q.native=false;q.p.useAutoColors=false;
    for(int i=0;i<257;++i)q.p.colors.push_back({i/256.f,.45f,.23f,1});
    if(!test("palette_over_cap_staging",q,d.stream))return 20;
    // Test separate stream cache and conservative bounded fifth context/stream
    // key. Small fixture only. Never invalidate a context or induce driver error.
    std::vector<CUstream> streams(4,nullptr);
    bool all=true;
    for(int i=0;i<4;++i){
        if(d.streamCreate(&streams[i],1)){all=false;break;}
        q=EdgeSpec{};if(i==3)q.native=false;
        if(!test(i==3?"fifth_slot_safe_fallback":"additional_stream",q,streams[i])){all=false;break;}
    }
    for(auto stream:streams)if(stream)d.streamDestroy(stream);
    if(!all)return 21;
    std::printf("{\"cases\":%d,\"all_pass\":true}\n",cases);
    return 0;
}
int main(int argc,char**argv){
    if(argc==2 && std::string(argv[1])=="--edges") return edgeMain();
    if(argc<5){std::fprintf(stderr,"usage: aaa_cuda_probe W H frame-count video|synthetic [mode] [premul|straight]\n");return 2;}
    int W=atoi(argv[1]),H=atoi(argv[2]),frames=atoi(argv[3]);std::string kind=argv[4],mode=argc>5?argv[5]:"auto";
    bool prem=argc>6&&std::string(argv[6])=="premul";
    size_t pix=(size_t)W*H,n=pix*4,bytes=n*sizeof(float);
    if(W<=0||H<=0||frames<=0||pix>16777216)return 2;
    Drv d;if(!d.start(bytes)){std::fprintf(stderr,"CUDA context/start failed\n");return 3;}
    bool avail=cu::is_available();std::printf("{\"cuda_available\":%s}\n",avail?"true":"false");fflush(stdout);
    if(!avail)return 4;
    _setmode(_fileno(stdin),_O_BINARY);
    std::vector<unsigned char> raw(n);std::vector<float> src(n),devSrc(n),cpu(n),gpu(n);
    gpu::Image in{reinterpret_cast<void*>(d.in),W*16,0,0,W,H,BitDepth::F32,prem};
    gpu::Image out{reinterpret_cast<void*>(d.out),W*16,0,0,W,H,BitDepth::F32,prem};
    gpu::Window win{0,0,W,H};
    int fail=0;
    for(int f=0;f<frames;++f){
        if(kind=="video"){
            size_t got=fread(raw.data(),1,raw.size(),stdin);
            if(got!=raw.size()){std::fprintf(stderr,"short frame at %d: %zu\n",f,got);return 5;}
            for(size_t i=0;i<n;++i)src[i]=raw[i]/255.f;
        }else fill_pattern(src,W,H,f%4);
        Params p=defaults();
        if(mode=="manual"||mode=="legacy"){p.useAutoColors=false;p.colors={{.12f,.12f,.12f,1},{.84f,.7f,.5f,1},{.21f,.48f,.62f,1},{1,1,1,1},{0,0,0,1},{.35f,.25f,.15f,1}};}
        if(mode=="legacy"){p.blendGate=p.thinLineAutoColors=p.linePreserve=false;}
        if(mode=="tolerance")p.autoColorTolerance=.018f;
        devSrc=src;
        if(prem)premultiply(devSrc);
        if(!cu::memcpy_htod_sync(reinterpret_cast<void*>(d.in),devSrc.data(),bytes,d.stream))return 6;
        auto a=Clock::now();bool native=gpu::render(d.stream,in,out,win,p,1);
        bool ok=native||gpu::device_cpu_fallback(d.stream,in,out,win,p,1);auto b=Clock::now();
        if(!ok){std::fprintf(stderr,"GPU and fallback failed frame %d\n",f);return 7;}
        bool compare=argc>7&&std::string(argv[7])=="all" || kind!="video"||f==0||f==5||f==90||f==frames-1;
        size_t diff=0,pixdiff=0;float maxabs=0;double ctime=0;
        if(compare){
            if(!cu::memcpy_dtoh_sync(gpu.data(),reinterpret_cast<void*>(d.out),bytes,d.stream))return 8;
            if(prem){
                // This is the baseline wrapper's sanitized straight input,
                // not the unrounded pre-multiplication source.
                for(size_t i=0;i<n;i+=4){float alpha=devSrc[i+3];for(int c=0;c<3;++c)src[i+c]=alpha>0?devSrc[i+c]/alpha:0;src[i+3]=alpha;}
            }
            auto ca=Clock::now();Render(src.data(),W*4,cpu.data(),W*4,W,H,p,BitDepth::F32);auto cb=Clock::now();
            ctime=ms(ca,cb);if(prem)premultiply(cpu);
            for(size_t i=0;i<n;i+=4){bool different=false;for(int c=0;c<4;++c){
                float v=std::fabs(cpu[i+c]-gpu[i+c]);maxabs=std::max(maxabs,v);
                if(std::memcmp(cpu.data()+i+c,gpu.data()+i+c,4)!=0){++diff;different=true;}}
                pixdiff+=different;
            }
            if(diff)++fail;
        }
        std::printf("{\"frame\":%d,\"gpu_native\":%s,\"ms\":%.6f,\"compared\":%s,\"cpu_ms\":%.6f,\"pixel_diff\":%zu,\"float_diff\":%zu,\"max_abs\":%.9g}\n",
          f,native?"true":"false",ms(a,b),compare?"true":"false",ctime,pixdiff,diff,maxabs);fflush(stdout);
    }
    return fail?9:0;
}
