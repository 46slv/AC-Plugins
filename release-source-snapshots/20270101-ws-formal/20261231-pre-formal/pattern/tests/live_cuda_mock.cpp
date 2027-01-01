#define main cpu_mock_main
#include "mock.cpp"
#undef main
#include <memory>
#ifdef _WIN32
#define CDAPI __stdcall
#else
#define CDAPI
#endif
namespace {
using CU=void*;using DP=unsigned long long;template<class...A>using CF=int(CDAPI*)(A...);
struct Live {
 void* lib=nullptr;CU ctx=nullptr,stream=nullptr;int dev=0;
 CF<unsigned> init=nullptr;CF<int*,int> getDev=nullptr;CF<int*,int,int> attr=nullptr;
 CF<CU*,unsigned,int> context=nullptr;CF<CU> destroyContext=nullptr;
 CF<CU*,unsigned> createStream=nullptr;CF<CU> sync=nullptr,destroyStream=nullptr;
 CF<DP*,size_t> alloc=nullptr;CF<DP> free=nullptr;
 CF<DP,const void*,size_t> upload=nullptr;CF<void*,DP,size_t> download=nullptr;
 CF<CU*,unsigned> eventCreate=nullptr;CF<CU,CU> eventRecord=nullptr;CF<CU> eventSync=nullptr,eventDestroy=nullptr;CF<float*,CU,CU> elapsed=nullptr;
 template<class T>bool sym(T&f,const char*n){
#ifdef _WIN32
  f=reinterpret_cast<T>(GetProcAddress(static_cast<HMODULE>(lib),n));
#else
  f=reinterpret_cast<T>(dlsym(lib,n));
#endif
  return f!=nullptr;
 }
 bool open(int device){
#ifdef _WIN32
  lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
  lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
#endif
  if(!lib)return false;
  if(!(sym(init,"cuInit")&&sym(getDev,"cuDeviceGet")&&sym(attr,"cuDeviceGetAttribute")&&sym(context,"cuCtxCreate_v2")&&sym(destroyContext,"cuCtxDestroy_v2")&&sym(createStream,"cuStreamCreate")&&sym(sync,"cuStreamSynchronize")&&sym(destroyStream,"cuStreamDestroy_v2")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(upload,"cuMemcpyHtoD_v2")&&sym(download,"cuMemcpyDtoH_v2")&&sym(eventCreate,"cuEventCreate")&&sym(eventRecord,"cuEventRecord")&&sym(eventSync,"cuEventSynchronize")&&sym(eventDestroy,"cuEventDestroy_v2")&&sym(elapsed,"cuEventElapsedTime")))return false;
  if(init(0)||getDev(&dev,device))return false;
  int maj=0,min=0; if(attr(&maj,75,dev)||attr(&min,76,dev)||maj!=8||(min!=6&&min!=9))return false;
  if(context(&ctx,0,dev)||!ctx)return false; if(createStream(&stream,1))return false;
  std::printf("LIVE CUDA device %d compute_%d%d\n",device,maj,min);return true;
 }
 ~Live(){if(stream){sync(stream);destroyStream(stream);}if(ctx)destroyContext(ctx);}
 void validate(int r,const char*s){if(r){std::printf("CUDA driver %s error %d\n",s,r);throw r;}}
};
struct DevBuffer{
 Live&l;DP ptr=0;Buffer&b;
 DevBuffer(Live&a,Buffer&cpu):l(a),b(cpu){l.validate(l.alloc(&ptr,b.data.size()*16),"alloc");}
 ~DevBuffer(){if(ptr){l.sync(l.stream);l.free(ptr);}}
 void put(){l.validate(l.upload(ptr,b.data.data(),b.data.size()*16),"upload");}
 void get(){l.validate(l.download(b.data.data(),ptr,b.data.size()*16),"download");}
 void bind(Clip&c,bool prem=true){b.bind(c,prem);size_t offset=size_t(reinterpret_cast<char*>(c.data)-reinterpret_cast<char*>(b.data.data()));c.data=reinterpret_cast<void*>(uintptr_t(ptr+offset));}
};
void compareGPU(Buffer&a,Buffer&b,const char*label,bool exact=false){
 double maxAbs=0,maxRel=0;size_t errors=0;
 for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){
  auto p=a.at(x,y),q=b.at(x,y);float v[4],w[4];memcpy(v,&p,16);memcpy(w,&q,16);
  for(int i=0;i<4;i++){double abs=std::abs(double(v[i])-w[i]),rel=abs/std::max(1.,std::max(std::abs(double(v[i])),std::abs(double(w[i]))));maxAbs=std::max(maxAbs,abs);maxRel=std::max(maxRel,rel);
   if(!std::isfinite(abs)||(exact?memcmp(&v[i],&w[i],4)!=0:rel>1e-4))errors++;
  }
 }std::printf("LIVE PARITY %s max_abs=%g rel=%g errors=%zu\n",label,maxAbs,maxRel,errors);check(errors==0,label);
}
void liveTests(Live& l,OfxPlugin*p,bool warp,int pat){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 Buffer src(257,131,-13,7,true,1.25,.75,.5),cpu(257,131,-13,7,false,1.25,.75,.5),gpu(257,131,-13,7,true,1.25,.75,.5);
 DevBuffer ds(l,src),dg(l,gpu);synthetic(src);ds.put();
 setD(e,"size",40);setI(e,"pattern",pat);setI(e,"octaves",4);setD(e,"mix",.8);setD(e,"loop",2);setI(e,"seed",7);if(warp){setD(e,"amount",18);setD(e,"pin",8);}else setI(e,"preserve",1);
 auto one=[&](double t,bool exact,const char*name,bool straight=false){
  src.bind(*e.clips["Source"],!straight);
  check(run(p,e,cpu,t)==kOfxStatOK,"CPU reference");
  ds.bind(*e.clips["Source"],!straight);gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
  auto r=renderWin(p,e,gpu.x,gpu.y,gpu.x+gpu.w,gpu.y+gpu.h,true,t,gpu.sx,gpu.sy,true,l.stream);
  check(r==kOfxStatOK,"GPU render");l.validate(l.sync(l.stream),"stream after host render");dg.get();
  compareGPU(cpu,gpu,name,exact);check(guard(gpu,-999),"device padding guard");
 };
 one(4.25,false,"default HDR/alpha negative stride/PAR");
 one(4.25+2*23.976,false,"periodic endpoint");
 setD(e,"mix",0);one(6.25,true,"identity exact");setD(e,"mix",.8);
 if(warp){for(int i=0;i<4;i++){setI(e,"edge",i);one(4.25,false,"warp edge");}setI(e,"direction",3);one(4.25,false,"radial/pin");}
 else{for(int o=0;o<3;o++)for(int i=0;i<3;i++){setI(e,"output",o);setI(e,"mode",i);one(4.25,false,"noise composite and output");}setI(e,"output",0);}
  synthetic(src,true);ds.put();one(7.25,false,"straight input",true);
 // Explicit extremes of the fixed plugin: no code changes, exercise larger scale, fine limit, rotation, offsets.
 for(double extreme:{2.,2048.}){
  setD(e,"size",extreme);setD(e,"stretch",.125);setD(e,"angle",-355);
  setD(e,"offsetX",100000);setD(e,"offsetY",-100000);setI(e,"octaves",6);
  setD(e,"softness",1);setD(e,"loop",0);setD(e,"speed",10);setI(e,"output",2);
  one(100000,false,"actual CUDA extreme Scale and Alpha Mask",true);
 }
 setD(e,"size",40);setD(e,"stretch",1);setD(e,"angle",0);setD(e,"offsetX",0);setD(e,"offsetY",0);setI(e,"octaves",4);setD(e,"softness",.25);setD(e,"loop",2);setD(e,"speed",.25);setI(e,"output",0);
 // Partitioned draw with source full image, exact ROI guard in device output.
 src.bind(*e.clips["Source"],false);check(run(p,e,cpu,7.25)==kOfxStatOK,"partition reference");
 ds.bind(*e.clips["Source"],false);gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
 for(int y=0;y<gpu.h;y+=23)for(int x=0;x<gpu.w;x+=43){
  check(renderWin(p,e,gpu.x+x,gpu.y+y,gpu.x+std::min(gpu.w,x+43),gpu.y+std::min(gpu.h,y+23),true,7.25,gpu.sx,gpu.sy,true,l.stream)==kOfxStatOK,"partition device render");
 }
 l.validate(l.sync(l.stream),"partition sync");dg.get();compareGPU(cpu,gpu,"partition parity");
 // FHD warm default GPU time (host-provided stream events).
 Effect big;initEffect(p,big,kOfxImageEffectContextFilter);psSetDbl(&big.props,kOfxImageEffectPropFrameRate,0,24);
 Buffer a(1920,1080),z(1920,1080);synthetic(a);DevBuffer da(l,a),dz(l,z);da.put();da.bind(*big.clips["Source"]);dz.bind(*big.clips["Output"]);
 setI(big,"pattern",pat);if(warp){setD(big,"amount",18);setD(big,"pin",12);}
 check(renderWin(p,big,0,0,1920,1080,true,0,1,1,true,l.stream)==kOfxStatOK,"FHD warm");l.validate(l.sync(l.stream),"warm sync");
 CU start=nullptr,end=nullptr;l.validate(l.eventCreate(&start,0),"event start");l.validate(l.eventCreate(&end,0),"event end");
 std::vector<float> ms;for(int i=0;i<6;i++){l.validate(l.eventRecord(start,l.stream),"record start");check(renderWin(p,big,0,0,1920,1080,true,i+1,1,1,true,l.stream)==kOfxStatOK,"FHD GPU");l.validate(l.eventRecord(end,l.stream),"record stop");l.validate(l.eventSync(end),"event sync");float t=0;l.validate(l.elapsed(&t,start,end),"elapsed");ms.push_back(t);}
 l.eventDestroy(start);l.eventDestroy(end);std::sort(ms.begin(),ms.end());printf("LIVE GPU FHD %s med %.3f ms range %.3f-%.3f (device-stream timing; not Resolve FPS)\n",(std::string("pattern-")+std::to_string(pat)).c_str(),(ms[2]+ms[3])*.5,ms.front(),ms.back());
  p->mainEntry(kOfxActionDestroyInstance,&big,nullptr,nullptr);p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
 Effect gen;initEffect(p,gen,kOfxImageEffectContextGenerator);psSetDbl(&gen.props,kOfxImageEffectPropProjectExtent,0,320);psSetDbl(&gen.props,kOfxImageEffectPropProjectExtent,1,180);setI(gen,"pattern",pat);
 Buffer gc(320,180),gg(320,180);DevBuffer dg2(l,gg);
 for(int output=0;output<3;output++){setI(gen,"output",output);setD(gen,"mix",.73);
  check(run(p,gen,gc,8.5)==kOfxStatOK,"actual generator CPU");
  gg.fill({-999,-999,-999,-999});dg2.put();dg2.bind(*gen.clips["Output"]);
  check(renderWin(p,gen,0,0,320,180,true,8.5,1,1,true,l.stream)==kOfxStatOK,"actual generator GPU");
  l.validate(l.sync(l.stream),"generator sync");dg2.get();compareGPU(gc,gg,"generator all map outputs");}
 p->mainEntry(kOfxActionDestroyInstance,&gen,nullptr,nullptr);
}
}
int main(int argc,char**argv){
 if(argc!=3){puts("Usage: live_cuda_mock <plugin path> <device index>");return 2;}
 Live l;if(!l.open(std::atoi(argv[2]))){puts("SKIP: compatible CUDA driver/device or context unavailable");return 77;}
 initHost();
#ifdef _WIN32
 HMODULE m=LoadLibraryA(argv[1]);if(!m)return 3;auto count=reinterpret_cast<int(*)()>(GetProcAddress(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(m,"OfxGetPlugin"));
#else
 HMODULE m=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!m)return 3;auto count=reinterpret_cast<int(*)()>(dlsym(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(m,"OfxGetPlugin"));
#endif
 if(!count||!get||count()!=1)return 4;
 try{auto*p=get(0);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");for(int pat=0;pat<6;pat++)liveTests(l,p,false,pat);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}catch(...){return 5;}
 printf("LIVE CUDA OFX %d checks / %d fails\n",g_checks,g_fails);return g_fails?1:0;
}
