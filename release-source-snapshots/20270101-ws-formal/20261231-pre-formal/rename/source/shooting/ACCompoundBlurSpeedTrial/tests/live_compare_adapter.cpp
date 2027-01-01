#define main cpu_mock_main
#include "mock_single.cpp"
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
void liveTests(Live&l,OfxPlugin*p,bool blur){
 Effect e;initEffect(p,e,kOfxImageEffectContextGeneral);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 Buffer src(257,131,-13,7,true,1.25,.75,.5),map(97,63,21,-8,true,1.5,.75,.5),cpu(257,131,-13,7,false,1.25,.75,.5),gpu(257,131,-13,7,true,1.25,.75,.5);
 DevBuffer ds(l,src),dm(l,map),dg(l,gpu);cel(src);mapArt(map,blur);ds.put();dm.put();setD(e,"mix",.8);
 if(blur){setD(e,"radius",18);setI(e,"channelX",0);}else{setD(e,"amountX",20);setD(e,"amountY",-12);}
 auto one=[&](double t,bool exact,const char*name,bool straight=false){
  src.bind(*e.clips["Source"],!straight);map.bind(*e.clips["Map"],!straight);
  check(run(p,e,cpu,t)==kOfxStatOK,"CPU ref");
  ds.bind(*e.clips["Source"],!straight);dm.bind(*e.clips["Map"],!straight);gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
  auto r=renderWin(p,e,gpu.x,gpu.y,gpu.x+gpu.w,gpu.y+gpu.h,true,t,gpu.sx,gpu.sy,true,l.stream);
  check(r==kOfxStatOK,"GPU render");l.validate(l.sync(l.stream),"stream after host render");dg.get();compareGPU(cpu,gpu,name,exact);check(guard(gpu,-999),"padding");
 };
 one(4.25,false,"default mixed-par/HDR alpha negative stride");
 if(blur){for(int edge=0;edge<2;edge++)for(int q=0;q<2;q++){setI(e,"sourceEdge",edge);setI(e,"quality",q);one(4.25,false,"box/soft/profile");}setI(e,"preserve",1);one(5,false,"preserve alpha");}
 else{for(int i=0;i<4;i++){setI(e,"sourceEdge",i);setI(e,"align",i&1);one(4.25,false,"map edge/alignment");}setI(e,"pinMode",1);setD(e,"pin",12);one(5,false,"pin");}
 setD(e,"mix",0);e.clips["Map"]->connected=false;one(6,true,"identity no connected map");setD(e,"mix",.8);e.clips["Map"]->connected=true;
 cel(src,true);mapArt(map,blur,true);ds.put();dm.put();one(7.25,false,"straight Map and Source",true);
 src.bind(*e.clips["Source"],false);map.bind(*e.clips["Map"],false);check(run(p,e,cpu,7.25)==kOfxStatOK,"ROI ref");
 ds.bind(*e.clips["Source"],false);dm.bind(*e.clips["Map"],false);gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
 for(int y=0;y<gpu.h;y+=33)for(int x=0;x<gpu.w;x+=59)
  check(renderWin(p,e,gpu.x+x,gpu.y+y,gpu.x+std::min(gpu.w,x+59),gpu.y+std::min(gpu.h,y+33),true,7.25,gpu.sx,gpu.sy,true,l.stream)==kOfxStatOK,"device partition");
 l.validate(l.sync(l.stream),"partition sync");dg.get();compareGPU(cpu,gpu,"partition parity");
 // FHD device-stream warm timings, not displayed Resolve FPS.
 Effect big;initEffect(p,big,kOfxImageEffectContextGeneral);Buffer a(1920,1080),m(960,540),z(1920,1080);cel(a);mapArt(m,blur);DevBuffer da(l,a),dmap(l,m),dz(l,z);da.put();dmap.put();
 da.bind(*big.clips["Source"]);dmap.bind(*big.clips["Map"]);dz.bind(*big.clips["Output"]);
 if(blur){setD(big,"radius",24);setI(big,"channelX",0);}
 for(int quality=0;quality<=(blur?1:0);quality++){
  if(blur)setI(big,"quality",quality);check(renderWin(p,big,0,0,1920,1080,true,0,1,1,true,l.stream)==kOfxStatOK,"FHD warm");l.validate(l.sync(l.stream),"warm sync");
  CU start=nullptr,end=nullptr;l.validate(l.eventCreate(&start,0),"event start");l.validate(l.eventCreate(&end,0),"event end");std::vector<float> ms;
  for(int i=0;i<6;i++){l.validate(l.eventRecord(start,l.stream),"record start");check(renderWin(p,big,0,0,1920,1080,true,i+1,1,1,true,l.stream)==kOfxStatOK,"FHD GPU");l.validate(l.eventRecord(end,l.stream),"record stop");l.validate(l.eventSync(end),"event sync");float t=0;l.validate(l.elapsed(&t,start,end),"elapsed");ms.push_back(t);}
  l.eventDestroy(start);l.eventDestroy(end);std::sort(ms.begin(),ms.end());printf("LIVE GPU FHD %s %s med %.3f ms range %.3f-%.3f; stream time only\n",blur?"compound":"displace",quality?"soft3":"box/default",(ms[2]+ms[3])*.5,ms.front(),ms.back());
 }
 p->mainEntry(kOfxActionDestroyInstance,&big,nullptr,nullptr);p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}

}
int prior_live_main(int argc,char**argv){
 if(argc!=3){puts("Usage: live_cuda_mock <plugin path> <device index>");return 2;}
 Live l;if(!l.open(std::atoi(argv[2]))){puts("SKIP: compatible CUDA driver/device or context unavailable");return 77;}
 initHost();
#ifdef _WIN32
 HMODULE m=LoadLibraryA(argv[1]);if(!m)return 3;auto count=reinterpret_cast<int(*)()>(GetProcAddress(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(m,"OfxGetPlugin"));
#else
 HMODULE m=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!m)return 3;auto count=reinterpret_cast<int(*)()>(dlsym(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(m,"OfxGetPlugin"));
#endif
 if(!count||!get||count()!=2)return 4;
 try{for(int i=0;i<2;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");liveTests(l,p,i==1);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}}catch(...){return 5;}
 printf("LIVE CUDA OFX %d checks / %d fails\n",g_checks,g_fails);return g_fails?1:0;
}
