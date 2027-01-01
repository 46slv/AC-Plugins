#define main prior_mock_main
#include "mock_cpu_small.cpp"
#undef main
#include <stdexcept>
#include <chrono>
namespace {
OfxStatus setPN(OfxPropertySetHandle p,const char*n,int c,void*const*v){for(int i=0;i<c;++i)hPropSetPointer(p,n,i,v[i]);return kOfxStatOK;}
OfxStatus setSN(OfxPropertySetHandle p,const char*n,int c,const char*const*v){for(int i=0;i<c;++i)hPropSetString(p,n,i,v[i]);return kOfxStatOK;}
OfxStatus getPN(OfxPropertySetHandle p,const char*n,int c,void**v){for(int i=0;i<c;++i)hPropGetPointer(p,n,i,v+i);return kOfxStatOK;}
OfxStatus getSN(OfxPropertySetHandle p,const char*n,int c,char**v){for(int i=0;i<c;++i)hPropGetString(p,n,i,v+i);return kOfxStatOK;}
const void* fetchV1(OfxPropertySetHandle h,const char*n,int v){return v==1?hFetchSuite(h,n,v):nullptr;}
int passes=0;
void must(bool ok,const char* s){if(!ok){printf("FAIL %s\n",s);fflush(stdout);throw std::runtime_error(s);}++passes;printf("PASS %s\n",s);fflush(stdout);}
void stat(OfxStatus got,const char*s){if(got!=kOfxStatOK){printf("STATUS %s=%d\n",s,got);fflush(stdout);}must(got==kOfxStatOK,s);}
void setup(){initHost();gHost.fetchSuite=fetchV1;gPropSuite.propSetPointerN=setPN;gPropSuite.propSetStringN=setSN;gPropSuite.propGetPointerN=getPN;gPropSuite.propGetStringN=getSN;psSetStr(&gHostProps,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat);}
void instance(OfxPlugin*p,Effect&e,const char*ctx){
 psSetStr(&e.props,kOfxPropType,0,kOfxTypeImageEffect);psSetStr(&e.props,kOfxPropName,0,"AC cel test");psSetStr(&e.props,kOfxImageEffectPropContext,0,ctx);
 psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);psSetInt(&e.props,kOfxPropIsInteractive,0,0);
 stat(p->mainEntry(kOfxActionDescribe,&e,nullptr,nullptr),"describe");
 PropSet c;psSetStr(&c,kOfxImageEffectPropContext,0,ctx);
 stat(p->mainEntry(kOfxImageEffectActionDescribeInContext,&e,reinterpret_cast<OfxPropertySetHandle>(&c),nullptr),"describe context");
 must(e.clips.count("Source")&&e.clips.count("Output"),"source output");
 for(auto&kv:e.clips){auto* c=kv.second;psSetStr(&c->props,kOfxPropName,0,kv.first.c_str());psSetStr(&c->props,kOfxImageEffectPropPixelDepth,0,kOfxBitDepthFloat);psSetStr(&c->props,kOfxImageEffectPropComponents,0,kOfxImageComponentRGBA);psSetStr(&c->props,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);psSetDbl(&c->props,kOfxImagePropPixelAspectRatio,0,1);if(kv.first!="Source"&&kv.first!="Output")c->connected=false;}
 for(auto&kv:e.paramSet.params)psSetStr(&kv.second->props,kOfxPropName,0,kv.first.c_str());
 e.paramSet.initDefaults();stat(p->mainEntry(kOfxActionCreateInstance,&e,nullptr,nullptr),"create");
}
OfxStatus render(OfxPlugin*p,Effect&e,Buffer&o,int x1,int y1,int x2,int y2,bool cu=false,void*stream=nullptr,int other=0,bool bindCPU=true){
 if(bindCPU)o.bind(*e.clips["Output"]);
 PropSet in,out;psSetDbl(&in,kOfxPropTime,0,2);psSetStr(&in,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);
 psSetDbl(&in,kOfxImageEffectPropRenderScale,0,o.sx);psSetDbl(&in,kOfxImageEffectPropRenderScale,1,o.sy);
 int r[]={x1,y1,x2,y2};for(int i=0;i<4;++i)psSetInt(&in,kOfxImageEffectPropRenderWindow,i,r[i]);psSetInt(&in,"OfxImageEffectPropCudaEnabled",0,cu);psSetInt(&in,"OfxImageEffectPropOpenCLEnabled",0,other);if(cu)psSetPtr(&in,"OfxImageEffectPropCudaStream",0,stream);
 return p->mainEntry(kOfxImageEffectActionRender,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&out));
}
OfxStatus full(OfxPlugin*p,Effect&e,Buffer&o,bool cu=false,void*stream=nullptr,bool bindCPU=true){return render(p,e,o,o.x,o.y,o.x+o.w,o.y+o.h,cu,stream,0,bindCPU);}
void setConnected(Effect&e,const char* n,bool on){e.clips[n]->connected=on;psSetInt(&e.clips[n]->props,kOfxImageClipPropConnected,0,on?1:0);}
bool eq(anf::Pixel a,anf::Pixel b){return memcmp(&a,&b,16)==0;}
bool untouched(Buffer&x){for(auto&v:x.data)if(v.r!=-999||v.g!=-999||v.b!=-999||v.a!=-999)return false;return true;}
#ifdef _WIN32
#define CDAPI __stdcall
#else
#define CDAPI
#endif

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



void fillArt(Buffer&src,bool dense){
 for(int y=0;y<src.h;y++)for(int x=0;x<src.w;x++){
  bool b=(x>src.w/3+y/3);
  anf::Pixel q=b?anf::Pixel{.8f,.68f,.44f,1}:anf::Pixel{.22f,.18f,.16f,1};
  if(dense&&((x/16+y/12)%3==0))q={.4f,.7f,.28f,1};
  if(x<src.w/9){q.r*=.25f;q.g*=.25f;q.b*=.25f;q.a=.25f;}
  if(x==15&&y<12)q={8,-1,2,0};
  if(x==33&&y>17&&y<40)q={.95f,.95f,.9f,1};
  if(x==40&&y>17&&y<40)q={.95f,.95f,.9f,1};
  if(x==41&&y>17&&y<40)q={.95f,.95f,.9f,1};
  if(x>75&&x<80&&y<14)q={2.f,-1.f,.4f,1};
  src.at(x,y)=q;
 }
}
void cpuTests(OfxPlugin*p){
 for(const char*ctx:{kOfxImageEffectContextFilter,kOfxImageEffectContextGeneral}){
  Effect e;instance(p,e,ctx);must(e.paramSet.params.count("ProtectFineDetails")&&e.paramSet.params.count("ShowEdgesOnly"),"minimal two artist params");
  Buffer src(257,131,-13,7,true,2,0.5,1),off(257,131,-13,7,false,2,0.5,1),on(257,131,-13,7,true,2,0.5,1),r(257,131,-13,7,false,2,0.5,1);
  fillArt(src,false);src.bind(*e.clips["Source"]);
  setI(e,"ProtectFineDetails",0);setI(e,"ShowEdgesOnly",0);off.fill({-999,-999,-999,-999});stat(full(p,e,off),"detail OFF");
  setI(e,"ProtectFineDetails",1);on.fill({-999,-999,-999,-999});stat(full(p,e,on),"detail ON");
  must(alphaSame(src,off)&&alphaSame(src,on)&&guard(off,-999)&&guard(on,-999),"alpha and padding exact");
  must(diff(src,off)>1e-6,"OFF morphology nonidentity");
  must(eq(src.at(33,26),on.at(33,26))&&eq(src.at(40,26),on.at(40,26))&&eq(src.at(41,26),on.at(41,26)),"fine line one/two pixel exact");
  must(eq(src.at(15,5),off.at(15,5))&&eq(src.at(77,5),off.at(77,5))&&eq(src.at(7,16),off.at(7,16)),"hidden HDR partial preserve");
  r.fill({-999,-999,-999,-999});
  for(int y=0;y<r.h;y+=66)for(int x=0;x<r.w;x+=129)stat(render(p,e,r,r.x+x,r.y+y,r.x+std::min(r.w,x+129),r.y+std::min(r.h,y+66)),"CPU ROI");
  must(same(on,r)&&guard(r,-999),"partition exact negative origin and stride");
  // Same sample grid, metadata PAR / renderScale changes do not rescale native 7px shape.
  src.par=r.par=1;src.sx=r.sx=1;src.sy=r.sy=1;src.bind(*e.clips["Source"]);stat(full(p,e,r),"square PAR / full scale");must(same(on,r),"sample pixel contract metadata invariant");
  src.par=r.par=2;src.sx=r.sx=.5;src.sy=r.sy=1;src.bind(*e.clips["Source"]);
  // Fetch larger backing image but clamp to declared source RoD; compare with exact cropped view.
  const int ix=7,iy=9,cw=src.w-14,ch=src.h-18;
  Buffer cropped(cw,ch,src.x+ix,src.y+iy,false,2,.5,1),croppedOut(cw,ch,src.x+ix,src.y+iy,false,2,.5,1);
  for(int y=0;y<ch;y++)for(int x=0;x<cw;x++)cropped.at(x,y)=src.at(x+ix,y+iy);
  cropped.bind(*e.clips["Source"]);stat(full(p,e,croppedOut),"cropped RoD reference");
  src.bind(*e.clips["Source"]);auto* rodc=e.clips["Source"];rodc->customRod=true;rodc->rod[0]=cropped.x;rodc->rod[1]=cropped.y;rodc->rod[2]=cropped.x+cw;rodc->rod[3]=cropped.y+ch;
  r.fill({-999,-999,-999,-999});stat(render(p,e,r,cropped.x,cropped.y,cropped.x+cw,cropped.y+ch),"larger backing / exact source RoD");
  bool rd=true;for(int y=0;y<r.h;y++)for(int x=0;x<r.pitch;x++){bool inside=x>=ix&&x<ix+cw&&y>=iy&&y<iy+ch;rd&=eq(r.at(x,y),inside?croppedOut.at(x-ix,y-iy):anf::Pixel{-999,-999,-999,-999});}
  must(rd,"RoD origin trim / negative stride / outside untouched");rodc->customRod=false;src.bind(*e.clips["Source"]);
  setI(e,"ShowEdgesOnly",1);stat(full(p,e,r),"debug");must(alphaSame(src,r)&&diff(src,r)>.1,"diagnostic alpha exact");
  setI(e,"ShowEdgesOnly",0);
  Buffer aa(src.w,src.h,src.x,src.y,true,2,.5,1);for(int y=0;y<src.h;y++)for(int x=0;x<src.w;x++)aa.at(x,y)=src.at(x,y);
  aa.bind(*e.clips["Source"]);stat(full(p,e,aa),"CPU alias");must(same(on,aa),"exact alias");
  aa.bind(*e.clips["Output"]);e.clips["Output"]->data=(char*)e.clips["Output"]->data+16;
  must(full(p,e,aa,false,nullptr,false)!=kOfxStatOK&&same(on,aa),"shifted alias reject no write");
  src.bind(*e.clips["Source"]);r.fill({-999,-999,-999,-999});r.bind(*e.clips["Output"]);
  // Source bounds must contain RoD, no tile-seam renormalization.
  auto* sc=e.clips["Source"];sc->customRod=true;sc->rod[0]=src.x-1;sc->rod[1]=src.y;sc->rod[2]=src.x+src.w;sc->rod[3]=src.y+src.h;
  must(full(p,e,r,false,nullptr,false)!=kOfxStatOK&&untouched(r),"missing source RoD rejects without writes");sc->customRod=false;
  e.clips["Output"]->par=1;
  must(full(p,e,r,false,nullptr,false)!=kOfxStatOK&&untouched(r),"mismatched PAR rejects");r.bind(*e.clips["Output"]);
  e.clips["Output"]->sx=1;
  must(full(p,e,r,false,nullptr,false)!=kOfxStatOK&&untouched(r),"mismatched scale rejects");r.bind(*e.clips["Output"]);
  must(full(p,e,r,true,nullptr,false)!=kOfxStatOK&&untouched(r),"host pointer or GPU unsupported reject");
  stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"destroy");
 }
}
void gpuTests(Live&l,OfxPlugin*p,bool fhd,bool dense){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);int w=fhd?1920:257,h=fhd?1080:131;
 Buffer src(w,h,fhd?0:-13,fhd?0:7,!fhd,2,.5,1),cpu(w,h,src.x,src.y,false,2,.5,1),out(w,h,src.x,src.y,!fhd,2,.5,1);
 fillArt(src,dense);src.bind(*e.clips["Source"]);
 DevBuffer ds(l,src),dd(l,out);ds.put();auto bind=[&]{ds.bind(*e.clips["Source"]);dd.bind(*e.clips["Output"]);};
 for(int protect:{0,1}){
  setI(e,"ProtectFineDetails",protect);setI(e,"ShowEdgesOnly",0);src.bind(*e.clips["Source"]);
  auto t=std::chrono::steady_clock::now();stat(full(p,e,cpu),"CPU reference");printf("CPU protect=%d ms=%.6f\n",protect,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
  bind();CU start=nullptr,end=nullptr;l.validate(l.eventCreate(&start,0),"event");l.validate(l.eventCreate(&end,0),"event");
  for(int j=0;j<(fhd?5:1);j++){auto t0=std::chrono::steady_clock::now();l.validate(l.eventRecord(start,l.stream),"start");stat(full(p,e,out,true,l.stream,false),"native device render");l.validate(l.eventRecord(end,l.stream),"end");l.validate(l.eventSync(end),"sync");float ms=0;l.validate(l.elapsed(&ms,start,end),"elapsed");printf("MLAA protect=%d frame=%d event_ms=%.6f wall_ms=%.6f\n",protect,j,ms,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count());}
  l.eventDestroy(start);l.eventDestroy(end);dd.get();compareGPU(cpu,out,"native MLAA CPU/GPU exact",true);must(alphaSame(src,out),"alpha exact");
 }
 if(!fhd){
  Buffer debug(w,h,src.x,src.y,false,2,.5,1);setI(e,"ShowEdgesOnly",1);src.bind(*e.clips["Source"]);stat(full(p,e,debug),"debug CPU oracle");
  bind();stat(full(p,e,out,true,l.stream,false),"debug GPU");l.validate(l.sync(l.stream),"debug sync");dd.get();compareGPU(debug,out,"debug CPU/GPU exact",true);must(alphaSame(src,out),"diagnostic alpha exact");
  setI(e,"ShowEdgesOnly",0);
  out.fill({-999,-999,-999,-999});dd.put();bind();
  for(int y=0;y<h;y+=66)for(int x=0;x<w;x+=129)stat(render(p,e,out,src.x+x,src.y+y,src.x+std::min(w,x+129),src.y+std::min(h,y+66),true,l.stream,0,false),"GPU ROI");
  l.validate(l.sync(l.stream),"sync");dd.get();compareGPU(cpu,out,"GPU ROI negative stride",true);must(guard(out,-999),"GPU ROI padding guard");
  bind();stat(full(p,e,out,true,nullptr,false),"default stream");l.validate(l.sync(nullptr),"sync");dd.get();compareGPU(cpu,out,"default stream exact",true);
  bind();ds.bind(*e.clips["Output"]);stat(full(p,e,src,true,l.stream,false),"GPU source alias");l.validate(l.sync(l.stream),"sync");ds.get();compareGPU(cpu,src,"GPU alias exact",true);
  bind();ds.bind(*e.clips["Output"]);e.clips["Output"]->data=(char*)e.clips["Output"]->data+16;must(full(p,e,src,true,l.stream,false)!=kOfxStatOK,"shifted alias reject");
  l.validate(l.sync(l.stream),"sync");ds.get();compareGPU(cpu,src,"shifted alias no writes",true);
  out.fill({-999,-999,-999,-999});dd.put();bind();src.bind(*e.clips["Source"]);must(full(p,e,out,true,l.stream,false)!=kOfxStatOK,"host pointer reject");l.validate(l.sync(l.stream),"sync");dd.get();must(untouched(out),"host reject untouched");
  bind();must(render(p,e,out,src.x,src.y,src.x+w,src.y+h,true,l.stream,1,false)!=kOfxStatOK,"backend conflict reject");
  l.validate(l.sync(l.stream),"sync");dd.get();must(untouched(out),"backend reject untouched");
 }
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"GPU destroy");
}
}
int main(int argc,char**argv){
 if(argc<2)return 2;setup();
#ifdef _WIN32
 HMODULE lib=LoadLibraryExA(argv[1],nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
 if(!lib)return 1;auto count=reinterpret_cast<int(*)()>(GetProcAddress(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(lib,"OfxGetPlugin"));
#else
 void*lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib){printf("LOAD %s\n",dlerror());return 1;}auto count=reinterpret_cast<int(*)()>(dlsym(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(lib,"OfxGetPlugin"));
#endif
 try{must(count&&get&&count()==1,"one plugin");auto*p=get(0);must(std::string(p->pluginIdentifier)=="com.46slv.ac.mlaapreserve.trial","independent ID");p->setHost(&gHost);stat(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr),"load");
 if(argc==3){Live l;must(l.open(0),"actual CUDA context");std::string m(argv[2]);gpuTests(l,p,m!="gpu",m=="dense");}else cpuTests(p);
 stat(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr),"unload");printf("MLAA OFX HOST QA %d PASS / failures=%d\n",passes+g_checks,g_fails);return g_fails?1:0;
 }catch(std::exception&e){printf("FAIL %s\n",e.what());return 1;}
}
