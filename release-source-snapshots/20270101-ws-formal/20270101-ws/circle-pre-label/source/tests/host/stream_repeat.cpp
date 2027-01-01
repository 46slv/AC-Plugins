#define main prior_mock_main
#include "mock_cpu_small.cpp"
#undef main
#include <stdexcept>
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
void instance(OfxPlugin*p,Effect&e,const char*ctx,int W,int H,int X,int Y,double par,double sx,double sy){
 psSetStr(&e.props,kOfxPropType,0,kOfxTypeImageEffect);
 psSetStr(&e.props,kOfxPropName,0,"Circle Particles");
 psSetStr(&e.props,kOfxImageEffectPropContext,0,ctx);
 psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);psSetInt(&e.props,kOfxPropIsInteractive,0,0);
 psSetDbl(&e.props,kOfxImageEffectPropProjectSize,0,W*par/sx);psSetDbl(&e.props,kOfxImageEffectPropProjectSize,1,H/sy);
 psSetDbl(&e.props,kOfxImageEffectPropProjectOffset,0,X*par/sx);psSetDbl(&e.props,kOfxImageEffectPropProjectOffset,1,Y/sy);
 psSetDbl(&e.props,kOfxImageEffectPropProjectPixelAspectRatio,0,par);
 stat(p->mainEntry(kOfxActionDescribe,&e,nullptr,nullptr),"describe");
 PropSet c;psSetStr(&c,kOfxImageEffectPropContext,0,ctx);
 stat(p->mainEntry(kOfxImageEffectActionDescribeInContext,&e,reinterpret_cast<OfxPropertySetHandle>(&c),nullptr),"context");
 must(e.clips.count("Output")==1&&e.clips.count("Source")==size_t(std::string(ctx)!=kOfxImageEffectContextGenerator),"context clip contract");
 const char* params[]={"particleCount","speed","direction","directionRandom","size","sizeRandom","sizeChange","maxSpeed","lifetime","fadeTime","invisibleGap"};
 must(e.paramSet.params.size()==11&&std::all_of(std::begin(params),std::end(params),[&](auto n){return e.paramSet.params.count(n)==1;}),"original six plus five artist controls");
 for(auto&kv:e.clips){auto*c=kv.second;psSetStr(&c->props,kOfxPropName,0,kv.first.c_str());psSetStr(&c->props,kOfxImageEffectPropPixelDepth,0,kOfxBitDepthFloat);psSetStr(&c->props,kOfxImageEffectPropComponents,0,kOfxImageComponentRGBA);psSetStr(&c->props,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);psSetDbl(&c->props,kOfxImagePropPixelAspectRatio,0,par);}
 for(auto&kv:e.paramSet.params)psSetStr(&kv.second->props,kOfxPropName,0,kv.first.c_str());
 e.paramSet.initDefaults();stat(p->mainEntry(kOfxActionCreateInstance,&e,nullptr,nullptr),"create");
}
OfxStatus render(OfxPlugin*p,Effect&e,Buffer&dst,double t,int x1,int y1,int x2,int y2,bool pm=true,bool gpu=false,void*stream=nullptr,bool bind=true){
 if(bind)dst.bind(*e.clips["Output"],pm);
 PropSet in,out;psSetDbl(&in,kOfxPropTime,0,t);
 psSetStr(&in,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);
 psSetDbl(&in,kOfxImageEffectPropRenderScale,0,dst.sx);psSetDbl(&in,kOfxImageEffectPropRenderScale,1,dst.sy);
 int w[]={x1,y1,x2,y2};for(int i=0;i<4;i++)psSetInt(&in,kOfxImageEffectPropRenderWindow,i,w[i]);
 psSetInt(&in,"OfxImageEffectPropCudaEnabled",0,gpu);psSetInt(&in,"OfxImageEffectPropOpenCLEnabled",0,0);
 if(gpu)psSetPtr(&in,"OfxImageEffectPropCudaStream",0,stream);
 return p->mainEntry(kOfxImageEffectActionRender,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&out));
}
OfxStatus full(OfxPlugin*p,Effect&e,Buffer&d,double t,bool pm=true,bool gpu=false,void*stream=nullptr,bool bind=true){return render(p,e,d,t,d.x,d.y,d.x+d.w,d.y+d.h,pm,gpu,stream,bind);}
bool white(Buffer&b,bool pm=true){bool any=false,frac=false,clear=false;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){auto v=b.at(x,y);float z=pm?v.a:(v.a>0?1.f:0.f);if(v.r!=z||v.g!=z||v.b!=z||!std::isfinite(v.a)||v.a<0||v.a>1)return false;any|=v.a==1;frac|=v.a>0&&v.a<1;clear|=v.a==0;}return any&&frac&&clear;}
void cpuTests(OfxPlugin*p){
 for(const char*ctx:{kOfxImageEffectContextFilter,kOfxImageEffectContextGeneral,kOfxImageEffectContextGenerator}){
  Effect e;instance(p,e,ctx,257,131,-13,7,1.25,.5,.5);
  Buffer s(257,131,-13,7,false,1.25,.5,.5),a(257,131,-13,7,true,1.25,.5,.5),b(257,131,-13,7,false,1.25,.5,.5);
  if(e.clips.count("Source")){s.fill({10,-2,4,.5});s.bind(*e.clips["Source"]);e.clips["Source"]->data=nullptr;}
  // Prove Source supplies extent only: no input pixel buffer.
  setD(e,"size",75);a.fill({-999,-999,-999,-999});stat(full(p,e,a,3.25),"RGBA render with no Source pixels");must(white(a)&&guard(a,-999),"white PMA clean alpha and guard");
  b.fill({-999,-999,-999,-999});
  for(int y=b.y;y<b.y+b.h;y+=44)for(int x=b.x;x<b.x+b.w;x+=64)stat(render(p,e,b,3.25,x,y,std::min(x+64,b.x+b.w),std::min(y+44,b.y+b.h)),"tiled render");
  must(same(a,b)&&guard(b,-999),"ROI exact including negative stride/origin/PAR");
  stat(full(p,e,b,18.5),"different time");must(diff(a,b)>.05,"moving particles");
  stat(full(p,e,b,3.25),"reverse seek");must(same(a,b),"reverse seek exact");
  stat(full(p,e,b,3.25,false),"straight negotiation");must(white(b,false)&&alphaSame(a,b),"straight white and identical alpha");
  setD(e,"speed",0);stat(full(p,e,a,-12),"speed zero negative time");stat(full(p,e,b,20),"speed zero later");must(same(a,b),"speed zero exact");
  setD(e,"lifetime",.75);setD(e,"fadeTime",.16);setD(e,"invisibleGap",.2);setI(e,"sizeChange",1);setD(e,"maxSpeed",75);
  stat(full(p,e,a,7.25),"lifetime + animated size");stat(full(p,e,b,19),"different lifecycle phase");must(diff(a,b)>1e-4,"lifetime/size output changes at zero motion");stat(full(p,e,b,7.25),"lifecycle reverse seek");must(same(a,b)&&white(b),"lifecycle seek exact PMA");
  setI(e,"particleCount",0);stat(full(p,e,b,1),"count zero");bool z=true;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){auto p=b.at(x,y);z&=p.a==0&&p.r==0&&p.g==0&&p.b==0;}must(z,"zero output transparent");
  stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"destroy");
 }
}
void gpuTests(Live&l,OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGenerator,257,131,-13,7,1.25,.5,.5);
 Buffer a(257,131,-13,7,true,1.25,.5,.5),b(257,131,-13,7,false,1.25,.5,.5);DevBuffer dev(l,b);
 setD(e,"size",75);a.fill({-999,-999,-999,-999});stat(full(p,e,a,3.25),"CPU oracle");
 b.fill({-999,-999,-999,-999});dev.put();dev.bind(*e.clips["Output"]);stat(full(p,e,b,3.25,true,true,l.stream,false),"GPU actual callback");
 dev.get();must(white(b)&&guard(b,-999)&&diff(a,b)<1e-4,"GPU CPU alpha/coverage parity");
 printf("GPU maxAbs=%g\n",diff(a,b));
 b.fill({-999,-999,-999,-999});dev.put();dev.bind(*e.clips["Output"]);
 for(int y=b.y;y<b.y+b.h;y+=44)for(int x=b.x;x<b.x+b.w;x+=64)stat(render(p,e,b,3.25,x,y,std::min(x+64,b.x+b.w),std::min(y+44,b.y+b.h),true,true,l.stream,false),"CUDA tile");
 dev.get();must(diff(a,b)<1e-4&&guard(b,-999),"CUDA tile parity and guards");
 setD(e,"lifetime",.75);setD(e,"fadeTime",.16);setD(e,"invisibleGap",.2);setI(e,"sizeChange",1);setD(e,"maxSpeed",65);
 for(double t:{5.25,18.5,5.25}){stat(full(p,e,a,t),"lifecycle CPU reference");dev.bind(*e.clips["Output"]);stat(full(p,e,b,t,true,true,l.stream,false),"lifecycle actual CUDA callback");dev.get();printf("LIFECYCLE GPU maxAbs=%g\n",diff(a,b));must(diff(a,b)<1e-4&&white(b),"lifetime/size/speed-cap GPU parity");}
 setI(e,"particleCount",0);dev.bind(*e.clips["Output"]);stat(full(p,e,b,8,true,true,l.stream,false),"GPU count zero");dev.get();bool z=true;for(int j=0;j<b.h;j++)for(int i=0;i<b.w;i++)z&=b.at(i,j).a==0&&b.at(i,j).r==0;must(z,"CUDA zero transparent");
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"GPU destroy small");
 Effect f;instance(p,f,kOfxImageEffectContextGenerator,1920,1080,0,0,1,1,1);Buffer c(1920,1080),d(1920,1080);DevBuffer dd(l,d);
 setD(f,"lifetime",1.4);setD(f,"fadeTime",.2);setD(f,"invisibleGap",.25);setI(f,"sizeChange",1);setD(f,"maxSpeed",90);
 for(auto group:{0,1,2}){
  if(group==0){setI(f,"particleCount",96);setD(f,"size",14);}
  if(group==1){setI(f,"particleCount",360);setD(f,"size",24);}
  if(group==2){setI(f,"particleCount",1024);setD(f,"size",64);}
  std::vector<double> gt,ct;
  for(int i=0;i<11;i++){
   dd.bind(*f.clips["Output"]);auto st=std::chrono::steady_clock::now();stat(full(p,f,d,i,true,true,l.stream,false),"FHD GPU frame");auto en=std::chrono::steady_clock::now();
   auto cs=std::chrono::steady_clock::now();stat(full(p,f,c,i),"FHD CPU frame");auto ce=std::chrono::steady_clock::now();
   if(i){gt.push_back(std::chrono::duration<double,std::milli>(en-st).count());ct.push_back(std::chrono::duration<double,std::milli>(ce-cs).count());}
  }
  dd.get();must(diff(c,d)<1e-4&&white(d),"FHD GPU last frame parity");
  std::sort(gt.begin(),gt.end());std::sort(ct.begin(),ct.end());
  printf("FHD CUDA group %d callback median %.3fms max %.3fms; CPU median %.3fms max %.3fms, maxAbs %g\n",group,gt[gt.size()/2],gt.back(),ct[ct.size()/2],ct.back(),diff(c,d));
 }
 stat(p->mainEntry(kOfxActionDestroyInstance,&f,nullptr,nullptr),"GPU destroy FHD");
}

void repeat(Live&l,OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGenerator,1920,1080,0,0,1,1,1);
 Buffer a(1920,1080),b(1920,1080),base(1920,1080);DevBuffer dd(l,b);
 auto config=[&](int count,double size,double speed,double life,int change){setI(e,"particleCount",count);setD(e,"size",size);setD(e,"speed",speed);setD(e,"lifetime",life);setI(e,"sizeChange",change);};
 auto run=[&](double t){dd.bind(*e.clips["Output"]);auto z=full(p,e,b,t,true,true,l.stream,false);if(z!=kOfxStatOK)throw std::runtime_error("callback failed");dd.get();};
 config(512,14,100,0,0);stat(full(p,e,a,7),"repeat CPU oracle");run(7);base=b;
 int mismatch=0,oracle=0;long long maxPx=0;double maxV=0;
 for(int i=0;i<80;i++){
  config(1024,64,75,1.4,1);run(20+i%7);
  config(96,10,200,.7,1);run(-3-i%5);
  config(512,14,100,0,0);run(7);
  long long px=0;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++)if(b.at(x,y).a!=base.at(x,y).a)px++;
  auto d=diff(a,b);oracle+=d>1e-4;mismatch+=px>0;maxPx=std::max(maxPx,px);maxV=std::max(maxV,double(d));
  if(px||d>1e-4)printf("REPEAT index=%d changed=%lld maxOracle=%g\n",i,px,d);
 }
 printf("REPEAT 80 mismatch=%d oracleFail=%d maxChanged=%lld maxOracle=%g initialOracle=%g\n",mismatch,oracle,maxPx,maxV,diff(a,base));
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"repeat destroy");
 if(mismatch||oracle||diff(a,base)>1e-4)throw std::runtime_error("unstable repeat");
}

}
int main(int argc,char**argv){
 if(argc<2)return 2;setup();
#ifdef _WIN32
 HMODULE lib=LoadLibraryExA(argv[1],nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
 if(!lib)return 1;auto cnt=reinterpret_cast<int(*)()>(GetProcAddress(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(lib,"OfxGetPlugin"));
#else
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib){printf("LOAD %s\n",dlerror());return 1;}auto cnt=reinterpret_cast<int(*)()>(dlsym(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(lib,"OfxGetPlugin"));
#endif
 try{must(cnt&&get&&cnt()==1,"one plugin");auto*p=get(0);must(std::string(p->pluginIdentifier)=="com.46slv.animefx.circleparticles.trial","fixed independent ID");p->setHost(&gHost);stat(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr),"load");
 if(argc==3){Live l;must(l.open(0),"actual CUDA context");if(std::string(argv[2])=="repeat")repeat(l,p);else gpuTests(l,p);}else cpuTests(p);
 stat(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr),"unload");printf("CIRCLE OFX HOST PASS %d failures=%d\n",passes,g_fails);return g_fails?1:0;
 }catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
