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
void paletteTests(OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);must(e.clips.count("SelectionA")&&e.clips.count("SelectionB")&&e.paramSet.params.count("A5"),"palette controls / General masks");
 Buffer src(257,131,-13,7,true),o(257,131,-13,7,false),r(257,131,-13,7,true);
 const anf::Pixel colors[7]={{232/255.f,219/255.f,200/255.f,1},{213/255.f,190/255.f,165/255.f,1},{210/255.f,176/255.f,139/255.f,1},{172/255.f,170/255.f,163/255.f,1},{85/255.f,85/255.f,69/255.f,1},{137/255.f,108/255.f,100/255.f,1},{87/255.f,74/255.f,70/255.f,1}};
 setI(e,"countA",4);setI(e,"enableB",1);for(int j=0;j<5;++j){char n[16];snprintf(n,sizeof(n),"A%d",j+1);setRGB(e,n,colors[j].r,colors[j].g,colors[j].b);}
 setRGB(e,"B1",colors[5].r,colors[5].g,colors[5].b);setRGB(e,"B2",colors[6].r,colors[6].g,colors[6].b);
 setD(e,"width",23.6);setD(e,"amount",1);
 for(int y=0;y<src.h;++y)for(int x=0;x<src.w;++x){int j=y<90?std::min(4,x/52):5+(x>=128);auto c=colors[j];if(y<12){c.r*=.5f;c.g*=.5f;c.b*=.5f;c.a=.5f;}src.at(x,y)=c;}
 // Protected line, transparent hole, unrelated color, and isolated selected speck.
 for(int y=20;y<35;++y)src.at(120,y)={.02f,.03f,.025f,1};
 src.at(5,5)={6,-1,2,0};src.at(10,10)={-.3f,3.f,.2f,1};src.at(40,40)={0,0,0,0};src.bind(*e.clips["Source"]);
 o.fill({-999,-999,-999,-999});stat(full(p,e,o),"palette 5+2 fast boundary actual DLL");
 must(alphaSame(src,o)&&guard(o,-999),"source alpha/padding exact");must(diff(src,o)>.01,"selected color gradient nonidentity");
 must(eq(src.at(120,25),o.at(120,25))&&eq(src.at(5,5),o.at(5,5))&&eq(src.at(10,10),o.at(10,10))&&eq(src.at(40,40),o.at(40,40)),"ink / transparent hidden / HDR other / hole exact");
 r.fill({-999,-999,-999,-999});stat(render(p,e,r,r.x+17,r.y+8,r.x+190,r.y+80),"palette ROI negative stride");
 bool scope=true;for(int y=0;y<r.h;++y)for(int x=0;x<r.w;++x){if(x>=17&&x<190&&y>=8&&y<80)scope&=eq(r.at(x,y),o.at(x,y));else scope&=r.at(x,y).r==-999;}
 must(scope&&guard(r,-999),"ROI exact and outside untouched");
 // Explicit cropped alpha-only selection A includes left half, only changes domain there.
 std::vector<float> matte(size_t(100)*src.h,1.f);auto*c=e.clips["SelectionA"];c->data=matte.data();c->x1=src.x;c->x2=src.x+100;c->y1=src.y;c->y2=src.y+src.h;c->rowBytes=100*4;c->components=kOfxImageComponentAlpha;setConnected(e,"SelectionA",true);
 stat(full(p,e,r),"General cropped alpha matte");
 bool unmodified=true;for(int y=0;y<90;++y)for(int x=100;x<src.w;++x)unmodified&=eq(src.at(x,y),r.at(x,y));must(unmodified,"outside cropped matte exact");setConnected(e,"SelectionA",false);
 setD(e,"amount",0);stat(full(p,e,r),"palette amount zero");must(same(src,r),"palette identity exact");setD(e,"amount",1);
 r.fill({-999,-999,-999,-999});must(render(p,e,r,r.x,r.y,r.x+r.w,r.y+r.h,true,nullptr)!=kOfxStatOK&&untouched(r),"non-device CUDA pointer rejected no write");
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"palette destroy");
}
void directTests(OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);
 must(e.paramSet.params.count("width")&&!e.paramSet.params.count("toneBalance"),"fast artist controls");
 Buffer padded(257,131,-13,7,true),tight(257,131,-13,7,false),outA(257,131,-13,7,true),outB(257,131,-13,7,false);
 tight.pitch=tight.w;tight.data.resize(size_t(tight.w)*tight.h);
 const anf::Pixel col[3]={{.92f,.8f,.7f,1},{.66f,.52f,.39f,1},{.3f,.25f,.2f,1}};
 setI(e,"countA",2);setI(e,"enableB",0);
 for(int j=0;j<3;j++){char n[16];snprintf(n,sizeof(n),"A%d",j+1);setRGB(e,n,col[j].r,col[j].g,col[j].b);}
 setD(e,"width",23.6);
 for(int y=0;y<tight.h;++y)for(int x=0;x<tight.w;++x){
  auto c=col[x<160?0:x<210?1:2];float a=(x+y)%5?.85f:.3f;
  if(x<10||y<4){a=0;c={3.f,-2.f,9.f,0};}else {c.r*=a;c.g*=a;c.b*=a;c.a=a;}
  padded.at(x,y)=tight.at(x,y)=c;
 }
 std::vector<float> mask(size_t(tight.w)*tight.h),pMask(size_t(tight.w+3)*tight.h,-999);
 for(int y=0;y<tight.h;++y)for(int x=0;x<tight.w;++x){
  float a=tight.at(x,y).a;float m=(x>=12&&x<246&&y>=8&&y<122)?a*.75f:0;
  mask[size_t(y)*tight.w+x]=m;pMask[size_t(tight.h-1-y)*(tight.w+3)+x]=m;
 }
 auto*m=e.clips["SelectionA"];setConnected(e,"SelectionA",true);
 auto bindMask=[&](bool direct){
  m->x1=tight.x;m->x2=tight.x+tight.w;m->y1=tight.y;m->y2=tight.y+tight.h;
  m->data=direct?static_cast<void*>(mask.data()):static_cast<void*>(pMask.data()+size_t(tight.h-1)*(tight.w+3));
  m->rowBytes=(direct?tight.w:-(tight.w+3))*4;m->components=kOfxImageComponentAlpha;m->par=1;m->sx=1;m->sy=1;
 };
 for(double width:{4.,24.,48.}){
  setD(e,"width",width);
  outA.fill({-999,-999,-999,-999});outB.fill({-999,-999,-999,-999});
  padded.bind(*e.clips["Source"]);bindMask(false);stat(full(p,e,outA),"copied negative/padded sources and alpha");
  tight.bind(*e.clips["Source"]);bindMask(true);stat(full(p,e,outB),"direct contiguous RGBA/Alpha");
  must(same(outA,outB)&&alphaSame(tight,outB)&&guard(outA,-999)&&guard(outB,-999),"direct/copy actual host bit exact scope");
  must(diff(tight,outB)>.001,"nonidentity");
 }
 // Source/Output same exact contiguous buffer alias. Solver writes after its independent result.
 tight.bind(*e.clips["Source"]);bindMask(true);stat(full(p,e,outB),"alias reference");
 stat(full(p,e,tight),"contiguous in-place alias");must(same(tight,outB),"direct same-buffer alias bit exact");
 // Positive padded and negative row paths exercised above. Check own ROI not written outside.
 tight.bind(*e.clips["Source"]);bindMask(true);outA.fill({-999,-999,-999,-999});stat(full(p,e,outB),"partial reference");
 stat(render(p,e,outA,-7,14,120,92),"partial ROI direct source");bool ok=true;
 for(int y=0;y<outA.h;++y)for(int x=0;x<outA.w;++x){int X=x+outA.x,Y=y+outA.y;if(X>=-7&&X<120&&Y>=14&&Y<92)ok&=eq(outA.at(x,y),outB.at(x,y));else ok&=outA.at(x,y).r==-999;}
 must(ok&&guard(outA,-999),"direct partial ROI outside untouched");
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"direct destroy");
}
void canonicalAxes(OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);
 setI(e,"countA",1);setI(e,"enableB",0);setD(e,"width",24);
 setRGB(e,"A1",.9,.8,.7);setRGB(e,"A2",.4,.3,.2);
 for(int axis=0;axis<2;++axis){
  double par=axis==0?2.:1.,sx=axis==0?.5:1.,sy=axis==1?.5:1.;
  Buffer src(160,96,-31,11,true,par,sx,sy),dst(160,96,-31,11,false,par,sx,sy),partial(160,96,-31,11,true,par,sx,sy);
  for(int y=0;y<src.h;++y)for(int x=0;x<src.w;++x){bool b=axis==0?x>=80:y>=48;src.at(x,y)=b?anf::Pixel{.4f,.3f,.2f,1}:anf::Pixel{.9f,.8f,.7f,1};}
  src.bind(*e.clips["Source"]);dst.fill({-999,-999,-999,-999});stat(full(p,e,dst),"canonical anisotropic host render");
  double max=0;for(int y=0;y<src.h;++y)for(int x=0;x<src.w;++x){double d=axis==0?(x-79.5)*par/sx:(y-47.5)/sy,t=std::clamp((d+12.)/24.,0.,1.);double v=.9+(.4-.9)*(t*t*(3-2*t));max=std::max(max,std::abs(dst.at(x,y).r-v));}
  printf("CANONICAL HOST %s max_abs %g\n",axis==0?"PAR2/SX.5 vertical":"SY.5 horizontal",max);must(max<2e-6&&alphaSame(src,dst)&&guard(dst,-999),"canonical signed half face independent oracle");
  partial.fill({-999,-999,-999,-999});stat(render(p,e,partial,-21,25,62,94),"anisotropic partial window");bool ok=true;
  for(int y=0;y<partial.h;++y)for(int x=0;x<partial.w;++x){int X=x+partial.x,Y=y+partial.y;if(X>=-21&&X<62&&Y>=25&&Y<94)ok&=eq(partial.at(x,y),dst.at(x,y));else ok&=partial.at(x,y).r==-999;}
  must(ok&&guard(partial,-999),"canonical negative origin and partial ROI exact");
 }
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"canonical destroy");
}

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



void fastGPU(Live&l,OfxPlugin*p,bool fullHD,bool wide=false,bool dense=false){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);
 setI(e,"countA",4);setI(e,"enableB",1);setD(e,"width",dense?100:wide?64:23.6);setD(e,"amount",.9);
 const anf::Pixel col[]={{.92f,.8f,.7f,1},{.81f,.65f,.52f,1},{.58f,.45f,.32f,1},{.41f,.32f,.25f,1},{.28f,.24f,.2f,1},{.53f,.42f,.38f,1},{.34f,.29f,.27f,1}};
 for(int j=0;j<5;++j){char n[16];snprintf(n,sizeof(n),"A%d",j+1);setRGB(e,n,col[j].r,col[j].g,col[j].b);}setRGB(e,"B1",col[5].r,col[5].g,col[5].b);setRGB(e,"B2",col[6].r,col[6].g,col[6].b);
 int w=fullHD?1920:wide?321:257,h=fullHD?1080:wide?241:131,X0=fullHD?0:-13,Y0=fullHD?0:7;
 Buffer src(w,h,X0,Y0,!fullHD),a(w,h,X0,Y0,!fullHD),b(w,h,X0,Y0,false),cpu(w,h,X0,Y0,false),gpu(w,h,X0,Y0,!fullHD);
 for(int y=0;y<h;++y)for(int x=0;x<w;++x){
  int j=y<h*3/4?std::min(4,x*5/w):5+(x>=w/2);auto c=col[j];float alpha=(x+y)%5?.85f:.5f;
  bool inside=dense||!fullHD||((x-980)*(x-980)/3+(y-520)*(y-520)/6<50000);
  if(!inside||((x==w/3)&&(y<h/4))){alpha=0;c={1.f,-2.f,9.f,0};}else {c.r*=alpha;c.g*=alpha;c.b*=alpha;c.a=alpha;}
  src.at(x,y)=c;a.at(x,y)={0,0,0,y<h*3/4?alpha:0};b.at(x,y)={0,0,0,y>=h*3/4?alpha:0};
 }
 src.bind(*e.clips["Source"]);a.bind(*e.clips["SelectionA"]);b.bind(*e.clips["SelectionB"]);setConnected(e,"SelectionA",true);setConnected(e,"SelectionB",true);
 auto t=std::chrono::steady_clock::now();stat(full(p,e,cpu),"CPU reference");printf("CPU reference ms %.6f\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());must(diff(src,cpu)>.001,"reference nonidentity");
 DevBuffer ds(l,src),da(l,a),db(l,b),dg(l,gpu);ds.put();da.put();db.put();
 auto bind=[&](){ds.bind(*e.clips["Source"]);da.bind(*e.clips["SelectionA"]);db.bind(*e.clips["SelectionB"]);};
 bind();gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
 CU start=nullptr,end=nullptr;l.validate(l.eventCreate(&start,0),"event");l.validate(l.eventCreate(&end,0),"event");
 for(int j=0;j<(fullHD?5:1);++j){
  auto w0=std::chrono::steady_clock::now();l.validate(l.eventRecord(start,l.stream),"start");
  stat(full(p,e,gpu,true,l.stream,false),"actual CUDA wavefront");l.validate(l.eventRecord(end,l.stream),"end");l.validate(l.eventSync(end),"sync");float ms=0;l.validate(l.elapsed(&ms,start,end),"elapsed");
  printf("FAST frame %d event_ms=%.6f wall_ms=%.6f\n",j,ms,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-w0).count());
 }
 l.eventDestroy(start);l.eventDestroy(end);dg.get();compareGPU(cpu,gpu,"fast actual CPU/GPU",true);must(alphaSame(src,gpu)&&guard(gpu,-999),"fast actual alpha guard");
 if(!fullHD){
  gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
  for(int y=0;y<h;y+=66)for(int x=0;x<w;x+=129)stat(render(p,e,gpu,X0+x,Y0+y,X0+std::min(w,x+129),Y0+std::min(h,y+66),true,l.stream,0,false),"GPU window");
  l.validate(l.sync(l.stream),"window sync");dg.get();compareGPU(cpu,gpu,"fast GPU windows",true);
  gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);stat(full(p,e,gpu,true,nullptr,false),"default stream");l.validate(l.sync(nullptr),"default sync");dg.get();compareGPU(cpu,gpu,"fast default stream",true);
  // Explicit independently weighted cropped Alpha clip with negative stride.
  const int mw=w-20,mh=h-10;std::vector<float> alpha(size_t(mw)*mh);
  for(int y=0;y<mh;++y)for(int x=0;x<mw;++x)alpha[size_t(y)*mw+x]=(x%5==0)?0.f:.66f;
  struct AlphaDevice{Live& l;DP ptr=0;~AlphaDevice(){if(ptr){l.sync(l.stream);l.free(ptr);}}} mdev{l};
  l.validate(l.alloc(&mdev.ptr,alpha.size()*sizeof(float)),"alpha alloc");l.validate(l.upload(mdev.ptr,alpha.data(),alpha.size()*sizeof(float)),"alpha upload");
  auto* mask=e.clips["SelectionA"];mask->components=kOfxImageComponentAlpha;mask->x1=X0+10;mask->x2=X0+w-10;mask->y1=Y0+5;mask->y2=Y0+h-5;mask->rowBytes=-mw*4;mask->par=1;mask->sx=1;mask->sy=1;
  mask->data=alpha.data()+size_t(mh-1)*mw;
  setI(e,"maskMode",1);src.bind(*e.clips["Source"]);b.bind(*e.clips["SelectionB"]);stat(full(p,e,cpu),"CPU cropped independent alpha");
  ds.bind(*e.clips["Source"]);db.bind(*e.clips["SelectionB"]);mask->data=reinterpret_cast<void*>(uintptr_t(mdev.ptr+size_t(mh-1)*mw*4));gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
  stat(full(p,e,gpu,true,l.stream,false),"GPU cropped independent alpha");l.validate(l.sync(l.stream),"alpha sync");dg.get();compareGPU(cpu,gpu,"cropped Alpha negative stride independent matte",true);
  // Restore original RGBA/extracted-mask family before alias and rejects.
  mask->components=kOfxImageComponentRGBA;setI(e,"maskMode",0);src.bind(*e.clips["Source"]);a.bind(*e.clips["SelectionA"]);b.bind(*e.clips["SelectionB"]);stat(full(p,e,cpu),"restore CPU reference");
  ds.put();bind();ds.bind(*e.clips["Output"]);stat(full(p,e,src,true,l.stream,false),"GPU source alias");l.validate(l.sync(l.stream),"alias sync");ds.get();compareGPU(cpu,src,"fast GPU alias",true);
  bind();gpu.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);src.bind(*e.clips["Source"]);must(full(p,e,gpu,true,l.stream,false)!=kOfxStatOK,"host pointer reject");l.validate(l.sync(l.stream),"reject sync");dg.get();must(untouched(gpu),"reject no write");
  bind();must(render(p,e,gpu,X0,Y0,X0+w,Y0+h,true,l.stream,1,false)!=kOfxStatOK,"backend conflict reject");l.validate(l.sync(l.stream),"reject sync");dg.get();must(untouched(gpu),"backend reject no write");
  bind();ds.bind(*e.clips["Output"]);e.clips["Output"]->data=(char*)e.clips["Output"]->data+16;must(full(p,e,src,true,l.stream,false)!=kOfxStatOK,"shifted alias reject");l.validate(l.sync(l.stream),"reject sync");ds.get();compareGPU(cpu,src,"shifted alias no source write",true);
 }
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"GPU fast destroy");
}

}
int main(int argc,char**argv){
 if(argc<2)return 2;setup();
#ifdef _WIN32
 HMODULE lib=LoadLibraryExA(argv[1],nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
 if(!lib){printf("LOAD %lu\n",GetLastError());return 1;}
 auto count=reinterpret_cast<int(*)()>(GetProcAddress(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(lib,"OfxGetPlugin"));
#else
 void* lib=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!lib){printf("LOAD %s\n",dlerror());return 1;}
 auto count=reinterpret_cast<int(*)()>(dlsym(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(lib,"OfxGetPlugin"));
#endif
 try{must(count&&get&&count()==1,"1 independent OFX plugin");auto*p=get(0);must(std::string(p->pluginIdentifier)=="com.46slv.ac.celpalette.fastboundarytrial","independent Fast Boundary ID");
 p->setHost(&gHost);stat(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr),"load");
 if(argc==3){Live l;must(l.open(0),"test-owned CUDA context");std::string mode(argv[2]);fastGPU(l,p,mode=="fhd"||mode=="dense",mode=="regionwide",mode=="dense");}else{paletteTests(p);directTests(p);canonicalAxes(p);}stat(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr),"unload");
 printf("DIRECT HOST QA %d PASS / failures=%d\n",passes+g_checks,g_fails);return g_fails?1:0;
 }catch(std::exception&e){printf("FAIL %s\n",e.what());return 1;}
}
