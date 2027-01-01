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
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);must(e.clips.count("SelectionA")&&e.clips.count("SelectionB")&&e.paramSet.params.count("mode")&&e.paramSet.params.count("A5"),"palette controls / General masks");
 Buffer src(257,131,-13,7,true),o(257,131,-13,7,false),r(257,131,-13,7,true);
 const anf::Pixel colors[7]={{232/255.f,219/255.f,200/255.f,1},{213/255.f,190/255.f,165/255.f,1},{210/255.f,176/255.f,139/255.f,1},{172/255.f,170/255.f,163/255.f,1},{85/255.f,85/255.f,69/255.f,1},{137/255.f,108/255.f,100/255.f,1},{87/255.f,74/255.f,70/255.f,1}};
 setI(e,"countA",4);setI(e,"enableB",1);for(int j=0;j<5;++j){char n[16];snprintf(n,sizeof(n),"A%d",j+1);setRGB(e,n,colors[j].r,colors[j].g,colors[j].b);}
 setRGB(e,"B1",colors[5].r,colors[5].g,colors[5].b);setRGB(e,"B2",colors[6].r,colors[6].g,colors[6].b);
 setD(e,"width",23.6);setD(e,"amount",1);setI(e,"mode",0);
 for(int y=0;y<src.h;++y)for(int x=0;x<src.w;++x){int j=y<90?std::min(4,x/52):5+(x>=128);auto c=colors[j];if(y<12){c.r*=.5f;c.g*=.5f;c.b*=.5f;c.a=.5f;}src.at(x,y)=c;}
 // Protected line, transparent hole, unrelated color, and isolated selected speck.
 for(int y=20;y<35;++y)src.at(120,y)={.02f,.03f,.025f,1};
 src.at(5,5)={6,-1,2,0};src.at(10,10)={-.3f,3.f,.2f,1};src.at(40,40)={0,0,0,0};src.bind(*e.clips["Source"]);
 o.fill({-999,-999,-999,-999});stat(full(p,e,o),"palette 5+2 continuous actual DLL");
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
 r.fill({-999,-999,-999,-999});must(render(p,e,r,r.x,r.y,r.x+r.w,r.y+r.h,true,nullptr)!=kOfxStatOK&&untouched(r),"palette CUDA unsupported no write");
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"palette destroy");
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


void deltaFill(Buffer&s,Buffer&a0,Buffer&a1,Buffer&b0,Buffer&b1){
 for(int y=0;y<s.h;++y)for(int x=0;x<s.w;++x){
  float A=float((x+y)%6)/5.f;float ca=.25f*A,cb=.125f*A,ink=A-ca-cb;
  s.at(x,y)={ca*.8f+cb*.6f+ink*.1f,ca*.7f+cb*.2f+ink*.08f,ca*.5f+cb*.4f+ink*.05f,A};
  a0.at(x,y)={ca*.8f,ca*.7f,ca*.5f,ca};a1.at(x,y)={.4f,.3f,1.1f,ca}; // after straight
  b0.at(x,y)={.6f,.2f,.4f,cb};b1.at(x,y)={cb*.1f,cb*.8f,cb*.3f,cb};
 }
}
void bindCPU(Effect&e,Buffer&s,Buffer&a0,Buffer&a1,Buffer&b0,Buffer&b1){
 s.bind(*e.clips["Source"]);a0.bind(*e.clips["BeforeA"]);a1.bind(*e.clips["AfterA"],false);b0.bind(*e.clips["BeforeB"],false);b1.bind(*e.clips["AfterB"]);
 for(auto n:{"BeforeA","AfterA","BeforeB","AfterB"})setConnected(e,n,true);
}
void checkOracle(Buffer&s,Buffer&o,bool two,float amount){
 bool ok=true;double max=0;
 for(int y=0;y<s.h;++y)for(int x=0;x<s.w;++x){
  auto z=s.at(x,y),v=o.at(x,y);double A=z.a,ca=A*.25,cb=two?A*.125:0.;
  double rr=z.r+amount*(ca*(.4-.8)+cb*(.1-.6)),gg=z.g+amount*(ca*(.3-.7)+cb*(.8-.2)),bb=z.b+amount*(ca*(1.1-.5)+cb*(.3-.4));
  max=std::max({max,std::abs(v.r-rr),std::abs(v.g-gg),std::abs(v.b-bb)});ok&=v.a==z.a&&std::abs(v.r-rr)<1e-6&&std::abs(v.g-gg)<1e-6&&std::abs(v.b-bb)<1e-6;
 }
 printf("Known component independent oracle max_abs=%g\n",max);must(ok,"known component oracle");
}
static const char* dumpPath=nullptr;
void deltaTests(OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);must(e.clips.count("BeforeA")&&e.clips.count("AfterA")&&e.clips.count("BeforeB")&&e.clips.count("AfterB"),"four named branches");
 Buffer s(157,93,-13,7,true),a0(157,93,-13,7,true),a1(157,93,-13,7,false),b0(157,93,-13,7,false),b1(157,93,-13,7,true),o(157,93,-13,7,true),r(157,93,-13,7,false);
 deltaFill(s,a0,a1,b0,b1);bindCPU(e,s,a0,a1,b0,b1);setD(e,"amount",.8);
 o.fill({-999,-999,-999,-999});stat(full(p,e,o),"component exact CPU full");checkOracle(s,o,true,.8f);must(alphaSame(s,o)&&guard(o,-999),"component alpha/guard");
 if(dumpPath){FILE* fp=fopen(dumpPath,"wb");must(fp!=nullptr,"parity dump open"); for(int y=0;y<o.h;++y)for(int x=0;x<o.w;++x){auto &px=o.at(x,y); if(fwrite(&px,sizeof(px),1,fp)!=1)throw std::runtime_error("short write");} fclose(fp);}

 r.fill({-999,-999,-999,-999});stat(render(p,e,r,-7,13,120,84),"component ROI");bool scope=true;
 for(int y=0;y<r.h;++y)for(int x=0;x<r.w;++x){int X=x+r.x,Y=y+r.y;if(X>=-7&&X<120&&Y>=13&&Y<84)scope&=eq(r.at(x,y),o.at(x,y));else scope&=r.at(x,y).r==-999;}
 must(scope&&guard(r,-999),"component ROI scope");
 // Exact old/new identity, including mixed straight / PM association.
 a0.bind(*e.clips["AfterA"]);b0.bind(*e.clips["AfterB"],false);stat(full(p,e,r),"same before/after");must(same(s,r),"identical old/new bit exact");
 bindCPU(e,s,a0,a1,b0,b1);setConnected(e,"AfterA",false);r.fill({-999,-999,-999,-999});must(full(p,e,r)!=kOfxStatOK&&untouched(r),"missing one before/after no write");
 bindCPU(e,s,a0,a1,b0,b1);
 // Parent's independent exact oracle for mixed fill+ink.
 setConnected(e,"BeforeB",false);setConnected(e,"AfterB",false);setD(e,"amount",1);
 s.at(10,10)={.1375f,.1375f,.1375f,.5f};a0.at(10,10)={.1f,.1f,.1f,.125f};a1.at(10,10)={.4f,.4f,.4f,.125f};
 stat(full(p,e,r),"parent mixed ink example");auto q=r.at(10,10);must(std::abs(q.r-.0875f)<1e-7&&q.a==.5f,"P=.0875 alpha=.5 vs naive .153125");
 a1.at(10,10).a=.2f;stat(full(p,e,r),"unsafe coverage hold");must(eq(s.at(10,10),r.at(10,10)),"changed coverage hold");
 setD(e,"amount",0);stat(full(p,e,r),"zero amount");must(same(s,r),"zero amount exact");
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"component destroy");
}
void gpuDelta(Live&l,OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);
 Buffer s(257,131,-13,7,true),a0(257,131,-13,7,true),a1(257,131,-13,7,false),b0(257,131,-13,7,false),b1(257,131,-13,7,true),c(257,131,-13,7,false),g(257,131,-13,7,true);
 deltaFill(s,a0,a1,b0,b1);bindCPU(e,s,a0,a1,b0,b1);setD(e,"amount",.8);stat(full(p,e,c),"CPU reference");checkOracle(s,c,true,.8f);
 DevBuffer ds(l,s),da0(l,a0),da1(l,a1),db0(l,b0),db1(l,b1),dg(l,g);
 ds.put();da0.put();da1.put();db0.put();db1.put();
 auto bind=[&](){ds.bind(*e.clips["Source"]);da0.bind(*e.clips["BeforeA"]);da1.bind(*e.clips["AfterA"],false);db0.bind(*e.clips["BeforeB"],false);db1.bind(*e.clips["AfterB"]);};
 bind();g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
 stat(full(p,e,g,true,l.stream,false),"true CUDA full");l.validate(l.sync(l.stream),"sync");dg.get();compareGPU(c,g,"component full mixed PM/straight",true);must(alphaSame(s,g)&&guard(g,-999),"CUDA alpha/padding");
 g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
 for(int yy=0;yy<g.h;yy+=33)for(int xx=0;xx<g.w;xx+=59)stat(render(p,e,g,g.x+xx,g.y+yy,g.x+std::min(g.w,xx+59),g.y+std::min(g.h,yy+33),true,l.stream,0,false),"CUDA partition");
 l.validate(l.sync(l.stream),"partition");dg.get();compareGPU(c,g,"partition parity",true);
 g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);stat(full(p,e,g,true,nullptr,false),"default stream");l.validate(l.sync(nullptr),"default");dg.get();compareGPU(c,g,"default stream parity",true);
 ds.put();bind();ds.bind(*e.clips["Output"]);stat(full(p,e,s,true,l.stream,false),"source/output alias");l.validate(l.sync(l.stream),"alias");ds.get();compareGPU(c,s,"source alias parity",true);
 deltaFill(s,a0,a1,b0,b1);ds.put();bind();g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);s.bind(*e.clips["Source"]);
 must(full(p,e,g,true,l.stream,false)!=kOfxStatOK,"CPU pointer rejected");l.validate(l.sync(l.stream),"reject");dg.get();must(untouched(g),"CPU pointer no write");
 bind();dg.bind(*e.clips["Output"]);must(render(p,e,g,g.x,g.y,g.x+g.w,g.y+g.h,true,l.stream,1,false)!=kOfxStatOK,"backend conflict");l.validate(l.sync(l.stream),"reject");dg.get();must(untouched(g),"backend conflict no write");
 setConnected(e,"AfterA",false);must(full(p,e,g,true,l.stream,false)!=kOfxStatOK,"missing pair CUDA rejected");l.validate(l.sync(l.stream),"reject");dg.get();must(untouched(g),"missing pair no write");setConnected(e,"AfterA",true);
 bind();ds.bind(*e.clips["Output"]);e.clips["Output"]->data=(char*)e.clips["Output"]->data+16;must(full(p,e,s,true,l.stream,false)!=kOfxStatOK,"shifted alias reject");l.validate(l.sync(l.stream),"reject");ds.get();
 Buffer orig(257,131,-13,7,true),oa(257,131,-13,7,true),na(257,131,-13,7,false),ob(257,131,-13,7,false),nb(257,131,-13,7,true);deltaFill(orig,oa,na,ob,nb);must(same(orig,s),"rejected alias source exact");
 stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"CUDA destroy");
}
void gpuFHD(Live&l,OfxPlugin*p){
 Effect e;instance(p,e,kOfxImageEffectContextGeneral);
 Buffer s(1920,1080,0,0,false),a0(1920,1080,0,0,false),a1(1920,1080,0,0,false),b0(1920,1080,0,0,false),b1(1920,1080,0,0,false),c(1920,1080,0,0,false),g(1920,1080,0,0,false);
 deltaFill(s,a0,a1,b0,b1);bindCPU(e,s,a0,a1,b0,b1);setConnected(e,"BeforeB",false);setConnected(e,"AfterB",false);
 auto t=std::chrono::steady_clock::now();stat(full(p,e,c),"FHD CPU ref");printf("FHD CPU MS %.6f\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());checkOracle(s,c,false,1);
 DevBuffer ds(l,s),da(l,a0),db(l,a1),dg(l,g);ds.put();da.put();db.put();ds.bind(*e.clips["Source"]);da.bind(*e.clips["BeforeA"]);db.bind(*e.clips["AfterA"],false);
 g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
 CU start=nullptr,end=nullptr;l.validate(l.eventCreate(&start,0),"event");l.validate(l.eventCreate(&end,0),"event");
 for(int i=0;i<5;++i){auto a=std::chrono::steady_clock::now();l.validate(l.eventRecord(start,l.stream),"start");stat(full(p,e,g,true,l.stream,false),"FHD actual component CUDA");l.validate(l.eventRecord(end,l.stream),"end");l.validate(l.eventSync(end),"wait");float ms=0;l.validate(l.elapsed(&ms,start,end),"elapsed");printf("FHD frame %d event_ms=%.6f wall_ms=%.6f\n",i,ms,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count());}
 l.eventDestroy(start);l.eventDestroy(end);dg.get();compareGPU(c,g,"FHD actual parity",true);must(alphaSame(s,g)&&guard(g,-999),"FHD alpha/padding exact");stat(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr),"FHD destroy");
}
void paletteCompare(OfxPlugin*old,OfxPlugin*now){
 Effect a,b;instance(old,a,kOfxImageEffectContextGeneral);instance(now,b,kOfxImageEffectContextGeneral);
 Buffer src(1920,1080,0,0,false),o(1920,1080,0,0,false),q(1920,1080,0,0,false),mask(1920,1080,0,0,false);
 const anf::Pixel cols[]={{232/255.f,219/255.f,200/255.f,1},{213/255.f,190/255.f,165/255.f,1},{210/255.f,176/255.f,139/255.f,1},{172/255.f,170/255.f,163/255.f,1},{85/255.f,85/255.f,69/255.f,1}};
 for(int y=0;y<src.h;++y)for(int x=0;x<src.w;++x){bool inside=x>=560&&x<1030&&y>=150&&y<720&&((x-790)*(x-790)/4+(y-435)*(y-435)/6<18000);src.at(x,y)=inside?cols[std::min(4,(x-560)/94)]:anf::Pixel{0,0,0,0};mask.at(x,y)={0,0,0,inside?1.f:0.f};}
 for(auto*e:{&a,&b}){setI(*e,"countA",4);setI(*e,"enableB",0);setD(*e,"width",23.6);for(int j=0;j<5;++j){char n[16];snprintf(n,sizeof(n),"A%d",j+1);setRGB(*e,n,cols[j].r,cols[j].g,cols[j].b);}src.bind(*e->clips["Source"]);mask.bind(*e->clips["SelectionA"]);setConnected(*e,"SelectionA",true);}
 for(int mode=0;mode<3;++mode){setI(a,"mode",mode);setI(b,"mode",mode);
  for(int j=0;j<3;++j){
   auto t=std::chrono::steady_clock::now();stat(full(old,a,o),"fixed original FHD");double ms0=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
   t=std::chrono::steady_clock::now();stat(full(now,b,q),"sparse FHD");double ms1=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
   must(same(o,q)&&alphaSame(src,q)&&diff(src,q)>.01,"FHD sparse baseline bit exact with nonidentity");
   printf("PALETTE FHD synthetic mode=%d run=%d old_ms=%.6f new_ms=%.6f\n",mode,j,ms0,ms1);
  }
 }
 stat(old->mainEntry(kOfxActionDestroyInstance,&a,nullptr,nullptr),"old destroy");stat(now->mainEntry(kOfxActionDestroyInstance,&b,nullptr,nullptr),"sparse destroy");
}
OfxPlugin* getPlugin(const char* path,const char* id){
 HMODULE lib=LoadLibraryExA(path,nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);must(lib!=nullptr,"Win64 module load");
 auto count=reinterpret_cast<int(*)()>(GetProcAddress(lib,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(lib,"OfxGetPlugin"));
 must(count&&get,"OFX exports verified");OfxPlugin*p=nullptr;for(int j=0;j<count();++j){auto* q=get(j);if(std::string(q->pluginIdentifier)==id)p=q;}
 must(p!=nullptr,"independent ID exact");p->setHost(&gHost);stat(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr),"load");return p;
}
}
int main(int argc,char**argv){if(argc<3)return 2;setup();try{
 std::string mode=argv[2]; if(mode=="cpu"&&argc>=4)dumpPath=argv[3];
 if(mode=="palette"){
  must(argc==4,"baseline supplied");auto*p=getPlugin(argv[1],"com.46slv.ac.celpalette.sparsetrial");auto*old=getPlugin(argv[3],"com.46slv.ac.celpalette.trial");
  paletteTests(p);paletteCompare(old,p);stat(old->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr),"unload baseline");stat(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr),"unload palette");
 }else{
  auto*p=getPlugin(argv[1],"com.46slv.ac.celcomponentreplace.trial");
  if(mode=="gpu"||mode=="fhd"){Live l;must(l.open(0),"test-owned CUDA context");if(mode=="gpu")gpuDelta(l,p);else gpuFHD(l,p);}
  else deltaTests(p);
  stat(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr),"unload");
 }
 printf("REAL WIN64 OFX QA %d PASS / failures=%d\n",passes+g_checks,g_fails);return g_fails?1:0;
 }catch(std::exception&e){printf("FAIL %s\n",e.what());return 1;}catch(...){puts("FAIL exception");return 1;}}
