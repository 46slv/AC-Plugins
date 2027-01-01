#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMultiThread.h"
#include "ofxGPURender.h"
#include "gpu_driver.h"
#include <atomic>
#include <cstdio>
#include "edge_tile_host.h"
#include <string>
#include <new>
#include <limits>
using namespace anf;
namespace {
std::atomic<int> loadCount{0};
std::atomic<bool> gpuTouched{false};
OfxHost* host=nullptr; OfxImageEffectSuiteV1* ef=nullptr; OfxPropertySuiteV1* pr=nullptr; OfxParameterSuiteV1* pa=nullptr; OfxMultiThreadSuiteV1* mt=nullptr;
void setHost(OfxHost*h){host=h;}
template<class T> T* suite(const char*s){return const_cast<T*>(static_cast<const T*>(host->fetchSuite(host->host,s,1)));}
OfxStatus load(){if(!host)return kOfxStatErrMissingHostFeature;ef=suite<OfxImageEffectSuiteV1>(kOfxImageEffectSuite);pr=suite<OfxPropertySuiteV1>(kOfxPropertySuite);pa=suite<OfxParameterSuiteV1>(kOfxParameterSuite);mt=suite<OfxMultiThreadSuiteV1>(kOfxMultiThreadSuite);if(ef&&pr&&pa){++loadCount;return kOfxStatOK;}return kOfxStatErrMissingHostFeature;}
void ck(OfxStatus s){if(s!=kOfxStatOK)throw s;}
std::string str(OfxPropertySetHandle h,const char*n,int i=0){char*p=nullptr;if(h&&pr->propGetString(h,n,i,&p)==kOfxStatOK&&p)return p;return {};}
double dbl(OfxPropertySetHandle h,const char*n,int i=0,double def=0){double p=def;if(h&&pr->propGetDouble(h,n,i,&p)==kOfxStatOK)return p;return def;}
OfxPropertySetHandle props(OfxImageEffectHandle e){OfxPropertySetHandle p;ck(ef->getPropertySet(e,&p));return p;}
OfxParamSetHandle params(OfxImageEffectHandle e){OfxParamSetHandle p;ck(ef->getParamSet(e,&p));return p;}
OfxImageClipHandle clip(OfxImageEffectHandle e,const char*n){OfxImageClipHandle c=nullptr;if(ef->clipGetHandle(e,n,&c,nullptr)!=kOfxStatOK)return nullptr;return c;}
void label(OfxPropertySetHandle h,const char*l){ck(pr->propSetString(h,kOfxPropLabel,0,l));}
OfxPropertySetHandle define(OfxParamSetHandle s,const char*n,const char*l,const char*t){OfxPropertySetHandle h;ck(pa->paramDefine(s,t,n,&h));label(h,l);return h;}
void hint(OfxPropertySetHandle h,const char*txt){pr->propSetString(h,kOfxParamPropHint,0,txt);}
void D(OfxParamSetHandle s,const char*n,const char*l,double v,double lo,double hi,const char*desc){
 auto h=define(s,n,l,kOfxParamTypeDouble);pr->propSetDouble(h,kOfxParamPropDefault,0,v);pr->propSetDouble(h,kOfxParamPropMin,0,lo);pr->propSetDouble(h,kOfxParamPropMax,0,hi);pr->propSetDouble(h,kOfxParamPropDisplayMin,0,lo);pr->propSetDouble(h,kOfxParamPropDisplayMax,0,hi);hint(h,desc);
}
void I(OfxParamSetHandle s,const char*n,const char*l,int v,int lo,int hi,const char*desc){auto h=define(s,n,l,kOfxParamTypeInteger);pr->propSetInt(h,kOfxParamPropDefault,0,v);pr->propSetInt(h,kOfxParamPropMin,0,lo);pr->propSetInt(h,kOfxParamPropMax,0,hi);pr->propSetInt(h,kOfxParamPropDisplayMin,0,lo);pr->propSetInt(h,kOfxParamPropDisplayMax,0,hi);hint(h,desc);}
void B(OfxParamSetHandle s,const char*n,const char*l,int v,const char*desc){auto h=define(s,n,l,kOfxParamTypeBoolean);pr->propSetInt(h,kOfxParamPropDefault,0,v);hint(h,desc);}
void C(OfxParamSetHandle s,const char*n,const char*l,int v,std::initializer_list<const char*>o,const char*desc){auto h=define(s,n,l,kOfxParamTypeChoice);pr->propSetInt(h,kOfxParamPropDefault,0,v);int i=0;for(auto x:o)pr->propSetString(h,kOfxParamPropChoiceOption,i++,x);hint(h,desc);}
void RGB(OfxParamSetHandle s,const char*n,const char*l,double a){auto h=define(s,n,l,kOfxParamTypeRGB);for(int i=0;i<3;i++){pr->propSetDouble(h,kOfxParamPropDefault,i,a);pr->propSetDouble(h,kOfxParamPropDisplayMin,i,0);pr->propSetDouble(h,kOfxParamPropDisplayMax,i,2);}}
OfxStatus describe(OfxImageEffectHandle e,bool tile){
 auto h=props(e);label(h,tile?"AC Tile Bounds (Trial)":"AC Roughen Edges (Preview)");
 pr->propSetString(h,kOfxImageEffectPluginPropGrouping,0,"AC - Distortion & Blur");
 pr->propSetString(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter);

 pr->propSetString(h,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat);
 pr->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0); // full source request; renderWindow still honored
 pr->propSetInt(h,kOfxImageEffectPropSupportsMultiResolution,0,1);
 pr->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipDepths,0,0);
 pr->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipPARs,0,0);
 pr->propSetInt(h,kOfxImageEffectPropTemporalClipAccess,0,0);
 pr->propSetString(h,kOfxImageEffectPluginRenderThreadSafety,0,kOfxImageEffectRenderInstanceSafe);
 pr->propSetInt(h,kOfxImageEffectPluginPropHostFrameThreading,0,0);
 // Candidate advertises CUDA to the test host. Use only in isolated QA until real hardware acceptance.
 pr->propSetString(h,kOfxImageEffectPropCPURenderSupported,0,"true");
 pr->propSetString(h,kOfxImageEffectPropCudaRenderSupported,0,"true");
 pr->propSetString(h,kOfxImageEffectPropCudaStreamSupported,0,"true");
 pr->propSetString(h,kOfxImageEffectPropOpenCLRenderSupported,0,"false");
 pr->propSetString(h,kOfxImageEffectPropMetalRenderSupported,0,"false");
 pr->propSetString(h,kOfxImageEffectPropOpenGLRenderSupported,0,"false");
 return kOfxStatOK;
}
void defclip(OfxImageEffectHandle e,const char*n){OfxPropertySetHandle h;ck(ef->clipDefine(e,n,&h));pr->propSetString(h,kOfxImageEffectPropSupportedComponents,0,kOfxImageComponentRGBA);pr->propSetInt(h,kOfxImageClipPropOptional,0,0);pr->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0);}
OfxStatus descContext(OfxImageEffectHandle e,bool tile,OfxPropertySetHandle in){
 (void)in;defclip(e,"Source");defclip(e,"Output");auto s=params(e);
 if(tile){
    D(s,"scaleX","Tile Scale X",.75,.1,4,"Tile width ratio; 1 is the source width");
    D(s,"scaleY","Tile Scale Y",.75,.1,4,"Tile height ratio; 1 is the source height");
    B(s,"mirrorX","Mirror X",1,"Reflect alternating columns");
    B(s,"mirrorY","Mirror Y",1,"Reflect alternating rows");
    D(s,"gapX","Gap X",0,0,1,"Transparent gap as fraction of tile width");
    D(s,"gapY","Gap Y",0,0,1,"Transparent gap as fraction of tile height");
    D(s,"offsetX","Offset X (px)",0,-100000,100000,"Canonical shift");
    D(s,"offsetY","Offset Y (px)",0,-100000,100000,"Canonical shift");
    D(s,"speedX","Scroll X px/sec",0,-10000,10000,"Automatic canonical shift per second");
    D(s,"speedY","Scroll Y px/sec",0,-10000,10000,"Automatic canonical shift per second");
    D(s,"canvasX","Canvas Width",1,1,4,"Request centered output RoD expansion; host may clip");
    D(s,"canvasY","Canvas Height",1,1,4,"Request centered output RoD expansion; host may clip");
 }else{
    D(s,"amount","Edge Depth (px)",9,0,96,"Maximum inward edge-wear distance");
    D(s,"size","Pattern Size (px)",48,4,1024,"Coherent noise scale");
    D(s,"irregularity","Irregularity",.8,0,1,"Variation of inward wear distance");
    I(s,"detail","Detail",2,1,3,"Noise octaves");
    I(s,"seed","Seed",1,0,99999,"Deterministic pattern seed");
    D(s,"phase","Evolution",0,-100000,100000,"Manual phase");
    D(s,"speed","Evolution Rate (/sec)",.15,-10,10,"Automatic evolution");
    D(s,"loop","Loop Period (sec, 0 = Off)",0,0,600,"Exact periodic noise phase");
    C(s,"frameEdge","Frame Edge",0,{"Protect frame edge","Erode frame edge"},"Outside-frame alpha policy");
 }
 D(s,"mix","Mix",1,0,1,"0 bypasses and retains original RoD");return kOfxStatOK;
}
OfxParamHandle get(OfxParamSetHandle ps,const char*n){OfxParamHandle h=nullptr;return pa->paramGetHandle(ps,n,&h,nullptr)==kOfxStatOK?h:nullptr;}
double readD(OfxParamSetHandle ps,const char*n,double t,double def){auto h=get(ps,n);double a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
int readI(OfxParamSetHandle ps,const char*n,double t,int def){auto h=get(ps,n);int a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
std::array<float,3> readRGB(OfxParamSetHandle ps,const char*n,double t,float def){auto h=get(ps,n);double a=def,b=def,c=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a,&b,&c));return {float(a),float(b),float(c)};}
FXSettings getSettings(OfxImageEffectHandle e,double t,bool tile){
 auto ps=params(e);FXSettings s;s.mode=int(tile);s.time=t;
 auto d=[&](const char*n,double def){return readD(ps,n,t,def);};auto i=[&](const char*n,int def){return readI(ps,n,t,def);};
 s.fps=dbl(props(e),kOfxImageEffectPropFrameRate,0,24);if(s.fps<=0)s.fps=24;s.mix=d("mix",1);
 if(tile){s.scaleX=d("scaleX",.75);s.scaleY=d("scaleY",.75);s.gapX=d("gapX",0);s.gapY=d("gapY",0);
 s.offsetX=d("offsetX",0);s.offsetY=d("offsetY",0);s.speedX=d("speedX",0);s.speedY=d("speedY",0);
 s.mirrorX=i("mirrorX",1);s.mirrorY=i("mirrorY",1);s.canvasX=d("canvasX",1);s.canvasY=d("canvasY",1);}
 else{s.amount=d("amount",9);s.size=d("size",48);s.irregularity=d("irregularity",.8);s.detail=i("detail",2);
 s.seed=i("seed",1);s.phase=d("phase",0);s.speed=d("speed",.15);s.loop=d("loop",0);s.frameEdge=i("frameEdge",0);}
 return clean(s);
}
OfxRectD rod(OfxImageEffectHandle e,double t){
 OfxRectD r{};auto s=clip(e,"Source");if(!s)throw kOfxStatFailed;ck(ef->clipGetRegionOfDefinition(s,t,&r));if(!std::isfinite(r.x1)||!std::isfinite(r.y1)||!std::isfinite(r.x2)||!std::isfinite(r.y2)||r.x2<=r.x1||r.y2<=r.y1)throw kOfxStatErrImageFormat;return r;
}
OfxRectD outputRod(OfxImageEffectHandle e,double t,bool tile){
 auto r=rod(e,t);if(!tile)return r;auto p=getSettings(e,t,true);if(p.mix==0)return r;
 double dx=(r.x2-r.x1)*(p.canvasX-1)*.5,dy=(r.y2-r.y1)*(p.canvasY-1)*.5;
 return {r.x1-dx,r.y1-dy,r.x2+dx,r.y2+dy};
}
struct Img{
 OfxPropertySetHandle h=nullptr;Image i{};
 Img(OfxImageClipHandle c,double t,const OfxRectD*region,double sx,double sy){
  ck(ef->clipGetImage(c,t,region,&h)); if(!h)throw kOfxStatFailed;
  try{if(str(h,kOfxImageEffectPropPixelDepth)!=kOfxBitDepthFloat||str(h,kOfxImageEffectPropComponents)!=kOfxImageComponentRGBA)throw kOfxStatErrImageFormat;
  int b[4],rr[4],rb=0;void*data=nullptr;ck(pr->propGetIntN(h,kOfxImagePropBounds,4,b));ck(pr->propGetIntN(h,kOfxImagePropRegionOfDefinition,4,rr));ck(pr->propGetInt(h,kOfxImagePropRowBytes,0,&rb));ck(pr->propGetPointer(h,kOfxImagePropData,0,&data));
  i.data=static_cast<char*>(data);i.bounds={b[0],b[1],b[2],b[3]};i.rod={rr[0],rr[1],rr[2],rr[3]};i.rowBytes=rb;
  i.par=dbl(h,kOfxImagePropPixelAspectRatio,0,1);i.scaleX=sx;i.scaleY=sy;
  auto a=str(h,kOfxImageEffectPropPreMultiplication);i.association=a==kOfxImageUnPreMultiplied?Association::Straight:a==kOfxImageOpaque?Association::Opaque:Association::Premul;
  auto width=int64_t(b[2])-b[0],height=int64_t(b[3])-b[1];auto rw=int64_t(rr[2])-rr[0],rh=int64_t(rr[3])-rr[1];
  if(!data||reinterpret_cast<uintptr_t>(data)%4||rb%4||width<1||height<1||rw<1||rh<1||width>16384||height>16384||rw>16384||rh>16384||!std::isfinite(i.par)||i.par<=0||sx<=0||sy<=0||std::abs(int64_t(rb))<width*16)throw kOfxStatErrImageFormat;
  if(!gpu::goodGeometry(imgSpec(i)))throw kOfxStatErrImageFormat;
  }catch(...){ef->clipReleaseImage(h);h=nullptr;throw;}
 }
 ~Img(){if(h)ef->clipReleaseImage(h);}
 Img(const Img&)=delete;Img&operator=(const Img&)=delete;
};
struct Work{int a,b;const Rows*job;OfxImageEffectHandle e;};
void invoke(unsigned i,unsigned n,void*v){auto&w=*static_cast<Work*>(v);if(n==0)return;int a=w.a+(w.b-w.a)*i/n,b=w.a+(w.b-w.a)*(i+1)/n;if(a<b&&!ef->abort(w.e))(*w.job)(a,b);}
Parallel parallelFor(OfxImageEffectHandle e){return [e](int a,int b,const Rows& job){if(a>=b||ef->abort(e))return;
 unsigned n=1;if(mt&&mt->multiThread&&mt->multiThreadNumCPUs)mt->multiThreadNumCPUs(&n);n=std::max(1u,std::min({n,8u,unsigned(b-a)}));
 if(n==1||b-a<16)job(a,b);else{Work w{a,b,&job,e};auto st=mt->multiThread(invoke,n,&w);if(st!=kOfxStatOK){if(!ef->abort(e))job(a,b);}}
 };}
bool overlaps(const Image&a,const Image&b){
 auto ext=[](const Image&i){uintptr_t p=reinterpret_cast<uintptr_t>(i.data),q=reinterpret_cast<uintptr_t>(i.data+ptrdiff_t(i.bounds.h()-1)*i.rowBytes);return std::pair<uintptr_t,uintptr_t>{std::min(p,q),std::max(p,q)+uintptr_t(i.bounds.w())*16u};};
 auto x=ext(a),y=ext(b);return x.first<y.second&&y.first<x.second;
}
OfxStatus render(OfxImageEffectHandle e,bool tile,OfxPropertySetHandle in){
 double time=dbl(in,kOfxPropTime),sx=dbl(in,kOfxImageEffectPropRenderScale,0,1),sy=dbl(in,kOfxImageEffectPropRenderScale,1,1);
 if(!std::isfinite(sx)||!std::isfinite(sy)||sx<=0||sy<=0)return kOfxStatErrValue;
 int w[4];ck(pr->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,w));Rect win{w[0],w[1],w[2],w[3]};
 int cuda=0;pr->propGetInt(in,kOfxImageEffectPropCudaEnabled,0,&cuda);
 for(const char*key:{kOfxImageEffectPropOpenCLEnabled,kOfxImageEffectPropMetalEnabled,kOfxImageEffectPropOpenGLEnabled}){int other=0;pr->propGetInt(in,key,0,&other);if(other)return kOfxStatErrUnsupported;}
 if(ef->abort(e))return kOfxStatFailed;
 auto o=clip(e,"Output");auto s=clip(e,"Source");if(!o||!s)return kOfxStatFailed;
 Img dst(o,time,nullptr,sx,sy);win=intersect(win,intersect(dst.i.bounds,dst.i.rod));if(!valid(win))return kOfxStatOK;
 auto p=getSettings(e,time,tile);auto rr=rod(e,time);Img src(s,time,&rr,sx,sy);
 if(!src.i.containsRoD())return kOfxStatErrImageFormat;
 // Alpha effects cannot write opaque metadata to represent fractional coverage.
 if(dst.i.association==Association::Opaque){
   bool inSource=sameGeom(imgSpec(src.i),imgSpec(dst.i))&&win.x1>=src.i.rod.x1&&win.y1>=src.i.rod.y1&&win.x2<=src.i.rod.x2&&win.y2<=src.i.rod.y2;
   bool safe=src.i.association==Association::Opaque&&((p.mix==0&&inSource)||
      (!tile&&inSource&&(p.amount==0||p.frameEdge==0))||(tile&&p.gapX==0&&p.gapY==0&&(p.mix==1||inSource)));
   if(!safe)return kOfxStatErrImageFormat;
 }
 if(cuda){
   gpuTouched=true;gpu::Stream stream{};void* handle=nullptr;
   if(pr->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&handle)==kOfxStatOK)stream={handle,true};
   auto dout=gpu::fromMetadata(dst.i),din=gpu::fromMetadata(src.i);
   auto r=gpu::bridge().render(&din,dout,win,p,stream);
   if(!r.ok){static std::atomic<const char*>last{nullptr};if(last.exchange(r.stage)!=r.stage)std::fprintf(stderr,"AC Edge Tile Trial: %s (%d)\n",r.stage,r.code);return kOfxStatFailed;}
   return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
 }
 Image input=src.i;std::vector<Pixel> snapshot;
 if(overlaps(input,dst.i)){
  snapshot.resize(size_t(input.bounds.w())*input.bounds.h());
  for(int y=input.bounds.y1;y<input.bounds.y2;y++)std::memcpy(snapshot.data()+size_t(y-input.bounds.y1)*input.bounds.w(),input.data+ptrdiff_t(y-input.bounds.y1)*input.rowBytes,size_t(input.bounds.w())*16);
  input.data=reinterpret_cast<char*>(snapshot.data());input.rowBytes=ptrdiff_t(input.bounds.w())*16;
 }
 renderCPU(input,dst.i,win,p,parallelFor(e));return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
}
OfxStatus entry(bool tile,const char*a,const void*h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();if(!std::strcmp(a,kOfxActionUnload)){if(loadCount>0&&--loadCount==0&&gpuTouched)gpu::bridge().cleanupCurrent();return kOfxStatOK;}
  auto e=(OfxImageEffectHandle)h;
  if(!std::strcmp(a,kOfxActionDescribe))return describe(e,tile);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return descContext(e,tile,in);
  if(!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,tile,in);
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){auto r=outputRod(e,dbl(in,kOfxPropTime),tile);double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)&&clip(e,"Source")){auto r=rod(e,dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){
   // Keep output associated for alpha-changing filters. No mixed depths, RGBA Float.
   pr->propSetString(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);
   pr->propSetInt(out,kOfxImageEffectFrameVarying,0,1);pr->propSetInt(out,kOfxImageClipPropContinuousSamples,0,1);return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)&&clip(e,"Source")){
   double t=dbl(in,kOfxPropTime);auto s=getSettings(e,t,tile);auto c=clip(e,"Source");OfxPropertySetHandle p;ck(ef->clipGetPropertySet(c,&p));
   // Don't bypass straight/opaque to premul output association conversion.
   auto f=fxSpec(s,{0,0,1,1});if((s.mix==0||(identityFx(f)&&(!tile||(s.canvasX==1&&s.canvasY==1))))&&str(p,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied){ck(pr->propSetString(out,kOfxPropName,0,"Source"));ck(pr->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;}
  }
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(const std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxStatus roughEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(false,a,h,i,o);}
OfxStatus tileEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(true,a,h,i,o);}
OfxPlugin effects[]={
 {kOfxImageEffectPluginApi,1,"com.46slv.animefx.roughenedges.speedtrial",0,2,setHost,roughEntry}};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin* OfxGetPlugin(int i){return i>=0&&i<1?&effects[i]:nullptr;}
