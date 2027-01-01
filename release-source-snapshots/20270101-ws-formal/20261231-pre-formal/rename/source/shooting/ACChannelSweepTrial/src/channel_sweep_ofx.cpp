#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMultiThread.h"
#include "ofxGPURender.h"
#include "gpu_driver.h"
#include <atomic>
#include <cstdio>
#include "channel_sweep_host.h"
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
OfxStatus describe(OfxImageEffectHandle e,bool sweep){
 auto h=props(e);label(h,sweep?"AC Light Sweep (Preview)":"AC Channel Router (Preview)");
 pr->propSetString(h,kOfxImageEffectPluginPropGrouping,0,sweep?"AC - Lighting":"AC - Matte & Channels");
 pr->propSetString(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter);
 pr->propSetString(h,kOfxImageEffectPropSupportedContexts,1,kOfxImageEffectContextGeneral);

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
void defclip(OfxImageEffectHandle e,const char*n){OfxPropertySetHandle h;ck(ef->clipDefine(e,n,&h));label(h,n);pr->propSetString(h,kOfxImageEffectPropSupportedComponents,0,kOfxImageComponentRGBA);pr->propSetInt(h,kOfxImageClipPropOptional,0,0);pr->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0);}
OfxStatus descContext(OfxImageEffectHandle e,bool sweep,OfxPropertySetHandle in){
 auto ctx=str(in,kOfxImageEffectPropContext);if(ctx!=kOfxImageEffectContextFilter&&ctx!=kOfxImageEffectContextGeneral)return kOfxStatErrUnsupported;
 defclip(e,"Source");defclip(e,"Output");auto s=params(e);
 if(sweep){
    D(s,"position","Sweep Position",.5,-2,3,"0 to 1 moves from outside one source edge to outside the other");
    D(s,"angle","Direction (deg)",25,-360,360,"Normal direction of the light band in canonical image coordinates");
    D(s,"width","Band Width (px)",180,1,4096,"Full width in canonical full-res pixels");
    D(s,"feather","Edge Falloff Ratio",.85,0,1,"Soft falloff over fraction of half width");
    D(s,"intensity","Light Intensity",.6,0,4,"Additive light or color boost; no RGB clipping");
    D(s,"edgeIntensity","Edge Accent",.25,0,4,"Additional moving inward alpha-edge highlight");
    D(s,"edgeWidth","Edge Width (px)",3,0,64,"Canonical inward alpha sampling distance");
    auto h=define(s,"color","Light Color",kOfxParamTypeRGB);for(int i=0;i<3;i++){double v=i==0?1:i==1?.91:.72;pr->propSetDouble(h,kOfxParamPropDefault,i,v);pr->propSetDouble(h,kOfxParamPropMin,i,0);pr->propSetDouble(h,kOfxParamPropMax,i,4);pr->propSetDouble(h,kOfxParamPropDisplayMin,i,0);pr->propSetDouble(h,kOfxParamPropDisplayMax,i,2);}
    C(s,"blend","Light Blend",0,{"Add Light","Boost Source"},"PMA-aware addition or multiplicative boost of existing color");
    D(s,"speed","Sweep Cycles (/sec)",0,-10,10,"Normalized traverse cycles per second, 0 = manual/keyframed");
    B(s,"loop","Repeat Traverse",0,"Wrap position at each complete traverse; endpoints outside visible source");
 }else{
    C(s,"preset","Preset",0,{"Custom","Alpha to Opaque Gray","Luma to Alpha","Swap Red Blue"},"Non-custom preset overrides channel choices and uses Color interpretation");
    C(s,"routeMode","Source Interpretation",0,{"Color (straight RGBA)","Data (stored RGB, opaque)"},"Color routes straight components then associates; Data outputs opaque packed RGB at Mix 1");
    auto list={"Red","Green","Blue","Alpha","Weighted RGB","Zero","One","One Minus Red","One Minus Green","One Minus Blue","One Minus Alpha","One Minus Weighted RGB"};
    C(s,"channelR","Output Red",0,list,"Select a source component");
    C(s,"channelG","Output Green",1,list,"Select a source component");
    C(s,"channelB","Output Blue",2,list,"Select a source component");
    C(s,"channelA","Output Alpha",3,list,"Color mode only; data mode uses opaque alpha");
 }
 D(s,"mix","Mix",1,0,1,"0 bypass, 1 full effect");return kOfxStatOK;
}
OfxParamHandle get(OfxParamSetHandle ps,const char*n){OfxParamHandle h=nullptr;return pa->paramGetHandle(ps,n,&h,nullptr)==kOfxStatOK?h:nullptr;}
double readD(OfxParamSetHandle ps,const char*n,double t,double def){auto h=get(ps,n);double a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
int readI(OfxParamSetHandle ps,const char*n,double t,int def){auto h=get(ps,n);int a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
std::array<float,3> readRGB(OfxParamSetHandle ps,const char*n,double t,float def){auto h=get(ps,n);double a=def,b=def,c=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a,&b,&c));return {float(a),float(b),float(c)};}
ShootingSettings getSettings(OfxImageEffectHandle e,double t,bool sweep){
 auto ps=params(e);ShootingSettings s;s.mode=int(sweep);s.time=t;
 auto d=[&](const char*n,double def){return readD(ps,n,t,def);};auto i=[&](const char*n,int def){return readI(ps,n,t,def);};
 s.fps=dbl(props(e),kOfxImageEffectPropFrameRate,0,24);if(s.fps<=0)s.fps=24;s.mix=d("mix",1);
 if(sweep){s.position=d("position",.5);s.angle=d("angle",25);s.width=d("width",180);s.feather=d("feather",.85);s.intensity=d("intensity",.6);s.edgeIntensity=d("edgeIntensity",.25);s.edgeWidth=d("edgeWidth",3);s.speed=d("speed",0);s.loop=i("loop",0);s.blend=i("blend",0);s.color=readRGB(ps,"color",t,1);}
 else{s.preset=i("preset",0);s.routeMode=i("routeMode",0);s.chR=i("channelR",0);s.chG=i("channelG",1);s.chB=i("channelB",2);s.chA=i("channelA",3);}
 return clean(s);
}
OfxRectD rod(OfxImageEffectHandle e,double t){
 OfxRectD r{};auto s=clip(e,"Source");if(!s)throw kOfxStatFailed;ck(ef->clipGetRegionOfDefinition(s,t,&r));if(!std::isfinite(r.x1)||!std::isfinite(r.y1)||!std::isfinite(r.x2)||!std::isfinite(r.y2)||r.x2<=r.x1||r.y2<=r.y1)throw kOfxStatErrImageFormat;return r;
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
OfxStatus render(OfxImageEffectHandle e,bool sweep,OfxPropertySetHandle in){
 double time=dbl(in,kOfxPropTime),sx=dbl(in,kOfxImageEffectPropRenderScale,0,1),sy=dbl(in,kOfxImageEffectPropRenderScale,1,1);
 if(!std::isfinite(sx)||!std::isfinite(sy)||sx<=0||sy<=0)return kOfxStatErrValue;
 int w[4];ck(pr->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,w));Rect win{w[0],w[1],w[2],w[3]};
 int cuda=0;pr->propGetInt(in,kOfxImageEffectPropCudaEnabled,0,&cuda);
 for(const char*key:{kOfxImageEffectPropOpenCLEnabled,kOfxImageEffectPropMetalEnabled,kOfxImageEffectPropOpenGLEnabled}){int other=0;pr->propGetInt(in,key,0,&other);if(other)return kOfxStatErrUnsupported;}
 if(ef->abort(e))return kOfxStatFailed;
 auto o=clip(e,"Output");auto s=clip(e,"Source");if(!o||!s)return kOfxStatFailed;
 Img dst(o,time,nullptr,sx,sy);win=intersect(win,intersect(dst.i.bounds,dst.i.rod));if(!valid(win))return kOfxStatOK;
 auto p=getSettings(e,time,sweep);auto rr=rod(e,time);Img src(s,time,&rr,sx,sy);
 if(!src.i.containsRoD())return kOfxStatErrImageFormat;
 // Never discard fractional coverage merely because the host mislabeled the output opaque.
 if(dst.i.association==Association::Opaque){
  bool inSource=sameGeom(imgSpec(src.i),imgSpec(dst.i))&&win.x1>=src.i.rod.x1&&win.y1>=src.i.rod.y1&&win.x2<=src.i.rod.x2&&win.y2<=src.i.rod.y2;
  bool originalOpaque=src.i.association==Association::Opaque&&inSource;
  auto f=spec(p,win,imgSpec(src.i));bool id=identityShooting(f);
  bool routedOpaque=!sweep&&(p.routeMode||p.chA==6||(p.chA==3&&originalOpaque));
  bool safe=id?originalOpaque:sweep?originalOpaque:(routedOpaque&&(p.mix==1||originalOpaque));
  if(!safe)return kOfxStatErrImageFormat;
 }
 if(cuda){
   gpuTouched=true;gpu::Stream stream{};void* handle=nullptr;
   if(pr->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&handle)==kOfxStatOK)stream={handle,true};
   auto dout=gpu::fromMetadata(dst.i),din=gpu::fromMetadata(src.i);
   auto r=gpu::bridge().render(&din,dout,win,p,stream);
   if(!r.ok){static std::atomic<const char*>last{nullptr};if(last.exchange(r.stage)!=r.stage)std::fprintf(stderr,"AC Channel Sweep Trial: %s (%d)\n",r.stage,r.code);return kOfxStatFailed;}
   return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
 }
 Image input=src.i;std::vector<Pixel> snapshot;
 if(overlaps(input,dst.i)){
  if(size_t(input.bounds.w())*input.bounds.h()>512ull*1024*1024/16)throw std::bad_alloc();
  snapshot.resize(size_t(input.bounds.w())*input.bounds.h());
  for(int y=input.bounds.y1;y<input.bounds.y2;y++)std::memcpy(snapshot.data()+size_t(y-input.bounds.y1)*input.bounds.w(),input.data+ptrdiff_t(y-input.bounds.y1)*input.rowBytes,size_t(input.bounds.w())*16);
  input.data=reinterpret_cast<char*>(snapshot.data());input.rowBytes=ptrdiff_t(input.bounds.w())*16;
 }
 renderCPU(input,dst.i,win,p,parallelFor(e));return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
}
OfxStatus entry(bool sweep,const char*a,const void*h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();if(!std::strcmp(a,kOfxActionUnload)){if(loadCount>0&&--loadCount==0&&gpuTouched)gpu::bridge().cleanupCurrent();return kOfxStatOK;}
  auto e=(OfxImageEffectHandle)h;
  if(!std::strcmp(a,kOfxActionDescribe))return describe(e,sweep);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return descContext(e,sweep,in);
  if(!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,sweep,in);
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){auto r=rod(e,dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)&&clip(e,"Source")){auto r=rod(e,dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){
   // Keep output associated for alpha-changing filters. No mixed depths, RGBA Float.
   pr->propSetString(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);
   pr->propSetInt(out,kOfxImageEffectFrameVarying,0,1);pr->propSetInt(out,kOfxImageClipPropContinuousSamples,0,1);return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)&&clip(e,"Source")){
   double t=dbl(in,kOfxPropTime);auto s=getSettings(e,t,sweep);auto c=clip(e,"Source");OfxPropertySetHandle p;ck(ef->clipGetPropertySet(c,&p));
   // Don't bypass straight/opaque to premul output association conversion.
   ImgSpec dummy{0,0,1,1,0,0,1,1,0,16,1,1,1};auto f=spec(s,{0,0,1,1},dummy);if(identityShooting(f)&&str(p,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied){ck(pr->propSetString(out,kOfxPropName,0,"Source"));ck(pr->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;}
  }
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(const std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxStatus routeEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(false,a,h,i,o);}
OfxStatus sweepEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(true,a,h,i,o);}
OfxPlugin effects[]={
 {kOfxImageEffectPluginApi,1,"com.46slv.animefx.channelrouter.trial",0,1,setHost,routeEntry},
 {kOfxImageEffectPluginApi,1,"com.46slv.animefx.lightsweep.trial",0,1,setHost,sweepEntry}};
}
OfxExport int OfxGetNumberOfPlugins(void){return 2;}
OfxExport OfxPlugin* OfxGetPlugin(int i){return i>=0&&i<2?&effects[i]:nullptr;}
