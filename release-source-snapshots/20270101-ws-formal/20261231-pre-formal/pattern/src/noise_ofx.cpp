#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMultiThread.h"
#include "ofxGPURender.h"
#include "gpu_driver.h"
#include <atomic>
#include <cstdio>
#include "noise_core.h"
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
OfxStatus describe(OfxImageEffectHandle e,bool warp){
 auto h=props(e);label(h,warp?"AC Turbulent Displace (Experimental)":"AC Pattern Field (Preview)");
 pr->propSetString(h,kOfxImageEffectPluginPropGrouping,0,warp?"AC - Distortion and Blur":"AC - Motion and FX");
 pr->propSetString(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter);
 if(!warp)pr->propSetString(h,kOfxImageEffectPropSupportedContexts,1,kOfxImageEffectContextGenerator);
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
OfxStatus descContext(OfxImageEffectHandle e,bool warp,OfxPropertySetHandle in){
 bool generator=str(in,kOfxImageEffectPropContext)==kOfxImageEffectContextGenerator;
 if(!generator)defclip(e,"Source");defclip(e,"Output");
 auto s=params(e);
 if(warp){D(s,"amount","Displacement (full-res px)",18,0,300,"Physical canonical-pixel displacement");C(s,"direction","Direction",0,{"XY","X","Y","Radial"},"Two independent noise axes; radial uses one signed field");}
 D(s,"size","Noise Scale (full-res px)",96,2,2048,"Canonical spatial field scale");
 I(s,"octaves","Detail",4,1,6,"Number of coherent noise octaves");
 D(s,"gain","Roughness",.5,0,1,"Amplitude ratio between octaves");
 C(s,"pattern","Pattern",0,{"Smooth","Turbulence","Ridged","Cells","Cell Edges","Weave"},"Smooth/Turbulence/Ridged reuse the original Fractal Noise. Cells and Cell Edges use animated Voronoi geometry; Weave alternates warp and weft.");
 D(s,"stretch","Stretch X",1,.125,8,"Scale along local rotated X");
 D(s,"angle","Angle (deg)",0,-360,360,"Rotation of local generating field");
 D(s,"offsetX","Offset X (px)",0,-100000,100000,"Canonical offset");
 D(s,"offsetY","Offset Y (px)",0,-100000,100000,"Canonical offset");
 I(s,"seed","Seed",1,0,99999,"Deterministic field seed");
 D(s,"phase","Evolution",0,-100000,100000,"Manual phase, animated or constant");
 D(s,"speed","Evolution Rate (/sec)",.25,-10,10,"Automatic phase rate when Loop Seconds is zero");
 D(s,"loop","Loop Period (sec, 0 = Off)",0,0,600,"Positive value sets exact period and overrides Speed; Evolution is additional phase");
 if(warp){D(s,"pin","Edge Pin Width (px)",0,0,1000,"Fade vector to zero at outermost pixel centers");C(s,"edge","Edges",1,{"Transparent","Clamp","Mirror","Wrap"},"Source outside sampling");}
 else{
    D(s,"contrast","Contrast",1,0,4,"Noise map contrast around 0.5; only the procedural scalar is clipped");
    D(s,"brightness","Brightness",0,-1,1,"Noise map offset");
    RGB(s,"dark","Dark Color",0);RGB(s,"light","Light Color",1);
    if(!generator){C(s,"mode","Composite",0,{"Noise Mix","Add","Multiply"},"Noise Mix blends source and generated color. Add/Multiply preserve alpha");B(s,"preserve","Keep Alpha in Noise Mix",0,"Noise Mix uses source coverage rather than opaque generated layer");}
 }
 D(s,"mix","Mix",1,0,1,"0 bypasses source filter; true generator uses Mix as opacity");
 if(!warp){D(s,"softness","Pattern Softness",.25,0,1,"Softens only Cells, Cell Edges and Weave. Legacy Fractal patterns are unchanged.");
 C(s,"output","Output",0,{"Color","Gray Map","Alpha Mask"},"Color uses the Dark/Light ramp and Composite. Gray Map uses grayscale; Alpha Mask makes a white premultiplied matte, ignores the Composite mode and optionally keeps source alpha.");}
 return kOfxStatOK;
}
OfxParamHandle get(OfxParamSetHandle ps,const char*n){OfxParamHandle h=nullptr;return pa->paramGetHandle(ps,n,&h,nullptr)==kOfxStatOK?h:nullptr;}
double readD(OfxParamSetHandle ps,const char*n,double t,double def){auto h=get(ps,n);double a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
int readI(OfxParamSetHandle ps,const char*n,double t,int def){auto h=get(ps,n);int a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
std::array<float,3> readRGB(OfxParamSetHandle ps,const char*n,double t,float def){auto h=get(ps,n);double a=def,b=def,c=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a,&b,&c));return {float(a),float(b),float(c)};}
Settings getSettings(OfxImageEffectHandle e,double t){auto ps=params(e);Settings s;
 auto d=[&](const char*n,double def){return readD(ps,n,t,def);};auto i=[&](const char*n,int def){return readI(ps,n,t,def);};
 s.size=d("size",96);s.stretch=d("stretch",1);s.angle=d("angle",0);s.dx=d("offsetX",0);s.dy=d("offsetY",0);s.gain=d("gain",.5);s.offsetPhase=d("phase",0);s.speed=d("speed",.25);s.loopSeconds=d("loop",0);s.time=t;
 s.fps=dbl(props(e),kOfxImageEffectPropFrameRate,0,24);if(s.fps<=0)s.fps=24;
 s.octaves=i("octaves",4);s.seed=i("seed",1);s.pattern=i("pattern",0);
 s.amount=d("amount",18);s.pin=d("pin",0);s.mix=d("mix",1);s.contrast=d("contrast",1);s.brightness=d("brightness",0);
 s.direction=i("direction",0);s.edge=i("edge",1);s.mode=i("mode",0);s.preserve=i("preserve",0);s.low=readRGB(ps,"dark",t,0);s.high=readRGB(ps,"light",t,1);s.softness=d("softness",.25);s.output=i("output",0);return sanitize(s);}
OfxRectD rod(OfxImageEffectHandle e,double t){OfxRectD r{};auto s=clip(e,"Source");if(s){ck(ef->clipGetRegionOfDefinition(s,t,&r));return r;}
 auto h=props(e);r.x1=dbl(h,kOfxImageEffectPropProjectOffset,0);r.y1=dbl(h,kOfxImageEffectPropProjectOffset,1);r.x2=r.x1+dbl(h,kOfxImageEffectPropProjectExtent,0);r.y2=r.y1+dbl(h,kOfxImageEffectPropProjectExtent,1);if(r.x2<=r.x1||r.y2<=r.y1)throw kOfxStatFailed;return r;}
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
  if(!data||width<1||height<1||rw<1||rh<1||width>16384||height>16384||rw>16384||rh>16384||!std::isfinite(i.par)||i.par<=0||sx<=0||sy<=0||std::abs(int64_t(rb))<width*16)throw kOfxStatErrImageFormat;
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
OfxStatus render(OfxImageEffectHandle e,bool warp,OfxPropertySetHandle in){
 double time=dbl(in,kOfxPropTime),sx=dbl(in,kOfxImageEffectPropRenderScale,0,1),sy=dbl(in,kOfxImageEffectPropRenderScale,1,1);
 if(!std::isfinite(sx)||!std::isfinite(sy)||sx<=0||sy<=0)return kOfxStatErrValue;
 int w[4];ck(pr->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,w));Rect win{w[0],w[1],w[2],w[3]};
 // CPU and CUDA render paths are mutually exclusive. Reject unsupported GPU targets.
 int cuda=0;pr->propGetInt(in,kOfxImageEffectPropCudaEnabled,0,&cuda);
 for(const char*key:{kOfxImageEffectPropOpenCLEnabled,kOfxImageEffectPropMetalEnabled,kOfxImageEffectPropOpenGLEnabled}){int other=0;pr->propGetInt(in,key,0,&other);if(other)return kOfxStatErrUnsupported;}
 if(ef->abort(e))return kOfxStatFailed;
 if(cuda){
   gpuTouched=true;
   // Fetch image metadata only, then dispatch numeric device addresses exclusively to the bridge.
   auto o=clip(e,"Output");if(!o)return kOfxStatFailed;Img dst(o,time,nullptr,sx,sy);win=intersect(win,dst.i.bounds);if(!valid(win))return kOfxStatOK;
   auto p=getSettings(e,time);gpu::Stream stream{};void* handle=nullptr;
   if(pr->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&handle)==kOfxStatOK){stream={handle,true};}
   auto dout=gpu::fromMetadata(dst.i);gpu::Result r=gpu::Result::fail("source missing");
   auto s=clip(e,"Source");
   if(s){auto rr=rod(e,time);Img src(s,time,&rr,sx,sy);auto din=gpu::fromMetadata(src.i);r=gpu::bridge().render(warp,&din,dout,win,p,stream);}
   else if(!warp)r=gpu::bridge().render(false,nullptr,dout,win,p,stream);
   if(!r.ok){static std::atomic<const char*> last{nullptr};if(last.exchange(r.stage)!=r.stage)std::fprintf(stderr,"AC Pattern Field CUDA: %s (%d)\n",r.stage,r.code);return kOfxStatFailed;}
   return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
 }

 auto o=clip(e,"Output");if(!o)return kOfxStatFailed;Img dst(o,time,nullptr,sx,sy);win=intersect(win,dst.i.bounds);if(!valid(win))return kOfxStatOK;
 auto p=getSettings(e,time);auto s=clip(e,"Source");auto parallel=parallelFor(e);
 if(s){auto rr=rod(e,time);Img src(s,time,&rr,sx,sy);if(!src.i.containsRoD())return kOfxStatErrImageFormat;
    Image input=src.i;std::vector<Pixel> snapshot;
    if(overlaps(input,dst.i)){
      snapshot.resize(size_t(input.bounds.w())*input.bounds.h());
      for(int y=input.bounds.y1;y<input.bounds.y2;y++)
        std::memcpy(snapshot.data()+size_t(y-input.bounds.y1)*input.bounds.w(),input.data+ptrdiff_t(y-input.bounds.y1)*input.rowBytes,size_t(input.bounds.w())*16);
      input.data=reinterpret_cast<char*>(snapshot.data());input.rowBytes=ptrdiff_t(input.bounds.w())*16;
    }
    if(warp)warpRender(input,dst.i,win,p,parallel);else noiseRender(&input,dst.i,win,p,parallel);
 }else if(!warp)noiseRender(nullptr,dst.i,win,p,parallel);else return kOfxStatFailed;
 return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
}
OfxStatus entry(bool warp,const char*a,const void*h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();if(!std::strcmp(a,kOfxActionUnload)){if(loadCount>0&&--loadCount==0&&gpuTouched)gpu::bridge().cleanupCurrent();return kOfxStatOK;}
  auto e=(OfxImageEffectHandle)h;
  if(!std::strcmp(a,kOfxActionDescribe))return describe(e,warp);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return descContext(e,warp,in);
  if(!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,warp,in);
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){auto r=rod(e,dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)&&clip(e,"Source")){auto r=rod(e,dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){
   // Keep output associated for alpha-changing filters. No mixed depths, RGBA Float.
   pr->propSetString(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);
   pr->propSetInt(out,kOfxImageEffectFrameVarying,0,1);pr->propSetInt(out,kOfxImageClipPropContinuousSamples,0,1);return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)&&clip(e,"Source")){
   double t=dbl(in,kOfxPropTime);auto s=getSettings(e,t);auto c=clip(e,"Source");OfxPropertySetHandle p;ck(ef->clipGetPropertySet(c,&p));
   // Don't bypass straight/opaque to premul output association conversion.
   if((s.mix==0||(warp&&s.amount==0))&&str(p,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied){ck(pr->propSetString(out,kOfxPropName,0,"Source"));ck(pr->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;}
  }
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(const std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxStatus noiseEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(false,a,h,i,o);}
OfxStatus warpEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(true,a,h,i,o);}
OfxPlugin effects[]={
 {kOfxImageEffectPluginApi,1,"com.46slv.animefx.patternfield.preview",0,1,setHost,noiseEntry}};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin* OfxGetPlugin(int i){return i==0?&effects[0]:nullptr;}
