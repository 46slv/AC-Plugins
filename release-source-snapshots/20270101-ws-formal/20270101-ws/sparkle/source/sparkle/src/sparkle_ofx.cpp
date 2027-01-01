#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMultiThread.h"
#include "ofxGPURender.h"
#include "sparkle_core.h"
#include "sparkle_gpu.h"
#include <atomic>
#include <cstdio>
#include <string>
#include <new>
using namespace acspark;
namespace {
std::atomic<int> loadCount{0};std::atomic<bool> gpuTouched{false};
OfxHost*host=nullptr;OfxImageEffectSuiteV1*ef=nullptr;OfxPropertySuiteV1*pr=nullptr;OfxParameterSuiteV1*pa=nullptr;OfxMultiThreadSuiteV1*mt=nullptr;
void setHost(OfxHost*h){host=h;}
template<class T>T*suite(const char*n){return const_cast<T*>(static_cast<const T*>(host->fetchSuite(host->host,n,1)));}
OfxStatus load(){if(!host)return kOfxStatErrMissingHostFeature;ef=suite<OfxImageEffectSuiteV1>(kOfxImageEffectSuite);pr=suite<OfxPropertySuiteV1>(kOfxPropertySuite);pa=suite<OfxParameterSuiteV1>(kOfxParameterSuite);mt=suite<OfxMultiThreadSuiteV1>(kOfxMultiThreadSuite);if(ef&&pr&&pa){++loadCount;return kOfxStatOK;}return kOfxStatErrMissingHostFeature;}
void ck(OfxStatus s){if(s!=kOfxStatOK)throw s;}
std::string str(OfxPropertySetHandle h,const char*n,int i=0){char*p=nullptr;if(h&&pr->propGetString(h,n,i,&p)==kOfxStatOK&&p)return p;return {};}
double dbl(OfxPropertySetHandle h,const char*n,int i=0,double def=0){double p=def;if(h&&pr->propGetDouble(h,n,i,&p)==kOfxStatOK)return p;return def;}
OfxPropertySetHandle props(OfxImageEffectHandle e){OfxPropertySetHandle p;ck(ef->getPropertySet(e,&p));return p;}
OfxParamSetHandle params(OfxImageEffectHandle e){OfxParamSetHandle p;ck(ef->getParamSet(e,&p));return p;}
OfxImageClipHandle clip(OfxImageEffectHandle e,const char*n){OfxImageClipHandle c=nullptr;return ef->clipGetHandle(e,n,&c,nullptr)==kOfxStatOK?c:nullptr;}
void label(OfxPropertySetHandle h,const char*l){ck(pr->propSetString(h,kOfxPropLabel,0,l));}
OfxPropertySetHandle define(OfxParamSetHandle s,const char*n,const char*l,const char*t,const char*g=nullptr,const char*hint=nullptr){OfxPropertySetHandle h;ck(pa->paramDefine(s,t,n,&h));label(h,l);if(g)pr->propSetString(h,kOfxParamPropParent,0,g);if(hint)pr->propSetString(h,kOfxParamPropHint,0,hint);return h;}
void D(OfxParamSetHandle s,const char*n,const char*l,double v,double lo,double hi,const char*hint,const char*g=nullptr,double displayMax=-1){auto h=define(s,n,l,kOfxParamTypeDouble,g,hint);pr->propSetDouble(h,kOfxParamPropDefault,0,v);pr->propSetDouble(h,kOfxParamPropMin,0,lo);pr->propSetDouble(h,kOfxParamPropMax,0,hi);pr->propSetDouble(h,kOfxParamPropDisplayMin,0,lo);pr->propSetDouble(h,kOfxParamPropDisplayMax,0,displayMax<0?hi:displayMax);}
void I(OfxParamSetHandle s,const char*n,const char*l,int v,int lo,int hi,const char*hint,const char*g=nullptr){auto h=define(s,n,l,kOfxParamTypeInteger,g,hint);pr->propSetInt(h,kOfxParamPropDefault,0,v);pr->propSetInt(h,kOfxParamPropMin,0,lo);pr->propSetInt(h,kOfxParamPropMax,0,hi);}
void B(OfxParamSetHandle s,const char*n,const char*l,int v,const char*hint,const char*g=nullptr){auto h=define(s,n,l,kOfxParamTypeBoolean,g,hint);pr->propSetInt(h,kOfxParamPropDefault,0,v);}
void C(OfxParamSetHandle s,const char*n,const char*l,int v,std::initializer_list<const char*>opts,const char*hint,const char*g=nullptr){auto h=define(s,n,l,kOfxParamTypeChoice,g,hint);pr->propSetInt(h,kOfxParamPropDefault,0,v);int i=0;for(auto x:opts)pr->propSetString(h,kOfxParamPropChoiceOption,i++,x);}
OfxStatus describe(OfxImageEffectHandle e){
 auto h=props(e);label(h,"AC Sparkle");pr->propSetString(h,kOfxImageEffectPluginPropGrouping,0,"AC - Lighting");
 pr->propSetString(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter);pr->propSetString(h,kOfxImageEffectPropSupportedContexts,1,kOfxImageEffectContextGeneral);
 pr->propSetString(h,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat);
 pr->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0);pr->propSetInt(h,kOfxImageEffectPropSupportsMultiResolution,0,1);pr->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipDepths,0,0);pr->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipPARs,0,0);pr->propSetInt(h,kOfxImageEffectPropTemporalClipAccess,0,0);
 pr->propSetString(h,kOfxImageEffectPluginRenderThreadSafety,0,kOfxImageEffectRenderInstanceSafe);pr->propSetInt(h,kOfxImageEffectPluginPropHostFrameThreading,0,0);
 pr->propSetString(h,kOfxImageEffectPropCPURenderSupported,0,"true");pr->propSetString(h,kOfxImageEffectPropCudaRenderSupported,0,"true");pr->propSetString(h,kOfxImageEffectPropCudaStreamSupported,0,"true");
 pr->propSetString(h,kOfxImageEffectPropOpenCLRenderSupported,0,"false");pr->propSetString(h,kOfxImageEffectPropMetalRenderSupported,0,"false");pr->propSetString(h,kOfxImageEffectPropOpenGLRenderSupported,0,"false");return kOfxStatOK;
}
void defclip(OfxImageEffectHandle e,const char*n){OfxPropertySetHandle h;ck(ef->clipDefine(e,n,&h));label(h,n);pr->propSetString(h,kOfxImageEffectPropSupportedComponents,0,kOfxImageComponentRGBA);pr->propSetInt(h,kOfxImageClipPropOptional,0,0);pr->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0);}
OfxStatus ctx(OfxImageEffectHandle e,OfxPropertySetHandle in){
 auto v=str(in,kOfxImageEffectPropContext);if(v!=kOfxImageEffectContextGeneral&&v!=kOfxImageEffectContextFilter)return kOfxStatErrUnsupported;
 defclip(e,"Source");defclip(e,"Output");auto s=params(e);
 D(s,"threshold","Highlight Threshold",.68,0,8,"Brighter associated pixels form a sparkle; transparent pixels do not emit.",nullptr,2);
 D(s,"length","Ray Length (px)",42,1,256,"Distance from each highlight, in full-resolution pixel units.",nullptr,120);
 D(s,"rotation","Rotation (deg)",25,-360,360,"Angle of the primary pair of rays.");
 D(s,"cross","Cross Length (%)",72,0,100,"The perpendicular pair is shorter by this ratio. Zero makes one direction.");
 D(s,"width","Ray Width (px)",2.1,.4,24,"Width of each tapered beam.",nullptr,10);
 D(s,"strength","Intensity",.82,0,8,"Emission brightness. Preserves input HDR without RGB clipping.",nullptr,3);
 D(s,"halo","Soft Glow",.18,0,2,"Small radial glow around the ray origins; 0 disables.");
 define(s,"twinkle","Twinkle",kOfxParamTypeGroup);
 D(s,"sizeWiggle","Size Variation (%)",14,0,60,"Per-highlight smooth length variation; 0 locks size.","twinkle");
 D(s,"strengthWiggle","Intensity Variation (%)",18,0,80,"Per-highlight smooth brightness variation; 0 locks intensity.","twinkle");
 D(s,"twinkleHz","Twinkle Speed (Hz)",.85,0,8,"Cycles per second. 0 means completely static.","twinkle",3);
 I(s,"seed","Variation Seed",17,0,2147483647,"Reproducible spatial phase field.","twinkle");
 D(s,"flashRate","Flash Rate (Hz)",0,0,12,"Short light pulses per second. 0 keeps the continuous twinkle; source highlights are never removed.","twinkle",4);
 D(s,"flashDuration","Flash Duration (sec)",.12,.025,1,"Pulse length, capped below the interval to keep flashes separated.","twinkle",.5);
 D(s,"flashRandom","Flash Randomness (%)",85,0,100,"Per-highlight offset and varying pulse timing; 0 synchronizes flashes.","twinkle");
 define(s,"advanced","Advanced",kOfxParamTypeGroup);
 C(s,"quality","Sparkle Limit",1,{"Fast (256)","Balanced (1024)","High (4096)"},"Limit active highlight regions. Strongest are kept deterministically.","advanced");
 B(s,"expand","Expand Canvas",0,"Optionally allow rays beyond the source RoD; the host can still clip to its timeline format.","advanced");
 D(s,"mix","Mix",1,0,1,"0 = exact bypass in the same image association; 1 = full effect.");return kOfxStatOK;
}
OfxParamHandle get(OfxParamSetHandle s,const char*n){OfxParamHandle h=nullptr;return pa->paramGetHandle(s,n,&h,nullptr)==kOfxStatOK?h:nullptr;}
double rd(OfxParamSetHandle s,const char*n,double t,double def){auto h=get(s,n);double x=def;if(h)ck(pa->paramGetValueAtTime(h,t,&x));return x;}
int ri(OfxParamSetHandle s,const char*n,double t,int def){auto h=get(s,n);int x=def;if(h)ck(pa->paramGetValueAtTime(h,t,&x));return x;}
Settings settings(OfxImageEffectHandle e,double t){
 auto s=params(e);Settings p;p.time=t;p.fps=dbl(props(e),kOfxImageEffectPropFrameRate,0,24);auto d=[&](const char*n,double v){return rd(s,n,t,v);};p.threshold=d("threshold",.68);p.length=d("length",42);p.rotation=d("rotation",25);p.cross=d("cross",72)/100;p.width=d("width",2.1);p.strength=d("strength",.82);p.halo=d("halo",.18);p.sizeWiggle=d("sizeWiggle",14)/100;p.strengthWiggle=d("strengthWiggle",18)/100;p.twinkleHz=d("twinkleHz",.85);p.seed=ri(s,"seed",t,17);p.quality=ri(s,"quality",t,1);p.mix=d("mix",1);p.flashRate=d("flashRate",0);p.flashDuration=d("flashDuration",.12);p.flashRandom=d("flashRandom",85)/100;return clean(p);
}
OfxRectD rod(OfxImageEffectHandle e,double t){OfxRectD r{};auto s=clip(e,"Source");if(!s)throw kOfxStatFailed;ck(ef->clipGetRegionOfDefinition(s,t,&r));if(!std::isfinite(r.x1)||!std::isfinite(r.y1)||!std::isfinite(r.x2)||!std::isfinite(r.y2)||r.x2<=r.x1||r.y2<=r.y1)throw kOfxStatErrImageFormat;return r;}
struct Img{
 OfxPropertySetHandle h=nullptr;Image i{};
 Img(OfxImageClipHandle c,double t,const OfxRectD*region,double sx,double sy){
  ck(ef->clipGetImage(c,t,region,&h));if(!h)throw kOfxStatFailed;
  try{
   if(str(h,kOfxImageEffectPropPixelDepth)!=kOfxBitDepthFloat||str(h,kOfxImageEffectPropComponents)!=kOfxImageComponentRGBA)throw kOfxStatErrImageFormat;
   int b[4],r[4],rb=0;void*data=nullptr;ck(pr->propGetIntN(h,kOfxImagePropBounds,4,b));ck(pr->propGetIntN(h,kOfxImagePropRegionOfDefinition,4,r));ck(pr->propGetInt(h,kOfxImagePropRowBytes,0,&rb));ck(pr->propGetPointer(h,kOfxImagePropData,0,&data));
   i.data=static_cast<char*>(data);i.bounds={b[0],b[1],b[2],b[3]};i.rod={r[0],r[1],r[2],r[3]};i.rowBytes=rb;i.par=dbl(h,kOfxImagePropPixelAspectRatio,0,1);i.sx=sx;i.sy=sy;
   auto a=str(h,kOfxImageEffectPropPreMultiplication);i.assoc=a==kOfxImageUnPreMultiplied?Association::Straight:a==kOfxImageOpaque?Association::Opaque:Association::Premul;
   if(!good(i))throw kOfxStatErrImageFormat;
  }catch(...){ef->clipReleaseImage(h);h=nullptr;throw;}
 }
 ~Img(){if(h)ef->clipReleaseImage(h);}Img(const Img&)=delete;
};
struct Work{int a,b;const Rows*job;OfxImageEffectHandle e;};
void invoke(unsigned i,unsigned n,void*v){auto&w=*static_cast<Work*>(v);if(n==0)return;int a=w.a+(w.b-w.a)*i/n,b=w.a+(w.b-w.a)*(i+1)/n;if(a<b&&!ef->abort(w.e))(*w.job)(a,b);}
Parallel parallelFor(OfxImageEffectHandle e){return [e](int a,int b,const Rows&job){if(a>=b||ef->abort(e))return;unsigned n=1;if(mt&&mt->multiThread&&mt->multiThreadNumCPUs)mt->multiThreadNumCPUs(&n);n=std::max(1u,std::min({n,8u,unsigned(b-a)}));if(n==1||b-a<16)job(a,b);else{Work w{a,b,&job,e};auto st=mt->multiThread(invoke,n,&w);if(st!=kOfxStatOK&&!ef->abort(e))job(a,b);}};}
OfxStatus render(OfxImageEffectHandle e,OfxPropertySetHandle in){
 double t=dbl(in,kOfxPropTime),sx=dbl(in,kOfxImageEffectPropRenderScale,0,1),sy=dbl(in,kOfxImageEffectPropRenderScale,1,1);
 if(!std::isfinite(sx)||!std::isfinite(sy)||sx<=0||sy<=0)return kOfxStatErrValue;
 int w[4];ck(pr->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,w));Rect win{w[0],w[1],w[2],w[3]};
 int cuda=0;pr->propGetInt(in,kOfxImageEffectPropCudaEnabled,0,&cuda);for(const char*key:{kOfxImageEffectPropOpenCLEnabled,kOfxImageEffectPropMetalEnabled,kOfxImageEffectPropOpenGLEnabled}){int other=0;pr->propGetInt(in,key,0,&other);if(other)return kOfxStatErrUnsupported;}if(ef->abort(e))return kOfxStatFailed;
 auto o=clip(e,"Output"),s=clip(e,"Source");if(!o||!s)return kOfxStatFailed;
 Img dst(o,t,nullptr,sx,sy);win=intersect(win,intersect(dst.i.bounds,dst.i.rod));if(!valid(win))return kOfxStatOK;auto p=settings(e,t);auto rr=rod(e,t);Img src(s,t,&rr,sx,sy);
 if(!containsRoD(src.i)||src.i.par!=dst.i.par)return kOfxStatErrImageFormat;
 if(dst.i.assoc==Association::Opaque&&(src.i.assoc!=Association::Opaque||win.x1<src.i.rod.x1||win.y1<src.i.rod.y1||win.x2>src.i.rod.x2||win.y2>src.i.rod.y2))return kOfxStatErrImageFormat;
 if(cuda){gpuTouched=true;void*stream=nullptr;bool supplied=pr->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&stream)==kOfxStatOK;auto r=renderGPU(src.i,dst.i,win,p,stream,supplied);
   if(!r.ok){std::fprintf(stderr,"AC Sparkle: CUDA %s (%d)\n",r.stage,r.code);return kOfxStatFailed;}
   return ef->abort(e)?kOfxStatFailed:kOfxStatOK;}
 if(ef->abort(e))return kOfxStatFailed;renderCPU(src.i,dst.i,win,p,parallelFor(e));return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
}
OfxStatus entry(const char*a,const void*h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();
  if(!std::strcmp(a,kOfxActionUnload)){if(loadCount>0&&--loadCount==0&&gpuTouched)cleanupGPU();return kOfxStatOK;}
  auto e=(OfxImageEffectHandle)h;if(!std::strcmp(a,kOfxActionDescribe))return describe(e);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return ctx(e,in);
  if(!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,in);
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){double t=dbl(in,kOfxPropTime);auto r=rod(e,t);auto p=settings(e,t);if(ri(params(e),"expand",t,0)&&p.mix>0&&p.strength>0){double m=18+p.length*(1+p.sizeWiggle)+p.width*1.5;r.x1-=m;r.y1-=m;r.x2+=m;r.y2+=m;}double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)&&clip(e,"Source")){auto r=rod(e,dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){pr->propSetString(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);pr->propSetInt(out,kOfxImageEffectFrameVarying,0,1);pr->propSetInt(out,kOfxImageClipPropContinuousSamples,0,1);return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)&&clip(e,"Source")){double t=dbl(in,kOfxPropTime);auto p=settings(e,t);OfxPropertySetHandle cp;ck(ef->clipGetPropertySet(clip(e,"Source"),&cp));if((p.mix==0||p.strength==0)&&str(cp,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied){ck(pr->propSetString(out,kOfxPropName,0,"Source"));ck(pr->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;}}
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(const std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxPlugin effect={kOfxImageEffectPluginApi,1,"com.46slv.animefx.sparkle.trial",0,3,setHost,entry};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin*OfxGetPlugin(int i){return i==0?&effect:nullptr;}
