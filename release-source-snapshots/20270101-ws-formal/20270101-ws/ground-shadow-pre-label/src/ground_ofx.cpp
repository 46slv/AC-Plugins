#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMultiThread.h"
#include "ofxGPURender.h"
#include "ground_core.h"
#include "ground_gpu.h"
#include <atomic>
#include <cstdio>
#include <string>
#include <new>
using namespace acground;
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
 auto h=props(e);label(h,"AC Ground Shadow (Preview)");pr->propSetString(h,kOfxImageEffectPluginPropGrouping,0,"AC - Lighting"); pr->propSetString(h,kOfxPropPluginDescription,0,"Pivot-anchored filled mirror silhouette projected onto the ground; independent length, width, taper and softness.");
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
 D(s,"pivotX","Pivot X (%)",50,-100,200,"Contact point X in source bounds, 0 left / 100 right.",nullptr,100);
 D(s,"pivotY","Pivot Y (%)",20,-100,200,"Contact point Y in source bounds, 0 bottom / 100 top.",nullptr,100);
 D(s,"direction","Direction (deg)",305,-360,360,"Ground projection direction. 270 down; near-horizontal endpoints retain a minimum vertical slope to avoid singular geometry.");
 D(s,"length","Length (%)",55,0,300,"Projected distance per source height above the pivot. Zero disables; 100 percent is mirror length.",nullptr,150);
 D(s,"width","Width (%)",100,5,300,"Width scale across the shadow direction; 100 preserves silhouette width.",nullptr,200);
 D(s,"tipWidth","Tip Width (%)",75,5,200,"Width at source top relative to pivot width. 100 is parallel, smaller narrows toward the tip.");
 D(s,"skew","Skew (%)",0,-150,150,"Lateral shear relative to source height. Pivot remains fixed.");
 auto rgb=define(s,"color","Shadow Color",kOfxParamTypeRGB,nullptr,"Filled shadow color in working space, independent of cel colors.");
 for(int j=0;j<3;j++){double v[]={.055,.08,.14};pr->propSetDouble(rgb,kOfxParamPropDefault,j,v[j]);pr->propSetDouble(rgb,kOfxParamPropMin,j,0);pr->propSetDouble(rgb,kOfxParamPropMax,j,16);pr->propSetDouble(rgb,kOfxParamPropDisplayMin,j,0);pr->propSetDouble(rgb,kOfxParamPropDisplayMax,j,1);}
 D(s,"opacity","Opacity (%)",68,0,100,"Maximum shadow alpha.");
 D(s,"softness","Softness (px)",3,0,48,"Gaussian support radius in full-resolution square pixels; 0 hard cel shadow.",nullptr,24);
 C(s,"output","Output",0,{"Composite","Shadow Only"},"Composite keeps original cel above the projected shadow; Shadow Only outputs a separate premultiplied layer.");
 B(s,"expand","Expand Canvas",0,"Include projected shadow outside the source region. Default crops to source canvas.");
 return kOfxStatOK;
}
OfxParamHandle get(OfxParamSetHandle s,const char*n){OfxParamHandle h=nullptr;return pa->paramGetHandle(s,n,&h,nullptr)==kOfxStatOK?h:nullptr;}
double rd(OfxParamSetHandle s,const char*n,double t,double def){auto h=get(s,n);double x=def;if(h)ck(pa->paramGetValueAtTime(h,t,&x));return x;}
int ri(OfxParamSetHandle s,const char*n,double t,int def){auto h=get(s,n);int x=def;if(h)ck(pa->paramGetValueAtTime(h,t,&x));return x;}
Settings settings(OfxImageEffectHandle e,double t){
 auto s=params(e);Settings p;
 p.pivotX=rd(s,"pivotX",t,50)/100.;p.pivotY=rd(s,"pivotY",t,20)/100.;p.length=rd(s,"length",t,55)/100.;p.direction=rd(s,"direction",t,305);p.width=rd(s,"width",t,100)/100.;p.tip=rd(s,"tipWidth",t,75)/100.;p.skew=rd(s,"skew",t,0)/100.;p.softness=rd(s,"softness",t,3);p.opacity=rd(s,"opacity",t,68)/100.;p.mode=ri(s,"output",t,0);p.expand=ri(s,"expand",t,0)!=0;
 auto rgb=get(s,"color");if(rgb)ck(pa->paramGetValueAtTime(rgb,t,&p.r,&p.g,&p.b));return clean(p);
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
   if(!r.ok){std::fprintf(stderr,"AC Ground Shadow: CUDA %s (%d)\n",r.stage,r.code);return kOfxStatFailed;}
   return ef->abort(e)?kOfxStatFailed:kOfxStatOK;}
 if(ef->abort(e))return kOfxStatFailed;renderCPU(src.i,dst.i,win,p,parallelFor(e));return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
}
OfxStatus entry(const char*a,const void*h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();
  if(!std::strcmp(a,kOfxActionUnload)){if(loadCount>0&&--loadCount==0&&gpuTouched.exchange(false))cleanupGPU();return kOfxStatOK;}
  auto e=(OfxImageEffectHandle)h;if(!std::strcmp(a,kOfxActionDescribe))return describe(e);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return ctx(e,in);
  if(!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,in);
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){
   double t=dbl(in,kOfxPropTime);auto rr=rod(e,t);auto p=settings(e,t);
   if(p.expand&&active(p)){auto b=projectedBounds({rr.x1,rr.y1,rr.x2,rr.y2},p);rr.x1=std::min(rr.x1,b.x1);rr.y1=std::min(rr.y1,b.y1);rr.x2=std::max(rr.x2,b.x2);rr.y2=std::max(rr.y2,b.y2);}
   double v[]={rr.x1,rr.y1,rr.x2,rr.y2};ck(pr->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)&&clip(e,"Source")){auto rr=rod(e,dbl(in,kOfxPropTime));double v[]={rr.x1,rr.y1,rr.x2,rr.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){pr->propSetString(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)&&clip(e,"Source")){
    double t=dbl(in,kOfxPropTime);auto p=settings(e,t);OfxPropertySetHandle cp;ck(ef->clipGetPropertySet(clip(e,"Source"),&cp));
    if(!active(p)&&p.mode==0&&str(cp,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied){ck(pr->propSetString(out,kOfxPropName,0,"Source"));ck(pr->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;}
  }
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(const std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxPlugin effect={kOfxImageEffectPluginApi,1,"com.46slv.animefx.groundshadow.trial",0,2,setHost,entry};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin*OfxGetPlugin(int i){return i==0?&effect:nullptr;}
