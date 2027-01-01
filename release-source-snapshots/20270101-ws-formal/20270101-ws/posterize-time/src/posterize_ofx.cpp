#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMessage.h"
#include "time_core.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>
#include <new>
#include <string>
namespace {
OfxHost* host=nullptr;
const OfxImageEffectSuiteV1* fx=nullptr;const OfxPropertySuiteV1* prop=nullptr;
const OfxParameterSuiteV1* param=nullptr;
std::mutex tracem;
void trace(const char*action,double t,double s,int hc,int status=0)noexcept{
 // Opt-in diagnostic for the independent synthetic host QA process only.
 // No frame contents, paths, clip names, or user material recorded.
 const char* name=std::getenv("AC_POSTERIZE_QA_TRACE");if(!name||!*name)return;
 try{std::lock_guard<std::mutex> g(tracem);FILE*f=nullptr;
#ifdef _WIN32
 if(fopen_s(&f,name,"ab")!=0)return;
#else
 f=std::fopen(name,"ab");
#endif
 if(f){std::fprintf(f,"%s t=%.12g sample=%.12g temporal=%d status=%d\n",action,t,s,hc,status);std::fclose(f);}}
 catch(...){}
}
void ck(OfxStatus s){if(s!=kOfxStatOK)throw s;}
void setHost(OfxHost*h){host=h;}
int geti(OfxPropertySetHandle p,const char*n,int d=0,int idx=0){int v=d;return p&&prop->propGetInt(p,n,idx,&v)==kOfxStatOK?v:d;}
double getd(OfxPropertySetHandle p,const char*n,double d=0,int idx=0){double v=d;return p&&prop->propGetDouble(p,n,idx,&v)==kOfxStatOK?v:d;}
std::string gets(OfxPropertySetHandle p,const char*n){char*v=nullptr;return p&&prop->propGetString(p,n,0,&v)==kOfxStatOK&&v?v:"";}
int temporal(){return host&&host->host?geti(host->host,kOfxImageEffectPropTemporalClipAccess,-1):-1;}
bool temporalAllowed(){return temporal()==1;}
OfxPropertySetHandle ep(OfxImageEffectHandle e){OfxPropertySetHandle h=nullptr;ck(fx->getPropertySet(e,&h));return h;}
OfxPropertySetHandle cp(OfxImageClipHandle c){OfxPropertySetHandle h=nullptr;ck(fx->clipGetPropertySet(c,&h));return h;}
OfxImageClipHandle clip(OfxImageEffectHandle e,const char*n){OfxImageClipHandle c=nullptr;ck(fx->clipGetHandle(e,n,&c,nullptr));if(!c)throw OfxStatus(kOfxStatFailed);return c;}
OfxParamSetHandle ps(OfxImageEffectHandle e){OfxParamSetHandle p=nullptr;ck(fx->getParamSet(e,&p));return p;}
pt::Range range(OfxPropertySetHandle h){
 double lo=0,hi=0;int a=prop->propGetDouble(h,kOfxImageEffectPropFrameRange,0,&lo),b=prop->propGetDouble(h,kOfxImageEffectPropFrameRange,1,&hi);
 return {lo,hi,a==kOfxStatOK&&b==kOfxStatOK&&std::isfinite(lo)&&std::isfinite(hi)&&lo<=hi&&std::abs(lo)<1e12&&std::abs(hi)<1e12};
}
double requested(OfxImageEffectHandle e,double t){
 OfxParamHandle ph=nullptr;ck(param->paramGetHandle(ps(e),"fps",&ph,nullptr));double target=0;ck(param->paramGetValueAtTime(ph,t,&target));
 auto src=cp(clip(e,"Source"));auto out=cp(clip(e,"Output"));double rate=getd(out,kOfxImageEffectPropFrameRate,0);
 if(!pt::validRate(rate))rate=getd(ep(e),kOfxImageEffectPropFrameRate,0);
 if(!pt::validRate(rate))throw OfxStatus(kOfxStatErrUnsupported);
 auto rs=range(src),ro=range(out);double s=pt::sampleTime(t,rate,target,rs,ro);
 return s;
}
OfxStatus load(){
 if(!host||!host->fetchSuite)return kOfxStatErrMissingHostFeature;
 fx=(const OfxImageEffectSuiteV1*)host->fetchSuite(host->host,kOfxImageEffectSuite,1);
 prop=(const OfxPropertySuiteV1*)host->fetchSuite(host->host,kOfxPropertySuite,1);
 param=(const OfxParameterSuiteV1*)host->fetchSuite(host->host,kOfxParameterSuite,1);
 if(!fx||!prop||!param)return kOfxStatErrMissingHostFeature;trace("load",0,0,temporal());return kOfxStatOK;
}
OfxStatus describe(OfxImageEffectHandle e){
 auto h=ep(e);
 ck(prop->propSetString(h,kOfxPropLabel,0,"AC Posterize Time"));
 ck(prop->propSetString(h,kOfxImageEffectPluginPropGrouping,0,"AC - Motion and FX"));
 prop->propSetString(h,kOfxPropPluginDescription,0,"Snap input video to a lower frame cadence and hold each selected frame. Duration unchanged.");
 ck(prop->propSetString(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter));
 ck(prop->propSetString(h,kOfxImageEffectPropSupportedContexts,1,kOfxImageEffectContextGeneral));
 ck(prop->propSetString(h,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat));
 ck(prop->propSetInt(h,kOfxImageEffectPropTemporalClipAccess,0,1));
 ck(prop->propSetInt(h,kOfxImageEffectPropSupportsMultiResolution,0,1));
 ck(prop->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0));
 ck(prop->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipDepths,0,0));
 ck(prop->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipPARs,0,0));
 ck(prop->propSetString(h,kOfxImageEffectPluginRenderThreadSafety,0,kOfxImageEffectRenderFullySafe));
 ck(prop->propSetInt(h,kOfxImageEffectPluginPropHostFrameThreading,0,0));
 return kOfxStatOK;
}
OfxStatus describeCtx(OfxImageEffectHandle e){
 for(const char*n:{"Source","Output"}){OfxPropertySetHandle h=nullptr;ck(fx->clipDefine(e,n,&h));
  ck(prop->propSetString(h,kOfxImageEffectPropSupportedComponents,0,kOfxImageComponentRGBA));
  if(!std::strcmp(n,"Source")){ck(prop->propSetInt(h,kOfxImageClipPropOptional,0,0));ck(prop->propSetInt(h,kOfxImageEffectPropTemporalClipAccess,0,1));}
  ck(prop->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0));
 }
 OfxPropertySetHandle h=nullptr;ck(param->paramDefine(ps(e),kOfxParamTypeDouble,"fps",&h));
 ck(prop->propSetString(h,kOfxPropLabel,0,"FPS"));
 ck(prop->propSetString(h,kOfxParamPropHint,0,"Target frames per second; 0 or timeline FPS and higher bypass. No interpolation or duration change."));
 ck(prop->propSetDouble(h,kOfxParamPropDefault,0,12));ck(prop->propSetDouble(h,kOfxParamPropMin,0,0));
 ck(prop->propSetDouble(h,kOfxParamPropMax,0,240));ck(prop->propSetDouble(h,kOfxParamPropDisplayMin,0,0));ck(prop->propSetDouble(h,kOfxParamPropDisplayMax,0,60));
 ck(prop->propSetDouble(h,kOfxParamPropIncrement,0,.1));return kOfxStatOK;
}
struct Img {
 OfxPropertySetHandle h=nullptr;unsigned char* ptr=nullptr;int b[4]{},stride=0;std::string prem;
 Img(OfxImageClipHandle c,double t){
  auto status=fx->clipGetImage(c,t,nullptr,&h);if(status!=kOfxStatOK||!h){trace("clipGetImage-failed",t,t,temporal(),status);if(h)fx->clipReleaseImage(h);h=nullptr;throw OfxStatus(status==kOfxStatOK?kOfxStatFailed:status);}
  try{if(gets(h,kOfxImageEffectPropPixelDepth)!=kOfxBitDepthFloat||gets(h,kOfxImageEffectPropComponents)!=kOfxImageComponentRGBA)throw OfxStatus(kOfxStatErrImageFormat);
   ck(prop->propGetIntN(h,kOfxImagePropBounds,4,b));ck(prop->propGetInt(h,kOfxImagePropRowBytes,0,&stride));void*p=nullptr;ck(prop->propGetPointer(h,kOfxImagePropData,0,&p));ptr=(unsigned char*)p;
   const int64_t w=int64_t(b[2])-b[0],v=int64_t(b[3])-b[1];if(!ptr||w<=0||v<=0||w>16384||v>16384||std::abs(int64_t(stride))<w*16)throw OfxStatus(kOfxStatErrImageFormat);
   prem=gets(h,kOfxImageEffectPropPreMultiplication);
  }catch(...){fx->clipReleaseImage(h);h=nullptr;throw;}
 }
 ~Img(){if(h)fx->clipReleaseImage(h);}
 Img(const Img&)=delete;Img&operator=(const Img&)=delete;
 unsigned char* at(int x,int y)const{return ptr+(int64_t(y)-b[1])*stride+(int64_t(x)-b[0])*16;}
 bool contains(int x,int y)const{return x>=b[0]&&x<b[2]&&y>=b[1]&&y<b[3];}
 bool same(const Img&o)const{return ptr==o.ptr&&stride==o.stride&&std::memcmp(b,o.b,sizeof b)==0&&prem==o.prem;}
 std::pair<uintptr_t,uintptr_t> span()const{
  auto a=reinterpret_cast<uintptr_t>(at(b[0],b[1])),z=reinterpret_cast<uintptr_t>(at(b[0],b[3]-1));return {std::min(a,z),std::max(a,z)+size_t(b[2]-b[0])*16};
 }
};
void pixel(const Img&src,const Img&dst,int x,int y,unsigned char* out){
 if(!src.contains(x,y)){std::memset(out,0,16);return;}
 auto p=src.at(x,y);
 if(src.prem==dst.prem||src.prem.empty()||dst.prem.empty()||src.prem==kOfxImageOpaque||dst.prem==kOfxImageOpaque){std::memcpy(out,p,16);return;}
 float v[4];std::memcpy(v,p,16);
 if(src.prem==kOfxImageUnPreMultiplied&&dst.prem==kOfxImagePreMultiplied){for(int k=0;k<3;k++)v[k]=v[3]==0?0:v[k]*v[3];}
 else if(src.prem==kOfxImagePreMultiplied&&dst.prem==kOfxImageUnPreMultiplied){for(int k=0;k<3;k++)v[k]=v[3]==0?0:v[k]/v[3];}
 std::memcpy(out,v,16);
}
OfxStatus render(OfxImageEffectHandle e,OfxPropertySetHandle in,double t,double s){
 if(s!=t&&!temporalAllowed())return kOfxStatErrUnsupported;
 if(fx->abort(e))return kOfxStatOK;
 Img src(clip(e,"Source"),s),dst(clip(e,"Output"),t);
 trace("render-image",t,s,temporal(),kOfxStatOK);
 int r[4];ck(prop->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,r));
 r[0]=std::max(r[0],dst.b[0]);r[1]=std::max(r[1],dst.b[1]);r[2]=std::min(r[2],dst.b[2]);r[3]=std::min(r[3],dst.b[3]);if(r[2]<=r[0]||r[3]<=r[1]||src.same(dst))return kOfxStatOK;
 auto a=src.span(),b=dst.span();bool alias=a.first<b.second&&b.first<a.second;
 size_t rb=size_t(r[2]-r[0])*16;
 const bool wholeCopy=(src.prem==dst.prem||src.prem.empty()||dst.prem.empty()||src.prem==kOfxImageOpaque||dst.prem==kOfxImageOpaque)&&src.contains(r[0],r[1])&&src.contains(r[2]-1,r[3]-1);
 std::vector<unsigned char> tmp;
 if(alias){size_t n=rb*size_t(r[3]-r[1]);if(n>512ull*1024ull*1024ull)return kOfxStatErrMemory;tmp.resize(n);}
 for(int y=r[1];y<r[3];++y){
  if(fx->abort(e))return kOfxStatOK;
  unsigned char* d=alias?tmp.data()+rb*size_t(y-r[1]):dst.at(r[0],y);
  if(wholeCopy)std::memcpy(d,src.at(r[0],y),rb);
  else for(int x=r[0];x<r[2];++x)pixel(src,dst,x,y,d+size_t(x-r[0])*16);
 }
 if(alias)for(int y=r[1];y<r[3];++y)std::memcpy(dst.at(r[0],y),tmp.data()+rb*size_t(y-r[1]),rb);
 return kOfxStatOK;
}
OfxStatus entry(const char*a,const void*handle,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  auto e=(OfxImageEffectHandle)handle;
  if(!std::strcmp(a,kOfxActionLoad))return load();
  if(!std::strcmp(a,kOfxActionUnload)||!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxActionDescribe))return describe(e);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return describeCtx(e);
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){
   auto p=gets(cp(clip(e,"Source")),kOfxImageEffectPropPreMultiplication);
   if(!p.empty())prop->propSetString(out,kOfxImageEffectPropPreMultiplication,0,p.c_str());
   prop->propSetInt(out,kOfxImageEffectFrameVarying,0,1);prop->propSetInt(out,kOfxImageClipPropContinuousSamples,0,0);
   return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionGetFramesNeeded)||!std::strcmp(a,kOfxImageEffectActionIsIdentity)||!std::strcmp(a,kOfxImageEffectActionRender)||!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){
   const double t=getd(in,kOfxPropTime,std::numeric_limits<double>::quiet_NaN());if(!std::isfinite(t))return kOfxStatFailed;
   double s=requested(e,t);trace(a,t,s,temporal());
   if(s!=t&&!temporalAllowed())return kOfxStatErrUnsupported;
   if(!std::strcmp(a,kOfxImageEffectActionGetFramesNeeded)){double f[2]={s,s};ck(prop->propSetDoubleN(out,"OfxImageClipPropFrameRange_Source",2,f));return kOfxStatOK;}
   if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)){
    // Safe current-frame pass-through. Alternate-time identity is a legal OFX
    // optimization, but this candidate deliberately exercises explicit fetch.
    // Opt-in test switch is enabled only with the QA trace environment.
    bool opt=std::getenv("AC_POSTERIZE_QA_TRACE")&&std::getenv("AC_POSTERIZE_QA_IDENTITY");
    if(s==t||opt){ck(prop->propSetString(out,kOfxPropName,0,"Source"));ck(prop->propSetDouble(out,kOfxPropTime,0,s));return kOfxStatOK;}return kOfxStatReplyDefault;
   }
   if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){OfxRectD r;ck(fx->clipGetRegionOfDefinition(clip(e,"Source"),s,&r));double b[]={r.x1,r.y1,r.x2,r.y2};ck(prop->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,b));return kOfxStatOK;}
   return render(e,in,t,s);
  }
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)){double b[4];ck(prop->propGetDoubleN(in,kOfxImageEffectPropRegionOfInterest,4,b));ck(prop->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,b));return kOfxStatOK;}
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxPlugin plugin={kOfxImageEffectPluginApi,1,"com.46slv.animefx.posterizetime.trial",0,1,setHost,entry};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin* OfxGetPlugin(int i){return i==0?&plugin:nullptr;}
