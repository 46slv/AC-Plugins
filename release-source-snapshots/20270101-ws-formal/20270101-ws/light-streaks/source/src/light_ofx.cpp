#include "light_core.h"
#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include <cstring>
#include <limits>
#include <vector>
#include <new>
#include <cstdint>

namespace {
OfxHost* host=nullptr;
const OfxImageEffectSuiteV1* fx=nullptr;
const OfxPropertySuiteV1* prop=nullptr;
const OfxParameterSuiteV1* param=nullptr;
void check(OfxStatus s){if(s!=kOfxStatOK)throw s;}
void setHost(OfxHost*h){host=h;}
double getD(OfxPropertySetHandle h,const char*k,int idx,double d){
 double v;return h&&prop->propGetDouble(h,k,idx,&v)==kOfxStatOK?v:d;
}
bool isStr(OfxPropertySetHandle h,const char*k,const char*v){
 char*s=nullptr;return h&&prop->propGetString(h,k,0,&s)==kOfxStatOK&&s&&!std::strcmp(s,v);
}
OfxPropertySetHandle ep(OfxImageEffectHandle e){OfxPropertySetHandle h=nullptr;check(fx->getPropertySet(e,&h));return h;}
OfxPropertySetHandle cp(OfxImageClipHandle c){OfxPropertySetHandle h=nullptr;check(fx->clipGetPropertySet(c,&h));return h;}
OfxParamSetHandle ps(OfxImageEffectHandle e){OfxParamSetHandle h=nullptr;check(fx->getParamSet(e,&h));return h;}
OfxImageClipHandle clip(OfxImageEffectHandle e,const char*n){OfxImageClipHandle c=nullptr;check(fx->clipGetHandle(e,n,&c,nullptr));if(!c)throw OfxStatus(kOfxStatErrBadHandle);return c;}
OfxParamHandle parameter(OfxParamSetHandle s,const char*n){OfxParamHandle h=nullptr;check(param->paramGetHandle(s,n,&h,nullptr));return h;}
void setS(OfxPropertySetHandle h,const char*p,int i,const char*v){check(prop->propSetString(h,p,i,v));}
void setI(OfxPropertySetHandle h,const char*p,int i,int v){check(prop->propSetInt(h,p,i,v));}
void setD(OfxPropertySetHandle h,const char*p,int i,double v){check(prop->propSetDouble(h,p,i,v));}
OfxStatus load(){
 if(!host||!host->fetchSuite)return kOfxStatErrMissingHostFeature;
 fx=(const OfxImageEffectSuiteV1*)host->fetchSuite(host->host,kOfxImageEffectSuite,1);
 prop=(const OfxPropertySuiteV1*)host->fetchSuite(host->host,kOfxPropertySuite,1);
 param=(const OfxParameterSuiteV1*)host->fetchSuite(host->host,kOfxParameterSuite,1);
 return fx&&prop&&param?kOfxStatOK:kOfxStatErrMissingHostFeature;
}
OfxStatus describe(OfxImageEffectHandle e){
 auto h=ep(e);
 setS(h,kOfxPropLabel,0,"AC Light Streaks");
 setS(h,kOfxImageEffectPluginPropGrouping,0,"AC - Lighting");
 prop->propSetString(h,kOfxPropPluginDescription,0,"A fan of fine moving light lines, with irregular breaks. No glow or scene mask. Alpha output or composite.");
 setS(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextFilter);
 setS(h,kOfxImageEffectPropSupportedContexts,1,kOfxImageEffectContextGeneral);
 setS(h,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat);
 setI(h,kOfxImageEffectPropSupportsMultiResolution,0,1);
 setI(h,kOfxImageEffectPropSupportsTiles,0,1);
 setI(h,kOfxImageEffectPropSupportsMultipleClipPARs,0,0);
 setS(h,kOfxImageEffectPluginRenderThreadSafety,0,kOfxImageEffectRenderFullySafe);
 setI(h,kOfxImageEffectPluginPropHostFrameThreading,0,0);
 return kOfxStatOK;
}
OfxPropertySetHandle define(OfxParamSetHandle p,const char*type,const char*id,const char*label,const char*hint){
 OfxPropertySetHandle h=nullptr;check(param->paramDefine(p,type,id,&h));
 setS(h,kOfxPropLabel,0,label);setS(h,kOfxParamPropHint,0,hint);return h;
}
void dbl(OfxParamSetHandle p,const char*id,const char*label,const char*hint,double def,double lo,double hi,double dlo,double dhi,double step){
 auto h=define(p,kOfxParamTypeDouble,id,label,hint);
 setD(h,kOfxParamPropDefault,0,def);setD(h,kOfxParamPropMin,0,lo);setD(h,kOfxParamPropMax,0,hi);
 setD(h,kOfxParamPropDisplayMin,0,dlo);setD(h,kOfxParamPropDisplayMax,0,dhi);setD(h,kOfxParamPropIncrement,0,step);
}
void integer(OfxParamSetHandle p,const char*id,const char*label,const char*hint,int def,int lo,int hi,int dlo,int dhi){
 auto h=define(p,kOfxParamTypeInteger,id,label,hint);
 setI(h,kOfxParamPropDefault,0,def);setI(h,kOfxParamPropMin,0,lo);setI(h,kOfxParamPropMax,0,hi);
 setI(h,kOfxParamPropDisplayMin,0,dlo);setI(h,kOfxParamPropDisplayMax,0,dhi);
}
OfxStatus describeContext(OfxImageEffectHandle e){
 for(const char*n:{"Source","Output"}){
  OfxPropertySetHandle h=nullptr;check(fx->clipDefine(e,n,&h));
  setS(h,kOfxImageEffectPropSupportedComponents,0,kOfxImageComponentRGBA);
  setI(h,kOfxImageEffectPropSupportsTiles,0,1);
  if(!std::strcmp(n,"Source"))setI(h,kOfxImageClipPropOptional,0,0);
 }
 const auto d=acl::Controls{};const auto p=ps(e);
 auto h=define(p,kOfxParamTypeDouble2D,"start","Start Position (%)","Image bottom-left = 0,0, top-right = 100,100. Values outside the frame are allowed.");
 // A plain 2D parameter intentionally keeps these numbers as percentages.
 for(int i=0;i<2;++i){
  setD(h,kOfxParamPropDefault,i,i==0?d.sx:d.sy);setD(h,kOfxParamPropMin,i,-400);setD(h,kOfxParamPropMax,i,500);
  setD(h,kOfxParamPropDisplayMin,i,-50);setD(h,kOfxParamPropDisplayMax,i,250);
 }
 setD(h,kOfxParamPropIncrement,0,.1);
 dbl(p,"direction","Direction (deg)","0 = right, 90 = up, 180 = left, 270 = down.",d.direction,-3600,3600,0,360,.1);
 dbl(p,"spread","Spread (deg)","Fan opening angle. Zero uses the same direction for all lines.",d.spread,0,180,0,90,.1);
 dbl(p,"length","Length (% Height)","Maximum ray reach as a percentage of image height. Gaps do not reduce the reach.",d.length,0,600,0,400,1);
 integer(p,"count","Line Count","Number of rays; some may be cropped.",d.count,0,64,0,24);
 integer(p,"breaks","Breaks per Line","Number of moving gaps per uncropped ray pattern. 0 makes each line continuous.",d.breaks,0,12,0,12);
 dbl(p,"width","Width (% Height)","Reference line width. Each ray has natural width variation.",d.width,0,12,0,2,.01);
 dbl(p,"speed","Speed (% Height/s)","0 freezes travel and side drift. Angle Drift is separate. Negative reverses travel.",d.speed,-600,600,-100,100,1);
 dbl(p,"gaps","Gap Size (%)","Scales irregular gap sizes without changing their count.",d.gapSize,0,300,0,200,1);
 dbl(p,"drift","Side Drift (% Height)","Small independent perpendicular movement. Speed 0 freezes it.",d.drift,0,8,0,3,.01);
 dbl(p,"angleDrift","Angle Drift (deg)","Maximum angular sway per ray about its start. Independent of travel speed. 0 keeps the center angles.",d.angleDrift,0,30,0,5,.01);
 dbl(p,"angleRate","Angle Drift Rate (Hz)","How quickly the independent ray orientations sway. 0 holds the center angles.",d.angleRate,0,8,0,2,.01);
 auto col=define(p,kOfxParamTypeRGB,"tint","Tint","Linear light color; the effect does not apply a glow.");
 for(int i=0;i<3;++i)setD(col,kOfxParamPropDefault,i,i==0?d.color.r:i==1?d.color.g:d.color.b);
 dbl(p,"strength","Intensity","Linear streak brightness, with HDR headroom.",d.strength,0,16,0,4,.01);
 integer(p,"seed","Seed","Reproducible pattern variation.",d.seed,0,2147483647,0,9999);
 h=define(p,kOfxParamTypeChoice,"mode","Output","Streaks Only produces a transparent premultiplied layer for separate masks, merges or glows.");
 setS(h,kOfxParamPropChoiceOption,0,"Composite");setS(h,kOfxParamPropChoiceOption,1,"Streaks Only");setI(h,kOfxParamPropDefault,0,0);
 return kOfxStatOK;
}
acl::Controls controls(OfxImageEffectHandle e,double t){
 auto p=ps(e);acl::Controls a;
 auto d=[&](const char*n,double&v){check(param->paramGetValueAtTime(parameter(p,n),t,&v));};
 auto i=[&](const char*n,int&v){check(param->paramGetValueAtTime(parameter(p,n),t,&v));};
 check(param->paramGetValueAtTime(parameter(p,"start"),t,&a.sx,&a.sy));
 d("direction",a.direction);d("spread",a.spread);d("length",a.length);d("width",a.width);d("speed",a.speed);
 d("strength",a.strength);d("drift",a.drift);d("gaps",a.gapSize);d("angleDrift",a.angleDrift);d("angleRate",a.angleRate);
 i("count",a.count);i("breaks",a.breaks);i("seed",a.seed);int mode=0;i("mode",mode);a.only=mode==1;
 double r=1,g=1,b=1;check(param->paramGetValueAtTime(parameter(p,"tint"),t,&r,&g,&b));
 a.color={float(acl::clean(r,0,16,1)),float(acl::clean(g,0,16,1)),float(acl::clean(b,0,16,1))};
 return acl::sanitize(a);
}
struct Img{
 OfxPropertySetHandle h=nullptr;uint8_t* data=nullptr;int b[4]{},row=0;bool straight=false;
 Img()=default;
 void open(OfxImageClipHandle c,double t){
  const auto s=fx->clipGetImage(c,t,nullptr,&h);
  if(s!=kOfxStatOK||!h)throw OfxStatus(s==kOfxStatOK?kOfxStatFailed:s);
  if(!isStr(h,kOfxImageEffectPropPixelDepth,kOfxBitDepthFloat)||!isStr(h,kOfxImageEffectPropComponents,kOfxImageComponentRGBA))throw OfxStatus(kOfxStatErrImageFormat);
  check(prop->propGetIntN(h,kOfxImagePropBounds,4,b));check(prop->propGetInt(h,kOfxImagePropRowBytes,0,&row));void*p=nullptr;
  check(prop->propGetPointer(h,kOfxImagePropData,0,&p));data=(uint8_t*)p;
  const int64_t w=int64_t(b[2])-b[0], y=int64_t(b[3])-b[1];
  if(!data||w<1||y<1||w>32768||y>32768||std::abs(int64_t(row))<w*16)throw OfxStatus(kOfxStatErrImageFormat);
  for(auto n:b)if(std::abs(int64_t(n))>1048576)throw OfxStatus(kOfxStatErrImageFormat);
  straight=isStr(h,kOfxImageEffectPropPreMultiplication,kOfxImageUnPreMultiplied);
 }
 ~Img(){if(h)fx->clipReleaseImage(h);}
 Img(const Img&)=delete;Img&operator=(const Img&)=delete;
 uint8_t* at(int x,int y)const{return data+(int64_t(y)-b[1])*row+(int64_t(x)-b[0])*16;}
 bool has(int x,int y)const{return x>=b[0]&&x<b[2]&&y>=b[1]&&y<b[3];}
 std::pair<uintptr_t,uintptr_t> span()const{
   const auto a=reinterpret_cast<uintptr_t>(at(b[0],b[1])),z=reinterpret_cast<uintptr_t>(at(b[0],b[3]-1));
   return {std::min(a,z),std::max(a,z)+size_t(b[2]-b[0])*16};
 }
};
acl::RGBA read(const uint8_t*p){acl::RGBA v;std::memcpy(&v,p,16);return v;}
void write(uint8_t*p,acl::RGBA v){std::memcpy(p,&v,16);}
acl::RGBA reprem(acl::RGBA v,bool srcStraight){
 if(v.a==0.f){v.r=v.g=v.b=0;}
 else {const float k=srcStraight?v.a:1.f/v.a;v.r*=k;v.g*=k;v.b*=k;}
 return v;
}
OfxStatus render(OfxImageEffectHandle e,OfxPropertySetHandle in,double t,acl::Controls p){
 if(fx->abort(e))return kOfxStatOK;
 auto out=clip(e,"Output"), sc=clip(e,"Source");
 Img dst,src;dst.open(out,t);if(!p.only)src.open(sc,t);
 auto eph=ep(e),outp=cp(out);
 // The fixed canvas is independent of host tiles or alpha crop. For hosts lacking the
 // project size, the Source's canonical ROD is the only safe multi-tile fallback.
 acl::Canvas c{getD(eph,kOfxImageEffectPropProjectOffset,0,0),getD(eph,kOfxImageEffectPropProjectOffset,1,0),
     getD(eph,kOfxImageEffectPropProjectSize,0,0),getD(eph,kOfxImageEffectPropProjectSize,1,0),
     getD(in,kOfxImageEffectPropRenderScale,0,1),getD(in,kOfxImageEffectPropRenderScale,1,1),
     getD(dst.h,kOfxImagePropPixelAspectRatio,0,getD(outp,kOfxImagePropPixelAspectRatio,0,1))};
 if(!(c.w>=1&&c.h>=1)){
  OfxRectD r{};check(fx->clipGetRegionOfDefinition(sc,t,&r));c.x0=r.x1;c.y0=r.y1;c.w=r.x2-r.x1;c.h=r.y2-r.y1;
 }
 if(!acl::valid(c))return kOfxStatErrImageFormat;
 int rv[4]{};check(prop->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,rv));
 const acl::Window w{std::max(rv[0],dst.b[0]),std::max(rv[1],dst.b[1]),std::min(rv[2],dst.b[2]),std::min(rv[3],dst.b[3])};
 if(w.x1>=w.x2||w.y1>=w.y2)return kOfxStatOK;
 const auto row=size_t(w.x2-w.x1)*16;
 bool alias=false,same=false;
 std::vector<uint8_t> bytes;
 if(!p.only){
  auto a=src.span(),b=dst.span();alias=a.first<b.second&&b.first<a.second;
  same=src.data==dst.data&&src.row==dst.row&&std::memcmp(src.b,dst.b,sizeof src.b)==0;
  if(alias&&!same){
   const auto n=row*size_t(w.y2-w.y1);
   if(n>512ull*1024*1024)return kOfxStatErrMemory;
   bytes.resize(n);
  }
 }
 const bool copy=!p.only&&src.straight==dst.straight&&src.has(w.x1,w.y1)&&src.has(w.x2-1,w.y2-1);
 if(!same||p.only||src.straight!=dst.straight)for(int y=w.y1;y<w.y2;++y){
  if((y&63)==0&&fx->abort(e))return kOfxStatOK;
  auto d=bytes.empty()?dst.at(w.x1,y):bytes.data()+row*size_t(y-w.y1);
  if(p.only)std::memset(d,0,row);
  else if(copy)std::memcpy(d,src.at(w.x1,y),row);
  else for(int x=w.x1;x<w.x2;++x){
   auto v=src.has(x,y)?read(src.at(x,y)):acl::RGBA{};
   if(src.straight!=dst.straight)v=reprem(v,src.straight);
   write(d+size_t(x-w.x1)*16,v);
  }
 }
 if(!bytes.empty())for(int y=w.y1;y<w.y2;++y)std::memcpy(dst.at(w.x1,y),bytes.data()+row*size_t(y-w.y1),row);
 double fps=getD(outp,kOfxImageEffectPropFrameRate,0,getD(eph,kOfxImageEffectPropFrameRate,0,24));
 fps=acl::clean(fps,1,1000,24);
 const auto col=p.color;
 const bool straight=dst.straight;
 const auto apply=[&](int x,int y,float a){
  auto to=dst.at(x,y);
  const float energy=float(p.strength)*a;
  const auto v=acl::over({col.r*energy,col.g*energy,col.b*energy,a},read(to),straight);
  write(to,v);
 };
 if(!acl::draw(c,w,p,t/fps,apply,[&]{return fx->abort(e)!=0;}))return fx->abort(e)?kOfxStatOK:kOfxStatFailed;
 return kOfxStatOK;
}
OfxStatus entry(const char*a,const void*hv,OfxPropertySetHandle in,OfxPropertySetHandle out){
 auto e=(OfxImageEffectHandle)hv;
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();
  if(!std::strcmp(a,kOfxActionUnload)||!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxActionDescribe))return describe(e);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return describeContext(e);
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){
    // Request PMA unconditionally: Streaks Only can be animated independently.
    setS(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);
    setI(out,kOfxImageEffectFrameVarying,0,1);
    return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){
    const auto t=getD(in,kOfxPropTime,0,std::numeric_limits<double>::quiet_NaN());if(!std::isfinite(t))return kOfxStatFailed;
    const auto p=controls(e,t);if(acl::empty(p)&&!p.only)return kOfxStatReplyDefault;
    const auto h=ep(e);
    const auto x=getD(h,kOfxImageEffectPropProjectOffset,0,0), y=getD(h,kOfxImageEffectPropProjectOffset,1,0);
    const auto w=getD(h,kOfxImageEffectPropProjectSize,0,0), z=getD(h,kOfxImageEffectPropProjectSize,1,0);
    if(!acl::valid({x,y,w,z,1.,1.,1.}))return kOfxStatReplyDefault;
    double r[4]={x,y,x+w,y+z};
    if(!p.only){
      OfxRectD src{};check(fx->clipGetRegionOfDefinition(clip(e,"Source"),t,&src));
      r[0]=std::min(r[0],src.x1);r[1]=std::min(r[1],src.y1);r[2]=std::max(r[2],src.x2);r[3]=std::max(r[3],src.y2);
    }
    check(prop->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,r));return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionRender)||!std::strcmp(a,kOfxImageEffectActionIsIdentity)){
   const auto t=getD(in,kOfxPropTime,0,std::numeric_limits<double>::quiet_NaN());if(!std::isfinite(t))return kOfxStatFailed;
   auto p=controls(e,t);
   if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,in,t,p);
   if(!p.only&&acl::empty(p)){
    setS(out,kOfxPropName,0,"Source");setD(out,kOfxPropTime,0,t);return kOfxStatOK;
   }
  }
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxPlugin plugin={kOfxImageEffectPluginApi,1,"com.46slv.ac.lightstreaks",0,2,setHost,entry};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin* OfxGetPlugin(int i){return i==0?&plugin:nullptr;}


