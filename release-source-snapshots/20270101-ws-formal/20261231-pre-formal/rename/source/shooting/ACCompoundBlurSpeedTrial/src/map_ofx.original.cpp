#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "ofxMultiThread.h"
#include "ofxGPURender.h"
#include "gpu_driver.h"
#include <atomic>
#include <cstdio>
#include "map_host.h"
#include <string>
#include <new>
#include <limits>
#include <memory>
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
OfxStatus describe(OfxImageEffectHandle e,bool blur){
 auto h=props(e);label(h,blur?"AC Compound Blur (Speed Trial)":"AC Displacement Map (Trial)");
 pr->propSetString(h,kOfxImageEffectPluginPropGrouping,0,"AC Shooting FX Trial");
 pr->propSetString(h,kOfxImageEffectPropSupportedContexts,0,kOfxImageEffectContextGeneral);

 pr->propSetString(h,kOfxImageEffectPropSupportedPixelDepths,0,kOfxBitDepthFloat);
 pr->propSetInt(h,kOfxImageEffectPropSupportsTiles,0,0); // full source request; renderWindow still honored
 pr->propSetInt(h,kOfxImageEffectPropSupportsMultiResolution,0,1);
 pr->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipDepths,0,0);
 pr->propSetInt(h,kOfxImageEffectPropSupportsMultipleClipPARs,0,1);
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
OfxStatus descContext(OfxImageEffectHandle e,bool blur,OfxPropertySetHandle in){
 if(str(in,kOfxImageEffectPropContext)!=kOfxImageEffectContextGeneral)return kOfxStatErrUnsupported;
 defclip(e,"Source");defclip(e,"Map");defclip(e,"Output");auto s=params(e);
 if(blur){
  C(s,"channelX","Map Channel",4,{"Red","Green","Blue","Alpha","Weighted RGB"},"Map 0 = original; 1 = max radius");
  D(s,"radius","Blur Radius (px)",24,0,256,"Maximum canonical blur radius");
  B(s,"invert","Invert Map",0,"Reverse radius map; outside map remains zero");
  B(s,"preserve","Preserve Source Alpha",0,"Reassociate blurred color using original alpha");
  C(s,"quality","Blur Profile",1,{"Box","Soft 3-box"},"Exact variable box / weighted multiscale box approximation");
  C(s,"sourceEdge","Source Edge",1,{"Transparent","Renormalize Crop"},"Outside source contributes zero or is excluded from normalizing area");
 }else{
  C(s,"channelX","Horizontal Map",0,{"Red","Green","Blue","Alpha","Weighted RGB","Neutral"},"Relative source sample X");
  C(s,"channelY","Vertical Map",1,{"Red","Green","Blue","Alpha","Weighted RGB","Neutral"},"Relative source sample Y");
  D(s,"amountX","X Amount (px)",32,-600,600,"Maximum canonical source sampling offset; negative reverses direction");
  D(s,"amountY","Y Amount (px)",32,-600,600,"Maximum canonical source sampling offset; negative reverses direction");
  C(s,"range","Map Convention",0,{"Centered 0.5","Signed +/- 1"},"Data 0.5 neutral or signed zero neutral");
  C(s,"sourceEdge","Source Edge",1,{"Transparent","Clamp","Mirror","Repeat"},"Source sampler outside RoD");
  C(s,"pinMode","Pin Edges",0,{"None","All","Left/Right","Top/Bottom"},"Fade displacement to zero at selected source edges");
  D(s,"pin","Pin Width (px)",0,0,1000,"Canonical fade distance");
 }
 C(s,"align","Map Alignment",0,{"Fit Map to Source","Canonical Position"},"Independent map RoD and PAR mapping");
 C(s,"mapEdge","Map Outside",0,{"Neutral","Clamp"},"Outside-map data is neutral or clamped");
 B(s,"useAlpha","Mask Map Strength by Alpha",0,"Multiply normalized map strength by map alpha");
 D(s,"mix","Mix",1,0,1,"0 bypasses without reading Map");return kOfxStatOK;
}
OfxParamHandle get(OfxParamSetHandle ps,const char*n){OfxParamHandle h=nullptr;return pa->paramGetHandle(ps,n,&h,nullptr)==kOfxStatOK?h:nullptr;}
double readD(OfxParamSetHandle ps,const char*n,double t,double def){auto h=get(ps,n);double a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
int readI(OfxParamSetHandle ps,const char*n,double t,int def){auto h=get(ps,n);int a=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a));return a;}
std::array<float,3> readRGB(OfxParamSetHandle ps,const char*n,double t,float def){auto h=get(ps,n);double a=def,b=def,c=def;if(h)ck(pa->paramGetValueAtTime(h,t,&a,&b,&c));return {float(a),float(b),float(c)};}
MapSettings getSettings(OfxImageEffectHandle e,double t,bool blur){
 auto ps=params(e);MapSettings s;s.mode=int(blur);
 auto d=[&](const char*n,double def){return readD(ps,n,t,def);};auto i=[&](const char*n,int def){return readI(ps,n,t,def);};
 s.mix=d("mix",1);s.chX=i("channelX",blur?4:0);s.align=i("align",0);s.mapEdge=i("mapEdge",0);s.useAlpha=i("useAlpha",0);s.sourceEdge=i("sourceEdge",1);
 if(blur){s.radius=d("radius",24);s.invert=i("invert",0);s.preserve=i("preserve",0);s.quality=i("quality",1);}
 else{s.chY=i("channelY",1);s.amountX=d("amountX",32);s.amountY=d("amountY",32);s.range=i("range",0);s.pinMode=i("pinMode",0);s.pin=d("pin",0);}
 return clean(s);
}
OfxRectD rod(OfxImageClipHandle s,double t){
 OfxRectD r{};if(!s)throw kOfxStatFailed;ck(ef->clipGetRegionOfDefinition(s,t,&r));if(!std::isfinite(r.x1)||!std::isfinite(r.y1)||!std::isfinite(r.x2)||!std::isfinite(r.y2)||r.x2<=r.x1||r.y2<=r.y1)throw kOfxStatErrImageFormat;return r;
}
bool connected(OfxImageClipHandle clip){if(!clip)return false;OfxPropertySetHandle h;ck(ef->clipGetPropertySet(clip,&h));int v=0;return pr->propGetInt(h,kOfxImageClipPropConnected,0,&v)==kOfxStatOK&&v!=0;}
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
OfxStatus render(OfxImageEffectHandle e,bool blur,OfxPropertySetHandle in){
 double time=dbl(in,kOfxPropTime),sx=dbl(in,kOfxImageEffectPropRenderScale,0,1),sy=dbl(in,kOfxImageEffectPropRenderScale,1,1);
 if(!std::isfinite(sx)||!std::isfinite(sy)||sx<=0||sy<=0)return kOfxStatErrValue;
 int w[4];ck(pr->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,w));Rect win{w[0],w[1],w[2],w[3]};
 int cuda=0;pr->propGetInt(in,kOfxImageEffectPropCudaEnabled,0,&cuda);
 for(const char*key:{kOfxImageEffectPropOpenCLEnabled,kOfxImageEffectPropMetalEnabled,kOfxImageEffectPropOpenGLEnabled}){int other=0;pr->propGetInt(in,key,0,&other);if(other)return kOfxStatErrUnsupported;}
 if(ef->abort(e))return kOfxStatFailed;
 auto o=clip(e,"Output"),s=clip(e,"Source"),m=clip(e,"Map");if(!o||!s)return kOfxStatFailed;
 auto p=getSettings(e,time,blur);bool id=identityMap(mapSpec(p,win,false));
 if(!id&&!connected(m))return kOfxStatErrValue;
 Img dst(o,time,nullptr,sx,sy);win=intersect(win,intersect(dst.i.bounds,dst.i.rod));if(!valid(win))return kOfxStatOK;
 auto rr=rod(s,time);Img src(s,time,&rr,sx,sy);if(!src.i.containsRoD())return kOfxStatErrImageFormat;
 std::unique_ptr<Img> map;
 if(!id){auto mr=rod(m,time);map=std::make_unique<Img>(m,time,&mr,sx,sy);if(!map->i.containsRoD())return kOfxStatErrImageFormat;}
 // Data Map is read with its independent association and PAR. Source/output geometry contract verified separately.
 if(dst.i.association==Association::Opaque){
  bool inSource=sameGeom(imgSpec(src.i),imgSpec(dst.i))&&win.x1>=src.i.rod.x1&&win.y1>=src.i.rod.y1&&win.x2<=src.i.rod.x2&&win.y2<=src.i.rod.y2;
  bool safe=src.i.association==Association::Opaque&&inSource&&(id||p.sourceEdge!=0||(!blur?false:p.preserve!=0));
  if(!safe)return kOfxStatErrImageFormat;
 }
 if(cuda){
  gpuTouched=true;gpu::Stream stream{};void*handle=nullptr;
  if(pr->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&handle)==kOfxStatOK)stream={handle,true};
  auto din=gpu::fromMetadata(src.i),dout=gpu::fromMetadata(dst.i);gpu::DeviceImage dm{};
  if(map)dm=gpu::fromMetadata(map->i);
  auto r=gpu::bridge().render(&din,map?&dm:nullptr,dout,win,p,stream);
  if(!r.ok){static std::atomic<const char*>last{nullptr};if(last.exchange(r.stage)!=r.stage)std::fprintf(stderr,"AC External Map Trial: %s (%d)\n",r.stage,r.code);return kOfxStatFailed;}
  return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
 }
 // Source/map alias snapshots are independently preserved before any writes.
 Image sin=src.i,min{};std::vector<Pixel> snapSrc,snapMap;
 const size_t limit=512ull*1024*1024;
 auto rgbaBytes=[](const Image&i){return size_t(i.bounds.w())*i.bounds.h()*16;};
 size_t scratch=overlaps(src.i,dst.i)?rgbaBytes(src.i):0;
 auto reserve=[&](size_t n){if(scratch>limit||n>limit-scratch)throw std::bad_alloc();scratch+=n;};
 if(map){if(overlaps(map->i,dst.i))reserve(rgbaBytes(map->i));reserve(size_t(map->i.rod.w())*map->i.rod.h()*sizeof(MVal));}
 if(!id&&blur)reserve(satCount(imgSpec(src.i))*sizeof(DSum));
 if(scratch>limit)throw std::bad_alloc();
 auto snapshot=[&](Image&input,std::vector<Pixel>&buf){
  if(!overlaps(input,dst.i))return;
  buf.resize(size_t(input.bounds.w())*input.bounds.h());
  for(int y=input.bounds.y1;y<input.bounds.y2;y++)std::memcpy(buf.data()+size_t(y-input.bounds.y1)*input.bounds.w(),input.data+ptrdiff_t(y-input.bounds.y1)*input.rowBytes,size_t(input.bounds.w())*16);
  input.data=reinterpret_cast<char*>(buf.data());input.rowBytes=ptrdiff_t(input.bounds.w())*16;
 };
 snapshot(sin,snapSrc);if(map){min=map->i;snapshot(min,snapMap);}
 renderCPU(sin,map?&min:nullptr,dst.i,win,p,parallelFor(e));return ef->abort(e)?kOfxStatFailed:kOfxStatOK;
}
OfxStatus entry(bool blur,const char*a,const void*h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(!std::strcmp(a,kOfxActionLoad))return load();if(!std::strcmp(a,kOfxActionUnload)){if(loadCount>0&&--loadCount==0){clearCpuSatPool();if(gpuTouched)gpu::bridge().cleanupCurrent();}return kOfxStatOK;}
  auto e=(OfxImageEffectHandle)h;
  if(!std::strcmp(a,kOfxActionDescribe))return describe(e,blur);
  if(!std::strcmp(a,kOfxImageEffectActionDescribeInContext))return descContext(e,blur,in);
  if(!std::strcmp(a,kOfxActionCreateInstance)||!std::strcmp(a,kOfxActionDestroyInstance))return kOfxStatOK;
  if(!std::strcmp(a,kOfxImageEffectActionRender))return render(e,blur,in);
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionOfDefinition)){auto r=rod(clip(e,"Source"),dbl(in,kOfxPropTime));double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));return kOfxStatOK;}
  if(!std::strcmp(a,kOfxImageEffectActionGetRegionsOfInterest)){
   double t=dbl(in,kOfxPropTime);auto s=clip(e,"Source"),m=clip(e,"Map");auto r=rod(s,t);double v[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Source",4,v));
   auto p=getSettings(e,t,blur);if(!identityMap(mapSpec(p,{0,0,1,1},false))&&connected(m)){r=rod(m,t);double z[]={r.x1,r.y1,r.x2,r.y2};ck(pr->propSetDoubleN(out,"OfxImageClipPropRoI_Map",4,z));}return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionGetTimeDomain)){
   auto c=clip(e,"Source");OfxPropertySetHandle p;ck(ef->clipGetPropertySet(c,&p));double r[2];if(pr->propGetDoubleN(p,kOfxImageEffectPropFrameRange,2,r)==kOfxStatOK&&r[1]>=r[0]&&std::isfinite(r[0])&&std::isfinite(r[1])){ck(pr->propSetDoubleN(out,kOfxImageEffectPropFrameRange,2,r));return kOfxStatOK;}
  }
  if(!std::strcmp(a,kOfxImageEffectActionGetClipPreferences)){
   // Keep output associated for alpha-changing filters. No mixed depths, RGBA Float.
   pr->propSetString(out,kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);
   pr->propSetInt(out,kOfxImageEffectFrameVarying,0,1);pr->propSetInt(out,kOfxImageClipPropContinuousSamples,0,1);return kOfxStatOK;
  }
  if(!std::strcmp(a,kOfxImageEffectActionIsIdentity)&&clip(e,"Source")){
   double t=dbl(in,kOfxPropTime);auto s=getSettings(e,t,blur);auto c=clip(e,"Source");OfxPropertySetHandle p;ck(ef->clipGetPropertySet(c,&p));
   // Don't bypass straight/opaque to premul output association conversion.
   auto f=mapSpec(s,{0,0,1,1},false);if(identityMap(f)&&str(p,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied){ck(pr->propSetString(out,kOfxPropName,0,"Source"));ck(pr->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;}
  }
  return kOfxStatReplyDefault;
 }catch(OfxStatus s){return s;}catch(const std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxStatus displacementEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(false,a,h,i,o);}
OfxStatus blurEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entry(true,a,h,i,o);}
OfxPlugin effects[]={

 {kOfxImageEffectPluginApi,1,"com.46slv.animefx.compoundblur.speedtrial",0,2,setHost,blurEntry}};
}
OfxExport int OfxGetNumberOfPlugins(void){return 1;}
OfxExport OfxPlugin* OfxGetPlugin(int i){return i>=0&&i<1?&effects[i]:nullptr;}

