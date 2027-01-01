#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxParam.h"
#include "ofxProperty.h"
#include "pixel_sort_core.h"
#ifdef ACPS_WITH_CUDA
#include "ofxGPURender.h"
#include "cuda_bind.h"
#include <fstream>
#include <atomic>
#include <mutex>
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <array>
#include <string>
#include <cstdlib>
#include <utility>
#include <stdexcept>
#include <limits>
#include <new>
#include <memory>
#include <cstdio>
namespace {
#ifdef ACPS_WITH_CUDA
void receipt(const char* backend,double time,int w,int h,bool stream,const acps::GPUReport& rep){
 const char* path=std::getenv("ACPS_QA_RECEIPT");if(!path||!*path)return;
 static std::atomic<int> count{0}; if(count.fetch_add(1)>=24)return;
 static std::mutex mutex;std::lock_guard<std::mutex> lock(mutex);
 std::ofstream f(path,std::ios::app);
 f<<"backend="<<backend<<" time="<<time<<" width="<<w<<" height="<<h<<" hostStream="<<stream<<" directInput="<<rep.directInput<<" directOutput="<<rep.directOutput<<" asyncAlloc="<<rep.asyncAlloc<<" scratchBytes="<<rep.scratchBytes<<"\n";
}
#endif
OfxHost* H=nullptr; const OfxPropertySuiteV1* P=nullptr; const OfxImageEffectSuiteV1* I=nullptr; const OfxParameterSuiteV1* A=nullptr;
struct Err{OfxStatus status;};
void must(OfxStatus s){if(s!=kOfxStatOK)throw Err{s};}
bool same(const char*a,const char*b){return a&&b&&std::strcmp(a,b)==0;}
void host(OfxHost*h){H=h;}
void str(OfxPropertySetHandle s,const char*n,const char*v,int idx=0){
 auto rc=P->propSetString(s,n,idx,v);if(rc!=kOfxStatOK)std::fprintf(stderr,"ACPS required string %s: %d\n",n,rc);must(rc);
}
void optStr(OfxPropertySetHandle s,const char*n,const char*v,int idx=0){
 auto rc=P->propSetString(s,n,idx,v);
 if(rc!=kOfxStatOK&&rc!=kOfxStatErrUnknown&&rc!=kOfxStatErrUnsupported)must(rc);
}
void optInt(OfxPropertySetHandle s,const char*n,int v){
 auto rc=P->propSetInt(s,n,0,v);
 if(rc!=kOfxStatOK&&rc!=kOfxStatErrUnknown&&rc!=kOfxStatErrUnsupported)must(rc);
}
void integer(OfxPropertySetHandle s,const char*n,int v){auto rc=P->propSetInt(s,n,0,v);if(rc!=kOfxStatOK)std::fprintf(stderr,"ACPS required integer %s: %d\n",n,rc);must(rc);}
char* getStr(OfxPropertySetHandle s,const char*n){char*v=nullptr;must(P->propGetString(s,n,0,&v));return v;}
OfxPropertySetHandle props(OfxImageEffectHandle h){OfxPropertySetHandle x=nullptr;must(I->getPropertySet(h,&x));return x;}
OfxParamSetHandle params(OfxImageEffectHandle h){OfxParamSetHandle x=nullptr;must(I->getParamSet(h,&x));return x;}
OfxImageClipHandle clip(OfxImageEffectHandle h,const char*n,bool optional=false){
  OfxImageClipHandle c=nullptr; auto rc=I->clipGetHandle(h,n,&c,nullptr);
  if(rc!=kOfxStatOK){if(optional)return nullptr;must(rc);}return c;
}
bool connected(OfxImageClipHandle c){
 if(!c)return false;
 OfxPropertySetHandle s=nullptr;must(I->clipGetPropertySet(c,&s));
 int v=0;if(P->propGetInt(s,kOfxImageClipPropConnected,0,&v)!=kOfxStatOK)return false;return v!=0;
}
void describe(OfxImageEffectHandle h){
 auto p=props(h);
 str(p,kOfxPropLabel,"AC Pixel Sort (Candidate)");
 str(p,kOfxImageEffectPluginPropGrouping,"AC");
 optStr(p,kOfxPropPluginDescription,"Stable pixel sorting in local spans along a direction. Alpha stays fixed.");
 str(p,kOfxImageEffectPropSupportedContexts,kOfxImageEffectContextFilter,0);
 str(p,kOfxImageEffectPropSupportedContexts,kOfxImageEffectContextGeneral,1);
 str(p,kOfxImageEffectPropSupportedPixelDepths,kOfxBitDepthFloat);
 integer(p,kOfxImageEffectPropSupportsTiles,0);
 optInt(p,kOfxImageEffectPropSupportsMultiResolution,1);
 optInt(p,kOfxImageEffectPropSupportsMultipleClipDepths,0);
 optInt(p,kOfxImageEffectPropSupportsMultipleClipPARs,0);
 optInt(p,kOfxImageEffectPropTemporalClipAccess,0);
 str(p,kOfxImageEffectPluginRenderThreadSafety,kOfxImageEffectRenderFullySafe);
 optInt(p,kOfxImageEffectPluginPropHostFrameThreading,0);
#ifdef ACPS_WITH_CUDA
 if(acps::cuda_available()){
   optStr(p,kOfxImageEffectPropCPURenderSupported,"true");
   optStr(p,kOfxImageEffectPropCudaRenderSupported,"true");
   optStr(p,kOfxImageEffectPropCudaStreamSupported,"true");
 }
#endif
}
void defineClip(OfxImageEffectHandle h,const char*n,bool optional,bool mask=false){
 OfxPropertySetHandle p=nullptr;must(I->clipDefine(h,n,&p));
 str(p,kOfxImageEffectPropSupportedComponents,kOfxImageComponentRGBA,0);
 if(mask)str(p,kOfxImageEffectPropSupportedComponents,kOfxImageComponentAlpha,1);
 integer(p,kOfxImageClipPropOptional,optional);
 integer(p,kOfxImageEffectPropSupportsTiles,0);
 optInt(p,kOfxImageEffectPropTemporalClipAccess,0);
 if(mask)optInt(p,kOfxImageClipPropIsMask,1);
}
OfxPropertySetHandle def(OfxParamSetHandle ps,const char*type,const char*name,const char*label){
 OfxPropertySetHandle p=nullptr;must(A->paramDefine(ps,type,name,&p));str(p,kOfxPropLabel,label);return p;
}
void dbl(OfxParamSetHandle ps,const char*name,const char*label,double v,double lo,double hi,double dlo,double dhi,const char*hint=nullptr){
 auto p=def(ps,kOfxParamTypeDouble,name,label);
 for(auto a:{std::pair<const char*,double>{kOfxParamPropDefault,v},{kOfxParamPropMin,lo},{kOfxParamPropMax,hi},{kOfxParamPropDisplayMin,dlo},{kOfxParamPropDisplayMax,dhi}})
  must(P->propSetDouble(p,a.first,0,a.second));
 if(hint)optStr(p,kOfxParamPropHint,hint);
}
void point(OfxParamSetHandle ps,const char*name,const char*label,double d){
 auto p=def(ps,kOfxParamTypeDouble2D,name,label);
 for(int i=0;i<2;++i){must(P->propSetDouble(p,kOfxParamPropDefault,i,d));
  must(P->propSetDouble(p,kOfxParamPropMin,i,0));must(P->propSetDouble(p,kOfxParamPropMax,i,1));
  must(P->propSetDouble(p,kOfxParamPropDisplayMin,i,0));must(P->propSetDouble(p,kOfxParamPropDisplayMax,i,1));}
 optStr(p,kOfxParamPropHint,"Normalized coordinates within the full Source image.");
}
void describeContext(OfxImageEffectHandle h,OfxPropertySetHandle in){
 defineClip(h,kOfxImageEffectSimpleSourceClipName,false);
 defineClip(h,kOfxImageEffectOutputClipName,false);
 if(same(getStr(in,kOfxImageEffectPropContext),kOfxImageEffectContextGeneral))defineClip(h,"Mask",true,true);
 auto ps=params(h);
 dbl(ps,"direction","Direction (degrees)",0,-360,360,-180,180,"0=right, 90=up; sorting is ascending along this direction.");
 auto mode=def(ps,kOfxParamTypeChoice,"selectBy","Sort / Select By");integer(mode,kOfxParamPropDefault,0);
 for(int i=0;i<4;i++)str(mode,kOfxParamPropChoiceOption, std::array<const char*,4>{"Luminance","Saturation","Brightness","Alpha"}[i],i);
 dbl(ps,"thresholdLow","Threshold Low",.25,-64,64,0,1);
 dbl(ps,"thresholdHigh","Threshold High",1,-64,64,0,2);
 auto len=def(ps,kOfxParamTypeInteger,"maxSegment","Max Segment (px)");
 for(auto a:{std::pair<const char*,int>{kOfxParamPropDefault,96},{kOfxParamPropMin,2},{kOfxParamPropMax,256},{kOfxParamPropDisplayMin,2},{kOfxParamPropDisplayMax,256}})integer(len,a.first,a.second);
 optStr(len,kOfxParamPropHint,"Maximum pixels per run along the dominant scan axis at full resolution.");
 dbl(ps,"mix","Mix",1,0,1,0,1);
 point(ps,"regionCenter","Region Center",.5);point(ps,"regionSize","Region Size",1);
}
OfxParamHandle getParam(OfxParamSetHandle ps,const char*n){OfxParamHandle p=nullptr;must(A->paramGetHandle(ps,n,&p,nullptr));return p;}
double getD(OfxParamSetHandle ps,const char*n,double t){double v=0;must(A->paramGetValueAtTime(getParam(ps,n),t,&v));return v;}
int getI(OfxParamSetHandle ps,const char*n,double t){int v=0;must(A->paramGetValueAtTime(getParam(ps,n),t,&v));return v;}
void getPoint(OfxParamSetHandle ps,const char*n,double t,float&x,float&y){double a,b;must(A->paramGetValueAtTime(getParam(ps,n),t,&a,&b));x=float(a);y=float(b);}
struct Rect{int x1,y1,x2,y2;int w()const{return x2-x1;}int h()const{return y2-y1;}bool contains(int x,int y)const{return x>=x1&&y>=y1&&x<x2&&y<y2;}};
Rect getRect(OfxPropertySetHandle s,const char*n){int v[4];must(P->propGetIntN(s,n,4,v));return {v[0],v[1],v[2],v[3]};}
bool covers(Rect a,Rect b){return a.x1<=b.x1&&a.y1<=b.y1&&a.x2>=b.x2&&a.y2>=b.y2;}
struct Image{
 OfxPropertySetHandle s=nullptr;Rect bounds{},rod{};char* data=nullptr;int stride=0,channels=4,premul=1;
 Image(OfxImageClipHandle c,double t,const OfxRectD*roi=nullptr){
   must(I->clipGetImage(c,t,roi,&s));
   try{bounds=getRect(s,kOfxImagePropBounds);rod=getRect(s,kOfxImagePropRegionOfDefinition);
    if(!same(getStr(s,kOfxImageEffectPropPixelDepth),kOfxBitDepthFloat))throw Err{kOfxStatErrFormat};
    char* comps=getStr(s,kOfxImageEffectPropComponents);channels=same(comps,kOfxImageComponentRGBA)?4:same(comps,kOfxImageComponentAlpha)?1:0;
    if(!channels)throw Err{kOfxStatErrFormat};
    char* p=nullptr; if(P->propGetString(s,kOfxImageEffectPropPreMultiplication,0,&p)==kOfxStatOK)
      premul=!same(p,kOfxImageUnPreMultiplied);else if(channels==4)throw Err{kOfxStatErrFormat};
    void*q=nullptr;must(P->propGetPointer(s,kOfxImagePropData,0,&q));data=(char*)q;
    must(P->propGetInt(s,kOfxImagePropRowBytes,0,&stride));
    // OFX bottom-left data pointer; signed stride is valid for CPU images.
    if(!data||bounds.w()<=0||bounds.h()<=0||std::llabs((long long)stride)<(long long)bounds.w()*channels*4)throw Err{kOfxStatErrFormat};
   }catch(...){I->clipReleaseImage(s);s=nullptr;throw;}
 }
 Image(const Image&)=delete;Image& operator=(const Image&)=delete;
 ~Image(){if(s)I->clipReleaseImage(s);}
 char* ptr(int x,int y)const{return data+(ptrdiff_t(y)-bounds.y1)*stride+(ptrdiff_t(x)-bounds.x1)*channels*sizeof(float);}
};
float maskValue(const Image&i,int x,int y){
 if(!i.bounds.contains(x,y)||!i.rod.contains(x,y))return 0;
 float v[4]={};std::memcpy(v,i.ptr(x,y),i.channels*sizeof(float));
 if(i.channels==1)return acps::fin(v[0])?acps::cl(v[0],0,1):0;
 if(!acps::fin(v[3])||v[3]<=0)return 0;
 float l=.2126f*v[0]+.7152f*v[1]+.0722f*v[2];
 // Luma of an RGBA matte multiplied by coverage. Premultiplied values already include coverage.
 if(!i.premul)l*=v[3];
 return acps::fin(l)?acps::cl(l,0,1):0;
}
void setRoi(OfxImageEffectHandle h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 double t=0;must(P->propGetDouble(in,kOfxPropTime,0,&t));
 for(auto n:{"Source","Mask"}){auto c=clip(h,n,true);if(!c||(!same(n,"Source")&&!connected(c)))continue;OfxRectD r{};
  must(I->clipGetRegionOfDefinition(c,t,&r));double v[]={r.x1,r.y1,r.x2,r.y2};
  std::string key="OfxImageClipPropRoI_";key+=n;
  must(P->propSetDoubleN(out,key.c_str(),4,v));
 }
}
void region(OfxImageEffectHandle h,OfxPropertySetHandle in,OfxPropertySetHandle out){
 double t=0;must(P->propGetDouble(in,kOfxPropTime,0,&t));OfxRectD r{};
 must(I->clipGetRegionOfDefinition(clip(h,"Source"),t,&r));double v[]={r.x1,r.y1,r.x2,r.y2};
 must(P->propSetDoubleN(out,kOfxImageEffectPropRegionOfDefinition,4,v));
}
void render(OfxImageEffectHandle h,OfxPropertySetHandle in){
 double t=0,scale[2]={1,1};must(P->propGetDouble(in,kOfxPropTime,0,&t));
 must(P->propGetDoubleN(in,kOfxImageEffectPropRenderScale,2,scale));
 Rect win=getRect(in,kOfxImageEffectPropRenderWindow);
 auto ps=params(h);acps::Params p;
 p.direction=float(getD(ps,"direction",t));p.low=float(getD(ps,"thresholdLow",t));p.high=float(getD(ps,"thresholdHigh",t));p.mode=getI(ps,"selectBy",t);
 p.maxSegment=getI(ps,"maxSegment",t);p.mix=float(getD(ps,"mix",t));
 getPoint(ps,"regionCenter",t,p.centerX,p.centerY);getPoint(ps,"regionSize",t,p.sizeX,p.sizeY);
 for(const char* key:{"OfxImageEffectPropOpenCLEnabled","OfxImageEffectPropMetalEnabled","OfxImageEffectPropOpenGLEnabled"}){
  int other=0;if(P->propGetInt(in,key,0,&other)==kOfxStatOK&&other)throw Err{kOfxStatErrUnsupported};
 }
 if(I->abort&&I->abort(h))throw Err{kOfxStatFailed};
 OfxRectD sr{};auto sc=clip(h,"Source");must(I->clipGetRegionOfDefinition(sc,t,&sr));
 Image src(sc,t,&sr),dst(clip(h,"Output"),t);
 if(src.channels!=4||dst.channels!=4||!covers(dst.bounds,win)||!covers(src.bounds,src.rod))throw Err{kOfxStatErrFormat};
 Rect full=src.rod;double par=1.0;
 if(P->propGetDouble(src.s,kOfxImagePropPixelAspectRatio,0,&par)!=kOfxStatOK)par=1.0;
 auto g=acps::geometry(full.w(),full.h(),p,float(scale[0]),float(scale[1]),float(par));
 int cudaEnabled=0;
 (void)P->propGetInt(in,"OfxImageEffectPropCudaEnabled",0,&cudaEnabled);
 if(cudaEnabled){
#ifdef ACPS_WITH_CUDA
   auto dev=[](const Image& i)->acps::DeviceImage{
    return {i.data,i.stride,i.bounds.x1,i.bounds.y1,i.bounds.x2,i.bounds.y2,i.rod.x1,i.rod.y1,i.rod.x2,i.rod.y2,i.channels,i.premul};
   };
   acps::DeviceOutput dstDev{dst.data,dst.stride,dst.bounds.x1,dst.bounds.y1,dst.bounds.x2,dst.bounds.y2,dst.premul};
   auto md=clip(h,"Mask",true);
   std::unique_ptr<Image> maskImage;acps::DeviceImage maskDev{};acps::DeviceImage* maskPtr=nullptr;
   if(connected(md)){maskImage=std::make_unique<Image>(md,t);maskDev=dev(*maskImage);maskPtr=&maskDev;}
   void* stream=nullptr;bool streamProvided=P->propGetPointer(in,kOfxImageEffectPropCudaStream,0,&stream)==kOfxStatOK;
   acps::GPUReport rep;std::string error;
   if(!acps::cuda_render(dev(src),dstDev,maskPtr,acps::Window{win.x1,win.y1,win.x2,win.y2},g,p,stream,streamProvided,false,rep,error)){
    std::fprintf(stderr,"AC Pixel Sort CUDA error: %s\n",error.c_str());throw Err{kOfxStatFailed};
   }
   receipt("CUDA",t,g.w,g.h,streamProvided,rep);
   return;
#else
   throw Err{kOfxStatErrMissingHostFeature};
#endif
 }
#ifdef ACPS_WITH_CUDA
 receipt("CPU",t,g.w,g.h,false,acps::GPUReport{});
#endif
 size_t n=size_t(g.w)*g.h;
 std::vector<acps::Pixel> input(n),output(n);
 for(int y=0;y<g.h;++y)std::memcpy(input.data()+size_t(y)*g.w,src.ptr(full.x1,full.y1+y),size_t(g.w)*sizeof(acps::Pixel));
 std::vector<float> mask;
 if(auto mc=clip(h,"Mask",true);connected(mc)){
   Image mk(mc,t);if(!covers(mk.bounds,mk.rod))throw Err{kOfxStatErrFormat};
   mask.resize(n);
   for(int y=0;y<g.h;++y)for(int x=0;x<g.w;++x)mask[size_t(y)*g.w+x]=maskValue(mk,full.x1+x,full.y1+y);
 }
 if(I->abort&&I->abort(h))throw Err{kOfxStatFailed};
 acps::process(input.data(),output.data(),mask.empty()?nullptr:mask.data(),g,p,src.premul);
 if(I->abort&&I->abort(h))throw Err{kOfxStatFailed};
 for(int y=win.y1;y<win.y2;++y)for(int x=win.x1;x<win.x2;++x){
   acps::Pixel c{};
   if(full.contains(x,y)){
    c=output[size_t(y-full.y1)*g.w+x-full.x1];
    if(src.premul!=dst.premul){
     if(!acps::validColor(c)){c.r=c.g=c.b=0;}
     else if(src.premul)c=acps::straight(c,1);
     else{c.r*=c.a;c.g*=c.a;c.b*=c.a;}
    }
   }
   std::memcpy(dst.ptr(x,y),&c,sizeof(c));
 }
}
OfxStatus entry(const char*action,const void* handle,OfxPropertySetHandle in,OfxPropertySetHandle out){
 try{
  if(same(action,kOfxActionLoad)){
    if(!H||!H->fetchSuite)return kOfxStatErrMissingHostFeature;
    P=(const OfxPropertySuiteV1*)H->fetchSuite(H->host,kOfxPropertySuite,1);
    I=(const OfxImageEffectSuiteV1*)H->fetchSuite(H->host,kOfxImageEffectSuite,1);
    A=(const OfxParameterSuiteV1*)H->fetchSuite(H->host,kOfxParameterSuite,1);
    return P&&I&&A?kOfxStatOK:kOfxStatErrMissingHostFeature;
  }
  if(same(action,kOfxActionUnload)){
#ifdef ACPS_WITH_CUDA
    acps::cuda_cleanup();
#endif
    return kOfxStatOK;
  }
  auto h=(OfxImageEffectHandle)handle;
  if(same(action,kOfxActionDescribe)){describe(h);return kOfxStatOK;}
  if(same(action,kOfxImageEffectActionDescribeInContext)){describeContext(h,in);return kOfxStatOK;}
  if(same(action,kOfxActionCreateInstance)||same(action,kOfxActionDestroyInstance))return kOfxStatOK;
  if(same(action,kOfxImageEffectActionGetRegionsOfInterest)){setRoi(h,in,out);return kOfxStatOK;}
  if(same(action,kOfxImageEffectActionGetRegionOfDefinition)){region(h,in,out);return kOfxStatOK;}
  if(same(action,kOfxImageEffectActionIsIdentity)){
    double t=0;must(P->propGetDouble(in,kOfxPropTime,0,&t));auto ps=params(h);
    float sx,sy;getPoint(ps,"regionSize",t,sx,sy);
    if(getD(ps,"mix",t)<=0||getD(ps,"thresholdLow",t)>getD(ps,"thresholdHigh",t)||sx<=0||sy<=0){
      str(out,kOfxPropName,"Source");must(P->propSetDouble(out,kOfxPropTime,0,t));return kOfxStatOK;
    }
    return kOfxStatReplyDefault;
  }
  if(same(action,kOfxImageEffectActionRender)){render(h,in);return kOfxStatOK;}
  // ClipPreferences default means the host chooses output alpha association based on source.
  // The actual association is queried for each fetch and converted only where necessary.
  return kOfxStatReplyDefault;
 }catch(Err e){return e.status;}catch(std::bad_alloc&){return kOfxStatErrMemory;}catch(...){return kOfxStatFailed;}
}
OfxPlugin plugin={kOfxImageEffectPluginApi,1,"com.46slv.ac.pixelsort.candidate",0,2,host,entry};
}
#ifdef _WIN32
#define OFX_EXPORT extern "C" __declspec(dllexport)
#else
#define OFX_EXPORT extern "C" __attribute__((visibility("default")))
#endif
OFX_EXPORT int OfxGetNumberOfPlugins(){return 1;}
OFX_EXPORT OfxPlugin* OfxGetPlugin(int n){return n==0?&plugin:nullptr;}
