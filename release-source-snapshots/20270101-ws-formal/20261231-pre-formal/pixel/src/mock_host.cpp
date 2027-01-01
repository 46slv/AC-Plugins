#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxProperty.h"
#include "ofxParam.h"
#include "pixel_sort_core.h"
#include <map>
#include <string>
#include <vector>
#include <variant>
#include <array>
#include <stdexcept>
#include <iostream>
#include <cstring>
#include <cstdarg>
#include <dlfcn.h>
#include <cmath>
#include <random>
#include <algorithm>
#include <limits>
using Value=std::variant<int,double,std::string,void*>;
struct Props{std::map<std::string,std::vector<Value>> v;};
struct Param{std::string type;Props p;};
struct Clip{Props p,img;std::vector<char> raw;OfxRectD rod{};bool available=true;int stride=0,channels=4;int fetched=0;};
struct FX{Props p;std::map<std::string,Param> params;std::map<std::string,Clip> clips;};
int checks=0,fetches=0,releases=0;
void check(bool x,const char*m){if(!x)throw std::runtime_error(m);++checks;}
template<class H,class T> T* obj(H h){return reinterpret_cast<T*>(h);}
OfxPropertySetHandle ph(Props& p){return reinterpret_cast<OfxPropertySetHandle>(&p);}
OfxImageEffectHandle fh(FX&f){return reinterpret_cast<OfxImageEffectHandle>(&f);}
template<class T> OfxStatus set(OfxPropertySetHandle h,const char*k,int i,T x){
 if(i<0||!h)return kOfxStatErrBadIndex;
 auto&v=obj<OfxPropertySetHandle,Props>(h)->v[k];if(size_t(i)>=v.size())v.resize(size_t(i)+1);v[i]=Value(x);return kOfxStatOK;
}
template<class T> OfxStatus get(OfxPropertySetHandle h,const char*k,int i,T*x){
 if(!h)return kOfxStatErrBadHandle;auto&m=obj<OfxPropertySetHandle,Props>(h)->v;
 auto it=m.find(k);if(it==m.end()||i<0||size_t(i)>=it->second.size())return kOfxStatErrUnknown;
 if(auto*p=std::get_if<T>(&it->second[i])){*x=*p;return kOfxStatOK;}return kOfxStatErrValue;
}
OfxStatus sP(OfxPropertySetHandle h,const char*k,int i,void*v){return set(h,k,i,v);}
OfxStatus sS(OfxPropertySetHandle h,const char*k,int i,const char*v){return set(h,k,i,std::string(v));}
OfxStatus sD(OfxPropertySetHandle h,const char*k,int i,double v){return set(h,k,i,v);}
OfxStatus sI(OfxPropertySetHandle h,const char*k,int i,int v){return set(h,k,i,v);}
OfxStatus gP(OfxPropertySetHandle h,const char*k,int i,void**v){return get(h,k,i,v);}
OfxStatus gD(OfxPropertySetHandle h,const char*k,int i,double*v){return get(h,k,i,v);}
OfxStatus gI(OfxPropertySetHandle h,const char*k,int i,int*v){return get(h,k,i,v);}
OfxStatus gS(OfxPropertySetHandle h,const char*k,int i,char**v){
 auto& m=obj<OfxPropertySetHandle,Props>(h)->v;auto it=m.find(k);
 if(it==m.end()||i<0||size_t(i)>=it->second.size())return kOfxStatErrUnknown;
 if(auto*p=std::get_if<std::string>(&it->second[i])){*v=p->data();return kOfxStatOK;}return kOfxStatErrValue;
}
OfxStatus sPN(OfxPropertySetHandle h,const char*k,int n,void*const*v){for(int i=0;i<n;i++)sP(h,k,i,v[i]);return kOfxStatOK;}
OfxStatus sSN(OfxPropertySetHandle h,const char*k,int n,const char*const*v){for(int i=0;i<n;i++)sS(h,k,i,v[i]);return kOfxStatOK;}
OfxStatus sDN(OfxPropertySetHandle h,const char*k,int n,const double*v){for(int i=0;i<n;i++)sD(h,k,i,v[i]);return kOfxStatOK;}
OfxStatus sIN(OfxPropertySetHandle h,const char*k,int n,const int*v){for(int i=0;i<n;i++)sI(h,k,i,v[i]);return kOfxStatOK;}
OfxStatus gPN(OfxPropertySetHandle h,const char*k,int n,void**v){for(int i=0;i<n;i++){auto rc=gP(h,k,i,v+i);if(rc)return rc;}return kOfxStatOK;}
OfxStatus gSN(OfxPropertySetHandle h,const char*k,int n,char**v){for(int i=0;i<n;i++){auto rc=gS(h,k,i,v+i);if(rc)return rc;}return kOfxStatOK;}
OfxStatus gDN(OfxPropertySetHandle h,const char*k,int n,double*v){for(int i=0;i<n;i++){auto rc=gD(h,k,i,v+i);if(rc)return rc;}return kOfxStatOK;}
OfxStatus gIN(OfxPropertySetHandle h,const char*k,int n,int*v){for(int i=0;i<n;i++){auto rc=gI(h,k,i,v+i);if(rc)return rc;}return kOfxStatOK;}
OfxStatus reset(OfxPropertySetHandle h,const char*k){obj<OfxPropertySetHandle,Props>(h)->v.erase(k);return kOfxStatOK;}
OfxStatus dim(OfxPropertySetHandle h,const char*k,int*d){*d=int(obj<OfxPropertySetHandle,Props>(h)->v[k].size());return kOfxStatOK;}
OfxPropertySuiteV1 ps={sP,sS,sD,sI,sPN,sSN,sDN,sIN,gP,gS,gD,gI,gPN,gSN,gDN,gIN,reset,dim};
OfxStatus getProperties(OfxImageEffectHandle h,OfxPropertySetHandle*p){*p=ph(obj<OfxImageEffectHandle,FX>(h)->p);return kOfxStatOK;}
OfxStatus getParams(OfxImageEffectHandle h,OfxParamSetHandle*p){*p=reinterpret_cast<OfxParamSetHandle>(&obj<OfxImageEffectHandle,FX>(h)->params);return kOfxStatOK;}
OfxStatus defineClip(OfxImageEffectHandle h,const char*n,OfxPropertySetHandle*p){
 auto&c=obj<OfxImageEffectHandle,FX>(h)->clips[n];*p=ph(c.p);sI(*p,kOfxImageClipPropConnected,0,strcmp(n,"Mask")!=0);return kOfxStatOK;
}
OfxStatus getClip(OfxImageEffectHandle h,const char*n,OfxImageClipHandle*c,OfxPropertySetHandle*p){
 auto&m=obj<OfxImageEffectHandle,FX>(h)->clips;auto it=m.find(n);if(it==m.end())return kOfxStatErrUnknown;
 *c=reinterpret_cast<OfxImageClipHandle>(&it->second);if(p)*p=ph(it->second.p);return kOfxStatOK;
}
OfxStatus clipProps(OfxImageClipHandle h,OfxPropertySetHandle*p){*p=ph(obj<OfxImageClipHandle,Clip>(h)->p);return kOfxStatOK;}
OfxStatus getImage(OfxImageClipHandle h,OfxTime,const OfxRectD*,OfxPropertySetHandle*p){
 auto*c=obj<OfxImageClipHandle,Clip>(h);if(!c->available)return kOfxStatFailed;
 ++fetches;++c->fetched;*p=ph(c->img);return kOfxStatOK;
}
OfxStatus release(OfxPropertySetHandle){++releases;return kOfxStatOK;}
OfxStatus clipRod(OfxImageClipHandle h,OfxTime,OfxRectD*r){*r=obj<OfxImageClipHandle,Clip>(h)->rod;return kOfxStatOK;}
int abortRender(OfxImageEffectHandle){return 0;}
OfxStatus defineParam(OfxParamSetHandle h,const char*t,const char*n,OfxPropertySetHandle*p){
 auto*m=obj<OfxParamSetHandle,std::map<std::string,Param>>(h);auto&v=(*m)[n];v.type=t;*p=ph(v.p);return kOfxStatOK;
}
OfxStatus getParam(OfxParamSetHandle h,const char*n,OfxParamHandle*p,OfxPropertySetHandle*v){
 auto*m=obj<OfxParamSetHandle,std::map<std::string,Param>>(h);auto it=m->find(n);if(it==m->end())return kOfxStatErrUnknown;
 *p=reinterpret_cast<OfxParamHandle>(&it->second);if(v)*v=ph(it->second.p);return kOfxStatOK;
}
OfxStatus paramAt(OfxParamHandle h,OfxTime t,...){
 auto*p=obj<OfxParamHandle,Param>(h);va_list ap;va_start(ap,t);
 const char*k=p->p.v.count("MockValue")?"MockValue":kOfxParamPropDefault;
 OfxStatus rc=0;
 if(p->type==kOfxParamTypeInteger||p->type==kOfxParamTypeChoice){int*out=va_arg(ap,int*);rc=gI(ph(p->p),k,0,out);}
 else {int n=p->type==kOfxParamTypeDouble2D?2:1;for(int i=0;i<n;i++){double*out=va_arg(ap,double*);auto q=gD(ph(p->p),k,i,out);if(q)rc=q;}}
 va_end(ap);return rc;
}
OfxImageEffectSuiteV1 is={};
OfxParameterSuiteV1 as={};
const void* fetchSuite(OfxPropertySetHandle,const char*n,int v){
 if(v!=1)return nullptr;if(!strcmp(n,kOfxPropertySuite))return &ps;if(!strcmp(n,kOfxImageEffectSuite))return &is;
 if(!strcmp(n,kOfxParameterSuite))return &as;return nullptr;
}
void setupSuites(){is.getPropertySet=getProperties;is.getParamSet=getParams;is.clipDefine=defineClip;is.clipGetHandle=getClip;is.clipGetPropertySet=clipProps;is.clipGetImage=getImage;is.clipReleaseImage=release;is.clipGetRegionOfDefinition=clipRod;is.abort=abortRender;
 as.paramDefine=defineParam;as.paramGetHandle=getParam;as.paramGetValueAtTime=paramAt;}
void setupImage(Clip&c,std::array<int,4>b,std::array<int,4>rod,int channels,bool pm,bool neg,double par=1.0){
 c.channels=channels;int w=b[2]-b[0],h=b[3]-b[1];int stride=w*channels*4+32; c.stride=neg?-stride:stride;
 c.raw.resize(size_t(stride)*h);memset(c.raw.data(),0xcd,c.raw.size());
 void*data=c.raw.data()+(neg?size_t(stride)*(h-1):0);
 sIN(ph(c.img),kOfxImagePropBounds,4,b.data());sIN(ph(c.img),kOfxImagePropRegionOfDefinition,4,rod.data());
 sI(ph(c.img),kOfxImagePropRowBytes,0,c.stride);sP(ph(c.img),kOfxImagePropData,0,data);
 sS(ph(c.img),kOfxImageEffectPropPixelDepth,0,kOfxBitDepthFloat);
 sS(ph(c.img),kOfxImageEffectPropComponents,0,channels==4?kOfxImageComponentRGBA:kOfxImageComponentAlpha);
 sS(ph(c.img),kOfxImageEffectPropPreMultiplication,0,pm?kOfxImagePreMultiplied:kOfxImageUnPreMultiplied);
 sD(ph(c.img),kOfxImagePropPixelAspectRatio,0,par);
 c.rod={double(rod[0]),double(rod[1]),double(rod[2]),double(rod[3])};
}
char* ptr(Clip&c,int x,int y){int b[4];gIN(ph(c.img),kOfxImagePropBounds,4,b);void* d=nullptr;gP(ph(c.img),kOfxImagePropData,0,&d);return (char*)d+ptrdiff_t(y-b[1])*c.stride+ptrdiff_t(x-b[0])*c.channels*4;}
void writeP(Clip&c,int x,int y,acps::Pixel v){memcpy(ptr(c,x,y),&v,16);}
acps::Pixel readP(Clip&c,int x,int y){acps::Pixel v;memcpy(&v,ptr(c,x,y),16);return v;}
bool eq(acps::Pixel a,acps::Pixel b){return !memcmp(&a,&b,16);}
void setParam(FX& f,const char*n,double p,int i=0){sD(ph(f.params.at(n).p),"MockValue",i,p);}
void choose(FX& f,const char*n,int p){sI(ph(f.params.at(n).p),"MockValue",0,p);}
void run(OfxPlugin* plug,FX& f,Props& in,Props& out,const char*action,OfxStatus expected=kOfxStatOK){check(plug->mainEntry(action,fh(f),ph(in),ph(out))==expected,action);}
int main(int argc,char**argv){
 try{
 if(argc<2)throw std::runtime_error("path to OFX needed");setupSuites();
 void* dll=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!dll)throw std::runtime_error(dlerror());
 auto count=(int(*)())dlsym(dll,"OfxGetNumberOfPlugins");auto get=(OfxPlugin*(*)(int))dlsym(dll,"OfxGetPlugin");
 check(count&&get&&count()==1,"one plugin export");auto* plug=get(0);check(plug&&std::string(plug->pluginIdentifier)=="com.46slv.ac.pixelsort.candidate","new ID");
 Props hostProp;OfxHost host{ph(hostProp),fetchSuite};plug->setHost(&host);check(plug->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");
 for(auto ctx:{kOfxImageEffectContextFilter,kOfxImageEffectContextGeneral}){
  FX f;Props in,out;run(plug,f,in,out,kOfxActionDescribe);
  char*label=nullptr;check(!gS(ph(f.p),kOfxPropLabel,0,&label)&&std::string(label)=="AC Pixel Sort (Candidate)","label");
  int t=1;check(!gI(ph(f.p),kOfxImageEffectPropSupportsTiles,0,&t)&&t==0,"no tiles");
  sS(ph(in),kOfxImageEffectPropContext,0,ctx);run(plug,f,in,out,kOfxImageEffectActionDescribeInContext);
  bool general=std::string(ctx)==kOfxImageEffectContextGeneral;
  check(f.clips.size()==size_t(general?3:2),"clip count");
  check(f.params.size()==8,"8 controls");
  check(f.clips.count("Source")&&f.clips.count("Output")&&(f.clips.count("Mask")==size_t(general)),"context clips");
  run(plug,f,in,out,kOfxActionCreateInstance);
  std::array<int,4> rb{-11,-4,26,19};int w=37,h=23;auto&src=f.clips["Source"];auto&dst=f.clips["Output"];
  setupImage(src,rb,rb,4,true,true,1.25);
  std::vector<acps::Pixel> px(w*h),ref(w*h);std::vector<float> mask(w*h,1.f);
  std::mt19937 rng(9);
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){float a=(x%13==0)?0.f:.25f+float((x+y)%4)*.25f;
   float v=float(rng()%201)/100.f-.2f;acps::Pixel q{v*a, (.6f-v*.2f)*a,(v*.5f)*a,a};
   if(a==0)q={5,-2,8,0};px[y*w+x]=q;writeP(src,x+rb[0],y+rb[1],q);}
  if(general){auto&m=f.clips["Mask"];sI(ph(m.p),kOfxImageClipPropConnected,0,1);setupImage(m,rb,rb,1,false,false,1.25);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){float z=x<5||x==13?0.f:(x%3?.5f:1.f);mask[y*w+x]=z;memcpy(ptr(m,x+rb[0],y+rb[1]),&z,4);}
  }
  acps::Params p;p.direction=37;p.low=-.1f;p.high=2;p.maxSegment=7;p.mix=.7f;p.centerX=.55f;p.sizeX=.8f;
  setParam(f,"direction",p.direction);setParam(f,"thresholdLow",p.low);setParam(f,"thresholdHigh",p.high);setParam(f,"mix",p.mix);choose(f,"maxSegment",p.maxSegment);
  setParam(f,"regionCenter",p.centerX,0);setParam(f,"regionCenter",p.centerY,1);setParam(f,"regionSize",p.sizeX,0);setParam(f,"regionSize",p.sizeY,1);
  sD(ph(in),kOfxPropTime,0,42.5);double scale[]={.5,.75};sDN(ph(in),kOfxImageEffectPropRenderScale,2,scale);
  acps::process(px.data(),ref.data(),general?mask.data():nullptr,acps::geometry(w,h,p,.5,.75,1.25),p,1);
  run(plug,f,in,out,kOfxImageEffectActionGetRegionsOfInterest);double roi[4];
  check(!gDN(ph(out),"OfxImageClipPropRoI_Source",4,roi)&&roi[0]==rb[0]&&roi[2]==rb[2],"request full source");
  run(plug,f,in,out,kOfxImageEffectActionGetRegionOfDefinition);
  check(!gDN(ph(out),kOfxImageEffectPropRegionOfDefinition,4,roi)&&roi[3]==rb[3],"source full RoD");
  // Render a subset from full Source with signed stride, and partial destination.
  std::array<int,4> win{-7,0,21,16};setupImage(dst,win,rb,4,true,false,1.25);sIN(ph(in),kOfxImageEffectPropRenderWindow,4,win.data());
  run(plug,f,in,out,kOfxImageEffectActionRender);
  for(int y=win[1];y<win[3];y++)for(int x=win[0];x<win[2];x++){auto q=readP(dst,x,y),expected=ref[size_t(y-rb[1])*w+(x-rb[0])];check(eq(q,expected),"partial dst/full source parity");}
  // Missing source extent must fail, not silently split the line.
  int small[]={rb[0]+1,rb[1],rb[2],rb[3]};sIN(ph(src.img),kOfxImagePropBounds,4,small);run(plug,f,in,out,kOfxImageEffectActionRender,kOfxStatErrFormat);
  sIN(ph(src.img),kOfxImagePropBounds,4,rb.data());
  // Host requests straight output; convert explicitly, not clamped.
  setupImage(dst,rb,rb,4,false,true,1.25);sIN(ph(in),kOfxImageEffectPropRenderWindow,4,rb.data());
  run(plug,f,in,out,kOfxImageEffectActionRender);
  for(int y=0;y<h;y++)for(int x=0;x<w;x++){auto q=ref[y*w+x];if(acps::validColor(q))q=acps::straight(q,1);else q.r=q.g=q.b=0;check(eq(q,readP(dst,x+rb[0],y+rb[1])),"straight output parity");}
  run(plug,f,in,out,kOfxImageEffectActionIsIdentity,kOfxStatReplyDefault);
  setParam(f,"mix",0);
  run(plug,f,in,out,kOfxImageEffectActionIsIdentity);
  char* identity=nullptr;check(!gS(ph(out),kOfxPropName,0,&identity)&&std::string(identity)=="Source","zero Mix host identity");
  run(plug,f,in,out,kOfxActionDestroyInstance);
 }
 check(fetches==releases,"release image balanced");check(plug->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"unload");
 std::cout<<"MOCK PASS "<<checks<<" checks; "<<fetches<<" acquisitions / "<<releases<<" releases. Filter and General, signed stride, partial window, negative origin, PAR, renderScale, mask, float output association.\n";dlclose(dll);return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
