// Independent AC shooting OFX bundle. No production identifiers are replaced.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>
#include <limits>
#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxsImageEffect.h"
#include "ofxsParam.h"
#include "cel_palette.h"
#include "cel_replace.h"
namespace {
using namespace celpalette;
constexpr const char* PaletteID="com.46slv.ac.celpalette.tonetrial";
constexpr const char* ReplaceID="com.46slv.ac.celrgbreplace.trial";
constexpr const char* InputA="SelectionA";
constexpr const char* InputB="SelectionB";
constexpr const char* ShadedA="ShadedA";
constexpr const char* ShadedB="ShadedB";
constexpr const char* Source=kOfxImageEffectSimpleSourceClipName;
constexpr const char* Output=kOfxImageEffectOutputClipName;
CPWindow rect(OfxRectI b){return {b.x1,b.y1,b.x2,b.y2};}
bool contains(CPWindow a,CPWindow b){return b.x1>=a.x1&&b.y1>=a.y1&&b.x2<=a.x2&&b.y2<=a.y2&&b.x1<=b.x2&&b.y1<=b.y2;}
bool prem(OFX::Image* im){return im->getPreMultiplication()!=OFX::eImageUnPreMultiplied;}
bool floatRGBA(OFX::Image* im){return im&&im->getPixelComponentCount()==4&&im->getPixelDepth()==OFX::eBitDepthFloat;}
CPView view(OFX::Image* im){
 if(!im)return {};auto b=im->getBounds();return {reinterpret_cast<uintptr_t>(im->getPixelData()),im->getRowBytes(),b.x1,b.y1,b.x2,b.y2,int(prem(im)),1};
}
bool sameGeometry(OFX::Image* a,OFX::Image* b){
 return !b||std::abs(a->getPixelAspectRatio()-b->getPixelAspectRatio())<1e-6;
}
std::unique_ptr<OFX::Image> optionalImage(OFX::ImageEffect& e,const char* name,double time){
 if(e.getContext()!=OFX::eContextGeneral)return {};
 auto* c=e.fetchClip(name);if(!c||!c->isConnected())return {};
 std::unique_ptr<OFX::Image> out(c->fetchImage(time));if(!out)OFX::throwSuiteStatusException(kOfxStatFailed);return out;
}
bool readMask(OFX::Image* m,CPWindow source,std::vector<float>&out){
 if(!m){out.clear();return true;}int nc=m->getPixelComponentCount();if((nc!=1&&nc!=4)||m->getPixelDepth()!=OFX::eBitDepthFloat)return false;
 auto b=m->getBounds();const char* data=static_cast<const char*>(m->getPixelData());int rb=m->getRowBytes();int w=source.x2-source.x1,h=source.y2-source.y1;
 if(!data||int64_t(b.x2)-b.x1<=0||int64_t(b.y2)-b.y1<=0||std::abs(int64_t(rb))<4LL*nc*(b.x2-b.x1))return false;
 out.assign(size_t(w)*h,0);
 const int x0=std::max(b.x1,source.x1),y0=std::max(b.y1,source.y1),x1=std::min(b.x2,source.x2),y1=std::min(b.y2,source.y2);
 for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x)std::memcpy(&out[size_t(y-source.y1)*w+x-source.x1],data+std::ptrdiff_t(y-b.y1)*rb+std::ptrdiff_t(x-b.x1)*nc*4+4*(nc-1),4);
 return true;
}
// Use the already mapped float alpha buffer when its exact source bounds,
// association and stride make it fully equivalent to the copied mask.
bool maskInput(OFX::Image* m,CPWindow sb,std::vector<float>& buf,const float*&ptr){
 ptr=nullptr;if(!m)return true;
 if(m->getPixelComponentCount()==1&&m->getPixelDepth()==OFX::eBitDepthFloat){
  auto b=m->getBounds();auto d=m->getPixelData();
  if(d&&reinterpret_cast<uintptr_t>(d)%alignof(float)==0&&b.x1==sb.x1&&b.y1==sb.y1&&b.x2==sb.x2&&b.y2==sb.y2&&int64_t(m->getRowBytes())==4LL*(sb.x2-sb.x1)){
   ptr=static_cast<const float*>(d);return true;
  }
 }
 if(!readMask(m,sb,buf))return false;ptr=buf.data();return true;
}
class CommonEffect:public OFX::ImageEffect{
 public:explicit CommonEffect(OfxImageEffectHandle h):OFX::ImageEffect(h){}
 bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& a,OfxRectD& rod)override{rod=fetchClip(Source)->getRegionOfDefinition(a.time);return true;}
 void getClipPreferences(OFX::ClipPreferencesSetter& p)override{p.setOutputPremultiplication(fetchClip(Source)->getPreMultiplication());}
};
class PaletteEffect:public CommonEffect{
 public: explicit PaletteEffect(OfxImageEffectHandle h):CommonEffect(h){}
 void render(const OFX::RenderArguments& args)override{
  // Native palette-field GPU solver is not shipped in this version. Do NOT advertise CUDA or read device pointers.
  if(args.isEnabledCudaRender||args.isEnabledMetalRender||args.isEnabledOpenCLRender)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  auto* sc=fetchClip(Source);auto* dc=fetchClip(Output);
  std::unique_ptr<OFX::Image> src(sc->fetchImage(args.time)),dst(dc->fetchImage(args.time));
  auto ma=optionalImage(*this,InputA,args.time);auto mb=optionalImage(*this,InputB,args.time);
  if(!floatRGBA(src.get())||!floatRGBA(dst.get())||!sameGeometry(src.get(),dst.get())||!sameGeometry(src.get(),ma.get())||!sameGeometry(src.get(),mb.get()))OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  CPView s=view(src.get()),v=view(dst.get());CPWindow win=rect(args.renderWindow),sb={s.x1,s.y1,s.x2,s.y2};
  if(!validView(s,true)||!validView(v,true)||!celpalette::contains(s,win)||!celpalette::contains(v,win)||!contains(sb,rect(src->getRegionOfDefinition())))OFX::throwSuiteStatusException(kOfxStatFailed);
  int w=s.x2-s.x1,h=s.y2-s.y1;
  thread_local std::vector<Pixel> raw;thread_local std::vector<float> a,b;thread_local Result result;
  // The solver's source is read-only until the independent result has completed.
  // Exact contiguous Float RGBA may be read directly; cropped/negative/padded
  // input takes the original row-copy path. Output alias still writes only
  // after the complete source result has been computed.
  static_assert(sizeof(Pixel)==16&&alignof(Pixel)==alignof(float),"Float RGBA view");
  const Pixel* pixels=nullptr;
  if(s.stride==int64_t(w)*sizeof(Pixel)&&s.p%alignof(Pixel)==0)pixels=reinterpret_cast<const Pixel*>(s.p);
  else{raw.resize(size_t(w)*h);for(int y=0;y<h;++y)std::memcpy(raw.data()+size_t(y)*w,reinterpret_cast<const void*>(s.p+(int64_t(y)*s.stride)),size_t(w)*16);pixels=raw.data();}
  const float* ma0=nullptr;const float* mb0=nullptr;
  if(!maskInput(ma.get(),sb,a,ma0)||!maskInput(mb.get(),sb,b,mb0))OFX::throwSuiteStatusException(kOfxStatFailed);
  Params p;auto d=[&](const char* n){double x;fetchDoubleParam(n)->getValueAtTime(args.time,x);return float(x);};
  int mode,count,maskMode;bool bb,dark;
  fetchChoiceParam("mode")->getValueAtTime(args.time,mode);p.mode=mode==0?ContinuousField:mode==1?ContactFast:mode==2?ClassicGaussian:LocalSmooth;
  fetchChoiceParam("countA")->getValueAtTime(args.time,count);p.first=count==0?0:count+1;
  fetchBooleanParam("enableB")->getValueAtTime(args.time,bb);p.second=bb?2:0;
  p.width=d("width");p.amount=d("amount");p.tolerance=d("tolerance");p.lineThreshold=d("lineThreshold");
  fetchBooleanParam("protectLines")->getValueAtTime(args.time,dark);p.protectLines=dark;p.narrowProtection=d("narrowProtection");p.toneBalance=d("toneBalance");
  fetchChoiceParam("maskMode")->getValueAtTime(args.time,maskMode);p.extractedLayerAlpha=maskMode==0;
  fetchIntParam("aaBridge")->getValueAtTime(args.time,p.aaBridge);
  p.scaleX=float(args.renderScale.x);p.scaleY=float(args.renderScale.y);p.par=float(src->getPixelAspectRatio());
  auto color=[&](const char* id){double r,g,b;fetchRGBParam(id)->getValueAtTime(args.time,r,g,b);return RGB{float(r),float(g),float(b)};};
  for(int j=0;j<p.first;++j){char id[16];std::snprintf(id,sizeof(id),"A%d",j+1);p.colors[j]=color(id);}
  for(int j=0;j<p.second;++j){char id[16];std::snprintf(id,sizeof(id),"B%d",j+1);p.colors[p.first+j]=color(id);}
  if(!p.first&&!p.second){result.width=w;result.height=h;result.pixels.assign(pixels,pixels+size_t(w)*h);}
  else if(!celpalette::render(pixels,w,h,s.premult,ma0,mb0,p,result))OFX::throwSuiteStatusException(kOfxStatFailed);
  for(int y=win.y1;y<win.y2;++y){
    auto* z=result.pixels.data()+size_t(y-s.y1)*w+win.x1-s.x1;
    if(s.premult==v.premult)std::memcpy(reinterpret_cast<void*>(v.p+int64_t(y-v.y1)*v.stride+int64_t(win.x1-v.x1)*16),z,size_t(win.x2-win.x1)*16);
    else for(int x=win.x1;x<win.x2;++x){const auto& c=z[x-win.x1];cp_write(v,x,y,cp_associate({c.r,c.g,c.b,c.a},s.premult,v.premult));}
  }
 }
 void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& a,OFX::RegionOfInterestSetter& r)override{
  auto* c=fetchClip(Source);r.setRegionOfInterest(*c,c->getRegionOfDefinition(a.time));
  if(getContext()==OFX::eContextGeneral)for(const char* n:{InputA,InputB}){auto* m=fetchClip(n);if(m&&m->isConnected())r.setRegionOfInterest(*m,m->getRegionOfDefinition(a.time));}
 }
};
void basic(OFX::ImageEffectDescriptor& d,bool palette){
 d.setLabel(palette?"AC Cel Palette Gradient Tone Trial":"AC Cel RGB Replace Trial");d.setPluginGrouping("AC Trials");
 d.setPluginDescription(palette?"Blend the selected colors of one cel, only within actual color planes. Keep original coverage, ink and unrelated colors. General context can use independent selection A/B alpha mattes. CPU sparse solver prototype.":"Replace only selected straight RGB from processed cel extracts. Original source alpha remains unchanged; no repeated Over. Two optional inputs in General context. Native CUDA on supported RTX 30/40.");
 d.addSupportedContext(OFX::eContextGeneral);if(palette)d.addSupportedContext(OFX::eContextFilter);
 d.addSupportedBitDepth(OFX::eBitDepthFloat);d.setSupportsTiles(!palette);d.setSupportsMultiResolution(true);d.setRenderThreadSafety(OFX::eRenderFullySafe);
 d.setSupportsMultipleClipDepths(false);d.setSupportsMultipleClipPARs(false);

}
void clip(OFX::ImageEffectDescriptor& d,const char* id,bool optional,bool mask=false){
 auto* p=d.defineClip(id);p->addSupportedComponent(OFX::ePixelComponentRGBA);if(mask)p->addSupportedComponent(OFX::ePixelComponentAlpha);
 p->setOptional(optional);p->setTemporalClipAccess(false);if(mask)p->setIsMask(true);
}
auto dbl(OFX::ImageEffectDescriptor& d,const char* id,const char* label,double v,double low,double high,double dispHigh){
 auto* p=d.defineDoubleParam(id);p->setLabel(label);p->setScriptName(id);p->setDefault(v);p->setRange(low,high);p->setDisplayRange(low,dispHigh);return p;
}
auto boolean(OFX::ImageEffectDescriptor& d,const char* id,const char* label,bool val){auto*p=d.defineBooleanParam(id);p->setLabel(label);p->setDefault(val);return p;}
auto rgb(OFX::ImageEffectDescriptor& d,const char* id,const char* label,int r,int g,int b){
 auto*p=d.defineRGBParam(id);p->setLabel(label);p->setScriptName(id);p->setDefault(r/255.,g/255.,b/255.);p->setRange(-8.,-8.,-8.,16.,16.,16.);return p;
}
class PaletteFactory:public OFX::PluginFactoryHelper<PaletteFactory>{
 public:PaletteFactory():OFX::PluginFactoryHelper<PaletteFactory>(PaletteID,0,1){}
 void describe(OFX::ImageEffectDescriptor&d)override{basic(d,true);}
 void describeInContext(OFX::ImageEffectDescriptor&d,OFX::ContextEnum c)override{
  clip(d,Source,false);clip(d,Output,false);
  if(c==OFX::eContextGeneral){clip(d,InputA,true,true);clip(d,InputB,true,true);}
  auto* mode=d.defineChoiceParam("mode");mode->setLabel("Shading Style");mode->appendOption("Continuous Color Planes");mode->appendOption("Soft Contact");mode->appendOption("Classic Gaussian (reference)");mode->appendOption("Soft Color Boundary");mode->setDefault(0);
  dbl(d,"width","Transition Width (px)",24,0,512,160);dbl(d,"amount","Amount",1,0,1,1);
  auto* ga=d.defineGroupParam("paletteA");ga->setLabel("Color Group A");auto* gb=d.defineGroupParam("paletteB");gb->setLabel("Color Group B");auto* detail=d.defineGroupParam("detail");detail->setLabel("Selection and Line Protection");detail->setOpen(false);
  auto* count=d.defineChoiceParam("countA");count->setLabel("Colors in Group A");count->appendOption("Off");for(const char* n:{"2","3","4","5","6"})count->appendOption(n);count->setDefault(1);count->setParent(*ga);
  boolean(d,"enableB","Enable 2-color Group B",false)->setParent(*gb);
  rgb(d,"A1","Color A1",232,219,200)->setParent(*ga);rgb(d,"A2","Color A2",172,170,163)->setParent(*ga);
  rgb(d,"A3","Color A3",85,85,69)->setParent(*ga);rgb(d,"A4","Color A4",213,190,165)->setParent(*ga);rgb(d,"A5","Color A5",210,176,139)->setParent(*ga);rgb(d,"A6","Color A6",245,235,220)->setParent(*ga);
  rgb(d,"B1","Color B1",137,108,100)->setParent(*gb);rgb(d,"B2","Color B2",87,74,70)->setParent(*gb);
  dbl(d,"tolerance","Color Match Tolerance",.015,.00001,.25,.08)->setParent(*detail);
  boolean(d,"protectLines","Protect Dark Ink",true)->setParent(*detail);dbl(d,"narrowProtection","Narrow Color Protection",.5,0,1,1)->setParent(*detail);dbl(d,"toneBalance","Balance Overall Tone",0,0,1,1)->setParent(*detail);
  dbl(d,"lineThreshold","Dark Ink Threshold",.08,0,1,.25)->setParent(*detail);
  auto* aa=d.defineIntParam("aaBridge");aa->setLabel("AA Contact Bridge (px)");aa->setDefault(2);aa->setRange(0,4);aa->setDisplayRange(0,4);aa->setParent(*detail);
  auto* mm=d.defineChoiceParam("maskMode");mm->setLabel("Selection Alpha");mm->appendOption("Extracted Cel Layer");mm->appendOption("Independent Matte");mm->setDefault(0);mm->setParent(*detail);
 }
 OFX::ImageEffect* createInstance(OfxImageEffectHandle h,OFX::ContextEnum)override{return new PaletteEffect(h);}
};

}
namespace OFX { namespace Plugin{
void getPluginIDs(OFX::PluginFactoryArray& ids){static PaletteFactory a;ids.push_back(&a);}
}}
