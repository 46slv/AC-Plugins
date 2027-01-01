// AC Cel Component Delta independent OFX. Source alpha always authoritative.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <memory>
#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxsImageEffect.h"
#include "ofxsParam.h"
#include "cel_component_delta.h"
namespace {
using namespace celpalette;
constexpr const char* Source=kOfxImageEffectSimpleSourceClipName;
constexpr const char* Output=kOfxImageEffectOutputClipName;
constexpr const char* Branches[]={"BeforeA","AfterA","BeforeB","AfterB"};
bool floatRGBA(OFX::Image* i){return i&&i->getPixelComponentCount()==4&&i->getPixelDepth()==OFX::eBitDepthFloat;}
CPView view(OFX::Image* i){
 if(!i)return {};auto b=i->getBounds();return {reinterpret_cast<uintptr_t>(i->getPixelData()),i->getRowBytes(),b.x1,b.y1,b.x2,b.y2,int(i->getPreMultiplication()!=OFX::eImageUnPreMultiplied),1};
}
class Effect:public OFX::ImageEffect{
 public:explicit Effect(OfxImageEffectHandle h):OFX::ImageEffect(h){}
 bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& a,OfxRectD& rod)override{rod=fetchClip(Source)->getRegionOfDefinition(a.time);return true;}
 void getClipPreferences(OFX::ClipPreferencesSetter& p)override{p.setOutputPremultiplication(fetchClip(Source)->getPreMultiplication());}
 void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& a,OFX::RegionOfInterestSetter& r)override{
  r.setRegionOfInterest(*fetchClip(Source),a.regionOfInterest);
  for(const char* n:Branches){auto* c=fetchClip(n);if(c&&c->isConnected())r.setRegionOfInterest(*c,a.regionOfInterest);}
 }
 void render(const OFX::RenderArguments& a)override{
  if(a.isEnabledOpenCLRender||a.isEnabledMetalRender)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  std::unique_ptr<OFX::Image> s(fetchClip(Source)->fetchImage(a.time)),d(fetchClip(Output)->fetchImage(a.time));
  if(!floatRGBA(s.get())||!floatRGBA(d.get())||std::abs(s->getPixelAspectRatio()-d->getPixelAspectRatio())>1e-6)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  std::unique_ptr<OFX::Image> b[4];CPView v[4]{};
  for(int j=0;j<4;++j){auto* c=fetchClip(Branches[j]);if(c&&c->isConnected()){b[j].reset(c->fetchImage(a.time));if(!b[j])OFX::throwSuiteStatusException(kOfxStatFailed);if(!floatRGBA(b[j].get())||std::abs(s->getPixelAspectRatio()-b[j]->getPixelAspectRatio())>1e-6)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);v[j]=view(b[j].get());}}
  double amount;fetchDoubleParam("amount")->getValueAtTime(a.time,amount);CPDelta p{float(amount)};
  auto rw=a.renderWindow;CPWindow w{rw.x1,rw.y1,rw.x2,rw.y2};
  bool ok=a.isEnabledCudaRender?delta_gpu(view(s.get()),v[0],v[1],v[2],v[3],view(d.get()),w,p,a.pCudaStream):delta_cpu(view(s.get()),v[0],v[1],v[2],v[3],view(d.get()),w,p);
  if(!ok)OFX::throwSuiteStatusException(kOfxStatFailed);
 }
};
class Factory:public OFX::PluginFactoryHelper<Factory>{
 public:Factory():OFX::PluginFactoryHelper<Factory>("com.46slv.ac.celcomponentreplace.trial",0,1){}
 void describe(OFX::ImageEffectDescriptor& d)override{
  d.setLabel("AC Cel Component Replace (Preview)");d.setPluginGrouping("AC - Matte & Channels");
  d.setPluginDescription("Replace known color contributions from the same cel; Source alpha, other color contributions and ink are retained. Before/After inputs need matched, trusted component coverage. Ambiguous coverage is held unchanged. Flat RGBA color selection does not identify mixed ink.");
  d.addSupportedContext(OFX::eContextGeneral);d.addSupportedBitDepth(OFX::eBitDepthFloat);d.setSupportsTiles(true);d.setSupportsMultiResolution(true);d.setRenderThreadSafety(OFX::eRenderFullySafe);
  d.setSupportsMultipleClipDepths(false);d.setSupportsMultipleClipPARs(false);
  if(delta_gpu_available()){d.setSupportsCudaRender(true);d.setSupportsCudaStream(true);}
 }
 void describeInContext(OFX::ImageEffectDescriptor& d,OFX::ContextEnum)override{
  auto clip=[&](const char* n,bool optional,const char* label){auto* c=d.defineClip(n);c->setLabel(label);c->addSupportedComponent(OFX::ePixelComponentRGBA);c->setOptional(optional);c->setTemporalClipAccess(false);};
  clip(Source,false,"Original Cel");clip(Output,false,"Output");clip(Branches[0],true,"Group A - Before");clip(Branches[1],true,"Group A - After");clip(Branches[2],true,"Group B - Before");clip(Branches[3],true,"Group B - After");
  auto* p=d.defineDoubleParam("amount");p->setLabel("Replace Amount");p->setScriptName("amount");p->setDefault(1.0);p->setHint("Strength of the color contribution change. Original coverage is never changed. Before and After must be the same selected component.");p->setRange(0,1);p->setDisplayRange(0,1);
 }
 OFX::ImageEffect* createInstance(OfxImageEffectHandle h,OFX::ContextEnum)override{return new Effect(h);}
};
}
namespace OFX {namespace Plugin{void getPluginIDs(OFX::PluginFactoryArray& a){static Factory f;a.push_back(&f);}}}
