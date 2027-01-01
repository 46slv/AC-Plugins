// AC MLAA Preserve standalone OFX trial. Existing Fusion Fuse is not changed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxsImageEffect.h"
#include "ofxsParam.h"
#include "mlaa_preserve.h"
namespace{
constexpr const char* ID="com.46slv.ac.mlaapreserve.trial";
constexpr const char* Source=kOfxImageEffectSimpleSourceClipName;
constexpr const char* Output=kOfxImageEffectOutputClipName;
CPWindow rect(OfxRectI a){return {a.x1,a.y1,a.x2,a.y2};}
bool floatRGBA(OFX::Image* a){return a&&a->getPixelComponentCount()==4&&a->getPixelDepth()==OFX::eBitDepthFloat;}
CPView view(OFX::Image* a){auto b=a->getBounds();return {reinterpret_cast<uintptr_t>(a->getPixelData()),a->getRowBytes(),b.x1,b.y1,b.x2,b.y2,int(a->getPreMultiplication()!=OFX::eImageUnPreMultiplied),1};}
class Effect final:public OFX::ImageEffect{
public:
 explicit Effect(OfxImageEffectHandle h):OFX::ImageEffect(h){}
 bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments& a,OfxRectD& rod)override{rod=fetchClip(Source)->getRegionOfDefinition(a.time);return true;}
 void getRegionsOfInterest(const OFX::RegionsOfInterestArguments&a,OFX::RegionOfInterestSetter&r)override{auto*c=fetchClip(Source);r.setRegionOfInterest(*c,c->getRegionOfDefinition(a.time));}
 void getClipPreferences(OFX::ClipPreferencesSetter&p)override{p.setOutputPremultiplication(fetchClip(Source)->getPreMultiplication());}
 void render(const OFX::RenderArguments&a)override{
  if(a.isEnabledMetalRender||a.isEnabledOpenCLRender)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  std::unique_ptr<OFX::Image> src(fetchClip(Source)->fetchImage(a.time)),dst(fetchClip(Output)->fetchImage(a.time));
  if(!floatRGBA(src.get())||!floatRGBA(dst.get()))OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  double par=src->getPixelAspectRatio(),dp=dst->getPixelAspectRatio();
  if(!std::isfinite(par)||par<=0||!std::isfinite(dp)||std::abs(par-dp)>1e-6||!std::isfinite(a.renderScale.x)||!std::isfinite(a.renderScale.y)||a.renderScale.x<=0||a.renderScale.y<=0)OFX::throwSuiteStatusException(kOfxStatErrValue);
  auto ss=src->getRenderScale(),ds=dst->getRenderScale();
  if(!std::isfinite(ss.x)||!std::isfinite(ss.y)||!std::isfinite(ds.x)||!std::isfinite(ds.y)||ss.x<=0||ss.y<=0||ds.x<=0||ds.y<=0||std::abs(ss.x-ds.x)>1e-6||std::abs(ss.y-ds.y)>1e-6||std::abs(ss.x-a.renderScale.x)>1e-6||std::abs(ss.y-a.renderScale.y)>1e-6)OFX::throwSuiteStatusException(kOfxStatErrValue);
  CPView s=view(src.get()),v=view(dst.get());CPWindow win=rect(a.renderWindow),rod=rect(src->getRegionOfDefinition());
  if(!celpalette::validView(s,true)||!celpalette::validView(v,true)||!celpalette::contains(s,rod)||rod.x1>=rod.x2||rod.y1>=rod.y2)OFX::throwSuiteStatusException(kOfxStatFailed);
  // Clamp the morphology to source image RoD, never to the renderWindow.
  s.p+=int64_t(rod.y1-s.y1)*s.stride+int64_t(rod.x1-s.x1)*16;
  s.x1=rod.x1;s.y1=rod.y1;s.x2=rod.x2;s.y2=rod.y2;
  if(!celpalette::contains(s,win)||!celpalette::contains(v,win))OFX::throwSuiteStatusException(kOfxStatFailed);
  bool show=false,protect=true;fetchBooleanParam("ShowEdgesOnly")->getValueAtTime(a.time,show);fetchBooleanParam("ProtectFineDetails")->getValueAtTime(a.time,protect);
  MPParams p{int(show),int(protect)};
  // Exactly as the fixed Fuse: neighbor counts are sampled image pixels,
  // not invented canonical/pixel aspect rescaling.
  bool ok=a.isEnabledCudaRender?mlpreserve::gpu(s,v,win,p,a.pCudaStream):mlpreserve::cpu(s,v,win,p);
  if(!ok)OFX::throwSuiteStatusException(kOfxStatFailed);
 }
};
class Factory final:public OFX::PluginFactoryHelper<Factory>{
public:Factory():OFX::PluginFactoryHelper<Factory>(ID,0,1){}
 void describe(OFX::ImageEffectDescriptor&d)override{
  d.setLabel("AC MLAA Preserve (Preview)");d.setPluginGrouping("AC - Cel Preparation");
  d.setPluginDescription("Existing MLAA morphology on internal opaque cel boundaries; source alpha fixed, transparent/HDR neighborhood preserved. Optional fine detail and diagnostic edges.");
  d.addSupportedContext(OFX::eContextFilter);d.addSupportedContext(OFX::eContextGeneral);
  d.addSupportedBitDepth(OFX::eBitDepthFloat);d.setSupportsTiles(false);d.setSupportsMultiResolution(true);d.setRenderThreadSafety(OFX::eRenderFullySafe);d.setSupportsMultipleClipDepths(false);d.setSupportsMultipleClipPARs(false);
  if(mlpreserve::gpu_available()){d.setSupportsCudaRender(true);d.setSupportsCudaStream(true);}
 }
 void describeInContext(OFX::ImageEffectDescriptor&d,OFX::ContextEnum)override{
  for(const char*n:{Source,Output}){auto*c=d.defineClip(n);c->addSupportedComponent(OFX::ePixelComponentRGBA);c->setOptional(false);c->setTemporalClipAccess(false);}
  auto*p=d.defineBooleanParam("ProtectFineDetails");p->setLabel("Protect Fine Details");p->setDefault(true);
  auto*q=d.defineBooleanParam("ShowEdgesOnly");q->setLabel("Show Edges Only");q->setDefault(false);
 }
 OFX::ImageEffect* createInstance(OfxImageEffectHandle h,OFX::ContextEnum)override{return new Effect(h);}
};
}
namespace OFX{namespace Plugin{void getPluginIDs(OFX::PluginFactoryArray&ids){static Factory f;ids.push_back(&f);}}}
