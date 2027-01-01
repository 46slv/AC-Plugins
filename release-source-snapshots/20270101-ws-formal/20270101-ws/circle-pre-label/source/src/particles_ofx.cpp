// SPDX-License-Identifier: Apache-2.0
#include "particles.h"
#include <cmath>
#include <memory>
#include "ofxCore.h"
#include "ofxGPURender.h"
#include "ofxsImageEffect.h"
#include "ofxsParam.h"
namespace{
constexpr const char* ID="com.46slv.animefx.circleparticles.trial";
constexpr const char* Source=kOfxImageEffectSimpleSourceClipName;
constexpr const char* Output=kOfxImageEffectOutputClipName;
class Effect final:public OFX::ImageEffect {
 OfxRectD extent(double t){
  if(getContext()!=OFX::eContextGenerator){auto*src=fetchClip(Source);if(src&&src->isConnected()){auto a=src->getRegionOfDefinition(t);if(a.x2>a.x1&&a.y2>a.y1)return a;}}
  auto s=getProjectSize();auto o=getProjectOffset();return {o.x,o.y,o.x+s.x,o.y+s.y};
 }
public:
 explicit Effect(OfxImageEffectHandle h):OFX::ImageEffect(h){}
 bool getRegionOfDefinition(const OFX::RegionOfDefinitionArguments&a,OfxRectD& rod)override {rod=extent(a.time);return true;}
 void getRegionsOfInterest(const OFX::RegionsOfInterestArguments&a,OFX::RegionOfInterestSetter&r)override {
  if(getContext()!=OFX::eContextGenerator){auto*src=fetchClip(Source);if(src&&src->isConnected()){auto rod=extent(a.time);r.setRegionOfInterest(*src,{rod.x1,rod.y1,rod.x1,rod.y1});}}
 }
 void getClipPreferences(OFX::ClipPreferencesSetter&p)override{
  p.setClipComponents(*fetchClip(Output),OFX::ePixelComponentRGBA);p.setOutputPremultiplication(OFX::eImagePreMultiplied);p.setOutputFrameVarying(true);p.setOutputHasContinousSamples(true);
 }
 void render(const OFX::RenderArguments&a)override {
  if(a.isEnabledMetalRender||a.isEnabledOpenCLRender)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  std::unique_ptr<OFX::Image> dst(fetchClip(Output)->fetchImage(a.time));
  if(!dst||dst->getPixelDepth()!=OFX::eBitDepthFloat||dst->getPixelComponentCount()!=4)OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
  auto b=dst->getBounds();auto w=a.renderWindow;auto sc=dst->getRenderScale();auto rod=extent(a.time);
  if(!(std::abs(sc.x-a.renderScale.x)<1e-6&&std::abs(sc.y-a.renderScale.y)<1e-6))OFX::throwSuiteStatusException(kOfxStatErrValue);
  CPView v{reinterpret_cast<unsigned long long>(dst->getPixelData()),dst->getRowBytes(),b.x1,b.y1,b.x2,b.y2,int(dst->getPreMultiplication()!=OFX::eImageUnPreMultiplied),1};
  CPWindow win{w.x1,w.y1,w.x2,w.y2};
  circle::Params p{};
  fetchIntParam("particleCount")->getValueAtTime(a.time,p.count);
  fetchDoubleParam("speed")->getValueAtTime(a.time,p.speed);
  fetchDoubleParam("direction")->getValueAtTime(a.time,p.dir);
  fetchDoubleParam("directionRandom")->getValueAtTime(a.time,p.dirRandom);
  fetchDoubleParam("size")->getValueAtTime(a.time,p.size);
  fetchDoubleParam("sizeRandom")->getValueAtTime(a.time,p.sizeRandom);
  fetchDoubleParam("lifetime")->getValueAtTime(a.time,p.lifetime);
  fetchDoubleParam("fadeTime")->getValueAtTime(a.time,p.fade);
  fetchDoubleParam("invisibleGap")->getValueAtTime(a.time,p.gap);
  fetchDoubleParam("maxSpeed")->getValueAtTime(a.time,p.maxSpeed);
  fetchBooleanParam("sizeChange")->getValueAtTime(a.time,p.sizeChange);
  circle::Geometry g{rod.x1,rod.y1,rod.x2,rod.y2,a.renderScale.x,a.renderScale.y,dst->getPixelAspectRatio(),getFrameRate()};
  std::vector<CPParticle> ps;CPMetric m{};
  if(!circle::makeParticles(g,p,a.time,ps,m)||!circle::validView(v)||!circle::contains(v,win))OFX::throwSuiteStatusException(kOfxStatErrValue);
  bool ok=a.isEnabledCudaRender?circle::gpu(v,win,ps,m,a.pCudaStream):circle::cpu(v,win,ps,m);
  if(!ok)OFX::throwSuiteStatusException(kOfxStatFailed);
 }
};
class Factory final:public OFX::PluginFactoryHelper<Factory>{
public:
 Factory():OFX::PluginFactoryHelper<Factory>(ID,0,3){}
 void describe(OFX::ImageEffectDescriptor&d)override{
  d.setLabel("AC Circle Particles (Preview)");d.setPluginGrouping("AC - Motion and FX");
  d.setPluginDescription("Transparent white antialiased 2D circles flowing smoothly in a fixed random field. Direction 0 right, 90 up. Speed and diameter in 1080-height reference pixels. Source only provides extent, never its colors.");
  d.addSupportedContext(OFX::eContextGenerator);d.addSupportedContext(OFX::eContextFilter);d.addSupportedContext(OFX::eContextGeneral);
  d.addSupportedBitDepth(OFX::eBitDepthFloat);d.setSupportsTiles(true);d.setSupportsMultiResolution(true);d.setRenderThreadSafety(OFX::eRenderFullySafe);
  d.setSupportsMultipleClipDepths(false);d.setSupportsMultipleClipPARs(false);
  if(circle::gpu_available()){d.setSupportsCudaRender(true);d.setSupportsCudaStream(true);}
 }
 void describeInContext(OFX::ImageEffectDescriptor&d,OFX::ContextEnum c)override{
  if(c!=OFX::eContextGenerator){auto*src=d.defineClip(Source);src->addSupportedComponent(OFX::ePixelComponentRGBA);src->setOptional(false);src->setTemporalClipAccess(false);}
  auto*out=d.defineClip(Output);out->addSupportedComponent(OFX::ePixelComponentRGBA);out->setOptional(false);out->setTemporalClipAccess(false);
  auto* n=d.defineIntParam("particleCount");n->setLabel("Count");n->setDefault(96);n->setRange(0,1024);n->setDisplayRange(0,360);n->setHint("Number of particles in the extended frame; some are naturally outside it.");
  auto number=[&](const char*id,const char*label,double v,double lo,double hi,double displayLo,double displayHi,double step,const char*hint){
   auto*p=d.defineDoubleParam(id);p->setLabel(label);p->setDefault(v);p->setRange(lo,hi);p->setDisplayRange(displayLo,displayHi);p->setIncrement(step);p->setHint(hint);
  };
  number("speed","Speed",100,0,2000,0,500,1,"1080-height reference pixels per second. Zero freezes motion.");
  number("direction","Direction",90,-360,360,-180,180,1,"Degrees, 0 right, +90 up.");
  number("directionRandom","Direction Randomness",30,0,100,0,100,1,"Percent. Per-particle heading spread and continuous lateral sway.");
  number("size","Circle Size",14,.5,256,.5,80,.5,"Diameter in 1080-height reference pixels.");
  number("sizeRandom","Size Randomness",60,0,100,0,100,1,"Percent, 0 uniform; 100 from a minimum subpixel size to twice the base diameter.");
  auto* change=d.defineBooleanParam("sizeChange");change->setLabel("Size Change");change->setDefault(false);change->setHint("Smooth independent +/-25% size breathing during motion; off preserves original constant size.");
  number("maxSpeed","Maximum Speed",0,0,2500,0,500,1,"Maximum total reference pixels per second, including lateral sway. 0 means unlimited (original speed).");
  number("lifetime","Lifetime (sec)",0,0,60,0,8,.05,"Typical visible duration. Each particle varies +/-25%. 0 means forever.");
  number("fadeTime","Fade Time (sec)",.20,0,5,0,1,.01,"Smooth fade-in and fade-out at the lifetime ends; 0 makes an abrupt appearance/disappearance.");
  number("invisibleGap","Invisible Gap (sec)",.15,0,10,0,2,.01,"Time spent fully invisible before the particle reappears. Ignored when lifetime is 0.");
 }
 OFX::ImageEffect* createInstance(OfxImageEffectHandle h,OFX::ContextEnum)override{return new Effect(h);}
};
}
namespace OFX { namespace Plugin {void getPluginIDs(OFX::PluginFactoryArray&ids){static Factory f;ids.push_back(&f);}}}
