#define main previous_mock_main
#include "mock.cpp"
#undef main
#include <memory>
struct Module {
 HMODULE mod=nullptr;OfxPlugin*(*get)(int)=nullptr;
 explicit Module(const char* file) {
#ifdef _WIN32
  mod=LoadLibraryA(file);if(mod)get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(mod,"OfxGetPlugin"));
#else
  mod=dlopen(file,RTLD_NOW|RTLD_LOCAL);if(mod)get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(mod,"OfxGetPlugin"));
#endif
  if(!get)throw std::runtime_error("load module");
 }
 OfxPlugin* load(int id){auto*p=get(id);if(!p)throw std::runtime_error("no plugin");p->setHost(&gHost);if(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)!=kOfxStatOK)throw std::runtime_error("load suite");return p;}
 void release(OfxPlugin*p){p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
 ~Module(){
#ifdef _WIN32
  if(mod)FreeLibrary(mod);
#else
  if(mod)dlclose(mod);
#endif
 }
};
void checkRender(OfxPlugin*p,Effect&e,Buffer&dst,double t){check(run(p,e,dst,t)==kOfxStatOK,"render");}
void settings(Effect&e,bool warp,double rate,double loop,int pattern){
 psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 setD(e,"size",32);setD(e,"speed",rate);setD(e,"phase",.375);setD(e,"loop",loop);
 setD(e,"mix",.9);setI(e,"octaves",4);setI(e,"seed",11);setI(e,"pattern",pattern);
 if(warp){setD(e,"amount",18);setI(e,"edge",0);setD(e,"pin",0);}
 else{setI(e,"mode",2);setI(e,"preserve",1);}
}
double meanDelta(Buffer&a,Buffer&b){double sum=0;for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){
 auto p=a.at(x,y),q=b.at(x,y);sum+=std::abs(p.r-q.r)+std::abs(p.g-q.g)+std::abs(p.b-q.b)+std::abs(p.a-q.a);}
 return sum/(a.w*a.h*4.);
}
void monoCel(Buffer&b){
 for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){
  double u=(x+.5-b.w*.51)/(b.w*.26),v=(y+.5-b.h*.5)/(b.h*.34);
  float a=float(std::clamp((1-std::hypot(u,v))*35+.5,0.,1.));
  b.at(x,y)={.8f*a,.2f*a,.05f*a,a};
 }
}
void prettyCel(Buffer&b){
 for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){
  double u=(x+.5-b.w*.52)/(b.w*.30),v=(y+.5-b.h*.52)/(b.h*.34);
  double th=atan2(v,u),r=std::hypot(u,v),border=1.+.12*sin(th*3+.8)+.055*cos(th*5);
  float a=float(std::clamp((border-r)*56+.5,0.,1.)),r0,g0,b0;
  if(border-r<.055){r0=.09f;g0=.055f;b0=.07f;}
  else if(u+.24*v<-.16){r0=.97f;g0=.74f;b0=.47f;}
  else{r0=.8f;g0=.26f;b0=.34f;}
  if(std::hypot(u+.24,v-.19)<.11||std::hypot(u-.33,v-.19)<.11){r0=.14f;g0=.075f;b0=.13f;}
  if(std::abs(v+.24+.10*cos(u*4))<.025&&std::abs(u)<.52){r0=.17f;g0=.08f;b0=.12f;}
  if(r<.8&&std::abs(u-.5*v+.2)<.015){r0=1;g0=.95f;b0=.75f;}
  b.at(x,y)={r0*a,g0*a,b0*a,a};
 }
}
void video(OfxPlugin*p,const char* path){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 setD(e,"amount",33);setD(e,"size",65);setI(e,"octaves",4);setD(e,"speed",.25);setD(e,"phase",.2);setD(e,"loop",0);setI(e,"edge",0);
 Buffer src(400,300),o0(400,300),o50(400,300),o100(400,300);prettyCel(src);src.bind(*e.clips["Source"]);
 auto f=std::ofstream(path,std::ios::binary);if(!f)throw std::runtime_error("video output");
 for(int n=0;n<96;n++){
  Buffer* bs[]={&o0,&o50,&o100};double rates[]={0,50,100};
  for(int i=0;i<3;i++){setD(e,"variation",rates[i]);checkRender(p,e,*bs[i],n);}
  for(int y=299;y>=0;y--)for(int i=0;i<3;i++)for(int x=0;x<400;x++){
   auto p=bs[i]->at(x,y);float bg=((x/24+y/24)&1)?.17f:.23f;
   float c[]={p.r+bg*(1-p.a),p.g+bg*(1-p.a),p.b+bg*(1-p.a)};
   for(auto u:c){unsigned char v=(unsigned char)std::lround(std::clamp(u,0.f,1.f)*255);f.put(char(v));}
  }
 }
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}
int main(int argc,char**argv){
 if(argc<3||argc>4)return 2;initHost();
 try{
 Module old(argv[1]),candidate(argv[2]);
 int legacyCount=0,phaseCount=0;size_t legacyBytes=0;
 for(int id=0;id<2;id++){
  auto*a=old.load(id),*b=candidate.load(id);
  bool warp=id==1;
  for(auto ctx:warp?std::vector<const char*>{kOfxImageEffectContextFilter}:std::vector<const char*>{kOfxImageEffectContextGenerator,kOfxImageEffectContextFilter}){
   Effect ea,eb;initEffect(a,ea,ctx);initEffect(b,eb,ctx);
   check(std::string(a->pluginIdentifier)==b->pluginIdentifier,"same ID");
   check(std::string(getStr(eb.props,kOfxPropLabel))==(warp?"AC Turbulent Displace":"AC Fractal Noise"),"final label");
   check(b->pluginVersionMajor==0&&b->pluginVersionMinor==3,"minor 3");
   check(ea.paramSet.params.size()+(warp?1:0)==eb.paramSet.params.size(),"one added warp control only");
   for(auto &x:ea.paramSet.params){auto y=eb.paramSet.params.at(x.first);check(x.second->type==y->type&&x.second->dval==y->dval&&x.second->ival==y->ival,"old param type/default preserved");}
   if(warp){auto*v=eb.paramSet.params.at("variation");check(v->dval==25&&v->props.find(kOfxParamPropMin,0)->d==0&&v->props.find(kOfxParamPropMax,0)->d==100,"0..100/default25 descriptor");}
   Buffer src(137,83,-8,4,true,1.25,.75,.5),x(137,83,-8,4,true,1.25,.75,.5),y(137,83,-8,4,false,1.25,.75,.5);synthetic(src);
   if(ea.clips.count("Source")){src.bind(*ea.clips["Source"]);src.bind(*eb.clips["Source"]);}
   else{
    for(auto*e:{&ea,&eb}){psSetDbl(&e->props,kOfxImageEffectPropProjectExtent,0,137);psSetDbl(&e->props,kOfxImageEffectPropProjectExtent,1,83);}
   }
   for(double rate:{-.7,.25,1.2})for(double loop:{0.,2.})for(int pattern:{0,1,2}){
    settings(ea,warp,rate,loop,pattern);settings(eb,warp,rate,loop,pattern);
    for(double t:{0.,4.25,51.75}){if(warp)setD(eb,"variation",25);checkRender(a,ea,x,t);checkRender(b,eb,y,t);check(same(x,y),"legacy render bit exact");legacyCount++;legacyBytes+=size_t(x.w)*x.h*16;}
    if(warp)for(double v:{0.,50.,100.})for(double t:{5.5,16.,-9.25}){
      setD(eb,"variation",v);checkRender(a,ea,x,t*v/25.);checkRender(b,eb,y,t);check(same(x,y),"variation phase equivalence old rescaled time");phaseCount++;}
   }
   a->mainEntry(kOfxActionDestroyInstance,&ea,nullptr,nullptr);b->mainEntry(kOfxActionDestroyInstance,&eb,nullptr,nullptr);
  }
  if(warp){
   Effect e;initEffect(b,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
   Buffer src(240,150),o(240,150),prev(240,150),hold(240,150);monoCel(src);src.bind(*e.clips["Source"]);
   setD(e,"amount",28);setD(e,"size",42);setD(e,"phase",.31);setD(e,"speed",.25);setI(e,"edge",0);
   double d[3]{};size_t alphaChanged=0;double maxColor=0;
   for(int k=0;k<3;k++){
    setD(e,"variation",k*50);checkRender(b,e,prev,0);
    for(int t=1;t<=48;t++){checkRender(b,e,o,t);d[k]+=meanDelta(prev,o)/48.;for(int yy=0;yy<o.h;yy++)for(int xx=0;xx<o.w;xx++){auto p=o.at(xx,yy);if(p.a!=src.at(xx,yy).a)alphaChanged++;if(p.a>1e-6){maxColor=std::max(maxColor,std::max({std::abs(double(p.r)-.8*p.a),std::abs(double(p.g)-.2*p.a),std::abs(double(p.b)-.05*p.a)}));}}check(fin(o)&&noHidden(o),"alpha and hidden RGB");std::swap(prev,o);}
    checkRender(b,e,hold,12.5);checkRender(b,e,o,63);checkRender(b,e,o,12.5);check(same(o,hold),"nonmonotonic reseek exact");
   }
   printf("TEMPORAL 0/50/100 adjacent-frame mean L1: %.9g %.9g %.9g; alpha_changed=%zu color_association_max=%.9g\n",d[0],d[1],d[2],alphaChanged,maxColor);
   check(d[0]==0&&d[1]>0&&d[2]>d[1],"motion static/medium/fast");check(alphaChanged>0&&maxColor<1e-6,"PMA true common displacement");
   setD(e,"loop",2);setD(e,"variation",100);checkRender(b,e,o,3.25);checkRender(b,e,hold,3.25+12);check(same(o,hold)||diff(o,hold)<.00002,"effective loop period .5s");
   setD(e,"variation",0);checkRender(b,e,o,2);checkRender(b,e,hold,58);check(same(o,hold),"pause with loop");
   setD(e,"phase",1.5);checkRender(b,e,hold,2);check(diff(o,hold)>0,"manual phase still editable at zero");
   setD(e,"mix",0);checkRender(b,e,o,14);check(same(o,src),"mix zero exact");setD(e,"mix",1);setD(e,"amount",0);checkRender(b,e,o,14);check(same(o,src),"amount zero exact");
   b->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
   if(argc==4)video(b,argv[3]);
  }
  old.release(a);candidate.release(b);
 }
 printf("LEGACY %d frames %zu Float bytes exact; variation scaled-time %d frames exact; checks %d fail %d\n",legacyCount,legacyBytes,phaseCount,g_checks,g_fails);
 return g_fails?1:0;
 }catch(std::exception&e){printf("FAIL %s\n",e.what());return 1;}
}
