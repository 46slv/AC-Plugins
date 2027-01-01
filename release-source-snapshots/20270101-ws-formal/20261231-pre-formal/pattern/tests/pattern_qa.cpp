// Actual OFX CPU plugin vs immutable original plugin, including masks and visual output.
#define main original_mock_main
#include "mock.cpp"
#undef main
#include <array>
#include <filesystem>
struct Module {
 HMODULE lib{};
 int(*count)()=nullptr;OfxPlugin*(*get)(int)=nullptr;
 explicit Module(const char*p){
#ifdef _WIN32
 lib=LoadLibraryA(p);if(lib){count=reinterpret_cast<int(*)()>(GetProcAddress(lib,"OfxGetNumberOfPlugins"));get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(lib,"OfxGetPlugin"));}
#else
 lib=dlopen(p,RTLD_NOW|RTLD_LOCAL);if(lib){count=reinterpret_cast<int(*)()>(dlsym(lib,"OfxGetNumberOfPlugins"));get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(lib,"OfxGetPlugin"));}
#endif
 }
};
bool sameProp(const Param&a,const Param&b,const char*key,bool prefix=false){
 auto i=a.props.m.find(key),j=b.props.m.find(key);
 if(i==a.props.m.end())return j==b.props.m.end();if(j==b.props.m.end())return false;
 if((prefix?i->second.size()>j->second.size():i->second.size()!=j->second.size()))return false;
 for(size_t k=0;k<i->second.size();k++){auto&x=i->second[k];auto&y=j->second[k];if(x.t!=y.t||x.i!=y.i||x.d!=y.d||x.s!=y.s)return false;}
 return true;
}
int main(int argc,char**argv){
 if(argc!=4)return 2;initHost();Module a(argv[1]),b(argv[2]);if(!a.get||!b.get||a.count()!=2||b.count()!=1)return 3;
 auto*old=a.get(0);auto*neo=b.get(0);for(auto*p:{old,neo}){p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");}
 int equal=0;size_t bytes=0;
 for(auto ctx:{kOfxImageEffectContextFilter,kOfxImageEffectContextGenerator}){
  bool filter=std::string(ctx)==kOfxImageEffectContextFilter;Effect x,y;initEffect(old,x,ctx);initEffect(neo,y,ctx);
  check(y.paramSet.params.size()==x.paramSet.params.size()+2,"only two controls appended");
  for(auto&v:x.paramSet.params){auto k=y.paramSet.params.find(v.first);check(k!=y.paramSet.params.end(),"existing internal parameter preserved");if(k==y.paramSet.params.end())continue;
   auto&l=*v.second;auto&r=*k->second;check(l.type==r.type,"existing type");
   for(auto key:{kOfxPropLabel,kOfxParamPropDefault,kOfxParamPropMin,kOfxParamPropMax,kOfxParamPropDisplayMin,kOfxParamPropDisplayMax,kOfxParamPropChoiceOption})check(sameProp(l,r,key,v.first=="pattern"&&std::string(key)==kOfxParamPropChoiceOption),"existing descriptor or original choices prefix");
  }
  Buffer src(147,83,-17,8,true,1.3,.75,.5),d0(147,83,-17,8,false,1.3,.75,.5),d1(147,83,-17,8,true,1.3,.75,.5);
  synthetic(src);for(auto*e:{&x,&y}){psSetDbl(&e->props,kOfxImageEffectPropFrameRate,0,23.976);psSetDbl(&e->props,kOfxImageEffectPropProjectExtent,0,320);psSetDbl(&e->props,kOfxImageEffectPropProjectExtent,1,180);if(filter)src.bind(*e->clips["Source"]);}
  for(int pat=0;pat<3;pat++)for(int k=0;k<12;k++){
   double t=double(k*17)-5.25;
   for(auto*e:{&x,&y}){setI(*e,"pattern",pat);setI(*e,"seed",271+k);setI(*e,"octaves",1+k%6);setD(*e,"size",k==0?2.:13.+k*19);setD(*e,"gain",.2+.065*k);setD(*e,"stretch",.35+.25*k);setD(*e,"angle",17*k);setD(*e,"offsetX",-13.13*k);setD(*e,"offsetY",4.3);setD(*e,"phase",.25);setD(*e,"loop",k%3==0?2.5:0.);setD(*e,"speed",-.35);setD(*e,"mix",float(k%4)*.25);setD(*e,"contrast",.4+.25*k);setD(*e,"brightness",-.24+.04*k);setRGB(*e,"dark",-.3,.25,.6);setRGB(*e,"light",3.5,1.2,.9);if(filter){setI(*e,"mode",k%3);setI(*e,"preserve",k%2);}}
   setD(y,"softness",k%2);setI(y,"output",0);
   checkOK(old,x,d0,t,"legacy source actual OFX");checkOK(neo,y,d1,t,"candidate actual OFX");check(same(d0,d1),"legacy render RGBA bit exact");if(same(d0,d1)){equal++;bytes+=size_t(d0.w)*d0.h*16;}
  }
  for(auto*p:{old,neo})p->mainEntry(kOfxActionDestroyInstance,p==old?&x:&y,nullptr,nullptr);
 }
 std::printf("LEGACY BIT EXACT %d renders, %zu bytes\n",equal,bytes);
 Effect g;initEffect(neo,g,kOfxImageEffectContextGenerator);
 Buffer frame(640,360),gray(640,360),mask(640,360),later(640,360),low(640,360),hi(640,360);
 psSetDbl(&g.props,kOfxImageEffectPropProjectExtent,0,640);psSetDbl(&g.props,kOfxImageEffectPropProjectExtent,1,360);
 psSetDbl(&g.props,kOfxImageEffectPropFrameRate,0,24);
 auto dump=[&](Buffer&f,std::string n){rawFile(f,(std::string(argv[3])+"/"+n+".rgba").c_str());};
 for(int pat=0;pat<6;pat++){
  setI(g,"pattern",pat);setD(g,"size",76);setI(g,"octaves",4);setD(g,"mix",1);setI(g,"seed",23);setD(g,"angle",0);setD(g,"loop",3);setD(g,"contrast",1);setD(g,"brightness",0);setD(g,"softness",.25);
  setI(g,"output",0);setRGB(g,"dark",0,0,0);setRGB(g,"light",1,1,1);checkOK(neo,g,frame,12,"pattern grayscale render");dump(frame,"pattern-"+std::to_string(pat));
  setI(g,"output",1);setRGB(g,"dark",-.5,.24,.6);setRGB(g,"light",3.2,1.8,.4);checkOK(neo,g,gray,12,"gray map ignores color endpoints");check(same(frame,gray),"gray map equals grayscale color");
  setI(g,"output",2);checkOK(neo,g,mask,12,"alpha map");bool valid=true;
  for(int j=0;j<mask.h;j++)for(int i=0;i<mask.w;i++){auto p=mask.at(i,j);auto q=gray.at(i,j);valid&=p.r==p.g&&p.r==p.b&&p.r==p.a&&p.a==q.r;}
  check(valid,"alpha output white premult and exact field");dump(mask,"alpha-"+std::to_string(pat));
  checkOK(neo,g,later,84,"loop endpoint");check(diff(mask,later)<2e-5,"loop exact endpoint");
  checkOK(neo,g,later,27,"advance");check(diff(mask,later)>.0001,"pattern animates");
  checkOK(neo,g,later,12,"seek");check(same(mask,later),"seek bit exact");
  setD(g,"softness",0);checkOK(neo,g,low,12,"softness low");setD(g,"softness",1);checkOK(neo,g,hi,12,"softness high");
  check(pat<3?same(low,hi):diff(low,hi)>.001,"softness affects only new patterns");
  if(pat>=3){setD(g,"size",60);setD(g,"angle",23);setD(g,"contrast",1.45);setD(g,"brightness",.02);setD(g,"softness",.22);setI(g,"output",0);setRGB(g,"dark",.045,.065,.075);setRGB(g,"light",.85,.76,.55);checkOK(neo,g,frame,16,"colored visual");dump(frame,"color-"+std::to_string(pat));}
  for(double size:{2.,2048.}){setD(g,"size",size);setD(g,"stretch",.125);setD(g,"angle",-355);setD(g,"offsetX",100000);setD(g,"offsetY",-100000);setI(g,"octaves",6);setD(g,"loop",0);setD(g,"speed",10);checkOK(neo,g,frame,100000,"legal extreme render");check(fin(frame),"legal extreme finite");}
  setD(g,"stretch",1);setD(g,"offsetX",0);setD(g,"offsetY",0);
 }
 // Filter alpha mask, source coverage and mode semantics.
 Effect f;initEffect(neo,f,kOfxImageEffectContextFilter);Buffer src(149,89),dst(149,89);synthetic(src);
 src.bind(*f.clips["Source"]);setI(f,"pattern",3);setI(f,"output",2);setI(f,"mode",1);setI(f,"preserve",1);setD(f,"mix",1);checkOK(neo,f,dst,12,"filter alpha map");
 bool cover=true;for(int j=0;j<src.h;j++)for(int i=0;i<src.w;i++){auto s=src.at(i,j),d=dst.at(i,j);cover&=d.r==d.g&&d.r==d.b&&d.r==d.a&&d.a<=s.a;}
 check(cover,"matte honors source coverage, ignores additive blend and PMA");
 setD(f,"mix",0);checkOK(neo,f,dst,12,"filter matte bypass");check(same(src,dst),"filter matte mix zero exact");
 // Human visual: warm grayscale motifs and composite on synthetic art.
 for(int pat=3;pat<6;pat++){Buffer bg(640,360);art(bg);bg.bind(*f.clips["Source"]);setI(f,"pattern",pat);setI(f,"output",0);setI(f,"mode",2);setD(f,"mix",.52);setD(f,"size",75);setD(f,"contrast",1.25);setD(f,"softness",.3);setRGB(f,"dark",.25,.29,.35);setRGB(f,"light",1.2,1.05,.95);checkOK(neo,f,frame,16,"art composite");dump(frame,"comp-"+std::to_string(pat));}
 for(auto*p:{old,neo})p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);
 printf("PATTERN EXTRA %d checks / %d fail\n",g_checks,g_fails);return g_fails?1:0;
}
