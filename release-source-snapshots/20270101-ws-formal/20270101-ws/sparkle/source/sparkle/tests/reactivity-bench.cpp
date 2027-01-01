#define main old_scaffold_main
#include "host_scaffold.cpp"
#undef main
#undef small
#include "sparkle_core.h"
#include <memory>
#include <filesystem>
namespace {
void circles(Buffer&b,int count=3,bool straight=false){
 b.fill({-999,-999,-999,-999});
 for(int y=0;y<b.h;++y)for(int x=0;x<b.w;++x)b.at(x,y)={0,0,0,0};
 for(int k=0;k<count;k++){
  int cx,cy;float rad;std::array<float,3> col{1.f,1.f,1.f};
  if(count==3){cx=(k+1)*b.w/4;cy=(k==0?b.h/3:k==1?b.h/2:b.h*2/3);rad=float(2+k*2);if(k==1)col={2.0f,1.5f,.8f};}
  else{cx=13+int(acspark::hash(unsigned(k)*761u+3)%unsigned(std::max(1,b.w-26)));cy=13+int(acspark::hash(unsigned(k)*877u+43)%unsigned(std::max(1,b.h-26)));rad=1.3f+float(acspark::hash(k+11)%90)*.045f;}
  for(int y=std::max(0,cy-int(rad)-2);y<std::min(b.h,cy+int(rad)+3);y++)for(int x=std::max(0,cx-int(rad)-2);x<std::min(b.w,cx+int(rad)+3);x++){
   float dx=float(x-cx),dy=float(y-cy);float a=std::clamp(rad+.5f-std::sqrt(dx*dx+dy*dy),0.f,1.f);
   if(a>b.at(x,y).a)b.at(x,y)={col[0]*(straight?1.f:a),col[1]*(straight?1.f:a),col[2]*(straight?1.f:a),a};
  }
 }
}
acspark::Image image(Buffer&b,acspark::Association assoc=acspark::Association::Premul){return {reinterpret_cast<char*>(&b.at(0,0)),{b.x,b.y,b.x+b.w,b.y+b.h},{b.x,b.y,b.x+b.w,b.y+b.h},ptrdiff_t(b.reverse?-1:1)*b.pitch*16,assoc,b.par,b.sx,b.sy};}
acspark::Parallel parallel8=[](int a,int b,const acspark::Rows&f){std::vector<std::thread>ts;int n=std::min(8,b-a);for(int i=0;i<n;i++)ts.emplace_back([&,i]{f(a+(b-a)*i/n,a+(b-a)*(i+1)/n);});for(auto&t:ts)t.join();};
void cpuTests(OfxPlugin*p){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 check(std::string(p->pluginIdentifier)=="com.46slv.animefx.sparkle.trial","ID");check(e.clips.size()==2&&e.clips.count("Source")&&e.clips.count("Output"),"single source/output");
 check(e.paramSet.params.count("sizeWiggle")&&e.paramSet.params.count("strengthWiggle")&&e.paramSet.params.count("twinkleHz")&&e.paramSet.params.count("quality"),"human UI parameters");
 Effect ge;initEffect(p,ge,kOfxImageEffectContextGeneral);check(ge.clips.size()==2,"General");p->mainEntry(kOfxActionDestroyInstance,&ge,nullptr,nullptr);
 Buffer a(257,161,-13,7,true,1.25,.75,.5),b(257,161,-13,7,false,1.25,.75,.5),c(257,161,-13,7,true,1.25,.75,.5),d(257,161,-13,7,false,1.25,.75,.5);
 circles(a);auto before=a.data;auto seeds=acspark::detect(image(a),{});check(seeds.components==3&&seeds.seeds.size()==3,"three exact connected components");
 for(int k=0;k<3;k++){double xx=(a.x+(k+1)*a.w/4+.5)*a.par/a.sx,yy=(a.y+(k==0?a.h/3:k==1?a.h/2:a.h*2/3)+.5)/a.sy;check(std::abs(seeds.seeds[k].cx-xx)<1e-3&&std::abs(seeds.seeds[k].cy-yy)<1e-3,"center preserved");}
 a.bind(*e.clips["Source"]);b.fill({-999,-999,-999,-999});check(run(p,e,b,5.25)==kOfxStatOK,"actual DLL CPU render");check(fin(b)&&guard(b,-999)&&noHidden(b),"finite associated RGBA padding");
 size_t lit=0;for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){auto q=a.at(x,y),z=b.at(x,y);if(q.a==0&&z.a>0)lit++;check(z.a>=q.a,"alpha monotonic");}
 check(lit>0,"glow appears on transparent pixels");check(std::memcmp(before.data(),a.data.data(),before.size()*16)==0,"source untouched");
 for(int k=0;k<3;k++){int x=(k+1)*a.w/4,y=(k==0?a.h/3:k==1?a.h/2:a.h*2/3);check(std::memcmp(&a.at(x,y),&b.at(x,y),16)==0,"center bit exact");}
 check(run(p,e,c,7.25)==kOfxStatOK&&diff(b,c)>1e-4,"twinkle changes");check(run(p,e,c,5.25)==kOfxStatOK&&same(b,c),"out of order exact");
 setD(e,"twinkleHz",0);check(run(p,e,c,1)==kOfxStatOK&&run(p,e,d,95)==kOfxStatOK&&same(c,d),"speed zero static");
 setD(e,"twinkleHz",.85);setD(e,"sizeWiggle",0);setD(e,"strengthWiggle",0);check(run(p,e,c,1)==kOfxStatOK&&run(p,e,d,95)==kOfxStatOK&&same(c,d),"both variations zero static");
 setD(e,"sizeWiggle",14);setD(e,"strengthWiggle",18);
 check(e.paramSet.params.count("flashRate")&&e.paramSet.params.count("flashDuration")&&e.paramSet.params.count("flashRandom"),"flash controls appended");
 acspark::Settings flash;flash.flashRate=1.6;flash.flashDuration=.14;size_t off=0,on=0,asynchronous=0;bool peak=false;
 for(int f=-48;f<144;++f){double g0=acspark::flashGain(40,65,double(f)/24.,flash),g1=acspark::flashGain(200,140,double(f)/24.,flash);off+=g0==0.;on+=g0>0;peak|=g0>.75;asynchronous+=(g0>0)!=(g1>0);check(g0>=0&&g0<=1&&g1>=0&&g1<=1,"pulse bounded");}
 check(off>on&&on>0&&asynchronous>0&&peak,"short separated independent flash phases");
 printf("Pulse samples off=%zu on=%zu asynchronous=%zu\n",off,on,asynchronous);
 setD(e,"flashRate",1.6);setD(e,"flashDuration",.14);setD(e,"flashRandom",85);
 check(run(p,e,b,5.25)==kOfxStatOK&&run(p,e,c,27.75)==kOfxStatOK&&run(p,e,d,5.25)==kOfxStatOK&&same(b,d),"actual OFX flash deterministic seek");
 bool temporalChange=diff(b,c)>1e-5;for(int t=1;t<48&&!temporalChange;t++){check(run(p,e,c,t)==kOfxStatOK,"phase sample");temporalChange|=diff(b,c)>1e-5;}
 check(temporalChange,"actual OFX flash changed");check(noHidden(b)&&fin(b),"flash clean associated alpha");setD(e,"flashRate",0);check(run(p,e,b,5.25)==kOfxStatOK,"restore legacy reference");

 // Render the same window in an arbitrary partition order (bounds and stride differ).
 c.fill({-999,-999,-999,-999});c.bind(*e.clips["Output"]);
 for(int y=c.h-1;y>=0;){int y0=std::max(0,y-34);for(int x=0;x<c.w;x+=61)check(renderWin(p,e,c.x+x,c.y+y0,c.x+std::min(c.w,x+61),c.y+y+1,false,5.25,c.sx,c.sy)==kOfxStatOK,"partition");y=y0-1;}
 check(same(b,c)&&guard(c,-999),"ROI partition exact");
 setD(e,"mix",0);check(run(p,e,c,5)==kOfxStatOK&&same(a,c),"Mix0 exact");setD(e,"mix",1);
 setD(e,"threshold",8);check(run(p,e,c,5)==kOfxStatOK&&same(a,c),"threshold no seeds exact");setD(e,"threshold",.68);
 // Aliased exact source/destination: original source pixel may only be
 // consumed once at its identical output address after seed extraction.
 d.data=a.data;d.reverse=a.reverse;d.bind(*e.clips["Source"]);d.bind(*e.clips["Output"]);check(renderWin(p,e,d.x,d.y,d.x+d.w,d.y+d.h,false,5.25,d.sx,d.sy)==kOfxStatOK&&same(b,d),"exact CPU alias");
 circles(a,3,true);a.bind(*e.clips["Source"],false);check(run(p,e,c,5.25)==kOfxStatOK&&fin(c)&&noHidden(c),"straight input to PMA");
 circles(a);a.bind(*e.clips["Source"]);c.bind(*e.clips["Output"]);check(renderWin(p,e,c.x,c.y,c.x+c.w,c.y+c.h,true,5.25,c.sx,c.sy)!=kOfxStatOK,"GPU pointer rejection");
 check(renderWin(p,e,c.x,c.y,c.x+c.w,c.y+c.h,false,5.25,c.sx,c.sy,false,nullptr,1)!=kOfxStatOK,"unsupported GPU reject");
 // One isolated dot, horizontal primary ray, perpendicular disabled.
 Buffer point(128,128),out(128,128);point.fill({0,0,0,0});point.at(64,64)={1,1,1,1};point.bind(*e.clips["Source"]);
 setD(e,"rotation",0);setD(e,"cross",0);setD(e,"halo",0);setD(e,"twinkleHz",0);setD(e,"length",32);setD(e,"width",2);
 check(run(p,e,out,0)==kOfxStatOK,"single directional ray");check(out.at(75,64).a>.01f&&out.at(64,75).a==0&&out.at(64,64).r==1,"correct direction + center");
 setD(e,"rotation",90);check(run(p,e,out,0)==kOfxStatOK&&out.at(64,75).a>.01f&&out.at(75,64).a==0,"rotation 90");
 // Source RoD smaller than destination, no source sampling outside.
 Buffer smallsrc(21,21,0,0),expanded(61,61,-20,-20);smallsrc.fill({0,0,0,0});smallsrc.at(10,10)={1,1,1,1};smallsrc.bind(*e.clips["Source"]);setD(e,"rotation",0);setD(e,"length",30);
 check(run(p,e,expanded,0)==kOfxStatOK&&expanded.at(46,30).a>0&&expanded.at(30,30).r==1,"extended canvas transparent ray");
 // Direct CPU oracle for dense region cap/seed count and shift alias.
 Buffer chk(96,64);chk.fill({0,0,0,0});for(int y=0;y<chk.h;y++)for(int x=0;x<chk.w;x++)if((x+y)%2==0)chk.at(x,y)={1,1,1,1};acspark::Settings q;q.quality=0;auto crowded=acspark::detect(image(chk),q);check(crowded.components==3072&&crowded.seeds.size()==256,"quality cap deterministic");
 // Timing measurement on host actual DLL, includes detection and complete output.
 Effect perf;initEffect(p,perf,kOfxImageEffectContextFilter);Buffer fhd(1920,1080),z(1920,1080);circles(fhd,96);fhd.bind(*perf.clips["Source"]);check(run(p,perf,z,0)==kOfxStatOK,"FHD CPU warm");
 std::vector<double> ms;for(int frame=1;frame<=5;frame++){auto start=std::chrono::steady_clock::now();check(run(p,perf,z,frame)==kOfxStatOK,"FHD CPU frame");ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}
 std::sort(ms.begin(),ms.end());printf("CPU_ACTUAL_DLL_FHD_96 median_ms=%.3f max_ms=%.3f\n",ms[2],ms.back());
 p->mainEntry(kOfxActionDestroyInstance,&perf,nullptr,nullptr);p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}
using CU=void*;using DP=unsigned long long;template<class...A>using Fn=int(__stdcall*)(A...);
struct Live{
 HMODULE lib=nullptr;CU ctx=nullptr,stream=nullptr;int dev=0;
 Fn<unsigned> init=nullptr;Fn<int*,int> getDev=nullptr;Fn<int*,int,int> attr=nullptr;Fn<CU*,unsigned,int> create=nullptr;Fn<CU> destroy=nullptr;Fn<CU*,unsigned> createStream=nullptr;Fn<CU>sync=nullptr,destroyStream=nullptr;Fn<DP*,size_t>alloc=nullptr;Fn<DP>free=nullptr;Fn<DP,const void*,size_t>upload=nullptr;Fn<void*,DP,size_t>download=nullptr;
 template<class T>bool sym(T&f,const char*n){f=reinterpret_cast<T>(GetProcAddress(lib,n));return !!f;}
 bool open(){lib=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);if(!lib)return false;
  if(!(sym(init,"cuInit")&&sym(getDev,"cuDeviceGet")&&sym(attr,"cuDeviceGetAttribute")&&sym(create,"cuCtxCreate_v2")&&sym(destroy,"cuCtxDestroy_v2")&&sym(createStream,"cuStreamCreate")&&sym(sync,"cuStreamSynchronize")&&sym(destroyStream,"cuStreamDestroy_v2")&&sym(alloc,"cuMemAlloc_v2")&&sym(free,"cuMemFree_v2")&&sym(upload,"cuMemcpyHtoD_v2")&&sym(download,"cuMemcpyDtoH_v2")))return false;
  if(init(0)||getDev(&dev,0)||create(&ctx,0,dev)||createStream(&stream,1))return false;int ma=0,mi=0;attr(&ma,75,dev);attr(&mi,76,dev);printf("CUDA device compute_%d%d\n",ma,mi);return true;}
 void ck(int r,const char*s){if(r){printf("CUDA %s failed %d\n",s,r);throw r;}}
 ~Live(){if(stream){sync(stream);destroyStream(stream);}if(ctx)destroy(ctx);}
};
struct Device{Live&l;Buffer&b;DP ptr=0;Device(Live&v,Buffer&x):l(v),b(x){l.ck(l.alloc(&ptr,b.data.size()*16),"alloc");}~Device(){if(ptr){l.sync(l.stream);l.free(ptr);}}void put(){l.ck(l.upload(ptr,b.data.data(),b.data.size()*16),"upload");}void get(){l.ck(l.download(b.data.data(),ptr,b.data.size()*16),"download");}
 void bind(Clip&c,bool prem=true){b.bind(c,prem);auto off=reinterpret_cast<char*>(c.data)-reinterpret_cast<char*>(b.data.data());c.data=reinterpret_cast<void*>(uintptr_t(ptr)+off);}
};
void gpuTests(OfxPlugin*p,Live&l){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 Buffer a(257,161,-13,7,true,1.25,.75,.5),b(257,161,-13,7,false,1.25,.75,.5),g(257,161,-13,7,true,1.25,.75,.5);
 circles(a);Device da(l,a),dg(l,g);da.put();setD(e,"mix",1);
 auto test=[&](double t,const char*name,bool prem=true){
   a.bind(*e.clips["Source"],prem);check(run(p,e,b,t)==kOfxStatOK,"CPU ref");da.bind(*e.clips["Source"],prem);g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);
   auto rc=renderWin(p,e,g.x,g.y,g.x+g.w,g.y+g.h,true,t,g.sx,g.sy,true,l.stream);check(rc==kOfxStatOK,"actual GPU render");if(rc!=kOfxStatOK)throw 42;dg.get();auto error=diff(b,g);printf("GPU parity %s maxAbs=%g\n",name,error);check(error<2e-5&&fin(g)&&guard(g,-999),"CUDA parity");
 };
 test(5.25,"premul + HDR + negative stride + PAR/proxy");test(7.5,"time variation");test(5.25,"out-of-order");
 setD(e,"flashRate",1.6);setD(e,"flashDuration",.14);setD(e,"flashRandom",85);
 test(5.25,"flash phase A");test(7.5,"flash phase B");test(5.25,"flash phase reverse seek");setD(e,"flashRate",0);
 setD(e,"mix",0);test(5,"bypass");check(same(a,g),"GPU bypass exact");setD(e,"mix",1);
 circles(a,3,true);da.put();test(2.25,"straight source",false);circles(a);da.put();a.bind(*e.clips["Source"]);check(run(p,e,b,5.25)==kOfxStatOK,"ROI CPU ref");da.bind(*e.clips["Source"]);g.fill({-999,-999,-999,-999});dg.put();dg.bind(*e.clips["Output"]);for(int y=0;y<g.h;y+=41)for(int x=0;x<g.w;x+=88)check(renderWin(p,e,g.x+x,g.y+y,g.x+std::min(g.w,x+88),g.y+std::min(g.h,y+41),true,5.25,g.sx,g.sy,true,l.stream)==kOfxStatOK,"GPU ROI");dg.get();check(diff(b,g)<2e-5,"GPU ROI parity");
 // GPU same-buffer alias after the source component preparation.
 da.bind(*e.clips["Source"]);da.bind(*e.clips["Output"]);check(renderWin(p,e,a.x,a.y,a.x+a.w,a.y+a.h,true,5.25,a.sx,a.sy,true,l.stream)==kOfxStatOK,"GPU alias");da.get();check(diff(a,b)<2e-5,"GPU alias parity");
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
 Effect perf;initEffect(p,perf,kOfxImageEffectContextFilter);Buffer fhd(1920,1080),z(1920,1080);circles(fhd,96);Device f(l,fhd),o(l,z);f.put();f.bind(*perf.clips["Source"]);o.bind(*perf.clips["Output"]);
 setD(perf,"flashRate",1.6);setD(perf,"flashDuration",.14);setD(perf,"flashRandom",85);
 for(int count:{96,512}){circles(fhd,count);f.put();auto go=[&](int t){auto r=renderWin(p,perf,0,0,1920,1080,true,t,1,1,true,l.stream);check(r==kOfxStatOK,"FHD device render");if(r!=kOfxStatOK)throw 43;l.ck(l.sync(l.stream),"frame sync");};go(0);
  std::vector<double> ms;for(int i=1;i<=5;i++){auto s=std::chrono::steady_clock::now();go(i);ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-s).count());}
  std::sort(ms.begin(),ms.end());printf("GPU_ACTUAL_DLL_FHD_%d synchronized wall median_ms=%.3f max_ms=%.3f\n",count,ms[2],ms.back());
 }
 p->mainEntry(kOfxActionDestroyInstance,&perf,nullptr,nullptr);
}

uint64_t hashRGBA(Buffer &b){uint64_t h=1469598103934665603ull;for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){const unsigned char* p=(const unsigned char*)&b.at(x,y);for(int k=0;k<16;k++){h^=p[k];h*=1099511628211ull;}}return h;}
void stressTests(OfxPlugin*p,Live&l){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 Buffer src(1920,1080),dst(1920,1080);Device in(l,src),out(l,dst);
 struct Case{int count;double length,width,strength,flash;};
 std::vector<Case> cs={{96,42,2.1,.82,0},{96,128,8,2,0},{96,256,24,8,0},{512,42,2.1,.82,0},{512,128,8,3,0},{512,256,24,8,0},{512,256,24,8,1.6},{3,256,24,8,0}};
 for(auto z:cs){
  circles(src,z.count);in.put();in.bind(*e.clips["Source"]);out.bind(*e.clips["Output"]);
  setD(e,"length",z.length);setD(e,"width",z.width);setD(e,"strength",z.strength);setD(e,"flashRate",z.flash);setD(e,"flashDuration",.14);
  auto render=[&](int f){auto tick=std::chrono::steady_clock::now();auto st=renderWin(p,e,0,0,1920,1080,true,f,1,1,true,l.stream);l.ck(l.sync(l.stream),"stress stream sync");auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();check(st==kOfxStatOK,"stress render");if(st!=kOfxStatOK)throw 49;out.get();check(fin(dst),"stress finite");auto hash=hashRGBA(dst);printf("STRESS count=%d length=%.1f width=%.1f intensity=%.2f flash=%.1f frame=%d wall_ms=%.3f hash=%016llx\n",z.count,z.length,z.width,z.strength,z.flash,f,ms,(unsigned long long)hash);fflush(stdout);return std::pair<double,uint64_t>{ms,hash};};
  auto a=render(7);if(a.first>1000){printf("STOP unusually slow single callback\n");break;}Buffer saved=dst;auto b=render(17);auto c=render(7);
  size_t nd=0;double md=0,ma=0;int dx=-1,dy=-1;for(int y=0;y<dst.h;y++)for(int x=0;x<dst.w;x++){const float* u=(const float*)&saved.at(x,y),*v=(const float*)&dst.at(x,y); if(memcmp(u,v,16)){nd++;for(int k=0;k<4;k++){double z=std::abs(double(u[k])-v[k]);if(z>md){md=z;dx=x;dy=y;}ma+=z;}}}
  printf("REPEAT_DIFF count=%d length=%.1f pixels=%llu max_abs=%.9g mae=%.9g x=%d y=%d\n",z.count,z.length,(unsigned long long)nd,md,ma/(1920.*1080.*4.),dx,dy);fflush(stdout);
  check(md<2e-5,"stress out-of-order numeric tolerance");
 }
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}

void preview(OfxPlugin*p){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);Buffer a(640,360),b(640,360);circles(a,28);a.bind(*e.clips["Source"]);
 setD(e,"length",26);setD(e,"width",1.8);setD(e,"rotation",35);setD(e,"sizeWiggle",22);setD(e,"strengthWiggle",28);setD(e,"twinkleHz",.85);rawFile(a,"proof/preview-source.rgba32f");
 std::filesystem::create_directories("proof/preview-frames");
 for(int t=0;t<48;t++){check(run(p,e,b,t)==kOfxStatOK,"preview frame");std::string n="proof/preview-frames/frame-"+std::to_string(t)+".rgba32f";rawFile(b,n.c_str());}
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}
}
int main(int argc,char**argv){
 if(argc!=3)return 2;std::unique_ptr<Live>live;if(std::string(argv[2])=="gpu"||std::string(argv[2])=="stress"){live=std::make_unique<Live>();if(!live->open())return 77;}
 initHost();HMODULE m=LoadLibraryA(argv[1]);if(!m)return 3;
 auto count=reinterpret_cast<int(*)()>(GetProcAddress(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(m,"OfxGetPlugin"));if(!count||!get||count()!=1)return 4;
 auto p=get(0);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");
 try{if(live&&std::string(argv[2])=="stress")stressTests(p,*live);else if(live)gpuTests(p,*live);else if(std::string(argv[2])=="preview")preview(p);else cpuTests(p);}catch(...){++g_fails;}
 check(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"unload");FreeLibrary(m);printf("AC Sparkle %s checks=%d fails=%d\n",argv[2],g_checks,g_fails);return g_fails?1:0;
}
