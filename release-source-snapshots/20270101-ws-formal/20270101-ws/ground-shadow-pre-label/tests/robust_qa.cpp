#include "ground_qa_renamed.inc"
#include <limits>
#include <array>
#include <atomic>
#include <fstream>
namespace {
unsigned failures=0;
static uint64_t digest(const Buffer& b){uint64_t h=1469598103934665603ull;for(int y=0;y<b.h;++y)for(int x=0;x<b.w;++x){const unsigned char *p=reinterpret_cast<const unsigned char*>(&const_cast<Buffer&>(b).at(x,y));for(int n=0;n<16;++n)h=(h^p[n])*1099511628211ull;}return h;}
void settingsCase(Effect&e,int k){basic(e);setD(e,"pivotX",15+(k%8)*10);setD(e,"pivotY",18+(k%5)*12);setD(e,"length",20+(k%7)*38);setD(e,"direction",200+(k%9)*17);setD(e,"tipWidth",10+(k%6)*18);setD(e,"skew",(k%5)*15-30);setD(e,"softness",(k%5)*12);setI(e,"output",k%2);}
bool one(OfxPlugin*p,Live* l,int k,uint64_t&out){
 Effect e;initEffect(p,e,kOfxImageEffectContextGeneral);Buffer a(73,47,-13,9,true,1.25,.75,.5),b(73,47,-13,9,false,1.25,.75,.5);fixture(a);settingsCase(e,k);a.bind(*e.clips["Source"]);b.bind(*e.clips["Output"]);std::unique_ptr<Device> da,db;if(l){da=std::make_unique<Device>(*l,a);db=std::make_unique<Device>(*l,b);da->put();da->bind(*e.clips["Source"]);db->bind(*e.clips["Output"]);}
 auto r=renderWin(p,e,b.x,b.y,b.x+b.w,b.y+b.h,l!=nullptr,k*2.75,b.sx,b.sy,l!=nullptr,l?l->stream:nullptr);if(r==kOfxStatOK&&l)db->get();bool pass=r==kOfxStatOK&&fin(b)&&noHidden(b);if(pass)out=digest(b);p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);return pass;
}
void contexts(OfxPlugin*p){
 uint64_t first=0;for(int i=0;i<36;i++){Live l;if(!l.open()){printf("Context %d unavailable\n",i);++failures;break;}uint64_t x=0;bool pass=one(p,&l,3,x);if(!i)first=x;printf("Context %d result=%s digest=%016llx\n",i+1,pass&&x==first?"PASS":"FAIL",(unsigned long long)x);fflush(stdout);if(!pass||x!=first){++failures;break;}}
}
void repeated(OfxPlugin*p,bool gpu){std::unique_ptr<Live> l;if(gpu){l=std::make_unique<Live>();if(!l->open()){++failures;return;}}
 // Test 2 instances, same process, 96 FHD sequential renders and recalc in reverse/random order.
 struct Instance {Effect e;Buffer a,b;std::unique_ptr<Device> da,db;Instance():a(1920,1080),b(1920,1080){}};
 std::array<std::unique_ptr<Instance>,2> v;
 for(auto &i:v){i=std::make_unique<Instance>();initEffect(p,i->e,kOfxImageEffectContextFilter);fixture(i->a);i->a.bind(*i->e.clips["Source"]);i->b.bind(*i->e.clips["Output"]);if(l){i->da=std::make_unique<Device>(*l,i->a);i->db=std::make_unique<Device>(*l,i->b);i->da->put();i->da->bind(*i->e.clips["Source"]);i->db->bind(*i->e.clips["Output"]);}}
 std::array<uint64_t,12> hashes{};std::vector<double>ms;int total=gpu?96:24;
 for(int j=0;j<total;++j){int k=j<12?j:(j*7)%12;auto &i=*v[j%2];settingsCase(i.e,k);auto t=std::chrono::steady_clock::now();auto r=renderWin(p,i.e,0,0,1920,1080,gpu,5000-k*7,1,1,gpu,l?l->stream:nullptr);ms.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());if(r!=kOfxStatOK){printf("repeat failure %d %d\n",j,r);++failures;break;}if(l)i.db->get();uint64_t h=digest(i.b);if(j<12)hashes[k]=h;else if(h!=hashes[k]){++failures;printf("Non-deterministic %d\n",j);break;}if(j<12)printf("framecase %d %016llx\n",k,(unsigned long long)h);if(j%24==23){printf("repeat count %d\n",j+1);fflush(stdout);}}
 std::sort(ms.begin(),ms.end());if(!ms.empty())printf("FHD callbacks=%zu median %.3f max %.3f\n",ms.size(),ms[ms.size()/2],ms.back());for(auto &i:v)p->mainEntry(kOfxActionDestroyInstance,&i->e,nullptr,nullptr);
 // unload while GPU context still exists, never access a destroyed context handle
 check(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"unload with context");
 check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"reload with context");
 uint64_t x=0;check(one(p,l.get(),3,x),"after reload");
}
void callbacks(OfxPlugin*p){
 // Simultaneous independent CPU instances, no shared images or param writes.
 std::array<uint64_t,4> h{};std::array<int,4> ok{};std::vector<std::thread> t;for(int i=0;i<4;i++)t.emplace_back([&,i]{uint64_t last=0;ok[i]=1;for(int j=0;j<24;j++){uint64_t x=0;if(!one(p,nullptr,i,x)||(j&&x!=last)){ok[i]=0;break;}last=x;}h[i]=last;});for(auto&t1:t)t1.join();for(int i=0;i<4;i++){printf("CPU parallel instance %d: %d digest %016llx\n",i,ok[i],(unsigned long long)h[i]);check(ok[i],"parallel deterministic");}
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);Buffer a(96,64,-8,3,true),b(96,64,-8,3),c(96,64,-8,3);fixture(a);a.bind(*e.clips["Source"]);b.bind(*e.clips["Output"]);basic(e);
 setD(e,"length",std::numeric_limits<double>::quiet_NaN());setD(e,"direction",std::numeric_limits<double>::infinity());setD(e,"softness",-100);setD(e,"opacity",1000);check(run(p,e,b)==kOfxStatOK&&fin(b),"nonfinite parameters sanitized"); 
 basic(e);b.fill({-999,-999,-999,-999});check(renderWin(p,e,-1,5,-1,5)==kOfxStatOK&&b.at(0,0).r==-999,"empty ROI no write");
 check(renderWin(p,e,b.x,b.y,b.x+b.w,b.y+b.h,false,0,0,1)!=kOfxStatOK,"zero scale rejected");
 e.abortFlag=1;check(run(p,e,b)!=kOfxStatOK,"host abort");e.abortFlag=0;
 auto*src=e.clips["Source"];auto saved=src->data;src->data=nullptr;check(run(p,e,b)!=kOfxStatOK,"unavailable source rejected");src->data=saved;
 auto row=src->rowBytes;src->rowBytes=4;check(run(p,e,b)!=kOfxStatOK,"short stride rejected");src->rowBytes=row;
 check(renderWin(p,e,b.x,b.y,b.x+b.w,b.y+b.h,false,0,1,1,false,nullptr,1)!=kOfxStatOK,"unsupported GPU backend rejected");
 a.at(12,15).a=std::numeric_limits<float>::quiet_NaN();a.at(13,15).a=-.5;a.at(14,15).a=2;setI(e,"output",1);check(run(p,e,b)==kOfxStatOK&&fin(b)&&noHidden(b),"invalid source alpha shadow-only finite");
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}
void streams(OfxPlugin*p){
 Live l;if(!l.open()){++failures;return;}
 Fn<CU*,unsigned> makeStream=l.createStream;CU alt=nullptr;l.ck(makeStream(&alt,1),"second stream");
 Fn<void**,size_t,unsigned> hostAlloc=nullptr;Fn<void*> hostFree=nullptr;Fn<DP,const void*,size_t,CU> uploadAsync=nullptr;Fn<size_t*,size_t*> memInfo=nullptr;
 if(!(l.sym(hostAlloc,"cuMemHostAlloc")&&l.sym(hostFree,"cuMemFreeHost")&&l.sym(uploadAsync,"cuMemcpyHtoDAsync_v2")&&l.sym(memInfo,"cuMemGetInfo_v2"))){l.destroyStream(alt);++failures;return;}
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);Buffer a(257,161,-13,7,true,1.25,.75,.5),b(257,161,-13,7,false,1.25,.75,.5),g(257,161,-13,7,true,1.25,.75,.5);
 fixture(a);Device da(l,a),dg(l,g);void*pin=nullptr;l.ck(hostAlloc(&pin,a.data.size()*16,0),"pinned upload buffer");size_t before=0,total=0,after=0;int pass=0;
 try {for(int j=0;j<64;++j){int k=j%12;settingsCase(e,k);a.bind(*e.clips["Source"]);check(run(p,e,b)==kOfxStatOK,"stream CPU reference");
 std::memcpy(pin,a.data.data(),a.data.size()*16);CU s=j%2?alt:l.stream;da.bind(*e.clips["Source"]);dg.bind(*e.clips["Output"]);
 l.ck(uploadAsync(da.ptr,pin,a.data.size()*16,s),"async upload");auto rc=renderWin(p,e,g.x,g.y,g.x+g.w,g.y+g.h,true,k,g.sx,g.sy,true,s);
 if(rc!=kOfxStatOK)throw 42;dg.get();if(!same(b,g))throw 43;++pass;
 if(j==7)l.ck(memInfo(&before,&total),"memory after warmup");
 }
 l.ck(memInfo(&after,&total),"memory after repeat");printf("stream repeats=%d/64 free after warmup=%zu after repeat=%zu\n",pass,before,after);
 settingsCase(e,4);a.bind(*e.clips["Source"]);check(run(p,e,b)==kOfxStatOK,"default ref");
 da.put();da.bind(*e.clips["Source"]);dg.bind(*e.clips["Output"]);
 for(int mode=0;mode<2;mode++){auto rc=renderWin(p,e,g.x,g.y,g.x+g.w,g.y+g.h,true,1,g.sx,g.sy,mode!=0,nullptr);check(rc==kOfxStatOK,"default stream callback");if(rc==kOfxStatOK){dg.get();check(same(b,g),"default stream outputs same RGBA");}}
 }catch(...){++failures;printf("stream test stopped at %d\n",pass);}
 l.sync(l.stream);l.sync(alt);hostFree(pin);l.destroyStream(alt);p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
 check(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"cleanup while context current");check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"reload");
}
void boundsUnit(){Image x{};float sample[16]{};x.data=(char*)sample;x.bounds={0,0,2,2};x.rod=x.bounds;x.rowBytes=32;Settings p; p.softness=48; x.sx=1e12;
 auto b=blur(x,p);printf("Scale overflow support radius x=%d y=%d (expected bounded)\n",b.rx,b.ry);check(b.rx>=0&&b.rx<=64&&b.ry>=0&&b.ry<=64,"bounded blur support");
 // Coordinates are mathematical validation only, no out-of-bounds renders.
 x.sx=1;x.bounds={INT_MAX-100,0,INT_MAX,2};x.rod=x.bounds;x.rowBytes=1600;printf("Extreme-coordinate validation accepted=%d (expected no tile increment overflow)\n",good(x));check(!good(x),"coordinate headroom");
}
}
int main(int argc,char**argv){if(argc!=3)return 2;std::string mode=argv[2];initHost();HMODULE m=LoadLibraryA(argv[1]);if(!m)return 3;auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(m,"OfxGetPlugin"));auto p=get(0);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");try{if(mode=="contexts")contexts(p);else if(mode=="gpu-repeat")repeated(p,true);else if(mode=="cpu-repeat")repeated(p,false);else if(mode=="bounds")boundsUnit();else if(mode=="streams")streams(p);else if(mode=="driver-life"){Buffer a(96,64),b(96,64);Effect e;initEffect(p,e,kOfxImageEffectContextFilter);fixture(a);a.bind(*e.clips["Source"]);b.bind(*e.clips["Output"]);bool before=GetModuleHandleW(L"nvcuda.dll")!=nullptr;check(renderWin(p,e,0,0,96,64,true)!=kOfxStatOK,"no current context handled");bool during=GetModuleHandleW(L"nvcuda.dll")!=nullptr;p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);check(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"driver unload");bool after=GetModuleHandleW(L"nvcuda.dll")!=nullptr;printf("driver module present before=%d during=%d after=%d\n",before,during,after);check(before||!after,"no owned driver reference retained");check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load again");}else callbacks(p);}catch(...){++failures;}check(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"unload");FreeLibrary(m);printf("ROBUSTNESS %s checks=%d fails=%d errors=%u\n",argv[2],g_checks,g_fails,failures);return g_fails||failures?1:0;}



