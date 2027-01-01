// This file is linked only into Linux diagnostic test DLL. Never included in Win64 production trial.
#include "fake_driver.h"
#include "gpu_driver.h"
namespace {mockgpu::Fake driver;}
namespace anf::gpu{
 Driver& systemDriver(){return driver;}
 Bridge& bridge(){static Bridge*b=new Bridge(driver,{"fake86","fake89"});return *b;}
}
struct RouteStats{int effect,alloc,free,snapshot,sync,record;unsigned long long in,out,stream;int x1,y1,x2,y2,mode;};
extern "C" __attribute__((visibility("default"))) void aet_test_reset(){driver.calls.clear();driver.input=driver.output=0;driver.work={};}
extern "C" __attribute__((visibility("default"))) void aet_test_stats(RouteStats*s){
 *s={driver.count("aet_effect"),driver.count("alloc"),driver.count("free"),driver.count("aet_snapshot"),driver.count("sync"),driver.count("record"),driver.input,driver.output,0,driver.work.x1,driver.work.y1,driver.work.x2,driver.work.y2,driver.work.mode};
 for(auto& c:driver.calls)if(c.name.rfind("aet_",0)==0)s->stream=uint64_t(reinterpret_cast<uintptr_t>(c.stream));
}
