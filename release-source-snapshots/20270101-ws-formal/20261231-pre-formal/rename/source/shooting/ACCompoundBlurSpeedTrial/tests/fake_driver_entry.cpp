// This file is linked only into Linux diagnostic test DLL. Never included in Win64 production trial.
#include "fake_driver.h"
#include "gpu_driver.h"
namespace {mockgpu::Fake driver;}
namespace anf::gpu{
 Driver& systemDriver(){return driver;}
 Bridge& bridge(){static Bridge*b=new Bridge(driver,{"fake86","fake89"});return *b;}
}
struct RouteStats{int effect,rows,cols,alloc,free,snapshot,sync,record;unsigned long long in,map,out,sat,stream;int x1,y1,x2,y2,mode;};
extern "C" __attribute__((visibility("default"))) void aem_test_reset(){driver.calls.clear();driver.input=driver.map=driver.output=driver.sat=0;driver.work={};}
extern "C" __attribute__((visibility("default"))) void aem_test_stats(RouteStats*s){
 *s={driver.count("aem_effect"),driver.count("aem_sat_rows"),driver.count("aem_sat_cols"),driver.count("alloc"),driver.count("free"),driver.count("aem_snapshot"),driver.count("sync"),driver.count("record"),driver.input,driver.map,driver.output,driver.sat,0,driver.work.x1,driver.work.y1,driver.work.x2,driver.work.y2,driver.work.mode};
 for(auto& c:driver.calls)if(c.name.rfind("aem_",0)==0)s->stream=uint64_t(reinterpret_cast<uintptr_t>(c.stream));
}
