// This file is linked only into Linux diagnostic test DLL. Never included in Win64 production trial.
#include "fake_driver.h"
#include "gpu_driver.h"
namespace {mockgpu::Fake driver;}
namespace anf::gpu{
 Driver& systemDriver(){return driver;}
 Bridge& bridge(){static Bridge*b=new Bridge(driver,{"fake86","fake89"});return *b;}
}
struct RouteStats{int grid,noise,warp,copy,alloc,free,snapshot,sync,record;unsigned long long in,out,stream;int x1,y1,x2,y2;};
extern "C" __attribute__((visibility("default"))) void anf_test_reset(){driver.calls.clear();driver.input=driver.output=0;driver.work={};}
extern "C" __attribute__((visibility("default"))) void anf_test_stats(RouteStats*s){
 *s={driver.count("anf_grid"),driver.count("anf_noise"),driver.count("anf_warp"),driver.count("anf_copy"),driver.count("alloc"),driver.count("free"),driver.count("anf_snapshot"),driver.count("sync"),driver.count("record"),driver.input,driver.output,0,driver.work.x1,driver.work.y1,driver.work.x2,driver.work.y2};
 for(auto& c:driver.calls)if(c.name.rfind("anf_",0)==0)s->stream=uint64_t(reinterpret_cast<uintptr_t>(c.stream));
}
