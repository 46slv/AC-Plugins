#include "fake_driver.h"
#include <cstdio>
#include <cstring>
using namespace anf;
using namespace anf::gpu;
using namespace mockgpu;
int passes=0, fails=0;
void ck(bool b,const char*s){passes++;if(!b){fails++;std::printf("FAIL %s\n",s);}}
int main(){
 DeviceImage s=image(Fake::sourceBase,true),d=image(Fake::destBase);Rect roi{-9,14,81,63};Settings p; p.amount=12;p.loopSeconds=2;p.time=23.976*2+3.25;p.fps=23.976;
 Handle stream=reinterpret_cast<void*>(0x420);
 {Fake f;Bridge b(f,{"86","89"});auto r=b.render(true,&s,d,roi,p,{stream,true});
  ck(r.ok,"direct opaque GPU addresses");
  ck(f.count("anf_grid")==1&&f.count("anf_warp")==1&&f.count("alloc")==1&&f.count("free")==1,"grid/image/async scratch");
  ck(f.allStream(stream)&&f.count("sync")==0&&f.count("record")==1,"same provided stream no sync");
  ck(f.inSpec.stride<0&&f.inSpec.x1==-17&&f.inSpec.par==1.5&&f.inSpec.sx==.75&&f.inSpec.sy==.5,"metadata signed stride PAR/scale/origin");
  ck(f.work.x1==-9&&f.work.x2==81&&f.work.y1==14&&f.work.y2==63,"clipped window args");
  ck(f.gridSpec.gx==int(std::floor((roi.x1+.5)*d.spec.par/d.spec.sx/f.gridSpec.pitch))&&f.gridSpec.cycle==1,"grid absolute periodic");
  ck(f.allocations.empty(),"all stream allocations released");
  auto r2=b.render(true,&s,d,roi,p,{stream,true});ck(r2.ok&&f.loads==1&&f.count("eventDestroy")>=1,"context reuse and reap");
  b.cleanupCurrent();ck(f.unloads==1,"cleanup completed owning context");
 }
 {Fake f;f.complete=false;Bridge b(f,{"86","89"});ck(b.render(false,&s,d,roi,p,{nullptr,true}).ok,"explicit default stream");
  ck(f.count("sync")==0&&f.count("record")==1,"provided null means no sync");b.cleanupCurrent();ck(f.unloads==0,"pending context kept");
  f.complete=true;b.cleanupCurrent();ck(f.unloads==1,"pending retired on completion");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(true,&s,d,roi,p,{nullptr,false}).ok,"absent stream default sync");ck(f.count("sync")==1&&f.count("record")==0,"only absent stream waits");}
 {Fake f;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase);ck(b.render(true,&a,a,roi,p,{stream,true}).ok,"overlap GPU snapshot");ck(f.count("anf_snapshot")==1&&f.count("alloc")==2&&f.count("free")==2&&f.input!=a.address&&f.inSpec.stride==(a.spec.x2-a.spec.x1)*16,"snapshot before image");}
 {Fake f;Bridge b(f,{"86","89"});auto q=p;q.mix=0;ck(b.render(false,&s,d,roi,q,{stream,true}).ok,"noop GPU direct copy");ck(f.count("alloc")==0&&f.count("anf_grid")==0&&f.count("anf_copy")==1,"noop no grid");}
 {Fake f;Bridge b(f,{"86","89"});auto q=p;q.amount=0;ck(b.render(true,&s,d,roi,q,{stream,true}).ok&&f.count("anf_copy")==1,"zero amount");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(false,nullptr,d,roi,p,{stream,true}).ok&&f.work.hasSrc==0,"generator no input");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(false,nullptr,d,roi,Settings{}, {nullptr,false}).ok,"generator no stream");}
 {Fake f;f.available=false;Bridge b(f,{"86","89"});ck(!b.render(true,&s,d,roi,p,{stream,true}).ok&&f.calls.empty(),"driver unavailable, no touch");}
 {Fake f;f.noContext=true;Bridge b(f,{"86","89"});ck(!b.render(true,&s,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"no context");}
 {Fake f;f.badPointer=true;Bridge b(f,{"86","89"});ck(!b.render(true,&s,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"CPU pointer reject");}
 {Fake f;f.badStream=true;Bridge b(f,{"86","89"});ck(!b.render(true,&s,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"wrong stream context reject");}
 {Fake f;Bridge b(f,{"86","89"});auto q=d;q.address++;ck(!b.render(true,&s,q,roi,p,{stream,true}).ok&&f.count("anf_grid")==0,"unaligned float reject");}
 {Fake f;Bridge b(f,{"86","89"});auto q=s;q.spec.rodx1-=1;ck(!b.render(true,&q,d,roi,p,{stream,true}).ok,"partial input RoD reject");}
 {Fake f;f.ctx.minor=9;Bridge b(f,{"86","89"});ck(b.render(true,&s,d,roi,p,{stream,true}).ok,"89 module path");f.ctx.id=2;ck(b.render(true,&s,d,roi,p,{stream,true}).ok&&f.loads==2,"unique context ID not reused raw pointer");}
 {Fake f;f.ctx.major=7;Bridge b(f,{"86","89"});ck(!b.render(true,&s,d,roi,p,{stream,true}).ok&&f.loads==0,"unsupported architecture no JIT");}
 for(const char*stage:{"moduleLoad","function","eventCreate","alloc","anf_grid","anf_warp","free","record"}){
  Fake f;f.failStage=stage;Bridge b(f,{"86","89"});auto r=b.render(true,&s,d,roi,p,{stream,true});
  ck(!r.ok,stage);ck(f.count("sync")==0,"failure supplied stream no sync");
  if(!std::strcmp(stage,"free")||!std::strcmp(stage,"record")){ck(!b.render(true,&s,d,roi,p,{stream,true}).ok,"failed stream poisoned");b.cleanupCurrent();ck(f.unloads==0,"poisoned module not unloaded");}
  if(!std::strcmp(stage,"anf_grid"))ck(f.count("anf_warp")==0&&f.count("free")==1,"launch failure no next kernel, cleanup");
 }
 {Fake f;f.failStage="alloc";f.failNth=2;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase);ck(!b.render(true,&a,a,roi,p,{stream,true}).ok,"second allocation fails");ck(f.count("free")==1&&f.count("anf_warp")==0,"snapshot freed after failed grid alloc");}
 {Fake f;f.failStage="sync";Bridge b(f,{"86","89"});ck(!b.render(true,&s,d,roi,p,{nullptr,false}).ok,"default sync error");ck(f.count("sync")==1,"sync error propagated");b.cleanupCurrent();ck(f.unloads==0,"uncertain context not unloaded");}
 {Fake f;f.complete=false;Bridge b(f,{"86","89"});for(int i=0;i<64;i++)ck(b.render(true,&s,d,roi,p,{stream,true}).ok,"bounded pending");ck(!b.render(true,&s,d,roi,p,{stream,true}).ok,"pending ticket limit");f.complete=true;ck(b.render(true,&s,d,roi,p,{stream,true}).ok,"recovered after completions");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(true,&s,d,roi,p,{stream,true}).ok,"prequery");
  f.failStage="query";ck(!b.render(true,&s,d,roi,p,{stream,true}).ok,"event query error");b.cleanupCurrent();ck(f.unloads==0,"uncertain event protected");}
 {Fake f;Bridge b(f,{"86","89"});auto q=d;q.spec.sx=0;ck(!b.render(true,&s,q,roi,p,{stream,true}).ok,"invalid geometry");}
 {Fake f;Bridge b(f,{"86","89"});auto q=d;q.spec.stride=12;ck(!b.render(true,&s,q,roi,p,{stream,true}).ok,"stride too small");}
 std::printf("GPU BRIDGE CONTRACT %d checks / %d fail (opaque fake device addresses; no GPU execution)\n",passes,fails);return fails?1:0;
}
