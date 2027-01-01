#include "fake_driver.h"
#include <cstdio>
#include <cstring>
using namespace anf;using namespace anf::gpu;using namespace mockgpu;
int checks=0,fail=0;void ck(bool v,const char*s){checks++;if(!v){fail++;printf("FAIL %s\n",s);}}
int main(){
 DeviceImage s=image(Fake::sourceBase,true),d=image(Fake::destBase);Rect roi{-9,14,81,63};ShootingSettings p;p.intensity=.6;p.loop=1;p.time=23.976*2+3.25;p.fps=23.976;Handle stream=reinterpret_cast<void*>(0x420);
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(&s,d,roi,p,{stream,true}).ok,"opaque device addresses");
  ck(f.count("asc_route")==1&&f.count("alloc")==0&&f.count("free")==0,"no scratch nonalias");
  ck(f.allStream(stream)&&f.count("sync")==0&&f.count("record")==1,"supplied stream");
  ck(f.inSpec.stride<0&&f.inSpec.x1==-17&&f.inSpec.par==1.5&&f.inSpec.sx==.75&&f.inSpec.sy==.5,"signed stride origin PAR proxy");
  ck(f.work.x1==-9&&f.work.x2==81&&f.work.y1==14&&f.work.y2==63&&f.work.mode==0,"ROI & deterministic temporal spec");
  p.mode=1;ck(b.render(&s,d,roi,p,{stream,true}).ok&&f.loads==1&&f.count("eventDestroy")>=1&&f.work.mode==1&&f.count("asc_sweep")==1,"tile reuse context and reap");
  b.cleanupCurrent();ck(f.unloads==1,"cleanup completed current context");p.mode=0;}
 {Fake f;f.complete=false;Bridge b(f,{"86","89"});ck(b.render(&s,d,roi,p,{nullptr,true}).ok,"explicit default");
  ck(f.count("sync")==0&&f.count("record")==1,"explicit null no sync");b.cleanupCurrent();ck(f.unloads==0,"pending kept");
  f.complete=true;b.cleanupCurrent();ck(f.unloads==1,"completed cleanup");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(&s,d,roi,p,{nullptr,false}).ok,"absent stream");ck(f.count("sync")==1&&f.count("record")==0,"absent waits");}
 {Fake f;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase,true);ck(b.render(&a,a,roi,p,{stream,true}).ok,"alias snapshot");ck(f.count("asc_snapshot")==1&&f.count("alloc")==1&&f.count("free")==1&&f.input!=a.address&&f.inSpec.stride==(a.spec.x2-a.spec.x1)*16,"alias snapshot before effect");}
 {Fake f;Bridge b(f,{"86","89"});auto q=p;q.mix=0;ck(b.render(&s,d,roi,q,{stream,true}).ok&&f.count("alloc")==0,"GPU identity no scratch");}
 {Fake f;Bridge b(f,{"86","89"});ck(!b.render(nullptr,d,roi,p,{stream,true}).ok&&f.count("asc_route")+f.count("asc_sweep")==0,"no source fails");}
 {Fake f;f.available=false;Bridge b(f,{"86","89"});ck(!b.render(&s,d,roi,p,{stream,true}).ok&&f.calls.empty(),"no driver fail safe");}
 {Fake f;f.noContext=true;Bridge b(f,{"86","89"});ck(!b.render(&s,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"no context");}
 {Fake f;f.badPointer=true;Bridge b(f,{"86","89"});ck(!b.render(&s,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"CPU pointer rejection");}
 {Fake f;f.badStream=true;Bridge b(f,{"86","89"});ck(!b.render(&s,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"wrong stream context");}
 {Fake f;Bridge b(f,{"86","89"});auto q=d;q.address++;ck(!b.render(&s,q,roi,p,{stream,true}).ok&&f.count("asc_route")+f.count("asc_sweep")==0,"unaligned float reject");}
 {Fake f;Bridge b(f,{"86","89"});auto q=s;q.spec.rodx1--;ck(!b.render(&q,d,roi,p,{stream,true}).ok,"partial source RoD reject");}
 {Fake f;f.ctx.minor=9;Bridge b(f,{"86","89"});ck(b.render(&s,d,roi,p,{stream,true}).ok,"89 device");f.ctx.id=2;ck(b.render(&s,d,roi,p,{stream,true}).ok&&f.loads==2,"context ID cache");}
 {Fake f;f.ctx.major=7;Bridge b(f,{"86","89"});ck(!b.render(&s,d,roi,p,{stream,true}).ok&&f.loads==0,"unsupported arch no JIT");}
 for(const char*stage:{"moduleLoad","function","eventCreate","alloc","asc_snapshot","asc_route","free","record"}){
   Fake f;f.failStage=stage;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase);
   ck(!b.render(&a,a,roi,p,{stream,true}).ok,stage);ck(f.count("sync")==0,"failure no supplied sync");
   if(!strcmp(stage,"free")||!strcmp(stage,"record")){ck(!b.render(&a,a,roi,p,{stream,true}).ok,"failed stream poisoned");b.cleanupCurrent();ck(f.unloads==0,"uncertain module not unloaded");}
   if(!strcmp(stage,"asc_snapshot"))ck(f.count("asc_route")+f.count("asc_sweep")==0&&f.count("free")==1,"snapshot fail no effect");
 }
 {Fake f;f.failStage="sync";Bridge b(f,{"86","89"});ck(!b.render(&s,d,roi,p,{nullptr,false}).ok,"sync fail");b.cleanupCurrent();ck(f.unloads==0,"uncertain kept");}
 {Fake f;f.complete=false;Bridge b(f,{"86","89"});for(int i=0;i<64;i++)ck(b.render(&s,d,roi,p,{stream,true}).ok,"pending cap");ck(!b.render(&s,d,roi,p,{stream,true}).ok,"bounded pending events");f.complete=true;ck(b.render(&s,d,roi,p,{stream,true}).ok,"recover");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(&s,d,roi,p,{stream,true}).ok,"prequery");f.failStage="query";ck(!b.render(&s,d,roi,p,{stream,true}).ok,"query fail");b.cleanupCurrent();ck(f.unloads==0,"uncertain event no unload");}
 {Fake f;Bridge b(f,{"86","89"});auto q=d;q.spec.sx=0;ck(!b.render(&s,q,roi,p,{stream,true}).ok,"invalid geometry");}
 {Fake f;Bridge b(f,{"86","89"});auto q=d;q.spec.stride=12;ck(!b.render(&s,q,roi,p,{stream,true}).ok,"bad stride");}
 printf("GPU BRIDGE CONTRACT %d checks / %d fail; fake device pointers, no GPU execution\n",checks,fail);return fail?1:0;
}
