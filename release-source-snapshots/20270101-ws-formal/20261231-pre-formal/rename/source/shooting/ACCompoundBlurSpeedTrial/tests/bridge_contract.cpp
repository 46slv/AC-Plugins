#include "fake_driver.h"
#include <cstdio>
#include <cstring>
using namespace anf;using namespace anf::gpu;using namespace mockgpu;
int checks=0,fail=0;void ck(bool v,const char*s){checks++;if(!v){fail++;printf("FAIL %s\n",s);}}
int main(){
 DeviceImage s=image(Fake::sourceBase,true),m=image(Fake::sourceBase+0x02000000ull,false,3),d=image(Fake::destBase);m.spec.par=2.0;
 Rect roi{-9,14,81,63};MapSettings p;Handle stream=reinterpret_cast<void*>(0x420);
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(&s,&m,d,roi,p,{stream,true}).ok,"source and map opaque device pointers");
  ck(f.count("aem_displace")==1&&f.count("alloc")==0&&f.count("free")==0,"warp specialized no scratch");ck(f.input==s.address&&f.map==m.address&&f.output==d.address,"three clip pointers");
  ck(f.allStream(stream)&&f.count("record")==1&&f.count("sync")==0,"supplied stream");
  ck(f.inSpec.stride<0&&f.inSpec.x1==-17&&f.inSpec.par==1.5&&f.work.x1==-9&&f.work.y2==63,"source metadata ROI");
  p.mode=1;ck(b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.loads==1,"compound context reuse");
  ck(f.count("aem_blur_soft")==1&&f.count("aem_sat_rows")==1&&f.count("aem_sat_cols")==1&&f.count("alloc")==1&&f.count("free")==1&&f.sat!=0,"compound specialized soft, two scans");
  size_t satbytes=size_t(s.spec.rodx2-s.spec.rodx1+1)*size_t(s.spec.rody2-s.spec.rody1+1)*sizeof(DSum);
  bool found=false;for(auto&c:f.calls)if(c.name=="alloc"&&c.bytes==satbytes)found=true;ck(found,"integral scratch exact size");
  p.quality=0;ck(b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.count("aem_blur_box")==1,"compound specialized box");b.cleanupCurrent();ck(f.unloads==1,"completed cleanup");p.mode=0;p.quality=1;}
 {Fake f;Bridge b(f,{"86","89"});ck(!b.render(&s,nullptr,d,roi,p,{stream,true}).ok&&f.count("aem_effect")==0,"required external map missing");
 auto q=p;q.mix=0;ck(b.render(&s,nullptr,d,roi,q,{stream,true}).ok&&f.map==0&&f.sat==0&&f.count("alloc")==0,"explicit bypass without external map");}
 {Fake f;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase,true);auto q=p;q.mode=1;
  ck(b.render(&a,&a,a,roi,q,{stream,true}).ok,"both aliased");ck(f.count("aem_snapshot")==2&&f.count("alloc")==3&&f.count("free")==3&&f.input!=a.address&&f.map!=a.address,"independent source/map snapshots before SAT");
  ck(f.allStream(stream)&&f.allocations.empty(),"alias scratch stream-ordered release");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(&s,&m,d,roi,p,{nullptr,false}).ok&&f.count("sync")==1&&f.count("record")==0,"absent stream sync only");}
 {Fake f;f.complete=false;Bridge b(f,{"86","89"});ck(b.render(&s,&m,d,roi,p,{nullptr,true}).ok&&f.count("sync")==0&&f.count("record")==1,"explicit null no sync");b.cleanupCurrent();ck(f.unloads==0,"pending kept");f.complete=true;b.cleanupCurrent();ck(f.unloads==1,"completed");}
 {Fake f;f.available=false;Bridge b(f,{"86","89"});ck(!b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.calls.empty(),"driver unavailable");}
 {Fake f;f.noContext=true;Bridge b(f,{"86","89"});ck(!b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"no context");}
 {Fake f;f.badStream=true;Bridge b(f,{"86","89"});ck(!b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"wrong stream context");}
 {Fake f;Bridge b(f,{"86","89"});auto bad=m;bad.address=0x12340000;ck(!b.render(&s,&bad,d,roi,p,{stream,true}).ok&&f.count("moduleLoad")==0,"map CPU address rejected");}
 {Fake f;Bridge b(f,{"86","89"});auto bad=m;bad.spec.rodx1--;ck(!b.render(&s,&bad,d,roi,p,{stream,true}).ok,"map partial RoD rejected");}
 {Fake f;Bridge b(f,{"86","89"});auto bad=d;bad.address++;ck(!b.render(&s,&m,bad,roi,p,{stream,true}).ok,"unaligned output reject");}
 {Fake f;f.ctx.minor=9;Bridge b(f,{"86","89"});ck(b.render(&s,&m,d,roi,p,{stream,true}).ok,"89 device path");f.ctx.id=2;ck(b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.loads==2,"context ID cache");}
 {Fake f;f.ctx.major=7;Bridge b(f,{"86","89"});ck(!b.render(&s,&m,d,roi,p,{stream,true}).ok&&f.loads==0,"unsupported arch");}
 {Fake f;Bridge b(f,{"86","89"});auto big=s;big.spec.x1=big.spec.rodx1=0;big.spec.y1=big.spec.rody1=0;big.spec.x2=big.spec.rodx2=16384;big.spec.y2=big.spec.rody2=16384;big.spec.stride=16384*16;big.address=Fake::sourceBase;auto q=p;q.mode=1;
 ck(!b.render(&big,&m,d,roi,q,{stream,true}).ok&&f.count("alloc")==0,"huge SAT safely rejected");}
 for(const char*stage:{"moduleLoad","function","eventCreate","alloc","aem_snapshot","aem_sat_rows","aem_sat_cols","aem_effect","free","record"}){
  Fake f;f.failStage=stage;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase);auto q=p;q.mode=1;
  ck(!b.render(&a,&m,a,roi,q,{stream,true}).ok,stage);ck(f.count("sync")==0,"failure no supplied sync");
  if(!strcmp(stage,"aem_snapshot")||!strcmp(stage,"aem_sat_rows")||!strcmp(stage,"aem_sat_cols"))ck(f.count("aem_effect")==0,"no effect after prerequisite launch failure");
  if(!strcmp(stage,"free")||!strcmp(stage,"record")){ck(!b.render(&a,&m,a,roi,q,{stream,true}).ok,"poisoned context reject");b.cleanupCurrent();ck(f.unloads==0,"uncertain unload prohibited");}
 }
 {Fake f;f.failStage="alloc";f.failNth=3;Bridge b(f,{"86","89"});auto a=image(Fake::sourceBase);auto q=p;q.mode=1;ck(!b.render(&a,&a,a,roi,q,{stream,true}).ok,"SAT allocation fail after both snapshots");ck(f.count("free")==2&&f.count("aem_effect")==0,"both snapshots freed");}
 {Fake f;f.failStage="sync";Bridge b(f,{"86","89"});ck(!b.render(&s,&m,d,roi,p,{nullptr,false}).ok,"sync failure");b.cleanupCurrent();ck(f.unloads==0,"uncertain kept");}
 {Fake f;f.complete=false;Bridge b(f,{"86","89"});for(int i=0;i<64;i++)ck(b.render(&s,&m,d,roi,p,{stream,true}).ok,"pending capped");ck(!b.render(&s,&m,d,roi,p,{stream,true}).ok,"64 pending limit");f.complete=true;ck(b.render(&s,&m,d,roi,p,{stream,true}).ok,"pending retired");}
 {Fake f;Bridge b(f,{"86","89"});ck(b.render(&s,&m,d,roi,p,{stream,true}).ok,"prequery");f.failStage="query";ck(!b.render(&s,&m,d,roi,p,{stream,true}).ok,"bad event query");b.cleanupCurrent();ck(f.unloads==0,"uncertain event no unload");}
 printf("GPU BRIDGE CONTRACT %d checks / %d fail; fake addresses, no GPU execution\n",checks,fail);return fail?1:0;
}
