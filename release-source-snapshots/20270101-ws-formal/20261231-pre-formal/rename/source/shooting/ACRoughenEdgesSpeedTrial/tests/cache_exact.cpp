#include "edge_tile_host.h"
#include <cstdio>
#include <limits>
using namespace anf;
int main(){
 int checks=0;auto ck=[&](bool q,const char*n){if(!q){printf("FAIL %s\n",n);throw std::runtime_error(n);}checks++;};
 try{
 const int w=193,h=127,pitch=w+4;std::vector<Pixel>sbuf(size_t(pitch)*h),out(sbuf.size()),ref(sbuf.size()),roi(sbuf.size());
 Image s,d,r,t;for(auto*i:{&s,&d,&r,&t}){i->bounds=i->rod={-37,-19,-37+w,-19+h};i->rowBytes=pitch*16;}
 s.data=(char*)(sbuf.data()+size_t(h-1)*pitch);s.rowBytes=-pitch*16;d.data=(char*)out.data();r.data=(char*)ref.data();t.data=(char*)roi.data();
 for(int mode=0;mode<2;mode++){
  s.association=mode?Association::Straight:Association::Premul;d.association=r.association=t.association=mode?Association::Straight:Association::Premul;
  for(int y=s.rod.y1;y<s.rod.y2;y++)for(int x=s.rod.x1;x<s.rod.x2;x++){float a=.15f+.85f*float(((x-s.rod.x1)*17+(y-s.rod.y1)*23)%73)/72.f;float v=.7f;if(mode)s.putRaw(x,y,{v,2.3f,-.1f,a});else s.putRaw(x,y,{v*a,2.3f*a,-.1f*a,a});}
  s.putRaw(-5,2,{2,-1,3,-0.f});s.putRaw(15,4,{2,-1,3,std::numeric_limits<float>::quiet_NaN()});
  for(int geom=0;geom<2;geom++){
   for(auto*i:{&s,&d,&r,&t}){i->par=geom?1.7:1;i->scaleX=geom?.57:1;i->scaleY=geom?.81:1;}
   for(int k=0;k<6;k++){
    FXSettings p;p.size=k==0?4:k==1?1024:41.27;p.detail=1+k%3;p.amount=k%2?96:13.7;p.seed=19+k*13;p.irregularity=k==5?0:.97;p.mix=.77;p.frameEdge=k&1;p.phase=k&1?-12.5:56.1;p.loop=k&1?2.5:0;p.time=k&1?-33.5:14.6;p.speed=-.2;
    auto S=imgSpec(s),D=imgSpec(d);auto win=d.bounds;auto F=fxSpec(p,win);
    RoughPlan plan;ck(plan.build(s,S,D,F,win,serial),"cache eligible");
    if(p.irregularity>0){for(int y=win.y1;y<win.y2;y++)for(int x=win.x1;x<win.x2;x++){float a=plan.fieldAt(x,y,win),b=field(canX(D,x),canY(D,y),F);if(memcmp(&a,&b,4)){printf("FIELD diff %d %d %.9g %.9g\n",x,y,a,b);return 1;}}checks++;}
    plan.render(s,d,win,serial);
    for(int y=win.y1;y<win.y2;y++)for(int x=win.x1;x<win.x2;x++)roughAt(s.data,r.data,S,D,F,x,y);
    ck(!memcmp(out.data(),ref.data(),out.size()*16),"full exact vs scalar");
    for(int y=win.y1;y<win.y2;y+=47)for(int x=win.x1;x<win.x2;x+=59)renderCPU(s,t,{x,y,std::min(x+59,win.x2),std::min(y+47,win.y2)},p);
    ck(!memcmp(out.data(),roi.data(),out.size()*16),"partition scalar fallback exact");
   }
  }
 }
 FXSettings p;auto S=imgSpec(s),D=imgSpec(d);auto f=fxSpec(p,d.bounds);int calls=0;
 Parallel incomplete=[&](int a,int b,const Rows& job){if(calls++==0)job(a,a+(b-a)/2);else job(a,b);};
 bool failed=false;try{RoughPlan plan;plan.build(s,S,D,f,d.bounds,incomplete);}catch(const std::runtime_error&){failed=true;}ck(failed,"incomplete alpha prepass rejected");
 calls=0;Parallel incompleteGrid=[&](int a,int b,const Rows&job){if(calls++==1)job(a,a+(b-a)/2);else job(a,b);};
 failed=false;try{RoughPlan plan;plan.build(s,S,D,f,d.bounds,incompleteGrid);}catch(const std::runtime_error&){failed=true;}ck(failed,"incomplete lattice rejected");
 p.mix=0;f=fxSpec(p,d.bounds);RoughPlan identity;ck(!identity.build(s,S,D,f,d.bounds,serial),"Mix0 fallback");
 printf("ROUGH CACHE EXACT %d checks / 0 fail\n",checks);return 0;
 }catch(...){return 1;}
}

