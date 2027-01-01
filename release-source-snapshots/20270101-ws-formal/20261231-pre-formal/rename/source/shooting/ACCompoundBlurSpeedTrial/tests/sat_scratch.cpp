#include "map_host.h"
#include <cstdio>
#include <thread>
using namespace anf;
int main(){
 int pass=0;auto ck=[&](bool q,const char*n){if(!q){printf("FAIL %s\n",n);throw std::runtime_error(n);}pass++;};
 try{
 const size_t n=1921ull*1081;
 clearCpuSatPool();auto a=leaseSat(n);DSum*q=a.get();auto b=leaseSat(n);ck(q!=b.get(),"exclusive simultaneous leases");a.reset();auto c=leaseSat(n);ck(q==c.get(),"FHD same shape reuse");b.reset();c.reset();clearCpuSatPool();ck(!cpuSatPool().cached,"clear pool");
 std::vector<Pixel> pix(1920ull*1080,Pixel{.25f,.5f,1.f,.5f});Image im;im.data=(char*)pix.data();im.bounds=im.rod={0,0,1920,1080};im.rowBytes=1920*16;im.association=Association::Premul;im.par=im.scaleX=im.scaleY=1;
 {auto s=makeSat(im);ck(s[n-1].r==double(pix.size())*.25&&s[n-1].a==double(pix.size())*.5,"complete first image");}
 std::fill(pix.begin(),pix.end(),Pixel{.125f,-.25f,.875f,.25f});
 {auto s=makeSat(im);ck(s[n-1].r==double(pix.size())*.125&&s[n-1].g==-double(pix.size())*.25&&s[n-1].a==double(pix.size())*.25,"overwrite every pixel after lease");}
 for(int phase:{0,1}){int call=0;bool failed=false;Parallel p=[&](int a,int b,const Rows&job){if(call++==phase)job(a,(a+b)/2);else job(a,b);};try{auto s=makeSat(im,p);}catch(const std::runtime_error&){failed=true;}ck(failed,phase==0?"incomplete rows rejected":"incomplete columns rejected");}
 {auto s=makeSat(im);ck(s[n-1].r==double(pix.size())*.125&&s[n-1].a==double(pix.size())*.25,"complete after interrupted frame");}
 clearCpuSatPool();ck(!cpuSatPool().cached,"unload cleanup semantics");
 printf("SAT SCRATCH %d checks / 0 fails\n",pass);return 0;
 }catch(...){return 1;}
}
