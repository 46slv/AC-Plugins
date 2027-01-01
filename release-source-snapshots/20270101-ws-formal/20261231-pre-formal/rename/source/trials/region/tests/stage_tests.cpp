#include "ac_cuda_stage.h"
#include <algorithm>
#include <cstdio>
#include <vector>
#include <cstring>
#include <random>
#include <functional>
using ac::stage::download_packed;using ac::stage::upload_rows;
using B=unsigned char;
static int checks=0,fails=0;
void ck(bool b,const char* t){++checks;if(!b){++fails;std::printf("FAIL %s\n",t);}}
struct Layout{int rows,width,stride;std::vector<B> bytes;Layout(int r,int w,int s):rows(r),width(w),stride(s),bytes(size_t(r)*size_t(s<0?-s:s),0xcd){}
 B* zero(){return bytes.data()+(stride<0?(rows-1)*(-stride):0);}
 B* row(int y){return zero()+std::ptrdiff_t(y)*stride;}
};
struct Copy {int calls=0;std::size_t bytes=0;int failAt=0;bool operator()(void* a,const void* b,size_t n){++calls;bytes+=n;if(calls==failAt)return false;std::memmove(a,b,n);return true;}};
int main(){
 std::vector<B> rev;
 for(int w:{1,16,37,128})for(int h:{1,2,7,19})for(int pad:{0,13})for(int sign:{-1,1}){
  const int s=(w+pad)*sign;Layout d(h,w,s);for(int y=0;y<h;++y)for(int x=0;x<w;++x)d.row(y)[x]=B((x+13*y)%251);
  const auto original=d.bytes;std::vector<B> host(size_t(w)*h);Copy c;
  ck(download_packed(host.data(),d.zero(),s,w,h,std::ref(c)),"download valid");
  bool same=true;for(int y=0;y<h;++y)if(std::memcmp(host.data()+size_t(y)*w,d.row(y),w))same=false;
  ck(same,"logical row parity");ck(d.bytes==original,"download device source preserved");ck(c.bytes==size_t(w)*h,"same transfer byte count");ck(c.calls==(pad?h:1),"packed signs only one call");
  if(h>1&&pad)c.calls=0,c.failAt=2,ck(!download_packed(host.data(),d.zero(),s,w,h,std::ref(c))&&c.calls==2,"fail stops download");
  // Prepare full packed host and copy to either sign or padded destination.
  for(size_t i=0;i<host.size();++i)host[i]=B((i+37)%251);
  auto snapshot=host;Layout out(h,w,s);Copy u;
  ck(upload_rows(out.zero(),s,host.data(),w,w,h,rev,std::ref(u)),"upload valid");
  same=true;bool sentinel=true;for(int y=0;y<h;++y){if(std::memcmp(host.data()+size_t(y)*w,out.row(y),w))same=false;for(int x=w;x<w+pad;++x)if(out.row(y)[x]!=0xcd)sentinel=false;}
  ck(same&&sentinel,"upload logical parity & padding");ck(host==snapshot,"upload preserves host source");ck(u.bytes==size_t(w)*h&&u.calls==(pad?h:1),"upload call count");
 }
 // Partial-width, partial-height and negative layout. Whole source is first
 // staged even when source and destination aliases, exactly as adapter does.
 for(int sign:{-1,1})for(int pad:{0,8}){
  Layout d(10,64,(64+pad)*sign);for(int y=0;y<10;++y)for(int x=0;x<64;++x)d.row(y)[x]=B((x+17*y)%251);
  auto old=d.bytes;std::vector<B> host(640);Copy c;
  ck(download_packed(host.data(),d.zero(),d.stride,64,10,std::ref(c)),"alias stage input");
  auto input=host;std::vector<B> processed=host;for(int y=2;y<8;++y)for(int x=10;x<40;++x)processed[y*64+x]=5;
  Copy u;ck(upload_rows(d.row(2)+10,d.stride,processed.data()+2*64+10,64,30,6,rev,std::ref(u)),"partial aliased ROI upload");
  bool good=true;for(int y=0;y<10;++y)for(int x=0;x<64+pad;++x){
   if(x>=10&&x<40&&y>=2&&y<8){if(d.row(y)[x]!=5)good=false;}
   else {size_t off=size_t(d.row(y)-d.bytes.data())+x;if(d.row(y)[x]!=old[off])good=false;}
  }
  ck(good,"ROI bytes exact and outside unchanged");ck(host==input,"input snapshot not mutated");ck(u.calls==6,"partial width uses rows");
 }
 // Full-width subset y-only can be one transfer even though y origin differs.
 Layout d(12,64,64);std::vector<B> host(12*64,42);Copy u;
 ck(upload_rows(d.row(3),64,host.data()+1*64,64,64,4,rev,std::ref(u))&&u.calls==1,"full width partial height merged");
 ck(d.row(2)[0]==0xcd&&d.row(3)[0]==42&&d.row(6)[63]==42&&d.row(7)[0]==0xcd,"subset sentinels retained");
 Copy invalid;ck(!download_packed(host.data(),d.zero(),31,64,3,std::ref(invalid))&&invalid.calls==0,"bad stride rejected");ck(!upload_rows(d.zero(),64,host.data(),31,64,2,rev,std::ref(invalid))&&invalid.calls==0,"bad host stride rejected");
 // Direct negative both sides; no reversal scratch needed.
 Layout ns(5,16,-16),nd(5,16,-16);for(int y=0;y<5;++y)for(int x=0;x<16;++x)ns.row(y)[x]=B(10*y+x);
 Copy b;ck(upload_rows(nd.zero(),-16,ns.zero(),-16,16,5,rev,std::ref(b))&&b.calls==1&&ns.bytes==nd.bytes,"same packed negative signs one transfer");
 ck(!ac::stage::valid_layout(std::numeric_limits<std::ptrdiff_t>::max(),16,2),"row span overflow rejected");
 std::printf("Stage tests checks=%d failures=%d\n",checks,fails);return fails?1:0;
}
