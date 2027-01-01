#include "light_core.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <string>
#include <cmath>
int main(int argc,char**argv){
 if(argc!=3)return 2;
 const int W=std::string(argv[1])=="bench"?1920:814,H=std::string(argv[1])=="bench"?1080:512;
 const int N=std::string(argv[1])=="bench"?48:72;
 const bool bench=std::string(argv[1])=="bench", comparison=!bench;
 const acl::Canvas c{0,0,double(W),double(H),1,1,1};
 acl::Controls p; if(!bench){p.speed=0.;p.drift=0.; if(std::string(argv[1])=="fixed")p.angleDrift=0.;} std::vector<acl::RGBA> out(size_t(W)*H);
 std::vector<double> times;
 auto f=bench?nullptr:std::fopen(argv[2],"wb");if(!bench&&!f)return 3;
 std::vector<unsigned char> rgb(size_t(W)*H*3);
 for(int i=0;i<N;i++){
  const auto start=std::chrono::steady_clock::now();std::fill(out.begin(),out.end(),acl::RGBA{});
  const bool ok=acl::draw(c,{0,0,W,H},p,i/30.,[&](int x,int y,float a){
    auto&v=out[size_t(y)*W+x];v=acl::over({a*p.color.r*float(p.strength),a*p.color.g*float(p.strength),a*p.color.b*float(p.strength),a},v,false);
  },[]{return false;});
  if(!ok)return 4;
  const auto end=std::chrono::steady_clock::now();times.push_back(std::chrono::duration<double,std::milli>(end-start).count());
  if(!bench){
   for(int y=0;y<H;y++)for(int x=0;x<W;x++){
    auto o=out[size_t(H-y-1)*W+x];const float xx=float(x)/float(W), yy=float(y)/float(H);
    const auto u=size_t(y*W+x)*3;
    // Unrelated generated color field to inspect readability / alpha; no reference plate baked in.
    float g=comparison?.017f+.095f*std::exp(-2.8f*((1.f-xx)*(1.f-xx)+yy*yy)):0.f;
    if(comparison&&((x>W*.34&&x<W*.67&&y>H*.59&&y<H*.62)||
       (x>W*.39&&x<W*.40&&y>H*.60&&y<H*.81)||(x>W*.63&&x<W*.64&&y>H*.60&&y<H*.79)))g*=.2f;
    const auto tone=[](float q){return static_cast<unsigned char>(std::lround(255.f*std::sqrt(std::clamp(q,0.f,1.f))));};
    const float b=1.f-o.a;
    rgb[u]=tone(o.r+g*.63f*b);rgb[u+1]=tone(o.g+g*.93f*b);rgb[u+2]=tone(o.b+g*.80f*b);
   }
   if(fwrite(rgb.data(),1,rgb.size(),f)!=rgb.size())return 5;
  }
 }
 if(f)fclose(f);
 std::sort(times.begin()+1,times.end());
 printf("%dx%d %d frames, warm median %.3f ms, warm p95 %.3f ms, includes clearing linear RGBA output\n",W,H,N,times[N/2],times[(N*95)/100]);
}

