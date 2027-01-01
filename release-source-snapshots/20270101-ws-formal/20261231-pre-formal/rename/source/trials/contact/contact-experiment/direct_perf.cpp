#include "cel_blur_contact_buffer.h"
#include "animecomp/blur_morph.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace animecomp;
namespace io=animecomp::celblur_io;
static void frame(ImageRGBA& im,int w,int h,bool flat) {
 im=ImageRGBA(w,h,AlphaMode::Premultiplied);
 for(int y=0;y<h;++y){
   const double l1=w*.34+w*.036*std::sin(y*.012),l2=w*.57+w*.031*std::sin(y*.014);
   for(int x=0;x<w;++x){
     const double xx=(x-w*.48)/(w*.44),yy=(y-h*.50)/(h*.43);
     if(xx*xx+yy*yy>1)continue;
     RGBA p=x<l1||flat?RGBA{.75f,.55f,.34f,1}:x<l2?RGBA{.44f,.28f,.16f,1}:RGBA{.27f,.19f,.15f,1};
     if(y>=int(h*.49)&&y<int(h*.51)&&x>=int(w*.44)&&x<int(w*.56))p=RGBA{};
     im.set(x,y,p);
   }
 }
}
static uint64_t hash(const float* p,size_t count) {
 uint64_t h=1469598103934665603ULL;
 for(size_t i=0;i<count;++i){uint32_t v;std::memcpy(&v,p+i,4);h^=v;h*=1099511628211ULL;}
 return h;
}
int main(){
 std::cout<<"width,height,radius,scene,path,median_ms,min_ms,max_ms,hash\n";
 for(auto dims:{std::array<int,2>{1920,1080},std::array<int,2>{3840,2160}}) {
   int w=dims[0],h=dims[1];const io::Rect b{0,0,w,h};
   for(bool flat:{false,true}) {
    ImageRGBA source,dst,in,out;
    frame(source,w,h,flat);
    std::vector<float> raw_out(source.data.size());
    for(int r:{4,16,32,64,100}){
      if(flat&&r!=16)continue;
      CelBlurParams p;p.radius=float(r);
      for(bool host:{false,true}){
        auto run=[&](){
          if(!host) {render_cel_blur_contact(source,dst,p);return;}
          const char* src=reinterpret_cast<const char*>(source.data.data());
          char* target=reinterpret_cast<char*>(raw_out.data());
#ifdef V12_REFERENCE
          if(!io::read(src,w*16,b,io::Depth::F32,true,in))throw std::runtime_error("read");
          render_cel_blur_contact(in,out,p);
          if(!io::write(target,w*16,b,io::Depth::F32,true,b,b,out))throw std::runtime_error("write");
#else
          if(!render_cel_blur_contact_float_host(src,w*16,AlphaMode::Premultiplied,target,w*16,w,h,p))
              throw std::runtime_error("direct view refused");
#endif
        };
        run();run();std::vector<double> ts;
        for(int i=0;i<7;++i){
          auto t0=std::chrono::steady_clock::now();run();
          ts.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count());
        }
        std::sort(ts.begin(),ts.end());
        uint64_t hv=host?hash(raw_out.data(),raw_out.size()):hash(dst.data.data(),dst.data.size());
        std::cout<<w<<","<<h<<","<<r<<","<<(flat?"flat":"three_shades")<<","<<(host?"packed_float_host":"core_reuse")
                 <<","<<std::fixed<<std::setprecision(3)<<ts[ts.size()/2]<<","<<ts.front()<<","<<ts.back()<<","<<std::hex<<hv<<std::dec<<"\n";
      }
    }
   }
 }
}
