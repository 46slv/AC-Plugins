#include "cel_blur_contact_buffer.h"
#include "animecomp/blur_morph.h"
#include <cassert>
#include <iostream>
#include <vector>
#include <cmath>
using namespace animecomp;
namespace io=animecomp::celblur_io;
int main(){
    int count=0;
    auto check=[&](bool v,const char* tag){if(!v){std::cerr<<"FAIL "<<tag<<"\n";std::exit(1);}++count;std::cout<<"PASS "<<tag<<"\n";};
    // Absolute, negative origin, signed stride, padded rows and partial writes.
    io::Rect sb{-3,7,1,10},rw{-2,8,0,10};
    const int stride=80;
    std::vector<char> buf(stride*3,0x33),dst(stride*3,0x77);
    char* base=buf.data()+stride*2;
    for(int y=0;y<3;++y)for(int x=0;x<4;++x) {
        float a=x==0?0.f:x==1?0.25f:1.f;
        io::store_pixel(base-y*stride+x*16,io::Depth::F32,{-.1f*a,2.4f*a,.5f*a,a},true);
    }
    ImageRGBA img;
    check(io::read(base,-stride,sb,io::Depth::F32,true,img),"negative_stride_input");
    check(img.get(1,1).a==.25f&&img.get(2,1).r==-.1f&&img.get(2,1).g==2.4f,"float_HDR_signed_read");
    check(img.get(0,0).a==0.f&&img.get(0,0).g==0.f,"zero_alpha_hygiene");
    ImageRGBA out;CelBlurParams p;p.radius=15;
    render_cel_blur_contact(img,out,p);
    check(out.data==img.data,"flat_with_alpha_unchanged");
    check(io::write(dst.data()+2*stride,-stride,sb,io::Depth::F32,true,rw,sb,out),"negative_stride_partial_write");
    bool guard=true,values=true;
    for(int y=0;y<3;++y)for(int x=0;x<stride;++x) {
        bool inside=y<2&&x>=16&&x<48;
        if(!inside&&dst[y*stride+x]!=0x77)guard=false;
    }
    check(guard,"padding_and_unrequested_pixels_untouched");
    ImageRGBA dstimg;io::read(dst.data()+2*stride,-stride,sb,io::Depth::F32,true,dstimg);
    for(int y=1;y<3;++y)for(int x=1;x<3;++x) {
        auto a=img.get(x,y),b=dstimg.get(x,y);
        values&=a.r==b.r&&a.g==b.g&&a.b==b.b&&a.a==b.a;
    }
    check(values,"partial_values_exact");
    char pixel[16];
    io::store_pixel(pixel,io::Depth::F32,{-2e-10f,2.4e-10f,1e-10f,1e-10f},false);
    auto tiny=io::load_pixel(pixel,io::Depth::F32);
    check(tiny.a==1e-10f&&std::abs(tiny.r+2)<1e-6f&&std::abs(tiny.g-2.4f)<1e-6f,"straight_float_tiny_alpha");
    for(auto d:{io::Depth::U8,io::Depth::U16}) {
        io::store_pixel(pixel,d,{-0.2f,1.5f,.25f,.5f},true);
        auto c=io::load_pixel(pixel,d);
        check(c.r==0.f&&c.g==1.f&&std::abs(c.a-.5f)<.003f&&std::abs(c.b-.25f)<.003f,"integer_quantize");
        io::store_pixel(pixel,d,{.8f,.9f,1.f,1e-10f},true);
        c=io::load_pixel(pixel,d);
        check(c.a==0.f&&c.r==0.f&&c.g==0.f&&c.b==0.f,"integer_zero_alpha");
    }
    check(!io::read(base,8,sb,io::Depth::F32,true,dstimg),"short_stride_rejected");
    check(!io::write(dst.data(),stride,sb,io::Depth::F32,true,{-4,7,0,9},sb,out),"out_of_bounds_window_rejected");
    std::cout<<"PASS "<<count<<"/"<<count<<"\n";
}
