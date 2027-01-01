#include "cel_blur_contact_buffer.h"
#include "animecomp/blur_morph.h"
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include <cmath>
using namespace animecomp;
namespace io=animecomp::celblur_io;
int main(){
 int count=0;auto check=[&](bool v,const char* tag){if(!v){std::cerr<<"FAIL "<<tag<<"\n";std::exit(1);}++count;std::cout<<"PASS "<<tag<<"\n";};
 const int w=257,h=283,rb=w*16+32;
 const io::Rect source{-33,19,-33+w,19+h},window{-23,22,-33+w-7,19+h-5};
 const io::Rect full=source;
 std::vector<char> raw(size_t(rb)*h,0x5a);
 ImageRGBA old_in,new_in,old_out,new_out,repeat;
 CelBlurParams p;p.radius=32;
 for(bool premul:{true,false})for(int sign:{1,-1}) {
   char* base=raw.data()+(sign<0?size_t(rb)*(h-1):0);
   for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
     float c[4]={.85f,.62f,.39f,1.f};
     if(x>90){c[0]=.48f;c[1]=.3f;c[2]=.18f;}
     if(x>110){c[0]=.27f;c[1]=.19f;c[2]=.15f;}
     if(x<2||x>=w-1||y<3||y>=h-2)c[3]=0.f;
     if(x==4)c[3]=.1f;
     if(x==7){c[0]=-.25f;c[1]=2.4f;c[3]=.8f;}
     if(x==8){c[0]=std::numeric_limits<float>::quiet_NaN();c[1]=std::numeric_limits<float>::infinity();c[3]=.3f;}
     if(x==10)c[3]=std::numeric_limits<float>::infinity();
     if(x==11){c[0]=-2;c[1]=3;c[3]=1e-10f;}
     if(premul&&std::isfinite(c[3]))for(int j=0;j<3;++j)c[j]*=c[3];
     std::memcpy(base+std::ptrdiff_t(y)*rb*sign+x*16,c,sizeof(c));
   }
   check(io::read(base,rb*sign,source,io::Depth::F32,premul,old_in),"reference_input");
   check(io::read_float_raw(base,rb*sign,source,premul,new_in),"raw_input");
   render_cel_blur_contact(old_in,old_out,p);render_cel_blur_contact(new_in,new_out,p);
   check(old_out.data.size()==new_out.data.size()&&std::memcmp(old_out.data.data(),new_out.data.data(),old_out.data.size()*4)==0,"raw_core_bit_exact");
   for(io::Rect win:{window,full}) {
     std::vector<char>d1(size_t(rb)*h,0x77),d2=d1;
     char* a=d1.data()+(sign<0?size_t(rb)*(h-1):0);
     char* b=d2.data()+(sign<0?size_t(rb)*(h-1):0);
     check(io::write(a,rb*sign,full,io::Depth::F32,true,win,source,old_out),"reference_write");
     check(io::write_float_premul(b,rb*sign,full,win,source,new_out),"raw_write");
     check(d1==d2,"exact_bytes_and_guard_padding");
   }
   std::vector<char> direct(size_t(rb)*h,0x77),expected=direct;
   char* db=direct.data()+(sign<0?size_t(rb)*(h-1):0);
   char* eb=expected.data()+(sign<0?size_t(rb)*(h-1):0);
   check(io::write(eb,rb*sign,full,io::Depth::F32,true,full,source,old_out),"direct_reference_write");
   check(render_cel_blur_contact_float_host(base,rb*sign,premul?AlphaMode::Premultiplied:AlphaMode::Straight,db,rb*sign,w,h,p),"direct_float_host");
   check(direct==expected,"direct_exact_bytes_and_padding");
   auto before=raw;
   check(!render_cel_blur_contact_float_host(base,rb*sign,premul?AlphaMode::Premultiplied:AlphaMode::Straight,base,rb*sign,w,h,p)&&raw==before,"direct_overlap_refused_without_write");
   render_cel_blur_contact(new_in,repeat,p);
   const float* stable=repeat.data.data();
   render_cel_blur_contact(new_in,repeat,p);
   check(stable==repeat.data.data()&&repeat.data==new_out.data,"reuse_output");
   ImageRGBA aliased=new_in;render_cel_blur_contact(aliased,aliased,p);
   check(aliased.data==new_out.data,"inplace_alias");
 }
 std::vector<char> packed(size_t(w)*h*16);
 for(int y=0;y<h;++y)std::memcpy(packed.data()+size_t(y)*w*16,raw.data()+size_t(y)*rb,w*16);
 check(io::read_float_raw(packed.data(),w*16,source,true,new_in),"packed_read");
 check(io::read(packed.data(),w*16,source,io::Depth::F32,true,old_in),"packed_reference");
 render_cel_blur_contact(old_in,old_out,p);render_cel_blur_contact(new_in,new_out,p);
 check(old_out.data==new_out.data,"packed_source_equal");
 auto a=packed,b=packed;
 check(io::write(a.data(),w*16,full,io::Depth::F32,true,full,source,old_out),"packed_reference_write");
 check(io::write_float_premul(b.data(),w*16,full,full,source,new_out),"packed_fast_write");
 check(a==b,"packed_destination_equal");
 check(!io::read_float_raw(raw.data(),8,source,true,new_in),"invalid_stride_refused");
 check(!io::write_float_premul(b.data(),w*16,full,{-100,2,0,5},source,new_out),"invalid_roi_refused");
 std::vector<char> unaligned_src(packed.size()+1),unaligned_dst(packed.size()+1,0x55);
 std::memcpy(unaligned_src.data()+1,packed.data(),packed.size());
 check(render_cel_blur_contact_float_host(unaligned_src.data()+1,w*16,AlphaMode::Premultiplied,unaligned_dst.data()+1,w*16,w,h,p),"direct_unaligned");
 check(unaligned_dst[0]==0x55&&std::memcmp(unaligned_dst.data()+1,a.data(),a.size())==0,"direct_unaligned_exact");
 check(!render_cel_blur_contact_float_host(unaligned_src.data()+1,8,AlphaMode::Premultiplied,unaligned_dst.data()+1,w*16,w,h,p),"direct_invalid_stride_refused");
 std::vector<char> overlap(packed.size()+16);
 std::memcpy(overlap.data(),packed.data(),packed.size());auto orig=overlap;
 check(!render_cel_blur_contact_float_host(overlap.data(),w*16,AlphaMode::Premultiplied,overlap.data()+16,w*16,w,h,p)&&orig==overlap,"direct_offset_overlap_refused");
 std::cout<<"PASS "<<count<<"/"<<count<<"\n";
}
