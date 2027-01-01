#pragma once
#ifdef __CUDACC__
#define SP __device__ __forceinline__
#else
#include <cmath>
#define SP inline
#endif
struct SparkPixel{float r,g,b,a;};
SP float spmin(float a,float b){return a<b?a:b;}
SP float spmax(float a,float b){return a>b?a:b;}
SP float spabs(float a){return a<0?-a:a;}
SP float spsat(float a){return spmax(0.f,spmin(1.f,a));}
SP float spsmooth(float t){t=spsat(t);return t*t*(3.f-2.f*t);}
SP bool spfinite(float x){return x<=3.402823466e38f&&x>=-3.402823466e38f;}
SP bool spContains(const ImgSpec&i,int x,int y){return x>=i.x1&&y>=i.y1&&x<i.x2&&y<i.y2&&x>=i.rodx1&&y>=i.rody1&&x<i.rodx2&&y<i.rody2;}
SP SparkPixel spRaw(const char*p,const ImgSpec&i,int x,int y){if(!spContains(i,x,y))return {0,0,0,0};return *reinterpret_cast<const SparkPixel*>(p+(long long)(y-i.y1)*i.stride+(long long)(x-i.x1)*16);}
SP SparkPixel spPM(SparkPixel z,int association){
 z.a=association==2?1.f:(spfinite(z.a)?spsat(z.a):0.f);
 if(z.a<=0)return {0,0,0,0};
 if(!spfinite(z.r))z.r=0;if(!spfinite(z.g))z.g=0;if(!spfinite(z.b))z.b=0;
 if(association==1){z.r*=z.a;z.g*=z.a;z.b*=z.a;}return z;
}
SP SparkPixel spStored(SparkPixel z,int association){
 if(association==2){z.a=1;return z;}if(z.a<=0)return {0,0,0,0};
 if(association==1){z.r/=z.a;z.g/=z.a;z.b/=z.a;}return z;
}
SP float spRay(float along,float perpendicular,float core,float length,float width){
 if(length<=0.f)return 0.f;
 float u=spmax(0.f,(spabs(along)-core)/length);
 if(u>=1.f)return 0.f;
 float taper=1.f-u;
 float w=width*(.48f+.52f*taper);
 return taper*taper*spsmooth(1.f-spabs(perpendicular)/w);
}
SP void spAt(const char*src,char*dst,const ImgSpec&i,const ImgSpec&o,const RenderSpec&f,
 const Seed*seeds,const unsigned*offsets,const unsigned*indices,int x,int y){
 if(x<f.x1||x>=f.x2||y<f.y1||y>=f.y2)return;
 auto raw=spRaw(src,i,x,y);
 const int tileX=(x-f.x1)/f.tile,tileY=(y-f.y1)/f.tile;
 unsigned a=offsets[tileY*f.cols+tileX],b=offsets[tileY*f.cols+tileX+1];
 float rr=0,gg=0,bb=0;
 if(f.mix>0.f&&b>a){
   float cx=float((double(x)+.5)*o.par/o.sx),cy=float((double(y)+.5)/o.sy);
   for(unsigned j=a;j<b;++j){
     Seed z=seeds[indices[j]];float dx=cx-z.cx,dy=cy-z.cy;
     float rad=sqrtf(dx*dx+dy*dy);
     float edge=spmax(z.major,z.minor)+z.core+z.width;
     if(rad>spmax(edge,z.halo))continue;
     float u=f.c*dx+f.s*dy,v=-f.s*dx+f.c*dy;
     // Smoothly suppress star center to retain the input highlight itself.
     float core=spsmooth((rad-z.core*.62f)/spmax(.65f,z.core*.65f));
     float arms=spRay(u,v,z.core,z.major,z.width)+spRay(v,u,z.core,z.minor,z.width*.88f);
     float halo=spmax(0.f,1.f-rad/spmax(.01f,z.halo));
     float weight=core*z.strength*(arms+f.haloAmount*halo*halo*halo)*f.mix;
     rr+=weight*z.cr;gg+=weight*z.cg;bb+=weight*z.cb;
   }
 }
 auto* p=reinterpret_cast<SparkPixel*>(dst+(long long)(y-o.y1)*o.stride+(long long)(x-o.x1)*16);
 if(rr==0.f&&gg==0.f&&bb==0.f){
   if(i.assoc==o.assoc&&spContains(i,x,y)){*p=raw;return;}
   *p=spStored(spPM(raw,i.assoc),o.assoc);return;
 }
 SparkPixel base=spPM(raw,i.assoc);
 // Glow creates associated coverage in previously transparent space.
 // Existing covered RGB/HDR values are not clipped. The smooth finite
 // coverage roll-off prevents an opaque dark fringe around the emission.
 float emission=spmax(rr,spmax(gg,bb));float ga=emission/(1.f+emission);
 SparkPixel q={base.r+rr,base.g+gg,base.b+bb,base.a+(1.f-base.a)*ga};
 *p=spStored(q,o.assoc);
}
#undef SP
