#pragma once
#ifdef __CUDACC__
#define GS __device__ __forceinline__
#else
#include <cmath>
#define GS inline
#endif
GS float gsMax(float a,float b){return a>b?a:b;}
GS float gsMin(float a,float b){return a<b?a:b;}
GS float gsSat(float a){return gsMax(0.f,gsMin(1.f,a));}
GS bool gsFinite(float a){return a>=-3.402823466e38f&&a<=3.402823466e38f;}
GS bool gsContains(const ImgSpec&i,int x,int y){return x>=i.x1&&x<i.x2&&y>=i.y1&&y<i.y2&&x>=i.rodx1&&x<i.rodx2&&y>=i.rody1&&y<i.rody2;}
GS Pixel gsRaw(const char*src,const ImgSpec&i,int x,int y){if(!gsContains(i,x,y))return {0,0,0,0};return *reinterpret_cast<const Pixel*>(src+(long long)(y-i.y1)*i.stride+(long long)(x-i.x1)*16);}
GS float gsAlpha(const char*src,const ImgSpec&i,int x,int y){if(!gsContains(i,x,y))return 0.f;if(i.assoc==2)return 1.f;float a=gsRaw(src,i,x,y).a;return gsFinite(a)?gsSat(a):0.f;}
GS float gsLerp(float a,float b,float t){return a+(b-a)*t;}
GS float gsBilinear(const char*src,const ImgSpec&i,double px,double py){
 if(px<i.rodx1-1.||px>i.rodx2||py<i.rody1-1.||py>i.rody2||!(px>=-1e9&&px<=1e9&&py>=-1e9&&py<=1e9))return 0.f;
 int x=(int)floor(px),y=(int)floor(py);float fx=(float)(px-x),fy=(float)(py-y);
 return gsLerp(gsLerp(gsAlpha(src,i,x,y),gsAlpha(src,i,x+1,y),fx),gsLerp(gsAlpha(src,i,x,y+1),gsAlpha(src,i,x+1,y+1),fx),fy);
}
GS double gsTaper(const Projection&p,double v){double t=v/p.refH;t=t<0?0:t>1?1:t;return p.width*(1.+(p.tip-1.)*t);}
GS float gsAt(const char*src,const ImgSpec&i,const ImgSpec&o,const Projection&p,double x,double y){
 double X=x*o.par/o.sx-p.px,Y=y/o.sy-p.py;
 double v=Y/(p.dy*p.length);double u=(X-p.dx*p.length*v-p.skew*v)/gsTaper(p,v);
 return gsBilinear(src,i,(p.px+u)*i.sx/i.par-.5,(p.py+v)*i.sy-.5);
}
GS float gsProject(const char*src,const ImgSpec&i,const ImgSpec&o,const Projection&p,int x,int y){
 if(p.length<=0)return 0.f;
 if(p.samples<=1)return gsAt(src,i,o,p,x+.5,y+.5);
 float sum=0;for(int j=0;j<p.samples;j++)for(int k=0;k<p.samples;k++)sum+=gsAt(src,i,o,p,x+(k+.5)/p.samples,y+(j+.5)/p.samples);
 return gsSat(sum/(float)(p.samples*p.samples));
}
GS Pixel gsPM(Pixel a,int assoc,bool present){if(!present)return {0,0,0,0};a.a=assoc==2?1.f:(gsFinite(a.a)?gsSat(a.a):0.f);if(a.a<=0)return {0,0,0,0};if(assoc==1){a.r*=a.a;a.g*=a.a;a.b*=a.a;}return a;}
GS Pixel gsStored(Pixel a,int assoc){if(a.a<=0)return {0,0,0,0};if(assoc==1){a.r/=a.a;a.g/=a.a;a.b/=a.a;}if(assoc==2)a.a=1;return a;}
GS void gsOutput(const char*src,char*dst,const ImgSpec&i,const ImgSpec&o,const OutputSpec&f,float coverage,int x,int y){
 Pixel raw=gsRaw(src,i,x,y);bool present=gsContains(i,x,y);Pixel*dest=reinterpret_cast<Pixel*>(dst+(long long)(y-o.y1)*o.stride+(long long)(x-o.x1)*16);
 if(f.identity){*dest=(i.assoc==o.assoc&&present)?raw:gsStored(gsPM(raw,i.assoc,present),o.assoc);return;}
 float a=gsSat(coverage)*f.opacity;Pixel shadow{f.cr*a,f.cg*a,f.cb*a,a};if(f.shadowOnly){*dest=gsStored(shadow,o.assoc);return;}
 Pixel b=gsPM(raw,i.assoc,present);if(b.a>=1.f&&i.assoc==o.assoc&&present){*dest=raw;return;}
 float rem=1.f-b.a;*dest=gsStored({b.r+shadow.r*rem,b.g+shadow.g*rem,b.b+shadow.b*rem,gsSat(b.a+a*rem)},o.assoc);
}
#undef GS
