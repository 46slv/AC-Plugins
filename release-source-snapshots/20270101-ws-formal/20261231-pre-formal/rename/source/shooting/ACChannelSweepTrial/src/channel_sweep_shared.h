#pragma once
// Shared original PMA/coordinate helpers for routing and moving light.
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define FX_INLINE __device__ __forceinline__
#else
#include <cmath>
#define FX_INLINE inline
using std::floor;using std::isfinite;
#endif
struct FPixel{float r,g,b,a;};
FX_INLINE double dc(double v,double l,double h){return v<l?l:v>h?h:v;}
FX_INLINE float fc(float v,float l,float h){return v<l?l:v>h?h:v;}
FX_INLINE float finiteF(float v){return isfinite(v)?v:0.f;}
FX_INLINE float satF(float v){return fc(finiteF(v),0.f,1.f);}
FX_INLINE float lf(float a,float b,float t){return a+(b-a)*t;}
FX_INLINE FPixel lp(FPixel a,FPixel b,float t){return {lf(a.r,b.r,t),lf(a.g,b.g,t),lf(a.b,b.b,t),lf(a.a,b.a,t)};}
FX_INLINE float sm(float v){return v*v*(3.f-2.f*v);}
FX_INLINE bool inside(ImgSpec i,int x,int y){return x>=i.rodx1&&x<i.rodx2&&y>=i.rody1&&y<i.rody2&&x>=i.x1&&x<i.x2&&y>=i.y1&&y<i.y2;}
FX_INLINE const float* addr(const char*p,ImgSpec i,int x,int y){return reinterpret_cast<const float*>(p+(long long)(y-i.y1)*i.stride+16ll*(x-i.x1));}
FX_INLINE FPixel raw(const char*p,ImgSpec i,int x,int y){if(!inside(i,x,y))return {};const float*q=addr(p,i,x,y);return{q[0],q[1],q[2],q[3]};}
FX_INLINE FPixel associated(FPixel p,int a){p.a=a==2?1.f:satF(p.a);if(p.a<=0)return{};p.r=finiteF(p.r);p.g=finiteF(p.g);p.b=finiteF(p.b);if(a==1){p.r*=p.a;p.g*=p.a;p.b*=p.a;}return p;}
FX_INLINE void writeRaw(char*p,ImgSpec i,int x,int y,FPixel v){float*q=reinterpret_cast<float*>(p+(long long)(y-i.y1)*i.stride+16ll*(x-i.x1));q[0]=v.r;q[1]=v.g;q[2]=v.b;q[3]=v.a;}
FX_INLINE void writePM(char*p,ImgSpec i,int x,int y,FPixel v){
 v.a=satF(v.a);if(v.a==0){v.r=v.g=v.b=0;}else if(i.assoc==1){v.r/=v.a;v.g/=v.a;v.b/=v.a;}
 v.r=finiteF(v.r);v.g=finiteF(v.g);v.b=finiteF(v.b);if(i.assoc==2)v.a=1;writeRaw(p,i,x,y,v);
}
FX_INLINE int wrapF(int a,int n){int t=a%n;return t<0?t+n:t;}
FX_INLINE int remapF(int a,int lo,int hi,int mode){int n=hi-lo;if(mode==0)return a<lo?lo:a>=hi?hi-1:a;
 if(mode==1)return lo+wrapF(a-lo,n);int v=wrapF(a-lo,n*2);return lo+(v<n?v:2*n-1-v);}
FX_INLINE FPixel pix(const char*p,ImgSpec i,int x,int y,int mx,int my){
 return associated(raw(p,i,remapF(x,i.rodx1,i.rodx2,mx),remapF(y,i.rody1,i.rody2,my)),i.assoc);
}
FX_INLINE float alpha(const char*p,ImgSpec i,int x,int y,int frame){
 if(frame==0){x=remapF(x,i.rodx1,i.rodx2,0);y=remapF(y,i.rody1,i.rody2,0);}
 if(!inside(i,x,y))return 0;
 return i.assoc==2?1.f:satF(addr(p,i,x,y)[3]);
}
FX_INLINE float alphaLerp(const char*p,ImgSpec i,double x,double y,int frame){
 int ix=(int)floor(x),iy=(int)floor(y);float ax=(float)(x-ix),ay=(float)(y-iy);
 return lf(lf(alpha(p,i,ix,iy,frame),alpha(p,i,ix+1,iy,frame),ax),lf(alpha(p,i,ix,iy+1,frame),alpha(p,i,ix+1,iy+1,frame),ax),ay);
}
FX_INLINE double srcX(ImgSpec i,double c){return c*i.sx/i.par-.5;}
FX_INLINE double srcY(ImgSpec i,double c){return c*i.sy-.5;}
FX_INLINE double canX(ImgSpec i,int x){return (x+.5)*i.par/i.sx;}
FX_INLINE double canY(ImgSpec i,int y){return (y+.5)/i.sy;}
FX_INLINE bool sameGeom(ImgSpec a,ImgSpec b){return a.par==b.par&&a.sx==b.sx&&a.sy==b.sy;}
FX_INLINE FPixel transparentSample(const char*p,ImgSpec i,double x,double y){
 int ix=(int)floor(x),iy=(int)floor(y);float a=(float)(x-ix),b=(float)(y-iy);
 return lp(lp(associated(raw(p,i,ix,iy),i.assoc),associated(raw(p,i,ix+1,iy),i.assoc),a),
 lp(associated(raw(p,i,ix,iy+1),i.assoc),associated(raw(p,i,ix+1,iy+1),i.assoc),a),b);
}
FX_INLINE FPixel original(const char*p,ImgSpec s,ImgSpec d,int x,int y){return sameGeom(s,d)?associated(raw(p,s,x,y),s.assoc):transparentSample(p,s,srcX(s,canX(d,x)),srcY(s,canY(d,y)));}
FX_INLINE void copyAt(const char*p,char*q,ImgSpec s,ImgSpec d,int x,int y){
 if(s.assoc==d.assoc&&sameGeom(s,d)&&inside(s,x,y)){writeRaw(q,d,x,y,raw(p,s,x,y));return;}
 writePM(q,d,x,y,original(p,s,d,x,y));
}
FX_INLINE bool identityShooting(ShootingSpec f){
 if(f.mix==0)return true;
 if(f.mode==0)return f.routeMode==0&&f.chR==0&&f.chG==1&&f.chB==2&&f.chA==3;
 return (f.intensity==0&&(f.edgeIntensity==0||f.edgeWidth==0))||(f.colorR==0&&f.colorG==0&&f.colorB==0);
}
FX_INLINE FPixel rawData(const char*p,ImgSpec s,int x,int y){
 if(!inside(s,x,y))return {};
 FPixel v=raw(p,s,x,y);
 return{finiteF(v.r),finiteF(v.g),finiteF(v.b),s.assoc==2?1.f:satF(v.a)};
}
FX_INLINE FPixel dataSample(const char*p,ImgSpec s,double x,double y){
 int ix=(int)floor(x),iy=(int)floor(y);float a=(float)(x-ix),b=(float)(y-iy);
 return lp(lp(rawData(p,s,ix,iy),rawData(p,s,ix+1,iy),a),lp(rawData(p,s,ix,iy+1),rawData(p,s,ix+1,iy+1),a),b);
}
FX_INLINE FPixel routeInput(const char*p,ImgSpec s,ImgSpec d,int x,int y,int dataMode){
 if(dataMode)return sameGeom(s,d)?rawData(p,s,x,y):dataSample(p,s,srcX(s,canX(d,x)),srcY(s,canY(d,y)));
 // True straight-source input may intentionally contain RGB at alpha=0. PMA with zero alpha cannot be unassociated.
 if(sameGeom(s,d)){
  FPixel v=rawData(p,s,x,y);
  if(s.assoc==0){
    if(v.a>1e-8f){v.r=finiteF(v.r/v.a);v.g=finiteF(v.g/v.a);v.b=finiteF(v.b/v.a);}
    else v.r=v.g=v.b=0;
  }
  return v;
 }
 FPixel v=original(p,s,d,x,y);
 if(v.a>1e-8f){v.r=finiteF(v.r/v.a);v.g=finiteF(v.g/v.a);v.b=finiteF(v.b/v.a);}else v.r=v.g=v.b=0;return v;
}
FX_INLINE float channel(FPixel v,int ch){
 float l=.2126f*v.r+.7152f*v.g+.0722f*v.b;
 float f=0;
 switch(ch){case 0:f=v.r;break;case 1:f=v.g;break;case 2:f=v.b;break;case 3:f=v.a;break;case 4:f=l;break;case 5:f=0;break;case 6:f=1;break;
 case 7:f=1-v.r;break;case 8:f=1-v.g;break;case 9:f=1-v.b;break;case 10:f=1-v.a;break;case 11:f=1-l;break;default:f=0;}
 return finiteF(f);
}
FX_INLINE void routeAt(const char*p,char*q,ImgSpec s,ImgSpec d,ShootingSpec f,int x,int y){
 if(identityShooting(f)){copyAt(p,q,s,d,x,y);return;}
 FPixel v=routeInput(p,s,d,x,y,f.routeMode);
 float a=f.routeMode?1.f:satF(channel(v,f.chA));
 FPixel out{channel(v,f.chR)*a,channel(v,f.chG)*a,channel(v,f.chB)*a,a};
 if(f.mix<1)out=lp(original(p,s,d,x,y),out,(float)f.mix);
 writePM(q,d,x,y,out);
}
FX_INLINE double absD(double x){return x<0?-x:x;}
FX_INLINE float band(ShootingSpec f,double cx,double cy,ImgSpec d){
 double half=f.width*.5,dist=absD(f.nx*cx+f.ny*cy-f.center);
 if(dist>=half)return 0;
 double pixel=absD(f.nx)*d.par/d.sx+absD(f.ny)/d.sy;
 double feather=dc(f.feather*half,dc(pixel*.5,0,half),half);
 if(feather<=1e-9)return 1;
 return 1.f-sm((float)dc((dist-(half-feather))/feather,0,1));
}
FX_INLINE void sweepAt(const char*p,char*q,ImgSpec s,ImgSpec d,ShootingSpec f,int x,int y){
 if(identityShooting(f)){copyAt(p,q,s,d,x,y);return;}
 double cx=canX(d,x),cy=canY(d,y);float w=band(f,cx,cy,d);
 if(w<=0){copyAt(p,q,s,d,x,y);return;}
 FPixel old=original(p,s,d,x,y);
 if(old.a<=0){copyAt(p,q,s,d,x,y);return;}
 float edge=0;
 if(f.edgeIntensity>0&&f.edgeWidth>0){
  double px=srcX(s,cx-f.nx*f.edgeWidth),py=srcY(s,cy-f.ny*f.edgeWidth);
  // Clamp alpha at source frame boundaries. Accentuate a real inward silhouette, not a synthetic frame border.
  float a=alphaLerp(p,s,px,py,0);edge=fc(old.a-a,0,1);
 }
 float k=(float)(f.mix*w*(f.intensity+f.edgeIntensity*edge));
 if(k==0){copyAt(p,q,s,d,x,y);return;}
 FPixel z=old;
 if(f.blend==0){z.r+=old.a*k*f.colorR;z.g+=old.a*k*f.colorG;z.b+=old.a*k*f.colorB;}
 else{z.r*=1+k*f.colorR;z.g*=1+k*f.colorG;z.b*=1+k*f.colorB;}
 writePM(q,d,x,y,z);
}
#undef FX_INLINE
