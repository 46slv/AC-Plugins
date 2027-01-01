#pragma once
// Shared original PMA/Warp/map/continuous-integral utilities.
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
FX_INLINE bool identityMap(MapSpec f){return f.mix==0||(f.mode==0?((f.amountX==0||f.chX==5)&&(f.amountY==0||f.chY==5)):f.radius==0);}
struct MVal{float x,y;};
FX_INLINE float mapChannel(FPixel p,int assoc,int ch,int mode,int range,int invert){
 float a=assoc==2?1.f:satF(p.a);
 float neutral=(mode==0&&range==0)?.5f:0.f;
 float v=neutral;
 if(ch==5)return 0.f;
 if(ch==3)v=a;
 else if(a>1e-8f){
  float r=p.r,g=p.g,b=p.b;if(assoc==0){r/=a;g/=a;b/=a;}
  if(!isfinite(r))r=neutral;if(!isfinite(g))g=neutral;if(!isfinite(b))b=neutral;
  v=ch==0?r:ch==1?g:ch==2?b:.2126f*r+.7152f*g+.0722f*b;
 }else return 0.f; // Undefined transparent RGB is neutral regardless of inversion.
 if(!isfinite(v))v=neutral;
 if(mode==0)return range==0?fc(2.f*(v-.5f),-1.f,1.f):fc(v,-1.f,1.f);
 v=fc(v,0.f,1.f);return invert?1-v:v;
}
FX_INLINE MVal mapTap(const char*p,ImgSpec m,MapSpec f,int x,int y){
 if(f.mapEdge){x=remapF(x,m.rodx1,m.rodx2,0);y=remapF(y,m.rody1,m.rody2,0);}
 if(!inside(m,x,y))return {};
 FPixel v=raw(p,m,x,y);float a=m.assoc==2?1:satF(v.a),w=f.useAlpha?a:1.f;
 return {mapChannel(v,m.assoc,f.chX,f.mode,f.range,f.invert)*w,
 f.mode==0?mapChannel(v,m.assoc,f.chY,f.mode,f.range,0)*w:0.f};
}
FX_INLINE MVal lmp(MVal a,MVal b,float t){return{lf(a.x,b.x,t),lf(a.y,b.y,t)};}
struct MapAxis{int a,b;float frac;bool valid;};
FX_INLINE MapAxis mapAxis(double c,ImgSpec s,ImgSpec m,MapSpec f,bool horizontal){
 int sl=horizontal?s.rodx1:s.rody1,sh=horizontal?s.rodx2:s.rody2,ml=horizontal?m.rodx1:m.rody1,mh=horizontal?m.rodx2:m.rody2;
 double step=horizontal?s.par/s.sx:1./s.sy,px;
 if(f.align==0){double u=(c-sl*step)/((sh-sl)*step);px=ml+u*(mh-ml)-.5;}
 else px=horizontal?srcX(m,c):srcY(m,c);
 if(!f.mapEdge&&(px<ml-.5||px>mh-.5))return{0,0,0,false};
 px=dc(px,ml,mh-1);int a=(int)floor(px);return{a,a+1<mh?a+1:a,(float)(px-a),true};
}
FX_INLINE MVal mapSample(const char*p,ImgSpec s,ImgSpec m,MapSpec f,double cx,double cy){
 MapAxis x=mapAxis(cx,s,m,f,true),y=mapAxis(cy,s,m,f,false);if(!x.valid||!y.valid)return {};
 return lmp(lmp(mapTap(p,m,f,x.a,y.a),mapTap(p,m,f,x.b,y.a),x.frac),lmp(mapTap(p,m,f,x.a,y.b),mapTap(p,m,f,x.b,y.b),x.frac),y.frac);
}
FX_INLINE FPixel sourceSample(const char*p,ImgSpec s,double x,double y,int edge){
 if(edge==0)return transparentSample(p,s,x,y);
 int mode=edge==1?0:edge==2?2:1;
 int ix=(int)floor(x),iy=(int)floor(y);float a=(float)(x-ix),b=(float)(y-iy);
 return lp(lp(pix(p,s,ix,iy,mode,mode),pix(p,s,ix+1,iy,mode,mode),a),lp(pix(p,s,ix,iy+1,mode,mode),pix(p,s,ix+1,iy+1,mode,mode),a),b);
}
FX_INLINE float pinWeight(ImgSpec s,MapSpec f,double cx,double cy){
 if(f.pin<=0||f.pinMode==0)return 1.f;
 double left=canX(s,s.rodx1),right=canX(s,s.rodx2-1),bottom=canY(s,s.rody1),top=canY(s,s.rody2-1);
 double nx=(cx-left)<(right-cx)?cx-left:right-cx,ny=(cy-bottom)<(top-cy)?cy-bottom:top-cy;
 double d=f.pinMode==1?(nx<ny?nx:ny):f.pinMode==2?nx:ny;return sm((float)dc(d/f.pin,0,1));
}
FX_INLINE DSum plusD(DSum a,DSum b){return{a.r+b.r,a.g+b.g,a.b+b.b,a.a+b.a};}
FX_INLINE DSum minusD(DSum a,DSum b){return{a.r-b.r,a.g-b.g,a.b-b.b,a.a-b.a};}
FX_INLINE DSum lerpD(DSum a,DSum b,double t){return{a.r+(b.r-a.r)*t,a.g+(b.g-a.g)*t,a.b+(b.b-a.b)*t,a.a+(b.a-a.a)*t};}
FX_INLINE DSum toD(FPixel p){return{p.r,p.g,p.b,p.a};}
FX_INLINE DSum sumAt(const DSum*t,int w,int h,double x,double y){
 x=dc(x,0,w);y=dc(y,0,h);int ix=(int)x,iy=(int)y,jx=ix<w?ix+1:ix,jy=iy<h?iy+1:iy;
 long long pitch=w+1ll;
 return lerpD(lerpD(t[iy*pitch+ix],t[iy*pitch+jx],x-ix),lerpD(t[jy*pitch+ix],t[jy*pitch+jx],x-ix),y-iy);
}
// Exact fractional area integral of piecewise-constant PMA pixels. Double accumulation protects HDR and thin alpha.
FX_INLINE FPixel boxBlur(const DSum*t,ImgSpec s,double px,double py,double radius,int boundary){
 int w=s.rodx2-s.rodx1,h=s.rody2-s.rody1;
 double x=px-s.rodx1+.5,y=py-s.rody1+.5,rx=radius*s.sx/s.par+.5,ry=radius*s.sy+.5;
 double l=x-rx,r=x+rx,b=y-ry,u=y+ry;
 double denom=4*rx*ry;
 if(boundary==1){l=dc(l,0,w);r=dc(r,0,w);b=dc(b,0,h);u=dc(u,0,h);denom=(r-l)*(u-b);}
 if(denom<=1e-15)return {};
 DSum a=sumAt(t,w,h,l,b),q=sumAt(t,w,h,r,u),c=sumAt(t,w,h,l,u),d=sumAt(t,w,h,r,b);
 DSum z=minusD(minusD(plusD(a,q),c),d);
 double inv=1./denom;return{(float)(z.r*inv),(float)(z.g*inv),(float)(z.b*inv),satF((float)(z.a*inv))};
}
FX_INLINE void blurValue(const char*p,char*q,const DSum*sat,ImgSpec s,ImgSpec d,MapSpec f,int x,int y,double px,double py,MVal v){
 double r=f.radius*v.x;
 if(r<=1e-7){copyAt(p,q,s,d,x,y);return;}
 FPixel out=boxBlur(sat,s,px,py,r,f.sourceEdge);
 if(f.quality==1){
  auto a=boxBlur(sat,s,px,py,r*.33,f.sourceEdge),b=boxBlur(sat,s,px,py,r*.67,f.sourceEdge);
  out={.25f*a.r+.5f*b.r+.25f*out.r,.25f*a.g+.5f*b.g+.25f*out.g,.25f*a.b+.5f*b.b+.25f*out.b,.25f*a.a+.5f*b.a+.25f*out.a};
 }
 if(f.preserve||f.mix<1){FPixel orig=original(p,s,d,x,y);
  if(f.preserve){if(out.a>1e-8f){float w=orig.a/out.a;out={out.r*w,out.g*w,out.b*w,orig.a};}else out=orig;}
  if(f.mix<1)out=lp(orig,out,(float)f.mix);
 }
 writePM(q,d,x,y,out);
}
FX_INLINE void mapEffect(const char*p,const char*m,char*q,const DSum*sat,ImgSpec s,ImgSpec mi,ImgSpec d,MapSpec f,int x,int y){
 if(identityMap(f)){copyAt(p,q,s,d,x,y);return;}
 double cx=canX(d,x),cy=canY(d,y),px=srcX(s,cx),py=srcY(s,cy);
 MVal v=mapSample(m,s,mi,f,cx,cy);
 if(f.mode==0){
  float pin=pinWeight(s,f,cx,cy);double dx=f.amountX*v.x*pin,dy=f.amountY*v.y*pin;
  if(dx==0&&dy==0){copyAt(p,q,s,d,x,y);return;}
  FPixel out=sourceSample(p,s,px+dx*s.sx/s.par,py+dy*s.sy,f.sourceEdge);
  if(f.mix<1)out=lp(original(p,s,d,x,y),out,(float)f.mix);
  writePM(q,d,x,y,out);
 }else blurValue(p,q,sat,s,d,f,x,y,px,py,v);
}
#undef FX_INLINE
