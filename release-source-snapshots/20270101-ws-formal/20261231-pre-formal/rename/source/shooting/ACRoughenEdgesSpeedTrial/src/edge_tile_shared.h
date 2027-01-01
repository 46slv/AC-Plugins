#pragma once
// Original alpha-edge wear and tile sampling; same scalar formulas on CPU and CUDA.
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
FX_INLINE unsigned hashF(unsigned x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;return x;}
FX_INLINE float h3(int x,int y,int z,unsigned seed){return float(hashF(seed^unsigned(x)*0x9e3779b9u^unsigned(y)*0x85ebca6bu^unsigned(z)*0xc2b2ae35u)>>8)*(1.f/16777215.f);}
FX_INLINE float field(double x,double y,FxSpec f){
 double u=x/f.size,v=y/f.size,t=f.phase;int z=(int)floor(t);float az=sm(float(t-z));int z1=z+1;if(f.cycle){z=wrapF(z,4);z1=wrapF(z1,4);}float out=0,ws=0,w=1;
 for(int k=0;k<f.detail;k++){int a=(int)floor(u),b=(int)floor(v);float ax=sm(float(u-a)),ay=sm(float(v-b));unsigned s=unsigned(f.seed)^unsigned(k)*0x27d4eb2du;
 float p=lf(lf(h3(a,b,z,s),h3(a+1,b,z,s),ax),lf(h3(a,b+1,z,s),h3(a+1,b+1,z,s),ax),ay);
 float q=lf(lf(h3(a,b,z1,s),h3(a+1,b,z1,s),ax),lf(h3(a,b+1,z1,s),h3(a+1,b+1,z1,s),ax),ay);
 out+=lf(p,q,az)*w;ws+=w;w*=.5f;u*=2;v*=2;
 }return out/ws;
}
FX_INLINE bool identityFx(FxSpec f){return f.mix==0||(f.mode==0&&f.amount==0)||(f.mode==1&&f.scaleX==1&&f.scaleY==1&&f.offsetX==0&&f.offsetY==0&&f.gapX==0&&f.gapY==0);}
FX_INLINE FPixel original(const char* p,ImgSpec s,ImgSpec d,int x,int y){return sameGeom(s,d)?associated(raw(p,s,x,y),s.assoc):transparentSample(p,s,srcX(s,canX(d,x)),srcY(s,canY(d,y)));}
FX_INLINE void copyAt(const char*p,char*q,ImgSpec s,ImgSpec d,int x,int y){
 if(s.assoc==d.assoc&&sameGeom(s,d)&&inside(s,x,y)){writeRaw(q,d,x,y,raw(p,s,x,y));return;}
 writePM(q,d,x,y,original(p,s,d,x,y));
}
// Coverage-only variable-radius soft erosion. 16 directional samples at two radii.
// No RGB extrapolation or alpha increase; the shape's interior color is not blurred.
FX_INLINE void roughAt(const char*p,char*q,ImgSpec s,ImgSpec d,FxSpec f,int x,int y,bool fullyOpaque=false){
 if(identityFx(f)){copyAt(p,q,s,d,x,y);return;}
 FPixel old=original(p,s,d,x,y);if(old.a<=0||fullyOpaque){writePM(q,d,x,y,old);return;}
 double cx=canX(d,x),cy=canY(d,y);double px=srcX(s,cx),py=srcY(s,cy);
 double n=f.irregularity>0?field(cx,cy,f):1.;double r=f.amount*(1-f.irregularity+f.irregularity*(.08+.92*n));
 double rx=r*s.sx/s.par,ry=r*s.sy;float a=old.a;
 for(int ring=1;ring<=2&&a>0;ring++){
  double u=rx*ring*.5,v=ry*ring*.5;
  // Cardinal directions and diagonals.
  double k=.7071067811865475244;
  for(int h=0;h<8&&a>0;h++){
   double dx=h==0?u:h==1?-u:h==2||h==3?0:h==4||h==5?u*k:-u*k;
   double dy=h==2?v:h==3?-v:h==0||h==1?0:h==4||h==6?v*k:-v*k;
   float z=alphaLerp(p,s,px+dx,py+dy,f.frameEdge);if(z<a)a=z;
  }
 }
 float na=lf(old.a,a,(float)f.mix);
 // RGB in straight terms stays original at fractional coverage; signed HDR retained.
 float ratio=na/old.a;writePM(q,d,x,y,{old.r*ratio,old.g*ratio,old.b*ratio,na});
}
struct Axis{int i0,i1;float frac,coverage;};
FX_INLINE Axis axis(double c,double off,double sc,double gap,int lo,int hi,double step,double destStep,int mir){
 int n=hi-lo;double mid=(lo+hi)*.5*step;double v=(c-off-mid)/(sc*step)+n*.5;
 double period=n*(1.+gap);double cycle=floor(v/period),local=v-cycle*period;
 // Pick nearest end of the current or next tile when the sample lies in the gap.
 if(gap>0&&local>n+(period-n)*.5){local-=period;cycle+=1;}
 // Bounds for cycle are guaranteed by host sanitization; parity does not use unbounded int casts.
 bool odd=(cycle-2.*floor(cycle*.5))>=1.;
 if(mir&&odd)local=n-local;
 double coord=local+lo-.5;float coverage=1;
 int mode=mir?2:1;
 if(gap>0){double near=local<n-local?local:n-local;
  // Soft boundary in output-pixel units, with independent X/Y tiles.
  coverage=(float)dc(2*near*sc*step/destStep,0,1);coord=dc(coord,lo,hi-1);mode=0;
 }
 int a=(int)floor(coord),b=a+1;return{remapF(a,lo,hi,mode),remapF(b,lo,hi,mode),(float)(coord-a),coverage};
}
FX_INLINE void tileAt(const char*p,char*q,ImgSpec s,ImgSpec d,FxSpec f,int x,int y,Axis ax,Axis ay){
 if(f.mix==0){copyAt(p,q,s,d,x,y);return;}
 FPixel v{};
 if(ax.coverage>0&&ay.coverage>0){
  v=lp(lp(associated(raw(p,s,ax.i0,ay.i0),s.assoc),associated(raw(p,s,ax.i1,ay.i0),s.assoc),ax.frac),
       lp(associated(raw(p,s,ax.i0,ay.i1),s.assoc),associated(raw(p,s,ax.i1,ay.i1),s.assoc),ax.frac),ay.frac);
  float c=ax.coverage*ay.coverage;v={v.r*c,v.g*c,v.b*c,v.a*c};
 }
 if(f.mix<1)v=lp(original(p,s,d,x,y),v,(float)f.mix);
 writePM(q,d,x,y,v);
}
FX_INLINE void effectAt(const char*p,char*q,ImgSpec s,ImgSpec d,FxSpec f,int x,int y){
 if(f.mode==0)roughAt(p,q,s,d,f,x,y);
 else{
  if(f.mix==0){copyAt(p,q,s,d,x,y);return;}
  // Identity scale within the original RoD is exact, including signed HDR and hidden PMA storage.
  if(identityFx(f)&&sameGeom(s,d)&&inside(s,x,y)){copyAt(p,q,s,d,x,y);return;}
  Axis ax=axis(canX(d,x),f.offsetX,f.scaleX,f.gapX,s.rodx1,s.rodx2,s.par/s.sx,d.par/d.sx,f.mirrorX);
  Axis ay=axis(canY(d,y),f.offsetY,f.scaleY,f.gapY,s.rody1,s.rody2,1./s.sy,1./d.sy,f.mirrorY);
  tileAt(p,q,s,d,f,x,y,ax,ay);
 }
}
#undef FX_INLINE
