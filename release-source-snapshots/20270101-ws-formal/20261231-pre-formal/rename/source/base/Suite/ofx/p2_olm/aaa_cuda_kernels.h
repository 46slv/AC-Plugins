#pragma once
// GPU implementation of the fixed Item219 line-preservation color logic.
// Explicit round-to-nearest operations preserve the CPU expression order
// even though the shared NVRTC loader enables default FMA contraction.
static constexpr const char* kAAAKernels=R"CUDA(
extern "C" {
struct C {float r,g,b,a;};
struct Candidate {C c;unsigned pos, flags;};
__device__ __forceinline__ float add(float a,float b){return __fadd_rn(a,b);}
__device__ __forceinline__ float sub(float a,float b){return __fsub_rn(a,b);}
__device__ __forceinline__ float mul(float a,float b){return __fmul_rn(a,b);}
__device__ __forceinline__ float divv(float a,float b){return __fdiv_rn(a,b);}
__device__ __forceinline__ float sq(float a){return mul(a,a);}
__device__ __forceinline__ float sqrtp(float a){return __fsqrt_rn(a);}
__device__ __forceinline__ float sum3(float a,float b,float c){return add(add(a,b),c);}
__device__ __forceinline__ float sum4(float a,float b,float c,float d){return add(sum3(a,b,c),d);}
__device__ __forceinline__ float clamp(float a){return !(a>=0)?0:(a>1?1:a);}
__device__ __forceinline__ float clean(float v){return isfinite(v)?v:0.0f;}
__device__ __forceinline__ bool equal(C a,C b){return a.r==b.r&&a.g==b.g&&a.b==b.b&&a.a==b.a;}
__device__ __forceinline__ bool same_rgb(C a,C b){return a.r==b.r&&a.g==b.g&&a.b==b.b;}
__device__ __forceinline__ float lum(C c){return sum3(mul(.299f,c.r),mul(.587f,c.g),mul(.114f,c.b));}
__device__ __forceinline__ float ds(C a,C b){return sum3(sq(sub(a.r,b.r)),sq(sub(a.g,b.g)),sq(sub(a.b,b.b)));}
__device__ __forceinline__ float dist(C a,C b){return add(sqrtp(ds(a,b)),.0001f);}
__device__ __forceinline__ C at(const C* s,int w,int x,int y){return s[(size_t)y*w+x];}
__device__ __forceinline__ bool approx(C a,C b,float t){
 return fabsf(sub(a.r,b.r))<=t&&fabsf(sub(a.g,b.g))<=t&&fabsf(sub(a.b,b.b))<=t&&fabsf(sub(a.a,b.a))<=t;
}
__device__ __forceinline__ bool negzero(float v){return __float_as_uint(v)==0x80000000u;}
__global__ void prepare(const char* src,int stride,int W,int H,int premult,C* out,unsigned* status){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=W||y>=H)return;
 C c=reinterpret_cast<const C*>(src+(long long)y*stride)[x];
 // Preserve exact CPU edge cases by routing signed-zero and nonfinite input
 // back to the original CPU implementation (rather than changing its result).
 if(!isfinite(c.r)||!isfinite(c.g)||!isfinite(c.b)||!isfinite(c.a)||
    negzero(c.r)||negzero(c.g)||negzero(c.b)||negzero(c.a)) atomicOr(status+1,1u);
 c={clean(c.r),clean(c.g),clean(c.b),clean(c.a)};
 if(premult){if(c.a>0){c.r=clean(divv(c.r,c.a));c.g=clean(divv(c.g,c.a));c.b=clean(divv(c.b,c.a));}
 else c.r=c.g=c.b=0;}
 out[(size_t)y*W+x]=c;
}
__device__ __forceinline__ void considerAuto(C a,C b,float lc,bool& mn,bool& mx){
 if(a.a<.5f||b.a<.5f)return;
 float la=lum(a),lb=lum(b);
 if(lc<=la&&lc<=lb&&sub(fmaxf(la,lb),lc)>=.2f)mn=true;
 if(lc>=la&&lc>=lb&&sub(lc,fminf(la,lb))>=.2f)mx=true;
}
__device__ __forceinline__ bool thinAuto(const C* s,int W,int x,int y,C c){
 C l=at(s,W,x-1,y),r=at(s,W,x+1,y),u=at(s,W,x,y-1),d=at(s,W,x,y+1);
 if(same_rgb(l,c)&&same_rgb(r,c)&&same_rgb(u,c)&&same_rgb(d,c))return false;
 float lc=lum(c);if(!(lc<.3f||lc>.7f))return false;
 bool mn=false,mx=false;considerAuto(l,r,lc,mn,mx);considerAuto(u,d,lc,mn,mx);
 if(!mn&&!mx)return false;
 float low=lc,high=lc;
 for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i){
  if(i==0&&j==0)continue;C q=at(s,W,x+i,y+j);if(q.a<.5f)continue;float v=lum(q);
  low=fminf(low,v);high=fmaxf(high,v);
 }
 return (mn&&lc<=low&&sub(high,lc)>=.2f)||(mx&&lc>=high&&sub(lc,low)>=.2f);
}
__global__ void scanFlags(const C* src,int W,int H,float tol,int thin,unsigned char* flags){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=W||y>=H)return;size_t p=(size_t)y*W+x;C c=src[p];unsigned char f=0;
 if(x>0&&x<W-1&&y>0&&y<H-1&&c.a==1){
  bool uniform=true;
  for(int j=-1;j<=1&&uniform;++j)for(int i=-1;i<=1;++i){
    if(!i&&!j)continue;C q=at(src,W,x+i,y+j);
    if(!(tol>0?approx(q,c,tol):equal(q,c))){uniform=false;break;}
  }
  if(uniform)f|=1;
  if(thin&&thinAuto(src,W,x,y,c))f|=2;
 }
 flags[p]=f;
}
__global__ void collect(const C* src,int W,int H,const unsigned char* flags,Candidate* records,unsigned cap,unsigned* status){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=W||y>=H)return;unsigned p=y*W+x;unsigned f=flags[p];if(!f)return;C c=src[p];
 // Consecutive identical uniform candidates have identical palette effect.
 // Preserve every thin-line sample because the CPU ranks frequency.
 if((f&1)&&x>0&&(flags[p-1]&1)&&equal(c,src[p-1]))f&=~1u;
 if(!f)return;
 unsigned n=atomicAdd(status,1u);
 if(n<cap)records[n]={c,p,f};else atomicOr(status+1,2u);
}
__device__ __forceinline__ int nearest(C c,const C* pal,int n){
 float d=0;int k=-1;for(int i=0;i<n;++i){float v=ds(c,pal[i]);if(k<0||v<d){d=v;k=i;}}return k;
}
__global__ void classify(const C* src,int W,int H,const C* pal,int n,float tol,int autoColor,int* A,int* nearA){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
 if(x>=W||y>=H)return;size_t p=(size_t)y*W+x;C c=src[p];int found=-1,k=-1;float bd=0;
 for(int i=0;i<n;++i){C q=pal[i];float d=ds(c,q);if(k<0||d<bd){k=i;bd=d;}
   if(d<=3.1e-8f&&approx(c,q,.0001f)){found=i;break;}}
 if(found<0&&autoColor&&tol>0&&c.a==1){float best=mul(mul(3.0f,tol),tol);
  for(int i=0;i<n;++i){C q=pal[i];if(fabsf(sub(c.r,q.r))>tol||fabsf(sub(c.g,q.g))>tol||fabsf(sub(c.b,q.b))>tol)continue;
   float d=ds(c,q);if(found<0||d<best){best=d;found=i;}}}
 if(c.a==0){if(found>=0)k=nearest(c,pal,n);found=-1;}
 A[p]=found;nearA[p]=(found>=0?found:k);
}
__device__ __forceinline__ float paircost(C p,C c1,C c2,float& d1,float& d2){
 d1=dist(p,c1);d2=dist(p,c2);
 float r=sub(c2.r,c1.r),g=sub(c2.g,c1.g),b=sub(c2.b,c1.b);
 float dd=sum3(sq(r),sq(g),sq(b));if(dd==0)return __int_as_float(0x7fc00000);
 float t=divv(sum3(mul(sub(p.g,c1.g),g),mul(sub(p.r,c1.r),r),mul(sub(p.b,c1.b),b)),dd);
 if(isnan(t))return __int_as_float(0x7fc00000);
 if(t<1){if(t>0){
 C A={clamp(sub(p.r,mul(r,t))),clamp(sub(p.g,mul(g,t))),clamp(sub(p.b,mul(b,t))),1};
 float s=sub(1,t);
 C B={clamp(divv(sub(p.r,mul(s,A.r)),t)),clamp(divv(sub(p.g,mul(s,A.g)),t)),clamp(divv(sub(p.b,mul(s,A.b)),t)),1};
 float sa=add(sqrtp(ds(A,c1)),.0001f),sb=sqrtp(ds(B,c2));
 return add(add(sb,.0001f),sa);
 }return d1;}return d2;
}
__device__ __forceinline__ float gated(C p,C c1,C c2,float& d1,float& d2,bool& pass){
 pass=false;float r=sub(c2.r,c1.r),g=sub(c2.g,c1.g),b=sub(c2.b,c1.b);
 float dd=sum3(sq(r),sq(g),sq(b));if(dd==0)return 1e9f;
 float t=divv(sum3(mul(sub(p.g,c1.g),g),mul(sub(p.r,c1.r),r),mul(sub(p.b,c1.b),b)),dd);
 if(!(t>.05f&&t<.95f))return 1e9f;
 float rr=sub(p.r,add(c1.r,mul(r,t))),rg=sub(p.g,add(c1.g,mul(g,t))),rb=sub(p.b,add(c1.b,mul(b,t)));
 pass=sum3(sq(rr),sq(rg),sq(rb))<=mul(.35f*.35f,dd);
 return pass?paircost(p,c1,c2,d1,d2):1e9f;
}
__device__ __forceinline__ void considerPair(C c,const C* pal,int i,int j,float& best,int& pick){
 float d1,d2;bool pass;float cost=gated(c,pal[i],pal[j],d1,d2,pass);
 if(pass&&best>cost){best=cost;pick=(d2<=d1)?j:i;}
}
__device__ __forceinline__ int ring(const C* src,int W,int H,int x,int y,int r,C c,const C* pal,int n,const int* A,const int* nearA){
 // At most 25 distinct indices in a 5x5 ring, irrespective of palette size.
 // Sorted insertion reproduces the CPU ascending-index candidate order.
 int indices[25],count=0;
 for(int j=-r;j<=r;++j)for(int i=-r;i<=r;++i){
  int nx=x+i,ny=y+j;if(nx<0||nx>=W||ny<0||ny>=H)continue;
  size_t pos=(size_t)ny*W+nx;int k=A[pos];
  if(k<0){k=nearA[pos];if(k<0||!(dist(c,pal[k])<1))continue;}
  int q=0;while(q<count&&indices[q]<k)++q;if(q<count&&indices[q]==k)continue;
  for(int z=count;z>q;--z)indices[z]=indices[z-1];indices[q]=k;++count;
 }
 int pick=-1;float best=99999.9f;
 if(count==1){int i=indices[0];for(int j=0;j<n;++j)if(i!=j)considerPair(c,pal,i,j,best,pick);}
 else for(int i=0;i<count;++i)for(int j=i+1;j<count;++j)considerPair(c,pal,indices[i],indices[j],best,pick);
 return pick;
}
__device__ __forceinline__ bool localAxis(C a,C b,C sc,C& ink,float& span){
 if(a.a<.5f||b.a<.5f)return false;
 C c0={mul(a.r,a.a),mul(a.g,a.a),mul(a.b,a.a),a.a},c1={mul(b.r,b.a),mul(b.g,b.a),mul(b.b,b.a),b.a};
 C center={mul(sc.r,sc.a),mul(sc.g,sc.a),mul(sc.b,sc.a),sc.a};
 float r=sub(c1.r,c0.r),g=sub(c1.g,c0.g),v=sub(c1.b,c0.b),al=sub(c1.a,c0.a);
 float pr=sub(center.r,c0.r),pg=sub(center.g,c0.g),pv=sub(center.b,c0.b),pa=sub(center.a,c0.a);
 float den=sum4(sq(r),sq(g),sq(v),sq(al));if(den<=.0025f)return false;
 float t=divv(sum4(mul(pr,r),mul(pg,g),mul(pv,v),mul(pa,al)),den);
 if(!(t>.05f&&t<.95f))return false;
 float rr=sub(pr,mul(t,r)),rg=sub(pg,mul(t,g)),rv=sub(pv,mul(t,v)),ra=sub(pa,mul(t,al));
 if(sum4(sq(rr),sq(rg),sq(rv),sq(ra))>mul(.35f*.35f,den))return false;
 if(sum4(sq(pr),sq(pg),sq(pv),sq(pa))<=.0025f||
    sum4(sq(sub(pr,r)),sq(sub(pg,g)),sq(sub(pv,v)),sq(sub(pa,al)))<=.0025f)return false;
 ink=t<=.5f?a:b;ink.a=1;span=fabsf(sub(lum(a),lum(b)));return true;
}
__device__ __forceinline__ int localInk(const C* src,int W,int H,int x,int y,C sc,int picked,const C* pal,int n,int thin){
 if(!thin)return picked;C ep;float contrast=0;
 bool found=x>0&&x<W-1&&localAxis(at(src,W,x-1,y),at(src,W,x+1,y),sc,ep,contrast);
 if(!found)found=y>0&&y<H-1&&localAxis(at(src,W,x,y-1),at(src,W,x,y+1),sc,ep,contrast);
 if(!found||contrast<.12f)return picked;float sy=lum(sc),ey=lum(ep);bool dark=ey<sy;
 if(fabsf(sub(sy,ey))<.04f)return picked;
 float cap=fminf(.018f,mul(.08f,contrast));
 if(picked>=0&&(dark?lum(pal[picked])<=add(ey,cap):lum(pal[picked])>=sub(ey,cap)))return picked;
 int best=-1;float d=.16f;
 for(int k=0;k<n;++k){float v=lum(pal[k]);if(dark?v>add(ey,cap):v<sub(ey,cap))continue;
 float z=ds(ep,pal[k]);if(z<d){d=z;best=k;}}
 return best>=0?best:picked;
}
__device__ __forceinline__ void ridge(C a,C b,float lp,bool& mn,bool& mx){
 if(a.a!=1||b.a!=1)return;float l=lum(a),r=lum(b);
 if(lp<=l&&lp<=r&&sub(fmaxf(l,r),lp)>=.05f)mn=true;
 if(lp>=l&&lp>=r&&sub(lp,fminf(l,r))>=.05f)mx=true;
}
__device__ __forceinline__ int opaquePick(const C* src,int W,int H,int x,int y,C sc,const C* pal,int n,const int* A,const int* nearA,int thin){
 int pick=-1;if(thin){float lp=lum(sc);bool mn=false,mx=false;
 if(x>0&&x<W-1)ridge(at(src,W,x-1,y),at(src,W,x+1,y),lp,mn,mx);
 if(y>0&&y<H-1)ridge(at(src,W,x,y-1),at(src,W,x,y+1),lp,mn,mx);
 if(mn||mx){int bk=-1;float bd=0;
 for(int i=0;i<n;++i){float v=lum(pal[i]);if(mn?!(v<=lp):!(v>=lp))continue;float d=ds(sc,pal[i]);
 if(bk<0||d<bd){bk=i;bd=d;}}
 if(bk>=0&&sqrtp(bd)<=.9f)pick=bk;}}
 if(pick<0){for(int r=1;r<=2;++r){pick=ring(src,W,H,x,y,r,sc,pal,n,A,nearA);if(pick>=0)break;}
 if(pick<0){int k=nearA[(size_t)y*W+x];if(k>=0&&sqrtp(ds(sc,pal[k]))<=.35f)pick=k;}}
 return localInk(src,W,H,x,y,sc,pick,pal,n,thin);
}
__global__ void compose(const C* src,int W,int H,const C* pal,int n,const int* A,const int* nearA,
 char* dst,int dstStride,int dstX,int dstY,int srcX,int srcY,int x0,int y0,int cols,int rows,int premult,int thin,int harden,float thr,int pass){
 int tx=blockIdx.x*blockDim.x+threadIdx.x,ty=blockIdx.y*blockDim.y+threadIdx.y;
 if(tx>=cols||ty>=rows)return;
 int gx=x0+tx,gy=y0+ty;
 int x=gx-srcX,y=gy-srcY;if(x<0||x>=W||y<0||y>=H)return;size_t pos=(size_t)y*W+x;
 C c=src[pos],out=c;
 if(pass){if(harden&&(c.a==0||c.a<thr))out={1,1,1,0};}
 else{int k=A[pos];if(k>=0)out=pal[k];
 else if(c.a==1){k=opaquePick(src,W,H,x,y,c,pal,n,A,nearA,thin);if(k>=0)out=pal[k];}
 else if(harden){if(c.a==0||c.a<thr)out={1,1,1,0};
 else{k=nearA[pos];if(k<0||ds(c,pal[k])>.35f*.35f)k=-1;
 k=localInk(src,W,H,x,y,c,k,pal,n,thin);if(k>=0)out=pal[k];}}}
 if(premult){if(out.a==0)out.r=out.g=out.b=0;else{out.r=mul(out.r,out.a);out.g=mul(out.g,out.a);out.b=mul(out.b,out.a);}}
 out={clean(out.r),clean(out.g),clean(out.b),clean(out.a)};
 reinterpret_cast<C*>(dst+(long long)(gy-dstY)*dstStride)[gx-dstX]=out;
}
}
)CUDA";
