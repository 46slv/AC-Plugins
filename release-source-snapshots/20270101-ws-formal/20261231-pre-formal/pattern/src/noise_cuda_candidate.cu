// CUDA trial kernels; shared host ABI, generated as PTX for sm_86 and sm_89.
#include "gpu_abi.h"
#include "pattern_shared.h"
__device__ float clamp01(float x){return isfinite(x)?fminf(1.f,fmaxf(0.f,x)):0.f;}
__device__ float fin(float x){return isfinite(x)?x:0.f;}
__device__ float L(float a,float b,float t){return a+(b-a)*t;}
__device__ float S(float t){return t*t*(3.f-2.f*t);}
__device__ unsigned hash32(unsigned a){a^=a>>16;a*=0x7feb352du;a^=a>>15;a*=0x846ca68bu;a^=a>>16;return a;}
__device__ float lat(int x,int y,int z,unsigned seed){return float(hash32(seed ^ unsigned(x)*0x9e3779b9u ^ unsigned(y)*0x85ebca6bu ^ unsigned(z)*0xc2b2ae35u)>>8)*(1.f/16777215.f);}
__device__ int modp(int x,int n){int z=x%n;return z<0?z+n:z;}
__device__ float layer(int x,int y,int z,float a,float b,unsigned seed){
    return L(L(lat(x,y,z,seed),lat(x+1,y,z,seed),a),L(lat(x,y+1,z,seed),lat(x+1,y+1,z,seed),a),b);
}
__device__ float field(double x,double y,NoiseSpec n,unsigned salt){
    x+=n.dx;y+=n.dy;double u=(n.c*x-n.sn*y)/(n.size*n.stretch),v=(n.sn*x+n.c*y)/n.size;
    float z=0,w=1,ws=0;int zi=int(floor(n.phase));float t=S(float(n.phase-zi));
    int z0=n.cycle?modp(zi,4):zi,z1=n.cycle?modp(zi+1,4):zi+1;
    if(n.pattern>=3)return pf::evaluate(n.pattern,u,v,z0,z1,t,n.seed^salt,n.octaves,float(n.gain),float(n.softness),float(n.pitch/(n.size*(n.stretch<1.?n.stretch:1.))));
    for(int i=0;i<n.octaves;i++){
        int xi=int(floor(u)),yi=int(floor(v));float a=S(float(u-xi)),b=S(float(v-yi));
        unsigned seed=n.seed ^ salt ^ unsigned(i)*0x27d4eb2du;
        float f=L(layer(xi,yi,z0,a,b,seed),layer(xi,yi,z1,a,b,seed),t);
        if(n.pattern==1)f=fabsf(2*f-1);else if(n.pattern==2)f=1-fabsf(2*f-1);
        z+=f*w;ws+=w;u*=2;v*=2;w*=float(n.gain);
    }return z/ws;
}
extern "C" __global__ void anf_grid(float* grid,NoiseSpec n){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=n.gw||y>=n.gh)return;long long k=(static_cast<long long>(y)*n.gw+x)*n.channels;
    grid[k]=field((x+n.gx)*n.pitch,(y+n.gy)*n.pitch,n,0x2d31415du);
    if(n.channels==2)grid[k+1]=field((x+n.gx)*n.pitch,(y+n.gy)*n.pitch,n,0xd35a2c17u);
}
__device__ float gridGet(const float*grid,NoiseSpec n,double x,double y,int c){
    double u=x/n.pitch,v=y/n.pitch;int i=int(floor(u)),j=int(floor(v));
    // A rounding difference at tile extremity must not access outside grid.
    i=max(n.gx,min(n.gx+n.gw-2,i));j=max(n.gy,min(n.gy+n.gh-2,j));
    float fx=clamp01(float(u-i)),fy=clamp01(float(v-j));
    long long k=(static_cast<long long>(j-n.gy)*n.gw+i-n.gx)*n.channels+c;
    return L(L(grid[k],grid[k+n.channels],fx),L(grid[k+n.gw*n.channels],grid[k+(n.gw+1)*n.channels],fx),fy);
}
__device__ float4 lerp4(float4 a,float4 b,float t){return make_float4(L(a.x,b.x,t),L(a.y,b.y,t),L(a.z,b.z,t),L(a.w,b.w,t));}
__device__ bool mapEdge(int&x,int lo,int hi,int mode){
    if(x>=lo&&x<hi)return true;int n=hi-lo;if(n<=0||mode==0)return false;
    if(mode==1)x=max(lo,min(x,hi-1));else if(mode==3)x=lo+modp(x-lo,n);else if(n==1)x=lo;else{int z=modp(x-lo,2*(n-1));x=lo+(z<n?z:2*(n-1)-z);}return true;
}
__device__ float4 readRaw(const char*src,ImgSpec s,int x,int y){const float* p=reinterpret_cast<const float*>(src+static_cast<long long>(y-s.y1)*s.stride+16ll*(x-s.x1));return make_float4(p[0],p[1],p[2],p[3]);}
__device__ bool inside(ImgSpec s,int x,int y){return x>=s.x1&&x<s.x2&&y>=s.y1&&y<s.y2;}
__device__ float4 readPM(const char*src,ImgSpec s,int x,int y,int edge){
    if(!mapEdge(x,s.rodx1,s.rodx2,edge)||!mapEdge(y,s.rody1,s.rody2,edge)||!inside(s,x,y))return make_float4(0,0,0,0);
    float4 p=readRaw(src,s,x,y);p.w=s.assoc==2?1:clamp01(p.w);
    if(p.w==0)return make_float4(0,0,0,0);
    p.x=fin(p.x);p.y=fin(p.y);p.z=fin(p.z);
    if(s.assoc==1){p.x*=p.w;p.y*=p.w;p.z*=p.w;}return p;
}
__device__ float4 sample(const char*src,ImgSpec s,double x,double y,int edge){
    int ix=int(floor(x)),iy=int(floor(y));float a=float(x-ix),b=float(y-iy);
    return lerp4(lerp4(readPM(src,s,ix,iy,edge),readPM(src,s,ix+1,iy,edge),a),lerp4(readPM(src,s,ix,iy+1,edge),readPM(src,s,ix+1,iy+1,edge),a),b);
}
__device__ void writeRaw(char*dst,ImgSpec d,int x,int y,float4 p){
    float* q=reinterpret_cast<float*>(dst+static_cast<long long>(y-d.y1)*d.stride+16ll*(x-d.x1));q[0]=p.x;q[1]=p.y;q[2]=p.z;q[3]=p.w;
}
__device__ void writePM(char*dst,ImgSpec d,int x,int y,float4 p){
    p.w=clamp01(p.w);p.x=fin(p.x);p.y=fin(p.y);p.z=fin(p.z);if(p.w==0)p.x=p.y=p.z=0;
    if(d.assoc==1){if(p.w>1e-8f){p.x/=p.w;p.y/=p.w;p.z/=p.w;}else p.x=p.y=p.z=0;}
    if(d.assoc==2)p.w=1;p.x=fin(p.x);p.y=fin(p.y);p.z=fin(p.z);writeRaw(dst,d,x,y,p);
}
__device__ double cx(ImgSpec s,int x){return (x+.5)*s.par/s.sx;}
__device__ double cy(ImgSpec s,int y){return (y+.5)/s.sy;}
__device__ bool sameGeom(ImgSpec s,ImgSpec d){return s.par==d.par&&s.sx==d.sx&&s.sy==d.sy;}
__device__ float4 base(const char*src,ImgSpec s,ImgSpec d,int x,int y){
    return sameGeom(s,d)?readPM(src,s,x,y,0):sample(src,s,cx(d,x)*s.sx/s.par-.5f,cy(d,y)*s.sy-.5f,0);
}
__device__ bool active(ImgSpec d,WorkSpec w,int x,int y){return x<w.x2&&y<w.y2&&inside(d,x,y);}
extern "C" __global__ void anf_noise(const char*src,char*dst,const float*grid,ImgSpec s,ImgSpec d,NoiseSpec n,WorkSpec w){
    int x=w.x1+blockIdx.x*blockDim.x+threadIdx.x,y=w.y1+blockIdx.y*blockDim.y+threadIdx.y;
    if(!active(d,w,x,y))return;
    if(w.hasSrc&&w.mix==0&&sameGeom(s,d)&&s.assoc==d.assoc&&inside(s,x,y)){writeRaw(dst,d,x,y,readRaw(src,s,x,y));return;}
    float t=clamp01(float((gridGet(grid,n,cx(d,x),cy(d,y),0)-.5f)*w.contrast+.5+w.brightness));
    float4 c=make_float4(L(w.darkR,w.lightR,t),L(w.darkG,w.lightG,t),L(w.darkB,w.lightB,t),1);if(w.output==1)c=make_float4(t,t,t,1);
    float f=float(w.mix);bool replace=w.hasSrc&&f==1&&!w.preserve&&(n.pattern>=3||w.output!=0)&&(w.mode==0||w.output==2);
    float4 z=w.hasSrc&&!replace?base(src,s,d,x,y):make_float4(0,0,0,0);
    if(w.output==2){float a=t*(w.hasSrc&&w.preserve?z.w:1.f);float4 matte=make_float4(a,a,a,a);z=f==1?matte:lerp4(z,matte,f);}
    else if(replace)z=c;
    else if(!w.hasSrc)z=make_float4(c.x*f,c.y*f,c.z*f,f);
    else if(w.mode==1){z.x+=c.x*z.w*f;z.y+=c.y*z.w*f;z.z+=c.z*z.w*f;}
    else if(w.mode==2){z.x*=L(1,c.x,f);z.y*=L(1,c.y,f);z.z*=L(1,c.z,f);}
    else{float a=w.preserve?z.w:1;c.x*=a;c.y*=a;c.z*=a;c.w=a;z=lerp4(z,c,f);}
    writePM(dst,d,x,y,z);
}
extern "C" __global__ void anf_warp(const char*src,char*dst,const float*grid,ImgSpec s,ImgSpec d,NoiseSpec n,WorkSpec w){
    int x=w.x1+blockIdx.x*blockDim.x+threadIdx.x,y=w.y1+blockIdx.y*blockDim.y+threadIdx.y;
    if(!active(d,w,x,y))return;
    bool same=sameGeom(s,d);
    if(w.mix==0||w.amount==0){if(same&&s.assoc==d.assoc&&inside(s,x,y))writeRaw(dst,d,x,y,readRaw(src,s,x,y));else writePM(dst,d,x,y,base(src,s,d,x,y));return;}
    double X=cx(d,x),Y=cy(d,y),ux=(2.*gridGet(grid,n,X,Y,0)-1.)*w.amount,uy=(2.*gridGet(grid,n,X,Y,1)-1.)*w.amount;
    double l=cx(s,s.rodx1),r=cx(s,s.rodx2-1),b=cy(s,s.rody1),t=cy(s,s.rody2-1);
    if(w.direction==1)uy=0;else if(w.direction==2)ux=0;else if(w.direction==3){double dx=X-(l+r)*.5,dy=Y-(b+t)*.5,m=sqrt(dx*dx+dy*dy),mag=ux;ux=m>1e-8?mag*dx/m:0;uy=m>1e-8?mag*dy/m:0;}
    if(w.pin>0){float f=S(clamp01(float(fmin(fmin(X-l,r-X),fmin(Y-b,t-Y))/w.pin)));ux*=f;uy*=f;}
    if(ux==0&&uy==0&&same&&s.assoc==d.assoc&&inside(s,x,y)){writeRaw(dst,d,x,y,readRaw(src,s,x,y));return;}
    double kx=s.sx/s.par,ky=s.sy;
    float4 z=sample(src,s,same?x+ux*kx:(X+ux)*kx-.5f,same?y+uy*ky:(Y+uy)*ky-.5f,w.edge);
    if(w.mix<1)z=lerp4(base(src,s,d,x,y),z,w.mix);
    writePM(dst,d,x,y,z);
}

extern "C" __global__ void anf_copy(const char*src,char*dst,ImgSpec s,ImgSpec d,WorkSpec w){
    int x=w.x1+blockIdx.x*blockDim.x+threadIdx.x,y=w.y1+blockIdx.y*blockDim.y+threadIdx.y;
    if(!active(d,w,x,y))return;
    if(w.hasSrc&&sameGeom(s,d)&&s.assoc==d.assoc&&inside(s,x,y))writeRaw(dst,d,x,y,readRaw(src,s,x,y));
    else writePM(dst,d,x,y,w.hasSrc?base(src,s,d,x,y):make_float4(0,0,0,0));
}
extern "C" __global__ void anf_snapshot(const char*src,char*dst,ImgSpec s,ImgSpec d){
    int x=s.x1+blockIdx.x*blockDim.x+threadIdx.x,y=s.y1+blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=s.x2||y>=s.y2)return;writeRaw(dst,d,x,y,readRaw(src,s,x,y));
}
