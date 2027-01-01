#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <vector>
#include "pattern_shared.h"
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define ANF_SSE2 1
#endif
namespace anf {
struct Rect { int x1,y1,x2,y2; int w()const{return x2-x1;} int h()const{return y2-y1;} };
inline Rect intersect(Rect a,Rect b){return {std::max(a.x1,b.x1),std::max(a.y1,b.y1),std::min(a.x2,b.x2),std::min(a.y2,b.y2)};}
inline bool valid(Rect r){return r.w()>0&&r.h()>0;}
struct Pixel{float r,g,b,a;};
inline float finite(float x){return std::isfinite(x)?x:0.0f;}
inline float sat(float a){return std::clamp(finite(a),0.f,1.f);}
inline float mix(float a,float b,float t){return a+(b-a)*t;}
inline Pixel lerp(Pixel a,Pixel b,float t){return {mix(a.r,b.r,t),mix(a.g,b.g,t),mix(a.b,b.b,t),mix(a.a,b.a,t)};}
enum class Association { Premul, Straight, Opaque };
enum class Edge { Transparent=0, Clamp=1, Mirror=2, Wrap=3 };
struct Image {
    char* data=nullptr; Rect bounds{}, rod{}; ptrdiff_t rowBytes=0;
    Association association=Association::Premul;
    double par=1, scaleX=1, scaleY=1;
    Pixel raw(int x,int y) const {Pixel p;std::memcpy(&p,data+ptrdiff_t(y-bounds.y1)*rowBytes+ptrdiff_t(x-bounds.x1)*16,16);return p;}
    void putRaw(int x,int y,Pixel p)const{std::memcpy(data+ptrdiff_t(y-bounds.y1)*rowBytes+ptrdiff_t(x-bounds.x1)*16,&p,16);}
    double canonicalX(int x)const{return (x+.5)*par/scaleX;}
    double canonicalY(int y)const{return (y+.5)/scaleY;}
    bool contains(int x,int y)const{return x>=bounds.x1&&x<bounds.x2&&y>=bounds.y1&&y<bounds.y2;}
    bool containsRoD()const{return bounds.x1<=rod.x1&&bounds.x2>=rod.x2&&bounds.y1<=rod.y1&&bounds.y2>=rod.y2;}
    Pixel readPM(int x,int y)const{
        if(!contains(x,y))return {};
        Pixel p=raw(x,y);p.a=association==Association::Opaque?1.f:sat(p.a);
        p.r=finite(p.r);p.g=finite(p.g);p.b=finite(p.b);
        if(p.a==0)return {};
        if(association==Association::Straight){p.r*=p.a;p.g*=p.a;p.b*=p.a;}return p;
    }
    void putPM(int x,int y,Pixel p)const {
        p.a=sat(p.a);p.r=finite(p.r);p.g=finite(p.g);p.b=finite(p.b);
        if(p.a==0){p.r=p.g=p.b=0;}
        if(association==Association::Straight&&p.a>1e-8f){p.r/=p.a;p.g/=p.a;p.b/=p.a;}
        else if(association==Association::Straight){p.r=p.g=p.b=0;}
        if(association==Association::Opaque)p.a=1;
        p.r=finite(p.r);p.g=finite(p.g);p.b=finite(p.b);putRaw(x,y,p);
    }
};
inline int wrap(int v,int n){int z=v%n;return z<0?z+n:z;}
inline bool remap(int& v,int lo,int hi,Edge e){
    if(v>=lo&&v<hi)return true;
    if(hi<=lo||e==Edge::Transparent)return false;
    const int n=hi-lo;
    if(e==Edge::Clamp)v=std::clamp(v,lo,hi-1);
    else if(e==Edge::Wrap)v=lo+wrap(v-lo,n);
    else if(n<=1)v=lo;
    else{int z=wrap(v-lo,2*(n-1));v=lo+(z<n?z:2*(n-1)-z);}
    return true;
}
inline Pixel fetch(const Image& src,int x,int y,Edge e){
    if(!remap(x,src.rod.x1,src.rod.x2,e)||!remap(y,src.rod.y1,src.rod.y2,e))return {};
    return src.readPM(x,y);
}
#ifdef ANF_SSE2
inline __m128 pmLoad(const char*p,Association a){
    __m128 v=_mm_loadu_ps(reinterpret_cast<const float*>(p));
    const __m128 maxf=_mm_set1_ps(3.402823466e38f);
    const __m128 absmask=_mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
    v=_mm_and_ps(v,_mm_cmple_ps(_mm_and_ps(v,absmask),maxf));
    float alpha=a==Association::Opaque?1.f:sat(_mm_cvtss_f32(_mm_shuffle_ps(v,v,_MM_SHUFFLE(3,3,3,3))));
    if(alpha<=0)return _mm_setzero_ps();
    if(a==Association::Straight)v=_mm_mul_ps(v,_mm_set1_ps(alpha));
    const __m128 rgbMask=_mm_castsi128_ps(_mm_set_epi32(0,-1,-1,-1));
    return _mm_or_ps(_mm_and_ps(v,rgbMask),_mm_set_ps(alpha,0,0,0));
}
inline __m128 splerp(__m128 a,__m128 b,float t){return _mm_add_ps(a,_mm_mul_ps(_mm_sub_ps(b,a),_mm_set1_ps(t)));}
inline Pixel bilinearPM(const Image&s,int x,int y,float ax,float ay){
    const char*p=s.data+ptrdiff_t(y-s.bounds.y1)*s.rowBytes+ptrdiff_t(x-s.bounds.x1)*16;
    __m128 a=splerp(pmLoad(p,s.association),pmLoad(p+16,s.association),ax);
    __m128 b=splerp(pmLoad(p+s.rowBytes,s.association),pmLoad(p+s.rowBytes+16,s.association),ax);
    Pixel out;_mm_storeu_ps(&out.r,splerp(a,b,ay));return out;
}
#endif
inline Pixel sample(const Image& src,double px,double py,Edge e){
    int x=int(std::floor(px)),y=int(std::floor(py));float ax=float(px-x),ay=float(py-y);
    bool interior=x>=src.rod.x1&&y>=src.rod.y1&&x+1<src.rod.x2&&y+1<src.rod.y2&&src.contains(x,y)&&src.contains(x+1,y+1);
    Pixel a,b;
#ifdef ANF_SSE2
    if(interior)return bilinearPM(src,x,y,ax,ay);
#endif
    if(interior){a=lerp(src.readPM(x,y),src.readPM(x+1,y),ax);b=lerp(src.readPM(x,y+1),src.readPM(x+1,y+1),ax);}
    else {a=lerp(fetch(src,x,y,e),fetch(src,x+1,y,e),ax);b=lerp(fetch(src,x,y+1,e),fetch(src,x+1,y+1,e),ax);}
    return lerp(a,b,ay);
}
inline uint32_t avalanche(uint32_t u){ u^=u>>16;u*=0x7feb352du;u^=u>>15;u*=0x846ca68bu;u^=u>>16;return u; }
inline float lattice(int x,int y,int z,uint32_t seed){uint32_t h=seed ^ uint32_t(x)*0x9e3779b9u ^ uint32_t(y)*0x85ebca6bu ^ uint32_t(z)*0xc2b2ae35u;return float(avalanche(h)>>8)*(1.f/16777215.f);}
inline float smooth(float t){return t*t*(3.f-2.f*t);}
struct Settings{
    double size=96, stretch=1, angle=0, dx=0,dy=0, gain=.5, offsetPhase=0,speed=.25,loopSeconds=0;
    double time=0,fps=24;int octaves=4,seed=1,pattern=0; // smooth / turbulence / ridged
    double amount=18,pin=0,mix=1,contrast=1,brightness=0;
    int direction=0,edge=1,mode=0,preserve=0;
    double softness=.25;int output=0;
    std::array<float,3> low{0,0,0},high{1,1,1};
};
inline double clampFinite(double v,double lo,double hi,double fallback){return std::isfinite(v)?std::clamp(v,lo,hi):fallback;}
inline Settings sanitize(Settings p){
    p.size=clampFinite(p.size,2,2048,96);p.stretch=clampFinite(p.stretch,.125,8,1);p.angle=clampFinite(p.angle,-360,360,0);
    p.dx=clampFinite(p.dx,-100000,100000,0);p.dy=clampFinite(p.dy,-100000,100000,0);p.gain=clampFinite(p.gain,0,1,.5);
    p.offsetPhase=clampFinite(p.offsetPhase,-100000,100000,0);p.speed=clampFinite(p.speed,-10,10,0);p.loopSeconds=clampFinite(p.loopSeconds,0,600,0);
    p.fps=clampFinite(p.fps,1,240,24);p.time=clampFinite(p.time,-10000000,10000000,0);
    p.octaves=std::clamp(p.octaves,1,6);p.pattern=std::clamp(p.pattern,0,5);p.amount=clampFinite(p.amount,0,300,18);
    p.pin=clampFinite(p.pin,0,1000,0);p.mix=clampFinite(p.mix,0,1,1);p.contrast=clampFinite(p.contrast,0,4,1);p.brightness=clampFinite(p.brightness,-1,1,0);
    p.direction=std::clamp(p.direction,0,3);p.edge=std::clamp(p.edge,0,3);p.mode=std::clamp(p.mode,0,2);p.preserve=!!p.preserve;
    p.softness=clampFinite(p.softness,0,1,.25);p.output=std::clamp(p.output,0,2);
    for(auto&v:p.low)v=finite(v);for(auto&v:p.high)v=finite(v);return p;
}
inline double gridPitch(Settings s){
    if(s.pattern<3)return std::clamp(s.size*std::min(1.,s.stretch)/double(1<<std::max(1,s.octaves)),1.,8.);
    return std::clamp(s.size*std::min(1.,s.stretch)/double(std::max(12,1<<std::max(1,s.octaves))),1.,s.pattern==5?3.:2.);
}
struct Noise {
    Settings s;
    double c,sn, phase; bool cycle;
    explicit Noise(Settings p):s(sanitize(p)){
        double theta=s.angle*3.141592653589793/180.;c=std::cos(theta);sn=std::sin(theta);
        cycle=s.loopSeconds>0;
        phase=s.offsetPhase+(s.time/s.fps)*(cycle?1./s.loopSeconds:s.speed);
        if(cycle)phase=(phase-std::floor(phase))*4.; // 4 time lattice spans; periodic endpoint/slope
    }
    float field(double x,double y,uint32_t salt,pf::FieldCache* cache=nullptr)const{
        x+=s.dx;y+=s.dy;
        double u=(c*x-sn*y)/(s.size*s.stretch),v=(sn*x+c*y)/s.size;
        if(s.pattern>=3){
            int zi=int(std::floor(phase));float t=smooth(float(phase-zi));
            int z0=cycle?wrap(zi,4):zi,z1=cycle?wrap(zi+1,4):zi+1;
            return pf::evaluate(s.pattern,u,v,z0,z1,t,uint32_t(s.seed)^salt,s.octaves,float(s.gain),float(s.softness),float(gridPitch(s)/(s.size*std::min(1.,s.stretch))),cache);
        }
        float z=0,w=1,ws=0;
        for(int i=0;i<s.octaves;++i){
            int xi=int(std::floor(u)),yi=int(std::floor(v)),zi=int(std::floor(phase));
            float a=smooth(float(u-xi)),b=smooth(float(v-yi)),t=smooth(float(phase-zi));
            int z0=cycle?wrap(zi,4):zi,z1=cycle?wrap(zi+1,4):zi+1;
            uint32_t seed=uint32_t(s.seed)^salt^uint32_t(i)*0x27d4eb2du;
            auto f=[&](int zz){return mix(mix(lattice(xi,yi,zz,seed),lattice(xi+1,yi,zz,seed),a),mix(lattice(xi,yi+1,zz,seed),lattice(xi+1,yi+1,zz,seed),a),b);};
            float n=mix(f(z0),f(z1),t);
            if(s.pattern==1)n=std::abs(2*n-1);else if(s.pattern==2)n=1-std::abs(2*n-1);
            z+=n*w;ws+=w;u*=2;v*=2;w*=float(s.gain);
        }return z/ws;
    }
};
using Rows=std::function<void(int,int)>;
using Parallel=std::function<void(int,int,const Rows&)>;
inline void serial(int a,int b,const Rows&work){work(a,b);}
struct Grid {
    int gx,gy,w,h,components;
    double pitch; std::vector<float> v;
    Grid(const Noise& n,const Image& dst,Rect r,int comps,const Parallel& parallel):components(comps){
        // Fixed canonical lattice for same physical point across ROI/tiles/proxy. Fine pitches cost more.
        pitch=gridPitch(n.s);
        gx=int(std::floor(dst.canonicalX(r.x1)/pitch));gy=int(std::floor(dst.canonicalY(r.y1)/pitch));
        int xmax=int(std::floor(dst.canonicalX(r.x2-1)/pitch))+1,ymax=int(std::floor(dst.canonicalY(r.y2-1)/pitch))+1;
        w=xmax-gx+1; h=ymax-gy+1;
        if(w<=0||h<=0||uint64_t(w)*h*components>64000000ull)throw std::runtime_error("noise grid too large");
        v.resize(size_t(w)*h*components);
        parallel(0,h,[&](int a,int b){pf::FieldCache caches[2];for(int y=a;y<b;y++)for(int x=0;x<w;x++){
            size_t k=(size_t(y)*w+x)*components;
            v[k]=n.field((x+gx)*pitch,(y+gy)*pitch,0x2d31415du,n.s.pattern>=3?&caches[0]:nullptr);
            if(components==2)v[k+1]=n.field((x+gx)*pitch,(y+gy)*pitch,0xd35a2c17u,n.s.pattern>=3?&caches[1]:nullptr);
        }});
    }
    struct Axis{int cell;float fraction;double canonical;};
    Axis xAxis(double x)const{double u=x/pitch;int i=int(std::floor(u));return{i-gx,float(u-i),x};}
    Axis yAxis(double y)const{double u=y/pitch;int i=int(std::floor(u));return{i-gy,float(u-i),y};}
    std::vector<Axis> axisX(const Image&d,Rect r)const{std::vector<Axis> a; a.reserve(r.w());for(int x=r.x1;x<r.x2;x++)a.push_back(xAxis(d.canonicalX(x)));return a;}
    float get(Axis x,Axis y,int c)const{
        size_t k=(size_t(y.cell)*w+size_t(x.cell))*components+c;
        return mix(mix(v[k],v[k+components],x.fraction),mix(v[k+w*components],v[k+(w+1)*components],x.fraction),y.fraction);
    }
};
inline bool sameGeometry(const Image&a,const Image&b){return a.par==b.par&&a.scaleX==b.scaleX&&a.scaleY==b.scaleY;}
inline Pixel baseAt(const Image& src,const Image& dst,int x,int y){
    if(sameGeometry(src,dst))return src.readPM(x,y);
    return sample(src,dst.canonicalX(x)*src.scaleX/src.par-.5,dst.canonicalY(y)*src.scaleY-.5,Edge::Transparent);
}
inline void identity(const Image&src,const Image&dst,Rect win,const Parallel& parallel){
    parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;++y)for(int x=win.x1;x<win.x2;++x){
        if(sameGeometry(src,dst)&&src.association==dst.association&&src.contains(x,y))dst.putRaw(x,y,src.raw(x,y));
        else dst.putPM(x,y,baseAt(src,dst,x,y));
    }});
}
inline void noiseRender(const Image*src,const Image&dst,Rect win,Settings params,const Parallel& parallel=serial){
    win=intersect(win,dst.bounds);if(!valid(win))return;Noise n(params);const auto&s=n.s;
    if(src&&s.mix==0){identity(*src,dst,win,parallel);return;}
    if(!src&&s.mix==0){parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;++y)for(int x=win.x1;x<win.x2;++x)dst.putPM(x,y,{});});return;}
    Grid grid(n,dst,win,1,parallel);auto axis=grid.axisX(dst,win);
    parallel(win.y1,win.y2,[&](int a,int b){for(int y=a;y<b;++y){auto by=grid.yAxis(dst.canonicalY(y));for(int x=win.x1;x<win.x2;++x){
        float t=sat(float((grid.get(axis[x-win.x1],by,0)-.5f)*s.contrast+.5+s.brightness));
        Pixel col{mix(s.low[0],s.high[0],t),mix(s.low[1],s.high[1],t),mix(s.low[2],s.high[2],t),1};if(s.output==1) col={t,t,t,1};
        float f=float(s.mix);
        bool replace=src&&f==1&&!s.preserve&&(s.pattern>=3||s.output!=0)&&(s.mode==0||s.output==2);
        Pixel z=src&&!replace?baseAt(*src,dst,x,y):Pixel{};
        if(s.output==2){float a=t*(src&&s.preserve?z.a:1.f);Pixel matte{a,a,a,a};dst.putPM(x,y,f==1?matte:lerp(z,matte,f));}
        else if(replace)dst.putPM(x,y,col);
        else if(!src)dst.putPM(x,y,{col.r*f,col.g*f,col.b*f,f});
        else if(s.mode==1){ // additive color, coverage unchanged
            dst.putPM(x,y,{z.r+col.r*z.a*f,z.g+col.g*z.a*f,z.b+col.b*z.a*f,z.a});
        }else if(s.mode==2){ // multiply color, coverage unchanged
            dst.putPM(x,y,{z.r*mix(1,col.r,f),z.g*mix(1,col.g,f),z.b*mix(1,col.b,f),z.a});
        }else{
            float ca=s.preserve?z.a:1;col.r*=ca;col.g*=ca;col.b*=ca;col.a=ca;dst.putPM(x,y,lerp(z,col,f));
        }
    }}});
}
inline void warpRender(const Image&src,const Image&dst,Rect win,Settings params,const Parallel& parallel=serial){
    win=intersect(win,dst.bounds);if(!valid(win))return;Noise n(params);const auto&s=n.s;
    if(s.mix==0||s.amount==0){identity(src,dst,win,parallel);return;}
    Grid grid(n,dst,win,2,parallel);auto axis=grid.axisX(dst,win);double amount=s.amount;
    double l=src.canonicalX(src.rod.x1),r=src.canonicalX(src.rod.x2-1),b=src.canonicalY(src.rod.y1),t=src.canonicalY(src.rod.y2-1);
    const Edge edge=Edge(s.edge);
    const bool match=sameGeometry(src,dst);const double kx=src.scaleX/src.par,ky=src.scaleY;
    parallel(win.y1,win.y2,[&](int a,int q){for(int y=a;y<q;++y){double cy=dst.canonicalY(y);auto by=grid.yAxis(cy);for(int x=win.x1;x<win.x2;++x){
        auto ax=axis[x-win.x1];double cx=ax.canonical,ux=(2.*grid.get(ax,by,0)-1.)*amount,uy=(2.*grid.get(ax,by,1)-1.)*amount;
        if(s.direction==1)uy=0;else if(s.direction==2)ux=0;else if(s.direction==3){double dx=cx-(l+r)*.5,dy=cy-(b+t)*.5,norm=std::hypot(dx,dy);double mag=ux;ux=norm>1e-8?mag*dx/norm:0;uy=norm>1e-8?mag*dy/norm:0;}
        if(s.pin>0){float f=smooth(sat(float(std::min({cx-l,r-cx,cy-b,t-cy})/s.pin)));ux*=f;uy*=f;}
        if(ux==0&&uy==0&&sameGeometry(src,dst)&&src.association==dst.association&&src.contains(x,y)){dst.putRaw(x,y,src.raw(x,y));continue;}
        Pixel z=sample(src,match?x+ux*kx:(cx+ux)*kx-.5,match?y+uy*ky:(cy+uy)*ky-.5,edge);
        if(s.mix<1)z=lerp(baseAt(src,dst,x,y),z,float(s.mix));
        dst.putPM(x,y,z);
    }}});
}
} // namespace anf
