// Independent selected-palette component-constrained continuous shading.
// SPDX-License-Identifier: Apache-2.0
#include "cel_palette.h"
#include "animecomp/cel_blur_render_pool.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>
#include <numeric>
#include <stdexcept>
using animecomp::adjacent_detail::RenderPool;
namespace celpalette {
namespace {
using F4=std::array<float,4>;
using D4=std::array<double,4>;
struct Label{uint8_t group=0,anchor=255;};
struct Comp{int x0=0,y0=0,x1=0,y1=0,n=0;unsigned bits=0;int group=0;bool active=false;std::array<int,3> rx{},ry{};int field=-1;};
struct Run{int lo,hi,id;};
struct FieldData{float sigma=0;std::array<D4,8> sum{};std::array<RGB,8> avg{};std::vector<float> lut;int cutoff=0;std::array<float,8> radii{};std::array<int,8> counts{};std::array<double,8> perimeter{};};
float finite(float x,float fallback=0){return std::isfinite(x)?x:fallback;}
float sat(float x){return std::clamp(finite(x),0.f,1.f);}
float delta(RGB a,RGB b){return std::max({std::abs(a.r-b.r),std::abs(a.g-b.g),std::abs(a.b-b.b)});}
RGB straight(Pixel x,bool pm){if(pm&&x.a>1e-6f)return {x.r/x.a,x.g/x.a,x.b/x.a};return {x.r,x.g,x.b};}
bool valid(Pixel p){return std::isfinite(p.r)&&std::isfinite(p.g)&&std::isfinite(p.b)&&std::isfinite(p.a)&&p.a>1e-6f&&p.a<=1.f;}
int pop(unsigned x){int n=0;while(x){x&=x-1;++n;}return n;}
int groupOf(int i,const Params&p){return i<p.first?1:2;}
float coverage(const float* a,const float* b,int g,int i,float alpha,const Params&p){
    const float* q=g==1?a:b;if(!q)return 1.f;
    float v=finite(q[i]);return p.extractedLayerAlpha?sat(v/alpha):sat(v);
}
bool onPair(RGB p,RGB a,RGB b,float tol){
    float dr=b.r-a.r,dg=b.g-a.g,db=b.b-a.b;
    float den=dr*dr+dg*dg+db*db;if(den<=4*tol*tol)return false;
    float t=((p.r-a.r)*dr+(p.g-a.g)*dg+(p.b-a.b)*db)/den;
    if(!(t>0&&t<1))return false;
    return delta(p,{a.r+t*dr,a.g+t*dg,a.b+t*db})<=tol;
}
template<class F>void neigh4(int i,int w,int h,F fn){int x=i%w,y=i/w;if(x>0)fn(i-1);if(x+1<w)fn(i+1);if(y>0)fn(i-w);if(y+1<h)fn(i+w);}
std::array<int,3> boxRadii(float sigma) {
    // Three odd-width boxes fit Gaussian variance. Radius zero gives identity pass.
    if(!(sigma>.25f))return {0,0,0};
    const double ideal=std::sqrt(4.*double(sigma)*sigma+1.);
    int low=int(std::floor(ideal));if((low&1)==0)--low;low=std::max(1,low);
    int high=low+2;double m=(12.*double(sigma)*sigma-3.*low*low-12.*low-9.)/(-4.*low-4.);
    int n=std::clamp(int(std::round(m)),0,3);
    return { (n>=1?low:high)/2,(n>=2?low:high)/2,(n>=3?low:high)/2};
}
struct Scratch{
 std::vector<Label> labels;
 std::vector<uint8_t> maybe,eligible;
 std::vector<float> cov;
 std::vector<int> ids,queue;
 std::vector<Comp> comps;std::vector<FieldData> fields;
 std::vector<F4> a,b,hold,other;
 std::vector<unsigned char> contributors;std::vector<int> distance;std::vector<float> maxOther;
 std::vector<std::vector<Run>> rows,cols;
};
void buildRuns(const std::vector<int>&ids,const std::vector<Comp>&comps,int w,int h,bool hor,std::vector<std::vector<Run>>& dst,RenderPool& pool){
 int n=hor?w:h,lines=hor?h:w;dst.resize(lines);
 pool.ranges(lines,size_t(w)*h>=65536,[&](int64_t st,int64_t end){
 for(int line=int(st);line<int(end);++line){
  auto& rr=dst[line];rr.clear();size_t base=hor?size_t(line)*w:size_t(line),stride=hor?1:size_t(w);
  for(int s=0;s<n;){
   int id=ids[base+size_t(s)*stride];int e=s+1;while(e<n&&ids[base+size_t(e)*stride]==id)++e;
   if(id>=0&&comps[id].active)rr.push_back({s,e,id});
   s=e;
  }
 }});
}
void boxAxis(const std::vector<F4>&in,std::vector<F4>&out,const std::vector<std::vector<Run>>&runs,const std::vector<Comp>&comps,int w,int h,bool hor,int pass,RenderPool&pool){
 int n=hor?w:h,lines=hor?h:w;size_t stride=hor?1:size_t(w);
 pool.ranges(lines,size_t(w)*h>=65536,[&](int64_t st,int64_t end){
  for(int line=int(st);line<int(end);++line){
   size_t base=hor?size_t(line)*w:size_t(line);
   for(auto r:runs[line]){
    int rad=(hor?comps[r.id].rx:comps[r.id].ry)[pass];
    if(rad==0){for(int x=r.lo;x<r.hi;++x)out[base+size_t(x)*stride]=in[base+size_t(x)*stride];continue;}
    const double inv=1./(2*rad+1);
    D4 sum{};int L=r.lo,R=std::min(r.hi-1,r.lo+rad);
    for(int j=L;j<=R;++j)for(int c=0;c<4;++c)sum[c]+=in[base+size_t(j)*stride][c];
    for(int x=r.lo;x<r.hi;++x){
      int extraL=r.lo==0?std::max(0,rad-x):0;
      int extraR=r.hi==n?std::max(0,x+rad-(n-1)):0;
      F4 v{};for(int c=0;c<4;++c)v[c]=float((sum[c]+double(extraL)*in[base+size_t(r.lo)*stride][c]+double(extraR)*in[base+size_t(r.hi-1)*stride][c])*inv);
      out[base+size_t(x)*stride]=v;
      int nL=std::max(r.lo,x+1-rad),nR=std::min(r.hi-1,x+1+rad);
      if(nL>L&&L<r.hi){for(int c=0;c<4;++c)sum[c]-=in[base+size_t(L)*stride][c];L=nL;}
      if(nR>R&&R+1<r.hi){++R;for(int c=0;c<4;++c)sum[c]+=in[base+size_t(R)*stride][c];}
    }
   }
  }
 });
}
struct Kernel{int r=0;std::vector<double> k,prefix;};
Kernel makeGaussian(float sigma){
 Kernel z; if(!(sigma>.01f)){z.k={1.};z.prefix={0.,1.};return z;}
 z.r=int(std::ceil(3*sigma));z.k.resize(2*z.r+1);z.prefix.resize(2*z.r+2);
 double sum=0;for(int j=-z.r;j<=z.r;++j){double a=std::exp(-.5*double(j)*j/(double(sigma)*sigma));z.k[j+z.r]=a;sum+=a;}
 for(size_t k=0;k<z.k.size();++k){z.k[k]/=sum;z.prefix[k+1]=z.prefix[k]+z.k[k];}return z;
}
void gaussianAxis(const std::vector<F4>&in,std::vector<F4>&out,const std::vector<std::vector<Run>>&runs,int w,int h,bool hor,const Kernel& k,RenderPool&pool){
 int n=hor?w:h,lines=hor?h:w;size_t stride=hor?1:size_t(w);
 pool.ranges(lines,size_t(w)*h>=65536,[&](int64_t st,int64_t end){
 for(int line=int(st);line<int(end);++line){size_t base=hor?size_t(line)*w:size_t(line);
  for(auto r:runs[line])for(int x=r.lo;x<r.hi;++x){
   D4 sum{};int a=std::max(r.lo,x-k.r),b=std::min(r.hi-1,x+k.r);
   for(int j=a;j<=b;++j){double q=k.k[j-x+k.r];auto v=in[base+size_t(j)*stride];for(int c=0;c<4;++c)sum[c]+=q*v[c];}
   double pre=r.lo==0&&x<k.r?k.prefix[k.r-x]:0;
   double tail=r.hi==n&&x+k.r>=n?1.-k.prefix[n-x+k.r]:0;
   F4 v{};for(int c=0;c<4;++c)v[c]=float(sum[c]+pre*in[base+size_t(r.lo)*stride][c]+tail*in[base+size_t(r.hi-1)*stride][c]);
   out[base+size_t(x)*stride]=v;
  }
 }});
}

// Region field: exact bounded shortest paths on actual selected 4/8-connected geometry.
// No diagonal corner-cut through ink, holes or unrelated third colors. Distances seed actual
// palette cores simultaneously; all selected colors contribute once (not pairwise over).
void fieldGeodesic(const Pixel* input,int w,int h,bool pm,const Params&p,Scratch&q,Result&out,RenderPool&pool){
 int n=w*h;float px=std::clamp(p.par/p.scaleX,.125f,32.f),py=std::clamp(1.f/p.scaleY,.125f,32.f);
 const int dx=std::max(1,int(std::round(px*10))),dy=std::max(1,int(std::round(py*10))),dc=std::max({dx,dy,int(std::round(std::sqrt(px*px+py*py)*10))});
 int maxCut=0;
 for(auto&c:q.comps)if(c.active){
  auto& f=q.fields[c.field];double area=double(c.n)*px*py;
  // Width is a minimum, not a global neutralizing blur. Adaptive size is based on
  // area-equivalent radius, so long thin hair strands don't acquire an enormous radius.
  f.sigma=std::min(256.f,std::max(std::max(.5f,p.width*.5f),float(.10*std::sqrt(area))));
  int dist=int(std::ceil(3*f.sigma*10));f.cutoff=dist;maxCut=std::max(maxCut,dist);f.lut.resize(dist+1);
  for(int j=0;j<=dist;++j){
    double t=double(j)/(double(f.sigma)*10.);double w0=std::exp(-.5*t*t);
    // Smooth compact taper (2.5--3 sigma), prevents a visible finite-support ring.
    if(t>2.5){double z=std::clamp((3.-t)*2.,0.,1.);w0*=z*z*(3.-2.*z);}
    f.lut[j]=float(w0);
  }
  for(int k=0;k<8;++k)if(f.sum[k][3]>0)f.avg[k]={float(f.sum[k][0]/f.sum[k][3]),float(f.sum[k][1]/f.sum[k][3]),float(f.sum[k][2]/f.sum[k][3])};
 }
 q.a.assign(n,F4{});q.contributors.assign(n,0);q.distance.resize(n);
 std::vector<std::vector<int>> buckets(maxCut+1);
 const int inf=std::numeric_limits<int>::max()/4;
 for(int color=0;color<p.first+p.second;++color){
  int g=groupOf(color,p);
  std::fill(q.distance.begin(),q.distance.end(),inf);
  bool any=false;auto& b0=buckets[0];b0.clear();
  // Seed only boundary members. All other anchor pixels are still exact distance zero.
  for(int i=0;i<n;++i){int id=q.ids[i];if(id<0||!q.comps[id].active||q.comps[id].group!=g||q.labels[i].anchor!=color)continue;
   q.distance[i]=0;bool boundary=false;neigh4(i,w,h,[&](int j){if(q.ids[j]==id&&q.labels[j].anchor!=color)boundary=true;});
   if(boundary)b0.push_back(i);
   any=true;
  }
  if(!any)continue;
  for(int d=0;d<=maxCut;++d){
   auto& bucket=buckets[d];
   for(size_t k=0;k<bucket.size();++k){int i=bucket[k];if(q.distance[i]!=d)continue;int id=q.ids[i],x=i%w,y=i/w;auto& c=q.comps[id];auto& f=q.fields[c.field];
    auto offer=[&](int u,int cost){int nd=d+cost;if(q.ids[u]==id&&nd<=f.cutoff&&nd<q.distance[u]){q.distance[u]=nd;buckets[nd].push_back(u);}};
    if(x>0)offer(i-1,dx);if(x+1<w)offer(i+1,dx);if(y>0)offer(i-w,dy);if(y+1<h)offer(i+w,dy);
    if(x>0&&y>0&&q.ids[i-1]==id&&q.ids[i-w]==id)offer(i-w-1,dc);
    if(x+1<w&&y>0&&q.ids[i+1]==id&&q.ids[i-w]==id)offer(i-w+1,dc);
    if(x>0&&y+1<h&&q.ids[i-1]==id&&q.ids[i+w]==id)offer(i+w-1,dc);
    if(x+1<w&&y+1<h&&q.ids[i+1]==id&&q.ids[i+w]==id)offer(i+w+1,dc);
   }
   bucket.clear();
  }
  pool.ranges(n,n>=65536,[&](int64_t start,int64_t end){for(int i=int(start);i<int(end);++i){
    int id=q.ids[i];if(id<0||!q.comps[id].active||q.distance[i]>=inf)continue;
    auto& c=q.comps[id];auto& f=q.fields[c.field];int d=q.distance[i];if(d>f.cutoff||!(f.sum[color][3]>0))continue;
    float weight=f.lut[d];if(weight<=1e-8f)continue;
    RGB v=f.avg[color];auto& a=q.a[i];a[0]+=v.r*weight;a[1]+=v.g*weight;a[2]+=v.b*weight;a[3]+=weight;++q.contributors[i];
  }});
 }
 // Field is separate from spatial filtering of source alpha/texture. Preserve actual source
 // residual relative to its color core, and use explicit replacement (alpha stays original).
 std::atomic<int> changed{0};
 pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){int count=0;
  for(int i=int(st);i<int(en);++i){int id=q.ids[i];if(id<0||!q.comps[id].active||q.contributors[i]<2||q.a[i][3]<=1e-12f)continue;
   Pixel src=input[i];RGB orig=straight(src,pm);auto& z0=q.a[i];RGB v{z0[0]/z0[3],z0[1]/z0[3],z0[2]/z0[3]};
   RGB base=orig;int j=q.labels[i].anchor;if(j<8&&q.fields[q.comps[id].field].sum[j][3]>0)base=q.fields[q.comps[id].field].avg[j];
   // Retain the small actual source residual, so palette picking doesn't replace existing color nuance.
   float amount=p.amount*q.cov[i]*(pm?src.a:1.f);
   Pixel z=src;z.r+=(v.r-base.r)*amount;z.g+=(v.g-base.g)*amount;z.b+=(v.b-base.b)*amount;
   if(std::isfinite(z.r)&&std::isfinite(z.g)&&std::isfinite(z.b)){out.pixels[i]=z;if(std::memcmp(&z,&src,16))++count;}
  }
  changed.fetch_add(count,std::memory_order_relaxed);
 });
 out.changed=changed.load();
}
void fieldSigned(const Pixel* input,int w,int h,bool pm,const Params&p,Scratch&q,Result&out,RenderPool&pool){
 int n=w*h;float px=std::clamp(p.par/p.scaleX,.125f,32.f),py=std::clamp(1.f/p.scaleY,.125f,32.f);
 // Twice the previous fixed-point distance units. Orthogonal grid costs
 // remain even, permitting exact half-cell seeds for actual horizontal and
 // vertical color contact faces under anisotropic proxy/PAR.
 const int dx=2*std::max(1,int(std::round(px*10))),dy=2*std::max(1,int(std::round(py*10))),dc=std::max({dx,dy,2*int(std::round(std::sqrt(px*px+py*py)*10))});

 const float baseR=std::max(.5f,p.width*.5f);
 for(auto&f:q.fields){f.counts.fill(0);f.perimeter.fill(0);}
 // Approximate color-plane thickness from real anchor area/perimeter. Optional
 // pair-specific width avoids broad smoothing erasing intentional narrow tones.
 if(p.narrowProtection>0.f)for(int i=0;i<n;++i){
  int id=q.ids[i];if(id<0||!q.comps[id].active)continue;int a=q.labels[i].anchor;if(a>=8)continue;
  auto&f=q.fields[q.comps[id].field];++f.counts[a];int x=i%w,y=i/w;
  auto same=[&](int j){return q.ids[j]==id&&q.labels[j].anchor==a;};
  if(x==0||!same(i-1))f.perimeter[a]+=py;if(x+1==w||!same(i+1))f.perimeter[a]+=py;
  if(y==0||!same(i-w))f.perimeter[a]+=px;if(y+1==h||!same(i+w))f.perimeter[a]+=px;
 }
 int maxCut=0;
 for(auto&c:q.comps)if(c.active){
  auto& f=q.fields[c.field];f.cutoff=int(std::ceil(baseR*20));maxCut=std::max(maxCut,f.cutoff);
  for(int k=0;k<8;++k){
   f.radii[k]=baseR;
   if(p.narrowProtection>0.f&&f.counts[k]>0&&f.perimeter[k]>0){
    const float thin=std::max(.5f,std::min(baseR,float(2.*double(f.counts[k])*px*py/f.perimeter[k])));
    // Interpolate in radius ratio, not absolute pixels: the control is usable
    // at large Width values and a restricted tone never widens the base width.
    f.radii[k]=p.narrowProtection>=1.f?thin:baseR*std::pow(thin/baseR,p.narrowProtection);
   }
   if(f.sum[k][3]>0)f.avg[k]=p.colors[k]; // explicit selected colors, source residual is retained
  }
 }
 q.a.assign(n,F4{});q.contributors.assign(n,0);q.distance.resize(n);q.maxOther.assign(n,0);
 std::vector<std::vector<int>> buckets(maxCut+1);
 const int inf=std::numeric_limits<int>::max()/4;
 for(int color=0;color<p.first+p.second;++color){
  int g=groupOf(color,p);
  std::fill(q.distance.begin(),q.distance.end(),inf);
  bool any=false;
  // Seed actual shared FACE distance, not anchor-center distance minus one
  // isotropic half-pixel. This is crucial when PAR/renderScale are unequal.
  for(int i=0;i<n;++i){int id=q.ids[i];if(id<0||!q.comps[id].active||q.comps[id].group!=g||q.labels[i].anchor!=color)continue;
   q.distance[i]=0;const int x=i%w,y=i/w;const int cutoff=q.fields[q.comps[id].field].cutoff;
   auto seed=[&](int j,int c){
    if(q.ids[j]==id&&q.labels[j].anchor!=color&&c<=cutoff&&c<q.distance[j]){q.distance[j]=c;buckets[c].push_back(j);any=true;}
   };
   if(x>0)seed(i-1,dx/2);if(x+1<w)seed(i+1,dx/2);
   if(y>0)seed(i-w,dy/2);if(y+1<h)seed(i+w,dy/2);
  }
  if(!any)continue;
  for(int d=0;d<=maxCut;++d){
   auto& bucket=buckets[d];
   for(size_t k=0;k<bucket.size();++k){int i=bucket[k];if(q.distance[i]!=d)continue;int id=q.ids[i],x=i%w,y=i/w;auto& c=q.comps[id];auto& f=q.fields[c.field];
    auto offer=[&](int u,int cost){int nd=d+cost;if(q.ids[u]==id&&nd<=f.cutoff&&nd<q.distance[u]){q.distance[u]=nd;buckets[nd].push_back(u);}};
    if(x>0)offer(i-1,dx);if(x+1<w)offer(i+1,dx);if(y>0)offer(i-w,dy);if(y+1<h)offer(i+w,dy);
    if(x>0&&y>0&&q.ids[i-1]==id&&q.ids[i-w]==id)offer(i-w-1,dc);
    if(x+1<w&&y>0&&q.ids[i+1]==id&&q.ids[i-w]==id)offer(i-w+1,dc);
    if(x>0&&y+1<h&&q.ids[i-1]==id&&q.ids[i+w]==id)offer(i+w-1,dc);
    if(x+1<w&&y+1<h&&q.ids[i+1]==id&&q.ids[i+w]==id)offer(i+w+1,dc);
   }
   bucket.clear();
  }
  pool.ranges(n,n>=65536,[&](int64_t start,int64_t end){for(int i=int(start);i<int(end);++i){
    int id=q.ids[i];if(id<0||!q.comps[id].active||q.distance[i]>=inf)continue;
    auto& c=q.comps[id];auto& f=q.fields[c.field];int d=q.distance[i];if(d>f.cutoff||!(f.sum[color][3]>0))continue;
    const int own=q.labels[i].anchor;if(own==color)continue;
    const float R=20.f*(own<8?std::min(f.radii[color],f.radii[own]):f.radii[color]);
    const float t=std::clamp((R-float(d))/(2.f*R),0.f,1.f);
    const float weight=t*t*(3.f-2.f*t);if(weight<=1e-8f)continue;
    q.maxOther[i]=std::max(q.maxOther[i],weight);
    RGB v=f.avg[color];auto& a=q.a[i];a[0]+=v.r*weight;a[1]+=v.g*weight;a[2]+=v.b*weight;a[3]+=weight;++q.contributors[i];
  }});
 }
 // Own-side score is complementary to nearest normalized opposite side.
 // Two colors produce a signed smoothstep, rather than normalized unsigned
 // distance's flat midtone. Multiple colors are normalized once at composition.
 pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){for(int i=int(st);i<int(en);++i){
  int id=q.ids[i],own=q.labels[i].anchor;if(id<0||!q.comps[id].active||own>=8)continue;
  auto&f=q.fields[q.comps[id].field];if(f.sum[own][3]<=0)continue;
  float weight=1.f-q.maxOther[i];if(weight<=1e-8f)continue;
  RGB v=f.avg[own];auto&a=q.a[i];a[0]+=v.r*weight;a[1]+=v.g*weight;a[2]+=v.b*weight;a[3]+=weight;++q.contributors[i];
 }});
 // Field is separate from spatial filtering of source alpha/texture. Preserve actual source
 // residual relative to its color core, and use explicit replacement (alpha stays original).
 std::atomic<int> changed{0};
 pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){int count=0;
  for(int i=int(st);i<int(en);++i){int id=q.ids[i];if(id<0||!q.comps[id].active||q.contributors[i]<2||q.a[i][3]<=1e-12f)continue;
   Pixel src=input[i];RGB orig=straight(src,pm);auto& z0=q.a[i];RGB v{z0[0]/z0[3],z0[1]/z0[3],z0[2]/z0[3]};
   RGB base=orig;int j=q.labels[i].anchor;if(j<8&&q.fields[q.comps[id].field].sum[j][3]>0)base=q.fields[q.comps[id].field].avg[j];
   // Retain the small actual source residual, so palette picking doesn't replace existing color nuance.
   float amount=p.amount*q.cov[i]*(pm?src.a:1.f);
   Pixel z=src;z.r+=(v.r-base.r)*amount;z.g+=(v.g-base.g)*amount;z.b+=(v.b-base.b)*amount;
   if(std::isfinite(z.r)&&std::isfinite(z.g)&&std::isfinite(z.b)){out.pixels[i]=z;if(std::memcmp(&z,&src,16))++count;}
  }
  changed.fetch_add(count,std::memory_order_relaxed);
 });
 out.changed=changed.load();
}
// Same solver as v0.1, with either canvas or exact guarded component dimensions.
bool applySolver(const Pixel* input,int w,int h,bool pm,const Params&p,Scratch&q,Result&out,RenderPool&pool){
 const size_t n=size_t(w)*h; if(p.mode==ContinuousField){fieldGeodesic(input,w,h,pm,p,q,out,pool);return true;}
 if(p.mode==LocalSmooth){fieldSigned(input,w,h,pm,p,q,out,pool);return true;}
 buildRuns(q.ids,q.comps,w,h,true,q.rows,pool);buildRuns(q.ids,q.comps,w,h,false,q.cols,pool);
 
 // Carry premultiplied numerator + coverage as four channels. AA stays straight-color weighted.
 // Weight normalization is applied once at composition; no Over and no alpha changes.
 q.a.resize(n);q.b.resize(n);q.hold.resize(n);q.other.resize(n);
 pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){for(int i=int(st);i<int(en);++i){
   F4 f{};int id=q.ids[i];if(id>=0&&q.comps[id].active){Pixel s=input[i];RGB c=straight(s,pm);float wt=s.a*q.cov[i];f={c.r*wt,c.g*wt,c.b*wt,wt};}q.a[i]=f;
 }});
 q.hold=q.a;
 if(p.mode==ClassicGaussian){
   auto kx=makeGaussian(std::min(256.f,std::max(.5f,p.width*.5f)*std::clamp(p.scaleX/p.par,.001f,8.f)));
   auto ky=makeGaussian(std::min(256.f,std::max(.5f,p.width*.5f)*std::clamp(p.scaleY,.001f,8.f)));
   // Exact symmetric legacy Gaussian profile for an unobstructed two-color plane.
   // Combine orthogonal path orders so a hole cannot be jumped by a pass.
   gaussianAxis(q.a,q.b,q.rows,w,h,true,kx,pool);gaussianAxis(q.b,q.other,q.cols,w,h,false,ky,pool);
   gaussianAxis(q.a,q.b,q.cols,w,h,false,ky,pool);gaussianAxis(q.b,q.a,q.rows,w,h,true,kx,pool);
 }else{
   // Three separable boxes approximate a Gaussian with correct variance; each axis stays inside actual selected runs.
   // Two symmetric path orders reduce direction bias; all samples travel only through selected domain paths.
   for(int j=0;j<3;++j){boxAxis(q.a,q.b,q.rows,q.comps,w,h,true,j,pool);boxAxis(q.b,q.a,q.cols,q.comps,w,h,false,j,pool);}
   q.other=q.a;q.a=q.hold;
   for(int j=0;j<3;++j){boxAxis(q.a,q.b,q.cols,q.comps,w,h,false,j,pool);boxAxis(q.b,q.a,q.rows,q.comps,w,h,true,j,pool);}
 }
 
 // Final exact-scope replacement; leave all other bytes including original alpha unchanged.
 std::atomic<int> changed{0};
 pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){
  int count=0;
  for(int i=int(st);i<int(en);++i){int id=q.ids[i];if(id<0||!q.comps[id].active)continue;
   Pixel src=input[i];RGB c=straight(src,pm);float d=q.other[i][3]+q.a[i][3];if(!std::isfinite(d)||d<=1e-12f)continue;
   float k=p.amount*q.cov[i];RGB v{(q.other[i][0]+q.a[i][0])/d,(q.other[i][1]+q.a[i][1])/d,(q.other[i][2]+q.a[i][2])/d};
   if(!std::isfinite(v.r)||!std::isfinite(v.g)||!std::isfinite(v.b))continue;
   // Preserve exact unchanged core; avoid float roundoff changing unaltered source colors.
   if(delta(c,v)<=2e-7f*std::max(1.f,std::max({std::abs(c.r),std::abs(c.g),std::abs(c.b)})))continue;
   float a=pm?src.a:1.f;Pixel z=src;
   z.r=src.r+(v.r-c.r)*k*a;z.g=src.g+(v.g-c.g)*k*a;z.b=src.b+(v.b-c.b)*k*a;
   if(std::isfinite(z.r)&&std::isfinite(z.g)&&std::isfinite(z.b)){out.pixels[i]=z;if(std::memcmp(&src,&z,16)!=0)++count;}
  }
  changed.fetch_add(count,std::memory_order_relaxed);
 });
 out.changed=changed.load();return true;
}
// Artist tone balance: attenuate only the dominant signed brightness changes.
// Keep every pixel's RGB-delta direction and never add change to an untouched pixel.
// This is a working-space 0.2126/0.7152/0.0722 brightness proxy, not measured
// scene-linear light conservation. Original alpha remains authoritative.
void balanceTone(const Pixel* input,int w,int h,bool pm,const Params&p,Scratch&q,Result&out){
 if(!(p.toneBalance>0))return;
 const size_t n=size_t(w)*h;std::vector<std::array<double,2>> energy(q.comps.size());
 auto lumaDelta=[&](const Pixel& v,const Pixel& s){return (.2126*(double(v.r)-s.r)+.7152*(double(v.g)-s.g)+.0722*(double(v.b)-s.b))*(pm?1.:double(s.a));};
 for(size_t i=0;i<n;++i){int id=q.ids[i];if(id<0||!q.comps[id].active)continue;const auto&s=input[i];const auto&v=out.pixels[i];
  if(std::memcmp(&s,&v,16)==0)continue;double v0=lumaDelta(v,s);if(!std::isfinite(v0))continue;
  energy[id][v0>=0?0:1]+=std::abs(v0);
 }
 for(auto&v:energy){
  double common=std::min(v[0],v[1]);for(int k=0;k<2;++k)v[k]=v[k]>0?1.-p.toneBalance+p.toneBalance*(common/v[k]):1.;
 }
 int changed=0;
 for(size_t i=0;i<n;++i){int id=q.ids[i];if(id<0||!q.comps[id].active)continue;const auto&s=input[i];auto&v=out.pixels[i];
  if(std::memcmp(&s,&v,16)==0)continue;double e=lumaDelta(v,s);if(!std::isfinite(e)){++changed;continue;}
  const double f=energy[id][e>=0?0:1];
  if(f<=0)v=s;else if(f<1){v.r=float(double(s.r)+(double(v.r)-s.r)*f);v.g=float(double(s.g)+(double(v.g)-s.g)*f);v.b=float(double(s.b)+(double(v.b)-s.b)*f);}
  if(std::memcmp(&s,&v,16)!=0)++changed;
 }
 out.changed=changed;
}
bool sparseSolver(const Pixel* input,int w,int h,bool pm,const Params&p,Scratch&q,Result&out,RenderPool&pool){
 size_t area=0;int active=0;
 for(const auto& c:q.comps)if(c.active){++active;area+=size_t(std::min(w-1,c.x1+1)-std::max(0,c.x0-1)+1)*(std::min(h-1,c.y1+1)-std::max(0,c.y0-1)+1);}
 // Sparse path only when compact crops reduce work. Otherwise use identical global solver.
 if(active>128||area>size_t(w)*h*6/10){bool ok=applySolver(input,w,h,pm,p,q,out,pool);if(ok)balanceTone(input,w,h,pm,p,q,out);return ok;}
 Scratch local;Result r;std::vector<Pixel> pixels;int changed=0;
 for(int id=0;id<int(q.comps.size());++id){
  const auto& c=q.comps[id];if(!c.active)continue;
  const int x0=std::max(0,c.x0-1),y0=std::max(0,c.y0-1),x1=std::min(w-1,c.x1+1),y1=std::min(h-1,c.y1+1);
  const int cw=x1-x0+1,ch=y1-y0+1;const size_t n=size_t(cw)*ch;
  pixels.resize(n);local.ids.assign(n,-1);local.labels.assign(n,Label{});local.cov.assign(n,0);local.comps.assign(1,c);local.fields.clear();
  auto& cc=local.comps[0];cc.x0-=x0;cc.x1-=x0;cc.y0-=y0;cc.y1-=y0;
  if((p.mode==ContinuousField||p.mode==LocalSmooth)){local.fields.push_back(q.fields[c.field]);cc.field=0;}
  for(int y=y0;y<=y1;++y){
   size_t i=size_t(y)*w+x0,j=size_t(y-y0)*cw;
   std::memcpy(pixels.data()+j,input+i,size_t(cw)*sizeof(Pixel));
   for(int x=x0;x<=x1;++x,++i,++j)if(q.ids[i]==id){local.ids[j]=0;local.labels[j]=q.labels[i];local.cov[j]=q.cov[i];}
  }
  // Guard pixels are outside the selected component. Only genuine canvas
  // boundary keeps the original edge replication rule of the axis solver.
  r.pixels=pixels;r.changed=0;
  if(!applySolver(pixels.data(),cw,ch,pm,p,local,r,pool))return false;
  balanceTone(pixels.data(),cw,ch,pm,p,local,r);changed+=r.changed;
  for(int y=y0;y<=y1;++y){
   size_t i=size_t(y)*w+x0,j=size_t(y-y0)*cw;
   for(int x=x0;x<=x1;++x,++i,++j)if(local.ids[j]==0)out.pixels[i]=r.pixels[j];
  }
 }
 out.changed=changed;return true;
}
bool colorSupport(const Params&p){return p.first>=0&&p.second>=0&&p.first+p.second<=8&&p.first+p.second>=2&&(p.first==0||p.first>=2)&&(p.second==0||p.second>=2);}
}
static bool renderImpl(const Pixel* input,int w,int h,bool pm,const float* ma,const float* mb,const Params& raw,Result& out,bool maskCrop){
 if(!input||w<=0||h<=0||int64_t(w)*h>16777216)return false;
 Params p=raw;
 if(!colorSupport(p)||!std::isfinite(p.width)||!std::isfinite(p.amount)||!std::isfinite(p.tolerance)||!std::isfinite(p.scaleX)||!std::isfinite(p.scaleY)||!std::isfinite(p.par)||p.scaleX<=0||p.scaleY<=0||p.par<=0||p.mode<0||p.mode>3)return false;
 p.width=std::clamp(p.width,0.f,512.f);p.amount=sat(p.amount);p.tolerance=std::clamp(p.tolerance,.00001f,.25f);p.lineThreshold=std::clamp(finite(p.lineThreshold,.08f),0.f,1.f);p.aaBridge=std::clamp(p.aaBridge,0,4);p.narrowProtection=sat(p.narrowProtection);p.toneBalance=sat(p.toneBalance);
 for(int j=0;j<p.first+p.second;++j)if(!std::isfinite(p.colors[j].r)||!std::isfinite(p.colors[j].g)||!std::isfinite(p.colors[j].b))return false;
 auto order=[](RGB a,RGB b){if(a.r!=b.r)return a.r<b.r;if(a.g!=b.g)return a.g<b.g;return a.b<b.b;};
 std::sort(p.colors.begin(),p.colors.begin()+p.first,order);std::sort(p.colors.begin()+p.first,p.colors.begin()+p.first+p.second,order);
 auto t0=std::chrono::steady_clock::now();auto mark=[&](const char* n){if(std::getenv("CP_TIMING")){auto t=std::chrono::steady_clock::now();std::fprintf(stderr,"CP %s %.3f ms\n",n,std::chrono::duration<double,std::milli>(t-t0).count());t0=t;}};
 const size_t n=size_t(w)*h; // alias-safe snapshot of source into independent output only
 const bool alias=out.pixels.data()==input;
 std::vector<Pixel> save;
 if(alias){save.assign(input,input+n);input=save.data();}
 out.width=w;out.height=h;out.pixels.assign(input,input+n);out.domain.assign(n,0);out.selected=out.active=out.components=out.multiColorComponents=out.bridgePixels=out.changed=0;
 if(p.width==0||p.amount==0)return true;
 // If every enabled color group has an explicit matte, process only its
 // conservative union rectangle. Positive coverage cannot originate outside
 // this bound; 1px guard preserves real canvas vs internal boundary semantics.
 if(maskCrop&&(p.first==0||ma)&&(p.second==0||mb)){
  int x0=w,y0=h,x1=-1,y1=-1;
  for(int y=0;y<h;++y){int l=w,r=-1;size_t o=size_t(y)*w;
   for(int x=0;x<w;++x){size_t i=o+x;if((p.first&&ma[i]>0.f&&std::isfinite(ma[i]))||(p.second&&mb[i]>0.f&&std::isfinite(mb[i]))){l=std::min(l,x);r=x;}}
   if(r>=0){x0=std::min(x0,l);x1=std::max(x1,r);y0=std::min(y0,y);y1=y;}
  }
  if(x1<0)return true;
  x0=std::max(0,x0-1);y0=std::max(0,y0-1);x1=std::min(w-1,x1+1);y1=std::min(h-1,y1+1);
  int cw=x1-x0+1,ch=y1-y0+1;size_t cn=size_t(cw)*ch;
  if(cn<n*7/10){
   std::vector<Pixel> small(cn);std::vector<float> sa(p.first?cn:0),sb(p.second?cn:0);
   for(int y=0;y<ch;++y){size_t i=size_t(y+y0)*w+x0,j=size_t(y)*cw;
    std::memcpy(small.data()+j,input+i,size_t(cw)*16);
    if(p.first)std::memcpy(sa.data()+j,ma+i,size_t(cw)*sizeof(float));
    if(p.second)std::memcpy(sb.data()+j,mb+i,size_t(cw)*sizeof(float));
   }
   Result local;
   if(!renderImpl(small.data(),cw,ch,pm,p.first?sa.data():nullptr,p.second?sb.data():nullptr,p,local,false))return false;
   for(int y=0;y<ch;++y){size_t i=size_t(y+y0)*w+x0,j=size_t(y)*cw;
    std::memcpy(out.pixels.data()+i,local.pixels.data()+j,size_t(cw)*16);
    std::memcpy(out.domain.data()+i,local.domain.data()+j,size_t(cw));
   }
   out.selected=local.selected;out.active=local.active;out.components=local.components;out.multiColorComponents=local.multiColorComponents;out.bridgePixels=local.bridgePixels;out.changed=local.changed;
   mark("explicit mask crop");return true;
  }
 }
 thread_local Scratch sc;auto&q=sc; // no mutable shared state
 q.labels.assign(n,Label{});q.maybe.assign(n,0);q.eligible.assign(n,0);q.cov.assign(n,0);q.ids.assign(n,-1);q.comps.clear();q.fields.clear();
 RenderPool pool(n>=65536);
 mark("alloc");
 // Anchor classification is immutable, uses SOURCE RGB not an intermediate result.
 pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){
  for(int i=int(st);i<int(en);++i){Pixel px=input[i];if(!valid(px))continue;
   if((p.first==0||coverage(ma,mb,1,i,px.a,p)<=1e-6f)&&(p.second==0||coverage(ma,mb,2,i,px.a,p)<=1e-6f))continue;
   RGB c=straight(px,pm);if(!std::isfinite(c.r)||!std::isfinite(c.g)||!std::isfinite(c.b))continue;
   if(p.protectLines&&std::max({c.r,c.g,c.b})<=p.lineThreshold)continue;
   q.eligible[i]=1;
   int lab=-1;float best=std::numeric_limits<float>::infinity();bool amb=false;
   for(int j=0;j<p.first+p.second;++j){int g=groupOf(j,p);if(coverage(ma,mb,g,i,px.a,p)<=1e-6f)continue;float d=delta(c,p.colors[j]);if(d>p.tolerance)continue;
    if(d<best-1e-8f){best=d;lab=j;amb=false;}else if(std::abs(d-best)<=1e-8f&&lab>=0&&groupOf(lab,p)!=g)amb=true;
   }
   if(lab>=0&&!amb){int g=groupOf(lab,p);q.labels[i]={uint8_t(g),uint8_t(lab)};q.cov[i]=coverage(ma,mb,g,i,px.a,p);}
  }
 });
 mark("anchors");
 // Conservative AA bridge: unknown pixels must be on same-group palette line segment
 // AND have two distinct source anchors in a bounded, 4-connected path through
 // admissible mixed pixels. No inferred alpha, no cross-group/third-color bridge.
 if(p.aaBridge){
  // Only seek candidate colors near an anchor; this also limits work on unrelated fields.
  pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){
   for(int i=int(st);i<int(en);++i){
    if(q.labels[i].group||!q.eligible[i])continue;
    int x=i%w,y=i/w;unsigned near=0;
    for(int dy=-p.aaBridge;dy<=p.aaBridge;++dy)for(int dx=-p.aaBridge;dx<=p.aaBridge;++dx){
      if(std::abs(dx)+std::abs(dy)>p.aaBridge||x+dx<0||x+dx>=w||y+dy<0||y+dy>=h)continue;
      auto l=q.labels[(y+dy)*w+x+dx];if(l.group)near|=1u<<l.group;
    }
    if(!near)continue;
    RGB c=straight(input[i],pm);int good=0;
    for(int g=1;g<=2;++g)if(near&(1u<<g)){
      if(coverage(ma,mb,g,i,input[i].a,p)<=1e-6f)continue;
      int a0=g==1?0:p.first,a1=g==1?p.first:p.first+p.second;bool ok=false;
      for(int a=a0;a<a1&&!ok;++a)for(int b=a+1;b<a1&&!ok;++b)ok=onPair(c,p.colors[a],p.colors[b],p.tolerance);
      if(ok)good|=1u<<g;
    }
    if(good==(1u<<1))q.maybe[i]=1;else if(good==(1u<<2))q.maybe[i]=2;
   }
  });
  // Local BFS visits at most radius 4 diamond, no mutation of anchor labels.
  pool.ranges(n,n>=65536,[&](int64_t st,int64_t en){
   for(int i=int(st);i<int(en);++i){
    int g=q.maybe[i];if(!g)continue;
    unsigned anchorBits=0;int visited[128],dist[128],count=1,head=0;visited[0]=i;dist[0]=0;
    while(head<count){
     int a=visited[head],d=dist[head++];
     auto l=q.labels[a];if(l.group==g&&l.anchor<8){anchorBits|=1u<<l.anchor;continue;}
     if(d>=p.aaBridge)continue;
     neigh4(a,w,h,[&](int j){
      auto k=q.labels[j];if(k.group!=g&&q.maybe[j]!=g)return;
      for(int s=0;s<count;++s)if(visited[s]==j)return;
      if(count<128){visited[count]=j;dist[count++]=d+1;}
     });
    }
    RGB c=straight(input[i],pm);bool ok=false;
    for(int a=0;a<p.first+p.second&&!ok;++a)if(anchorBits&(1u<<a))for(int b=a+1;b<p.first+p.second&&!ok;++b)if(anchorBits&(1u<<b))ok=onPair(c,p.colors[a],p.colors[b],p.tolerance);
    if(ok)q.eligible[i]=2;
   }
  });
  for(size_t i=0;i<n;++i)if(q.eligible[i]==2){int g=q.maybe[i];q.labels[i]={uint8_t(g),255};q.cov[i]=coverage(ma,mb,g,int(i),input[i].a,p);++out.bridgePixels;}
 }
 mark("AA bridge");

 // RLE connected components. A cel has long solid runs; avoid BFS per pixel.
 // A run touches the preceding row only when actual selected intervals overlap.
 struct Span{int y,l,r,g,parent,rank,id;unsigned bits;};
 std::vector<Span> spans;spans.reserve(size_t(h)*8);
 std::vector<int> starts(h+1,0);
 auto root=[&](int v){while(spans[v].parent!=v){spans[v].parent=spans[spans[v].parent].parent;v=spans[v].parent;}return v;};
 auto merge=[&](int a,int b){a=root(a);b=root(b);if(a==b)return;if(spans[a].rank<spans[b].rank)std::swap(a,b);spans[b].parent=a;if(spans[a].rank==spans[b].rank)++spans[a].rank;};
 for(int y=0;y<h;++y){
  int base=y*w;starts[y]=int(spans.size());
  for(int l=0;l<w;){
    int g=q.labels[base+l].group;int r=l+1;
    unsigned bits=0;
    if(g){
      auto z=q.labels[base+l].anchor;if(z<8)bits|=1u<<z;
      while(r<w&&q.labels[base+r].group==g){auto z=q.labels[base+r].anchor;if(z<8)bits|=1u<<z;++r;}
      int id=int(spans.size());spans.push_back({y,l,r,g,id,0,-1,bits});out.selected+=r-l;
      std::fill(out.domain.begin()+base+l,out.domain.begin()+base+r,uint8_t(g));
    }else{while(r<w&&!q.labels[base+r].group)++r;}
    l=r;
  }
  starts[y+1]=int(spans.size());
  if(y==0)continue;int i=starts[y-1],j=starts[y];
  while(i<starts[y]&&j<starts[y+1]){
    auto a=spans[i],b=spans[j];
    if(a.r<=b.l){++i;continue;}if(b.r<=a.l){++j;continue;}
    if(a.g==b.g)merge(i,j);
    if(a.r<=b.r)++i;if(b.r<=a.r)++j;
  }
 }
 std::vector<int> map(spans.size(),-1);
 for(int k=0;k<int(spans.size());++k){
  auto& r=spans[k];int v=root(k);
  int id=map[v];if(id<0){id=int(q.comps.size());map[v]=id;Comp c;c.group=r.g;c.x0=r.l;c.x1=r.r-1;c.y0=c.y1=r.y;q.comps.push_back(c);}
  r.id=id;auto& c=q.comps[id];c.n+=r.r-r.l;c.bits|=r.bits;c.x0=std::min(c.x0,r.l);c.x1=std::max(c.x1,r.r-1);c.y0=std::min(c.y0,r.y);c.y1=std::max(c.y1,r.y);
  std::fill(q.ids.begin()+r.y*w+r.l,q.ids.begin()+r.y*w+r.r,id);
 }
 float sx=std::clamp(p.scaleX/p.par,.001f,8.f),sy=std::clamp(p.scaleY,.001f,8.f);
 for(auto& c:q.comps){
  c.active=pop(c.bits)>=2;if(!c.active)continue;
  ++out.multiColorComponents;out.active+=c.n;
  if((p.mode==ContinuousField||p.mode==LocalSmooth)){c.field=int(q.fields.size());q.fields.emplace_back();}
  float sigma=std::max(.5f,p.width*.5f);c.rx=boxRadii(std::min(512.f,sigma*sx));c.ry=boxRadii(std::min(512.f,sigma*sy));
 }
 if((p.mode==ContinuousField||p.mode==LocalSmooth)){
  for(auto r:spans){auto& c=q.comps[r.id];if(!c.active)continue;auto& fdata=q.fields[c.field];
   for(int i=r.y*w+r.l;i<r.y*w+r.r;++i){uint8_t a=q.labels[i].anchor;if(a>=8)continue;RGB v=straight(input[i],pm);double wt=double(input[i].a)*q.cov[i];auto& z=fdata.sum[a];z[0]+=double(v.r)*wt;z[1]+=double(v.g)*wt;z[2]+=double(v.b)*wt;z[3]+=wt;}
  }
 }
 out.components=int(q.comps.size());mark("components");
 if(!out.active)return true;
 const bool ok=sparseSolver(input,w,h,pm,p,q,out,pool);mark("sparse/global solver");return ok;
}

bool render(const Pixel* input,int w,int h,bool pm,const float* ma,const float* mb,const Params& raw,Result& out){
 return renderImpl(input,w,h,pm,ma,mb,raw,out,true);
}

} // namespace celpalette
extern "C" int cel_palette_render(const float* src,float* dst,int w,int h,int pm,const float* ma,const float* mb,const float* cols,int first,int second,int mode,float width,float amount,float tol,int protect,float line,int aa,int extracted,float sx,float sy,float par,unsigned char* domain,CPStats* s){
 try{if(!src||!dst||!cols)return 0;celpalette::Params p;for(int j=0;j<8;++j)p.colors[j]={cols[3*j],cols[3*j+1],cols[3*j+2]};p.first=first;p.second=second;p.mode=mode;p.width=width;p.amount=amount;p.tolerance=tol;p.protectLines=protect!=0;p.lineThreshold=line;p.aaBridge=aa;p.extractedLayerAlpha=extracted!=0;p.scaleX=sx;p.scaleY=sy;p.par=par;
   celpalette::Result out;if(!celpalette::render(reinterpret_cast<const celpalette::Pixel*>(src),w,h,pm!=0,ma,mb,p,out))return 0;std::memcpy(dst,out.pixels.data(),out.pixels.size()*16);if(domain)std::memcpy(domain,out.domain.data(),out.domain.size());if(s)*s={out.selected,out.active,out.components,out.multiColorComponents,out.bridgePixels,out.changed};return 1;
 }catch(...){return 0;}
}
extern "C" int cel_palette_render_signed(const float* src,float* dst,int w,int h,int pm,const float* ma,const float* mb,const float* cols,int first,int second,int mode,float width,float amount,float tol,int protect,float line,int aa,int extracted,float sx,float sy,float par,unsigned char* domain,CPStats* s,int preserveThin){
 try{if(!src||!dst||!cols)return 0;celpalette::Params p;for(int j=0;j<8;++j)p.colors[j]={cols[3*j],cols[3*j+1],cols[3*j+2]};p.first=first;p.second=second;p.mode=mode;p.width=width;p.amount=amount;p.tolerance=tol;p.protectLines=protect!=0;p.lineThreshold=line;p.aaBridge=aa;p.extractedLayerAlpha=extracted!=0;p.scaleX=sx;p.scaleY=sy;p.par=par;p.narrowProtection=preserveThin?1.f:0.f;
   celpalette::Result out;if(!celpalette::render(reinterpret_cast<const celpalette::Pixel*>(src),w,h,pm!=0,ma,mb,p,out))return 0;std::memcpy(dst,out.pixels.data(),out.pixels.size()*16);if(domain)std::memcpy(domain,out.domain.data(),out.domain.size());if(s)*s={out.selected,out.active,out.components,out.multiColorComponents,out.bridgePixels,out.changed};return 1;
 }catch(...){return 0;}
}
extern "C" int cel_palette_render_boundary(const float* src,float* dst,int w,int h,int pm,const float* ma,const float* mb,const float* cols,int first,int second,int mode,float width,float amount,float tol,int protect,float line,int aa,int extracted,float sx,float sy,float par,unsigned char* domain,CPStats* s,float narrowProtection){
 try{if(!src||!dst||!cols)return 0;celpalette::Params p;for(int j=0;j<8;++j)p.colors[j]={cols[3*j],cols[3*j+1],cols[3*j+2]};p.first=first;p.second=second;p.mode=mode;p.width=width;p.amount=amount;p.tolerance=tol;p.protectLines=protect!=0;p.lineThreshold=line;p.aaBridge=aa;p.extractedLayerAlpha=extracted!=0;p.scaleX=sx;p.scaleY=sy;p.par=par;p.narrowProtection=narrowProtection;
   celpalette::Result out;if(!celpalette::render(reinterpret_cast<const celpalette::Pixel*>(src),w,h,pm!=0,ma,mb,p,out))return 0;std::memcpy(dst,out.pixels.data(),out.pixels.size()*16);if(domain)std::memcpy(domain,out.domain.data(),out.domain.size());if(s)*s={out.selected,out.active,out.components,out.multiColorComponents,out.bridgePixels,out.changed};return 1;
 }catch(...){return 0;}
}
extern "C" int cel_palette_render_tone(const float* src,float* dst,int w,int h,int pm,const float* ma,const float* mb,const float* cols,int first,int second,int mode,float width,float amount,float tol,int protect,float line,int aa,int extracted,float sx,float sy,float par,unsigned char* domain,CPStats* s,float narrowProtection,float toneBalance){
 try{if(!src||!dst||!cols)return 0;celpalette::Params p;for(int j=0;j<8;++j)p.colors[j]={cols[3*j],cols[3*j+1],cols[3*j+2]};p.first=first;p.second=second;p.mode=mode;p.width=width;p.amount=amount;p.tolerance=tol;p.protectLines=protect!=0;p.lineThreshold=line;p.aaBridge=aa;p.extractedLayerAlpha=extracted!=0;p.scaleX=sx;p.scaleY=sy;p.par=par;p.narrowProtection=narrowProtection;p.toneBalance=toneBalance;
   celpalette::Result out;if(!celpalette::render(reinterpret_cast<const celpalette::Pixel*>(src),w,h,pm!=0,ma,mb,p,out))return 0;std::memcpy(dst,out.pixels.data(),out.pixels.size()*16);if(domain)std::memcpy(domain,out.domain.data(),out.domain.size());if(s)*s={out.selected,out.active,out.components,out.multiColorComponents,out.bridgePixels,out.changed};return 1;
 }catch(...){return 0;}
}
