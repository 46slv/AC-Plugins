// AC CelBlur contact candidate v1.3: shared immutable source classification,
// sparse tile-hit maps, exactly the v1.2 contact and smooth-profile semantics.
#include "animecomp/blur_morph.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace animecomp {
namespace {
struct RGB { float r,g,b; };
struct Hit { int seed = -1; int dist = std::numeric_limits<int>::max(); };
struct QueueEntry { int pixel; int seed; };
using Label = uint64_t;
using HitPair = std::array<Hit,2>;
struct PixelHits { int pixel; HitPair hits; };
struct TileResult { std::vector<PixelHits> pixels; };
struct ContactEdge { int x; bool down; };

float fin(float x, float fb=0.0f) { return std::isfinite(x) ? x : fb; }
float delta(const RGB& a, const RGB& b) {
    return std::max({std::fabs(a.r-b.r),std::fabs(a.g-b.g),std::fabs(a.b-b.b)});
}
Label auto_label(const RGB& c, float step) {
    auto q = [step](float x)->uint64_t {
        const float v=std::clamp(x/step,-1048575.0f,1048575.0f);
        return uint64_t(int(double(v)+(v>=0.0f?0.5:-0.5))+1048576);
    };
    return (q(c.r)<<42)|(q(c.g)<<21)|q(c.b);
}
float smooth01(float t) {
    t=std::clamp(t,0.0f,1.0f);
    return t*t*(3.0f-2.0f*t);
}
bool preferable(const Hit& a,const Hit& b) {
    return a.dist < b.dist || (a.dist == b.dist && a.seed < b.seed);
}
static_assert(sizeof(RGBA)==16,"RGBA Float pixel must be four floats");
struct InputView {
    const char* base;int width,height,row_bytes;AlphaMode alpha_mode;
    const char* row(int y) const {return base+std::ptrdiff_t(y)*row_bytes;}
    const char* pixel(int i) const {
        return row_bytes==width*16 ? base+size_t(i)*16u : row(i/width)+std::ptrdiff_t(i%width)*16;
    }
};
struct OutputView {
    char* base;int width,height,row_bytes;
    char* row(int y) const {return base+std::ptrdiff_t(y)*row_bytes;}
    char* pixel(int i) const {
        return row_bytes==width*16 ? base+size_t(i)*16u : row(i/width)+std::ptrdiff_t(i%width)*16;
    }
};
inline RGBA raw_pixel(const char* p) {RGBA v;std::memcpy(&v,p,16);return v;}
RGB source_color(const InputView& fg,int i) {
    const RGBA raw=raw_pixel(fg.pixel(i));
    if(raw.a==1.f)return RGB{fin(raw.r),fin(raw.g),fin(raw.b)};
    const RGBA v=to_premultiplied(raw,fg.alpha_mode);
    return v.a>0.f?RGB{fin(v.r/v.a),fin(v.g/v.a),fin(v.b/v.a)}:RGB{0,0,0};
}
struct Rect { int x0,y0,x1,y1; };
struct Grid {
    int w,h,tx,ty;
    Rect core(int i) const {
        const int ix=i%tx,iy=i/tx;
        return {int(int64_t(ix)*w/tx),int(int64_t(iy)*h/ty),
                int(int64_t(ix+1)*w/tx),int(int64_t(iy+1)*h/ty)};
    }
    int tile_for(int i) const {
        // Exact inverse of floor-divided core boundaries, even odd dimensions.
        const int x=i%w,y=i/w;
        return int((int64_t(y+1)*ty-1)/h)*tx+int((int64_t(x+1)*tx-1)/w);
    }
};

void analyze_tile(const Label* labels,const std::vector<std::vector<ContactEdge>>& edges,
                  const Grid& grid,int tile,int halo,int maxd,TileResult& result) {
    const int w=grid.w,h=grid.h;
    const Rect core=grid.core(tile);
    const Rect s{std::max(0,core.x0-halo),std::max(0,core.y0-halo),
                 std::min(w,core.x1+halo),std::min(h,core.y1+halo)};
    const int tw=s.x1-s.x0,th=s.y1-s.y0;
    std::vector<HitPair> hits;
    std::vector<int> affected;
    std::vector<std::vector<QueueEntry>> buckets(size_t(maxd+1));
    auto offer=[&](int local,Label l,int seed,int d) {
        if(d>maxd) return;
        const Label opp=labels[size_t(seed)];
        if(l==0||opp==0||l==opp) return;
        if(hits.empty()) hits.resize(size_t(tw)*th);
        HitPair& h2=hits[size_t(local)];
        const bool first=h2[0].seed<0&&h2[1].seed<0;
        const Hit cand{seed,d};
        int slot=-1;
        for(int k=0;k<2;++k) {
            if(h2[k].seed>=0&&labels[size_t(h2[k].seed)]==opp) {
                if(!preferable(cand,h2[k])) return;
                slot=k;break;
            }
        }
        if(slot<0) {
            if(h2[0].seed<0) slot=0;
            else if(h2[1].seed<0) slot=1;
            else slot=preferable(h2[0],h2[1])?1:0;
            if(h2[slot].seed>=0&&!preferable(cand,h2[slot])) return;
        }
        h2[slot]=cand;
        if(first) affected.push_back(local);
        buckets[size_t(d)].push_back({local,seed});
    };
    // The global edge list preserves raster right/down insertion order.
    for(int y=s.y0;y<s.y1;++y) {
        for(const ContactEdge& e:edges[size_t(y)]) {
            const int x=e.x;
            if(x<s.x0||x>=s.x1) continue;
            if(e.down?y+1>=s.y1:x+1>=s.x1) continue;
            const int i=y*w+x,j=i+(e.down?w:1);
            const int li=(y-s.y0)*tw+x-s.x0,lj=li+(e.down?tw:1);
            offer(li,labels[size_t(i)],j,5);offer(lj,labels[size_t(j)],i,5);
        }
    }
    if(affected.empty()) return;
    // The same ordered bounded Dijkstra propagation, now with global seed
    // indices. No copied source pixels, no duplicate labels, and a single halo.
    for(int d=5;d<=maxd;++d) {
        for(const QueueEntry q:buckets[size_t(d)]) {
            const HitPair& cur=hits[size_t(q.pixel)];
            if(!((cur[0].seed==q.seed&&cur[0].dist==d)||(cur[1].seed==q.seed&&cur[1].dist==d))) continue;
            const int x=q.pixel%tw,y=q.pixel/tw,gi=(s.y0+y)*w+s.x0+x;
            const Label l=labels[size_t(gi)];
            for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx) {
                if(dx==0&&dy==0) continue;
                const int nx=x+dx,ny=y+dy;
                if(nx<0||nx>=tw||ny<0||ny>=th) continue;
                const int gj=gi+dy*w+dx;
                if(labels[size_t(gj)]!=l) continue;
                const bool diagonal=dx!=0&&dy!=0;
                if(diagonal&&(labels[size_t(gi+dx)]!=l||labels[size_t(gi+dy*w)]!=l)) continue;
                offer(ny*tw+nx,l,q.seed,d+(diagonal?14:10));
            }
        }
        std::vector<QueueEntry>().swap(buckets[size_t(d)]);
    }
    // Retain only touched center pixels; all other output is already source.
    for(int local:affected) {
        const int x=local%tw+s.x0,y=local/tw+s.y0;
        if(x<core.x0||x>=core.x1||y<core.y0||y>=core.y1) continue;
        result.pixels.push_back({y*w+x,hits[size_t(local)]});
    }
}

void blend_tile(const InputView& fg,const OutputView& out,const Label* labels,const Grid& grid,
                const std::vector<TileResult>& tiles,const int* slot,int ti,float width,float strength) {
    const int w=fg.width;
    const auto& touched=tiles[size_t(ti)].pixels;
    for(const PixelHits& entry:touched) {
        const int i=entry.pixel;
        const HitPair& h2=entry.hits;
        const RGB orig=source_color(fg,i);
        float ar=orig.r,ag=orig.g,ab=orig.b;
        const float d0=h2[0].seed>=0?float(h2[0].dist)*0.1f:width;
        const float d1=h2[1].seed>=0?float(h2[1].dist)*0.1f:width;
        auto thickness=[&](float distance)->float {
            return 0.10f+0.90f*smooth01((distance-0.5f)/std::max(1.0f,width-0.5f));
        };
        const float near=std::min(d0,d1);
        const float dominance_width=std::clamp(near,1.0f,std::max(1.0f,width*0.15f));
        const float near_gate=smooth01(1.0f-(near-0.5f)/std::max(1.0f,width*0.5f));
        float weights[2]={0.f,0.f};
        for(int j=0;j<2;++j) {
            const Hit& hit=h2[j];
            if(hit.seed<0) continue;
            const float d=j==0?d0:d1,other=j==0?d1:d0;
            const float own=thickness(other);
            float peer_other=width;
            const int peer_idx=slot[size_t(hit.seed)];
            if(peer_idx<0) throw std::runtime_error("AC CelBlur missing contact seed");
            const auto& peer=tiles[size_t(grid.tile_for(hit.seed))].pixels[size_t(peer_idx)].hits;
            for(const Hit& q:peer)if(q.seed>=0&&labels[size_t(q.seed)]!=labels[size_t(i)])
                peer_other=std::min(peer_other,float(q.dist)*0.1f);
            const float peer_weight=thickness(peer_other);
            const float ratio=own/(own+peer_weight);
            const float dx=float(std::abs(i%w-hit.seed%w)),dy=float(std::abs(i/w-hit.seed/w));
            const float correction=std::max(0.0f,std::max(dx,dy)+0.4f*std::min(dx,dy)-std::sqrt(dx*dx+dy*dy));
            const float blend_distance=std::max(0.5f,d-correction*smooth01(1.0f-d/width));
            float weight=ratio*smooth01(1.0f-blend_distance/width)*strength;
            if(h2[1-j].seed>=0) weight*=1.0f-near_gate*smooth01((d-other)/dominance_width);
            weights[j]=weight;
        }
        const float norm=std::max(1.0f,weights[0]+weights[1]);
        for(int j=0;j<2;++j) {
            if(h2[j].seed<0||weights[j]<=0) continue;
            const RGB c=source_color(fg,h2[j].seed);
            const float weight=weights[j]/norm;
            ar+=(c.r-orig.r)*weight;ag+=(c.g-orig.g)*weight;ab+=(c.b-orig.b)*weight;
        }
        char* dest=out.pixel(i);const float a0=raw_pixel(dest).a;
        const RGBA v{fin(ar*a0),fin(ag*a0),fin(ab*a0),a0};std::memcpy(dest,&v,16);
    }
}

void render_views(const InputView& fg,const OutputView& out,const CelBlurParams& p) {
    const int w=fg.width,h=fg.height,n=w*h;
    const float width=std::clamp(fin(p.radius),0.f,100.f),strength=1.f-clamp01(p.edge_preserve);
    const float tol=std::clamp(fin(p.color_tolerance,.015f),1.f/255.f,.25f);
    const float line=std::clamp(fin(p.line_threshold,.08f),0.f,1.f);
    const bool pair=p.contact_mode==1;
    const RGB a{fin(p.color_a_r),fin(p.color_a_g),fin(p.color_a_b)},b{fin(p.color_b_r),fin(p.color_b_g),fin(p.color_b_b)};
    const bool identity=width<=.5f||strength<=0.f||(pair&&delta(a,b)<=1e-6f);
    // Every label is written exactly once; no zero-initialization pass.
    std::unique_ptr<Label[]> labels(identity?nullptr:new Label[size_t(n)]);
    int threads=1;
#ifdef _OPENMP
    if(!omp_in_parallel()&&n>=65536) threads=std::min(8,omp_get_max_threads());
#endif
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(int y=0;y<h;++y) {
        const char* src=fg.row(y);char* dst=out.row(y);
        const int start=y*w;
        for(int x=0;x<w;++x) {
            const int i=start+x;
            const char* sp=src+size_t(x)*16u;char* dp=dst+size_t(x)*16u;
            // Exact same bytes imply exact same sanitized pixel and label.
            if(x!=0&&std::memcmp(sp,sp-16,16)==0) {
                std::memcpy(dp,dp-16,16);
                if(!identity)labels[size_t(i)]=labels[size_t(i-1)];
                continue;
            }
            const RGBA v=to_premultiplied(raw_pixel(sp),fg.alpha_mode);
            const RGBA sanitized{fin(v.r),fin(v.g),fin(v.b),v.a};
            std::memcpy(dp,&sanitized,16);
            if(identity) continue;
            labels[size_t(i)]=0;
            if(v.a<.5f) continue;
            const RGB c{fin(v.r/v.a),fin(v.g/v.a),fin(v.b/v.a)};
            if(p.protect_dark_lines&&std::max({c.r,c.g,c.b})<=line) continue;
            if(pair) {
                const float da=delta(c,a),db=delta(c,b);
                if(da<=tol||db<=tol)labels[size_t(i)]=(da<=db?1u:2u);
            } else labels[size_t(i)]=auto_label(c,tol);
        }
    }
    if(identity)return;
    // Discover contacts globally once rather than scanning replicated halos.
    // Each row's edge list is ordered; support checks read immutable labels.
    std::vector<std::vector<ContactEdge>> edges(static_cast<size_t>(h));
    std::atomic<bool> failed{false};
    auto supported=[&](int i) {
        const int x=i%w,y=i/w;const Label k=labels[size_t(i)];
        return (x>0&&labels[size_t(i-1)]==k)||(x+1<w&&labels[size_t(i+1)]==k)||
               (y>0&&labels[size_t(i-w)]==k)||(y+1<h&&labels[size_t(i+w)]==k);
    };
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for(int y=0;y<h;++y) {
        if(failed.load(std::memory_order_relaxed))continue;
        try {
            auto& er=edges[size_t(y)];
            for(int x=0;x<w;++x) {
                const int i=y*w+x;const Label l=labels[size_t(i)];
                if(l==0) continue;
                auto test=[&](int j,bool down) {
                    const Label r=labels[size_t(j)];
                    if(r==0||r==l)return;
                    if(!pair&&(delta(source_color(fg,i),source_color(fg,j))<tol||!supported(i)||!supported(j)))return;
                    er.push_back({x,down});
                };
                if(x+1<w)test(i+1,false);
                if(y+1<h)test(i+w,true);
            }
        } catch(...) { failed.store(true,std::memory_order_relaxed); }
    }
    if(failed.load(std::memory_order_relaxed))throw std::runtime_error("AC CelBlur contact discovery failed");
    size_t ec=0;for(const auto& e:edges)ec+=e.size();
    if(ec==0)return;
    const int halo=int(std::ceil(width))+2,maxd=int(std::floor(width*10.f));
    const int min_core=std::max(128,halo*3);
    Grid grid{w,h,1,1};
    while(grid.tx*grid.ty<threads*2) {
        const bool cx=w/(grid.tx+1)>=min_core,cy=h/(grid.ty+1)>=min_core;
        if(!cx&&!cy) break;
        if(cx&&(!cy||double(w)/grid.tx>=double(h)/grid.ty))++grid.tx;else ++grid.ty;
    }
    const int tc=grid.tx*grid.ty;
    std::vector<TileResult> tiles(static_cast<size_t>(tc));
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads) if(threads>1)
    for(int i=0;i<tc;++i) {
        if(failed.load(std::memory_order_relaxed))continue;
        try { analyze_tile(labels.get(),edges,grid,i,halo,maxd,tiles[size_t(i)]); }
        catch(...) { failed.store(true,std::memory_order_relaxed); }
    }
    if(failed.load(std::memory_order_relaxed))throw std::runtime_error("AC CelBlur contact analysis failed");
    size_t touched=0;for(const auto& t:tiles)touched+=t.pixels.size();
    if(touched==0)return;
    // Map each affected pixel to its sparse tile entry (a seed always has at
    // least one hit). This is 4B/pixel rather than 16B/pixel dense HitPair.
    std::vector<int> slot(size_t(n),-1);
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads) if(threads>1)
    for(int i=0;i<tc;++i) {
        const auto& v=tiles[size_t(i)].pixels;
        for(size_t j=0;j<v.size();++j)slot[size_t(v[j].pixel)]=int(j);
    }
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads) if(threads>1)
    for(int i=0;i<tc;++i) {
        if(failed.load(std::memory_order_relaxed))continue;
        try { blend_tile(fg,out,labels.get(),grid,tiles,slot.data(),i,width,strength); }
        catch(...) { failed.store(true,std::memory_order_relaxed); }
    }
    if(failed.load(std::memory_order_relaxed))throw std::runtime_error("AC CelBlur contact blend failed");
}
struct AddressSpan { uintptr_t lo,hi; };
bool checked_span(const void* p,int rb,int w,int h,AddressSpan& span) {
    if(!p||w<=0||h<=0||int64_t(w)*h>std::numeric_limits<int>::max()||
       int64_t(w)*16>std::numeric_limits<int>::max()||
       std::abs(int64_t(rb))<int64_t(w)*16)return false;
    const uint64_t off=uint64_t(std::abs(int64_t(rb)))*uint64_t(h-1),row=uint64_t(w)*16;
    const uintptr_t base=reinterpret_cast<uintptr_t>(p),limit=std::numeric_limits<uintptr_t>::max();
    if(off>limit||row>limit)return false;
    if(rb<0) {
        if(base<off||base>limit-row)return false;
        span={base-uintptr_t(off),base+uintptr_t(row)};
    } else {
        if(base>limit-off||base+uintptr_t(off)>limit-row)return false;
        span={base,base+uintptr_t(off)+uintptr_t(row)};
    }
    return true;
}
} // namespace

bool render_cel_blur_contact_float_host(const void* src,int sr,AlphaMode mode,
                                       void* dst,int dr,int w,int h,const CelBlurParams& p) {
    AddressSpan a{},b{};
    // No overlapping host views: the immutable source is queried again at
    // boundary blending. Refuse before writing and let the caller stage.
    if(!checked_span(src,sr,w,h,a)||!checked_span(dst,dr,w,h,b)||
       (a.lo<b.hi&&b.lo<a.hi))return false;
    render_views({static_cast<const char*>(src),w,h,sr,mode},
                 {static_cast<char*>(dst),w,h,dr},p);
    return true;
}

void render_cel_blur_contact(const ImageRGBA& fg,ImageRGBA& dst,const CelBlurParams& p) {
    const int w=fg.width,h=fg.height;
    if(w<=0||h<=0||fg.pixel_count()>size_t(std::numeric_limits<int>::max())||
       int64_t(w)*16>std::numeric_limits<int>::max()||
       fg.data.size()<fg.pixel_count()*4u) { dst=ImageRGBA();return; }
    ImageRGBA alias;const bool aliased=&fg==&dst;ImageRGBA& out=aliased?alias:dst;
    out.width=w;out.height=h;out.alpha_mode=AlphaMode::Premultiplied;
    out.data.resize(fg.pixel_count()*4u);
    render_views({reinterpret_cast<const char*>(fg.data.data()),w,h,w*16,fg.alpha_mode},
                 {reinterpret_cast<char*>(out.data.data()),w,h,w*16},p);
    if(aliased)dst=std::move(alias);
}
} // namespace animecomp
