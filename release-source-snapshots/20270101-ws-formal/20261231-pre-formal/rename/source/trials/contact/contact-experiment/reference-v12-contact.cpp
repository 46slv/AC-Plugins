// AC CelBlur contact-only candidate. A color may travel only from a real
// 4-neighbour contact and only through pixels of the source-side color class.
// Distance is compactly supported and never tunnels through gaps/line/third color.
#include "animecomp/blur_morph.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <cstring>
#include <atomic>
#include <stdexcept>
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

float fin(float x, float fb=0.0f) { return std::isfinite(x) ? x : fb; }
float delta(const RGB& a, const RGB& b) {
    return std::max({std::fabs(a.r-b.r),std::fabs(a.g-b.g),std::fabs(a.b-b.b)});
}
Label auto_label(const RGB& c, float step) {
    // 21 signed bits per quantized channel, 0 reserved for barrier.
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
bool preferable(const Hit& a, const Hit& b) {
    return a.dist < b.dist || (a.dist == b.dist && a.seed < b.seed);
}
template<class LabelFn>
void blend_contact_hits(const ImageRGBA& fg,ImageRGBA& out,const std::vector<HitPair>& hits,
                        const std::vector<int>& affected,float width,float strength,
                        const LabelFn& label,bool parallel) {
    const int w=fg.width;
    auto color=[&](int i)->RGB {
        const size_t o=size_t(i)*4u;
        const RGBA v=to_premultiplied({fg.data[o],fg.data[o+1],fg.data[o+2],fg.data[o+3]},fg.alpha_mode);
        return v.a>0.0f?RGB{fin(v.r/v.a),fin(v.g/v.a),fin(v.b/v.a)}:RGB{0,0,0};
    };
    const int affected_count=int(affected.size());
    #pragma omp parallel for schedule(static) if(parallel&&affected_count>=32768)
    for(int k=0;k<affected_count;++k) {
        const int i=affected[size_t(k)];
        const HitPair& h2=hits[size_t(i)];
        const RGB orig=color(i);
        float ar=orig.r,ag=orig.g,ab=orig.b;
        const float d0=h2[0].seed>=0?float(h2[0].dist)*0.1f:width;
        const float d1=h2[1].seed>=0?float(h2[1].dist)*0.1f:width;
        // Thin intermediate regions cannot maintain a symmetric 50/50
        // crossfade at both contacts without a sudden jump. Bias each real
        // two-color boundary toward the thinner side, using the opposite
        // boundary endpoint's distance to its SECOND actual neighbor.
        // Only weights (never the third color) are shared across a boundary.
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
            const float d=j==0?d0:d1, other=j==0?d1:d0;
            const float own=thickness(other);
            float peer_other=width;
            for(const Hit& q:hits[size_t(hit.seed)])
                if(q.seed>=0&&label(q.seed)!=label(i))
                    peer_other=std::min(peer_other,float(q.dist)*0.1f);
            const float peer=thickness(peer_other);
            // At the real contact the two sides have complementary mixing
            // ratios. Thin B tends to B at both A|B and B|C; A/C never mix.
            const float ratio=own/(own+peer);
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
            const RGB c=color(h2[j].seed);
            const float weight=weights[j]/norm;
            ar+=(c.r-orig.r)*weight; ag+=(c.g-orig.g)*weight; ab+=(c.b-orig.b)*weight;
        }
        const size_t o=size_t(i)*4u;
        const float a0=out.data[o+3];
        out.data[o]=fin(ar*a0); out.data[o+1]=fin(ag*a0); out.data[o+2]=fin(ab*a0);
    }

}
} // namespace

static void render_contact_reference(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& p, bool allow_parallel, std::vector<HitPair>* topology=nullptr) {
    const int w=fg.width,h=fg.height;
    if(topology) topology->clear();
    if(w<=0||h<=0||fg.pixel_count()>size_t(std::numeric_limits<int>::max())||
       fg.data.size()<fg.pixel_count()*4u) {
        dst=ImageRGBA(); return;
    }
    const int n=int(fg.pixel_count());
    // Construct separate output first, safe for input/output aliasing.
    ImageRGBA out(w,h,AlphaMode::Premultiplied);
    const float width=std::clamp(fin(p.radius),0.0f,100.0f);
    const float strength=1.0f-clamp01(p.edge_preserve);
    const float tol=std::clamp(fin(p.color_tolerance,0.015f),1.0f/255.0f,0.25f);
    const float line=std::clamp(fin(p.line_threshold,0.08f),0.0f,1.0f);
    const bool pair=p.contact_mode==1;
    const RGB a{fin(p.color_a_r),fin(p.color_a_g),fin(p.color_a_b)};
    const RGB b{fin(p.color_b_r),fin(p.color_b_g),fin(p.color_b_b)};
    const bool useful_pair=(!pair||delta(a,b)>1e-6f);
    const bool identity=width<=0.5f||strength<=0.0f||!useful_pair;
    std::vector<Label> labels(identity?0u:size_t(n),0);
    const bool par=allow_parallel&&n>=65536;
    #pragma omp parallel for schedule(static) if(par)
    for(int i=0;i<n;++i) {
        const size_t o=size_t(i)*4u;
        const RGBA v=to_premultiplied({fg.data[o],fg.data[o+1],fg.data[o+2],fg.data[o+3]},fg.alpha_mode);
        out.data[o]=fin(v.r); out.data[o+1]=fin(v.g); out.data[o+2]=fin(v.b); out.data[o+3]=v.a;
        if(identity) continue;
        // Do not change partial-AA fringe, transparent hidden RGB or outlines.
        if(v.a<0.5f) continue;
        RGB c{fin(v.r/v.a),fin(v.g/v.a),fin(v.b/v.a)};
        if(p.protect_dark_lines&&std::max({c.r,c.g,c.b})<=line) continue;
        if(pair) {
            const float da=delta(c,a),db=delta(c,b);
            if(da<=tol||db<=tol) labels[size_t(i)]=(da<=db?1u:2u);
        } else {
            labels[size_t(i)]=auto_label(c,tol);
        }
    }
    if(identity) { dst=std::move(out); return; }

    // RGB samples are recovered from immutable source only at contacts and
    // touched pixels; no full-frame auxiliary RGB allocation.
    auto color=[&](int i)->RGB {
        const size_t o=size_t(i)*4u;
        const RGBA v=to_premultiplied({fg.data[o],fg.data[o+1],fg.data[o+2],fg.data[o+3]},fg.alpha_mode);
        return v.a>0.0f?RGB{fin(v.r/v.a),fin(v.g/v.a),fin(v.b/v.a)}:RGB{0,0,0};
    };

    // The 10/14 metric approximates Euclidean distance (axis 1, diagonal 1.4).
    // Seeding at half a pixel models the contact between centres. A bounded
    // integer bucket queue avoids per-pixel O(radius^2) neighbourhood search.
    const int maxd=int(std::floor(width*10.0f));
    std::vector<HitPair> hits;
    std::vector<int> affected;
    std::vector<std::vector<QueueEntry>> buckets(size_t(maxd+1));
    auto offer=[&](int target,int seed,int d) {
        if(d>maxd||target<0||target>=n||seed<0||seed>=n) return;
        const Label l=labels[size_t(target)],opp=labels[size_t(seed)];
        if(l==0||opp==0||l==opp) return;
        if(hits.empty()) hits.resize(size_t(n)); // No allocation on a contact-free frame.
        HitPair& h2=hits[size_t(target)];
        const bool first=(h2[0].seed<0&&h2[1].seed<0);
        const Hit h{seed,d};
        int slot=-1;
        for(int k=0;k<2;++k) {
            if(h2[k].seed>=0&&labels[size_t(h2[k].seed)]==opp) {
                if(!preferable(h,h2[k])) return;
                slot=k;break;
            }
        }
        if(slot<0) {
            if(h2[0].seed<0) slot=0;
            else if(h2[1].seed<0) slot=1;
            else slot=preferable(h2[0],h2[1])?1:0;
            if(h2[slot].seed>=0&&!preferable(h,h2[slot])) return;
        }
        h2[slot]=h;
        if(first) affected.push_back(target);
        buckets[size_t(d)].push_back({target,seed});
    };
    auto supported=[&](int i)->bool {
        if(pair) return true;
        const int x=i%w,y=i/w;
        const Label k=labels[size_t(i)];
        return (x>0&&labels[size_t(i-1)]==k)||(x+1<w&&labels[size_t(i+1)]==k)||
               (y>0&&labels[size_t(i-w)]==k)||(y+1<h&&labels[size_t(i+w)]==k);
    };
    auto boundary=[&](int i,int j) {
        const Label l=labels[size_t(i)],r=labels[size_t(j)];
        if(l==0||r==0||l==r) return;
        // Auto conservatively ignores single-pixel / tiny noisy colour samples.
        // Explicit pair can treat them if intentionally selected.
        if(!pair&&(delta(color(i),color(j))<tol||!supported(i)||!supported(j))) return;
        offer(i,j,5);offer(j,i,5);
    };
    for(int y=0;y<h;++y) for(int x=0;x<w;++x) {
        const int i=y*w+x;
        if(x+1<w) boundary(i,i+1);
        if(y+1<h) boundary(i,i+w);
    }
    if(affected.empty()) { dst=std::move(out); return; }
    // Four-neighbour contacts only. Diagonal propagation inside a region
    // requires both orthogonal bridge pixels to be valid/same-class, so a
    // corner contact, thin transparent gap, or intervening line cannot leak.
    for(int d=5;d<=maxd;++d) {
        for(const QueueEntry q:buckets[size_t(d)]) {
            const HitPair& cur=hits[size_t(q.pixel)];
            if(!((cur[0].seed==q.seed&&cur[0].dist==d)||(cur[1].seed==q.seed&&cur[1].dist==d))) continue;
            const Label l=labels[size_t(q.pixel)];
            int x=q.pixel%w,y=q.pixel/w;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if(dx==0&&dy==0) continue;
                const int nx=x+dx,ny=y+dy;
                if(nx<0||nx>=w||ny<0||ny>=h) continue;
                const int j=ny*w+nx;
                if(labels[size_t(j)]!=l) continue;
                const bool diagonal=dx!=0&&dy!=0;
                if(diagonal&&(labels[size_t(y*w+nx)]!=l||labels[size_t(ny*w+x)]!=l)) continue;
                offer(j,q.seed,d+(diagonal?14:10));
            }
        }
        // Entries are never added to the active bucket (positive distances).
        std::vector<QueueEntry>().swap(buckets[size_t(d)]);
    }
    if(topology) {
        *topology=std::move(hits);
    } else {
        blend_contact_hits(fg,out,hits,affected,width,strength,[&](int i){return labels[size_t(i)];},allow_parallel);
    }
    dst=std::move(out);
}

// Finite support permits exact independent tiles. Any contributing seed, and
// any path/competitor that can displace it, is within radius of the output
// pixel. Two extra pixels cover support. Gather core hit pairs into a
// global immutable map before blending, so peer thickness is available
// across tile seams without reprocessing a second halo.
// Tile local indices preserve global row-major tie priority.
void render_cel_blur_contact(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& p) {
    const int w=fg.width,h=fg.height;
    const float radius=std::clamp(fin(p.radius),0.0f,100.0f);
    int threads=1;
#ifdef _OPENMP
    if(!omp_in_parallel()) threads=std::min(8,omp_get_max_threads());
#endif
    if(threads<=1||w<=0||h<=0||fg.pixel_count()<65536||
       fg.pixel_count()>size_t(std::numeric_limits<int>::max())||
       fg.data.size()<fg.pixel_count()*4u||radius<=0.5f||
       (1.0f-clamp01(p.edge_preserve))<=0.0f) {
        render_contact_reference(fg,dst,p,true);return;
    }
    // Small widths: fast fused topology/blend tile with two bounded halos.
    // Wide widths: gather topology across single halos, then blend globally.
    // This is an execution choice only; both paths obey identical weights.
    const bool peer_global=radius>48.0f;
    const int halo=(peer_global?1:2)*int(std::ceil(radius))+2;
    // Prefer spatially balanced tiles, limit duplication especially at wide radii.
    const int min_core=std::max(128,halo*3);
    int tx=1,ty=1;
    while(tx*ty<threads*2) {
        const bool cx=w/(tx+1)>=min_core,cy=h/(ty+1)>=min_core;
        if(!cx&&!cy) break;
        if(cx&&(!cy||double(w)/tx>=double(h)/ty)) ++tx; else ++ty;
    }
    if(tx*ty<=1) { render_contact_reference(fg,dst,p,true);return; }
    ImageRGBA out(w,h,AlphaMode::Premultiplied);
    std::vector<HitPair> global_hits(peer_global?fg.pixel_count():0);
    std::vector<std::vector<int>> affected_tiles(size_t(tx)*ty);
    std::atomic<bool> failed{false};
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for(int i=0;i<tx*ty;++i) {
        if(failed.load(std::memory_order_relaxed)) continue;
        try {
        const int ix=i%tx,iy=i/tx;
        const int x0=int(int64_t(ix)*w/tx),x1=int(int64_t(ix+1)*w/tx);
        const int y0=int(int64_t(iy)*h/ty),y1=int(int64_t(iy+1)*h/ty);
        const int sx0=std::max(0,x0-halo),sx1=std::min(w,x1+halo);
        const int sy0=std::max(0,y0-halo),sy1=std::min(h,y1+halo);
        ImageRGBA src(sx1-sx0,sy1-sy0,fg.alpha_mode),res;
        for(int y=sy0;y<sy1;++y)
            std::memcpy(src.data.data()+size_t(y-sy0)*src.width*4u,
                        fg.data.data()+(size_t(y)*w+sx0)*4u,size_t(src.width)*4u*sizeof(float));
        std::vector<HitPair> local_hits;
        render_contact_reference(src,res,p,false,peer_global?&local_hits:nullptr);
        auto& touched=affected_tiles[size_t(i)];
        for(int y=y0;y<y1;++y) {
            std::memcpy(out.data.data()+(size_t(y)*w+x0)*4u,
                        res.data.data()+(size_t(y-sy0)*src.width+x0-sx0)*4u,
                        size_t(x1-x0)*4u*sizeof(float));
            if(!peer_global||local_hits.empty()) continue;
            for(int x=x0;x<x1;++x) {
                const size_t local=size_t(y-sy0)*src.width+x-sx0;
                HitPair hp=local_hits[local];
                if(hp[0].seed<0&&hp[1].seed<0) continue;
                for(Hit& hit:hp)if(hit.seed>=0)
                    hit.seed=(hit.seed/src.width+sy0)*w+(hit.seed%src.width+sx0);
                const int global=y*w+x;
                global_hits[size_t(global)]=hp;
                touched.push_back(global);
            }
        }
        } catch(...) {
            failed.store(true,std::memory_order_relaxed);
        }
    }
    if(failed.load(std::memory_order_relaxed)) throw std::runtime_error("AC CelBlur tile allocation or processing failed");
    if(!peer_global) { dst=std::move(out); return; }
    const bool pair=p.contact_mode==1;
    const RGB a{fin(p.color_a_r),fin(p.color_a_g),fin(p.color_a_b)}, b{fin(p.color_b_r),fin(p.color_b_g),fin(p.color_b_b)};
    const float tol=std::clamp(fin(p.color_tolerance,0.015f),1.0f/255.0f,0.25f);
    // All queried pixels have valid labels in the topology. Recompute only
    // these source labels rather than retaining full duplicate label arrays.
    auto label=[&](int i)->Label {
        const size_t o=size_t(i)*4u;
        const RGBA v=to_premultiplied({fg.data[o],fg.data[o+1],fg.data[o+2],fg.data[o+3]},fg.alpha_mode);
        const RGB c{fin(v.r/v.a),fin(v.g/v.a),fin(v.b/v.a)};
        if(pair) return delta(c,a)<=delta(c,b)?1u:2u;
        return auto_label(c,tol);
    };
    const float strength=1.0f-clamp01(p.edge_preserve);
    #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
    for(int i=0;i<tx*ty;++i)
        blend_contact_hits(fg,out,global_hits,affected_tiles[size_t(i)],radius,strength,label,false);
    dst=std::move(out);
}
} // namespace animecomp
