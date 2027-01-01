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
bool preferable(const Hit& a, const Hit& b) {
    return a.dist < b.dist || (a.dist == b.dist && a.seed < b.seed);
}
} // namespace

void render_cel_blur_contact(const ImageRGBA& fg, ImageRGBA& dst, const CelBlurParams& p) {
    const int w=fg.width,h=fg.height;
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
    const bool par=n>=65536;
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
    const int affected_count=int(affected.size());
    #pragma omp parallel for schedule(static) if(affected_count>=32768)
    for(int k=0;k<affected_count;++k) {
        const int i=affected[size_t(k)];
        const HitPair& h2=hits[size_t(i)];
        const RGB orig=color(i);
        float ar=orig.r,ag=orig.g,ab=orig.b;
        for(const Hit& hit:h2) {
            if(hit.seed<0) continue;
            float t=std::clamp(1.0f-float(hit.dist)/(10.0f*width),0.0f,1.0f);
            float weight=0.5f*t*t*(3.0f-2.0f*t)*strength;
            if(weight<=0.0f) continue;
            const RGB c=color(hit.seed);
            // Each term is <=1/2; up to two independently confirmed
            // adjacent colours blend through thin three-tone shading.
            ar+=(c.r-orig.r)*weight; ag+=(c.g-orig.g)*weight; ab+=(c.b-orig.b)*weight;
        }
        const size_t o=size_t(i)*4u;
        const float a0=out.data[o+3];
        out.data[o]=fin(ar*a0); out.data[o+1]=fin(ag*a0); out.data[o+2]=fin(ab*a0);
    }
    dst=std::move(out);
}
} // namespace animecomp
