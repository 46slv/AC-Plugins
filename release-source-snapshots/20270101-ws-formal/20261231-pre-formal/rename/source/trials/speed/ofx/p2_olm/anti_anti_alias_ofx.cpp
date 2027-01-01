// AC AntiAntiAlias OFX plugin: AC Suite integration of the CelRestore core (OpenFX 1.4).
// Removes anti-aliasing and posterizes to a palette. See docs/contracts/p2-olm-core.md (v1.1).
// Copyright 2026 CelRestore contributors. Licensed under the Apache License, Version 2.0 (see NOTICE/LICENSE).
// Modified for AC Suite: suite plugin identity, legacy strength/edgeThreshold
// compat parameters, getValueAtTime parameter reads, and a non-finite prescan of the direct path.
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "celrestore/celrestore_core.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

#if defined(AC_AAA_KEY_SAFE_TRIAL) && (defined(__SSE2__) || defined(_M_X64))
#include <emmintrin.h>
#define AC_AAA_BRIDGE_SSE2 1
#endif

namespace {

#if defined(AC_AAA_KEY_SAFE_TRIAL)
const char* kPluginId = "com.46slv.ac.antiantialias.keysafespeedtrial";
const char* kPluginLabel = "AC Remove AA Key-Safe (Preview)";
#else
const char* kPluginId = "com.46slv.ac.antiantialias";
const char* kPluginLabel = "AC AntiAntiAlias";
#endif
const char* kPluginGroup = "AC - Cel Preparation";
const char* kPluginDescription =
#if defined(AC_AAA_KEY_SAFE_TRIAL)
    "Key-safe color-only trial: hard-assign reliable internal cel seams before color keying. Leaves uncertain pixels untouched.";
#else
    "AC AntiAntiAlias: AA removal + palette quantization (OLM Anti Anti Alias compatible pipeline, cel-art enhancements)";
#endif

#if defined(AC_AAA_KEY_SAFE_TRIAL)
// An opaque Float premultiplied buffer is already in straight RGB space.
// Prove the entire source is finite and opaque before using it directly.
bool opaqueFinite(const float* src,int stride,int w,int h) {
    if (!src || w<1 || h<1) return false;
    // Typical transparent images can reject immediately without a full scan.
    if (src[3]!=1.0f || src[size_t(w-1)*4+3]!=1.0f ||
        src[size_t(h-1)*stride+3]!=1.0f ||
        src[size_t(h-1)*stride+size_t(w-1)*4+3]!=1.0f) return false;
    int invalid=0;
    const int workers=std::max(1,std::min(8,static_cast<int>(std::thread::hardware_concurrency())));
    #pragma omp parallel for reduction(|:invalid) schedule(static) num_threads(workers)
    for(int y=0;y<h;++y) {
        const float* row=src+size_t(y)*stride;
        int v=0;
        for(int x=0;x<w;++x) {
            const float* p=row+size_t(x)*4;
            v|=int(p[3]!=1.0f);
#if defined(AC_AAA_BRIDGE_SSE2)
            const __m128i f=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const auto exp=_mm_set1_epi32(0x7f800000);
            v|=_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(f,exp),exp)));
#else
            v|=int(!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
                   !std::isfinite(p[2]) || !std::isfinite(p[3]));
#endif
        }
        invalid|=v;
    }
    return invalid==0;
}
// Strong proof before borrowing a PMA source. No read/write through a GPU
// pointer (the old plugin advertises CPU only), no alias or short row access.
bool premulRangeFinite(const float* src,int stride,int w,int h){
    int invalid=0;
    const int workers=std::max(1,std::min(8,static_cast<int>(std::thread::hardware_concurrency())));
    #pragma omp parallel for reduction(|:invalid) schedule(static) num_threads(workers)
    for(int y=0;y<h;y++){
        const float* row=src+size_t(y)*stride;int bad=0;
        for(int x=0;x<w;x++){
            const float* p=row+size_t(x)*4;bad|=int(!(p[3]>=0.f&&p[3]<=1.f));
#if defined(AC_AAA_BRIDGE_SSE2)
            const __m128i f=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
            const auto exp=_mm_set1_epi32(0x7f800000);
            bad|=_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(_mm_and_si128(f,exp),exp)));
#else
            bad|=int(!std::isfinite(p[0])||!std::isfinite(p[1])||!std::isfinite(p[2])||!std::isfinite(p[3]));
#endif
        }invalid|=bad;
    }return invalid==0;
}
bool separatePositiveBuffers(const void*a,int ra,const void*b,int rb,int w,int h){
    if(!a||!b||w<=0||h<=0||ra<w*16||rb<w*16)return false;
    uintptr_t as=reinterpret_cast<uintptr_t>(a),bs=reinterpret_cast<uintptr_t>(b);
    uint64_t al=uint64_t(h-1)*uint64_t(ra)+uint64_t(w)*16,bl=uint64_t(h-1)*uint64_t(rb)+uint64_t(w)*16;
    if(al>UINTPTR_MAX-as||bl>UINTPTR_MAX-bs)return false;
    return as+al<=bs||bs+bl<=as;
}
#endif

float sanitize(float v) { return std::isfinite(v) ? v : 0.0f; }
float clamp01f(float v) {
    v = sanitize(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
double sanitizeD(double v, double fallback) { return std::isfinite(v) ? v : fallback; }

// Run fn(y0,y1) over row bands in parallel; results are row-local so bit-identical.
template <typename F>
void runRows(int yBegin, int yEnd, F&& fn) {
    int h = yEnd - yBegin;
    if (h <= 0) return;
    unsigned hc = std::thread::hardware_concurrency();
    int nt = hc ? (int)hc : 1;
    if (nt > 32) nt = 32;
    if (nt > h) nt = h;
    if (h < 64) nt = 1;
    if (nt <= 1) { fn(yBegin, yEnd); return; }
    int chunk = (h + nt - 1) / nt;
    std::vector<std::thread> th;
    for (int t = 0; t < nt - 1; ++t) {
        int y0 = yBegin + t * chunk;
        int y1 = std::min(yEnd, y0 + chunk);
        if (y0 >= yEnd) break;
        th.emplace_back([&, y0, y1]() { fn(y0, y1); });
    }
    fn(yBegin + (nt - 1) * chunk, yEnd);
    for (auto& t : th) t.join();
}

class CelRestorePlugin : public OFX::ImageEffect {
public:
    explicit CelRestorePlugin(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        _srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
        _dstClip = fetchClip(kOfxImageEffectOutputClipName);
        _numberOfColors = fetchIntParam("numberOfColors");
        _useAutoColors = fetchBooleanParam("useAutoColors");
        _alphaThreshold = fetchDoubleParam("alphaThreshold");
        _hardenAlpha = fetchBooleanParam("hardenAlpha");
        _autoColorTolerance = fetchDoubleParam("autoColorTolerance");
        _thinLineProtection = fetchBooleanParam("thinLineProtection");
        for (int i = 0; i < 100; ++i) {
            _colors[i] = fetchRGBParam(std::string("color") + std::to_string(i + 1));
        }
        _strength = fetchDoubleParam("strength");
        _edgeThreshold = fetchDoubleParam("edgeThreshold");
    }

    bool isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&) override { return false; }
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args, OFX::RegionOfInterestSetter& rois) override {
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        // Full source is needed for auto palette discovery and immutable anchors.
        rois.setRegionOfInterest(*_srcClip, _srcClip->getRegionOfDefinition(args.time));
#else
        (void)args; (void)rois;
#endif
    }

    void render(const OFX::RenderArguments& args) override {
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        const auto sourceRod = _srcClip->getRegionOfDefinition(args.time);
        std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(args.time, sourceRod));
#else
        std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(args.time));
#endif
        std::unique_ptr<OFX::Image> dst(_dstClip->fetchImage(args.time));
        if (!src || !dst) return;

        const OfxRectI srcBounds = src->getBounds();
        const OfxRectI dstBounds = dst->getBounds();
        const int W = srcBounds.x2 - srcBounds.x1;
        const int H = srcBounds.y2 - srcBounds.y1;
        if (W <= 0 || H <= 0) return;

        const OFX::BitDepthEnum srcDepth = src->getPixelDepth();
        const OFX::BitDepthEnum dstDepth = dst->getPixelDepth();
        const bool srcPremul = (src->getPreMultiplication() == OFX::eImagePreMultiplied);
        const bool dstPremul = (dst->getPreMultiplication() == OFX::eImagePreMultiplied);

        celrestore::BitDepth coreDepth = celrestore::BitDepth::F32;
        if (srcDepth == OFX::eBitDepthUByte) coreDepth = celrestore::BitDepth::U8;
        else if (srcDepth == OFX::eBitDepthUShort) coreDepth = celrestore::BitDepth::U16;

        // Output intersection (needed early for the direct-float-output fast path).
        const int ix1 = std::max(args.renderWindow.x1, dstBounds.x1);
        const int iy1 = std::max(args.renderWindow.y1, dstBounds.y1);
        const int ix2 = std::min(args.renderWindow.x2, dstBounds.x2);
        const int iy2 = std::min(args.renderWindow.y2, dstBounds.y2);

        // Params (108 total): donor 106 (numberOfColors, useAutoColors, alphaThreshold,
        // hardenAlpha, autoColorTolerance, thinLineProtection, color1..color100) plus legacy
        // strength/edgeThreshold. All read at args.time for keyframed hosts.
        int nColors = 0;
        _numberOfColors->getValueAtTime(args.time, nColors);
        nColors = std::max(0, std::min(100, nColors));
        celrestore::Params params;
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        params.keySafeBoundaries = true;
#endif
        { bool v = false; _useAutoColors->getValueAtTime(args.time, v); params.useAutoColors = v; }
        params.maxAutoColors = 9999;
        {
            double v = 0.5; _alphaThreshold->getValueAtTime(args.time, v);
            v = sanitizeD(v, 0.5);
            params.alphaThreshold = (float)std::max(0.0, std::min(1.0, v));
        }
        { bool v = false; _hardenAlpha->getValueAtTime(args.time, v); params.hardenAlpha = v; }
        {
            double v = 0.0; _autoColorTolerance->getValueAtTime(args.time, v);
            v = sanitizeD(v, 0.0);
            params.autoColorTolerance = (float)std::max(0.0, std::min(0.1, v));
        }
        { bool v = false; _thinLineProtection->getValueAtTime(args.time, v); params.thinLineProtection = v; }
        params.threads = 0;  // auto
        for (int i = 0; i < nColors; ++i) {
            double r = 0.0, g = 0.0, b = 0.0;
            _colors[i]->getValueAtTime(args.time, r, g, b);
            celrestore::Color c;
            c.r = static_cast<float>(sanitizeD(r, 0.0));
            c.g = static_cast<float>(sanitizeD(g, 0.0));
            c.b = static_cast<float>(sanitizeD(b, 0.0));
            c.a = 1.0f;
            params.colors.push_back(c);
        }
        // Legacy compat: strength<=0 identity, 0<strength<1 premul blend, ==1 core output.
        // edgeThreshold is preserved but inert.
        double strengthVal = 1.0;
        _strength->getValueAtTime(args.time, strengthVal);
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        // A fractional strength recreates the intermediate RGB intentionally.
        // Disable it in this trial; pass through with OFX bypass instead.
        const double strengthRaw = 1.0;
#else
        const double strengthRaw = sanitizeD(strengthVal, 1.0);
#endif
        const float strengthClamped = clamp01f(static_cast<float>(strengthRaw));
        const bool identityMode = strengthRaw <= 0.0;
        const bool blendMode = !identityMode && strengthClamped < 1.0f;
        { double edgeVal = 0.05; _edgeThreshold->getValueAtTime(args.time, edgeVal); (void)edgeVal; }

        const bool trace=W>=1900&&std::getenv("AC_AAA_SPEED_PROFILE");
        auto tick=std::chrono::steady_clock::now();
        auto elapsed=[&](){return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-tick).count();};
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        // Real cel workflow: preserve pre-existing coverage, where all actual
        // KeySafe color decisions occur only at opaque pixels. Avoid allocating
        // two full straight RGBA images and their roundtrip. Any failed proof
        // uses the unchanged legacy wrapper below.
        if(!blendMode&&!identityMode&&srcDepth==OFX::eBitDepthFloat&&dstDepth==OFX::eBitDepthFloat&&srcPremul&&dstPremul&&
           params.keySafeBoundaries&&!params.hardenAlpha&&params.autoColorTolerance==0.f&&W<=16384&&H<=16384&&
           uint64_t(W)*H<=16777216&&ix1<=srcBounds.x1&&iy1<=srcBounds.y1&&ix2>=srcBounds.x2&&iy2>=srcBounds.y2){
            int sr=src->getRowBytes(),dr=dst->getRowBytes();
            const float* ss=static_cast<const float*>(src->getPixelAddress(srcBounds.x1,srcBounds.y1));
            float* dd=static_cast<float*>(dst->getPixelAddress(srcBounds.x1,srcBounds.y1));
            int proof=0;if(sr%16==0&&dr%16==0&&separatePositiveBuffers(ss,sr,dd,dr,W,H)){
                if(opaqueFinite(ss,sr/4,W,H))proof=2;
                else if(premulRangeFinite(ss,sr/4,W,H))proof=1;
            }
            if(proof){
                const double checkMs=elapsed();tick=std::chrono::steady_clock::now();
                if(proof==2){
                    celrestore::Render(ss,sr/4,dd,dr/4,W,H,params,celrestore::BitDepth::F32);
                    if(trace)std::fprintf(stderr,"AAA_PMA_HOST proof_ms=%.3f core_ms=%.3f opaque=1\n",checkMs,elapsed());
                    return;
                }
                if(celrestore::RenderKeySafePremulF32(ss,sr/4,dd,dr/4,W,H,params)){
                    if(trace)std::fprintf(stderr,"AAA_PMA_HOST proof_ms=%.3f core_ms=%.3f\n",checkMs,elapsed());
                    return;
                }
            }
        }
#endif
        // Fast path: Float + straight source can be read in place by the core
        // (rowBytes stride), avoiding a full-frame copy. Identical results for
        // finite input; a non-finite prescan falls back to the sanitized copy.
        const float* coreSrc = nullptr;
        int coreSrcStride = W * 4;
        const int srcRowBytes = src->getRowBytes();
        bool directAlphaCompatible = !srcPremul;
        bool opaqueVerified = false;
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        // Permit an opaque premultiplied input only after validating it.
        directAlphaCompatible=true;
#endif
        if (!blendMode && !identityMode && srcDepth == OFX::eBitDepthFloat && directAlphaCompatible && srcRowBytes >= W * 16 && (srcRowBytes % 16) == 0) {
            const void* base = src->getPixelAddress(srcBounds.x1, srcBounds.y1);
            if (base) { coreSrc = static_cast<const float*>(base); coreSrcStride = srcRowBytes / 4; }
        }
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        if(coreSrc && (srcPremul || dstPremul)) {
            opaqueVerified=opaqueFinite(coreSrc,coreSrcStride,W,H);
            if(srcPremul && !opaqueVerified) coreSrc=nullptr;
        }
#endif
        if (coreSrc && !opaqueVerified) {
            // Vectorizable OR-scan: a non-finite float has exponent bits all set,
            // so OR-ing (bits & exponent mask) can only reach the full mask when
            // a non-finite (or huge finite) value is present. A false suspect
            // merely selects the sanitized copy path, which is bit-identical
            // for finite input, so results are unchanged either way.
            unsigned int expOr = 0u;
            const unsigned int* rows = reinterpret_cast<const unsigned int*>(coreSrc);
            if (coreSrcStride == W * 4) {
                const long long total = (long long)W * (long long)H * 4LL;
                #pragma omp parallel for reduction(|:expOr) schedule(static)
                for (long long i = 0; i < total; ++i) expOr |= rows[(size_t)i] & 0x7F800000u;
            } else {
                #pragma omp parallel for reduction(|:expOr) schedule(static)
                for (int y = 0; y < H; ++y) {
                    const unsigned int* row = rows + (size_t)y * (size_t)coreSrcStride;
                    for (int i = 0; i < W * 4; ++i) expOr |= row[i] & 0x7F800000u;
                }
            }
            if (expOr == 0x7F800000u) coreSrc = nullptr;
        }

        // Source -> straight float RGBA (row-parallel, identical results).
        std::vector<float> srcBuf;
        if (!coreSrc) srcBuf.assign(static_cast<size_t>(W) * H * 4, 0.0f);
        if (!coreSrc) { runRows(0, H, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const void* rowp = src->getPixelAddress(srcBounds.x1, srcBounds.y1 + y);
                if (!rowp) continue;
                float* orow = &srcBuf[(static_cast<size_t>(y) * W) * 4];  // (fallback buffer)
                for (int x = 0; x < W; ++x) {
                    float r = 0.0f, g = 0.0f, b = 0.0f, a = 0.0f;
                    if (srcDepth == OFX::eBitDepthFloat) {
                        const float* f = static_cast<const float*>(rowp) + (size_t)x * 4;
                        r = f[0]; g = f[1]; b = f[2]; a = f[3];
                    } else if (srcDepth == OFX::eBitDepthUShort) {
                        const unsigned short* s = static_cast<const unsigned short*>(rowp) + (size_t)x * 4;
                        r = s[0] / 65535.0f; g = s[1] / 65535.0f; b = s[2] / 65535.0f; a = s[3] / 65535.0f;
                    } else if (srcDepth == OFX::eBitDepthUByte) {
                        const unsigned char* u = static_cast<const unsigned char*>(rowp) + (size_t)x * 4;
                        r = u[0] / 255.0f; g = u[1] / 255.0f; b = u[2] / 255.0f; a = u[3] / 255.0f;
                    } else {
                        const float* f = static_cast<const float*>(rowp) + (size_t)x * 4;
                        r = f[0]; g = f[1]; b = f[2]; a = f[3];
                    }
                    r = sanitize(r); g = sanitize(g); b = sanitize(b); a = sanitize(a);
                    if (srcPremul) {
#if defined(AC_AAA_KEY_SAFE_TRIAL)
                        if(a==1.0f) { /* exact identity, no divides */ }
                        else
#endif
                        if (a > 0.0f) { r /= a; g /= a; b /= a; }
                        else { r = 0.0f; g = 0.0f; b = 0.0f; }
                    }
                    float* o = orow + (size_t)x * 4;
                    o[0] = sanitize(r); o[1] = sanitize(g); o[2] = sanitize(b); o[3] = sanitize(a);
                }
            }
        }); }
        if (!coreSrc) { coreSrc = srcBuf.data(); coreSrcStride = W * 4; }
        const double prepMs=elapsed();tick=std::chrono::steady_clock::now();

        if (ix1 >= ix2 || iy1 >= iy2) return;

        // Fast path: Float + straight output whose renderWindow covers the whole
        // source rect: let the core write directly into the output image.
        float* coreDst = nullptr;
        int coreDstStride = W * 4;
        const int dstRowBytes = dst->getRowBytes();
        if (!blendMode && !identityMode && dstDepth == OFX::eBitDepthFloat && (!dstPremul || opaqueVerified) && dstRowBytes >= W * 16 && (dstRowBytes % 16) == 0 &&
            ix1 <= srcBounds.x1 && iy1 <= srcBounds.y1 && ix2 >= srcBounds.x2 && iy2 >= srcBounds.y2) {
            void* base = dst->getPixelAddress(srcBounds.x1, srcBounds.y1);
            if (base) { coreDst = static_cast<float*>(base); coreDstStride = dstRowBytes / 4; }
        }
        // Fallback buffer: uninitialized (core Pass 1 writes every pixel).
        std::unique_ptr<float[]> dstOwned;
        if (!coreDst) { dstOwned.reset(new float[static_cast<size_t>(W) * H * 4]); coreDst = dstOwned.get(); }
        float* dstBuf = nullptr;double coreMs=0;
        if (identityMode) {
            // Sanitized straight source copy (materialized above); the copy-out
            // below converts to the output depth/premultiplication exactly.
            dstBuf = srcBuf.data();
        } else {
            celrestore::Render(coreSrc, coreSrcStride, coreDst, coreDstStride, W, H, params, coreDepth);
            coreMs=elapsed();tick=std::chrono::steady_clock::now();
            if (!dstOwned){if(trace)std::fprintf(stderr,"AAA_HOST prep_ms=%.3f core_ms=%.3f output_ms=0 direct=1\n",prepMs,coreMs);return;}  // direct output complete
            dstBuf = dstOwned.get();
        }
        if (blendMode) {
            // Legacy blend: out = strength*core + (1-strength)*source in premul space.
            const float s = strengthClamped;
            const float invS = 1.0f - s;
            auto writePx = [&](void* rowp, size_t col, float r, float g, float b, float a) {
                if (dstDepth == OFX::eBitDepthFloat) {
                    float* f = static_cast<float*>(rowp) + col;
                    f[0] = sanitize(r); f[1] = sanitize(g); f[2] = sanitize(b); f[3] = sanitize(a);
                } else if (dstDepth == OFX::eBitDepthUShort) {
                    unsigned short* u = static_cast<unsigned short*>(rowp) + col;
                    u[0] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(r)) * 65535.0));
                    u[1] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(g)) * 65535.0));
                    u[2] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(b)) * 65535.0));
                    u[3] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(a)) * 65535.0));
                } else if (dstDepth == OFX::eBitDepthUByte) {
                    unsigned char* u = static_cast<unsigned char*>(rowp) + col;
                    u[0] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(r)) * 255.0));
                    u[1] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(g)) * 255.0));
                    u[2] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(b)) * 255.0));
                    u[3] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(a)) * 255.0));
                } else {
                    float* f = static_cast<float*>(rowp) + col;
                    f[0] = sanitize(r); f[1] = sanitize(g); f[2] = sanitize(b); f[3] = sanitize(a);
                }
            };
            runRows(iy1, iy2, [&](int y0, int y1) {
                for (int y = y0; y < y1; ++y) {
                    const int sy = y - srcBounds.y1;
                    if (sy < 0 || sy >= H) continue;
                    void* rowp = dst->getPixelAddress(ix1, y);
                    if (!rowp) continue;
                    for (int x = ix1; x < ix2; ++x) {
                        const int sx = x - srcBounds.x1;
                        if (sx < 0 || sx >= W) continue;
                        const size_t idx = (static_cast<size_t>(sy) * W + sx) * 4;
                        const float* ss = &srcBuf[idx];
                        const float* cc = &dstBuf[idx];
                        const float sa = sanitize(ss[3]);
                        const float ca = sanitize(cc[3]);
                        const float ba = s * ca + invS * sa;
                        const float br = s * sanitize(cc[0]) * ca + invS * sanitize(ss[0]) * sa;
                        const float bg = s * sanitize(cc[1]) * ca + invS * sanitize(ss[1]) * sa;
                        const float bb = s * sanitize(cc[2]) * ca + invS * sanitize(ss[2]) * sa;
                        float outR = 0.0f, outG = 0.0f, outB = 0.0f;
                        if (dstPremul) { outR = br; outG = bg; outB = bb; }
                        else if (ba > 0.0f) { outR = br / ba; outG = bg / ba; outB = bb / ba; }
                        writePx(rowp, (size_t)(x - ix1) * 4, outR, outG, outB, ba);
                    }
                }
            });
            return;
        }

        runRows(iy1, iy2, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const int sy = y - srcBounds.y1;
                if (sy < 0 || sy >= H) continue;
                void* rowp = dst->getPixelAddress(ix1, y);
                if (!rowp) continue;
                for (int x = ix1; x < ix2; ++x) {
                    const int sx = x - srcBounds.x1;
                    if (sx < 0 || sx >= W) continue;
                    const float* s = &dstBuf[(static_cast<size_t>(sy) * W + sx) * 4];
                    float r = sanitize(s[0]), g = sanitize(s[1]), b = sanitize(s[2]), a = sanitize(s[3]);
                    if (dstPremul) {
#if defined(AC_AAA_KEY_SAFE_TRIAL)
                        if(a==1.0f) { /* exact identity */ }
                        else
#endif
                        if (a == 0.0f) { r = 0.0f; g = 0.0f; b = 0.0f; }
                        else { r *= a; g *= a; b *= a; }
                    }
                    const size_t col = (size_t)(x - ix1) * 4;  // rowp is at (ix1,y)
                    if (dstDepth == OFX::eBitDepthFloat) {
                        float* f = static_cast<float*>(rowp) + col;
                        f[0] = sanitize(r); f[1] = sanitize(g); f[2] = sanitize(b); f[3] = sanitize(a);
                    } else if (dstDepth == OFX::eBitDepthUShort) {
                        unsigned short* u = static_cast<unsigned short*>(rowp) + col;
                        u[0] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(r)) * 65535.0));
                        u[1] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(g)) * 65535.0));
                        u[2] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(b)) * 65535.0));
                        u[3] = static_cast<unsigned short>(std::lround(static_cast<double>(clamp01f(a)) * 65535.0));
                    } else if (dstDepth == OFX::eBitDepthUByte) {
                        unsigned char* u = static_cast<unsigned char*>(rowp) + col;
                        u[0] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(r)) * 255.0));
                        u[1] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(g)) * 255.0));
                        u[2] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(b)) * 255.0));
                        u[3] = static_cast<unsigned char>(std::lround(static_cast<double>(clamp01f(a)) * 255.0));
                    } else {
                        float* f = static_cast<float*>(rowp) + col;
                        f[0] = sanitize(r); f[1] = sanitize(g); f[2] = sanitize(b); f[3] = sanitize(a);
                    }
                }
            }
        });
        if(trace)std::fprintf(stderr,"AAA_HOST prep_ms=%.3f core_ms=%.3f output_ms=%.3f direct=0\n",prepMs,coreMs,elapsed());
    }

private:
    OFX::Clip* _srcClip = nullptr;
    OFX::Clip* _dstClip = nullptr;
    OFX::IntParam* _numberOfColors = nullptr;
    OFX::BooleanParam* _useAutoColors = nullptr;
    OFX::DoubleParam* _alphaThreshold = nullptr;
    OFX::BooleanParam* _hardenAlpha = nullptr;
    OFX::DoubleParam* _autoColorTolerance = nullptr;
    OFX::BooleanParam* _thinLineProtection = nullptr;
    OFX::RGBParam* _colors[100] = {};
    OFX::DoubleParam* _strength = nullptr;
    OFX::DoubleParam* _edgeThreshold = nullptr;
};

class CelRestorePluginFactory : public OFX::PluginFactoryHelper<CelRestorePluginFactory> {
public:
    CelRestorePluginFactory() : OFX::PluginFactoryHelper<CelRestorePluginFactory>(kPluginId, 1, 2) {}

    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription(kPluginDescription);
        desc.addSupportedContext(OFX::eContextFilter);
        desc.addSupportedContext(OFX::eContextGeneral);
        desc.addSupportedBitDepth(OFX::eBitDepthFloat);
        desc.addSupportedBitDepth(OFX::eBitDepthUShort);
        desc.addSupportedBitDepth(OFX::eBitDepthUByte);
        desc.setSingleInstance(false);
        desc.setHostFrameThreading(false);
        desc.setSupportsTiles(false);
        desc.setSupportsMultiResolution(false);
        desc.setSupportsMultipleClipDepths(false);
        desc.setSupportsMultipleClipPARs(false);
        desc.setSupportsOpenCLRender(false);
        desc.setSupportsCudaRender(false);
        desc.setRenderThreadSafety(OFX::eRenderInstanceSafe);
    }

    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum) override {
        OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
        src->addSupportedComponent(OFX::ePixelComponentRGBA);
        src->setSupportsTiles(false);
        src->setTemporalClipAccess(false);
        OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
        dst->addSupportedComponent(OFX::ePixelComponentRGBA);
        dst->setSupportsTiles(false);
        dst->setTemporalClipAccess(false);

        OFX::IntParamDescriptor* np = desc.defineIntParam("numberOfColors");
        np->setLabel("Number of Colors");
        np->setScriptName("numberOfColors");
        np->setRange(0, 100);
        np->setDisplayRange(0, 100);
        np->setDefault(0);

        OFX::BooleanParamDescriptor* ap = desc.defineBooleanParam("useAutoColors");
        ap->setLabel("Use Automatic Colors");
        ap->setScriptName("useAutoColors");
        ap->setDefault(true);

        OFX::DoubleParamDescriptor* at = desc.defineDoubleParam("alphaThreshold");
        at->setLabel("Alpha Hardening Threshold");
        at->setScriptName("alphaThreshold");
        at->setRange(0.0, 1.0);
        at->setDisplayRange(0.0, 1.0);
        at->setDefault(0.5);

        OFX::BooleanParamDescriptor* ha = desc.defineBooleanParam("hardenAlpha");
        ha->setLabel("Harden Alpha");
        ha->setScriptName("hardenAlpha");
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        ha->setDefault(false);
#else
        ha->setDefault(true);
#endif

        OFX::DoubleParamDescriptor* act = desc.defineDoubleParam("autoColorTolerance");
        act->setLabel("Auto Palette Tolerance");
        act->setScriptName("autoColorTolerance");
        act->setRange(0.0, 0.1);
        act->setDisplayRange(0.0, 0.1);
        act->setDefault(0.0);

        OFX::BooleanParamDescriptor* tlp = desc.defineBooleanParam("thinLineProtection");
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        tlp->setLabel("Protect Thin Lines (Alpha Hardening Only)");
#else
        tlp->setLabel("Thin Line Protection");
#endif
        tlp->setScriptName("thinLineProtection");
        tlp->setDefault(true);

        for (int i = 0; i < 100; ++i) {
            const std::string name = std::string("color") + std::to_string(i + 1);
            OFX::RGBParamDescriptor* cp = desc.defineRGBParam(name);
            cp->setLabel(std::string("Color ") + std::to_string(i + 1));
            cp->setScriptName(name);
            cp->setDefault(0.0, 0.0, 0.0);
        }

        OFX::DoubleParamDescriptor* st = desc.defineDoubleParam("strength");
        st->setLabel("Strength (legacy)");
        st->setScriptName("strength");
        st->setRange(0.0, 1.0);
        st->setDisplayRange(0.0, 1.0);
        st->setDefault(1.0);

        OFX::DoubleParamDescriptor* et = desc.defineDoubleParam("edgeThreshold");
        et->setLabel("Edge Threshold (legacy, no effect)");
        et->setScriptName("edgeThreshold");
        et->setRange(0.01, 0.5);
        et->setDisplayRange(0.01, 0.5);
        et->setDefault(0.05);
#if defined(AC_AAA_KEY_SAFE_TRIAL)
        st->setIsSecret(true);
        et->setIsSecret(true);
#endif
    }

    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override { return new CelRestorePlugin(handle); }
};

OFX::PluginFactory* OFX_plugin_factory = new CelRestorePluginFactory();

} // namespace

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
