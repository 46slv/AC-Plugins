// AC AntiAntiAlias OFX plugin: AC Suite integration of the CelRestore core (OpenFX 1.4).
// Removes anti-aliasing and posterizes to a palette. See docs/contracts/p2-olm-core.md (Item 212 v1.1).
// Copyright 2026 CelRestore contributors. Licensed under the Apache License, Version 2.0 (see NOTICE/LICENSE).
// Modified for AC Suite (Item 212): suite plugin identity, legacy strength/edgeThreshold
// compat parameters, getValueAtTime parameter reads, and a non-finite prescan of the direct path.
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "celrestore/celrestore_core.h"
#include "aaa_cuda.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

const char* kPluginId = "com.46slv.ac.antiantialias";
const char* kPluginLabel = "AC AntiAntiAlias";
const char* kPluginGroup = "AC";
const char* kPluginDescription =
    "AC AntiAntiAlias: AA removal + palette quantization (OLM Anti Anti Alias compatible pipeline, cel-art enhancements)";

float sanitize(float v) { return std::isfinite(v) ? v : 0.0f; }
float clamp01f(float v) {
    v = sanitize(v);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}
double sanitizeD(double v, double fallback) { return std::isfinite(v) ? v : fallback; }

// Opt-in process-local diagnostic for isolated host QA. No log or filesystem
// activity in ordinary rendering. Record route + wall time, never pixel data.
struct RenderTrace {
    const char* path = std::getenv("AC_AAA_PRIVATE_TRACE");
    double time;
    std::chrono::steady_clock::time_point started;
    int w=0,h=0;
    const char* route="cpu";
    explicit RenderTrace(double t):time(t),started(std::chrono::steady_clock::now()){}
    ~RenderTrace() {
        if (!path || !*path) return;
        try {
            static std::mutex mu;
            std::lock_guard<std::mutex> lock(mu);
            std::FILE* f=nullptr;
#if defined(_MSC_VER)
            if (fopen_s(&f,path,"a")!=0 || !f) return;
#else
            f=std::fopen(path,"a"); if (!f) return;
#endif
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
            std::fprintf(f,"%.6f,%d,%d,%s,%.6f\n",time,w,h,route,ms);
            std::fclose(f);
        } catch (...) {}
    }
};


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
        _blendGate = fetchBooleanParam("blendGate");
        _thinLineAutoColors = fetchBooleanParam("thinLineAutoColors");
        _linePreserve = fetchBooleanParam("linePreserve");
        for (int i = 0; i < 100; ++i) {
            _colors[i] = fetchRGBParam(std::string("color") + std::to_string(i + 1));
        }
        _strength = fetchDoubleParam("strength");
        _edgeThreshold = fetchDoubleParam("edgeThreshold");
    }

    bool isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&) override { return false; }
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments&, OFX::RegionOfInterestSetter&) override {}

    void render(const OFX::RenderArguments& args) override {
        RenderTrace trace(args.time);
        std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(args.time));
        std::unique_ptr<OFX::Image> dst(_dstClip->fetchImage(args.time));
        if (!src || !dst) return;

        const OfxRectI srcBounds = src->getBounds();
        const OfxRectI dstBounds = dst->getBounds();
        const int W = srcBounds.x2 - srcBounds.x1;
        const int H = srcBounds.y2 - srcBounds.y1;
        trace.w=W; trace.h=H;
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

        // Params (111 total): donor 106 (numberOfColors, useAutoColors, alphaThreshold,
        // hardenAlpha, autoColorTolerance, thinLineProtection, color1..color100) plus legacy
        // strength/edgeThreshold and Item 219 line-preservation switches
        // (blendGate, thinLineAutoColors, linePreserve). All read at args.time.
        int nColors = 0;
        _numberOfColors->getValueAtTime(args.time, nColors);
        nColors = std::max(0, std::min(100, nColors));
        celrestore::Params params;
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
        { bool v = true; _blendGate->getValueAtTime(args.time, v); params.blendGate = v; }
        { bool v = true; _thinLineAutoColors->getValueAtTime(args.time, v); params.thinLineAutoColors = v; }
        { bool v = true; _linePreserve->getValueAtTime(args.time, v); params.linePreserve = v; }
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
        const double strengthRaw = sanitizeD(strengthVal, 1.0);
        const float strengthClamped = clamp01f(static_cast<float>(strengthRaw));
        const bool identityMode = strengthRaw <= 0.0;
        const bool blendMode = !identityMode && strengthClamped < 1.0f;
        { double edgeVal = 0.05; _edgeThreshold->getValueAtTime(args.time, edgeVal); (void)edgeVal; }

        // GPU host images are device pointers. Dispatch before any CPU pixel
        // address or opacity scan. Unsupported/failure cases use explicit
        // device staging, never accidental CPU dereference of device memory.
        if (args.isEnabledCudaRender) {
            trace.route="cuda-cpu-fallback";
            auto depthOf=[](OFX::BitDepthEnum d) {
                return d==OFX::eBitDepthUByte?celrestore::BitDepth::U8 :
                    d==OFX::eBitDepthUShort?celrestore::BitDepth::U16:celrestore::BitDepth::F32;
            };
            celrestore::gpu::Image in{src->getPixelData(),src->getRowBytes(),srcBounds.x1,srcBounds.y1,
                W,H,coreDepth,srcPremul};
            celrestore::gpu::Image out{dst->getPixelData(),dst->getRowBytes(),dstBounds.x1,dstBounds.y1,
                dstBounds.x2-dstBounds.x1,dstBounds.y2-dstBounds.y1,depthOf(dstDepth),dstPremul};
            celrestore::gpu::Window rw{ix1,iy1,ix2,iy2};
            try {
                if (celrestore::gpu::render(args.pCudaStream,in,out,rw,params,strengthClamped,args.time)) { trace.route="cuda-native"; return; }
            } catch (...) { /* exact staged CPU fallback below */ }
            if (!celrestore::gpu::device_cpu_fallback(args.pCudaStream,in,out,rw,params,strengthClamped)) {
                trace.route="cuda-error"; OFX::throwSuiteStatusException(kOfxStatFailed);
            }
            return;
        }

        // Default exact auto uses a row-run scan over the whole source.
        // Prove the existing finite/opaque direct condition in that sweep
        // instead of reading the entire source again in a separate prescan.
        // A cheap sample only rejects clearly transparent images; it never
        // substitutes for the complete core proof. All fallback paths remain.
        if (!blendMode && !identityMode && srcDepth==OFX::eBitDepthFloat &&
            dstDepth==OFX::eBitDepthFloat && params.useAutoColors &&
            params.autoColorTolerance==0.0f && (size_t)W*(size_t)H>=262144 &&
            src->getRowBytes()>=W*16 && dst->getRowBytes()>=W*16 &&
            src->getRowBytes()%16==0 && dst->getRowBytes()%16==0 &&
            ix1<=srcBounds.x1 && iy1<=srcBounds.y1 &&
            ix2>=srcBounds.x2 && iy2>=srcBounds.y2) {
            const float* input=static_cast<const float*>(src->getPixelAddress(srcBounds.x1,srcBounds.y1));
            float* output=static_cast<float*>(dst->getPixelAddress(srcBounds.x1,srcBounds.y1));
            const bool requireOpaque=srcPremul||dstPremul;
            bool attempt=input && output;
            const int stride=src->getRowBytes()/4;
            if(attempt && requireOpaque) {
                for(int y:{0,H/2,H-1}) for(int x:{0,W/2,W-1})
                    if(input[(size_t)y*stride+(size_t)x*4+3]!=1.0f) attempt=false;
            }
            if(attempt && celrestore::RenderVerifiedFloat(input,stride,output,dst->getRowBytes()/4,
                              W,H,params,requireOpaque)) { trace.route="cpu-verified"; return; }
        }

        // Float straight source can be read in place. Premultiplied float
        // is equally safe only when every source alpha is bit-exact 1.0 and
        // all samples are finite. In that case divide/multiply by 1 is an
        // identity (including signed zero), so avoid both large staging
        // buffers even if the host advertises premultiplied video.
        const float* coreSrc = nullptr;
        int coreSrcStride = W * 4;
        const int srcRowBytes = src->getRowBytes();
        bool opaqueFiniteSource = false;
        if (!blendMode && !identityMode && srcDepth == OFX::eBitDepthFloat && srcRowBytes >= W * 16 && (srcRowBytes % 16) == 0) {
            const void* base = src->getPixelAddress(srcBounds.x1, srcBounds.y1);
            if (base) { coreSrc = static_cast<const float*>(base); coreSrcStride = srcRowBytes / 4; }
        }
        if (coreSrc) {
            // Vectorizable OR-scan: a non-finite float has exponent bits all set,
            // so OR-ing (bits & exponent mask) can only reach the full mask when
            // a non-finite (or huge finite) value is present. A false suspect
            // merely selects the sanitized copy path, which is bit-identical
            // for finite input, so results are unchanged either way.
            unsigned int expOr = 0u;
            const unsigned int* rows = reinterpret_cast<const unsigned int*>(coreSrc);
            if (srcPremul || dstPremul) {
                unsigned int alphaDiff = 0u;
                // A bitwise OR of the differences proves every A == 1.0f.
                // Check exponent per sample in the same sweep. Conservative
                // false-suspect exponent OR uses the existing safe path.
                #pragma omp parallel for reduction(|:expOr,alphaDiff) schedule(static)
                for (int y = 0; y < H; ++y) {
                    const unsigned int* row = rows + (size_t)y * (size_t)coreSrcStride;
                    for (int x = 0; x < W; ++x) {
                        const unsigned int* q = row + (size_t)x * 4;
                        expOr |= (q[0] | q[1] | q[2] | q[3]) & 0x7F800000u;
                        alphaDiff |= q[3] ^ 0x3F800000u;
                    }
                }
                opaqueFiniteSource = alphaDiff == 0u && expOr != 0x7F800000u;
                if (srcPremul && !opaqueFiniteSource) coreSrc = nullptr;
            } else if (coreSrcStride == W * 4) {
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
                        if (a > 0.0f) { r /= a; g /= a; b /= a; }
                        else { r = 0.0f; g = 0.0f; b = 0.0f; }
                    }
                    float* o = orow + (size_t)x * 4;
                    o[0] = sanitize(r); o[1] = sanitize(g); o[2] = sanitize(b); o[3] = sanitize(a);
                }
            }
        }); }
        if (!coreSrc) { coreSrc = srcBuf.data(); coreSrcStride = W * 4; }

        if (ix1 >= ix2 || iy1 >= iy2) return;

        // Direct float output only for the full source rect. Opaque finite
        // input preserves alpha=1 in all core passes; require finite manual
        // palette values as well so the old sanitize-on-copy is redundant.
        float* coreDst = nullptr;
        int coreDstStride = W * 4;
        const int dstRowBytes = dst->getRowBytes();
        bool finiteManual = true;
        for (const auto& c : params.colors)
            if (!(std::isfinite(c.r) && std::isfinite(c.g) && std::isfinite(c.b))) finiteManual = false;
        if (!blendMode && !identityMode && dstDepth == OFX::eBitDepthFloat &&
            (!dstPremul || (opaqueFiniteSource && finiteManual)) && dstRowBytes >= W * 16 && (dstRowBytes % 16) == 0 &&
            ix1 <= srcBounds.x1 && iy1 <= srcBounds.y1 && ix2 >= srcBounds.x2 && iy2 >= srcBounds.y2) {
            void* base = dst->getPixelAddress(srcBounds.x1, srcBounds.y1);
            if (base) { coreDst = static_cast<float*>(base); coreDstStride = dstRowBytes / 4; }
        }
        // Fallback buffer: uninitialized (core Pass 1 writes every pixel).
        std::unique_ptr<float[]> dstOwned;
        if (!coreDst) { dstOwned.reset(new float[static_cast<size_t>(W) * H * 4]); coreDst = dstOwned.get(); }
        float* dstBuf = nullptr;
        if (identityMode) {
            // Sanitized straight source copy (materialized above); the copy-out
            // below converts to the output depth/premultiplication exactly.
            dstBuf = srcBuf.data();
        } else {
            celrestore::Render(coreSrc, coreSrcStride, coreDst, coreDstStride, W, H, params, coreDepth);
            if (!dstOwned) return;  // direct output complete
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
    OFX::BooleanParam* _blendGate = nullptr;
    OFX::BooleanParam* _thinLineAutoColors = nullptr;
    OFX::BooleanParam* _linePreserve = nullptr;
    OFX::RGBParam* _colors[100] = {};
    OFX::DoubleParam* _strength = nullptr;
    OFX::DoubleParam* _edgeThreshold = nullptr;
};

class CelRestorePluginFactory : public OFX::PluginFactoryHelper<CelRestorePluginFactory> {
public:
    CelRestorePluginFactory() : OFX::PluginFactoryHelper<CelRestorePluginFactory>(kPluginId, 1, 1) {}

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
        if (celrestore::gpu::available()) {
            desc.setSupportsCudaRender(true);
            desc.setSupportsCudaStream(true);
        } else {
            desc.setSupportsCudaRender(false);
        }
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

        // Resolve uses the hierarchy; paged hosts keep the same controls.
        auto* page = desc.definePageParam("controls");
        page->setLabel("Controls");
        auto* colors = desc.defineGroupParam("colorSelection");
        colors->setLabel("Color Selection");
        colors->setOpen(false);

        OFX::IntParamDescriptor* np = desc.defineIntParam("numberOfColors");
        np->setLabel("Number of Colors");
        np->setScriptName("numberOfColors");
        np->setRange(0, 100);
        np->setDisplayRange(0, 100);
        np->setDefault(0);
        np->setParent(*colors);
        page->addChild(*np);

        OFX::BooleanParamDescriptor* ap = desc.defineBooleanParam("useAutoColors");
        ap->setLabel("Use Automatic Colors");
        ap->setScriptName("useAutoColors");
        ap->setDefault(true);
        ap->setParent(*colors);
        page->addChild(*ap);

        OFX::DoubleParamDescriptor* at = desc.defineDoubleParam("alphaThreshold");
        at->setLabel("Alpha Threshold");
        at->setScriptName("alphaThreshold");
        at->setRange(0.0, 1.0);
        at->setDisplayRange(0.0, 1.0);
        at->setDefault(0.5);

        OFX::BooleanParamDescriptor* ha = desc.defineBooleanParam("hardenAlpha");
        ha->setLabel("Harden Alpha");
        ha->setScriptName("hardenAlpha");
        ha->setDefault(true);

        OFX::DoubleParamDescriptor* act = desc.defineDoubleParam("autoColorTolerance");
        act->setLabel("Auto Color Tolerance");
        act->setScriptName("autoColorTolerance");
        act->setRange(0.0, 0.1);
        act->setDisplayRange(0.0, 0.1);
        act->setDefault(0.0);
        act->setParent(*colors);
        page->addChild(*act);

        OFX::BooleanParamDescriptor* tlp = desc.defineBooleanParam("thinLineProtection");
        tlp->setLabel("Thin Line Protection");
        tlp->setScriptName("thinLineProtection");
        tlp->setDefault(true);

        OFX::BooleanParamDescriptor* bg = desc.defineBooleanParam("blendGate");
        bg->setLabel("Blend Gate (line preserve)");
        bg->setScriptName("blendGate");
        bg->setDefault(true);

        OFX::BooleanParamDescriptor* tla = desc.defineBooleanParam("thinLineAutoColors");
        tla->setLabel("Auto Thin-Line Colors");
        tla->setScriptName("thinLineAutoColors");
        tla->setDefault(true);
        tla->setParent(*colors);
        page->addChild(*tla);

        OFX::BooleanParamDescriptor* lp = desc.defineBooleanParam("linePreserve");
        lp->setLabel("Line Preserve (partial alpha)");
        lp->setScriptName("linePreserve");
        lp->setDefault(true);

        for (int i = 0; i < 100; ++i) {
            const std::string name = std::string("color") + std::to_string(i + 1);
            OFX::RGBParamDescriptor* cp = desc.defineRGBParam(name);
            cp->setLabel(std::string("Color ") + std::to_string(i + 1));
            cp->setScriptName(name);
            cp->setDefault(0.0, 0.0, 0.0);
            cp->setParent(*colors);
            page->addChild(*cp);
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

        page->addChild(*at);
        page->addChild(*ha);
        page->addChild(*tlp);
        page->addChild(*bg);
        page->addChild(*lp);
        page->addChild(*st);
        page->addChild(*et);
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
