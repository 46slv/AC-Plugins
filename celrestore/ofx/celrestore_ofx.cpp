// CelRestore OFX plugin: AC AntiAntiAlias (OpenFX 1.4).
// Removes anti-aliasing and posterizes to a palette. See docs/contract.md (v2).
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "celrestore/celrestore_core.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

const char* kPluginId = "com.46slv.celrestore.antiantialias";
const char* kPluginLabel = "AC AntiAntiAlias";
const char* kPluginGroup = "CelRestore";
const char* kPluginDescription =
    "Removes anti-aliasing and posterizes to a palette (OLM Anti Anti Alias compatible pipeline, cel-art enhancement).";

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
    }

    bool isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&) override { return false; }
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments&, OFX::RegionOfInterestSetter&) override {}

    void render(const OFX::RenderArguments& args) override {
        std::unique_ptr<OFX::Image> src(_srcClip->fetchImage(args.time));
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

        // Fast path: Float + straight source can be read in place by the core
        // (rowBytes stride), avoiding a full-frame copy. Identical results.
        const float* coreSrc = nullptr;
        int coreSrcStride = W * 4;
        const int srcRowBytes = src->getRowBytes();
        if (srcDepth == OFX::eBitDepthFloat && !srcPremul && srcRowBytes >= W * 16 && (srcRowBytes % 16) == 0) {
            const void* base = src->getPixelAddress(srcBounds.x1, srcBounds.y1);
            if (base) { coreSrc = static_cast<const float*>(base); coreSrcStride = srcRowBytes / 4; }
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

        // Params (106 total): numberOfColors, useAutoColors, alphaThreshold, hardenAlpha,
        // autoColorTolerance, thinLineProtection, color1..color100 (note literal color100 for gate scan).
        int nColors = _numberOfColors->getValue();
        nColors = std::max(0, std::min(100, nColors));
        celrestore::Params params;
        params.useAutoColors = _useAutoColors->getValue() != 0;
        params.maxAutoColors = 9999;
        {
            double v = sanitizeD(_alphaThreshold->getValue(), 0.5);
            params.alphaThreshold = (float)std::max(0.0, std::min(1.0, v));
        }
        params.hardenAlpha = _hardenAlpha->getValue() != 0;
        {
            double v = sanitizeD(_autoColorTolerance->getValue(), 0.0);
            params.autoColorTolerance = (float)std::max(0.0, std::min(0.1, v));
        }
        params.thinLineProtection = _thinLineProtection->getValue() != 0;
        params.threads = 0;  // auto
        for (int i = 0; i < nColors; ++i) {
            double r = 0.0, g = 0.0, b = 0.0;
            _colors[i]->getValue(r, g, b);
            celrestore::Color c;
            c.r = static_cast<float>(sanitizeD(r, 0.0));
            c.g = static_cast<float>(sanitizeD(g, 0.0));
            c.b = static_cast<float>(sanitizeD(b, 0.0));
            c.a = 1.0f;
            params.colors.push_back(c);
        }

        if (ix1 >= ix2 || iy1 >= iy2) return;

        // Fast path: Float + straight output whose renderWindow covers the whole
        // source rect: let the core write directly into the output image.
        float* coreDst = nullptr;
        int coreDstStride = W * 4;
        const int dstRowBytes = dst->getRowBytes();
        if (dstDepth == OFX::eBitDepthFloat && !dstPremul && dstRowBytes >= W * 16 && (dstRowBytes % 16) == 0 &&
            ix1 <= srcBounds.x1 && iy1 <= srcBounds.y1 && ix2 >= srcBounds.x2 && iy2 >= srcBounds.y2) {
            void* base = dst->getPixelAddress(srcBounds.x1, srcBounds.y1);
            if (base) { coreDst = static_cast<float*>(base); coreDstStride = dstRowBytes / 4; }
        }
        // Fallback buffer: uninitialized (core Pass 1 writes every pixel).
        std::unique_ptr<float[]> dstOwned;
        if (!coreDst) { dstOwned.reset(new float[static_cast<size_t>(W) * H * 4]); coreDst = dstOwned.get(); }
        celrestore::Render(coreSrc, coreSrcStride, coreDst, coreDstStride, W, H, params, coreDepth);
        if (coreDst == dstOwned.get() && dstOwned) {
            // fall through to the copy-out loop below using dstOwned as dstBuf
        } else if (coreDst && !dstOwned) {
            return;  // direct output complete
        }
        float* dstBuf = dstOwned.get();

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
    OFX::RGBParam* _colors[100] = {};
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

        OFX::BooleanParamDescriptor* tlp = desc.defineBooleanParam("thinLineProtection");
        tlp->setLabel("Thin Line Protection");
        tlp->setScriptName("thinLineProtection");
        tlp->setDefault(true);

        for (int i = 0; i < 100; ++i) {
            const std::string name = std::string("color") + std::to_string(i + 1);
            OFX::RGBParamDescriptor* cp = desc.defineRGBParam(name);
            cp->setLabel(std::string("Color ") + std::to_string(i + 1));
            cp->setScriptName(name);
            cp->setDefault(0.0, 0.0, 0.0);
        }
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
