#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "distance_gradation_core.h"
#include "distance_gradation_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#define kPluginName "AC Distance Gradient"
#define kPluginGrouping "AC - Cel Shading"
#define kPluginDescription "Distance gradation"
#define kPluginIdentifier "com.46slv.ac.distancegradation"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

// MSVC OpenMP workers left in spin/block-wait state crash the host when it
// unloads (FreeLibrary) this DLL. PASSIVE wait policy parks idle workers in
// a proper sleep and unloads cleanly. Set it at PROCESS_ATTACH via the
// Win32 API directly (runs before CRT/OpenMP initializers and needs no CRT
// state), so the OpenMP runtime picks it up at its own initialization.
extern "C" int __stdcall SetEnvironmentVariableA(const char*, const char*);
extern "C" int __stdcall DllMain(void*, unsigned long reason, void*) {
    if (reason == 1 /* DLL_PROCESS_ATTACH */) {
        SetEnvironmentVariableA("OMP_WAIT_POLICY", "PASSIVE");
    }
    return 1;
}

class DGPlugin : public OFX::ImageEffect {
public:
    explicit DGPlugin(OfxImageEffectHandle h);
    void render(const OFX::RenderArguments& args) override;
    bool isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&) override { return false; }
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments& args, OFX::RegionOfInterestSetter& rois) override {}
private:
    OFX::Clip* m_Dst;
    OFX::Clip* m_Src;
public:
    // params
    OFX::BooleanParam* p_invert;
    OFX::ChoiceParam* p_inOut;
    OFX::IntParam* p_insideThreshold;
    OFX::IntParam* p_outsideThreshold;
    OFX::ChoiceParam* p_renderMode;
    OFX::BooleanParam* p_useBgColor;
    OFX::RGBParam* p_gradColor;
    OFX::RGBParam* p_bgColor;
    OFX::ChoiceParam* p_interpMode;
    OFX::DoubleParam* p_power;
    OFX::ChoiceParam* p_blurMode;
    OFX::IntParam* p_blurSize;
    OFX::BooleanParam* p_usePadding;
};

DGPlugin::DGPlugin(OfxImageEffectHandle h) : ImageEffect(h) {
    m_Dst = fetchClip(kOfxImageEffectOutputClipName);
    m_Src = fetchClip(kOfxImageEffectSimpleSourceClipName);
    p_invert = fetchBooleanParam("invert");
    p_inOut = fetchChoiceParam("inOut");
    p_insideThreshold = fetchIntParam("insideThreshold");
    p_outsideThreshold = fetchIntParam("outsideThreshold");
    p_renderMode = fetchChoiceParam("renderMode");
    p_useBgColor = fetchBooleanParam("useBgColor");
    p_gradColor = fetchRGBParam("gradColor");
    p_bgColor = fetchRGBParam("bgColor");
    p_interpMode = fetchChoiceParam("interpMode");
    p_power = fetchDoubleParam("power");
    p_blurMode = fetchChoiceParam("blurMode");
    p_blurSize = fetchIntParam("blurSize");
    p_usePadding = fetchBooleanParam("usePadding");
}

static dg::Params gather(DGPlugin* self, double t) {
    dg::Params p;
    p.invert = self->p_invert->getValue() != 0;
    int _inOut=0; self->p_inOut->getValue(_inOut); p.in_out=(dg::InOut)_inOut;
    p.inside_threshold = self->p_insideThreshold->getValue();
    p.outside_threshold = self->p_outsideThreshold->getValue();
    int _rm=0; self->p_renderMode->getValue(_rm); p.render_mode=(dg::RenderMode)_rm;
    p.use_bg_color = self->p_useBgColor->getValue() != 0;
    double gr,gg,gb; self->p_gradColor->getValue(gr, gg, gb);
    p.grad_color[0]=(float)gr; p.grad_color[1]=(float)gg; p.grad_color[2]=(float)gb;
    double br,bg,bb; self->p_bgColor->getValue(br, bg, bb);
    p.bg_color[0]=(float)br; p.bg_color[1]=(float)bg; p.bg_color[2]=(float)bb;
    int _im=0; self->p_interpMode->getValue(_im); p.interp_mode=(dg::InterpMode)_im;
    p.power = (float)self->p_power->getValue();
    int _bm=0; self->p_blurMode->getValue(_bm); p.blur_mode=(dg::BlurMode)_bm;
    p.blur_size = self->p_blurSize->getValue();
    p.use_padding = self->p_usePadding->getValue() != 0;
    return p;
}

void DGPlugin::render(const OFX::RenderArguments& args) {
    // MSVC OpenMP worker threads left in their default spin/block state can
    // crash the host when it unloads (FreeLibrary) this DLL. PASSIVE wait
    // policy lets idle workers sleep properly; set it once before the first
    // parallel region in this process (no-op if the host already set it).
    static std::once_flag omp_init_flag;
    std::call_once(omp_init_flag, []() { _putenv_s("OMP_WAIT_POLICY", "PASSIVE"); });
    std::unique_ptr<OFX::Image> dst(m_Dst->fetchImage(args.time));
    std::unique_ptr<OFX::Image> src(m_Src->fetchImage(args.time));
    if (!dst || !src) return;

    OfxRectI srcBounds = src->getBounds();
    OfxRectI dstBounds = dst->getBounds();
    int W = srcBounds.x2 - srcBounds.x1;
    int H = srcBounds.y2 - srcBounds.y1;
    if (W <= 0 || H <= 0) return;

    dg::Params p = gather(this, args.time);
    const bool unpremul = (src->getPreMultiplication() == OFX::eImageUnPreMultiplied);
    const OFX::BitDepthEnum srcDepth = src->getPixelDepth();
    const OFX::BitDepthEnum dstDepth = dst->getPixelDepth();
    void* srcData = src->getPixelData();
    void* dstData = dst->getPixelData();
    const int srcRowBytes = src->getRowBytes();
    const int dstRowBytes = dst->getRowBytes();
    if (!srcData || !dstData) return;

    OfxRectI rw = args.renderWindow;

    // CUDA fast path: Resolve hands us device pointers + its CUstream.
    if (args.isEnabledCudaRender && srcDepth == OFX::eBitDepthFloat && dstDepth == OFX::eBitDepthFloat) {
        if (dg::render_cuda(args.pCudaStream,
                            srcData, srcRowBytes, srcBounds.x1, srcBounds.y1, W, H,
                            dstData, dstRowBytes, dstBounds.x1, dstBounds.y1,
                            dstBounds.x2 - dstBounds.x1, dstBounds.y2 - dstBounds.y1,
                            rw.x1, rw.y1, rw.x2, rw.y2, unpremul, p)) {
            return;
        }
        // Rare fallback: device pointers must never be dereferenced on CPU.
        // Copy rows device->host on the caller's stream, run the CPU core,
        // then copy back only the renderWindow segment of each row.
        thread_local std::vector<float>* fbSrcp = nullptr;
        thread_local std::vector<float>* fbDstp = nullptr;
        if (!fbSrcp) fbSrcp = new std::vector<float>();
        if (!fbDstp) fbDstp = new std::vector<float>();
        std::vector<float>& fbSrc = *fbSrcp;
        std::vector<float>& fbDst = *fbDstp;
        const size_t npix4 = (size_t)W * (size_t)H * 4;
        if (fbSrc.size() < npix4) fbSrc.resize(npix4);
        if (fbDst.size() < npix4) fbDst.resize(npix4);
        const char* srcBase = static_cast<const char*>(srcData);
        bool copy_ok = true;
        for (int yi = 0; yi < H && copy_ok; ++yi) {
            const void* devRow = srcBase + (ptrdiff_t)yi * (ptrdiff_t)srcRowBytes;
            copy_ok = dg::cuda_memcpy_dtoh_sync(fbSrc.data() + (size_t)yi * (size_t)W * 4, devRow,
                                                (size_t)W * 16, args.pCudaStream);
        }
        if (!copy_ok) return;
        if (unpremul) {
            for (int i = 0; i < W * H; ++i) {
                float a = fbSrc[(size_t)i * 4 + 3];
                fbSrc[(size_t)i * 4 + 0] *= a;
                fbSrc[(size_t)i * 4 + 1] *= a;
                fbSrc[(size_t)i * 4 + 2] *= a;
            }
        }
        dg::render(fbSrc.data(), fbDst.data(), W, H, p);
        const int yLo = std::max(dstBounds.y1, rw.y1), yHi = std::min(dstBounds.y2, rw.y2);
        const int xLo = std::max(dstBounds.x1, rw.x1), xHi = std::min(dstBounds.x2, rw.x2);
        char* dstBase = static_cast<char*>(dstData);
        for (int y = yLo; y < yHi; ++y) {
            const int sy = y - srcBounds.y1;
            if (sy < 0 || sy >= H) continue;
            const int segX1 = std::max(xLo, srcBounds.x1), segX2 = std::min(xHi, srcBounds.x1 + W);
            if (segX2 <= segX1) continue;
            char* devRow = dstBase + (ptrdiff_t)(y - dstBounds.y1) * (ptrdiff_t)dstRowBytes +
                           (ptrdiff_t)(segX1 - dstBounds.x1) * 16;
            const float* hostRow = fbDst.data() + ((size_t)sy * (size_t)W + (size_t)(segX1 - srcBounds.x1)) * 4;
            if (!dg::cuda_memcpy_htod_sync(devRow, hostRow, (size_t)(segX2 - segX1) * 16, args.pCudaStream)) return;
        }
        return;
    }

    const bool boundsEqual = srcBounds.x1 == dstBounds.x1 && srcBounds.y1 == dstBounds.y1 &&
                             srcBounds.x2 == dstBounds.x2 && srcBounds.y2 == dstBounds.y2;
    const bool rwCoversFull = rw.x1 <= dstBounds.x1 && rw.y1 <= dstBounds.y1 &&
                              rw.x2 >= dstBounds.x2 && rw.y2 >= dstBounds.y2;

    // Zero-copy float fast path: contiguous premultiplied float RGBA, full window.
    if (srcDepth == OFX::eBitDepthFloat && dstDepth == OFX::eBitDepthFloat && !unpremul &&
        srcRowBytes == W * 16 && dstRowBytes == W * 16 && boundsEqual && rwCoversFull) {
        dg::render(static_cast<const float*>(srcData), static_cast<float*>(dstData), W, H, p);
        return;
    }

    // General path with reusable per-thread staging buffers (no per-frame heap
    // alloc). Heap vectors behind trivially-destructible thread_local
    // pointers: no thread_local destructors in the plugin at unload.
    thread_local std::vector<float>* srcbufp = nullptr;
    thread_local std::vector<float>* dstbufp = nullptr;
    if (!srcbufp) srcbufp = new std::vector<float>();
    if (!dstbufp) dstbufp = new std::vector<float>();
    std::vector<float>& srcbuf = *srcbufp;
    std::vector<float>& dstbuf = *dstbufp;
    const size_t npix4 = (size_t)W * (size_t)H * 4;
    if (srcbuf.size() < npix4) srcbuf.resize(npix4);
    if (dstbuf.size() < npix4) dstbuf.resize(npix4);
    float* srcF = srcbuf.data();
    float* dstF = dstbuf.data();
    const int srcBpp = (srcDepth == OFX::eBitDepthFloat) ? 16 : (srcDepth == OFX::eBitDepthUShort ? 8 : 4);
    const int dstBpp = (dstDepth == OFX::eBitDepthFloat) ? 16 : (dstDepth == OFX::eBitDepthUShort ? 8 : 4);
    const char* srcBase = static_cast<const char*>(srcData);

#pragma omp parallel for schedule(static)
    for (int yi = 0; yi < H; ++yi) {
        const char* rowPtr = srcBase + (ptrdiff_t)yi * (ptrdiff_t)srcRowBytes;
        float* srow = srcF + (size_t)yi * (size_t)W * 4;
        for (int xi = 0; xi < W; ++xi) {
            const char* px = rowPtr + (ptrdiff_t)xi * srcBpp;
            float* dp = srow + (size_t)xi * 4;
            if (srcDepth == OFX::eBitDepthFloat) {
                const float* f = reinterpret_cast<const float*>(px);
                dp[0] = f[0]; dp[1] = f[1]; dp[2] = f[2]; dp[3] = f[3];
            } else if (srcDepth == OFX::eBitDepthUShort) {
                const unsigned short* s = reinterpret_cast<const unsigned short*>(px);
                dp[0] = s[0] / 32768.f; dp[1] = s[1] / 32768.f; dp[2] = s[2] / 32768.f; dp[3] = s[3] / 32768.f;
            } else {
                const unsigned char* b = reinterpret_cast<const unsigned char*>(px);
                dp[0] = b[0] / 255.f; dp[1] = b[1] / 255.f; dp[2] = b[2] / 255.f; dp[3] = b[3] / 255.f;
            }
            if (unpremul) {
                float a = dp[3];
                dp[0] *= a; dp[1] *= a; dp[2] *= a;
            }
        }
    }

    dg::render(srcF, dstF, W, H, p);

    // Pack only the renderWindow intersection (outside pixels stay untouched).
    char* dstBase = static_cast<char*>(dstData);
    const int yLo = std::max(dstBounds.y1, rw.y1), yHi = std::min(dstBounds.y2, rw.y2);
    const int xLo = std::max(dstBounds.x1, rw.x1), xHi = std::min(dstBounds.x2, rw.x2);
    if (yHi <= yLo || xHi <= xLo) return;
#pragma omp parallel for schedule(dynamic, 16)
    for (int y = yLo; y < yHi; ++y) {
        const int sy = y - srcBounds.y1;
        if (sy < 0 || sy >= H) continue;
        char* rowPtr = dstBase + (ptrdiff_t)(y - dstBounds.y1) * (ptrdiff_t)dstRowBytes;
        const float* srow = dstF + (size_t)sy * (size_t)W * 4;
        for (int x = xLo; x < xHi; ++x) {
            const int sx = x - srcBounds.x1;
            if (sx < 0 || sx >= W) continue;
            char* px = rowPtr + (ptrdiff_t)(x - dstBounds.x1) * dstBpp;
            const float* sp = srow + (size_t)sx * 4;
            float v[4];
            for (int c = 0; c < 4; ++c) v[c] = std::min(std::max(sp[c], 0.f), 1.f);
            if (dstDepth == OFX::eBitDepthFloat) {
                float* f = reinterpret_cast<float*>(px);
                f[0] = v[0]; f[1] = v[1]; f[2] = v[2]; f[3] = v[3];
            } else if (dstDepth == OFX::eBitDepthUShort) {
                unsigned short* s = reinterpret_cast<unsigned short*>(px);
                for (int c = 0; c < 4; ++c) s[c] = (unsigned short)std::lround(v[c] * 32768.f);
            } else {
                unsigned char* b = reinterpret_cast<unsigned char*>(px);
                for (int c = 0; c < 4; ++c) b[c] = (unsigned char)(int)(v[c] * 255.f + 0.5f);
            }
        }
    }
}


class DGFactory : public OFX::PluginFactoryHelper<DGFactory> {
public:
    DGFactory() : OFX::PluginFactoryHelper<DGFactory>(kPluginIdentifier, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override;
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) override;
    OFX::ImageEffect* createInstance(OfxImageEffectHandle h, OFX::ContextEnum) override { return new DGPlugin(h); }
};

void DGFactory::describe(OFX::ImageEffectDescriptor& desc) {
    desc.setLabel(kPluginName);
    desc.setPluginGrouping(kPluginGrouping);
    desc.setPluginDescription(kPluginDescription);
    desc.addSupportedContext(OFX::eContextFilter);
    desc.addSupportedContext(OFX::eContextGeneral);
    desc.addSupportedBitDepth(OFX::eBitDepthFloat);
    desc.addSupportedBitDepth(OFX::eBitDepthUShort);
    desc.addSupportedBitDepth(OFX::eBitDepthUByte);
    desc.setSupportsTiles(false);
    desc.setSupportsMultiResolution(true);
    if (dg::cuda_is_available()) {
        desc.setSupportsCudaRender(true);
        desc.setSupportsCudaStream(true);
    }
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
    desc.setTemporalClipAccess(false);
}

void DGFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) {
    // clips
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->setTemporalClipAccess(false);
    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);

    // params
    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");
    OFX::BooleanParamDescriptor* invert = desc.defineBooleanParam("invert");
    invert->setLabel("Invert"); invert->setDefault(false); page->addChild(*invert);
    OFX::ChoiceParamDescriptor* inOut = desc.defineChoiceParam("inOut");
    inOut->setLabel("Side Mode"); inOut->appendOption("Inside"); inOut->appendOption("Outside"); inOut->appendOption("Both"); inOut->setDefault(0); page->addChild(*inOut);
    OFX::IntParamDescriptor* it = desc.defineIntParam("insideThreshold");
    it->setLabel("Inside Max Distance (px)"); it->setDefault(128); it->setRange(0,1000); page->addChild(*it);
    OFX::IntParamDescriptor* ot = desc.defineIntParam("outsideThreshold");
    ot->setLabel("Outside Max Distance (px)"); ot->setDefault(128); ot->setRange(0,1000); page->addChild(*ot);
    OFX::ChoiceParamDescriptor* rm = desc.defineChoiceParam("renderMode");
    rm->setLabel("Output Fill Mode"); rm->appendOption("Color Fill"); rm->appendOption("Source Layer"); rm->setDefault(0); page->addChild(*rm);
    OFX::BooleanParamDescriptor* ub = desc.defineBooleanParam("useBgColor");
    ub->setLabel("Use End Color"); ub->setDefault(false); page->addChild(*ub);
    OFX::RGBParamDescriptor* gc = desc.defineRGBParam("gradColor");
    gc->setLabel("Edge Color"); gc->setDefault(1,0,0); page->addChild(*gc);
    OFX::RGBParamDescriptor* bc = desc.defineRGBParam("bgColor");
    bc->setLabel("End Color"); bc->setDefault(0,0,0); page->addChild(*bc);
    OFX::ChoiceParamDescriptor* im = desc.defineChoiceParam("interpMode");
    im->setLabel("Interpolation Mode"); im->appendOption("Constant"); im->appendOption("Linear"); im->appendOption("Sphere"); im->appendOption("Power"); im->setDefault(1); page->addChild(*im);
    OFX::DoubleParamDescriptor* pw = desc.defineDoubleParam("power");
    pw->setLabel("Power"); pw->setDefault(1.0); pw->setRange(0.01,5.0); page->addChild(*pw);
    OFX::ChoiceParamDescriptor* bm = desc.defineChoiceParam("blurMode");
    bm->setLabel("Blur Mode"); bm->appendOption("None"); bm->appendOption("Box Blur"); bm->appendOption("Gaussian Blur"); bm->setDefault(0); page->addChild(*bm);
    OFX::IntParamDescriptor* bs = desc.defineIntParam("blurSize");
    bs->setLabel("Blur Radius (px)"); bs->setDefault(0); bs->setRange(0,4096); page->addChild(*bs);
    OFX::BooleanParamDescriptor* up = desc.defineBooleanParam("usePadding");
    up->setLabel("Pad Frame Edges"); up->setDefault(false); page->addChild(*up);
}

void OFX::Plugin::getPluginIDs(OFX::PluginFactoryArray& ids) {
    static DGFactory f;
    ids.push_back(&f);
}
