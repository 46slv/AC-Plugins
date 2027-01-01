#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ac_smoother_core.h"
#include "ac_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define kPluginName "AC Smoother"
#define kPluginGrouping "AC"
#define kPluginDescription "AC Smoother: mask-guided cel boundary smoother (Staircase AA + Boundary Soften) for DaVinci Resolve."
#define kPluginIdentifier "com.46slv.ac.smoother"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 0

extern "C" int __stdcall SetEnvironmentVariableA(const char*, const char*);
extern "C" int __stdcall DllMain(void*, unsigned long reason, void*) {
    if (reason == 1) SetEnvironmentVariableA("OMP_WAIT_POLICY", "PASSIVE");
    return 1;
}

namespace {

int depth_bpp(OFX::BitDepthEnum d) {
    return (d == OFX::eBitDepthFloat) ? 4 : (d == OFX::eBitDepthUShort ? 2 : 1);
}
float read_comp(const char* px, OFX::BitDepthEnum d, int c) {
    if (d == OFX::eBitDepthFloat) return reinterpret_cast<const float*>(px)[c];
    if (d == OFX::eBitDepthUShort) return static_cast<float>(reinterpret_cast<const unsigned short*>(px)[c]) / 65535.0f;
    return static_cast<float>(reinterpret_cast<const unsigned char*>(px)[c]) / 255.0f;
}
void write_comp(char* px, OFX::BitDepthEnum d, int c, float v) {
    v = std::min(1.0f, std::max(0.0f, std::isfinite(v) ? v : 0.0f));
    if (d == OFX::eBitDepthFloat) reinterpret_cast<float*>(px)[c] = v;
    else if (d == OFX::eBitDepthUShort) reinterpret_cast<unsigned short*>(px)[c] = static_cast<unsigned short>(std::lround(v * 65535.0f));
    else reinterpret_cast<unsigned char*>(px)[c] = static_cast<unsigned char>(std::lround(v * 255.0f));
}

// srcBounds-aligned float mask buffer (1 or 4 comps). OOB mask coords -> 0.
bool build_aligned_mask(OFX::Image* img, const OfxRectI& srcBounds, int W, int H,
                        float* out, int& comps_out) {
    if (!img || !img->getPixelData()) return false;
    const OfxRectI mb = img->getBounds();
    const int mcomps = (img->getPixelComponents() == OFX::ePixelComponentAlpha) ? 1 : 4;
    comps_out = mcomps;
    const OFX::BitDepthEnum md = img->getPixelDepth();
    const int mRowBytes = img->getRowBytes();
    const int mbpp = depth_bpp(md) * mcomps;
    const bool mUnpremul = (img->getPreMultiplication() == OFX::eImageUnPreMultiplied);
    const char* base = static_cast<const char*>(img->getPixelData());
    std::fill(out, out + static_cast<size_t>(W) * static_cast<size_t>(H) * static_cast<size_t>(mcomps), 0.0f);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        const int gy = srcBounds.y1 + y;
        float* row = out + static_cast<size_t>(y) * static_cast<size_t>(W) * static_cast<size_t>(mcomps);
        if (gy < mb.y1 || gy >= mb.y2) continue;
        const char* mrow = base + static_cast<ptrdiff_t>(gy - mb.y1) * static_cast<ptrdiff_t>(mRowBytes);
        for (int x = 0; x < W; ++x) {
            const int gx = srcBounds.x1 + x;
            if (gx < mb.x1 || gx >= mb.x2) continue;
            const char* px = mrow + static_cast<ptrdiff_t>(gx - mb.x1) * static_cast<ptrdiff_t>(mbpp);
            float* dp = row + static_cast<size_t>(x) * static_cast<size_t>(mcomps);
            if (mcomps == 1) {
                dp[0] = read_comp(px, md, 0);
            } else {
                for (int c = 0; c < 4; ++c) dp[c] = read_comp(px, md, c);
                if (mUnpremul) { dp[0] *= dp[3]; dp[1] *= dp[3]; dp[2] *= dp[3]; }
            }
        }
    }
    return true;
}

bool mask_direct_usable(OFX::Image* img, const OfxRectI& srcBounds, int W, int& comps_out) {
    if (!img || !img->getPixelData()) return false;
    if (img->getPixelDepth() != OFX::eBitDepthFloat) return false;
    if (img->getPreMultiplication() == OFX::eImageUnPreMultiplied) return false;
    const OfxRectI mb = img->getBounds();
    if (mb.x1 != srcBounds.x1 || mb.y1 != srcBounds.y1 || mb.x2 != srcBounds.x2 || mb.y2 != srcBounds.y2) return false;
    const int mcomps = (img->getPixelComponents() == OFX::ePixelComponentAlpha) ? 1 : 4;
    comps_out = mcomps;
    return img->getRowBytes() == W * 4 * mcomps;
}

} // namespace

class ACSmootherPlugin : public OFX::ImageEffect {
public:
    explicit ACSmootherPlugin(OfxImageEffectHandle h);
    void render(const OFX::RenderArguments& args) override;
    bool isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&) override { return false; }
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments&, OFX::RegionOfInterestSetter&) override {}
private:
    OFX::Clip* m_Dst = nullptr;
    OFX::Clip* m_Src = nullptr;
    OFX::Clip* m_Mask = nullptr;
    OFX::ChoiceParam* p_mode = nullptr;
    OFX::DoubleParam* p_strength = nullptr;
    OFX::DoubleParam* p_edgeThreshold = nullptr;
    OFX::IntParam* p_searchRange = nullptr;
    OFX::DoubleParam* p_softenRadius = nullptr;
    OFX::IntParam* p_iterations = nullptr;
    OFX::DoubleParam* p_cornerPreserve = nullptr;
    OFX::BooleanParam* p_alphaAware = nullptr;
    OFX::ChoiceParam* p_maskChannel = nullptr;
    OFX::BooleanParam* p_invertMask = nullptr;
    OFX::DoubleParam* p_maskFloor = nullptr;
    OFX::BooleanParam* p_protectDarkLines = nullptr;
    OFX::DoubleParam* p_lineThreshold = nullptr;
};

ACSmootherPlugin::ACSmootherPlugin(OfxImageEffectHandle h) : ImageEffect(h) {
    m_Dst = fetchClip(kOfxImageEffectOutputClipName);
    m_Src = fetchClip(kOfxImageEffectSimpleSourceClipName);
    if (getContext() == OFX::eContextGeneral) m_Mask = fetchClip("Mask");
    p_mode = fetchChoiceParam("mode");
    p_strength = fetchDoubleParam("strength");
    p_edgeThreshold = fetchDoubleParam("edgeThreshold");
    p_searchRange = fetchIntParam("searchRange");
    p_softenRadius = fetchDoubleParam("softenRadius");
    p_iterations = fetchIntParam("iterations");
    p_cornerPreserve = fetchDoubleParam("cornerPreserve");
    p_alphaAware = fetchBooleanParam("alphaAware");
    p_maskChannel = fetchChoiceParam("maskChannel");
    p_invertMask = fetchBooleanParam("invertMask");
    p_maskFloor = fetchDoubleParam("maskFloor");
    p_protectDarkLines = fetchBooleanParam("protectDarkLines");
    p_lineThreshold = fetchDoubleParam("lineThreshold");
}

void ACSmootherPlugin::render(const OFX::RenderArguments& args) {
    static std::once_flag omp_init_flag;
    std::call_once(omp_init_flag, []() { _putenv_s("OMP_WAIT_POLICY", "PASSIVE"); });

    ac::SmootherParams p;
    {
        int v = 0;
        if (p_mode) { p_mode->getValueAtTime(args.time, v); p.mode = static_cast<ac::SmootherMode>(v); }
        if (p_maskChannel) { p_maskChannel->getValueAtTime(args.time, v); p.mask_channel = static_cast<ac::MaskChannel>(v); }
    }
    if (p_strength) p.strength = static_cast<float>(p_strength->getValueAtTime(args.time));
    if (p_edgeThreshold) p.edge_threshold = static_cast<float>(p_edgeThreshold->getValueAtTime(args.time));
    if (p_searchRange) p.search_range = p_searchRange->getValueAtTime(args.time);
    if (p_softenRadius) p.soften_radius = static_cast<float>(p_softenRadius->getValueAtTime(args.time));
    if (p_iterations) p.iterations = p_iterations->getValueAtTime(args.time);
    if (p_cornerPreserve) p.corner_preserve = static_cast<float>(p_cornerPreserve->getValueAtTime(args.time));
    if (p_alphaAware) p.alpha_aware = (p_alphaAware->getValueAtTime(args.time) != 0);
    if (p_invertMask) p.invert_mask = (p_invertMask->getValueAtTime(args.time) != 0);
    if (p_maskFloor) p.mask_floor = static_cast<float>(p_maskFloor->getValueAtTime(args.time));
    if (p_protectDarkLines) p.protect_dark_lines = (p_protectDarkLines->getValueAtTime(args.time) != 0);
    if (p_lineThreshold) p.line_threshold = static_cast<float>(p_lineThreshold->getValueAtTime(args.time));

    std::unique_ptr<OFX::Image> dst(m_Dst ? m_Dst->fetchImage(args.time) : nullptr);
    std::unique_ptr<OFX::Image> src(m_Src ? m_Src->fetchImage(args.time) : nullptr);
    if (!dst || !src) return;
    std::unique_ptr<OFX::Image> maskImg;
    // Fetch unconditionally when the clip exists: Clip::isConnected() caches the
    // connected flag from instance-creation time in some hosts, while fetchImage
    // on a disconnected optional clip returns nullptr (kOfxStatFailed).
    if (getContext() == OFX::eContextGeneral && m_Mask) {
        maskImg.reset(m_Mask->fetchImage(args.time));
        if (maskImg && !maskImg->getPixelData()) maskImg.reset();
    }

    const OfxRectI srcBounds = src->getBounds();
    const OfxRectI dstBounds = dst->getBounds();
    const int W = srcBounds.x2 - srcBounds.x1;
    const int H = srcBounds.y2 - srcBounds.y1;
    if (W <= 0 || H <= 0) return;

    const bool srcUnpremul = (src->getPreMultiplication() == OFX::eImageUnPreMultiplied);
    const bool dstUnpremul = (dst->getPreMultiplication() == OFX::eImageUnPreMultiplied);
    const bool matteDirect = false; (void)matteDirect;
    const OFX::BitDepthEnum srcDepth = src->getPixelDepth();
    const OFX::BitDepthEnum dstDepth = dst->getPixelDepth();
    void* srcData = src->getPixelData();
    void* dstData = dst->getPixelData();
    const int srcRowBytes = src->getRowBytes();
    const int dstRowBytes = dst->getRowBytes();
    if (!srcData || !dstData) return;
    const OfxRectI rw = args.renderWindow;
    const int yLo = std::max(dstBounds.y1, rw.y1), yHi = std::min(dstBounds.y2, rw.y2);
    const int xLo = std::max(dstBounds.x1, rw.x1), xHi = std::min(dstBounds.x2, rw.x2);
    if (yHi <= yLo || xHi <= xLo) return;

    // CUDA fast path (Slice 1: cuda_is_available()==false, kept for Slice 2 parity wiring).
    if (args.isEnabledCudaRender && srcDepth == OFX::eBitDepthFloat && dstDepth == OFX::eBitDepthFloat) {
        ac::CudaMaskDesc cm;
        if (maskImg && maskImg->getPixelData() && maskImg->getPixelDepth() == OFX::eBitDepthFloat) {
            const OfxRectI mb = maskImg->getBounds();
            cm.dev_ptr = maskImg->getPixelData();
            cm.row_bytes = maskImg->getRowBytes();
            cm.x1 = mb.x1; cm.y1 = mb.y1; cm.w = mb.x2 - mb.x1; cm.h = mb.y2 - mb.y1;
            cm.comps = (maskImg->getPixelComponents() == OFX::ePixelComponentAlpha) ? 1 : 4;
            cm.unpremul = (maskImg->getPreMultiplication() == OFX::eImageUnPreMultiplied);
        }
        if (ac::render_smoother_cuda(args.pCudaStream,
                                     srcData, srcRowBytes, srcBounds.x1, srcBounds.y1, W, H,
                                     dstData, dstRowBytes, dstBounds.x1, dstBounds.y1,
                                     dstBounds.x2 - dstBounds.x1, dstBounds.y2 - dstBounds.y1,
                                     rw.x1, rw.y1, rw.x2, rw.y2, srcUnpremul, cm, p)) {
            return;
        }
        // CPU fallback: copy device rows to host, render, copy rw segment back.
        thread_local std::vector<float>* fbSrcp = nullptr;
        thread_local std::vector<float>* fbDstp = nullptr;
        thread_local std::vector<float>* fbMaskp = nullptr;
        if (!fbSrcp) fbSrcp = new std::vector<float>();
        if (!fbDstp) fbDstp = new std::vector<float>();
        if (!fbMaskp) fbMaskp = new std::vector<float>();
        std::vector<float>& fbSrc = *fbSrcp;
        std::vector<float>& fbDst = *fbDstp;
        std::vector<float>& fbMask = *fbMaskp;
        const size_t npix4 = static_cast<size_t>(W) * static_cast<size_t>(H) * 4u;
        if (fbSrc.size() < npix4) fbSrc.resize(npix4);
        if (fbDst.size() < npix4) fbDst.resize(npix4);
        const char* srcBase = static_cast<const char*>(srcData);
        bool copy_ok = true;
        for (int yi = 0; yi < H && copy_ok; ++yi) {
            copy_ok = ac::cuda_memcpy_dtoh_sync(fbSrc.data() + static_cast<size_t>(yi) * static_cast<size_t>(W) * 4u,
                                                srcBase + static_cast<ptrdiff_t>(yi) * static_cast<ptrdiff_t>(srcRowBytes),
                                                static_cast<size_t>(W) * 16u, args.pCudaStream);
        }
        if (!copy_ok) return;
        if (srcUnpremul) {
            for (int i = 0; i < W * H; ++i) {
                float* px = fbSrc.data() + static_cast<size_t>(i) * 4u;
                const float a = px[3];
                px[0] *= a; px[1] *= a; px[2] *= a;
            }
        }
        ac::MaskView mv;
        if (cm.dev_ptr && (cm.comps == 1 || cm.comps == 4)) {
            const int mcomps = cm.comps;
            const size_t need = static_cast<size_t>(W) * static_cast<size_t>(H) * static_cast<size_t>(mcomps);
            if (fbMask.size() < need) fbMask.resize(need);
            std::fill(fbMask.begin(), fbMask.begin() + static_cast<ptrdiff_t>(need), 0.0f);
            const char* mbase = static_cast<const char*>(cm.dev_ptr);
            for (int yi = 0; yi < H && copy_ok; ++yi) {
                const int gy = srcBounds.y1 + yi;
                const int my = gy - cm.y1;
                if (my < 0 || my >= cm.h) continue;
                thread_local std::vector<float>* mrowp = nullptr;
                if (!mrowp) mrowp = new std::vector<float>();
                std::vector<float>& mrow = *mrowp;
                const size_t rowFloats = static_cast<size_t>(cm.w) * static_cast<size_t>(mcomps);
                if (mrow.size() < rowFloats) mrow.resize(rowFloats);
                copy_ok = ac::cuda_memcpy_dtoh_sync(mrow.data(), mbase + static_cast<ptrdiff_t>(my) * static_cast<ptrdiff_t>(cm.row_bytes),
                                                    rowFloats * sizeof(float), args.pCudaStream);
                if (!copy_ok) break;
                for (int xi = 0; xi < W; ++xi) {
                    const int gx = srcBounds.x1 + xi;
                    const int mx = gx - cm.x1;
                    if (mx < 0 || mx >= cm.w) continue;
                    for (int c = 0; c < mcomps; ++c)
                        fbMask[(static_cast<size_t>(yi) * static_cast<size_t>(W) + static_cast<size_t>(xi)) * static_cast<size_t>(mcomps) + static_cast<size_t>(c)] =
                            mrow[static_cast<size_t>(mx) * static_cast<size_t>(mcomps) + static_cast<size_t>(c)];
                }
            }
            if (!copy_ok) return;
            if (cm.unpremul && mcomps == 4) {
                for (int i = 0; i < W * H; ++i) {
                    float* px = fbMask.data() + static_cast<size_t>(i) * 4u;
                    px[0] *= px[3]; px[1] *= px[3]; px[2] *= px[3];
                }
            }
            mv = ac::MaskView{fbMask.data(), mcomps};
        }
        ac::render_smoother(fbSrc.data(), fbDst.data(), W, H, mv, p);
        char* dstBase = static_cast<char*>(dstData);
        for (int y = yLo; y < yHi; ++y) {
            const int sy = y - srcBounds.y1;
            if (sy < 0 || sy >= H) continue;
            const int segX1 = std::max(xLo, srcBounds.x1), segX2 = std::min(xHi, srcBounds.x1 + W);
            if (segX2 <= segX1) continue;
            char* devRow = dstBase + static_cast<ptrdiff_t>(y - dstBounds.y1) * static_cast<ptrdiff_t>(dstRowBytes) +
                           static_cast<ptrdiff_t>(segX1 - dstBounds.x1) * 16;
            const float* hostRow = fbDst.data() + (static_cast<size_t>(sy) * static_cast<size_t>(W) +
                                                   static_cast<size_t>(segX1 - srcBounds.x1)) * 4u;
            if (!ac::cuda_memcpy_htod_sync(devRow, hostRow, static_cast<size_t>(segX2 - segX1) * 16u, args.pCudaStream)) return;
        }
        return;
    }

    const bool boundsEqual = srcBounds.x1 == dstBounds.x1 && srcBounds.y1 == dstBounds.y1 &&
                             srcBounds.x2 == dstBounds.x2 && srcBounds.y2 == dstBounds.y2;
    const bool rwCoversFull = rw.x1 <= dstBounds.x1 && rw.y1 <= dstBounds.y1 &&
                              rw.x2 >= dstBounds.x2 && rw.y2 >= dstBounds.y2;
    int directMaskComps = 0;
    const bool maskDirect = maskImg ? mask_direct_usable(maskImg.get(), srcBounds, W, directMaskComps) : true;
    const bool hasMask = static_cast<bool>(maskImg);

    // Zero-copy float fast path.
    if (srcDepth == OFX::eBitDepthFloat && dstDepth == OFX::eBitDepthFloat && !srcUnpremul &&
        (!dstUnpremul || matteDirect) &&
        srcRowBytes == W * 16 && dstRowBytes == W * 16 && boundsEqual && rwCoversFull &&
        (!hasMask || maskDirect)) {
        ac::MaskView mv;
        if (hasMask) mv = ac::MaskView{static_cast<const float*>(maskImg->getPixelData()), directMaskComps};
        ac::render_smoother(static_cast<const float*>(srcData), static_cast<float*>(dstData), W, H, mv, p);
        return;
    }

    // General path with reusable thread_local staging (heap pointers, no TLS destructors).
    thread_local std::vector<float>* srcbufp = nullptr;
    thread_local std::vector<float>* dstbufp = nullptr;
    thread_local std::vector<float>* maskbufp = nullptr;
    if (!srcbufp) srcbufp = new std::vector<float>();
    if (!dstbufp) dstbufp = new std::vector<float>();
    if (!maskbufp) maskbufp = new std::vector<float>();
    std::vector<float>& srcbuf = *srcbufp;
    std::vector<float>& dstbuf = *dstbufp;
    std::vector<float>& maskbuf = *maskbufp;
    const size_t npix4 = static_cast<size_t>(W) * static_cast<size_t>(H) * 4u;
    if (srcbuf.size() < npix4) srcbuf.resize(npix4);
    if (dstbuf.size() < npix4) dstbuf.resize(npix4);
    float* srcF = srcbuf.data();
    float* dstF = dstbuf.data();
    const int srcBpp = depth_bpp(srcDepth) * 4;
    const int dstBpp = depth_bpp(dstDepth) * 4;
    const char* srcBase = static_cast<const char*>(srcData);

#pragma omp parallel for schedule(static)
    for (int yi = 0; yi < H; ++yi) {
        const char* rowPtr = srcBase + static_cast<ptrdiff_t>(yi) * static_cast<ptrdiff_t>(srcRowBytes);
        float* srow = srcF + static_cast<size_t>(yi) * static_cast<size_t>(W) * 4u;
        for (int xi = 0; xi < W; ++xi) {
            const char* px = rowPtr + static_cast<ptrdiff_t>(xi) * static_cast<ptrdiff_t>(srcBpp);
            float* dp = srow + static_cast<size_t>(xi) * 4u;
            for (int c = 0; c < 4; ++c) dp[c] = read_comp(px, srcDepth, c);
            if (srcUnpremul) { dp[0] *= dp[3]; dp[1] *= dp[3]; dp[2] *= dp[3]; }
        }
    }

    ac::MaskView mv;
    if (hasMask) {
        if (maskDirect) {
            mv = ac::MaskView{static_cast<const float*>(maskImg->getPixelData()), directMaskComps};
        } else {
            int mcomps = 4;
            const size_t need = static_cast<size_t>(W) * static_cast<size_t>(H) * 4u;
            if (maskbuf.size() < need) maskbuf.resize(need);
            if (build_aligned_mask(maskImg.get(), srcBounds, W, H, maskbuf.data(), mcomps)) {
                mv = ac::MaskView{maskbuf.data(), mcomps};
            }
        }
    }

    ac::render_smoother(srcF, dstF, W, H, mv, p);

    char* dstBase = static_cast<char*>(dstData);
    const bool unpremulOut = dstUnpremul && !matteDirect;
#pragma omp parallel for schedule(dynamic, 16)
    for (int y = yLo; y < yHi; ++y) {
        const int sy = y - srcBounds.y1;
        if (sy < 0 || sy >= H) continue;
        char* rowPtr = dstBase + static_cast<ptrdiff_t>(y - dstBounds.y1) * static_cast<ptrdiff_t>(dstRowBytes);
        const float* srow = dstF + static_cast<size_t>(sy) * static_cast<size_t>(W) * 4u;
        for (int x = xLo; x < xHi; ++x) {
            const int sx = x - srcBounds.x1;
            if (sx < 0 || sx >= W) continue;
            char* px = rowPtr + static_cast<ptrdiff_t>(x - dstBounds.x1) * static_cast<ptrdiff_t>(dstBpp);
            const float* sp = srow + static_cast<size_t>(sx) * 4u;
            float v[4] = {sp[0], sp[1], sp[2], sp[3]};
            if (unpremulOut && v[3] > 1e-12f) { v[0] /= v[3]; v[1] /= v[3]; v[2] /= v[3]; }
            else if (unpremulOut) { v[0] = v[1] = v[2] = 0.0f; }
            for (int c = 0; c < 4; ++c) write_comp(px, dstDepth, c, v[c]);
        }
    }
}

class ACSmootherFactory : public OFX::PluginFactoryHelper<ACSmootherFactory> {
public:
    ACSmootherFactory() : OFX::PluginFactoryHelper<ACSmootherFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor) {}
    void describe(OFX::ImageEffectDescriptor& desc) override;
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) override;
    OFX::ImageEffect* createInstance(OfxImageEffectHandle h, OFX::ContextEnum) override { return new ACSmootherPlugin(h); }
};

void ACSmootherFactory::describe(OFX::ImageEffectDescriptor& desc) {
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
    if (ac::cuda_is_available()) {
        desc.setSupportsCudaRender(true);
        desc.setSupportsCudaStream(true);
    }
    desc.setRenderThreadSafety(OFX::eRenderFullySafe);
    desc.setTemporalClipAccess(false);
}

void ACSmootherFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) {
    OFX::ClipDescriptor* src = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
    src->addSupportedComponent(OFX::ePixelComponentRGBA);
    src->setTemporalClipAccess(false);
    src->setSupportsTiles(false);

    OFX::ClipDescriptor* dst = desc.defineClip(kOfxImageEffectOutputClipName);
    dst->addSupportedComponent(OFX::ePixelComponentRGBA);
    dst->setSupportsTiles(false);

    if (ctx == OFX::eContextGeneral) {
        OFX::ClipDescriptor* mask = desc.defineClip("Mask");
        mask->addSupportedComponent(OFX::ePixelComponentRGBA);
        mask->addSupportedComponent(OFX::ePixelComponentAlpha);
        mask->setOptional(true);
        mask->setIsMask(true);
        mask->setTemporalClipAccess(false);
        mask->setSupportsTiles(false);
    }

    OFX::PageParamDescriptor* page = desc.definePageParam("Controls");

    OFX::GroupParamDescriptor* gSmooth = desc.defineGroupParam("grpSmoothing");
    gSmooth->setLabels("Smoothing", "Smoothing", "Smoothing"); gSmooth->setOpen(true);
    OFX::GroupParamDescriptor* gBound = desc.defineGroupParam("grpBoundarySoften");
    gBound->setLabels("Boundary Soften", "Boundary Soften", "Boundary Soften");
    OFX::GroupParamDescriptor* gSearch = desc.defineGroupParam("grpSearch");
    gSearch->setLabels("Search & Iterations", "Search & Iterations", "Search & Iterations");
    OFX::GroupParamDescriptor* gMask = desc.defineGroupParam("grpMask");
    gMask->setLabels("Mask", "Mask", "Mask");

    OFX::ChoiceParamDescriptor* mode = desc.defineChoiceParam("mode");
    mode->setLabel("Mode");
    mode->appendOption("Staircase AA (OLM)");
    mode->appendOption("Boundary Soften");
    mode->setDefault(0);
    mode->setParent(*gSmooth); page->addChild(*mode);

    OFX::DoubleParamDescriptor* strength = desc.defineDoubleParam("strength");
    strength->setLabel("Strength"); strength->setDefault(1.0); strength->setRange(0.0, 1.0);
    strength->setParent(*gSmooth); page->addChild(*strength);

    OFX::DoubleParamDescriptor* et = desc.defineDoubleParam("edgeThreshold");
    et->setLabel("Edge Threshold"); et->setDefault(0.05); et->setRange(0.005, 0.5); et->setDisplayRange(0.005, 0.3);
    et->setParent(*gSmooth); page->addChild(*et);

    OFX::DoubleParamDescriptor* cp = desc.defineDoubleParam("cornerPreserve");
    cp->setLabel("Corner Preserve"); cp->setDefault(0.75); cp->setRange(0.0, 1.0);
    cp->setParent(*gSmooth); page->addChild(*cp);

    OFX::BooleanParamDescriptor* aa = desc.defineBooleanParam("alphaAware");
    aa->setLabel("Alpha Aware"); aa->setDefault(true);
    aa->setParent(*gSmooth); page->addChild(*aa);

    OFX::DoubleParamDescriptor* sr = desc.defineDoubleParam("softenRadius");
    sr->setLabel("Soften Radius"); sr->setDefault(2.0); sr->setRange(0.5, 16.0);
    sr->setParent(*gBound); page->addChild(*sr);

    OFX::IntParamDescriptor* srange = desc.defineIntParam("searchRange");
    srange->setLabel("Search Range"); srange->setDefault(16); srange->setRange(2, 64);
    srange->setParent(*gSearch); page->addChild(*srange);

    OFX::IntParamDescriptor* iters = desc.defineIntParam("iterations");
    iters->setLabel("Iterations"); iters->setDefault(1); iters->setRange(1, 4);
    iters->setParent(*gSearch); page->addChild(*iters);

    OFX::ChoiceParamDescriptor* mc = desc.defineChoiceParam("maskChannel");
    mc->setLabel("Mask Channel");
    mc->appendOption("Alpha"); mc->appendOption("Luminance"); mc->appendOption("Red");
    mc->setDefault(0);
    mc->setParent(*gMask); page->addChild(*mc);

    OFX::BooleanParamDescriptor* im = desc.defineBooleanParam("invertMask");
    im->setLabel("Invert Mask"); im->setDefault(false);
    im->setParent(*gMask); page->addChild(*im);

    OFX::DoubleParamDescriptor* mf = desc.defineDoubleParam("maskFloor");
    mf->setLabel("Mask Floor"); mf->setDefault(0.05); mf->setRange(0.0, 0.99); mf->setDisplayRange(0.0, 0.5);
    mf->setParent(*gMask); page->addChild(*mf);

    OFX::BooleanParamDescriptor* pdl = desc.defineBooleanParam("protectDarkLines");
    pdl->setLabel("Protect Dark Lines"); pdl->setDefault(false);
    pdl->setParent(*gMask); page->addChild(*pdl);

    OFX::DoubleParamDescriptor* lt = desc.defineDoubleParam("lineThreshold");
    lt->setLabel("Line Threshold"); lt->setDefault(0.12); lt->setRange(0.0, 0.5); lt->setDisplayRange(0.0, 0.4);
    lt->setParent(*gMask); page->addChild(*lt);
}

namespace OFX { namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
    static ACSmootherFactory f;
    ids.push_back(&f);
}
}} // namespace OFX::Plugin
