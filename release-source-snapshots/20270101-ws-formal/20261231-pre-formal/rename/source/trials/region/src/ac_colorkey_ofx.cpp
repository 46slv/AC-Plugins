#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsProcessing.h"
#include "ac_colorkey_core.h"
#include "ac_cuda.h"
#include "ac_cuda_stage.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define kPluginName "AC Color Key Region (Preview)"
#define kPluginGrouping "AC - Matte & Channels"
#define kPluginDescription "AC ColorKey: cel-accurate multi-color keyer (1-8 colors, Fill/Seam/Edge, matte refine) for DaVinci Resolve."
#define kPluginIdentifier "com.46slv.ac.colorkey.regiontrial"
#define kPluginVersionMajor 1
#define kPluginVersionMinor 4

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

class ACColorKeyPlugin : public OFX::ImageEffect {
public:
    explicit ACColorKeyPlugin(OfxImageEffectHandle h);
    void render(const OFX::RenderArguments& args) override;
    bool isIdentity(const OFX::IsIdentityArguments&, OFX::Clip*&, double&) override { return false; }
    void getRegionsOfInterest(const OFX::RegionsOfInterestArguments&, OFX::RegionOfInterestSetter&) override {}
private:
    OFX::Clip* m_Dst = nullptr;
    OFX::Clip* m_Src = nullptr;
    OFX::Clip* m_Mask = nullptr;
    OFX::BooleanParam* p_enable[ac::kMaxKeyColors] = {};
    OFX::RGBParam* p_color[ac::kMaxKeyColors] = {};
    OFX::ChoiceParam* p_matchMode = nullptr;
    OFX::DoubleParam* p_tolerance = nullptr;
    OFX::DoubleParam* p_softness = nullptr;
    OFX::ChoiceParam* p_selectionMode = nullptr;
    OFX::BooleanParam* p_ignoreTransparent = nullptr;
    OFX::BooleanParam* p_includeAlphaInInvert = nullptr;
    OFX::IntParam* p_expand = nullptr;
    OFX::IntParam* p_isolationMaxArea = nullptr;
    OFX::DoubleParam* p_isolationCoreTolerance = nullptr;
    OFX::BooleanParam* p_preserveExactSmall = nullptr;
    OFX::DoubleParam* p_edgeSoften = nullptr;
    OFX::BooleanParam* p_invertMatte = nullptr;
    OFX::ChoiceParam* p_outputMode = nullptr;
    OFX::ChoiceParam* p_maskChannel = nullptr;
    OFX::BooleanParam* p_invertInputMask = nullptr;
};

ACColorKeyPlugin::ACColorKeyPlugin(OfxImageEffectHandle h) : ImageEffect(h) {
    m_Dst = fetchClip(kOfxImageEffectOutputClipName);
    m_Src = fetchClip(kOfxImageEffectSimpleSourceClipName);
    if (getContext() == OFX::eContextGeneral) m_Mask = fetchClip("Mask");
    for (int k = 0; k < ac::kMaxKeyColors; ++k) {
        p_enable[k] = fetchBooleanParam("enable" + std::to_string(k + 1));
        p_color[k] = fetchRGBParam("color" + std::to_string(k + 1));
    }
    p_matchMode = fetchChoiceParam("matchMode");
    p_tolerance = fetchDoubleParam("tolerance");
    p_softness = fetchDoubleParam("softness");
    p_selectionMode = fetchChoiceParam("selectionMode");
    p_ignoreTransparent = fetchBooleanParam("ignoreTransparent");
    p_includeAlphaInInvert = fetchBooleanParam("includeAlphaInInvert");
    p_expand = fetchIntParam("expand");
    p_isolationMaxArea = fetchIntParam("isolationMaxArea");
    p_isolationCoreTolerance = fetchDoubleParam("isolationCoreTolerance");
    p_preserveExactSmall = fetchBooleanParam("preserveExactSmall");
    p_edgeSoften = fetchDoubleParam("edgeSoften");
    p_invertMatte = fetchBooleanParam("invertMatte");
    p_outputMode = fetchChoiceParam("outputMode");
    p_maskChannel = fetchChoiceParam("maskChannel");
    p_invertInputMask = fetchBooleanParam("invertInputMask");
}

void ACColorKeyPlugin::render(const OFX::RenderArguments& args) {
    static std::once_flag omp_init_flag;
    std::call_once(omp_init_flag, []() { _putenv_s("OMP_WAIT_POLICY", "PASSIVE"); });

    ac::ColorKeyParams p;
    for (int k = 0; k < ac::kMaxKeyColors; ++k) {
        p.enabled[k] = (p_enable[k] ? (p_enable[k]->getValueAtTime(args.time) != 0) : false);
        double r = 0, g = 0, b = 0;
        if (p_color[k]) p_color[k]->getValueAtTime(args.time, r, g, b);
        p.colors[k][0] = static_cast<float>(r);
        p.colors[k][1] = static_cast<float>(g);
        p.colors[k][2] = static_cast<float>(b);
    }
    {
        int v = 0;
        if (p_matchMode) { p_matchMode->getValueAtTime(args.time, v); p.match_mode = static_cast<ac::MatchMode>(v); }
        if (p_selectionMode) { p_selectionMode->getValueAtTime(args.time, v); p.selection_mode = static_cast<ac::SelectionMode>(v); }
        if (p_outputMode) { p_outputMode->getValueAtTime(args.time, v); p.output_mode = static_cast<ac::KeyOutputMode>(v); }
        if (p_maskChannel) { p_maskChannel->getValueAtTime(args.time, v); p.mask_channel = static_cast<ac::MaskChannel>(v); }
    }
    if (p_tolerance) p.tolerance = static_cast<float>(p_tolerance->getValueAtTime(args.time));
    if (p_softness) p.softness = static_cast<float>(p_softness->getValueAtTime(args.time));
    if (p_ignoreTransparent) p.ignore_transparent = (p_ignoreTransparent->getValueAtTime(args.time) != 0);
    if (p_includeAlphaInInvert) p.include_alpha_in_invert = (p_includeAlphaInInvert->getValueAtTime(args.time) != 0);
    if (p_expand) p.expand = p_expand->getValueAtTime(args.time);
    if (p_isolationMaxArea) p.isolated_max_area = p_isolationMaxArea->getValueAtTime(args.time);
    if (p_isolationCoreTolerance) p.isolated_core_tolerance = static_cast<float>(p_isolationCoreTolerance->getValueAtTime(args.time));
    if (p_preserveExactSmall) p.preserve_exact_small = p_preserveExactSmall->getValueAtTime(args.time) != 0;
    if (p_edgeSoften) p.edge_soften = static_cast<float>(p_edgeSoften->getValueAtTime(args.time));
    if (p_invertMatte) p.invert_matte = (p_invertMatte->getValueAtTime(args.time) != 0);
    if (p_invertInputMask) p.invert_input_mask = (p_invertInputMask->getValueAtTime(args.time) != 0);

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
    const bool matteDirect = (p.output_mode == ac::KEY_OUT_MATTE);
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

    // A CUDA callback carries device addresses, never CPU-accessible rows.
    // This plugin's device kernels/staging support Float RGBA only.
    if(args.isEnabledCudaRender && (srcDepth!=OFX::eBitDepthFloat||dstDepth!=OFX::eBitDepthFloat))
        OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
    if (args.isEnabledCudaRender) {
        // Do not silently ignore a connected unsupported mask in the new mode.
        if(p.isolated_max_area>0&&maskImg&&maskImg->getPixelData()&&maskImg->getPixelDepth()!=OFX::eBitDepthFloat)
            OFX::throwSuiteStatusException(kOfxStatErrUnsupported);
        ac::CudaMaskDesc cm;
        if (maskImg && maskImg->getPixelData() && maskImg->getPixelDepth() == OFX::eBitDepthFloat) {
            const OfxRectI mb = maskImg->getBounds();
            cm.dev_ptr = maskImg->getPixelData();
            cm.row_bytes = maskImg->getRowBytes();
            cm.x1 = mb.x1; cm.y1 = mb.y1; cm.w = mb.x2 - mb.x1; cm.h = mb.y2 - mb.y1;
            cm.comps = (maskImg->getPixelComponents() == OFX::ePixelComponentAlpha) ? 1 : 4;
            cm.unpremul = (maskImg->getPreMultiplication() == OFX::eImageUnPreMultiplied);
        }
        // The legacy GPU kernel does not implement component coherence. With the
        // new option active use the existing device-staging CPU route instead.
        if (p.isolated_max_area == 0 && ac::render_colorkey_cuda(args.pCudaStream,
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
        auto download = [&](void* h,const void* d,size_t bytes) {
            return ac::cuda_memcpy_dtoh_sync(h,d,bytes,args.pCudaStream);
        };
        auto upload = [&](void* d,const void* h,size_t bytes) {
            return ac::cuda_memcpy_htod_sync(d,h,bytes,args.pCudaStream);
        };
        bool copy_ok = ac::stage::download_packed(fbSrc.data(),srcBase,
                                                 srcRowBytes,size_t(W)*16u,H,download);
        if (!copy_ok) OFX::throwSuiteStatusException(kOfxStatFailed);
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
            const char* mbase = static_cast<const char*>(cm.dev_ptr);
            if(cm.w<=0||cm.h<=0||!ac::stage::valid_layout(cm.row_bytes,size_t(cm.w)*size_t(mcomps)*sizeof(float),cm.h))
                OFX::throwSuiteStatusException(kOfxStatErrValue);
            if(cm.x1==srcBounds.x1&&cm.y1==srcBounds.y1&&cm.w==W&&cm.h==H) {
                copy_ok = ac::stage::download_packed(fbMask.data(),mbase,cm.row_bytes,
                                                     size_t(W)*size_t(mcomps)*sizeof(float),H,download);
            } else {
            std::fill(fbMask.begin(), fbMask.begin() + static_cast<ptrdiff_t>(need), 0.0f);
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
            }
            if (!copy_ok) OFX::throwSuiteStatusException(kOfxStatFailed);
            if (cm.unpremul && mcomps == 4) {
                for (int i = 0; i < W * H; ++i) {
                    float* px = fbMask.data() + static_cast<size_t>(i) * 4u;
                    px[0] *= px[3]; px[1] *= px[3]; px[2] *= px[3];
                }
            }
            mv = ac::MaskView{fbMask.data(), mcomps};
        }
        ac::render_colorkey(fbSrc.data(), fbDst.data(), W, H, mv, p);
        // Core outputs premultiplied RGBA. For the new staging path honor a
        // straight destination, except Matte Only (explicit grayscale matte).
        if(p.isolated_max_area>0 && dstUnpremul && !matteDirect) {
            for(size_t i=0;i<npix4;i+=4) {
                float* px=fbDst.data()+i;
                if(px[3]>ac::kAlphaEps) {px[0]/=px[3];px[1]/=px[3];px[2]/=px[3];}
                else px[0]=px[1]=px[2]=0.f;
            }
        }
        // Source and optional Mask were completely acquired before any Output
        // write, so even if device buffers alias, the staged input is immutable.
        const int segX1=std::max(xLo,srcBounds.x1),segX2=std::min(xHi,srcBounds.x2);
        const int segY1=std::max(yLo,srcBounds.y1),segY2=std::min(yHi,srcBounds.y2);
        if(segX2<=segX1||segY2<=segY1)return;
        auto* devRow=static_cast<char*>(dstData)+std::ptrdiff_t(segY1-dstBounds.y1)*dstRowBytes+
                      std::ptrdiff_t(segX1-dstBounds.x1)*16;
        const auto* hostRow=fbDst.data()+(size_t(segY1-srcBounds.y1)*size_t(W)+size_t(segX1-srcBounds.x1))*4u;
        thread_local std::vector<unsigned char>* reversep=nullptr;
        if(!reversep)reversep=new std::vector<unsigned char>();
        if(!ac::stage::upload_rows(devRow,dstRowBytes,hostRow,std::ptrdiff_t(W)*16,
                                   size_t(segX2-segX1)*16u,segY2-segY1,*reversep,upload))
            OFX::throwSuiteStatusException(kOfxStatFailed);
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
        ac::render_colorkey(static_cast<const float*>(srcData), static_cast<float*>(dstData), W, H, mv, p);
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

    ac::render_colorkey(srcF, dstF, W, H, mv, p);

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

class ACColorKeyFactory : public OFX::PluginFactoryHelper<ACColorKeyFactory> {
public:
    ACColorKeyFactory() : OFX::PluginFactoryHelper<ACColorKeyFactory>(kPluginIdentifier, kPluginVersionMajor, kPluginVersionMinor) {}
    void describe(OFX::ImageEffectDescriptor& desc) override;
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) override;
    OFX::ImageEffect* createInstance(OfxImageEffectHandle h, OFX::ContextEnum) override { return new ACColorKeyPlugin(h); }
};

void ACColorKeyFactory::describe(OFX::ImageEffectDescriptor& desc) {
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

void ACColorKeyFactory::describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum ctx) {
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

    OFX::GroupParamDescriptor* gColors = desc.defineGroupParam("grpKeyColors");
    gColors->setLabels("Key Colors", "Key Colors", "Key Colors");
    gColors->setOpen(true);
    OFX::GroupParamDescriptor* gMatch = desc.defineGroupParam("grpMatching");
    gMatch->setLabels("Matching", "Matching", "Matching");
    gMatch->setOpen(true);
    OFX::GroupParamDescriptor* gRefine = desc.defineGroupParam("grpMatteRefine");
    gRefine->setLabels("Matte Refinement", "Matte Refinement", "Matte Refinement");
    OFX::GroupParamDescriptor* gOut = desc.defineGroupParam("grpOutput");
    gOut->setLabels("Output", "Output", "Output");
    OFX::GroupParamDescriptor* gMask = desc.defineGroupParam("grpMask");
    gMask->setLabels("Mask", "Mask", "Mask");

    const double defCols[ac::kMaxKeyColors][3] = {
        {0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,1,0},{0,1,1},{1,0,1},{1,1,1}};
    for (int k = 0; k < ac::kMaxKeyColors; ++k) {
        OFX::BooleanParamDescriptor* en = desc.defineBooleanParam("enable" + std::to_string(k + 1));
        en->setLabel("Enable " + std::to_string(k + 1));
        en->setDefault(k == 0);
        en->setParent(*gColors);
        page->addChild(*en);
        OFX::RGBParamDescriptor* col = desc.defineRGBParam("color" + std::to_string(k + 1));
        col->setLabel("Color " + std::to_string(k + 1));
        col->setDefault(defCols[k][0], defCols[k][1], defCols[k][2]);
        col->setParent(*gColors);
        page->addChild(*col);
    }

    OFX::ChoiceParamDescriptor* mm = desc.defineChoiceParam("matchMode");
    mm->setLabel("Match Mode");
    mm->appendOption("RGB Max (Strict Cel)");
    mm->appendOption("RGB Euclidean");
    mm->appendOption("Perceptual (OKLab)");
    mm->setDefault(0);
    mm->setParent(*gMatch);
    page->addChild(*mm);

    OFX::DoubleParamDescriptor* tol = desc.defineDoubleParam("tolerance");
    tol->setLabel("Key Color Tolerance"); tol->setDefault(0.02); tol->setRange(0.0, 1.0); tol->setDisplayRange(0.0, 0.5);
    tol->setParent(*gMatch); page->addChild(*tol);

    OFX::DoubleParamDescriptor* soft = desc.defineDoubleParam("softness");
    soft->setLabel("Key Color Falloff"); soft->setDefault(0.0); soft->setRange(0.0, 1.0); soft->setDisplayRange(0.0, 0.5);
    soft->setParent(*gMatch); page->addChild(*soft);

    OFX::ChoiceParamDescriptor* sel = desc.defineChoiceParam("selectionMode");
    sel->setLabel("Selection Mode");
    sel->appendOption("Fill (Selected Colors)");
    sel->appendOption("Seam (Between Selected)");
    sel->appendOption("Edge (Selected vs Unselected)");
    sel->setDefault(0);
    sel->setParent(*gMatch); page->addChild(*sel);

    OFX::BooleanParamDescriptor* igt = desc.defineBooleanParam("ignoreTransparent");
    igt->setLabel("Ignore Transparent"); igt->setDefault(true);
    igt->setParent(*gRefine); page->addChild(*igt);

    OFX::BooleanParamDescriptor* iai = desc.defineBooleanParam("includeAlphaInInvert");
    iai->setLabel("Include Transparent on Invert"); iai->setDefault(false);
    iai->setParent(*gRefine); page->addChild(*iai);

    OFX::IntParamDescriptor* iso = desc.defineIntParam("isolationMaxArea");
    iso->setLabel("Speck Area Limit (pixels)"); iso->setDefault(4); iso->setRange(0,64); iso->setDisplayRange(0,16);
    iso->setHint("0 = Off. Removes tiny detached near-color specks, up to this many pixels of area. Connected strokes and larger fills stay.");
    iso->setParent(*gRefine); page->addChild(*iso);
    OFX::GroupParamDescriptor* gc = desc.defineGroupParam("grpSpeckDetails");
    gc->setLabel("Speck Cleanup");
    gc->setParent(*gRefine); gc->setOpen(false); page->addChild(*gc);
    OFX::DoubleParamDescriptor* ct = desc.defineDoubleParam("isolationCoreTolerance");
    ct->setLabel("Exact Match Tolerance"); ct->setDefault(0.001); ct->setRange(0.0,1.0); ct->setDisplayRange(0.0,0.02);
    ct->setHint("A selected component containing a match within this distance is kept when Preserve Exact Small Fills is on. Uses the chosen match metric.");
    ct->setParent(*gc); page->addChild(*ct);
    OFX::BooleanParamDescriptor* ks = desc.defineBooleanParam("preserveExactSmall");
    ks->setLabel("Keep Exact Color Details"); ks->setDefault(true);
    ks->setParent(*gRefine); page->addChild(*ks);
    OFX::IntParamDescriptor* expd = desc.defineIntParam("expand");
    expd->setLabel("Expand / Contract"); expd->setDefault(0); expd->setRange(-16, 16);
    expd->setParent(*gRefine); page->addChild(*expd);

    OFX::DoubleParamDescriptor* es = desc.defineDoubleParam("edgeSoften");
    es->setLabel("Matte Edge Soften (px)"); es->setDefault(0.0); es->setRange(0.0, 16.0);
    es->setParent(*gRefine); page->addChild(*es);

    OFX::BooleanParamDescriptor* inv = desc.defineBooleanParam("invertMatte");
    inv->setLabel("Invert Matte"); inv->setDefault(false);
    inv->setParent(*gRefine); page->addChild(*inv);

    OFX::ChoiceParamDescriptor* om = desc.defineChoiceParam("outputMode");
    om->setLabel("Output Mode");
    om->appendOption("Keyed RGBA");
    om->appendOption("Matte Only");
    om->appendOption("Overlay Preview");
    om->setDefault(0);
    om->setParent(*gOut); page->addChild(*om);

    OFX::ChoiceParamDescriptor* mc = desc.defineChoiceParam("maskChannel");
    mc->setLabel("Mask Channel");
    mc->appendOption("Alpha"); mc->appendOption("Luminance"); mc->appendOption("Red");
    mc->setDefault(0);
    mc->setParent(*gMask); page->addChild(*mc);

    OFX::BooleanParamDescriptor* iim = desc.defineBooleanParam("invertInputMask");
    iim->setLabel("Invert Input Mask"); iim->setDefault(false);
    iim->setParent(*gMask); page->addChild(*iim);
}

namespace OFX { namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) {
    static ACColorKeyFactory f;
    ids.push_back(&f);
}
}} // namespace OFX::Plugin
