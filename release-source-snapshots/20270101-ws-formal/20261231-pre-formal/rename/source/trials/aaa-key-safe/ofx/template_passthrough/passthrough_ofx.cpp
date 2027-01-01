// AC Passthrough   Phase 0 template OFX plugin (OpenFX 1.4 support library).
#include <cmath>
#include <string>

#include "ofxCore.h"
#include "ofxsImageEffect.h"
#include "ofxsMultiThread.h"
#include "ofxsParam.h"

#include "ofx_plugin_base.h"

using namespace animecomp::ofx;

namespace {

const char* kPluginId = "com.46slv.ac.passthrough";
const char* kPluginLabel = "AC Passthrough";
const char* kPluginGroup = "AC";

struct RowArgs {
    const char* src_base = nullptr;
    char* dst_base = nullptr;
    int src_row_bytes = 0;
    int dst_row_bytes = 0;
    int width = 0;
    int height = 0;
    int y1 = 0;
    int x1 = 0;
    int x2 = 0;
    OFX::BitDepthEnum depth = OFX::eBitDepthFloat;
    bool src_premul = true;
    bool dst_premul = true;
    float opacity = 1.0f;
    int comp_count = 4;
    int src_bpp = 16;
    int dst_bpp = 16;
};

void process_row(void* instance, unsigned int threadIndex, unsigned int threadCount, void* arg) {
    (void)instance; (void)threadIndex;
    RowArgs* a = static_cast<RowArgs*>(arg);
    int rows_per = (a->height + int(threadCount) - 1) / int(threadCount ? threadCount : 1);
    int y_begin = int(threadIndex) * rows_per;
    int y_end = std::min(a->height, y_begin + rows_per);
    for (int ry = y_begin; ry < y_end; ++ry) {
        int y = a->y1 + ry;
        const char* srow = a->src_base + size_t(ry) * size_t(a->src_row_bytes);
        char* drow = a->dst_base + size_t(ry) * size_t(a->dst_row_bytes);
        for (int x = a->x1; x < a->x2; ++x) {
            const char* sp = srow + size_t(x - a->x1) * size_t(a->src_bpp);
            char* dp = drow + size_t(x - a->x1) * size_t(a->dst_bpp);
            float sr = 0, sg = 0, sb = 0, sa = 0;
            if (a->depth == OFX::eBitDepthFloat) {
                const float* p = reinterpret_cast<const float*>(sp);
                sr = read_sample(p, 0); sg = read_sample(p, 1); sb = read_sample(p, 2); sa = read_sample(p, 3);
            } else if (a->depth == OFX::eBitDepthUByte) {
                const unsigned char* p = reinterpret_cast<const unsigned char*>(sp);
                sr = read_sample(p, 0); sg = read_sample(p, 1); sb = read_sample(p, 2); sa = read_sample(p, 3);
            } else { // short
                const unsigned short* p = reinterpret_cast<const unsigned short*>(sp);
                sr = read_sample(p, 0); sg = read_sample(p, 1); sb = read_sample(p, 2); sa = read_sample(p, 3);
            }
            // Work in premultiplied space.
            float pr, pg, pb, pa;
            if (a->src_premul) { pa = clamp01f(sa); pr = sanitize(sr); pg = sanitize(sg); pb = sanitize(sb); if (pa <= 0) { pr = pg = pb = 0; } }
            else straight_to_premul(sr, sg, sb, sa, pr, pg, pb, pa);
            float op = clamp01f(a->opacity);
            pr *= op; pg *= op; pb *= op; pa *= op;
            if (pa <= 0.0f) { pr = pg = pb = pa = 0.0f; }
            // Convert back to destination premultiplication.
            float orr, og, ob, oa;
            if (a->dst_premul) { orr = pr; og = pg; ob = pb; oa = pa; }
            else premul_to_straight(pr, pg, pb, pa, orr, og, ob, oa);
            if (oa <= 0.0f) { orr = og = ob = 0.0f; }
            if (a->depth == OFX::eBitDepthFloat) {
                float* p = reinterpret_cast<float*>(dp);
                p[0] = orr; p[1] = og; p[2] = ob; p[3] = oa;
            } else if (a->depth == OFX::eBitDepthUByte) {
                unsigned char* p = reinterpret_cast<unsigned char*>(dp);
                p[0] = write_sample_uc(orr); p[1] = write_sample_uc(og); p[2] = write_sample_uc(ob); p[3] = write_sample_uc(oa);
                if (p[3] == 0) p[0] = p[1] = p[2] = 0;
            } else {
                unsigned short* p = reinterpret_cast<unsigned short*>(dp);
                p[0] = write_sample_us(orr); p[1] = write_sample_us(og); p[2] = write_sample_us(ob); p[3] = write_sample_us(oa);
                if (p[3] == 0) p[0] = p[1] = p[2] = 0;
            }
        }
        (void)y;
    }
}

class PassthroughEffect : public OFX::ImageEffect {
public:
    explicit PassthroughEffect(OfxImageEffectHandle handle) : OFX::ImageEffect(handle) {
        m_opacity = fetchDoubleParam("opacity");
    }
    void render(const OFX::RenderArguments& args) override {
        OFX::Clip* srcClip = fetchClip(kOfxImageEffectSimpleSourceClipName);
        OFX::Clip* dstClip = fetchClip(kOfxImageEffectOutputClipName);
        if (!srcClip || !dstClip) return;
        double time = args.time;
        OFX::Image* src = srcClip->fetchImage(time);
        OFX::Image* dst = dstClip->fetchImage(time);
        if (!src || !dst) {
            delete src;
            delete dst;
            return;
        }
        double opacity = 1.0;
        if (m_opacity) m_opacity->getValueAtTime(time, opacity);
        float op = clamp01f(float(opacity));

        OfxRectI bounds = dst->getBounds();
        OfxRectI rw = args.renderWindow;
        int x1 = std::max(bounds.x1, rw.x1);
        int y1 = std::max(bounds.y1, rw.y1);
        int x2 = std::min(bounds.x2, rw.x2);
        int y2 = std::min(bounds.y2, rw.y2);

        RowArgs ra;
        ra.src_base = static_cast<const char*>(src->getPixelData());
        ra.dst_base = static_cast<char*>(dst->getPixelData());
        // Bounds origin handling: data pointer corresponds to (bounds.x1,bounds.y1) per support lib.
        // Adjust bases to render window origin by row offset later via ry index from y1.
        ra.src_row_bytes = src->getRowBytes();
        ra.dst_row_bytes = dst->getRowBytes();
        ra.x1 = x1; ra.x2 = x2; ra.y1 = y1;
        ra.height = std::max(0, y2 - y1);
        ra.width = std::max(0, x2 - x1);
        ra.depth = dst->getPixelDepth();
        ra.src_premul = (src->getPreMultiplication() != OFX::eImageUnPreMultiplied);
        ra.dst_premul = (dst->getPreMultiplication() != OFX::eImageUnPreMultiplied);
        ra.opacity = op;
        ra.comp_count = src->getPixelComponentCount() > 0 ? src->getPixelComponentCount() : 4;
        int bpp = (ra.depth == OFX::eBitDepthFloat) ? 4 : (ra.depth == OFX::eBitDepthUByte ? 1 : 2);
        ra.src_bpp = ra.comp_count * bpp;
        ra.dst_bpp = ra.comp_count * bpp;
        // Offset bases so ry=0 corresponds to y1 and x offsets are relative to x1:
        // getPixelData points at bounds origin; row for y is (y-bounds.y1)*rowBytes.
        // Our process_row uses (x-x1) for column, so shift base by (x1-bounds.x1)*bpp and rows by (y1-bounds.y1).
        ra.src_base += size_t(y1 - bounds.y1) * size_t(ra.src_row_bytes) + size_t(x1 - bounds.x1) * size_t(ra.src_bpp);
        ra.dst_base += size_t(y1 - bounds.y1) * size_t(ra.dst_row_bytes) + size_t(x1 - bounds.x1) * size_t(ra.dst_bpp);
        // process_row indexes columns by (x - x1), so above base shift for x would double-count.
        // Undo x shift: keep base at row start of y1, columns relative to x1 handled by loop offset below.
        ra.src_base -= size_t(x1 - bounds.x1) * size_t(ra.src_bpp);
        ra.dst_base -= size_t(x1 - bounds.x1) * size_t(ra.dst_bpp);
        // In process_row, sp uses (x - a->x1)*bpp from row start (bounds.x1 origin)   need x offset from bounds.x1.
        // Adjust by storing x1 as bounds.x1-relative start: we instead pass x1=bounds.x1 adjusted loop.
        // Simpler: set ra.x1 to bounds.x1 and loop there, but skip outside render window via x1 bound stored separately.
        // To keep logic correct, shift bases to x1 column and make loop use relative index:
        ra.src_base += size_t(x1 - bounds.x1) * size_t(ra.src_bpp);
        ra.dst_base += size_t(x1 - bounds.x1) * size_t(ra.dst_bpp);
        // process_row will use (x - a->x1) where a->x1 == x1 (render window), matching shifted base.

        if (ra.height > 0 && ra.width > 0) {
            process_row(nullptr, 0, 1, &ra);
        }
        delete src;
        delete dst;
    }
private:
    OFX::DoubleParam* m_opacity = nullptr;
};

class PassthroughFactory : public OFX::PluginFactoryHelper<PassthroughFactory> {
public:
    PassthroughFactory() : OFX::PluginFactoryHelper<PassthroughFactory>(kPluginId, 1, 0) {}
    void describe(OFX::ImageEffectDescriptor& desc) override {
        desc.setLabel(kPluginLabel);
        desc.setPluginGrouping(kPluginGroup);
        desc.setPluginDescription("AC Passthrough template (Phase 0). Multiplies RGBA by opacity in premultiplied-safe manner.");
        desc.addSupportedContext(OFX::eContextFilter);
        desc.addSupportedContext(OFX::eContextGeneral);
        desc.addSupportedBitDepth(OFX::eBitDepthFloat);
        desc.addSupportedBitDepth(OFX::eBitDepthUByte);
        desc.addSupportedBitDepth(OFX::eBitDepthUShort);
        desc.setSupportsTiles(false);
        desc.setRenderThreadSafety(OFX::eRenderFullySafe);
        desc.setSupportsMultipleClipDepths(true);
        desc.setSupportsMultipleClipPARs(false);
    }
    void describeInContext(OFX::ImageEffectDescriptor& desc, OFX::ContextEnum context) override {
        OFX::ClipDescriptor* srcClip = desc.defineClip(kOfxImageEffectSimpleSourceClipName);
        srcClip->addSupportedComponent(OFX::ePixelComponentRGBA);
        srcClip->setTemporalClipAccess(false);
        OFX::ClipDescriptor* dstClip = desc.defineClip(kOfxImageEffectOutputClipName);
        dstClip->addSupportedComponent(OFX::ePixelComponentRGBA);
        if (context == OFX::eContextFilter) {
            srcClip->setOptional(false);
            dstClip->setOptional(false);
        }
        OFX::DoubleParamDescriptor* opacity = desc.defineDoubleParam("opacity");
        opacity->setLabel("Opacity");
        opacity->setScriptName("opacity");
        opacity->setDefault(1.0);
        opacity->setRange(0.0, 1.0);
        opacity->setDisplayRange(0.0, 1.0);
        opacity->setDoubleType(OFX::eDoubleTypeScale);
        opacity->setEnabled(true);
    }
    OFX::ImageEffect* createInstance(OfxImageEffectHandle handle, OFX::ContextEnum) override {
        return new PassthroughEffect(handle);
    }
};

} // namespace

OFX::PluginFactory* OFX_plugin_factory = new PassthroughFactory();

namespace OFX {
namespace Plugin {
void getPluginIDs(OFX::PluginFactoryArray& ids) { ids.push_back(OFX_plugin_factory); }
} // namespace Plugin
} // namespace OFX
