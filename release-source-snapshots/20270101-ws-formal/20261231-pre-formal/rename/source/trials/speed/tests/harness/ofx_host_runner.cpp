// Generic offline OFX host runner for AC Suite (Phase 0).
// Loads the OFX plugin passed via --plugin,
// checks plugin metadata/parameters, renders test images and verifies pixels.
// Build: target ofx_host_test -> build/Release/ofx_host_test.exe
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "ofxCore.h"
#include "ofxImageEffect.h"
#include "ofxMemory.h"
#include "ofxMessage.h"
#include "ofxMultiThread.h"
#include "ofxParam.h"
#include "ofxProperty.h"

// ---------------------------------------------------------------------------
// Minimal Property / Param / Clip / Effect Host Implementation
// ---------------------------------------------------------------------------

struct PVal {
    enum T { NONE, INT, DBL, STR, PTR } t = NONE;
    int i = 0;
    double d = 0.0;
    std::string s;
    void *p = nullptr;
};

static const char *g_lastCall = "(none)";
static LONG WINAPI crashFilter(EXCEPTION_POINTERS *ep) {
    std::fprintf(stderr, "CRASH code=0x%08lx lastCall=%s\n",
                 ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0ul, g_lastCall);
    std::fflush(stderr);
    return EXCEPTION_EXECUTE_HANDLER;
}

struct PropSet {
    std::map<std::string, std::vector<PVal>> m;
    PVal &slot(const char *name, int idx) {
        auto &v = m[name];
        if (static_cast<int>(v.size()) <= idx) v.resize(static_cast<size_t>(idx) + 1);
        return v[idx];
    }
    const PVal *find(const char *name, int idx) const {
        auto it = m.find(name);
        if (it == m.end() || idx >= static_cast<int>(it->second.size())) return nullptr;
        return &it->second[idx];
    }
};

static OfxStatus psSetStr(PropSet *ps, const char *n, int i, const char *v) {
    PVal &p = ps->slot(n, i); p.t = PVal::STR; p.s = v ? v : ""; return kOfxStatOK;
}
static OfxStatus psSetInt(PropSet *ps, const char *n, int i, int v) {
    PVal &p = ps->slot(n, i); p.t = PVal::INT; p.i = v; return kOfxStatOK;
}
static OfxStatus psSetDbl(PropSet *ps, const char *n, int i, double v) {
    PVal &p = ps->slot(n, i); p.t = PVal::DBL; p.d = v; return kOfxStatOK;
}
static OfxStatus psSetPtr(PropSet *ps, const char *n, int i, void *v) {
    PVal &p = ps->slot(n, i); p.t = PVal::PTR; p.p = v; return kOfxStatOK;
}

static OfxStatus hPropSetString(OfxPropertySetHandle h, const char *n, int i, const char *v) {
    g_lastCall = "propSetString";
    return psSetStr(reinterpret_cast<PropSet *>(h), n, i, v);
}
static OfxStatus hPropSetInt(OfxPropertySetHandle h, const char *n, int i, int v) {
    g_lastCall = "propSetInt";
    return psSetInt(reinterpret_cast<PropSet *>(h), n, i, v);
}
static OfxStatus hPropSetDouble(OfxPropertySetHandle h, const char *n, int i, double v) {
    g_lastCall = "propSetDouble";
    return psSetDbl(reinterpret_cast<PropSet *>(h), n, i, v);
}
static OfxStatus hPropSetPointer(OfxPropertySetHandle h, const char *n, int i, void *v) {
    g_lastCall = "propSetPointer";
    return psSetPtr(reinterpret_cast<PropSet *>(h), n, i, v);
}
static OfxStatus hPropSetDoubleN(OfxPropertySetHandle h, const char *n, int c, const double *v) {
    g_lastCall = "propSetDoubleN";
    for (int i = 0; i < c; ++i) psSetDbl(reinterpret_cast<PropSet *>(h), n, i, v[i]);
    return kOfxStatOK;
}
static OfxStatus hPropSetIntN(OfxPropertySetHandle h, const char *n, int c, const int *v) {
    g_lastCall = "propSetIntN";
    for (int i = 0; i < c; ++i) psSetInt(reinterpret_cast<PropSet *>(h), n, i, v[i]);
    return kOfxStatOK;
}
static OfxStatus hPropGetString(OfxPropertySetHandle h, const char *n, int i, char **v) {
    g_lastCall = "propGetString";
    static char empty[] = "";
    if (!h) { *v = empty; return kOfxStatOK; }
    const PVal *p = reinterpret_cast<PropSet *>(h)->find(n, i);
    if (!p || p->t != PVal::STR) { *v = empty; return kOfxStatOK; }
    *v = const_cast<char *>(p->s.c_str());
    return kOfxStatOK;
}
static OfxStatus hPropGetInt(OfxPropertySetHandle h, const char *n, int i, int *v) {
    static char buf[160];
    std::snprintf(buf, sizeof(buf), "propGetInt(%s, h=%p)", n ? n : "?", h);
    g_lastCall = buf;
    if (!h) { *v = 0; return kOfxStatOK; }
    const PVal *p = reinterpret_cast<PropSet *>(h)->find(n, i);
    if (!p || p->t != PVal::INT) { *v = 0; return kOfxStatOK; }
    *v = p->i;
    return kOfxStatOK;
}
static OfxStatus hPropGetDouble(OfxPropertySetHandle h, const char *n, int i, double *v) {
    g_lastCall = "propGetDouble";
    if (!h) { *v = 0.0; return kOfxStatOK; }
    const PVal *p = reinterpret_cast<PropSet *>(h)->find(n, i);
    if (!p) { *v = 0.0; return kOfxStatOK; }
    if (p->t == PVal::DBL) { *v = p->d; return kOfxStatOK; }
    if (p->t == PVal::INT) { *v = p->i; return kOfxStatOK; }
    *v = 0.0;
    return kOfxStatOK;
}
static OfxStatus hPropGetPointer(OfxPropertySetHandle h, const char *n, int i, void **v) {
    g_lastCall = "propGetPointer";
    if (!h) { *v = nullptr; return kOfxStatOK; }
    const PVal *p = reinterpret_cast<PropSet *>(h)->find(n, i);
    if (!p || p->t != PVal::PTR) { *v = nullptr; return kOfxStatOK; }
    *v = p->p;
    return kOfxStatOK;
}
static OfxStatus hPropGetIntN(OfxPropertySetHandle h, const char *n, int c, int *v) {
    g_lastCall = "propGetIntN";
    if (!h) { for (int i = 0; i < c; ++i) v[i] = 0; return kOfxStatOK; }
    PropSet *ps = reinterpret_cast<PropSet *>(h);
    for (int i = 0; i < c; ++i) {
        const PVal *p = ps->find(n, i);
        v[i] = (p && p->t == PVal::INT) ? p->i : 0;
    }
    return kOfxStatOK;
}
static OfxStatus hPropGetDoubleN(OfxPropertySetHandle h, const char *n, int c, double *v) {
    g_lastCall = "propGetDoubleN";
    if (!h) { for (int i = 0; i < c; ++i) v[i] = 0.0; return kOfxStatOK; }
    PropSet *ps = reinterpret_cast<PropSet *>(h);
    for (int i = 0; i < c; ++i) {
        const PVal *p = ps->find(n, i);
        v[i] = (p && p->t == PVal::DBL) ? p->d : ((p && p->t == PVal::INT) ? p->i : 0.0);
    }
    return kOfxStatOK;
}
static OfxStatus hPropReset(OfxPropertySetHandle, const char *) { return kOfxStatOK; }
static OfxStatus hPropGetDimension(OfxPropertySetHandle h, const char *n, int *c) {
    g_lastCall = "propGetDimension";
    if (!h) { *c = 0; return kOfxStatErrUnknown; }
    auto it = reinterpret_cast<PropSet *>(h)->m.find(n);
    *c = (it == reinterpret_cast<PropSet *>(h)->m.end()) ? 0 : static_cast<int>(it->second.size());
    return kOfxStatOK;
}

static OfxPropertySuiteV1 gPropSuite = {};

// Param Suite ---------------------------------------------------------------

struct Param {
    std::string name, type;
    PropSet props;
    int ival = 0;
    double dval = 0.0;
    double rgb[3] = {0.0, 0.0, 0.0};
};

struct ParamSet {
    std::map<std::string, Param *> params;
    PropSet props;
    ~ParamSet() {
        for (auto &kv : params) delete kv.second;
    }
    void initDefaults() {
        for (auto &kv : params) {
            Param *p = kv.second;
            if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
                if (const PVal *v = p->props.find(kOfxParamPropDefault, 0)) p->ival = v->i;
            } else if (p->type == kOfxParamTypeDouble) {
                if (const PVal *v = p->props.find(kOfxParamPropDefault, 0)) p->dval = v->d;
            } else if (p->type == kOfxParamTypeRGB) {
                for (int c = 0; c < 3; ++c) {
                    if (const PVal *v = p->props.find(kOfxParamPropDefault, c)) p->rgb[c] = v->d;
                }
            }
        }
    }
};

static OfxStatus hParamDefine(OfxParamSetHandle h, const char *type, const char *name,
                              OfxPropertySetHandle *props) {
    g_lastCall = "paramDefine";
    ParamSet *ps = reinterpret_cast<ParamSet *>(h);
    Param *p = new Param;
    p->name = name;
    p->type = type ? type : "";
    psSetStr(&p->props, kOfxParamPropType, 0, p->type.c_str());
    psSetStr(&p->props, kOfxPropName, 0, name ? name : "");
    ps->params[name] = p;
    *props = reinterpret_cast<OfxPropertySetHandle>(&p->props);
    return kOfxStatOK;
}

static OfxStatus hParamGetHandle(OfxParamSetHandle h, const char *name,
                                 OfxParamHandle *param, OfxPropertySetHandle *props) {
    g_lastCall = "paramGetHandle";
    auto &m = reinterpret_cast<ParamSet *>(h)->params;
    auto it = m.find(name);
    if (it == m.end()) return kOfxStatErrUnknown;
    *param = reinterpret_cast<OfxParamHandle>(it->second);
    if (props) *props = reinterpret_cast<OfxPropertySetHandle>(&it->second->props);
    return kOfxStatOK;
}

static OfxStatus hParamGetPropertySet(OfxParamHandle h, OfxPropertySetHandle *props) {
    g_lastCall = "paramGetPropertySet";
    *props = reinterpret_cast<OfxPropertySetHandle>(&reinterpret_cast<Param *>(h)->props);
    return kOfxStatOK;
}

static OfxStatus hParamSetGetPropertySet(OfxParamSetHandle h, OfxPropertySetHandle *props) {
    g_lastCall = "paramSetGetPropertySet";
    *props = reinterpret_cast<OfxPropertySetHandle>(&reinterpret_cast<ParamSet *>(h)->props);
    return kOfxStatOK;
}

static OfxStatus hParamGetValueAtTime(OfxParamHandle h, OfxTime t, ...) {
    g_lastCall = "paramGetValueAtTime";
    (void)t;
    Param *p = reinterpret_cast<Param *>(h);
    va_list ap;
    va_start(ap, t);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        *va_arg(ap, int *) = p->ival;
    } else if (p->type == kOfxParamTypeRGB) {
        *va_arg(ap, double *) = p->rgb[0];
        *va_arg(ap, double *) = p->rgb[1];
        *va_arg(ap, double *) = p->rgb[2];
    } else {
        *va_arg(ap, double *) = p->dval;
    }
    va_end(ap);
    return kOfxStatOK;
}

static OfxStatus hParamGetValue(OfxParamHandle h, ...) {
    g_lastCall = "paramGetValue";
    Param *p = reinterpret_cast<Param *>(h);
    va_list ap;
    va_start(ap, h);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        *va_arg(ap, int *) = p->ival;
    } else if (p->type == kOfxParamTypeRGB) {
        *va_arg(ap, double *) = p->rgb[0];
        *va_arg(ap, double *) = p->rgb[1];
        *va_arg(ap, double *) = p->rgb[2];
    } else {
        *va_arg(ap, double *) = p->dval;
    }
    va_end(ap);
    return kOfxStatOK;
}

static OfxStatus hParamSetValue(OfxParamHandle h, ...) {
    g_lastCall = "paramSetValue";
    Param *p = reinterpret_cast<Param *>(h);
    va_list ap;
    va_start(ap, h);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        p->ival = va_arg(ap, int);
    } else if (p->type == kOfxParamTypeRGB) {
        p->rgb[0] = va_arg(ap, double);
        p->rgb[1] = va_arg(ap, double);
        p->rgb[2] = va_arg(ap, double);
    } else {
        p->dval = va_arg(ap, double);
    }
    va_end(ap);
    return kOfxStatOK;
}

static OfxStatus hParamEditBegin(OfxParamSetHandle, const char *) { return kOfxStatOK; }
static OfxStatus hParamEditEnd(OfxParamSetHandle) { return kOfxStatOK; }

static OfxParameterSuiteV1 gParamSuite = {};

// Image Effect Suite --------------------------------------------------------

struct Clip {
    std::string name;
    PropSet defProps;
    PropSet props;
    void *data = nullptr;
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    int rowBytes = 0;
    bool premult = true;
    bool connected = true;
    std::string components = kOfxImageComponentRGBA;
    std::string depth = kOfxBitDepthFloat;
};

struct Effect {
    PropSet props;
    ParamSet paramSet;
    std::map<std::string, Clip *> clips;
    std::atomic<int> abortFlag{0};
    ~Effect() {
        for (auto &kv : clips) delete kv.second;
    }
};

static OfxStatus hGetPropertySet(OfxImageEffectHandle h, OfxPropertySetHandle *p) {
    g_lastCall = "getPropertySet";
    *p = reinterpret_cast<OfxPropertySetHandle>(&reinterpret_cast<Effect *>(h)->props);
    return kOfxStatOK;
}
static OfxStatus hGetParamSet(OfxImageEffectHandle h, OfxParamSetHandle *p) {
    g_lastCall = "getParamSet";
    *p = reinterpret_cast<OfxParamSetHandle>(&reinterpret_cast<Effect *>(h)->paramSet);
    return kOfxStatOK;
}
static OfxStatus hClipDefine(OfxImageEffectHandle h, const char *name, OfxPropertySetHandle *props) {
    g_lastCall = "clipDefine";
    Effect *e = reinterpret_cast<Effect *>(h);
    Clip *c = new Clip;
    c->name = name;
    psSetStr(&c->defProps, kOfxPropType, 0, kOfxTypeClip);
    psSetStr(&c->defProps, kOfxPropName, 0, name ? name : "");
    e->clips[name] = c;
    *props = reinterpret_cast<OfxPropertySetHandle>(&c->defProps);
    return kOfxStatOK;
}
static OfxStatus hClipGetHandle(OfxImageEffectHandle h, const char *name,
                                OfxImageClipHandle *clip, OfxPropertySetHandle *props) {
    g_lastCall = "clipGetHandle";
    auto &m = reinterpret_cast<Effect *>(h)->clips;
    auto it = m.find(name);
    if (it == m.end()) { *clip = nullptr; return kOfxStatErrUnknown; }
    *clip = reinterpret_cast<OfxImageClipHandle>(it->second);
    { Clip* cl = it->second; PropSet& pr = cl->props;
      psSetStr(&pr, kOfxPropType, 0, kOfxTypeClip);
      psSetStr(&pr, kOfxPropName, 0, cl->name.c_str());
      psSetStr(&pr, kOfxPropLabel, 0, cl->name.c_str());
      psSetStr(&pr, kOfxPropShortLabel, 0, cl->name.c_str());
      psSetStr(&pr, kOfxPropLongLabel, 0, cl->name.c_str());
      psSetStr(&pr, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
      psSetStr(&pr, kOfxImageClipPropFieldExtraction, 0, kOfxImageFieldDoubled);
      psSetStr(&pr, kOfxImageEffectPropPixelDepth, 0, cl->depth.c_str());
      psSetStr(&pr, kOfxImageEffectPropComponents, 0, cl->components.c_str());
      psSetStr(&pr, kOfxImageClipPropUnmappedPixelDepth, 0, cl->depth.c_str());
      psSetStr(&pr, kOfxImageClipPropUnmappedComponents, 0, cl->components.c_str());
      psSetStr(&pr, kOfxImageEffectPropPreMultiplication, 0, cl->premult ? kOfxImagePreMultiplied : kOfxImageUnPreMultiplied);
      psSetStr(&pr, kOfxImageClipPropFieldOrder, 0, kOfxImageFieldNone);
      psSetInt(&pr, kOfxImageEffectPropTemporalClipAccess, 0, 0);
      psSetInt(&pr, kOfxImageClipPropOptional, 0, 0);
      psSetInt(&pr, kOfxImageClipPropIsMask, 0, 0);
      psSetInt(&pr, kOfxImageEffectPropSupportsTiles, 0, 0);
      psSetInt(&pr, kOfxImageClipPropConnected, 0, cl->connected ? 1 : 0);
      psSetInt(&pr, kOfxImageClipPropContinuousSamples, 0, 1);
      psSetDbl(&pr, kOfxImagePropPixelAspectRatio, 0, 1.0);
      psSetDbl(&pr, kOfxImageEffectPropFrameRate, 0, 24.0);
      psSetDbl(&pr, kOfxImageEffectPropFrameRange, 0, 0.0); psSetDbl(&pr, kOfxImageEffectPropFrameRange, 1, 100000.0);
      psSetDbl(&pr, kOfxImageEffectPropUnmappedFrameRate, 0, 24.0);
      psSetDbl(&pr, kOfxImageEffectPropUnmappedFrameRange, 0, 0.0); psSetDbl(&pr, kOfxImageEffectPropUnmappedFrameRange, 1, 100000.0); }
    if (props) *props = reinterpret_cast<OfxPropertySetHandle>(&it->second->props);
    return kOfxStatOK;
}
static OfxStatus hClipGetPropertySet(OfxImageClipHandle c, OfxPropertySetHandle *p) {
    g_lastCall = "clipGetPropertySet";
    Clip *cl = reinterpret_cast<Clip *>(c);
    psSetInt(&cl->props, kOfxImageClipPropConnected, 0, cl->connected ? 1 : 0);
    *p = reinterpret_cast<OfxPropertySetHandle>(&cl->props);
    return kOfxStatOK;
}
static OfxStatus hClipGetImage(OfxImageClipHandle ch, OfxTime, const OfxRectD *,
                               OfxPropertySetHandle *img) {
    g_lastCall = "clipGetImage";
    Clip *c = reinterpret_cast<Clip *>(ch);
    if (!c || !c->connected || !c->data) return kOfxStatFailed;
    PropSet *ps = new PropSet;
    psSetStr(ps, kOfxPropType, 0, kOfxTypeImage);
    const int compN = (c->components == kOfxImageComponentAlpha) ? 1 : 4;
    int bpp = 4;
    if (c->depth == kOfxBitDepthByte) bpp = 1;
    else if (c->depth == kOfxBitDepthShort) bpp = 2;
    const int rb = (c->rowBytes != 0) ? c->rowBytes : ((c->x2 - c->x1) * compN * bpp);
    psSetInt(ps, kOfxImagePropRowBytes, 0, rb);
    psSetDbl(ps, kOfxImagePropPixelAspectRatio, 0, 1.0);
    int b[4] = {c->x1, c->y1, c->x2, c->y2};
    for (int i = 0; i < 4; ++i) psSetInt(ps, kOfxImagePropBounds, i, b[i]);
    for (int i = 0; i < 4; ++i) psSetInt(ps, kOfxImagePropRegionOfDefinition, i, b[i]);
    psSetPtr(ps, kOfxImagePropData, 0, c->data);
    psSetStr(ps, kOfxImageEffectPropPixelDepth, 0, c->depth.c_str());
    psSetStr(ps, kOfxImageEffectPropComponents, 0, c->components.c_str());
    psSetStr(ps, kOfxImageEffectPropPreMultiplication, 0,
             c->premult ? kOfxImagePreMultiplied : kOfxImageUnPreMultiplied);
    psSetStr(ps, kOfxImagePropField, 0, kOfxImageFieldNone);
    psSetStr(ps, kOfxImagePropUniqueIdentifier, 0, "test-image");
    psSetDbl(ps, kOfxImageEffectPropRenderScale, 0, 1.0);
    psSetDbl(ps, kOfxImageEffectPropRenderScale, 1, 1.0);
    *img = reinterpret_cast<OfxPropertySetHandle>(ps);
    return kOfxStatOK;
}
static OfxStatus hClipReleaseImage(OfxPropertySetHandle img) {
    g_lastCall = "clipReleaseImage";
    delete reinterpret_cast<PropSet *>(img);
    return kOfxStatOK;
}
static OfxStatus hClipGetRoD(OfxImageClipHandle ch, OfxTime, OfxRectD *rod) {
    g_lastCall = "clipGetRegionOfDefinition";
    Clip *c = reinterpret_cast<Clip *>(ch);
    rod->x1 = c->x1; rod->y1 = c->y1; rod->x2 = c->x2; rod->y2 = c->y2;
    return kOfxStatOK;
}
static int hAbort(OfxImageEffectHandle h) {
    g_lastCall = "abort";
    return reinterpret_cast<Effect *>(h)->abortFlag.load();
}

static OfxImageEffectSuiteV1 gEffectSuite = {};

// Multi-thread Suite --------------------------------------------------------

static OfxStatus hMultiThread(OfxThreadFunctionV1 func, unsigned int nThreads, void *arg) {
    std::vector<std::thread> ts;
    ts.reserve(nThreads);
    for (unsigned int i = 0; i < nThreads; ++i)
        ts.emplace_back([func, i, nThreads, arg] { func(i, nThreads, arg); });
    for (auto &t : ts) t.join();
    return kOfxStatOK;
}
static OfxStatus hNumCPUs(unsigned int *n) {
    unsigned int hw = std::thread::hardware_concurrency();
    *n = hw ? std::min(hw, 16u) : 4u;
    return kOfxStatOK;
}
static OfxStatus hThreadIndex(unsigned int *i) { *i = 0; return kOfxStatOK; }
static int hIsSpawned() { return 0; }

static OfxMultiThreadSuiteV1 gThreadSuite = {};

static OfxStatus hMemoryAlloc(void *, size_t nBytes, void **allocatedData) {
    *allocatedData = std::malloc(nBytes ? nBytes : 1);
    return *allocatedData ? kOfxStatOK : kOfxStatErrMemory;
}
static OfxStatus hMemoryFree(void *allocatedData) {
    std::free(allocatedData);
    return kOfxStatOK;
}
static OfxMemorySuiteV1 gMemorySuite = {};

static OfxStatus hMessage(void *, const char *, const char *, const char *, ...) {
    return kOfxStatOK;
}
static OfxMessageSuiteV1 gMessageSuite = {};

static const void *hFetchSuite(OfxPropertySetHandle, const char *name, int) {
    if (!std::strcmp(name, kOfxImageEffectSuite)) return &gEffectSuite;
    if (!std::strcmp(name, kOfxPropertySuite)) return &gPropSuite;
    if (!std::strcmp(name, kOfxParameterSuite)) return &gParamSuite;
    if (!std::strcmp(name, kOfxMultiThreadSuite)) return &gThreadSuite;
    if (!std::strcmp(name, kOfxMemorySuite)) return &gMemorySuite;
    if (!std::strcmp(name, kOfxMessageSuite)) return &gMessageSuite;
    return nullptr;
}

static PropSet gHostProps;

static void initHostProps() {
    psSetStr(&gHostProps, kOfxPropType, 0, "OfxHost");
    psSetStr(&gHostProps, kOfxPropName, 0, "com.example.ofxhost");
    psSetStr(&gHostProps, kOfxPropLabel, 0, "Test Host");
    psSetInt(&gHostProps, kOfxPropAPIVersion, 0, 1);
    psSetInt(&gHostProps, kOfxPropAPIVersion, 1, 4);
    psSetInt(&gHostProps, kOfxPropVersion, 0, 1);
    psSetInt(&gHostProps, kOfxPropVersion, 1, 0);
    psSetInt(&gHostProps, kOfxPropVersion, 2, 0);
    psSetStr(&gHostProps, kOfxPropVersionLabel, 0, "1.0");
    psSetInt(&gHostProps, kOfxImageEffectHostPropIsBackground, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsOverlays, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultiResolution, 0, 1);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsTiles, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropTemporalClipAccess, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultipleClipDepths, 0, 1);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSetableFrameRate, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSetableFielding, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsStringAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsCustomInteract, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsChoiceAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsBooleanAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsCustomAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropMaxParameters, 0, 256);
    psSetInt(&gHostProps, kOfxParamHostPropMaxPages, 0, 10);
    psSetInt(&gHostProps, kOfxParamHostPropPageRowColumnCount, 0, 10);
    psSetInt(&gHostProps, kOfxParamHostPropPageRowColumnCount, 1, 10);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    psSetInt(&gHostProps, kOfxImageEffectInstancePropSequentialRender, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropRenderQualityDraft, 0, 0);
    psSetStr(&gHostProps, kOfxImageEffectHostPropNativeOrigin, 0, kOfxHostNativeOriginBottomLeft);
}

static OfxHost gHost = {nullptr, hFetchSuite};



// Generic offline OFX host runner (AC Phase 0)
#include <chrono>
static std::string jsonEscape(const std::string& s){std::string o;for(char c:s){if(c=='"'||c=='\\'){o+='\\';o+=c;}else if(c=='\n')o+="\\n";else if(c=='\r')o+="\\r";else if(c=='\t')o+="\\t";else o+=c;}return o;}
static int failJson(const std::string& m){std::fprintf(stderr,"%s\n",m.c_str());std::printf("{\"ok\": false, \"error\": \"%s\"}\n",jsonEscape(m).c_str());return 1;}
static bool readRgba32f(const std::string& p,int&w,int&h,std::vector<float>&d){FILE*f=nullptr;fopen_s(&f,p.c_str(),"rb");if(!f)return false;uint32_t hdr[3];bool ok=std::fread(hdr,4,3,f)==3&&hdr[0]==0x32334752u;if(ok){w=int(hdr[1]);h=int(hdr[2]);d.resize(size_t(w)*size_t(h)*4);ok=std::fread(d.data(),4,d.size(),f)==d.size();}std::fclose(f);return ok;}
static bool writeRgba32f(const std::string& p,int w,int h,const std::vector<float>&d){FILE*f=nullptr;fopen_s(&f,p.c_str(),"wb");if(!f)return false;uint32_t hdr[3]={0x32334752u,uint32_t(w),uint32_t(h)};bool ok=std::fwrite(hdr,4,3,f)==3&&std::fwrite(d.data(),4,d.size(),f)==d.size();std::fclose(f);return ok;}
static std::string getStrProp2(const PropSet& ps,const char*k,int i=0){const PVal*p=ps.find(k,i);return(p&&p->t==PVal::STR)?p->s:"";}
static OfxStatus renderWindow2(OfxPlugin*plug,Effect&e,int x1,int y1,int x2,int y2){PropSet inArgs,outArgs;psSetDbl(&inArgs,kOfxPropTime,0,0.0);int rw[4]={x1,y1,x2,y2};for(int i=0;i<4;++i)psSetInt(&inArgs,kOfxImageEffectPropRenderWindow,i,rw[i]);double rsv[2]={1.0,1.0};for(int i=0;i<2;++i)psSetDbl(&inArgs,kOfxImageEffectPropRenderScale,i,rsv[i]);psSetInt(&inArgs,"OfxImageEffectPropEyeToRender",0,0);psSetStr(&inArgs,"OfxImageEffectPropFieldToRender",0,kOfxImageFieldNone);psSetInt(&inArgs,"OfxImageEffectPropRenderQualityDraft",0,0);psSetInt(&inArgs,"OfxImageEffectPropSequentialRenderStatus",0,0);psSetInt(&inArgs,"OfxImageEffectPropInteractiveRenderStatus",0,0);return plug->mainEntry(kOfxImageEffectActionRender,&e,reinterpret_cast<OfxPropertySetHandle>(&inArgs),reinterpret_cast<OfxPropertySetHandle>(&outArgs));}
static void setupSuites(){
 gPropSuite.propSetString=hPropSetString;gPropSuite.propSetInt=hPropSetInt;gPropSuite.propSetDouble=hPropSetDouble;gPropSuite.propSetPointer=hPropSetPointer;gPropSuite.propSetDoubleN=hPropSetDoubleN;gPropSuite.propSetIntN=hPropSetIntN;gPropSuite.propGetString=hPropGetString;gPropSuite.propGetInt=hPropGetInt;gPropSuite.propGetDouble=hPropGetDouble;gPropSuite.propGetPointer=hPropGetPointer;gPropSuite.propGetIntN=hPropGetIntN;gPropSuite.propGetDoubleN=hPropGetDoubleN;gPropSuite.propReset=hPropReset;gPropSuite.propGetDimension=hPropGetDimension;
 gParamSuite.paramDefine=hParamDefine;gParamSuite.paramGetHandle=hParamGetHandle;gParamSuite.paramSetGetPropertySet=hParamSetGetPropertySet;gParamSuite.paramGetPropertySet=hParamGetPropertySet;gParamSuite.paramGetValueAtTime=hParamGetValueAtTime;gParamSuite.paramGetValue=hParamGetValue;gParamSuite.paramSetValue=hParamSetValue;gParamSuite.paramEditBegin=hParamEditBegin;gParamSuite.paramEditEnd=hParamEditEnd;
 gEffectSuite.getPropertySet=hGetPropertySet;gEffectSuite.getParamSet=hGetParamSet;gEffectSuite.clipDefine=hClipDefine;gEffectSuite.clipGetHandle=hClipGetHandle;gEffectSuite.clipGetPropertySet=hClipGetPropertySet;gEffectSuite.clipGetImage=hClipGetImage;gEffectSuite.clipReleaseImage=hClipReleaseImage;gEffectSuite.clipGetRegionOfDefinition=hClipGetRoD;gEffectSuite.abort=hAbort;
 gThreadSuite.multiThread=hMultiThread;gThreadSuite.multiThreadNumCPUs=hNumCPUs;gThreadSuite.multiThreadIndex=hThreadIndex;gThreadSuite.multiThreadIsSpawnedThread=hIsSpawned;
 gMemorySuite.memoryAlloc=hMemoryAlloc;gMemorySuite.memoryFree=hMemoryFree;gMessageSuite.message=hMessage;}
int main(int argc,char**argv){
 setvbuf(stdout,nullptr,_IONBF,0);SetUnhandledExceptionFilter(crashFilter);
 std::string pluginPath,inputPath,bgPath,outputPath,bitDepth="float",premul="premul";bool bench1080p=false;bool bench4k=false;std::vector<std::string> paramStrs;
 bool hasRowStride=false;int rowStride=0;bool hasOrigin=false;int originX=0,originY=0;bool hasDstSize=false;int dstW=0,dstH=0;bool hasRenderWindow=false;int rwX1=0,rwY1=0,rwX2=0,rwY2=0;bool hasDstDepth=false;std::string dstDepthStr="float";
 for(int i=1;i<argc;++i){std::string a=argv[i];auto next=[&](std::string&o)->bool{if(i+1<argc){o=argv[++i];return true;}return false;};
  if(a=="--plugin")next(pluginPath);else if(a=="--input")next(inputPath);else if(a=="--bg")next(bgPath);else if(a=="--output")next(outputPath);
  else if(a=="--param"){std::string v;if(next(v))paramStrs.push_back(v);}else if(a=="--bit-depth")next(bitDepth);else if(a=="--premul")next(premul);
  else if(a=="--bench-1080p")bench1080p=true;else if(a=="--bench-4k")bench4k=true;
  else if(a=="--row-stride"){std::string v;if(next(v)){hasRowStride=true;rowStride=std::stoi(v);}}
  else if(a=="--origin"){std::string v;if(next(v)&&std::sscanf(v.c_str(),"%d,%d",&originX,&originY)==2)hasOrigin=true;}
  else if(a=="--dst-size"){std::string v;if(next(v)&&std::sscanf(v.c_str(),"%d,%d",&dstW,&dstH)==2)hasDstSize=true;}
  else if(a=="--render-window"){std::string v;if(next(v)&&std::sscanf(v.c_str(),"%d,%d,%d,%d",&rwX1,&rwY1,&rwX2,&rwY2)==4)hasRenderWindow=true;}
  else if(a=="--dst-bit-depth"){std::string v;if(next(v)){dstDepthStr=v;hasDstDepth=true;}}
  else return failJson("unknown argument: "+a);}
 if(pluginPath.empty()||inputPath.empty()||outputPath.empty())return failJson("--plugin, --input and --output are required");
 bool isPremul=(premul!="unpremul");
 std::string ofxDepth=(bitDepth=="byte")?kOfxBitDepthByte:(bitDepth=="short"?kOfxBitDepthShort:kOfxBitDepthFloat);
 std::string dstOfxDepth=hasDstDepth?((dstDepthStr=="byte")?kOfxBitDepthByte:(dstDepthStr=="short"?kOfxBitDepthShort:kOfxBitDepthFloat)):ofxDepth;
 std::string dstDepthEffStr=(dstOfxDepth==kOfxBitDepthByte)?"byte":((dstOfxDepth==kOfxBitDepthShort)?"short":"float");
 int W=0,H=0;std::vector<float>inF;if(!readRgba32f(inputPath,W,H,inF))return failJson("failed to read input rgba32f: "+inputPath);
 int outW=hasDstSize?dstW:W,outH=hasDstSize?dstH:H;
 int srcX1=hasDstSize?0:originX,srcY1=hasDstSize?0:originY;
 int dstX1=hasDstSize?0:originX,dstY1=hasDstSize?0:originY;
 int srcX2=srcX1+W,srcY2=srcY1+H,dstX2=dstX1+outW,dstY2=dstY1+outH;
 int effRWX1=hasRenderWindow?rwX1:(hasDstSize?0:originX),effRWY1=hasRenderWindow?rwY1:(hasDstSize?0:originY);
 int effRWX2=hasRenderWindow?rwX2:(hasDstSize?W:originX+W),effRWY2=hasRenderWindow?rwY2:(hasDstSize?H:originY+H);
 int bgW=W,bgH=H;std::vector<float>bgF;bool hasBg=!bgPath.empty();if(hasBg&&!readRgba32f(bgPath,bgW,bgH,bgF))return failJson("failed to read bg rgba32f: "+bgPath);
 std::vector<unsigned char>inB,outB,bgB;std::vector<unsigned short>inS,outS,bgS;std::vector<float>outF(size_t(outW)*size_t(outH)*4,0.0f);
 auto convertIn=[&](const std::vector<float>&src,std::vector<unsigned char>&db,std::vector<unsigned short>&ds){
  if(ofxDepth==kOfxBitDepthByte){db.resize(src.size());for(size_t i=0;i<src.size();++i)db[i]=unsigned char(std::lround(std::clamp(std::isfinite(src[i])?src[i]:0.0f,0.0f,1.0f)*255.0f));}
  else if(ofxDepth==kOfxBitDepthShort){ds.resize(src.size());for(size_t i=0;i<src.size();++i)ds[i]=unsigned short(std::lround(std::clamp(std::isfinite(src[i])?src[i]:0.0f,0.0f,1.0f)*65535.0f));}};
 convertIn(inF,inB,inS);if(hasBg)convertIn(bgF,bgB,bgS);
 {size_t outElems=size_t(outW)*size_t(outH)*4;
  float sentinelF=0.123456f;
  unsigned char sentinelB=unsigned char(std::lround(std::clamp(sentinelF,0.0f,1.0f)*255.0f));
  unsigned short sentinelS=unsigned short(std::lround(std::clamp(sentinelF,0.0f,1.0f)*65535.0f));
  if(dstOfxDepth==kOfxBitDepthByte)outB.assign(outElems,hasRenderWindow?sentinelB:0);
  if(dstOfxDepth==kOfxBitDepthShort)outS.assign(outElems,hasRenderWindow?sentinelS:0);
  if(hasRenderWindow&&dstOfxDepth==kOfxBitDepthFloat)std::fill(outF.begin(),outF.end(),sentinelF);}
 initHostProps();psSetInt(&gHostProps,kOfxImageEffectPropSupportsMultipleClipDepths,0,1);
 gHost.host=reinterpret_cast<OfxPropertySetHandle>(&gHostProps);setupSuites();
 HMODULE mod=LoadLibraryA(pluginPath.c_str());if(!mod)return failJson("LoadLibrary failed for plugin: "+pluginPath);
 auto numFn=reinterpret_cast<int(*)(void)>(GetProcAddress(mod,"OfxGetNumberOfPlugins"));
 auto getFn=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(mod,"OfxGetPlugin"));
 if(!numFn||!getFn||numFn()<1)return failJson("plugin exports missing");
 OfxPlugin*plug=getFn(0);if(!plug||!plug->mainEntry)return failJson("invalid plugin");
 std::string pluginId=plug->pluginIdentifier?plug->pluginIdentifier:"";plug->setHost(&gHost);
 if(plug->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)!=kOfxStatOK)return failJson("kOfxActionLoad failed");
 Effect eff;{PropSet ctx;psSetStr(&ctx,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);
  plug->mainEntry(kOfxActionDescribe,&eff,nullptr,nullptr);
  plug->mainEntry(kOfxImageEffectActionDescribeInContext,&eff,reinterpret_cast<OfxPropertySetHandle>(&ctx),nullptr);
  psSetStr(&eff.props,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);
  psSetStr(&eff.props,kOfxPropType,0,kOfxTypeImageEffectInstance);
  psSetInt(&eff.props,kOfxImageEffectInstancePropSequentialRender,0,0);
  psSetInt(&eff.props,kOfxPropIsInteractive,0,0);
  psSetDbl(&eff.props,kOfxImageEffectPropProjectSize,0,double(W));psSetDbl(&eff.props,kOfxImageEffectPropProjectSize,1,double(H));
  psSetDbl(&eff.props,kOfxImageEffectPropProjectExtent,0,double(W));psSetDbl(&eff.props,kOfxImageEffectPropProjectExtent,1,double(H));
  psSetDbl(&eff.props,kOfxImageEffectPropProjectOffset,0,0.0);psSetDbl(&eff.props,kOfxImageEffectPropProjectOffset,1,0.0);
  psSetDbl(&eff.props,kOfxImageEffectPropProjectPixelAspectRatio,0,1.0);
  psSetDbl(&eff.props,kOfxImageEffectInstancePropEffectDuration,0,100000.0);
  psSetDbl(&eff.props,kOfxImageEffectPropFrameRate,0,24.0);
  eff.paramSet.initDefaults();}
 for(auto&ps:paramStrs){auto eq=ps.find('=');if(eq==std::string::npos)return failJson("bad --param: "+ps);
  std::string name=ps.substr(0,eq),value=ps.substr(eq+1);auto it=eff.paramSet.params.find(name);if(it==eff.paramSet.params.end())return failJson("unknown param: "+name);Param*p=it->second;
  if(p->type==kOfxParamTypeInteger||p->type==kOfxParamTypeChoice)p->ival=std::stoi(value);
  else if(p->type==kOfxParamTypeBoolean)p->ival=(value=="1"||value=="true"||value=="True")?1:0;
  else if(p->type==kOfxParamTypeRGB){double r=0,g=0,b=0;if(std::sscanf(value.c_str(),"%lf,%lf,%lf",&r,&g,&b)!=3)return failJson("bad rgb param: "+ps);p->rgb[0]=r;p->rgb[1]=g;p->rgb[2]=b;}
  else p->dval=std::stod(value);}
 plug->mainEntry(kOfxActionCreateInstance,&eff,nullptr,nullptr);
 auto setupClipEx=[&](const std::string&n,void*data,int x1,int y1,int x2,int y2,int rb,const std::string&dep,bool conn)->bool{auto it=eff.clips.find(n);if(it==eff.clips.end())return false;Clip*c=it->second;c->data=data;c->x1=x1;c->y1=y1;c->x2=x2;c->y2=y2;c->rowBytes=rb;c->premult=isPremul;c->depth=dep;c->components=kOfxImageComponentRGBA;c->connected=conn;return true;};
 void*inData=(ofxDepth==kOfxBitDepthByte)?(void*)inB.data():(ofxDepth==kOfxBitDepthShort?(void*)inS.data():(void*)inF.data());
 void*outData=(dstOfxDepth==kOfxBitDepthByte)?(void*)outB.data():(dstOfxDepth==kOfxBitDepthShort?(void*)outS.data():(void*)outF.data());
 std::vector<unsigned char>inStrideBuf,outStrideBuf;int inRB=0,outRB=0;
 auto depBpp=[&](const std::string&d)->int{return d==kOfxBitDepthByte?1:(d==kOfxBitDepthShort?2:4);};
 auto putElem=[&](unsigned char*dst,const std::string&d,float v){float cv=std::isfinite(v)?v:0.0f;float cl=std::clamp(cv,0.0f,1.0f);
  if(d==kOfxBitDepthByte)*dst=unsigned char(std::lround(cl*255.0f));
  else if(d==kOfxBitDepthShort)*reinterpret_cast<unsigned short*>(dst)=unsigned short(std::lround(cl*65535.0f));
  else*reinterpret_cast<float*>(dst)=v;};
 auto getElem=[&](const unsigned char*src,const std::string&d)->float{
  if(d==kOfxBitDepthByte)return float(*src)/255.0f;
  if(d==kOfxBitDepthShort)return float(*reinterpret_cast<const unsigned short*>(src))/65535.0f;
  return *reinterpret_cast<const float*>(src);};
 if(hasRowStride){
  {int b=depBpp(ofxDepth);int minRow=W*4*b;int ast=std::abs(rowStride);if(ast<minRow)ast=minRow;int actual=rowStride<0?-ast:ast;
   size_t total=size_t(H>0?H-1:0)*size_t(ast)+size_t(minRow);inStrideBuf.assign(total,0);
   unsigned char*base=inStrideBuf.data()+(rowStride<0?size_t(H>0?H-1:0)*size_t(ast):0);
   for(int y=0;y<H;++y)for(int x=0;x<W;++x)for(int c=0;c<4;++c){size_t idx=(size_t(y)*W+x)*4+c;putElem(base+(ptrdiff_t)y*(ptrdiff_t)actual+(size_t)(x*4+c)*b,ofxDepth,inF[idx]);}
   inData=base;inRB=actual;}
  {int b=depBpp(dstOfxDepth);int minRow=outW*4*b;int ast=std::abs(rowStride);if(ast<minRow)ast=minRow;int actual=rowStride<0?-ast:ast;
   size_t total=size_t(outH>0?outH-1:0)*size_t(ast)+size_t(minRow);outStrideBuf.assign(total,0);
   unsigned char*base=outStrideBuf.data()+(rowStride<0?size_t(outH>0?outH-1:0)*size_t(ast):0);
   if(hasRenderWindow)for(int y=0;y<outH;++y)for(int x=0;x<outW;++x)for(int c=0;c<4;++c)putElem(base+(ptrdiff_t)y*(ptrdiff_t)actual+(size_t)(x*4+c)*b,dstOfxDepth,0.123456f);
   outData=base;outRB=actual;}
 }
 if(!setupClipEx(kOfxImageEffectSimpleSourceClipName,inData,srcX1,srcY1,srcX2,srcY2,inRB,ofxDepth,true))return failJson("Source clip not defined");
 if(!setupClipEx(kOfxImageEffectOutputClipName,outData,dstX1,dstY1,dstX2,dstY2,outRB,dstOfxDepth,true))return failJson("Output clip not defined");
 if(eff.clips.count("BG")){void*bgData=hasBg?((ofxDepth==kOfxBitDepthByte)?(void*)bgB.data():(ofxDepth==kOfxBitDepthShort?(void*)bgS.data():(void*)bgF.data())):inData;setupClipEx("BG",bgData,0,0,hasBg?bgW:W,hasBg?bgH:H,0,ofxDepth,hasBg);}
 auto t0=std::chrono::steady_clock::now();OfxStatus st=renderWindow2(plug,eff,effRWX1,effRWY1,effRWX2,effRWY2);auto t1=std::chrono::steady_clock::now();
 double elapsedMs=std::chrono::duration<double,std::milli>(t1-t0).count();
 if(st!=kOfxStatOK)return failJson("render failed status "+std::to_string(int(st))+" lastCall="+g_lastCall);
 if(hasRowStride){int b=depBpp(dstOfxDepth);unsigned char*base=outStrideBuf.data()+(outRB<0?size_t(outH>0?outH-1:0)*size_t(std::abs(outRB)):0);
  for(int y=0;y<outH;++y)for(int x=0;x<outW;++x)for(int c=0;c<4;++c){size_t idx=(size_t(y)*outW+x)*4+c;outF[idx]=getElem(base+(ptrdiff_t)y*(ptrdiff_t)outRB+(size_t)(x*4+c)*b,dstOfxDepth);}}
 else if(dstOfxDepth==kOfxBitDepthByte)for(size_t i=0;i<outF.size();++i)outF[i]=float(outB[i])/255.0f;
 else if(dstOfxDepth==kOfxBitDepthShort)for(size_t i=0;i<outF.size();++i)outF[i]=float(outS[i])/65535.0f;
 double benchMs=0.0;
 if(bench1080p){const int BW=1920,BH=1080;std::vector<float>benchIn(size_t(BW)*BH*4),benchOut(size_t(BW)*BH*4,0.0f);
  for(size_t i=0;i<size_t(BW)*BH;++i){benchIn[i*4]=0.25f;benchIn[i*4+1]=0.5f;benchIn[i*4+2]=0.25f;benchIn[i*4+3]=1.0f;}
  Clip*sc=eff.clips[kOfxImageEffectSimpleSourceClipName];Clip*dc=eff.clips[kOfxImageEffectOutputClipName];
  sc->data=benchIn.data();sc->x1=0;sc->y1=0;sc->x2=BW;sc->y2=BH;sc->rowBytes=0;sc->depth=kOfxBitDepthFloat;dc->data=benchOut.data();dc->x1=0;dc->y1=0;dc->x2=BW;dc->y2=BH;dc->rowBytes=0;dc->depth=kOfxBitDepthFloat;
  if(eff.clips.count("BG")){Clip*bc=eff.clips["BG"];bc->data=benchIn.data();bc->x1=0;bc->y1=0;bc->x2=BW;bc->y2=BH;bc->rowBytes=0;bc->depth=kOfxBitDepthFloat;bc->connected=true;}
  auto b0=std::chrono::steady_clock::now();OfxStatus bst=renderWindow2(plug,eff,0,0,BW,BH);auto b1=std::chrono::steady_clock::now();
  benchMs=std::chrono::duration<double,std::milli>(b1-b0).count();if(bst!=kOfxStatOK)return failJson("bench render failed");if(benchMs<=0.0)benchMs=0.001;}
 double bench4kMs=0.0;
 if(bench4k){const int BW=3840,BH=2160;std::vector<float>benchIn(size_t(BW)*BH*4),benchOut(size_t(BW)*BH*4,0.0f);
  for(int y=0;y<BH;++y){for(int x=0;x<BW;++x){size_t idx=(size_t(y)*BW+x)*4;float r=1.0f,g=1.0f,b=1.0f;
   // flat cel regions: red rect, blue rect, green circle (bbox-checked), black bar window
   float fr=1.0f;
   if(x>=300&&x<1500&&y>=250&&y<1050){r=1.0f;g=0.0f;b=0.0f;
    int dEdge=std::min(std::min(x-300,1499-x),std::min(y-250,1049-y)); if(dEdge<3){fr=0.25f*(dEdge+1); r=fr*1.0f+(1.0f-fr)*1.0f;g=(1.0f-fr)*1.0f;b=(1.0f-fr)*1.0f;} }
   else if(x>=1900&&x<3500&&y>=250&&y<1050){r=0.0f;g=0.0f;b=1.0f;
    int dEdge=std::min(std::min(x-1900,3499-x),std::min(y-250,1049-y)); if(dEdge<3){fr=0.25f*(dEdge+1); b=fr*1.0f+(1.0f-fr)*1.0f;r=(1.0f-fr)*1.0f;g=(1.0f-fr)*1.0f;} }
   else if(x>=800&&x<=3100&&y>=1250&&y<=1950){float dx=float(x)-1950,dy=float(y)-1600;float dist=std::sqrt(dx*dx+dy*dy);
    if(dist<650.0f){r=0.0f;g=1.0f;b=0.0f; float e=650.0f-dist; if(e<3.0f){fr=e/3.0f*0.75f+0.25f; g=fr*1.0f+(1.0f-fr)*1.0f;r=(1.0f-fr)*1.0f;b=(1.0f-fr)*1.0f;}}}
   else if(y>=560&&y<600&&x>=100&&x<3740){r=0.0f;g=0.0f;b=0.0f; if(y==560||y==599){fr=0.5f;r=0.5f;g=0.5f;b=0.5f;}}
   benchIn[idx]=r;benchIn[idx+1]=g;benchIn[idx+2]=b;benchIn[idx+3]=1.0f;}}
  Clip*sc=eff.clips[kOfxImageEffectSimpleSourceClipName];Clip*dc=eff.clips[kOfxImageEffectOutputClipName];
  sc->data=benchIn.data();sc->x1=0;sc->y1=0;sc->x2=BW;sc->y2=BH;sc->rowBytes=0;sc->depth=kOfxBitDepthFloat;dc->data=benchOut.data();dc->x1=0;dc->y1=0;dc->x2=BW;dc->y2=BH;dc->rowBytes=0;dc->depth=kOfxBitDepthFloat;
  if(eff.clips.count("BG")){Clip*bc=eff.clips["BG"];bc->data=benchIn.data();bc->x1=0;bc->y1=0;bc->x2=BW;bc->y2=BH;bc->rowBytes=0;bc->depth=kOfxBitDepthFloat;bc->connected=true;}
  double times[3]={0,0,0};
  for(int run=0;run<3;++run){auto b0=std::chrono::steady_clock::now();OfxStatus bst=renderWindow2(plug,eff,0,0,BW,BH);auto b1=std::chrono::steady_clock::now();
   if(bst!=kOfxStatOK)return failJson("bench4k render failed");times[run]=std::chrono::duration<double,std::milli>(b1-b0).count();}
  double a1=times[0],a2=times[1],a3=times[2];bench4kMs=std::max(a1,std::min(a2,a3));bench4kMs=std::min(bench4kMs,std::max(a2,a3));if(bench4kMs<=0.0)bench4kMs=0.001;}
 if(!writeRgba32f(outputPath,outW,outH,outF))return failJson("failed to write output: "+outputPath);
 long long nanInf=0,alphaOOR=0,fringe=0;
 for(size_t i=0;i+3<outF.size();i+=4){for(int c=0;c<4;++c)if(!std::isfinite(outF[i+c]))++nanInf;float a=outF[i+3];
  if(std::isfinite(a)&&(a<-1e-5f||a>1.0f+1e-5f))++alphaOOR;
  if(a==0.0f&&(std::fabs(outF[i])>1e-5f||std::fabs(outF[i+1])>1e-5f||std::fabs(outF[i+2])>1e-5f))++fringe;}
 std::string label=getStrProp2(eff.props,kOfxPropLabel);std::string group=getStrProp2(eff.props,kOfxImageEffectPluginPropGrouping);
 int paramCount=int(eff.paramSet.params.size());
 plug->mainEntry(kOfxActionDestroyInstance,&eff,nullptr,nullptr);plug->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);
 std::printf("{\"ok\": true, \"pluginId\": \"%s\", \"label\": \"%s\", \"group\": \"%s\", \"paramCount\": %d, \"width\": %d, \"height\": %d, \"elapsedMs\": %.3f, \"bench1080pMs\": %.3f, \"bench4kMs\": %.3f, \"nanInfCount\": %lld, \"alphaOutOfRangeCount\": %lld, \"fringeViolationCount\": %lld, \"rowStride\": %d, \"originX\": %d, \"originY\": %d, \"dstWidth\": %d, \"dstHeight\": %d, \"renderWindow\": [%d,%d,%d,%d], \"dstBitDepth\": \"%s\"}\n",jsonEscape(pluginId).c_str(),jsonEscape(label).c_str(),jsonEscape(group).c_str(),paramCount,W,H,elapsedMs,benchMs,bench4kMs,nanInf,alphaOOR,fringe,hasRowStride?rowStride:0,originX,originY,outW,outH,effRWX1,effRWY1,effRWX2,effRWY2,jsonEscape(dstDepthEffStr).c_str());
 return 0;}
