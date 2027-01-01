// Minimal offline OFX host harness for AC DistanceGradation (Layer-2 owned; do not modify).
// Loads build\ACDistanceGradation.ofx.bundle\Contents\Win64\ACDistanceGradation.ofx,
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
    void *addr = ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionAddress : nullptr;
    HMODULE hm = nullptr;
    char mod[MAX_PATH] = "?";
    if (addr && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                   reinterpret_cast<LPCSTR>(addr), &hm) && hm) {
        GetModuleFileNameA(hm, mod, MAX_PATH);
    }
    std::fprintf(stderr, "CRASH code=0x%08lx addr=%p mod=%s info0=%llu info1=%p lastCall=%s\n",
                 ep && ep->ExceptionRecord ? ep->ExceptionRecord->ExceptionCode : 0ul, addr, mod,
                 ep && ep->ExceptionRecord ? (unsigned long long)ep->ExceptionRecord->ExceptionInformation[0] : 0ull,
                 ep && ep->ExceptionRecord ? (void *)ep->ExceptionRecord->ExceptionInformation[1] : nullptr,
                 g_lastCall);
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
    static char buf[160];
    std::snprintf(buf, sizeof(buf), "propGetPointer(%s, h=%p)", n ? n : "?", h);
    g_lastCall = buf;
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

static OfxStatus hParamSetValueAtTime(OfxParamHandle h, OfxTime, ...) {
    g_lastCall = "paramSetValueAtTime";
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
    psSetInt(&it->second->props, kOfxImageClipPropConnected, 0, it->second->connected ? 1 : 0);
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
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultipleClipDepths, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultipleClipPARs, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSetableFrameRate, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSetableFielding, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsStringAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsCustomInteract, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsChoiceAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsBooleanAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropSupportsCustomAnimation, 0, 0);
    psSetInt(&gHostProps, kOfxParamHostPropMaxParameters, 0, 100);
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

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

static int g_fails = 0;
static int g_checks = 0;

static void check(bool cond, const char *label) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::printf("  [FAIL] %s\n", label);
    } else {
        std::printf("  [PASS] %s\n", label);
    }
}

static void check_near(float actual, float expected, float tol, const char *label) {
    ++g_checks;
    if (!(std::fabs(actual - expected) <= tol)) {
        ++g_fails;
        std::printf("  [FAIL] %s: actual=%.6f expected=%.6f\n", label, actual, expected);
    } else {
        std::printf("  [PASS] %s\n", label);
    }
}

static std::string getStrProp(const PropSet &ps, const char *k, int idx = 0) {
    const PVal *p = ps.find(k, idx);
    return (p && p->t == PVal::STR) ? p->s : "";
}
static int getIntProp(const PropSet &ps, const char *k, int idx = 0) {
    const PVal *p = ps.find(k, idx);
    return (p && p->t == PVal::INT) ? p->i : -999999;
}

static void initEffect(OfxPlugin *plug, Effect &eff, const char *contextStr) {
    PropSet ctxArgs;
    psSetStr(&ctxArgs, kOfxImageEffectPropContext, 0, contextStr);
    plug->mainEntry(kOfxActionDescribe, &eff, nullptr, nullptr);
    plug->mainEntry(kOfxImageEffectActionDescribeInContext, &eff,
                    reinterpret_cast<OfxPropertySetHandle>(&ctxArgs), nullptr);
    psSetStr(&eff.props, kOfxImageEffectPropContext, 0, contextStr);
    eff.paramSet.initDefaults();
    plug->mainEntry(kOfxActionCreateInstance, &eff, nullptr, nullptr);
}

static void setParamI(Effect &eff, const char *n, int v) {
    auto it = eff.paramSet.params.find(n);
    if (it != eff.paramSet.params.end()) it->second->ival = v;
}
static void setParamD(Effect &eff, const char *n, double v) {
    auto it = eff.paramSet.params.find(n);
    if (it != eff.paramSet.params.end()) it->second->dval = v;
}
static void setParamRGB(Effect &eff, const char *n, double r, double g, double b) {
    auto it = eff.paramSet.params.find(n);
    if (it != eff.paramSet.params.end()) {
        it->second->rgb[0] = r; it->second->rgb[1] = g; it->second->rgb[2] = b;
    }
}

static OfxStatus renderWindow(OfxPlugin *plug, Effect &e, int x1, int y1, int x2, int y2) {
    PropSet inArgs, outArgs;
    psSetDbl(&inArgs, kOfxPropTime, 0, 0.0);
    int rw[4] = {x1, y1, x2, y2};
    for (int i = 0; i < 4; ++i) psSetInt(&inArgs, kOfxImageEffectPropRenderWindow, i, rw[i]);
    double rsv[2] = {1.0, 1.0};
    for (int i = 0; i < 2; ++i) psSetDbl(&inArgs, kOfxImageEffectPropRenderScale, i, rsv[i]);
    return plug->mainEntry(kOfxImageEffectActionRender, &e,
                           reinterpret_cast<OfxPropertySetHandle>(&inArgs),
                           reinterpret_cast<OfxPropertySetHandle>(&outArgs));
}

// Premultiplied float RGBA input from alpha mask (0/1) and straight rgb.
static std::vector<float> makeInput(const std::vector<float> &alpha, const std::vector<float> &rgb) {
    std::vector<float> src(alpha.size() * 4, 0.0f);
    for (size_t i = 0; i < alpha.size(); ++i) {
        const float a = alpha[i];
        src[i * 4 + 0] = rgb[i * 3 + 0] * a;
        src[i * 4 + 1] = rgb[i * 3 + 1] * a;
        src[i * 4 + 2] = rgb[i * 3 + 2] * a;
        src[i * 4 + 3] = a;
    }
    return src;
}

static void setupClips(Effect &eff, std::vector<float> &src, std::vector<float> &dst, int W, int H) {
    Clip *sc = eff.clips[kOfxImageEffectSimpleSourceClipName];
    Clip *dc = eff.clips[kOfxImageEffectOutputClipName];
    sc->data = src.data(); sc->x1 = 0; sc->y1 = 0; sc->x2 = W; sc->y2 = H; sc->rowBytes = 0;
    sc->premult = true; sc->depth = kOfxBitDepthFloat; sc->components = kOfxImageComponentRGBA;
    dc->data = dst.data(); dc->x1 = 0; dc->y1 = 0; dc->x2 = W; dc->y2 = H; dc->rowBytes = 0;
    dc->premult = true; dc->depth = kOfxBitDepthFloat; dc->components = kOfxImageComponentRGBA;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    SetUnhandledExceptionFilter(crashFilter);
    initHostProps();
    gHost.host = reinterpret_cast<OfxPropertySetHandle>(&gHostProps);
    gPropSuite.propSetString = hPropSetString;
    gPropSuite.propSetInt = hPropSetInt;
    gPropSuite.propSetDouble = hPropSetDouble;
    gPropSuite.propSetPointer = hPropSetPointer;
    gPropSuite.propSetDoubleN = hPropSetDoubleN;
    gPropSuite.propSetIntN = hPropSetIntN;
    gPropSuite.propGetString = hPropGetString;
    gPropSuite.propGetInt = hPropGetInt;
    gPropSuite.propGetDouble = hPropGetDouble;
    gPropSuite.propGetPointer = hPropGetPointer;
    gPropSuite.propGetIntN = hPropGetIntN;
    gPropSuite.propGetDoubleN = hPropGetDoubleN;
    gPropSuite.propReset = hPropReset;
    gPropSuite.propGetDimension = hPropGetDimension;

    gParamSuite.paramDefine = hParamDefine;
    gParamSuite.paramGetHandle = hParamGetHandle;
    gParamSuite.paramSetGetPropertySet = hParamSetGetPropertySet;
    gParamSuite.paramGetPropertySet = hParamGetPropertySet;
    gParamSuite.paramGetValue = hParamGetValue;
    gParamSuite.paramGetValueAtTime = hParamGetValueAtTime;
    gParamSuite.paramSetValue = hParamSetValue;
    gParamSuite.paramSetValueAtTime = hParamSetValueAtTime;
    gParamSuite.paramEditBegin = hParamEditBegin;
    gParamSuite.paramEditEnd = hParamEditEnd;

    gEffectSuite.getPropertySet = hGetPropertySet;
    gEffectSuite.getParamSet = hGetParamSet;
    gEffectSuite.clipDefine = hClipDefine;
    gEffectSuite.clipGetHandle = hClipGetHandle;
    gEffectSuite.clipGetPropertySet = hClipGetPropertySet;
    gEffectSuite.clipGetImage = hClipGetImage;
    gEffectSuite.clipReleaseImage = hClipReleaseImage;
    gEffectSuite.clipGetRegionOfDefinition = hClipGetRoD;
    gEffectSuite.abort = hAbort;

    gThreadSuite.multiThread = hMultiThread;
    gThreadSuite.multiThreadNumCPUs = hNumCPUs;
    gThreadSuite.multiThreadIndex = hThreadIndex;
    gThreadSuite.multiThreadIsSpawnedThread = hIsSpawned;

    gMemorySuite.memoryAlloc = hMemoryAlloc;
    gMemorySuite.memoryFree = hMemoryFree;
    gMessageSuite.message = hMessage;

    const char *pluginPath = "build\\ACDistanceGradation.ofx.bundle\\Contents\\Win64\\ACDistanceGradation.ofx";
    HMODULE mod = LoadLibraryA(pluginPath);
    if (!mod) {
        std::printf("FAIL: LoadLibrary(%s) err=%lu\n", pluginPath, GetLastError());
        return 1;
    }
    auto numFn = reinterpret_cast<int (*)(void)>(GetProcAddress(mod, "OfxGetNumberOfPlugins"));
    auto getFn = reinterpret_cast<OfxPlugin *(*)(int)>(GetProcAddress(mod, "OfxGetPlugin"));
    check(numFn && getFn && numFn() == 1, "OFX exports (1 plugin)");
    if (!numFn || !getFn || numFn() != 1) return 1;
    OfxPlugin *plug = getFn(0);
    check(plug && plug->mainEntry, "OfxPlugin struct");
    if (!plug || !plug->mainEntry) return 1;
    plug->setHost(&gHost);

    std::printf("=== 1. Metadata & Lifecycle ===\n");
    check(std::strcmp(plug->pluginIdentifier, "com.46slv.ac.distancegradation") == 0, "pluginIdentifier");
    const OfxStatus loadStatus = plug->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr);
    check(loadStatus == kOfxStatOK, "kOfxActionLoad");
    if (loadStatus != kOfxStatOK) {
        std::printf("OFX HOST TESTS FAILED: kOfxActionLoad failed (%d)\n", static_cast<int>(loadStatus));
        return 1;
    }

    Effect effFilter, effGeneral;
    initEffect(plug, effFilter, kOfxImageEffectContextFilter);
    initEffect(plug, effGeneral, kOfxImageEffectContextGeneral);

    check(getStrProp(effFilter.props, kOfxPropLabel) == "AC DistanceGradation", "label");
    check(getStrProp(effFilter.props, kOfxImageEffectPluginPropGrouping) == "AC", "grouping");
    check(getStrProp(effFilter.props, kOfxImageEffectPropSupportedContexts, 0) == kOfxImageEffectContextFilter,
          "supports Filter context");
    check(getStrProp(effFilter.props, kOfxImageEffectPropSupportedContexts, 1) == kOfxImageEffectContextGeneral,
          "supports General context");
    bool hasFloat = false, hasShort = false, hasByte = false;
    for (int i = 0; i < 4; ++i) {
        std::string d = getStrProp(effFilter.props, kOfxImageEffectPropSupportedPixelDepths, i);
        if (d == kOfxBitDepthFloat) hasFloat = true;
        if (d == kOfxBitDepthShort) hasShort = true;
        if (d == kOfxBitDepthByte) hasByte = true;
    }
    check(hasFloat && hasShort && hasByte, "supports Float/Short/Byte depths");
    check(getIntProp(effFilter.props, kOfxImageEffectPropSupportsTiles) == 0, "SupportsTiles = 0");
    check(getStrProp(effFilter.props, kOfxImageEffectPluginRenderThreadSafety) == kOfxImageEffectRenderFullySafe,
          "RenderThreadSafety = FullySafe");
    check(effGeneral.clips.count(kOfxImageEffectSimpleSourceClipName) == 1, "Source clip defined");
    check(effGeneral.clips.count(kOfxImageEffectOutputClipName) == 1, "Output clip defined");

    std::printf("=== 2. Parameters (13) ===\n");
    struct ParamExpect {
        const char *name;
        const char *type;
        int ival;
        double dval;
        double rgb[3];
    };
    const ParamExpect expected[] = {
        {"invert", kOfxParamTypeBoolean, 0, 0, {0, 0, 0}},
        {"inOut", kOfxParamTypeChoice, 0, 0, {0, 0, 0}},
        {"insideThreshold", kOfxParamTypeInteger, 128, 0, {0, 0, 0}},
        {"outsideThreshold", kOfxParamTypeInteger, 128, 0, {0, 0, 0}},
        {"renderMode", kOfxParamTypeChoice, 0, 0, {0, 0, 0}},
        {"useBgColor", kOfxParamTypeBoolean, 0, 0, {0, 0, 0}},
        {"gradColor", kOfxParamTypeRGB, 0, 0, {1, 0, 0}},
        {"bgColor", kOfxParamTypeRGB, 0, 0, {0, 0, 0}},
        {"interpMode", kOfxParamTypeChoice, 1, 0, {0, 0, 0}},
        {"power", kOfxParamTypeDouble, 0, 1.0, {0, 0, 0}},
        {"blurMode", kOfxParamTypeChoice, 0, 0, {0, 0, 0}},
        {"blurSize", kOfxParamTypeInteger, 0, 0, {0, 0, 0}},
        {"usePadding", kOfxParamTypeBoolean, 0, 0, {0, 0, 0}},
    };
    for (const auto &e : expected) {
        auto it = effGeneral.paramSet.params.find(e.name);
        bool ok = it != effGeneral.paramSet.params.end();
        if (ok) {
            Param *p = it->second;
            ok = (p->type == e.type);
            if (ok && (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean))
                ok = (p->ival == e.ival);
            if (ok && p->type == kOfxParamTypeDouble) ok = (std::fabs(p->dval - e.dval) < 1e-9);
            if (ok && p->type == kOfxParamTypeRGB) {
                ok = (std::fabs(p->rgb[0] - e.rgb[0]) < 1e-9 &&
                      std::fabs(p->rgb[1] - e.rgb[1]) < 1e-9 &&
                      std::fabs(p->rgb[2] - e.rgb[2]) < 1e-9);
            }
        }
        char label[128];
        std::snprintf(label, sizeof(label), "param %s (%s, default)", e.name, e.type);
        check(ok, label);
    }
    {
        auto it = effGeneral.paramSet.params.find("inOut");
        bool ok = it != effGeneral.paramSet.params.end();
        if (ok) {
            const PropSet &ps = it->second->props;
            ok = getStrProp(ps, kOfxParamPropChoiceOption, 0) == "Inside" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 1) == "Outside" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 2) == "Both";
        }
        check(ok, "inOut choices Inside/Outside/Both");
    }
    {
        auto it = effGeneral.paramSet.params.find("interpMode");
        bool ok = it != effGeneral.paramSet.params.end();
        if (ok) {
            const PropSet &ps = it->second->props;
            ok = getStrProp(ps, kOfxParamPropChoiceOption, 0) == "Constant" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 1) == "Linear" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 2) == "Sphere" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 3) == "Power";
        }
        check(ok, "interpMode choices Constant/Linear/Sphere/Power");
    }
    {
        auto it = effGeneral.paramSet.params.find("blurMode");
        bool ok = it != effGeneral.paramSet.params.end();
        if (ok) {
            const PropSet &ps = it->second->props;
            ok = getStrProp(ps, kOfxParamPropChoiceOption, 0) == "No Blur" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 1) == "Blur No Scale" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 2) == "Blur";
        }
        check(ok, "blurMode choices No Blur/Blur No Scale/Blur");
    }
    {
        auto it = effGeneral.paramSet.params.find("renderMode");
        bool ok = it != effGeneral.paramSet.params.end();
        if (ok) {
            const PropSet &ps = it->second->props;
            ok = getStrProp(ps, kOfxParamPropChoiceOption, 0) == "RGB" &&
                 getStrProp(ps, kOfxParamPropChoiceOption, 1) == "Layer";
        }
        check(ok, "renderMode choices RGB/Layer");
    }

    std::printf("=== 3. Render: float RGBA ===\n");
    const std::vector<float> m7 = {0, 0, 1, 1, 1, 0, 0};
    const std::vector<float> rgb0(7 * 3, 0.0f);
    {
        std::vector<float> src = makeInput(m7, rgb0);
        std::vector<float> dst(7 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 7, 1);
        check(renderWindow(plug, effGeneral, 0, 0, 7, 1) == kOfxStatOK, "render inside linear");
        check_near(dst[2 * 4 + 3], 0.5f, 1e-4f, "inside linear px2 alpha=0.5");
        check_near(dst[2 * 4 + 0], 0.5f, 1e-4f, "inside linear px2 red=0.5");
        check_near(dst[3 * 4 + 3], 0.0f, 1e-4f, "inside linear px3 alpha=0");
        check_near(dst[0 * 4 + 3], 0.0f, 1e-4f, "inside linear px0 alpha=0");
    }
    {
        setParamI(effGeneral, "invert", 1);
        std::vector<float> src = makeInput(m7, rgb0);
        std::vector<float> dst(7 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 7, 1);
        check(renderWindow(plug, effGeneral, 0, 0, 7, 1) == kOfxStatOK, "render invert");
        check_near(dst[2 * 4 + 3], 0.5f, 1e-4f, "invert px2 alpha=0.5");
        check_near(dst[3 * 4 + 3], 1.0f, 1e-4f, "invert px3 alpha=1");
        setParamI(effGeneral, "invert", 0);
    }
    {
        setParamI(effGeneral, "inOut", 1);
        std::vector<float> src = makeInput(m7, rgb0);
        std::vector<float> dst(7 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 7, 1);
        check(renderWindow(plug, effGeneral, 0, 0, 7, 1) == kOfxStatOK, "render outside");
        check_near(dst[1 * 4 + 3], 0.5f, 1e-4f, "outside px1 alpha=0.5");
        check_near(dst[2 * 4 + 3], 0.0f, 1e-4f, "outside px2 alpha=0");
        setParamI(effGeneral, "inOut", 0);
    }
    {
        setParamI(effGeneral, "inOut", 2);
        setParamI(effGeneral, "useBgColor", 1);
        setParamRGB(effGeneral, "gradColor", 1.0, 0.0, 0.0);
        setParamRGB(effGeneral, "bgColor", 0.0, 0.0, 1.0);
        std::vector<float> src = makeInput(m7, rgb0);
        std::vector<float> dst(7 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 7, 1);
        check(renderWindow(plug, effGeneral, 0, 0, 7, 1) == kOfxStatOK, "render both + bg");
        check_near(dst[0 * 4 + 3], 1.0f, 1e-4f, "both+bg px0 alpha=1");
        check_near(dst[0 * 4 + 2], 1.0f, 1e-4f, "both+bg px0 blue=1");
        check_near(dst[1 * 4 + 0], 0.5f, 1e-4f, "both+bg px1 red=0.5");
        check_near(dst[1 * 4 + 2], 0.5f, 1e-4f, "both+bg px1 blue=0.5");
        setParamI(effGeneral, "inOut", 0);
        setParamI(effGeneral, "useBgColor", 0);
        setParamRGB(effGeneral, "bgColor", 0.0, 0.0, 0.0);
    }
    {
        setParamI(effGeneral, "renderMode", 1);
        std::vector<float> rgb(7 * 3, 0.0f);
        for (int i = 2; i <= 4; ++i) {
            rgb[i * 3 + 0] = 0.2f; rgb[i * 3 + 1] = 0.4f; rgb[i * 3 + 2] = 0.6f;
        }
        std::vector<float> src = makeInput(m7, rgb);
        std::vector<float> dst(7 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 7, 1);
        check(renderWindow(plug, effGeneral, 0, 0, 7, 1) == kOfxStatOK, "render layer no bg");
        check_near(dst[2 * 4 + 3], 0.5f, 1e-4f, "layer px2 alpha=0.5");
        check_near(dst[2 * 4 + 0], 0.1f, 1e-4f, "layer px2 red=0.1");
        check_near(dst[2 * 4 + 1], 0.2f, 1e-4f, "layer px2 green=0.2");
        check_near(dst[2 * 4 + 2], 0.3f, 1e-4f, "layer px2 blue=0.3");
        setParamI(effGeneral, "renderMode", 0);
    }
    {
        setParamI(effGeneral, "blurMode", 1);
        setParamI(effGeneral, "blurSize", 1);
        const std::vector<float> m5 = {0, 1, 1, 1, 0};
        const std::vector<float> rgb5(5 * 3, 0.0f);
        std::vector<float> src = makeInput(m5, rgb5);
        std::vector<float> dst(5 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 5, 1);
        check(renderWindow(plug, effGeneral, 0, 0, 5, 1) == kOfxStatOK, "render box blur");
        check_near(dst[2 * 4 + 3], 0.3333333f, 1e-4f, "box blur px2 alpha=0.3333");
        check_near(dst[1 * 4 + 3], 0.5f, 1e-4f, "box blur px1 alpha=0.5");
        setParamI(effGeneral, "blurMode", 0);
        setParamI(effGeneral, "blurSize", 0);
    }
    {
        // Use Padding: 3x3 all-inside mask gets transparent border on all sides.
        // Border pixels are distance 1 from the padded 0s, center distance 2;
        // raw_max=2 -> X={0.5 border, 1 center}; invert=false -> X2={0.5 border, 0 center}.
        setParamI(effGeneral, "usePadding", 1);
        const std::vector<float> m9 = {1, 1, 1, 1, 1, 1, 1, 1, 1};
        const std::vector<float> rgb9(9 * 3, 0.0f);
        std::vector<float> src = makeInput(m9, rgb9);
        std::vector<float> dst(9 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 3, 3);
        check(renderWindow(plug, effGeneral, 0, 0, 3, 3) == kOfxStatOK, "render padding");
        check_near(dst[0 * 4 + 3], 0.5f, 1e-4f, "padding px0 alpha=0.5");
        check_near(dst[4 * 4 + 3], 0.0f, 1e-4f, "padding center alpha=0");
        check_near(dst[8 * 4 + 3], 0.5f, 1e-4f, "padding px8 alpha=0.5");
        setParamI(effGeneral, "usePadding", 0);
    }
    {
        // 2D Euclidean: cross mask in 5x5.
        std::vector<float> alpha(25, 0.0f);
        alpha[2 * 5 + 2] = 1.0f; alpha[2 * 5 + 1] = 1.0f; alpha[2 * 5 + 3] = 1.0f;
        alpha[1 * 5 + 2] = 1.0f; alpha[3 * 5 + 2] = 1.0f;
        const std::vector<float> rgb25(25 * 3, 0.0f);
        std::vector<float> src = makeInput(alpha, rgb25);
        std::vector<float> dst(25 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 5, 5);
        check(renderWindow(plug, effGeneral, 0, 0, 5, 5) == kOfxStatOK, "render 2D cross");
        check_near(dst[(2 * 5 + 1) * 4 + 3], 0.2928932f, 1e-4f, "2D euclidean arm alpha=0.2929");
        check_near(dst[(2 * 5 + 2) * 4 + 3], 0.0f, 1e-4f, "2D euclidean center alpha=0");
    }
    {
        // Partial render window: only requested region written.
        std::vector<float> src = makeInput(m7, rgb0);
        std::vector<float> dst(7 * 4, -1.0f);
        setupClips(effGeneral, src, dst, 7, 1);
        check(renderWindow(plug, effGeneral, 2, 0, 5, 1) == kOfxStatOK, "render partial window");
        check_near(dst[0 * 4 + 3], -1.0f, 1e-6f, "partial window leaves px0 untouched");
        check_near(dst[2 * 4 + 3], 0.5f, 1e-4f, "partial window writes px2");
    }

    std::printf("=== 4. Render: byte RGBA ===\n");
    {
        std::vector<uint8_t> src(7 * 4, 0);
        for (int i = 0; i < 7; ++i) src[i * 4 + 3] = static_cast<uint8_t>(m7[i] * 255.0f);
        std::vector<uint8_t> dst(7 * 4, 0);
        Clip *sc = effGeneral.clips[kOfxImageEffectSimpleSourceClipName];
        Clip *dc = effGeneral.clips[kOfxImageEffectOutputClipName];
        sc->data = src.data(); sc->x1 = 0; sc->y1 = 0; sc->x2 = 7; sc->y2 = 1; sc->rowBytes = 0;
        sc->premult = true; sc->depth = kOfxBitDepthByte; sc->components = kOfxImageComponentRGBA;
        dc->data = dst.data(); dc->x1 = 0; dc->y1 = 0; dc->x2 = 7; dc->y2 = 1; dc->rowBytes = 0;
        dc->premult = true; dc->depth = kOfxBitDepthByte; dc->components = kOfxImageComponentRGBA;
        check(renderWindow(plug, effGeneral, 0, 0, 7, 1) == kOfxStatOK, "render byte");
        int a2 = dst[2 * 4 + 3];
        check(std::abs(a2 - 128) <= 1, "byte px2 alpha ~= 128");
        int r2 = dst[2 * 4 + 0];
        check(std::abs(r2 - 128) <= 1, "byte px2 red ~= 128");
        check(dst[3 * 4 + 3] == 0, "byte px3 alpha == 0");
    }

    plug->mainEntry(kOfxActionDestroyInstance, &effFilter, nullptr, nullptr);
    plug->mainEntry(kOfxActionDestroyInstance, &effGeneral, nullptr, nullptr);
    plug->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);

    if (g_fails == 0) {
        std::printf("ALL OFX HOST TESTS PASSED (%d/%d)\n", g_checks, g_checks);
        return 0;
    }
    std::printf("OFX HOST TESTS FAILED: %d failures out of %d checks\n", g_fails, g_checks);
    return 1;
}
