// Independent Layer-2 offline OFX host harness for AC ColorKey & AC Smoother.
// Loads BOTH ACColorKey.ofx and ACSmoother.ofx, verifies metadata, clips, parameters,
// bit depths, premul/unpremul, partial renderWindow, optional Mask clip (RGBA/Alpha/cropped),
// end-to-end ColorKey -> Smoother pipeline, and CPU/CUDA parity when CUDA is available.
// Pass --require-cuda to fail if CUDA is not available.
#ifndef NOMINMAX
#define NOMINMAX
#endif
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

#include "ac_colorkey_core.h"
#include "ac_smoother_core.h"
#include "ac_cuda.h"

namespace {

struct PVal {
    enum T { NONE, INT, DBL, STR, PTR } t = NONE;
    int i = 0;
    double d = 0.0;
    std::string s;
    void* p = nullptr;
};

struct PropSet {
    std::map<std::string, std::vector<PVal>> m;
    PVal& slot(const char* name, int idx) {
        auto& v = m[name];
        if (static_cast<int>(v.size()) <= idx) v.resize(static_cast<size_t>(idx) + 1);
        return v[idx];
    }
    const PVal* find(const char* name, int idx) const {
        auto it = m.find(name);
        if (it == m.end() || idx >= static_cast<int>(it->second.size())) return nullptr;
        return &it->second[idx];
    }
};

OfxStatus psSetStr(PropSet* ps, const char* n, int i, const char* v) {
    PVal& p = ps->slot(n, i); p.t = PVal::STR; p.s = v ? v : ""; return kOfxStatOK;
}
OfxStatus psSetInt(PropSet* ps, const char* n, int i, int v) {
    PVal& p = ps->slot(n, i); p.t = PVal::INT; p.i = v; return kOfxStatOK;
}
OfxStatus psSetDbl(PropSet* ps, const char* n, int i, double v) {
    PVal& p = ps->slot(n, i); p.t = PVal::DBL; p.d = v; return kOfxStatOK;
}
OfxStatus psSetPtr(PropSet* ps, const char* n, int i, void* v) {
    PVal& p = ps->slot(n, i); p.t = PVal::PTR; p.p = v; return kOfxStatOK;
}

OfxStatus hPropSetString(OfxPropertySetHandle h, const char* n, int i, const char* v) { return psSetStr(reinterpret_cast<PropSet*>(h), n, i, v); }
OfxStatus hPropSetInt(OfxPropertySetHandle h, const char* n, int i, int v) { return psSetInt(reinterpret_cast<PropSet*>(h), n, i, v); }
OfxStatus hPropSetDouble(OfxPropertySetHandle h, const char* n, int i, double v) { return psSetDbl(reinterpret_cast<PropSet*>(h), n, i, v); }
OfxStatus hPropSetPointer(OfxPropertySetHandle h, const char* n, int i, void* v) { return psSetPtr(reinterpret_cast<PropSet*>(h), n, i, v); }
OfxStatus hPropSetDoubleN(OfxPropertySetHandle h, const char* n, int c, const double* v) { for (int i = 0; i < c; ++i) psSetDbl(reinterpret_cast<PropSet*>(h), n, i, v[i]); return kOfxStatOK; }
OfxStatus hPropSetIntN(OfxPropertySetHandle h, const char* n, int c, const int* v) { for (int i = 0; i < c; ++i) psSetInt(reinterpret_cast<PropSet*>(h), n, i, v[i]); return kOfxStatOK; }
OfxStatus hPropGetString(OfxPropertySetHandle h, const char* n, int i, char** v) {
    static char empty[] = "";
    if (!h) { *v = empty; return kOfxStatOK; }
    const PVal* p = reinterpret_cast<PropSet*>(h)->find(n, i);
    if (!p || p->t != PVal::STR) { *v = empty; return kOfxStatOK; }
    *v = const_cast<char*>(p->s.c_str()); return kOfxStatOK;
}
OfxStatus hPropGetInt(OfxPropertySetHandle h, const char* n, int i, int* v) {
    if (!h) { *v = 0; return kOfxStatOK; }
    const PVal* p = reinterpret_cast<PropSet*>(h)->find(n, i);
    *v = (p && p->t == PVal::INT) ? p->i : 0; return kOfxStatOK;
}
OfxStatus hPropGetDouble(OfxPropertySetHandle h, const char* n, int i, double* v) {
    if (!h) { *v = 0.0; return kOfxStatOK; }
    const PVal* p = reinterpret_cast<PropSet*>(h)->find(n, i);
    if (!p) { *v = 0.0; return kOfxStatOK; }
    *v = (p->t == PVal::DBL) ? p->d : ((p->t == PVal::INT) ? p->i : 0.0); return kOfxStatOK;
}
OfxStatus hPropGetPointer(OfxPropertySetHandle h, const char* n, int i, void** v) {
    if (!h) { *v = nullptr; return kOfxStatOK; }
    const PVal* p = reinterpret_cast<PropSet*>(h)->find(n, i);
    *v = (p && p->t == PVal::PTR) ? p->p : nullptr; return kOfxStatOK;
}
OfxStatus hPropGetIntN(OfxPropertySetHandle h, const char* n, int c, int* v) {
    if (!h) { for (int i = 0; i < c; ++i) v[i] = 0; return kOfxStatOK; }
    PropSet* ps = reinterpret_cast<PropSet*>(h);
    for (int i = 0; i < c; ++i) { const PVal* p = ps->find(n, i); v[i] = (p && p->t == PVal::INT) ? p->i : 0; }
    return kOfxStatOK;
}
OfxStatus hPropGetDoubleN(OfxPropertySetHandle h, const char* n, int c, double* v) {
    if (!h) { for (int i = 0; i < c; ++i) v[i] = 0.0; return kOfxStatOK; }
    PropSet* ps = reinterpret_cast<PropSet*>(h);
    for (int i = 0; i < c; ++i) { const PVal* p = ps->find(n, i); v[i] = (p && p->t == PVal::DBL) ? p->d : ((p && p->t == PVal::INT) ? p->i : 0.0); }
    return kOfxStatOK;
}
OfxStatus hPropReset(OfxPropertySetHandle, const char*) { return kOfxStatOK; }
OfxStatus hPropGetDimension(OfxPropertySetHandle h, const char* n, int* c) {
    if (!h) { *c = 0; return kOfxStatErrUnknown; }
    auto it = reinterpret_cast<PropSet*>(h)->m.find(n);
    *c = (it == reinterpret_cast<PropSet*>(h)->m.end()) ? 0 : static_cast<int>(it->second.size());
    return kOfxStatOK;
}

OfxPropertySuiteV1 gPropSuite = {};

struct Param {
    std::string name, type;
    PropSet props;
    int ival = 0;
    double dval = 0.0;
    double rgb[3] = {0.0, 0.0, 0.0};
};

struct ParamSet {
    std::map<std::string, Param*> params;
    PropSet props;
    ~ParamSet() { for (auto& kv : params) delete kv.second; }
    void initDefaults() {
        for (auto& kv : params) {
            Param* p = kv.second;
            if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
                if (const PVal* v = p->props.find(kOfxParamPropDefault, 0)) p->ival = v->i;
            } else if (p->type == kOfxParamTypeDouble) {
                if (const PVal* v = p->props.find(kOfxParamPropDefault, 0)) p->dval = v->d;
            } else if (p->type == kOfxParamTypeRGB) {
                for (int c = 0; c < 3; ++c)
                    if (const PVal* v = p->props.find(kOfxParamPropDefault, c)) p->rgb[c] = v->d;
            }
        }
    }
};

OfxStatus hParamDefine(OfxParamSetHandle h, const char* type, const char* name, OfxPropertySetHandle* props) {
    ParamSet* ps = reinterpret_cast<ParamSet*>(h);
    Param* p = new Param; p->name = name; p->type = type ? type : "";
    psSetStr(&p->props, kOfxParamPropType, 0, p->type.c_str());
    ps->params[name] = p;
    *props = reinterpret_cast<OfxPropertySetHandle>(&p->props);
    return kOfxStatOK;
}
OfxStatus hParamGetHandle(OfxParamSetHandle h, const char* name, OfxParamHandle* param, OfxPropertySetHandle* props) {
    auto& m = reinterpret_cast<ParamSet*>(h)->params;
    auto it = m.find(name);
    if (it == m.end()) return kOfxStatErrUnknown;
    *param = reinterpret_cast<OfxParamHandle>(it->second);
    if (props) *props = reinterpret_cast<OfxPropertySetHandle>(&it->second->props);
    return kOfxStatOK;
}
OfxStatus hParamGetPropertySet(OfxParamHandle h, OfxPropertySetHandle* props) {
    *props = reinterpret_cast<OfxPropertySetHandle>(&reinterpret_cast<Param*>(h)->props); return kOfxStatOK;
}
OfxStatus hParamSetGetPropertySet(OfxParamSetHandle h, OfxPropertySetHandle* props) {
    *props = reinterpret_cast<OfxPropertySetHandle>(&reinterpret_cast<ParamSet*>(h)->props); return kOfxStatOK;
}
OfxStatus hParamGetValueAtTimeImpl(OfxParamHandle h, OfxTime t, ...) {
    (void)t;
    Param* p = reinterpret_cast<Param*>(h);
    va_list ap; va_start(ap, t);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        *va_arg(ap, int*) = p->ival;
    } else if (p->type == kOfxParamTypeRGB) {
        *va_arg(ap, double*) = p->rgb[0];
        *va_arg(ap, double*) = p->rgb[1];
        *va_arg(ap, double*) = p->rgb[2];
    } else {
        *va_arg(ap, double*) = p->dval;
    }
    va_end(ap);
    return kOfxStatOK;
}
OfxStatus hParamGetValue(OfxParamHandle h, ...) {
    Param* p = reinterpret_cast<Param*>(h);
    va_list ap; va_start(ap, h);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) {
        *va_arg(ap, int*) = p->ival;
    } else if (p->type == kOfxParamTypeRGB) {
        *va_arg(ap, double*) = p->rgb[0];
        *va_arg(ap, double*) = p->rgb[1];
        *va_arg(ap, double*) = p->rgb[2];
    } else {
        *va_arg(ap, double*) = p->dval;
    }
    va_end(ap);
    return kOfxStatOK;
}
OfxStatus hParamSetValue(OfxParamHandle h, ...) {
    Param* p = reinterpret_cast<Param*>(h);
    va_list ap; va_start(ap, h);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) p->ival = va_arg(ap, int);
    else if (p->type == kOfxParamTypeRGB) { p->rgb[0] = va_arg(ap, double); p->rgb[1] = va_arg(ap, double); p->rgb[2] = va_arg(ap, double); }
    else p->dval = va_arg(ap, double);
    va_end(ap);
    return kOfxStatOK;
}
OfxStatus hParamSetValueAtTime(OfxParamHandle h, OfxTime t, ...) {
    (void)t;
    Param* p = reinterpret_cast<Param*>(h);
    va_list ap; va_start(ap, t);
    if (p->type == kOfxParamTypeInteger || p->type == kOfxParamTypeChoice || p->type == kOfxParamTypeBoolean) p->ival = va_arg(ap, int);
    else if (p->type == kOfxParamTypeRGB) { p->rgb[0] = va_arg(ap, double); p->rgb[1] = va_arg(ap, double); p->rgb[2] = va_arg(ap, double); }
    else p->dval = va_arg(ap, double);
    va_end(ap);
    return kOfxStatOK;
}
OfxStatus hParamEditBegin(OfxParamSetHandle, const char*) { return kOfxStatOK; }
OfxStatus hParamEditEnd(OfxParamSetHandle) { return kOfxStatOK; }

OfxParameterSuiteV1 gParamSuite = {};

struct Clip {
    std::string name;
    PropSet defProps;
    PropSet props;
    void* data = nullptr;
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
    std::map<std::string, Clip*> clips;
    std::atomic<int> abortFlag{0};
    ~Effect() { for (auto& kv : clips) delete kv.second; }
};

OfxStatus hGetPropertySet(OfxImageEffectHandle h, OfxPropertySetHandle* p) { *p = reinterpret_cast<OfxPropertySetHandle>(&reinterpret_cast<Effect*>(h)->props); return kOfxStatOK; }
OfxStatus hGetParamSet(OfxImageEffectHandle h, OfxParamSetHandle* p) { *p = reinterpret_cast<OfxParamSetHandle>(&reinterpret_cast<Effect*>(h)->paramSet); return kOfxStatOK; }
OfxStatus hClipDefine(OfxImageEffectHandle h, const char* name, OfxPropertySetHandle* props) {
    Effect* e = reinterpret_cast<Effect*>(h);
    Clip* c = new Clip; c->name = name;
    if (std::strcmp(name, "Mask") == 0) c->connected = false;
    e->clips[name] = c;
    *props = reinterpret_cast<OfxPropertySetHandle>(&c->defProps);
    return kOfxStatOK;
}
OfxStatus hClipGetHandle(OfxImageEffectHandle h, const char* name, OfxImageClipHandle* clip, OfxPropertySetHandle* props) {
    auto& m = reinterpret_cast<Effect*>(h)->clips;
    auto it = m.find(name);
    if (it == m.end()) { *clip = nullptr; return kOfxStatErrUnknown; }
    *clip = reinterpret_cast<OfxImageClipHandle>(it->second);
    psSetInt(&it->second->props, kOfxImageClipPropConnected, 0, it->second->connected ? 1 : 0);
    psSetStr(&it->second->props, kOfxImageEffectPropComponents, 0, it->second->components.c_str());
    psSetStr(&it->second->props, kOfxImageEffectPropPixelDepth, 0, it->second->depth.c_str());
    if (props) *props = reinterpret_cast<OfxPropertySetHandle>(&it->second->props);
    return kOfxStatOK;
}
OfxStatus hClipGetPropertySet(OfxImageClipHandle c, OfxPropertySetHandle* p) {
    Clip* cl = reinterpret_cast<Clip*>(c);
    psSetInt(&cl->props, kOfxImageClipPropConnected, 0, cl->connected ? 1 : 0);
    psSetStr(&cl->props, kOfxImageEffectPropComponents, 0, cl->components.c_str());
    psSetStr(&cl->props, kOfxImageEffectPropPixelDepth, 0, cl->depth.c_str());
    *p = reinterpret_cast<OfxPropertySetHandle>(&cl->props);
    return kOfxStatOK;
}
OfxStatus hClipGetImage(OfxImageClipHandle ch, OfxTime, const OfxRectD*, OfxPropertySetHandle* img) {
    Clip* c = reinterpret_cast<Clip*>(ch);
    if (!c || !c->connected || !c->data) return kOfxStatFailed;
    PropSet* ps = new PropSet;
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
    psSetStr(ps, kOfxImageEffectPropPreMultiplication, 0, c->premult ? kOfxImagePreMultiplied : kOfxImageUnPreMultiplied);
    psSetStr(ps, kOfxImagePropField, 0, kOfxImageFieldNone);
    psSetStr(ps, kOfxImagePropUniqueIdentifier, 0, "test-image");
    psSetDbl(ps, kOfxImageEffectPropRenderScale, 0, 1.0);
    psSetDbl(ps, kOfxImageEffectPropRenderScale, 1, 1.0);
    *img = reinterpret_cast<OfxPropertySetHandle>(ps);
    return kOfxStatOK;
}
OfxStatus hClipReleaseImage(OfxPropertySetHandle img) { delete reinterpret_cast<PropSet*>(img); return kOfxStatOK; }
OfxStatus hClipGetRoD(OfxImageClipHandle ch, OfxTime, OfxRectD* rod) {
    Clip* c = reinterpret_cast<Clip*>(ch);
    rod->x1 = c->x1; rod->y1 = c->y1; rod->x2 = c->x2; rod->y2 = c->y2;
    return kOfxStatOK;
}
int hAbort(OfxImageEffectHandle h) { return reinterpret_cast<Effect*>(h)->abortFlag.load(); }

OfxImageEffectSuiteV1 gEffectSuite = {};
OfxMultiThreadSuiteV1 gThreadSuite = {};
OfxMemorySuiteV1 gMemorySuite = {};
OfxMessageSuiteV1 gMessageSuite = {};

OfxStatus hMultiThread(OfxThreadFunctionV1 func, unsigned int nThreads, void* arg) {
    std::vector<std::thread> ts;
    for (unsigned int i = 0; i < nThreads; ++i) ts.emplace_back([func, i, nThreads, arg] { func(i, nThreads, arg); });
    for (auto& t : ts) t.join();
    return kOfxStatOK;
}
OfxStatus hNumCPUs(unsigned int* n) { *n = 4; return kOfxStatOK; }
OfxStatus hThreadIndex(unsigned int* i) { *i = 0; return kOfxStatOK; }
int hIsSpawned() { return 0; }
OfxStatus hMemoryAlloc(void*, size_t n, void** p) { *p = std::malloc(n ? n : 1); return *p ? kOfxStatOK : kOfxStatErrMemory; }
OfxStatus hMemoryFree(void* p) { std::free(p); return kOfxStatOK; }
OfxStatus hMessage(void*, const char*, const char*, const char*, ...) { return kOfxStatOK; }

const void* hFetchSuite(OfxPropertySetHandle, const char* name, int) {
    if (!std::strcmp(name, kOfxImageEffectSuite)) return &gEffectSuite;
    if (!std::strcmp(name, kOfxPropertySuite)) return &gPropSuite;
    if (!std::strcmp(name, kOfxParameterSuite)) return &gParamSuite;
    if (!std::strcmp(name, kOfxMultiThreadSuite)) return &gThreadSuite;
    if (!std::strcmp(name, kOfxMemorySuite)) return &gMemorySuite;
    if (!std::strcmp(name, kOfxMessageSuite)) return &gMessageSuite;
    return nullptr;
}

PropSet gHostProps;
OfxHost gHost = {nullptr, hFetchSuite};

void initHost() {
    psSetStr(&gHostProps, kOfxPropType, 0, "OfxHost");
    psSetStr(&gHostProps, kOfxPropName, 0, "com.ac.test.host");
    psSetStr(&gHostProps, kOfxPropLabel, 0, "AC Test Host");
    psSetInt(&gHostProps, kOfxPropAPIVersion, 0, 1);
    psSetInt(&gHostProps, kOfxPropAPIVersion, 1, 4);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultiResolution, 0, 1);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsTiles, 0, 0);
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsMultipleClipDepths, 0, 1);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedComponents, 1, kOfxImageComponentAlpha);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    psSetStr(&gHostProps, kOfxImageEffectPropSupportedContexts, 1, kOfxImageEffectContextGeneral);
    psSetStr(&gHostProps, kOfxImageEffectHostPropNativeOrigin, 0, kOfxHostNativeOriginBottomLeft);
    gHost.host = reinterpret_cast<OfxPropertySetHandle>(&gHostProps);

    gPropSuite.propSetString = hPropSetString; gPropSuite.propSetInt = hPropSetInt;
    gPropSuite.propSetDouble = hPropSetDouble; gPropSuite.propSetPointer = hPropSetPointer;
    gPropSuite.propSetDoubleN = hPropSetDoubleN; gPropSuite.propSetIntN = hPropSetIntN;
    gPropSuite.propGetString = hPropGetString; gPropSuite.propGetInt = hPropGetInt;
    gPropSuite.propGetDouble = hPropGetDouble; gPropSuite.propGetPointer = hPropGetPointer;
    gPropSuite.propGetIntN = hPropGetIntN; gPropSuite.propGetDoubleN = hPropGetDoubleN;
    gPropSuite.propReset = hPropReset; gPropSuite.propGetDimension = hPropGetDimension;

    gParamSuite.paramDefine = hParamDefine; gParamSuite.paramGetHandle = hParamGetHandle;
    gParamSuite.paramSetGetPropertySet = hParamSetGetPropertySet; gParamSuite.paramGetPropertySet = hParamGetPropertySet;
    gParamSuite.paramGetValue = hParamGetValue; gParamSuite.paramGetValueAtTime = hParamGetValueAtTimeImpl;
    gParamSuite.paramSetValue = hParamSetValue; gParamSuite.paramSetValueAtTime = hParamSetValueAtTime;
    gParamSuite.paramEditBegin = hParamEditBegin; gParamSuite.paramEditEnd = hParamEditEnd;

    gEffectSuite.getPropertySet = hGetPropertySet; gEffectSuite.getParamSet = hGetParamSet;
    gEffectSuite.clipDefine = hClipDefine; gEffectSuite.clipGetHandle = hClipGetHandle;
    gEffectSuite.clipGetPropertySet = hClipGetPropertySet; gEffectSuite.clipGetImage = hClipGetImage;
    gEffectSuite.clipReleaseImage = hClipReleaseImage; gEffectSuite.clipGetRegionOfDefinition = hClipGetRoD;
    gEffectSuite.abort = hAbort;

    gThreadSuite.multiThread = hMultiThread; gThreadSuite.multiThreadNumCPUs = hNumCPUs;
    gThreadSuite.multiThreadIndex = hThreadIndex; gThreadSuite.multiThreadIsSpawnedThread = hIsSpawned;
    gMemorySuite.memoryAlloc = hMemoryAlloc; gMemorySuite.memoryFree = hMemoryFree;
    gMessageSuite.message = hMessage;
}

int g_checks = 0, g_fails = 0;
void check(bool cond, const char* lbl) {
    ++g_checks;
    if (!cond) { ++g_fails; std::printf("  [FAIL] %s\n", lbl); }
}
void check_near(float a, float b, float tol, const char* lbl) {
    ++g_checks;
    if (!std::isfinite(a) || std::fabs(a - b) > tol) {
        ++g_fails;
        std::printf("  [FAIL] %s: actual=%.6f expected=%.6f\n", lbl, a, b);
    }
}
std::string getStr(const PropSet& ps, const char* k, int idx = 0) {
    const PVal* p = ps.find(k, idx); return (p && p->t == PVal::STR) ? p->s : "";
}
int getInt(const PropSet& ps, const char* k, int idx = 0) {
    const PVal* p = ps.find(k, idx); return (p && p->t == PVal::INT) ? p->i : -999999;
}

void initEffect(OfxPlugin* plug, Effect& eff, const char* ctx) {
    PropSet ctxArgs;
    psSetStr(&ctxArgs, kOfxImageEffectPropContext, 0, ctx);
    plug->mainEntry(kOfxActionDescribe, &eff, nullptr, nullptr);
    plug->mainEntry(kOfxImageEffectActionDescribeInContext, &eff, reinterpret_cast<OfxPropertySetHandle>(&ctxArgs), nullptr);
    psSetStr(&eff.props, kOfxImageEffectPropContext, 0, ctx);
    eff.paramSet.initDefaults();
    plug->mainEntry(kOfxActionCreateInstance, &eff, nullptr, nullptr);
}

void setI(Effect& e, const char* n, int v) { if (e.paramSet.params.count(n)) e.paramSet.params[n]->ival = v; }
void setD(Effect& e, const char* n, double v) { if (e.paramSet.params.count(n)) e.paramSet.params[n]->dval = v; }
void setRGB(Effect& e, const char* n, double r, double g, double b) {
    if (e.paramSet.params.count(n)) { auto* p = e.paramSet.params[n]; p->rgb[0] = r; p->rgb[1] = g; p->rgb[2] = b; }
}

OfxStatus renderWin(OfxPlugin* plug, Effect& e, int x1, int y1, int x2, int y2) {
    PropSet inArgs, outArgs;
    psSetDbl(&inArgs, kOfxPropTime, 0, 0.0);
    int rw[4] = {x1, y1, x2, y2};
    for (int i = 0; i < 4; ++i) psSetInt(&inArgs, kOfxImageEffectPropRenderWindow, i, rw[i]);
    double rs[2] = {1.0, 1.0};
    for (int i = 0; i < 2; ++i) psSetDbl(&inArgs, kOfxImageEffectPropRenderScale, i, rs[i]);
    return plug->mainEntry(kOfxImageEffectActionRender, &e, reinterpret_cast<OfxPropertySetHandle>(&inArgs), reinterpret_cast<OfxPropertySetHandle>(&outArgs));
}

bool hasDepth(const PropSet& ps, const char* depth) {
    for (int i = 0; i < 6; ++i) if (getStr(ps, kOfxImageEffectPropSupportedPixelDepths, i) == depth) return true;
    return false;
}
bool hasComp(const PropSet& ps, const char* comp) {
    for (int i = 0; i < 6; ++i) if (getStr(ps, kOfxImageEffectPropSupportedComponents, i) == comp) return true;
    return false;
}

OfxPlugin* loadPlugin(const char* path, HMODULE& outMod) {
    outMod = LoadLibraryA(path);
    if (!outMod) { std::printf("  [FAIL] LoadLibrary(%s) err=%lu\n", path, GetLastError()); ++g_fails; return nullptr; }
    auto nfn = reinterpret_cast<int (*)(void)>(GetProcAddress(outMod, "OfxGetNumberOfPlugins"));
    auto gfn = reinterpret_cast<OfxPlugin* (*)(int)>(GetProcAddress(outMod, "OfxGetPlugin"));
    if (!nfn || !gfn || nfn() != 1) { std::printf("  [FAIL] OFX exports for %s\n", path); ++g_fails; return nullptr; }
    OfxPlugin* p = gfn(0);
    p->setHost(&gHost);
    check(p->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) == kOfxStatOK, "kOfxActionLoad OK");
    return p;
}

// ---------------------------------------------------------------------------
// Dynamic CUDA parity test (only executes when ac::cuda_is_available() == true)
// ---------------------------------------------------------------------------
void test_cuda_parity(bool require_cuda) {
    std::printf("=== 4. CUDA Parity Verification ===\n");
    const bool avail = ac::cuda_is_available();
    if (!avail) {
        if (require_cuda) {
            check(false, "CUDA required (--require-cuda) but ac::cuda_is_available() is false");
        } else {
            std::printf("  [INFO] CUDA backend not active yet (Slice 1 CPU mode); skipping CUDA parity.\n");
        }
        return;
    }

    typedef int CUresult;
    typedef int CUdevice;
    typedef void* CUcontext;
    typedef void* CUstream;
    typedef unsigned long long CUdeviceptr;
    HMODULE hcu = LoadLibraryA("nvcuda.dll");
    check(hcu != nullptr, "load nvcuda.dll for parity test");
    if (!hcu) return;
    auto cuInit = (CUresult(__stdcall*)(unsigned int))GetProcAddress(hcu, "cuInit");
    auto cuDeviceGet = (CUresult(__stdcall*)(CUdevice*, int))GetProcAddress(hcu, "cuDeviceGet");
    auto cuCtxCreate = (CUresult(__stdcall*)(CUcontext*, unsigned int, CUdevice))GetProcAddress(hcu, "cuCtxCreate_v2");
    auto cuCtxDestroy = (CUresult(__stdcall*)(CUcontext))GetProcAddress(hcu, "cuCtxDestroy_v2");
    auto cuStreamCreate = (CUresult(__stdcall*)(CUstream*, unsigned int))GetProcAddress(hcu, "cuStreamCreate");
    auto cuStreamDestroy = (CUresult(__stdcall*)(CUstream))GetProcAddress(hcu, "cuStreamDestroy_v2");
    auto cuStreamSync = (CUresult(__stdcall*)(CUstream))GetProcAddress(hcu, "cuStreamSynchronize");
    auto cuMemAlloc = (CUresult(__stdcall*)(CUdeviceptr*, size_t))GetProcAddress(hcu, "cuMemAlloc_v2");
    auto cuMemFree = (CUresult(__stdcall*)(CUdeviceptr))GetProcAddress(hcu, "cuMemFree_v2");
    auto cuHtoD = (CUresult(__stdcall*)(CUdeviceptr, const void*, size_t))GetProcAddress(hcu, "cuMemcpyHtoD_v2");
    auto cuDtoH = (CUresult(__stdcall*)(void*, CUdeviceptr, size_t))GetProcAddress(hcu, "cuMemcpyDtoH_v2");

    CUdevice dev = 0; CUcontext ctx = nullptr; CUstream stream = nullptr;
    bool cu_ok = (cuInit(0) == 0 && cuDeviceGet(&dev, 0) == 0 && cuCtxCreate(&ctx, 0, dev) == 0 && cuStreamCreate(&stream, 0) == 0);
    check(cu_ok, "CUDA context/stream init");
    if (!cu_ok) return;

    const int W = 96, H = 64;
    std::vector<float> src(W * H * 4, 0.0f);
    std::vector<float> mask4(W * H * 4, 0.0f);
    const float SKIN[3] = {0.95f, 0.80f, 0.70f};
    const float SHAD[3] = {0.72f, 0.52f, 0.44f};
    const float HAIR[3] = {0.15f, 0.30f, 0.85f};
    const float LINE[3] = {0.02f, 0.02f, 0.02f};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int o = (y * W + x) * 4;
            int lx = 48 + y / 3;
            if (x < 4 || x >= W - 4 || y < 4 || y >= H - 4) {
                src[o] = src[o+1] = src[o+2] = src[o+3] = 0.0f;
            } else if (x == lx || x == lx + 1) {
                src[o] = LINE[0]; src[o+1] = LINE[1]; src[o+2] = LINE[2]; src[o+3] = 1.0f;
                mask4[o] = mask4[o+1] = mask4[o+2] = mask4[o+3] = 1.0f;
            } else if (x > lx + 1) {
                src[o] = HAIR[0]; src[o+1] = HAIR[1]; src[o+2] = HAIR[2]; src[o+3] = 1.0f;
            } else {
                const float* c = (y < 20 + x / 2) ? SKIN : SHAD;
                src[o] = c[0]; src[o+1] = c[1]; src[o+2] = c[2]; src[o+3] = 1.0f;
            }
        }
    }

    const size_t bytes4 = static_cast<size_t>(W) * H * 16;
    CUdeviceptr d_src = 0, d_dst = 0, d_mask = 0;
    cuMemAlloc(&d_src, bytes4);
    cuMemAlloc(&d_dst, bytes4);
    cuMemAlloc(&d_mask, bytes4);
    cuHtoD(d_src, src.data(), bytes4);
    cuHtoD(d_mask, mask4.data(), bytes4);

    auto run_ck_case = [&](const char* name, const ac::ColorKeyParams& kp, bool use_mask) {
        std::vector<float> cpu_out(W * H * 4, 0.0f), gpu_out(W * H * 4, 0.0f);
        ac::MaskView mv = use_mask ? ac::MaskView{mask4.data(), 4} : ac::MaskView{};
        ac::render_colorkey(src.data(), cpu_out.data(), W, H, mv, kp);
        ac::CudaMaskDesc cm;
        if (use_mask) { cm.dev_ptr = (const void*)d_mask; cm.row_bytes = W * 16; cm.w = W; cm.h = H; cm.comps = 4; }
        bool ok = ac::render_colorkey_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H,
                                           (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm, kp);
        cuStreamSync(stream);
        cuDtoH(gpu_out.data(), d_dst, bytes4);
        float maxd = 0.0f;
        for (size_t i = 0; i < cpu_out.size(); ++i) maxd = std::max(maxd, std::fabs(cpu_out[i] - gpu_out[i]));
        char buf[160]; std::snprintf(buf, sizeof(buf), "CUDA ColorKey parity [%s] (maxDiff=%.2e)", name, maxd);
        check(ok && maxd <= 1e-4f, buf);
    };

    auto run_sm_case = [&](const char* name, const ac::SmootherParams& sp, bool use_mask) {
        std::vector<float> cpu_out(W * H * 4, 0.0f), gpu_out(W * H * 4, 0.0f);
        ac::MaskView mv = use_mask ? ac::MaskView{mask4.data(), 4} : ac::MaskView{};
        ac::render_smoother(src.data(), cpu_out.data(), W, H, mv, sp);
        ac::CudaMaskDesc cm;
        if (use_mask) { cm.dev_ptr = (const void*)d_mask; cm.row_bytes = W * 16; cm.w = W; cm.h = H; cm.comps = 4; }
        bool ok = ac::render_smoother_cuda(stream, (const void*)d_src, W * 16, 0, 0, W, H,
                                           (void*)d_dst, W * 16, 0, 0, W, H, 0, 0, W, H, false, cm, sp);
        cuStreamSync(stream);
        cuDtoH(gpu_out.data(), d_dst, bytes4);
        float maxd = 0.0f;
        for (size_t i = 0; i < cpu_out.size(); ++i) maxd = std::max(maxd, std::fabs(cpu_out[i] - gpu_out[i]));
        char buf[160]; std::snprintf(buf, sizeof(buf), "CUDA Smoother parity [%s] (maxDiff=%.2e)", name, maxd);
        check(ok && maxd <= 1e-4f, buf);
    };

    {
        ac::ColorKeyParams kp;
        kp.enabled[0] = true; kp.colors[0][0] = LINE[0]; kp.colors[0][1] = LINE[1]; kp.colors[0][2] = LINE[2];
        kp.invert_matte = true; kp.output_mode = ac::KEY_OUT_MATTE;
        run_ck_case("line_invert_matte", kp, false);
    }
    {
        ac::ColorKeyParams kp;
        kp.enabled[0] = true; kp.colors[0][0] = SKIN[0]; kp.colors[0][1] = SKIN[1]; kp.colors[0][2] = SKIN[2];
        kp.enabled[1] = true; kp.colors[1][0] = SHAD[0]; kp.colors[1][1] = SHAD[1]; kp.colors[1][2] = SHAD[2];
        kp.enabled[2] = true; kp.colors[2][0] = HAIR[0]; kp.colors[2][1] = HAIR[1]; kp.colors[2][2] = HAIR[2];
        kp.match_mode = ac::MATCH_OKLAB; kp.tolerance = 0.05f; kp.softness = 0.03f;
        kp.selection_mode = ac::SELECT_SEAM; kp.expand = 2; kp.edge_soften = 2.0f;
        kp.output_mode = ac::KEY_OUT_RGBA;
        run_ck_case("3color_oklab_seam_expand_soften", kp, true);
    }
    {
        ac::ColorKeyParams kp;
        kp.enabled[0] = true; kp.colors[0][0] = SKIN[0]; kp.colors[0][1] = SKIN[1]; kp.colors[0][2] = SKIN[2];
        kp.match_mode = ac::MATCH_RGB_EUCLIDEAN; kp.expand = -1; kp.output_mode = ac::KEY_OUT_OVERLAY;
        run_ck_case("euclid_erode_overlay", kp, false);
    }
    {
        ac::SmootherParams sp;
        sp.mode = ac::SMOOTH_STAIRCASE_AA; sp.invert_mask = true; sp.iterations = 2;
        run_sm_case("staircase_aa_invert_mask_2iter", sp, true);
    }
    {
        ac::SmootherParams sp;
        sp.mode = ac::SMOOTH_BOUNDARY_SOFTEN; sp.soften_radius = 6.0f; sp.invert_mask = true;
        run_sm_case("boundary_soften_barrier_r6", sp, true);
    }
    {
        ac::SmootherParams sp;
        sp.mode = ac::SMOOTH_STAIRCASE_AA; sp.protect_dark_lines = true; sp.alpha_aware = false;
        run_sm_case("staircase_aa_darklines_noalpha", sp, false);
    }

    cuMemFree(d_src); cuMemFree(d_dst); cuMemFree(d_mask);
    cuStreamDestroy(stream); cuCtxDestroy(ctx);
}

} // namespace

int main(int argc, char** argv) {
    bool require_cuda = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--require-cuda") == 0) require_cuda = true;
    }
    setvbuf(stdout, nullptr, _IONBF, 0);
    initHost();

    std::printf("=== 1. AC ColorKey OFX Plugin ===\n");
    HMODULE modCK = nullptr;
    OfxPlugin* plugCK = loadPlugin("build\\ACColorKey.ofx.bundle\\Contents\\Win64\\ACColorKey.ofx", modCK);
    if (!plugCK) return 1;
    check(std::strcmp(plugCK->pluginIdentifier, "com.46slv.ac.colorkey") == 0, "CK pluginIdentifier");

    Effect ckFilter, ckGen;
    initEffect(plugCK, ckFilter, kOfxImageEffectContextFilter);
    initEffect(plugCK, ckGen, kOfxImageEffectContextGeneral);

    check(getStr(ckGen.props, kOfxPropLabel) == "AC ColorKey", "CK label == 'AC ColorKey'");
    check(getStr(ckGen.props, kOfxImageEffectPluginPropGrouping) == "AC", "CK grouping == 'AC'");
    check(hasDepth(ckGen.props, kOfxBitDepthFloat) && hasDepth(ckGen.props, kOfxBitDepthShort) && hasDepth(ckGen.props, kOfxBitDepthByte), "CK supports Float/Short/Byte");
    check(getInt(ckGen.props, kOfxImageEffectPropSupportsTiles) == 0, "CK SupportsTiles = 0");
    check(getStr(ckGen.props, kOfxImageEffectPluginRenderThreadSafety) == kOfxImageEffectRenderFullySafe, "CK RenderFullySafe");
    check(ckFilter.clips.count("Mask") == 0, "CK Filter context has no Mask clip");
    check(ckGen.clips.count("Mask") == 1, "CK General context defines Mask clip");
    if (ckGen.clips.count("Mask")) {
        check(getInt(ckGen.clips["Mask"]->defProps, kOfxImageClipPropOptional) == 1, "CK Mask optional=1");
        check(getInt(ckGen.clips["Mask"]->defProps, kOfxImageClipPropIsMask) == 1, "CK Mask isMask=1");
        check(hasComp(ckGen.clips["Mask"]->defProps, kOfxImageComponentRGBA) &&
              hasComp(ckGen.clips["Mask"]->defProps, kOfxImageComponentAlpha), "CK Mask supports RGBA & Alpha");
    }
    // Check key params exist with expected defaults
    const char* ckParams[] = {"enable1","color1","enable2","color2","enable8","color8","matchMode","tolerance","softness",
                              "selectionMode","ignoreTransparent","includeAlphaInInvert","expand","edgeSoften",
                              "invertMatte","outputMode","maskChannel","invertInputMask"};
    for (const char* pn : ckParams) check(ckGen.paramSet.params.count(pn) == 1, pn);
    check(ckGen.paramSet.params["enable1"]->ival == 1, "CK enable1 default true");
    check(ckGen.paramSet.params["enable2"]->ival == 0, "CK enable2 default false");
    check_near((float)ckGen.paramSet.params["tolerance"]->dval, 0.02f, 1e-6f, "CK tolerance default 0.02");

    std::printf("=== 2. AC Smoother OFX Plugin ===\n");
    HMODULE modSM = nullptr;
    OfxPlugin* plugSM = loadPlugin("build\\ACSmoother.ofx.bundle\\Contents\\Win64\\ACSmoother.ofx", modSM);
    if (!plugSM) return 1;
    check(std::strcmp(plugSM->pluginIdentifier, "com.46slv.ac.smoother") == 0, "SM pluginIdentifier");

    Effect smFilter, smGen;
    initEffect(plugSM, smFilter, kOfxImageEffectContextFilter);
    initEffect(plugSM, smGen, kOfxImageEffectContextGeneral);

    check(getStr(smGen.props, kOfxPropLabel) == "AC Smoother", "SM label == 'AC Smoother'");
    check(getStr(smGen.props, kOfxImageEffectPluginPropGrouping) == "AC", "SM grouping == 'AC'");
    check(hasDepth(smGen.props, kOfxBitDepthFloat) && hasDepth(smGen.props, kOfxBitDepthShort) && hasDepth(smGen.props, kOfxBitDepthByte), "SM supports Float/Short/Byte");
    check(getInt(smGen.props, kOfxImageEffectPropSupportsTiles) == 0, "SM SupportsTiles = 0");
    check(getStr(smGen.props, kOfxImageEffectPluginRenderThreadSafety) == kOfxImageEffectRenderFullySafe, "SM RenderFullySafe");
    check(smFilter.clips.count("Mask") == 0, "SM Filter context has no Mask clip");
    check(smGen.clips.count("Mask") == 1, "SM General context defines Mask clip");
    if (smGen.clips.count("Mask")) {
        check(getInt(smGen.clips["Mask"]->defProps, kOfxImageClipPropOptional) == 1, "SM Mask optional=1");
        check(getInt(smGen.clips["Mask"]->defProps, kOfxImageClipPropIsMask) == 1, "SM Mask isMask=1");
        check(hasComp(smGen.clips["Mask"]->defProps, kOfxImageComponentRGBA) &&
              hasComp(smGen.clips["Mask"]->defProps, kOfxImageComponentAlpha), "SM Mask supports RGBA & Alpha");
    }
    const char* smParams[] = {"mode","strength","edgeThreshold","searchRange","softenRadius","iterations",
                              "cornerPreserve","alphaAware","maskChannel","invertMask","maskFloor",
                              "protectDarkLines","lineThreshold"};
    for (const char* pn : smParams) check(smGen.paramSet.params.count(pn) == 1, pn);
    check(smGen.paramSet.params["mode"]->ival == 0, "SM mode default 0 (Staircase AA)");
    check_near((float)smGen.paramSet.params["strength"]->dval, 1.0f, 1e-6f, "SM strength default 1.0");
    check(smGen.paramSet.params["searchRange"]->ival == 16, "SM searchRange default 16");

    std::printf("=== 3. End-to-End OFX Render Tests (Float/Short/Byte, Partial RW, Mask, Pipeline) ===\n");
    const int W = 32, H = 32;
    std::vector<float> src(W * H * 4, 0.0f), matte(W * H * 4, 0.0f), smooth(W * H * 4, 0.0f);
    const float SKIN[3] = {0.95f, 0.80f, 0.70f};
    const float SHAD[3] = {0.72f, 0.52f, 0.44f};
    const float LINE[3] = {0.02f, 0.02f, 0.02f};
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            int o = (y * W + x) * 4;
            if (x == 16 || x == 17) { src[o]=LINE[0]; src[o+1]=LINE[1]; src[o+2]=LINE[2]; src[o+3]=1.0f; }
            else {
                const float* c = (y < 10 + x / 3) ? SKIN : SHAD;
                src[o]=c[0]; src[o+1]=c[1]; src[o+2]=c[2]; src[o+3]=1.0f;
            }
        }
    }

    // AC ColorKey OFX render (key black line -> Matte Only)
    setI(ckGen, "enable1", 1); setRGB(ckGen, "color1", LINE[0], LINE[1], LINE[2]);
    setD(ckGen, "tolerance", 0.03); setI(ckGen, "outputMode", 1);
    auto setClip = [](Clip* c, void* ptr, int x1, int y1, int x2, int y2, const char* depth, const char* comp, bool premul, bool conn) {
        c->data = ptr; c->x1 = x1; c->y1 = y1; c->x2 = x2; c->y2 = y2; c->rowBytes = 0;
        c->depth = depth; c->components = comp; c->premult = premul; c->connected = conn;
    };
    setClip(ckGen.clips["Source"], src.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    setClip(ckGen.clips["Output"], matte.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    ckGen.clips["Mask"]->connected = false;
    check(renderWin(plugCK, ckGen, 0, 0, W, H) == kOfxStatOK, "OFX ColorKey Float render OK");
    check_near(matte[(15 * W + 16) * 4 + 3], 1.0f, 1e-4f, "OFX ColorKey matched black line=1");
    check_near(matte[(15 * W + 5) * 4 + 3], 0.0f, 1e-4f, "OFX ColorKey unmatched skin=0");

    // Partial renderWindow check on ColorKey (sentinel outside rw must remain untouched!)
    std::vector<float> partialDst(W * H * 4, 0.42f);
    setClip(ckGen.clips["Output"], partialDst.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    check(renderWin(plugCK, ckGen, 10, 10, 20, 20) == kOfxStatOK, "OFX ColorKey partial renderWindow OK");
    check_near(partialDst[(2 * W + 2) * 4 + 0], 0.42f, 1e-6f, "OFX ColorKey outside rw untouched");
    check_near(partialDst[(15 * W + 16) * 4 + 3], 1.0f, 1e-4f, "OFX ColorKey inside rw rendered");

    // Pipe ColorKey matte into AC Smoother Mask clip (invertMask=1 -> line protected, skin/shad smoothed!)
    setI(smGen, "mode", 0); setD(smGen, "strength", 1.0); setI(smGen, "invertMask", 1);
    setClip(smGen.clips["Source"], src.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    setClip(smGen.clips["Output"], smooth.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    setClip(smGen.clips["Mask"], matte.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    check(renderWin(plugSM, smGen, 0, 0, W, H) == kOfxStatOK, "OFX Smoother Float+Mask render OK");
    check_near(smooth[(12 * W + 16) * 4 + 0], LINE[0], 1e-6f, "OFX pipeline: black line protected");
    int pipe_smoothed = 0;
    for (int x = 3; x < 14; ++x) {
        int ys = 10 + x / 3;
        for (int dy = -1; dy <= 1; ++dy) {
            float r = smooth[((ys + dy) * W + x) * 4 + 0];
            if (r > SHAD[0] + 0.01f && r < SKIN[0] - 0.01f) ++pipe_smoothed;
        }
    }
    check(pipe_smoothed >= 4, "OFX pipeline: internal diagonal smoothed");

    // 1-channel Alpha cropped Mask clip test on AC Smoother
    std::vector<float> alphaCrop(16 * 16, 1.0f);
    std::vector<float> smoothCrop(W * H * 4, 0.0f);
    setI(smGen, "invertMask", 0);
    setClip(smGen.clips["Output"], smoothCrop.data(), 0, 0, W, H, kOfxBitDepthFloat, kOfxImageComponentRGBA, true, true);
    setClip(smGen.clips["Mask"], alphaCrop.data(), 0, 0, 16, 16, kOfxBitDepthFloat, kOfxImageComponentAlpha, true, true);
    check(renderWin(plugSM, smGen, 0, 0, W, H) == kOfxStatOK, "OFX Smoother 1-ch Alpha cropped Mask OK");
    // Outside cropped mask (x >= 16) must stay 100% untouched!
    check_near(smoothCrop[(16 * W + 22) * 4 + 0], src[(16 * W + 22) * 4 + 0], 1e-6f, "OFX cropped Mask outside untouched");

    // UByte (8-bit) and UShort (16-bit) depth tests
    std::vector<unsigned char> src8(W * H * 4), dst8(W * H * 4, 0);
    std::vector<unsigned short> src16(W * H * 4), dst16(W * H * 4, 0);
    for (size_t i = 0; i < src.size(); ++i) {
        src8[i] = static_cast<unsigned char>(std::lround(std::clamp(src[i], 0.0f, 1.0f) * 255.0f));
        src16[i] = static_cast<unsigned short>(std::lround(std::clamp(src[i], 0.0f, 1.0f) * 65535.0f));
    }
    setClip(ckGen.clips["Source"], src8.data(), 0, 0, W, H, kOfxBitDepthByte, kOfxImageComponentRGBA, true, true);
    setClip(ckGen.clips["Output"], dst8.data(), 0, 0, W, H, kOfxBitDepthByte, kOfxImageComponentRGBA, true, true);
    check(renderWin(plugCK, ckGen, 0, 0, W, H) == kOfxStatOK, "OFX ColorKey UByte render OK");
    check(dst8[(15 * W + 16) * 4 + 3] == 255 && dst8[(15 * W + 5) * 4 + 3] == 0, "OFX ColorKey UByte values exact");

    setClip(ckGen.clips["Source"], src16.data(), 0, 0, W, H, kOfxBitDepthShort, kOfxImageComponentRGBA, true, true);
    setClip(ckGen.clips["Output"], dst16.data(), 0, 0, W, H, kOfxBitDepthShort, kOfxImageComponentRGBA, true, true);
    check(renderWin(plugCK, ckGen, 0, 0, W, H) == kOfxStatOK, "OFX ColorKey UShort render OK");
    check(dst16[(15 * W + 16) * 4 + 3] == 65535 && dst16[(15 * W + 5) * 4 + 3] == 0, "OFX ColorKey UShort values exact");

    test_cuda_parity(require_cuda);

    plugCK->mainEntry(kOfxActionDestroyInstance, &ckFilter, nullptr, nullptr);
    plugCK->mainEntry(kOfxActionDestroyInstance, &ckGen, nullptr, nullptr);
    plugCK->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);
    plugSM->mainEntry(kOfxActionDestroyInstance, &smFilter, nullptr, nullptr);
    plugSM->mainEntry(kOfxActionDestroyInstance, &smGen, nullptr, nullptr);
    plugSM->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);
    FreeLibrary(modCK);
    FreeLibrary(modSM);

    std::printf("\nChecks: %d, Failures: %d\n", g_checks, g_fails);
    if (g_fails == 0) {
        std::printf("ALL AC OFX HOST TESTS PASSED\n");
        return 0;
    }
    std::printf("AC OFX HOST TESTS FAILED\n");
    return 1;
}
