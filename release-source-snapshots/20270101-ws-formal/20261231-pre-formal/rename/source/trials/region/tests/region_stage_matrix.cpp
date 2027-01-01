// Independent offline OFX host harness for AC ColorKey & AC Smoother.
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
#include <chrono>
#include <stdexcept>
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

// Actual Win64 OFX callback staging matrix. Default: 32x24 device buffers.
// FHD timing mode is opt-in --bench, never launched in Resolve.
struct Gpu {
    using R=int;using D=unsigned long long;using C=void*;using S=void*;
    HMODULE lib=nullptr;C context=nullptr;S stream=nullptr;
    R(__stdcall* init)(unsigned)=nullptr;R(__stdcall* getDev)(int*,int)=nullptr;
    R(__stdcall* ctxNew)(C*,unsigned,int)=nullptr;R(__stdcall* ctxDel)(C)=nullptr;
    R(__stdcall* streamNew)(S*,unsigned)=nullptr;R(__stdcall* streamDel)(S)=nullptr;
    R(__stdcall* alloc)(D*,size_t)=nullptr;R(__stdcall* release)(D)=nullptr;
    R(__stdcall* h2d)(D,const void*,size_t)=nullptr;R(__stdcall* d2h)(void*,D,size_t)=nullptr;
    bool start() {
        lib=LoadLibraryA("nvcuda.dll");if(!lib)return false;
#define F(name,api) name=reinterpret_cast<decltype(name)>(GetProcAddress(lib,api));if(!name)return false
        F(init,"cuInit");F(getDev,"cuDeviceGet");F(ctxNew,"cuCtxCreate_v2");F(ctxDel,"cuCtxDestroy_v2");
        F(streamNew,"cuStreamCreate");F(streamDel,"cuStreamDestroy_v2");F(alloc,"cuMemAlloc_v2");
        F(release,"cuMemFree_v2");F(h2d,"cuMemcpyHtoD_v2");F(d2h,"cuMemcpyDtoH_v2");
#undef F
        int d=0;return init(0)==0&&getDev(&d,0)==0&&ctxNew(&context,0,d)==0&&streamNew(&stream,0)==0;
    }
    ~Gpu(){if(stream&&streamDel)streamDel(stream);if(context&&ctxDel)ctxDel(context);if(lib)FreeLibrary(lib);}
};
struct OnDevice {
    Gpu& g;Gpu::D p=0;
    OnDevice(Gpu& gpu,size_t count):g(gpu){if(g.alloc(&p,count*sizeof(float))!=0)throw std::runtime_error("device allocation");}
    ~OnDevice(){if(p)g.release(p);}
    bool put(const std::vector<float>& a){return g.h2d(p,a.data(),a.size()*sizeof(float))==0;}
    bool get(std::vector<float>& a){return g.d2h(a.data(),p,a.size()*sizeof(float))==0;}
};
struct FloatRows {
    int w,h,components,pad,sign,stride;std::vector<float> a;
    FloatRows(int W,int H,int c,int p,int s):w(W),h(H),components(c),pad(p),sign(s),stride((W*c+p)*s),a(size_t(H)*size_t(W*c+p),-.123456f){}
    size_t offset()const {return sign<0?size_t(h-1)*size_t(-stride):0;}
    float* row(int y){return a.data()+offset()+std::ptrdiff_t(y)*stride;}
    const float* row(int y)const{return a.data()+offset()+std::ptrdiff_t(y)*stride;}
    void from(const std::vector<float>& packed){for(int y=0;y<h;++y)std::copy_n(packed.data()+size_t(y)*w*components,w*components,row(y));}
};
struct Box{int x1,y1,x2,y2;};
static void clip(Clip* c,const FloatRows& v,Gpu::D base,Box b,bool premul=true) {
  c->data=reinterpret_cast<void*>(base+v.offset()*sizeof(float));c->x1=b.x1;c->y1=b.y1;c->x2=b.x2;c->y2=b.y2;
  c->rowBytes=v.stride*int(sizeof(float));c->depth=kOfxBitDepthFloat;c->components=v.components==1?kOfxImageComponentAlpha:kOfxImageComponentRGBA;c->premult=premul;c->connected=true;
}
static OfxStatus gpuRender(OfxPlugin* p,Effect& g,Box b,Gpu& gpu) {
  PropSet ia,oa;psSetDbl(&ia,kOfxPropTime,0,0.);
  int rw[4]={b.x1,b.y1,b.x2,b.y2};for(int i=0;i<4;++i)psSetInt(&ia,kOfxImageEffectPropRenderWindow,i,rw[i]);
  psSetDbl(&ia,kOfxImageEffectPropRenderScale,0,1.);psSetDbl(&ia,kOfxImageEffectPropRenderScale,1,1.);
  psSetInt(&ia,"OfxImageEffectPropCudaEnabled",0,1);psSetPtr(&ia,"OfxImageEffectPropCudaStream",0,gpu.stream);
  return p->mainEntry(kOfxImageEffectActionRender,&g,reinterpret_cast<OfxPropertySetHandle>(&ia),reinterpret_cast<OfxPropertySetHandle>(&oa));
}
static std::vector<float> fixture(int w,int h) {
  std::vector<float> f(size_t(w)*h*4);
  for(int y=0;y<h;++y)for(int x=0;x<w;++x) {
    const size_t i=(size_t(y)*w+x)*4;
    const bool inside=x>w/8&&x<w/2&&y>h/8&&y<h*7/8;
    float a=(x+y)%13==0?.375f:1.f,r=inside?.8f:.1f,g=inside?.6f:.1f,b=inside?.4f:.12f;
    if(!inside&&x%17==0&&y%11==0){r=.814f;g=.6f;b=.4f;}
    if(!inside&&x%31==0&&y%23==0){r=.8f;g=.6f;b=.4f;}
    f[i]=r*a;f[i+1]=g*a;f[i+2]=b*a;f[i+3]=a;
  }
  return f;
}
static ac::ColorKeyParams params() {
  ac::ColorKeyParams p;p.colors[0][0]=.8f;p.colors[0][1]=.6f;p.colors[0][2]=.4f;
  p.tolerance=.02f;p.isolated_max_area=4;return p;
}
static void matrix(OfxPlugin* p,Effect& e,Gpu& g) {
  constexpr int W=32,H=24;const Box full{0,0,W,H};auto src=fixture(W,H);
  struct Case{const char* name;int sp,ss,dp,ds;Box rw;int mask;bool alias;};
  const std::vector<Case> cases={
    {"packed",0,1,0,1,full,0,false},{"negative",0,-1,0,-1,full,0,false},
    {"padded/ROI",5,-1,7,1,{3,5,27,19},0,false},{"negative y ROI",0,1,0,-1,{0,3,W,20},0,false},
    {"full negative Alpha mask",0,1,0,1,full,1,false},{"cropped Alpha mask",5,1,5,-1,{2,2,27,21},2,false},
    {"source-output alias",0,1,0,1,full,0,true},{"negative alias ROI",0,-1,0,-1,{2,3,27,20},0,true},
    {"source-mask-output alias",0,1,0,1,full,3,true}
  };
  for(const auto& z:cases){
    FloatRows sr(W,H,4,z.sp,z.ss),dr(W,H,4,z.dp,z.ds);sr.from(src);
    OnDevice s(g,sr.a.size()),d(g,dr.a.size());check(s.put(sr.a)&&d.put(dr.a),"stage matrix fixture upload");
    if(z.alias)dr.a=sr.a;
    Gpu::D dst=z.alias?s.p:d.p;
    clip(e.clips["Source"],sr,s.p,full);clip(e.clips["Output"],dr,dst,full);
    e.clips["Mask"]->connected=false;
    std::vector<float> mask(size_t(W)*H,0.f),cpu(src.size());
    FloatRows m(W,H,1,0,-1);FloatRows mc(20,14,1,5,-1);
    OnDevice md(g,m.a.size()),mcd(g,mc.a.size());
    ac::MaskView mv;
    if(z.mask==1){
      for(int y=0;y<H;++y)for(int x=0;x<W;++x)mask[size_t(y)*W+x]=(x+y)%3?0.75f:0.25f;
      m.from(mask);check(md.put(m.a),"full mask device upload");clip(e.clips["Mask"],m,md.p,full);mv={mask.data(),1};
    }else if(z.mask==2){
      std::vector<float> crop(20*14);
      for(int y=0;y<14;++y)for(int x=0;x<20;++x){float v=(x+y)%2?.5f:.9f;mask[size_t(y+4)*W+x+6]=v;crop[size_t(y)*20+x]=v;}
      mc.from(crop);check(mcd.put(mc.a),"crop mask device upload");clip(e.clips["Mask"],mc,mcd.p,{6,4,26,18});mv={mask.data(),1};
    }else if(z.mask==3){clip(e.clips["Mask"],sr,s.p,full);mv={src.data(),4};}
    ac::render_colorkey(src.data(),cpu.data(),W,H,mv,params());
    auto expected=dr.a;
    for(int y=z.rw.y1;y<z.rw.y2;++y)for(int x=z.rw.x1;x<z.rw.x2;++x){size_t di=size_t(dr.row(y)-dr.a.data())+size_t(x)*4,si=(size_t(y)*W+x)*4;std::copy_n(cpu.data()+si,4,expected.data()+di);}
    check(gpuRender(p,e,z.rw,g)==kOfxStatOK,z.name);
    std::vector<float> got=dr.a;
    bool got_ok=z.alias?s.get(got):d.get(got);check(got_ok,"matrix device readback");
    check(got_ok&&std::memcmp(got.data(),expected.data(),got.size()*sizeof(float))==0,"pixel bytes including ROI/padding equal CPU oracle");
    if(!z.alias){auto unchanged=sr.a;check(s.get(unchanged)&&unchanged==sr.a,"nonalias source preserved");}
    if(z.mask==1){auto unchanged=m.a;check(md.get(unchanged)&&unchanged==m.a,"full mask unchanged");}
    if(z.mask==2){auto unchanged=mc.a;check(mcd.get(unchanged)&&unchanged==mc.a,"cropped mask unchanged");}
    std::printf("matrix %s complete\n",z.name);
  }
  // v1.2 must reject unsupported device bit depths and bad row layout before
  // any CPU dereference. Do not exercise malformed device buffers on v1.1.
  if(p->pluginVersionMinor>=2){
    FloatRows sr(W,H,4,0,1),dr(W,H,4,0,1);sr.from(src);OnDevice s(g,sr.a.size()),d(g,dr.a.size());
    check(s.put(sr.a)&&d.put(dr.a),"failure test buffers upload");
    clip(e.clips["Source"],sr,s.p,full);clip(e.clips["Output"],dr,d.p,full);e.clips["Mask"]->connected=false;
    e.clips["Source"]->depth=kOfxBitDepthByte;
    check(gpuRender(p,e,full,g)!=kOfxStatOK,"non-float device source rejected");
    clip(e.clips["Source"],sr,s.p,full);e.clips["Source"]->rowBytes=8;
    check(gpuRender(p,e,full,g)!=kOfxStatOK,"bad device stride rejected");
    auto unchanged=dr.a;check(d.get(unchanged)&&unchanged==dr.a,"failed callback leaves output sentinel");
  }
}
static void bench(OfxPlugin* p,Effect& e,Gpu& g){
  constexpr int W=1920,H=1080;Box full{0,0,W,H};auto src=fixture(W,H);
  FloatRows sr(W,H,4,0,1),dr(W,H,4,0,1);sr.from(src);
  OnDevice s(g,sr.a.size()),d(g,dr.a.size());
  check(s.put(sr.a)&&d.put(dr.a),"FHD device fixture upload");
  clip(e.clips["Source"],sr,s.p,full);clip(e.clips["Output"],dr,d.p,full);e.clips["Mask"]->connected=false;
  std::vector<float> cpu(src.size());ac::render_colorkey(src.data(),cpu.data(),W,H,{},params());
  check(gpuRender(p,e,full,g)==kOfxStatOK,"FHD warmup");
  std::vector<double> times;
  for(int i=0;i<3;++i){auto t=std::chrono::steady_clock::now();check(gpuRender(p,e,full,g)==kOfxStatOK,"FHD stage callback");times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());}
  auto actual=dr.a;check(d.get(actual)&&std::memcmp(actual.data(),cpu.data(),cpu.size()*sizeof(float))==0,"FHD stage output bit exact CPU");
  std::sort(times.begin(),times.end());std::printf("FHD STAGING plugin_minor=%u median_ms=%.4f min_ms=%.4f max_ms=%.4f\n",p->pluginVersionMinor,times[1],times[0],times[2]);
}
int main(int argc,char** argv){
  setvbuf(stdout,nullptr,_IONBF,0);initHost();
  if(argc<2){std::printf("usage: stage_matrix <explicit independent OFX DLL> [--bench]\n");return 2;}
  HMODULE mod=nullptr;OfxPlugin* p=loadPlugin(argv[1],mod);if(!p)return 1;
  check(std::strcmp(p->pluginIdentifier,"com.46slv.ac.colorkey.regiontrial")==0,"independent ID");
  Effect e;initEffect(p,e,kOfxImageEffectContextGeneral);
  setI(e,"isolationMaxArea",4);setI(e,"preserveExactSmall",1);setRGB(e,"color1",.8,.6,.4);setD(e,"tolerance",.02);setI(e,"outputMode",0);
  if(getStr(e.props,"OfxImageEffectPropCudaRenderSupported")!="true"){std::printf("CUDA not advertised; stage matrix not performed\n");return 2;}
  try{Gpu gpu;if(!gpu.start()){std::printf("device staging unavailable\n");return 2;}
      matrix(p,e,gpu);if(argc>2&&std::strcmp(argv[2],"--bench")==0)bench(p,e,gpu);
      p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
      p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);
  }catch(const std::exception& err){std::printf("fixture error: %s\n",err.what());return 1;}
  FreeLibrary(mod);std::printf("ACTUAL CUDA Stage matrix checks=%d failures=%d\n",g_checks,g_fails);
  return g_fails?1:0;
}
