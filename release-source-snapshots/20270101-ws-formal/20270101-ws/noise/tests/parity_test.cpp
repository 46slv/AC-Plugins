#include <cstdio>
#include <cstdlib>
// Host scaffold adapted from user-owned AC coverage QA, no source tree modified.\n// Independent offline OFX host harness for AC ColorKey & AC Smoother.
// Loads BOTH ACColorKey.ofx and ACSmoother.ofx, verifies metadata, clips, parameters,
// bit depths, premul/unpremul, partial renderWindow, optional Mask clip (RGBA/Alpha/cropped),
// end-to-end ColorKey -> Smoother pipeline, and CPU/CUDA parity when CUDA is available.
// Pass --require-cuda to fail if CUDA is not available.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifdef _WIN32
#include <windows.h>
#undef small
#else
#include <dlfcn.h>
using HMODULE=void*;
#endif

#include <algorithm>
#include <chrono>
#include <fstream>
#include <cassert>
#include "noise_core.h"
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
    if(!p||p->t!=PVal::PTR){*v=nullptr;return kOfxStatErrUnknown;}*v=p->p;return kOfxStatOK;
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
    double par=1, sx=1, sy=1;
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
    psSetDbl(ps, kOfxImagePropPixelAspectRatio, 0, c->par);
    int b[4] = {c->x1, c->y1, c->x2, c->y2};
    for (int i = 0; i < 4; ++i) psSetInt(ps, kOfxImagePropBounds, i, b[i]);
    for (int i = 0; i < 4; ++i) psSetInt(ps, kOfxImagePropRegionOfDefinition, i, b[i]);
    psSetPtr(ps, kOfxImagePropData, 0, c->data);
    psSetStr(ps, kOfxImageEffectPropPixelDepth, 0, c->depth.c_str());
    psSetStr(ps, kOfxImageEffectPropComponents, 0, c->components.c_str());
    psSetStr(ps, kOfxImageEffectPropPreMultiplication, 0, c->premult ? kOfxImagePreMultiplied : kOfxImageUnPreMultiplied);
    psSetStr(ps, kOfxImagePropField, 0, kOfxImageFieldNone);
    psSetStr(ps, kOfxImagePropUniqueIdentifier, 0, "test-image");
    psSetDbl(ps, kOfxImageEffectPropRenderScale, 0, c->sx);
    psSetDbl(ps, kOfxImageEffectPropRenderScale, 1, c->sy);
    *img = reinterpret_cast<OfxPropertySetHandle>(ps);
    return kOfxStatOK;
}
OfxStatus hClipReleaseImage(OfxPropertySetHandle img) { delete reinterpret_cast<PropSet*>(img); return kOfxStatOK; }
OfxStatus hClipGetRoD(OfxImageClipHandle ch, OfxTime, OfxRectD* rod) {
    Clip* c = reinterpret_cast<Clip*>(ch);
    rod->x1=c->x1*c->par/c->sx; rod->y1=c->y1/c->sy; rod->x2=c->x2*c->par/c->sx; rod->y2=c->y2/c->sy;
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

OfxStatus renderWin(OfxPlugin* plug, Effect& e, int x1, int y1, int x2, int y2, bool cuda = false, double time=0, double sx=1, double sy=1,bool supplied=false,void* stream=nullptr,int otherGPU=0) {
    PropSet inArgs, outArgs;
    psSetDbl(&inArgs, kOfxPropTime, 0, time);
    psSetInt(&inArgs, "OfxImageEffectPropCudaEnabled", 0, cuda ? 1 : 0);
    if(supplied)psSetPtr(&inArgs,"OfxImageEffectPropCudaStream",0,stream);
    if(otherGPU)psSetInt(&inArgs,"OfxImageEffectPropOpenCLEnabled",0,1);
    int rw[4] = {x1, y1, x2, y2};
    for (int i = 0; i < 4; ++i) psSetInt(&inArgs, kOfxImageEffectPropRenderWindow, i, rw[i]);
    double rs[2] = {sx, sy};
    for (int i = 0; i < 2; ++i) psSetDbl(&inArgs, kOfxImageEffectPropRenderScale, i, rs[i]);
    auto parity_status = plug->mainEntry(kOfxImageEffectActionRender, &e, reinterpret_cast<OfxPropertySetHandle>(&inArgs), reinterpret_cast<OfxPropertySetHandle>(&outArgs));
    if (!cuda && parity_status==kOfxStatOK) {
      auto* c=e.clips.at("Output");
      const char* fn=std::getenv("AC_RENAME_PARITY_RAW");
      if(fn && c->data && c->x2>c->x1 && c->y2>c->y1 && c->components==kOfxImageComponentRGBA && c->depth==kOfxBitDepthFloat) {
        FILE* ff=std::fopen(fn,"ab");
        if(!ff) std::abort();
        size_t bytes=size_t(c->x2-c->x1)*16;
        for(int y=0;y<c->y2-c->y1;++y) if(std::fwrite(static_cast<const char*>(c->data)+ptrdiff_t(y)*c->rowBytes,1,bytes,ff)!=bytes) std::abort();
        std::fclose(ff);
        std::printf("PARITY_FRAME %dx%d %zu bytes\n",c->x2-c->x1,c->y2-c->y1,bytes*size_t(c->y2-c->y1));
      }
    }
    return parity_status;
}

struct Buffer{
 std::vector<anf::Pixel> data;int w,h,pitch,x,y;bool reverse;double par,sx,sy;
 Buffer(int W,int H,int X=0,int Y=0,bool rev=false,double P=1,double Sx=1,double Sy=1):data(size_t(W+3)*H),w(W),h(H),pitch(W+3),x(X),y(Y),reverse(rev),par(P),sx(Sx),sy(Sy){}
 anf::Pixel&at(int i,int j){return data[size_t(reverse?h-1-j:j)*pitch+i];}
 void fill(anf::Pixel p){std::fill(data.begin(),data.end(),p);}
 void bind(Clip&c,bool prem=true){c.x1=x;c.y1=y;c.x2=x+w;c.y2=y+h;c.data=&at(0,0);c.rowBytes=(reverse?-1:1)*pitch*16;c.premult=prem;c.par=par;c.sx=sx;c.sy=sy;}
};
void synthetic(Buffer&b,bool straight=false){
 for(int y=0;y<b.h;++y)for(int x=0;x<b.w;++x){
  float a=(x<b.w/6)?0.f:x<b.w/3?.5f:1.f;
  float r=(x/13+y/11)%2?3.f:-.25f,g=float(x)/b.w,bl=(x==b.w/2||y==b.h/2)?8.f:.1f;
  b.at(x,y)={straight?r:r*a,straight?g:g*a,straight?bl:bl*a,a};
 }
}
bool same(Buffer&a,Buffer&b){for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++)if(std::memcmp(&a.at(x,y),&b.at(x,y),16)!=0)return false;return true;}
double diff(Buffer&a,Buffer&b){double m=0;for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++){float p[4],q[4];std::memcpy(p,&a.at(x,y),16);std::memcpy(q,&b.at(x,y),16);for(int c=0;c<4;c++)m=std::max(m,double(std::abs(p[c]-q[c])));}return m;}
bool fin(Buffer&b){for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){auto p=b.at(x,y);if(!std::isfinite(p.r)||!std::isfinite(p.g)||!std::isfinite(p.b)||!std::isfinite(p.a)||p.a<0||p.a>1)return false;}return true;}
bool alphaSame(Buffer&a,Buffer&b){for(int y=0;y<a.h;y++)for(int x=0;x<a.w;x++)if(a.at(x,y).a!=b.at(x,y).a)return false;return true;}
bool noHidden(Buffer&b){for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){auto p=b.at(x,y);if(p.a==0&&(p.r!=0||p.g!=0||p.b!=0))return false;}return true;}
bool guard(Buffer&b,float v){for(int y=0;y<b.h;y++)for(int x=b.w;x<b.pitch;x++)if(b.at(x,y).r!=v)return false;return true;}
void art(Buffer&b){
 for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){
  float u=float(x)/b.w,v=float(y)/b.h;float r=.15f+.48f*v,g=.31f+.39f*v,bl=.47f+.36f*v;
  // Original synthetic cel landscape: layered hills, thin high-contrast line and translucent glow.
  float ridge=.32f+.09f*std::sin(u*13)+.05f*std::sin(u*23);
  if(v<ridge){r=.05f;g=.15f;bl=.12f;}
  if(std::abs(v-ridge)<.002f){r=.015f;g=.025f;bl=.03f;}
  float ridge2=.2f+.05f*std::cos(u*11+2);
  if(v<ridge2){r=.02f;g=.08f;bl=.09f;}
  float dx=u-.70f,dy=v-.72f,dist=std::sqrt(dx*dx+dy*dy);
  if(dist<.09f){r=1.8f;g=1.25f;bl=.35f;}
  if(dist>=.09f&&dist<.093f){r=.35f;g=.22f;bl=.07f;}
  // Deliberate alpha vignette at left border.
  float a=std::clamp(u*24,0.f,1.f);b.at(x,y)={r*a,g*a,bl*a,a};
 }
}
void rawFile(Buffer&b,const char*path){std::ofstream f(path,std::ios::binary);for(int y=b.h-1;y>=0;y--)for(int x=0;x<b.w;x++)f.write(reinterpret_cast<char*>(&b.at(x,y)),16);}
OfxStatus run(OfxPlugin*p,Effect&e,Buffer&dst,double t=0,bool gpu=false){dst.bind(*e.clips["Output"]);return renderWin(p,e,dst.x,dst.y,dst.x+dst.w,dst.y+dst.h,gpu,t,dst.sx,dst.sy);}
void checkOK(OfxPlugin*p,Effect&e,Buffer&dst,double t,const char*name){check(run(p,e,dst,t)==kOfxStatOK,name);}
void checkMetadata(OfxPlugin*p,Effect&e,bool warp){
 check(std::string(p->pluginIdentifier)==(warp?"com.46slv.animefx.turbulentdisplace.cuda.trial":"com.46slv.animefx.fractalnoise.cuda.trial"),"ID");
 check(getStr(e.props,kOfxPropLabel).find(warp?"Turbulent Displace":"Fractal Noise")!=std::string::npos,"name");
 check(getStr(e.props,kOfxImageEffectPropSupportedPixelDepths)==kOfxBitDepthFloat,"RGBA Float");
 check(e.clips.count("Source")==1&&e.clips.count("Output")==1,"filter clips");
 check(e.paramSet.params.count("seed")&&e.paramSet.params.count("loop")&&e.paramSet.params.count("mix"),"controls present");
 check(getInt(e.props,kOfxImageEffectPropSupportsTiles)==0,"conservative tiles declaration");
 check(getStr(e.props,"OfxImageEffectPropCudaRenderSupported")=="true"&&getStr(e.props,"OfxImageEffectPropCudaStreamSupported")=="true","CUDA trial caps");
}
void renderTests(OfxPlugin*p,bool warp){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);checkMetadata(p,e,warp);
 psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 Buffer src(257,131,-13,7,true,1.25,.75,.5),dst(257,131,-13,7,false,1.25,.75,.5),ref(257,131,-13,7,true,1.25,.75,.5),tmp(257,131,-13,7);
 synthetic(src);src.bind(*e.clips["Source"]);dst.bind(*e.clips["Output"]);dst.fill({-999,-999,-999,-999});
 // Identity of actual DLL path, signed strides, negative origin and proxy/PAR.
 setD(e,"mix",0);checkOK(p,e,dst,2.5,"identity render");check(same(src,dst),"identity bit exact");check(guard(dst,-999),"identity padded guard");
 setD(e,"mix",1);if(warp){setD(e,"amount",0);checkOK(p,e,dst,3,"amount zero");check(same(src,dst),"amount zero exact");setD(e,"amount",20);}
 setD(e,"size",40);setI(e,"octaves",4);setD(e,"speed",.5);setI(e,"seed",1);setD(e,"mix",.75);
 if(!warp){setI(e,"preserve",1);}
 dst.fill({-999,-999,-999,-999});checkOK(p,e,dst,4.25,"default full render");check(fin(dst),"finite HDR output");check(noHidden(dst),"alpha zero no hidden on effected pixels");check(guard(dst,-999),"full guard");
 if(!warp)check(alphaSame(src,dst),"preserve alpha");
 check(diff(src,dst)>1e-3,"changed from source");
 ref.bind(*e.clips["Output"]);ref.fill({-999,-999,-999,-999});
 for(int y=0;y<ref.h;y+=17)for(int x=0;x<ref.w;x+=37)check(renderWin(p,e,ref.x+x,ref.y+y,ref.x+std::min(x+37,ref.w),ref.y+std::min(y+17,ref.h),false,4.25,ref.sx,ref.sy)==kOfxStatOK,"partition render");
 check(same(dst,ref),"full vs tiled bit exact");check(guard(ref,-999),"partition padding");
 ref.fill({-999,-999,-999,-999});check(renderWin(p,e,ref.x+5,ref.y+9,ref.x+29,ref.y+33,false,4.25,ref.sx,ref.sy)==kOfxStatOK,"single ROI");
 bool untouched=true,insideMatch=true;for(int yy=0;yy<ref.h;yy++)for(int xx=0;xx<ref.w;xx++){
  if(xx>=5&&xx<29&&yy>=9&&yy<33)insideMatch&=std::memcmp(&ref.at(xx,yy),&dst.at(xx,yy),16)==0;
  else untouched&=ref.at(xx,yy).r==-999;
 }check(untouched&&insideMatch,"ROI outside untouched and inside exact");
 checkOK(p,e,ref,14,"later");check(diff(dst,ref)>1e-4,"time response");
 checkOK(p,e,ref,4.25,"seek back");check(same(dst,ref),"random seek determinism");
 setI(e,"seed",2);checkOK(p,e,ref,4.25,"seed response");check(diff(dst,ref)>1e-4,"different seed");setI(e,"seed",1);
 setD(e,"loop",2);dst.bind(*e.clips["Output"]);checkOK(p,e,dst,3.25,"loop start");ref.bind(*e.clips["Output"]);checkOK(p,e,ref,3.25+23.976*2,"loop end");check(diff(dst,ref)<.00002,"periodic endpoint 23.976");
 setD(e,"phase",0);setD(e,"offsetX",3);checkOK(p,e,dst,0,"loop zero");
 checkOK(p,e,ref,23.976*2-.002,"loop approach");check(diff(dst,ref)<.002,"periodic seam continuous");setD(e,"offsetX",0);setD(e,"loop",0);
 if(warp){
    setD(e,"pin",16);checkOK(p,e,ref,5,"pin");bool edge=true;for(int y=0;y<src.h;y++)for(int x=0;x<src.w;x++)if(x==0||y==0||x==src.w-1||y==src.h-1)edge&=std::memcmp(&src.at(x,y),&ref.at(x,y),16)==0;check(edge,"outermost pin exact");setD(e,"pin",0);
    setD(e,"amount",300);setI(e,"edge",0);checkOK(p,e,ref,1,"transparent");
    setI(e,"edge",1);checkOK(p,e,dst,1,"clamp");check(diff(dst,ref)>.1,"edge modes differ");
    setI(e,"edge",2);checkOK(p,e,ref,1,"mirror");check(diff(dst,ref)>.1,"mirror differs");
    setI(e,"edge",3);checkOK(p,e,ref,1,"wrap");check(diff(dst,ref)>.1,"wrap differs");
    setI(e,"direction",3);checkOK(p,e,ref,1,"radial finite");check(fin(ref),"radial finite pixels");
 }else{
    setI(e,"mode",1);checkOK(p,e,dst,1,"add HDR");check(alphaSame(src,dst),"add alpha");bool hdr=false,neg=false;for(int y=0;y<dst.h;y++)for(int x=0;x<dst.w;x++){auto z=dst.at(x,y);hdr|=z.r>1||z.b>1;neg|=z.r<0;}check(hdr&&neg,"signed HDR survives");
    setI(e,"mode",2);checkOK(p,e,ref,1,"multiply");check(alphaSame(src,ref),"multiply alpha");
    setI(e,"mode",0);setI(e,"preserve",0);setD(e,"mix",1);checkOK(p,e,dst,1,"opaque generated");bool opaque=true;for(int y=0;y<dst.h;y++)for(int x=0;x<dst.w;x++)opaque&=dst.at(x,y).a==1;check(opaque,"generated opaque");
 }
 // Straight input with no effect should convert to PMA output, not clamp HDR.
 synthetic(src,true);src.bind(*e.clips["Source"],false);dst.bind(*e.clips["Output"]);setD(e,"mix",0);checkOK(p,e,dst,0,"straight to premul");auto px=src.at(src.w/4,9);auto out=dst.at(src.w/4,9);check_near(out.r,px.r*px.a,1e-6f,"premul correct");check(noHidden(dst),"straight transparent hidden removed");
 check(run(p,e,dst,0,true)!=kOfxStatOK,"GPU request with CPU buffer safely fails");
 // Nonfinite effect processing is sanitized; a true identity intentionally preserves original storage.
 src.at(src.w/2,src.h/2).r=std::numeric_limits<float>::infinity();setD(e,"mix",1);if(warp)setD(e,"amount",8);else{setI(e,"mode",1);}
 checkOK(p,e,dst,0,"nonfinite processed");check(fin(dst),"nonfinite sanitization");
 PropSet cp;
 check(p->mainEntry(kOfxImageEffectActionGetClipPreferences,&e,nullptr,reinterpret_cast<OfxPropertySetHandle>(&cp))==kOfxStatOK,"clip preferences");
 check(getInt(cp,kOfxImageEffectFrameVarying)==1&&getInt(cp,kOfxImageClipPropContinuousSamples)==1,"time-varying and subframe declared");
 // RoD and RoI preserve canonical source coordinates.
 PropSet in,outp;psSetDbl(&in,kOfxPropTime,0,9);check(p->mainEntry(kOfxImageEffectActionGetRegionOfDefinition,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&outp))==kOfxStatOK,"RoD query");
 check_near(float(outp.find(kOfxImageEffectPropRegionOfDefinition,0)->d),float(src.x*src.par/src.sx),1e-5f,"canonical RoD");
 check(p->mainEntry(kOfxImageEffectActionGetRegionsOfInterest,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&outp))==kOfxStatOK,"RoI query");
 // OFX buffer alias guard: if a host supplies overlapping CPU storage, snapshot input.
 Buffer alias(73,41),expected(73,41);synthetic(alias);alias.bind(*e.clips["Source"]);setD(e,"mix",.7);if(warp)setD(e,"amount",10);else{setI(e,"mode",0);setI(e,"preserve",0);}
 checkOK(p,e,expected,7.5,"nonaliased reference");alias.bind(*e.clips["Output"]);checkOK(p,e,alias,7.5,"aliased source/destination");check(same(alias,expected),"alias snapshot exact");
 check(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr)==kOfxStatOK,"destroy instance");
}
void genTests(OfxPlugin*p){
 Effect e;initEffect(p,e,kOfxImageEffectContextGenerator);check(e.clips.count("Source")==0&&e.clips.count("Output")==1,"generator clip contract");
 Buffer dst(320,180);dst.bind(*e.clips["Output"]);
 psSetDbl(&e.props,kOfxImageEffectPropProjectExtent,0,320);psSetDbl(&e.props,kOfxImageEffectPropProjectExtent,1,180);
 checkOK(p,e,dst,0,"generator render");bool opaque=true;for(int y=0;y<dst.h;y++)for(int x=0;x<dst.w;x++)opaque&=dst.at(x,y).a==1;check(opaque,"gen coverage");
 setD(e,"mix",.5);checkOK(p,e,dst,1,"generator half");check_near(dst.at(30,30).a,.5,1e-6,"gen opacity");
}
void bench(OfxPlugin*p,bool warp,const char*dir){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 Buffer src(1920,1080),dst(1920,1080);synthetic(src);src.bind(*e.clips["Source"]);dst.bind(*e.clips["Output"]);setD(e,"size",96);setI(e,"octaves",4);
 if(warp){setD(e,"amount",18);setD(e,"pin",12);}else{setI(e,"preserve",0);}
 checkOK(p,e,dst,0,"FHD warm");
 std::vector<double> ms;for(int i=0;i<6;i++){auto a=std::chrono::steady_clock::now();checkOK(p,e,dst,i+1,"FHD timed render");auto b=std::chrono::steady_clock::now();ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
 std::sort(ms.begin(),ms.end());std::printf("BENCH %s FHD 4-host-threads med=%.3f ms min=%.3f max=%.3f all=",warp?"warp":"noise",(ms[2]+ms[3])*.5,ms.front(),ms.back());for(auto t:ms)std::printf("%.3f,",t);std::puts("");
 Buffer small(640,360),out(640,360);art(small);small.bind(*e.clips["Source"]);out.bind(*e.clips["Output"]);checkOK(p,e,out,7,"preview render");rawFile(out,(std::string(dir)+(warp?"/warp.rgba":"/noise.rgba")).c_str());if(warp)rawFile(small,(std::string(dir)+"/source.rgba").c_str());else{setI(e,"mode",2);setD(e,"mix",.36);checkOK(p,e,out,7,"noise composite preview");rawFile(out,(std::string(dir)+"/noise-multiply.rgba").c_str());}
}
}
struct RouteStats{int grid,noise,warp,copy,alloc,free,snapshot,sync,record;unsigned long long in,out,stream;int x1,y1,x2,y2;};
void gpuRoutes(OfxPlugin*p,bool warp,void(*reset)(),void(*stats)(RouteStats*)){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 auto*src=e.clips["Source"];auto*dst=e.clips["Output"];
 for(auto*c:{src,dst}){c->x1=-17;c->y1=9;c->x2=176;c->y2=86;c->rowBytes=193*16+4;c->par=1.5;c->sx=.75;c->sy=.5;}
 src->data=reinterpret_cast<void*>(0x100000000000ull+uint64_t(76)*src->rowBytes);src->rowBytes=-src->rowBytes;
 dst->data=reinterpret_cast<void*>(0x100004000000ull);
 void*stream=reinterpret_cast<void*>(0x420);
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"OFX actual GPU branch");
 RouteStats a{};stats(&a);check(a.grid==1&&((warp&&a.warp==1)||(!warp&&a.noise==1))&&a.alloc==1&&a.free==1,"OFX dispatched grid and image");
 check(a.sync==0&&a.record==1&&a.stream==0x420,"OFX passed exact host stream and no sync");
 check(a.in==reinterpret_cast<uintptr_t>(src->data)&&a.out==reinterpret_cast<uintptr_t>(dst->data)&&a.x1==-9&&a.y1==14&&a.x2==81&&a.y2==63,"OFX pointer metadata and ROI");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,false,nullptr)==kOfxStatOK,"OFX missing stream property");stats(&a);check(a.sync==1&&a.record==0,"OFX absent stream sync");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,nullptr)==kOfxStatOK,"OFX explicit null stream property");stats(&a);check(a.sync==0&&a.record==1,"OFX explicit default stream asynchronous");
 setD(e,"mix",0);reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"OFX noop device copy");
 stats(&a);check(a.copy==1&&a.alloc==0&&a.grid==0,"OFX copy no grid");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream,1)==kOfxStatErrUnsupported,"OFX incompatible simultaneous GPU flags");
 stats(&a);check(a.grid==0&&a.copy==0,"OFX rejected backend before dispatch");
 src->data=reinterpret_cast<void*>(0x12340000);
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)!=kOfxStatOK,"OFX non-device source rejected");
 stats(&a);check(a.grid==0&&a.copy==0,"OFX bad source no dispatch");
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
 if(!warp){
  Effect g;initEffect(p,g,kOfxImageEffectContextGenerator);auto*z=g.clips["Output"];z->x1=0;z->y1=0;z->x2=32;z->y2=24;z->rowBytes=32*16;z->data=reinterpret_cast<void*>(0x100004000000ull);
  setD(g,"mix",0);reset();check(renderWin(p,g,0,0,32,24,true,0,1,1,true,stream)==kOfxStatOK,"OFX generator transparent GPU noop");stats(&a);check(a.copy==1&&a.in==0,"OFX generator no fake source");
 }
}
int main(int argc,char**argv){
 if(argc!=3)return 2;initHost();
#ifdef _WIN32
 HMODULE m=LoadLibraryA(argv[1]);if(!m)return 3;
 auto count=reinterpret_cast<int(*)()>(GetProcAddress(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(m,"OfxGetPlugin"));
#else
 HMODULE m=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!m){std::puts(dlerror());return 3;}
 auto count=reinterpret_cast<int(*)()>(dlsym(m,"OfxGetNumberOfPlugins"));auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(m,"OfxGetPlugin"));
#endif
 if(!count||!get)return 4;
#ifndef _WIN32
 if(std::getenv("ANF_GPU_ROUTE_ONLY")){
  auto reset=reinterpret_cast<void(*)()>(dlsym(m,"anf_test_reset"));auto stats=reinterpret_cast<void(*)(RouteStats*)>(dlsym(m,"anf_test_stats"));if(!reset||!stats)return 5;
  for(int i=0;i<2;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");gpuRoutes(p,i==1,reset,stats);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
  std::printf("OFX DEVICE ROUTE %d checks / %d fail (fake driver, no GPU execution)\n",g_checks,g_fails);return g_fails?1:0;
 }
#endif
 check(count()==2,"two independent IDs");check(get(2)==nullptr,"invalid index");
 for(int i=0;i<2;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load suites");renderTests(p,i==1);if(!i)genTests(p);if(!std::getenv("ANF_SKIP_BENCH"))bench(p,i==1,argv[2]);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
 std::printf("CHECKS %d FAIL %d\n",g_checks,g_fails);return g_fails?1:0;
}
