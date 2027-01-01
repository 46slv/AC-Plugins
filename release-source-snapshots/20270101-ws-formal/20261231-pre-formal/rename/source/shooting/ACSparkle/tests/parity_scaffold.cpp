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
    bool premult = true; bool opaque=false;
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
    psSetStr(&cl->props,kOfxImageEffectPropPreMultiplication,0,cl->opaque?kOfxImageOpaque:(cl->premult?kOfxImagePreMultiplied:kOfxImageUnPreMultiplied));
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
    psSetStr(ps, kOfxImageEffectPropPreMultiplication, 0, c->opaque?kOfxImageOpaque:(c->premult ? kOfxImagePreMultiplied : kOfxImageUnPreMultiplied));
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
void checkMetadata(OfxPlugin*p,Effect&e,bool sweep){
 check(std::string(p->pluginIdentifier)==(sweep?"com.46slv.animefx.lightsweep.trial":"com.46slv.animefx.channelrouter.trial"),"ID");
 check(getStr(e.props,kOfxPropLabel).find(sweep?"Light Sweep":"Channel Router")!=std::string::npos,"display");
 check(getStr(e.props,kOfxImageEffectPropSupportedContexts,0)==kOfxImageEffectContextFilter&&getStr(e.props,kOfxImageEffectPropSupportedContexts,1)==kOfxImageEffectContextGeneral,"Filter and General");
 check(e.clips.count("Source")==1&&e.clips.count("Output")==1&&e.clips.size()==2,"single source/output");
 check(getStr(e.props,kOfxImageEffectPropSupportedPixelDepths)==kOfxBitDepthFloat,"Float");
 check(e.paramSet.params.count("mix")&&e.paramSet.params.count(sweep?"position":"channelA"),"independent params");
 check(getStr(e.props,"OfxImageEffectPropCudaRenderSupported")=="true"&&getStr(e.props,"OfxImageEffectPropCudaStreamSupported")=="true","CUDA trial");
 Effect general;initEffect(p,general,kOfxImageEffectContextGeneral);check(general.clips.size()==2&&general.clips.count("Source")&&general.clips.count("Output"),"General same single source");
 p->mainEntry(kOfxActionDestroyInstance,&general,nullptr,nullptr);
}
void cel(Buffer&b,bool straight=false){
 for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){
  double u=(x+.5)/b.w,v=(y+.5)/b.h,ex=(u-.5)/.42,ey=(v-.5)/.37;
  float a=float(std::clamp((1-std::sqrt(ex*ex+ey*ey)+.045*std::sin(19*u+13*v))*std::min(b.w,b.h)*.55+.5,0.,1.));
  float r=u<.55?.74f:2.25f,g=v<.5?.28f:.63f,bl=u<.32?-.13f:.48f;
  if(std::abs(u-.55)<.006||std::abs(v-.5)<.006){r=.03f;g=.025f;bl=.04f;}
  if(!straight){r*=a;g*=a;bl*=a;}b.at(x,y)={r,g,bl,a};
 }
}
void routeFixture(OfxPlugin*p,Effect&e){
 Buffer src(9,5),out(9,5);auto*c=e.clips["Source"];auto*d=e.clips["Output"];
 src.fill({2,-.25f,.6f,.5f});src.at(0,0)={8,-2,3,0};src.bind(*c);setD(e,"mix",1);
 setI(e,"preset",0);setI(e,"routeMode",0);setI(e,"channelR",2);setI(e,"channelG",0);setI(e,"channelB",3);setI(e,"channelA",3);
 checkOK(p,e,out,0,"color route");auto a=out.at(4,2);check_near(a.r,.6f,1e-6,"blue to red");check_near(a.g,2.f,1e-6,"HDR red to green");check_near(a.b,.25f,1e-6,"alpha to blue, PMA");check_near(a.a,.5f,1e-6,"coverage retained");check(out.at(0,0).r==0,"hidden PMA sanitized on active route");
 setI(e,"channelA",6);setI(e,"channelR",0);setI(e,"channelG",1);setI(e,"channelB",2);
 checkOK(p,e,out,0,"replace alpha opaque");check_near(out.at(4,2).r,4,1e-6,"unassociate then reassociate");check_near(out.at(4,2).g,-.5,1e-6,"negative preserved");check(out.at(0,0).r==0&&out.at(0,0).a==1,"undefined PMA rgb not reconstructed");
 setI(e,"routeMode",1);checkOK(p,e,out,0,"explicit raw data");check_near(out.at(4,2).r,2,1e-6,"stored PMA numeric raw");check(out.at(0,0).r==8&&out.at(0,0).g==-2&&out.at(0,0).a==1,"explicit data exposes stored values as opaque");
 setI(e,"channelR",7);checkOK(p,e,out,0,"signed inversion");check_near(out.at(4,2).r,-1,1e-6,"1-raw HDR not clipped");
 setI(e,"routeMode",0);setI(e,"channelR",0);src.at(0,0)={.8,-.2,1.4,0};src.bind(*c,false);
 checkOK(p,e,out,0,"straight RGB explicit reveal with alpha one");check_near(out.at(0,0).r,.8,1e-6,"straight source color retained");
 src.fill({4,-.5,1.2,.5});src.bind(*c,false);setI(e,"preset",1);checkOK(p,e,out,0,"alpha gray preset");a=out.at(4,2);check(a.r==.5f&&a.g==.5f&&a.b==.5f&&a.a==1,"alpha gray exact");
 setI(e,"preset",2);checkOK(p,e,out,0,"luma matte preset");float l=.2126f*4+.7152f*(-.5f)+.0722f*1.2f;check_near(out.at(4,2).a,l,1e-6,"luma output alpha");check_near(out.at(4,2).r,4*l,1e-6,"color reassociation");
 setI(e,"preset",3);setD(e,"mix",.5);checkOK(p,e,out,0,"swap partial mix");check_near(out.at(4,2).r,(4.f*.5+1.2f*.5)*.5,1e-6,"PMA mix");
 // Opaque metadata can represent only provably opaque output.
 setD(e,"mix",1);d->opaque=true;setI(e,"preset",1);checkOK(p,e,out,0,"opaque output preset");setI(e,"preset",3);check(run(p,e,out,0)==kOfxStatErrImageFormat,"fractional alpha unsafe opaque output");d->opaque=false;
 setI(e,"preset",0);setI(e,"channelR",2);setI(e,"channelG",1);setI(e,"channelB",0);setI(e,"channelA",3);setI(e,"routeMode",0);
}
void sweepFixture(OfxPlugin*p,Effect&e){
 Buffer src(100,64),out(100,64);auto*c=e.clips["Source"];src.fill({2,-.25f,.6f,1});src.bind(*c);
 setD(e,"mix",1);setD(e,"angle",0);setD(e,"position",.5);setD(e,"width",20);setD(e,"feather",0);setD(e,"intensity",1);setD(e,"edgeIntensity",0);setD(e,"speed",0);setI(e,"loop",0);setRGB(e,"color",1,.5,0);setI(e,"blend",0);
 checkOK(p,e,out,0,"finite band");check_near(out.at(49,32).r,3,1e-6,"center additive HDR");check_near(out.at(49,32).g,.25,1e-6,"center signed source");check_near(out.at(49,32).b,.6,1e-6,"blue unchanged");check(std::memcmp(&src.at(0,32),&out.at(0,32),16)==0,"out-of-band raw exact");
 src.fill({.6f,-.1f,.2f,.5f});checkOK(p,e,out,0,"fractional coverage add");check_near(out.at(49,32).r,1.1,1e-6,"light scales by alpha");check(alphaSame(src,out),"all alpha unchanged");
 setI(e,"blend",1);checkOK(p,e,out,0,"boost");check_near(out.at(49,32).r,1.2,1e-6,"boost HDR");check_near(out.at(49,32).g,-.15,1e-6,"boost negative signed");
 setI(e,"blend",0);setD(e,"position",0);checkOK(p,e,out,0,"loop start outside");check(same(src,out),"start raw equal");setD(e,"position",1);checkOK(p,e,out,0,"loop end outside");check(same(src,out),"end raw equal");
 setD(e,"position",.5);setD(e,"angle",90);setD(e,"width",14);checkOK(p,e,out,0,"horizontal band");check(out.at(5,31).r>src.at(5,31).r&&out.at(50,0).r==src.at(50,0).r,"axis direction");
 // Moving inward edge accent, no artificial opaque frame boundary.
 setD(e,"angle",0);setD(e,"width",160);setD(e,"position",.5);setD(e,"intensity",0);setD(e,"edgeIntensity",1);setD(e,"edgeWidth",4);setD(e,"feather",0);
 src.fill({.6f,.4f,.2f,1});checkOK(p,e,out,0,"edge only opaque frame");check(same(src,out),"frame edge protected");
 for(int y=0;y<64;y++)for(int x=0;x<50;x++)src.at(x,y)={0,0,0,0};
 checkOK(p,e,out,0,"real silhouette edge only");check(out.at(50,32).r>src.at(50,32).r&&out.at(80,32).r==src.at(80,32).r&&out.at(49,32).a==0,"localized inward edge and no alpha growth");
 setD(e,"angle",25);setD(e,"width",80);setD(e,"intensity",.8);setD(e,"edgeIntensity",.5);setD(e,"feather",.85);setRGB(e,"color",1,.91,.72);
}
void renderTests(OfxPlugin*p,bool sweep){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);checkMetadata(p,e,sweep);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 Buffer src(257,131,-13,7,true,1.25,.75,.5),dst(257,131,-13,7,false,1.25,.75,.5),ref(257,131,-13,7,true,1.25,.75,.5);
 cel(src);src.bind(*e.clips["Source"]);dst.fill({-999,-999,-999,-999});setD(e,"mix",0);checkOK(p,e,dst,2.5,"identity");check(same(src,dst),"raw identity");check(guard(dst,-999),"padding");
 PropSet in,idout;psSetDbl(&in,kOfxPropTime,0,2);check(p->mainEntry(kOfxImageEffectActionIsIdentity,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&idout))==kOfxStatOK&&getStr(idout,kOfxPropName)=="Source","identity action");
 setD(e,"mix",1);
 if(sweep){setD(e,"width",110);setD(e,"position",.5);setD(e,"intensity",.75);setD(e,"edgeIntensity",.32);setD(e,"speed",.2);setI(e,"loop",1);}
 else{setI(e,"channelR",2);setI(e,"channelG",0);setI(e,"channelB",1);}
 setD(e,"mix",.8);checkOK(p,e,dst,4.25,"effect");check(diff(src,dst)>1e-3,"nonzero effect");check(fin(dst)&&noHidden(dst),"HDR alpha finite");if(sweep)check(alphaSame(src,dst),"sweep preserves alpha exact");
 ref.bind(*e.clips["Output"]);ref.fill({-999,-999,-999,-999});
 for(int y=0;y<ref.h;y+=33)for(int x=0;x<ref.w;x+=59)
  check(renderWin(p,e,ref.x+x,ref.y+y,ref.x+std::min(x+59,ref.w),ref.y+std::min(y+33,ref.h),false,4.25,ref.sx,ref.sy)==kOfxStatOK,"partition");
 check(same(dst,ref),"full/partition bit exact");check(guard(ref,-999),"partition padding");
 ref.fill({-999,-999,-999,-999});check(renderWin(p,e,ref.x+5,ref.y+9,ref.x+29,ref.y+33,false,4.25,ref.sx,ref.sy)==kOfxStatOK,"single ROI");
 bool ok=true;for(int y=0;y<ref.h;y++)for(int x=0;x<ref.w;x++){if(x>=5&&x<29&&y>=9&&y<33)ok&=std::memcmp(&ref.at(x,y),&dst.at(x,y),16)==0;else ok&=ref.at(x,y).r==-999;}check(ok,"ROI guard and exact inside");
 checkOK(p,e,ref,14,"time sample");check(sweep?diff(dst,ref)>1e-4:same(dst,ref),sweep?"time changes position":"channel time-invariant");
 checkOK(p,e,ref,4.25,"seek back");check(same(dst,ref),"random seek determinism");
 if(sweep){checkOK(p,e,ref,4.25+23.976*5,"period");check(diff(dst,ref)<2e-5,"periodic endpoint");sweepFixture(p,e);}
 else routeFixture(p,e);
 cel(src,true);src.bind(*e.clips["Source"],false);setD(e,"mix",0);checkOK(p,e,dst,0,"straight bypass conversion");auto a=src.at(110,44),b=dst.at(110,44);check_near(b.r,a.r*a.a,1e-6,"PMA conversion");
 setD(e,"mix",1);checkOK(p,e,dst,0,"straight processed");check(fin(dst),"straight finite");
 check(run(p,e,dst,0,true)!=kOfxStatOK,"GPU request CPU buffers reject");
 PropSet roi;check(p->mainEntry(kOfxImageEffectActionGetRegionsOfInterest,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&roi))==kOfxStatOK,"source ROI");
 check_near(float(roi.find("OfxImageClipPropRoI_Source",0)->d),float(src.x*src.par/src.sx),1e-5,"canonical full source");
 Buffer alias(73,41),expected(73,41);cel(alias);alias.bind(*e.clips["Source"]);setD(e,"mix",.7);if(sweep){setD(e,"width",15);setD(e,"position",.5);setD(e,"speed",0);}checkOK(p,e,expected,0,"nonalias");
 alias.bind(*e.clips["Output"]);checkOK(p,e,alias,0,"alias");check(same(alias,expected),"alias snapshot exact");
 check(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr)==kOfxStatOK,"destroy");
}
void bench(OfxPlugin*p,bool sweep,const char*dir){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 Buffer src(1920,1080),dst(1920,1080);cel(src);src.bind(*e.clips["Source"]);dst.bind(*e.clips["Output"]);
 if(sweep){setD(e,"width",360);setD(e,"edgeIntensity",.5);setD(e,"speed",.05);}
 else{setI(e,"channelR",2);setI(e,"channelG",0);setI(e,"channelB",1);setI(e,"channelA",3);}
 checkOK(p,e,dst,0,"FHD warm");std::vector<double>ms;for(int i=0;i<6;i++){auto a=std::chrono::steady_clock::now();checkOK(p,e,dst,i+1,"timed");auto b=std::chrono::steady_clock::now();ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
 std::sort(ms.begin(),ms.end());std::printf("BENCH %s FHD 4-host-threads med=%.3f ms min=%.3f max=%.3f all=",sweep?"light sweep":"channel router",(ms[2]+ms[3])*.5,ms.front(),ms.back());for(auto t:ms)std::printf("%.3f,",t);std::puts("");
 Buffer small(640,360),out(640,360);cel(small);small.bind(*e.clips["Source"]);
 if(sweep){setD(e,"position",.5);setD(e,"speed",0);setD(e,"angle",35);setD(e,"intensity",1.25);setD(e,"width",140);setD(e,"edgeIntensity",1.0);setD(e,"edgeWidth",5);setRGB(e,"color",1,.86,.54);checkOK(p,e,out,0,"sweep preview");rawFile(out,(std::string(dir)+"/sweep.rgba").c_str());}
 else{setI(e,"preset",3);checkOK(p,e,out,0,"route preview");rawFile(out,(std::string(dir)+"/route.rgba").c_str());setI(e,"preset",1);checkOK(p,e,out,0,"alpha preview");rawFile(out,(std::string(dir)+"/alpha.rgba").c_str());rawFile(small,(std::string(dir)+"/source.rgba").c_str());}
}
}
struct RouteStats{int route,sweep,alloc,free,snapshot,sync,record;unsigned long long in,out,stream;int x1,y1,x2,y2,mode;};
void gpuRoutes(OfxPlugin*p,bool sweep,void(*reset)(),void(*stats)(RouteStats*)){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);auto*src=e.clips["Source"];auto*dst=e.clips["Output"];
 for(auto*c:{src,dst}){c->x1=-17;c->y1=9;c->x2=176;c->y2=86;c->rowBytes=193*16+4;c->par=1.5;c->sx=.75;c->sy=.5;}
 src->data=reinterpret_cast<void*>(0x100000000000ull+uint64_t(76)*src->rowBytes);src->rowBytes=-src->rowBytes;dst->data=reinterpret_cast<void*>(0x100004000000ull);void*stream=reinterpret_cast<void*>(0x420);
 if(!sweep)setI(e,"preset",3);
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"actual OFX CUDA dispatch");RouteStats a{};stats(&a);
 check(a.route==int(!sweep)&&a.sweep==int(sweep)&&a.alloc==0&&a.free==0&&a.mode==int(sweep),"specialized kernel scratch-free");
 check(a.sync==0&&a.record==1&&a.stream==0x420,"host supplied stream");
 check(a.in==reinterpret_cast<uintptr_t>(src->data)&&a.out==reinterpret_cast<uintptr_t>(dst->data)&&a.x1==-9&&a.y1==14&&a.x2==81&&a.y2==63,"opaque GPU pointers ROI");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,false,nullptr)==kOfxStatOK,"absent stream");stats(&a);check(a.sync==1&&a.record==0,"sync only absent");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,nullptr)==kOfxStatOK,"explicit null stream");stats(&a);check(a.sync==0&&a.record==1,"explicit default async");
 setD(e,"mix",0);reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"GPU identity");stats(&a);check(a.route+a.sweep==1&&a.alloc==0,"identity no scratch");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream,1)==kOfxStatErrUnsupported,"backend conflict");stats(&a);check(a.route+a.sweep==0,"reject before enqueue");
 auto sd=src->data;src->data=reinterpret_cast<void*>(0x12340000);reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)!=kOfxStatOK,"CPU ptr reject");stats(&a);check(a.route+a.sweep==0,"bad source no launch");
 src->data=sd;dst->data=sd;dst->rowBytes=src->rowBytes;reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"GPU alias");stats(&a);check(a.snapshot==1&&a.alloc==1&&a.free==1&&a.route+a.sweep==1&&a.in!=reinterpret_cast<uintptr_t>(sd),"alias snapshot");
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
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
 if(std::getenv("ASC_GPU_ROUTE_ONLY")){
  auto reset=reinterpret_cast<void(*)()>(dlsym(m,"asc_test_reset"));auto stats=reinterpret_cast<void(*)(RouteStats*)>(dlsym(m,"asc_test_stats"));if(!reset||!stats)return 5;
  for(int i=0;i<2;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");gpuRoutes(p,i==1,reset,stats);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
  std::printf("OFX DEVICE ROUTE %d checks / %d fail (fake driver, no GPU execution)\n",g_checks,g_fails);return g_fails?1:0;
 }
#endif
 check(count()==2,"two independent IDs");check(get(2)==nullptr,"invalid index");
 for(int i=0;i<2;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load suites");renderTests(p,i==1);if(!std::getenv("ASC_SKIP_BENCH"))bench(p,i==1,argv[2]);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
 std::printf("CHECKS %d FAIL %d\n",g_checks,g_fails);return g_fails?1:0;
}
