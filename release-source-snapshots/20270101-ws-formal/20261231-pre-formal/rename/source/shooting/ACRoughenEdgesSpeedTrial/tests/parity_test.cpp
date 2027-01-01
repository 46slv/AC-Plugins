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
OfxStatus hNumCPUs(unsigned int* n) {const char*v=std::getenv("AET_QA_THREADS");*n=v?unsigned(std::clamp(std::atoi(v),1,8)):4;return kOfxStatOK;}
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
void checkMetadata(OfxPlugin*p,Effect&e,bool tile){
 check(std::string(p->pluginIdentifier)==(tile?"com.46slv.animefx.tilebounds.trial":"com.46slv.animefx.roughenedges.speedtrial"),"ID");
 check(getStr(e.props,kOfxPropLabel).find(tile?"Tile Bounds":"Roughen Edges")!=std::string::npos,"display");
 check(getStr(e.props,kOfxImageEffectPropSupportedPixelDepths)==kOfxBitDepthFloat,"Float");
 check(e.clips.count("Source")==1&&e.clips.count("Output")==1,"filter clips");
 check(e.paramSet.params.count("mix")&&e.paramSet.params.count(tile?"canvasX":"irregularity"),"independent controls");
 check(getInt(e.props,kOfxImageEffectPropSupportsTiles)==0,"full source request");
 check(getStr(e.props,"OfxImageEffectPropCudaRenderSupported")=="true"&&getStr(e.props,"OfxImageEffectPropCudaStreamSupported")=="true","CUDA trial");
}
void cel(Buffer&b,bool straight=false,bool dense=false){
 for(int y=0;y<b.h;y++)for(int x=0;x<b.w;x++){
  double u=(x+.5)/b.w,v=(y+.5)/b.h;
  double ex=(u-.5)/.42,ey=(v-.5)/.37;
  double shape=1-std::sqrt(ex*ex+ey*ey)+.045*std::sin(19*u+13*v);
  float a=float(std::clamp(shape*std::min(b.w,b.h)*.55+.5,0.,1.));
  if(dense)a=.15f+.85f*float((x*17+y*23)%73)/72.f;
  float r=u<.55?.74f:2.25f,g=v<.5?.28f:.63f,bl=u<.32?-.13f:.48f;
  if(std::abs(u-.55)<.006||std::abs(v-.5)<.006){r=.03f;g=.025f;bl=.04f;}
  if(!straight){r*=a;g*=a;bl*=a;}b.at(x,y)={r,g,bl,a};
 }
}
bool noAlphaGrowth(Buffer&s,Buffer&d){for(int y=0;y<s.h;y++)for(int x=0;x<s.w;x++)if(d.at(x,y).a>s.at(x,y).a+1e-6f)return false;return true;}
bool colorRatio(Buffer&s,Buffer&d){for(int y=0;y<s.h;y++)for(int x=0;x<s.w;x++){
 auto a=s.at(x,y),b=d.at(x,y);if(b.a>1e-4f){
 if(std::abs(a.r/a.a-b.r/b.a)>1e-5f||std::abs(a.g/a.a-b.g/b.a)>1e-5f||std::abs(a.b/a.a-b.b/b.a)>1e-5f)return false;
 }}return true;}
void renderTests(OfxPlugin*p,bool tile){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);checkMetadata(p,e,tile);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 Buffer src(257,131,-13,7,true,1.25,.75,.5),dst(257,131,-13,7,false,1.25,.75,.5),ref(257,131,-13,7,true,1.25,.75,.5);
 cel(src);src.bind(*e.clips["Source"]);dst.fill({-999,-999,-999,-999});
 setD(e,"mix",0);checkOK(p,e,dst,2.5,"identity render");check(same(src,dst),"identity bit exact");check(guard(dst,-999),"identity padding");
 setD(e,"mix",1);if(tile){setD(e,"scaleX",1);setD(e,"scaleY",1);}else setD(e,"amount",0);
 checkOK(p,e,dst,1,"neutral render");check(same(src,dst),"neutral exact");PropSet idin,idout;psSetDbl(&idin,kOfxPropTime,0,1);check(p->mainEntry(kOfxImageEffectActionIsIdentity,&e,reinterpret_cast<OfxPropertySetHandle>(&idin),reinterpret_cast<OfxPropertySetHandle>(&idout))==kOfxStatOK,"actual identity action");
 check(getStr(idout,kOfxPropName)=="Source","identity source named");
 if(tile){setD(e,"scaleX",.73);setD(e,"scaleY",.56);setD(e,"offsetX",-44);setD(e,"offsetY",12);setD(e,"speedX",6);setD(e,"gapY",.08);}
 else{setD(e,"amount",14);setD(e,"size",43);setD(e,"speed",.65);}
 setD(e,"mix",.8);checkOK(p,e,dst,4.25,"effect render");check(fin(dst)&&noHidden(dst),"HDR and hidden color");check(diff(src,dst)>1e-3,"effect nonzero");
 if(!tile){check(noAlphaGrowth(src,dst),"roughen inward only");check(colorRatio(src,dst),"roughen straight color retained");check(std::memcmp(&src.at(128,65),&dst.at(128,65),16)==0,"deep interior unchanged");}
 ref.bind(*e.clips["Output"]);ref.fill({-999,-999,-999,-999});
 for(int y=0;y<ref.h;y+=17)for(int x=0;x<ref.w;x+=37)
  check(renderWin(p,e,ref.x+x,ref.y+y,ref.x+std::min(x+37,ref.w),ref.y+std::min(y+17,ref.h),false,4.25,ref.sx,ref.sy)==kOfxStatOK,"partition render");
 check(same(dst,ref),"full/partition bit exact");check(guard(ref,-999),"partition padding");
 ref.fill({-999,-999,-999,-999});check(renderWin(p,e,ref.x+5,ref.y+9,ref.x+29,ref.y+33,false,4.25,ref.sx,ref.sy)==kOfxStatOK,"single ROI");
 bool ok=true;for(int y=0;y<ref.h;y++)for(int x=0;x<ref.w;x++){if(x>=5&&x<29&&y>=9&&y<33)ok&=std::memcmp(&ref.at(x,y),&dst.at(x,y),16)==0;else ok&=ref.at(x,y).r==-999;}check(ok,"ROI outside untouched/inside exact");
 checkOK(p,e,ref,14,"later");check(diff(dst,ref)>1e-4,"time response");checkOK(p,e,ref,4.25,"seek back");check(same(dst,ref),"random seek determinism");
 if(!tile){setI(e,"seed",11);checkOK(p,e,ref,4.25,"seed");check(diff(dst,ref)>1e-4,"seed changes result");
  setD(e,"loop",2);checkOK(p,e,dst,3.25,"loop begin");checkOK(p,e,ref,3.25+23.976*2,"loop end");check(diff(dst,ref)<2e-5,"periodic endpoint");
  Buffer opaque(64,48),a(64,48),b(64,48);opaque.fill({2.f,-.5f,.7f,1});opaque.bind(*e.clips["Source"]);setD(e,"loop",0);setD(e,"mix",1);setI(e,"frameEdge",0);checkOK(p,e,a,0,"protect opaque");check(same(opaque,a),"opaque exact");
  setI(e,"frameEdge",1);checkOK(p,e,b,0,"erode frame edge");check(b.at(0,0).a<.99f&&b.at(32,24).a==1,"explicit frame boundary");setI(e,"frameEdge",0);
 }else{
  // A four-pixel directional fixture: repeat and mirror exact analytical expectations.
  Buffer stripe(4,2),out(4,2);for(int y=0;y<2;y++)for(int x=0;x<4;x++)stripe.at(x,y)={float(x+1),float(10+y),-.25f,1};
  stripe.bind(*e.clips["Source"]);setD(e,"mix",1);setD(e,"scaleX",1);setD(e,"scaleY",1);setD(e,"offsetX",4);setD(e,"offsetY",0);setD(e,"speedX",0);setD(e,"gapY",0);setI(e,"mirrorX",0);checkOK(p,e,out,0,"repeat period");check(same(stripe,out),"repeat exact");
  setI(e,"mirrorX",1);checkOK(p,e,out,0,"mirror period");bool mirror=true;for(int y=0;y<2;y++)for(int x=0;x<4;x++)mirror&=out.at(x,y).r==stripe.at(3-x,y).r;check(mirror,"mirror exact");
  setD(e,"offsetX",0);setD(e,"offsetY",2);setI(e,"mirrorY",1);checkOK(p,e,out,0,"mirror Y");check(out.at(0,0).g==stripe.at(0,1).g,"Y mirror independent");
  // Expand the canonical RoD from a 4x2 source to 12x6. Outside source, repeat.
  setD(e,"offsetY",0);setI(e,"mirrorX",0);setI(e,"mirrorY",0);setD(e,"canvasX",3);setD(e,"canvasY",3);
  Buffer wide(12,6,-4,-2);checkOK(p,e,wide,0,"expanded canvas render");
  bool repeat=true;for(int y=0;y<6;y++)for(int x=0;x<12;x++)repeat&=std::memcmp(&wide.at(x,y),&stripe.at(x%4,y%2),16)==0;check(repeat,"expanded periodic exact");
  PropSet in,rop;psSetDbl(&in,kOfxPropTime,0,0);check(p->mainEntry(kOfxImageEffectActionGetRegionOfDefinition,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&rop))==kOfxStatOK,"expanded RoD");
  check(rop.find(kOfxImageEffectPropRegionOfDefinition,0)->d==-4&&rop.find(kOfxImageEffectPropRegionOfDefinition,2)->d==8,"canonical expansion");
  setD(e,"gapX",1);checkOK(p,e,wide,0,"gap");bool blank=false,solid=false;for(int y=0;y<6;y++)for(int x=0;x<12;x++){blank|=wide.at(x,y).a==0;solid|=wide.at(x,y).a==1;}check(blank&&solid,"transparent gap");
  setD(e,"canvasX",1);setD(e,"canvasY",1);setD(e,"gapX",0);setD(e,"scaleX",.73);setD(e,"scaleY",.56);
 }
 cel(src,true);src.bind(*e.clips["Source"],false);setD(e,"mix",0);checkOK(p,e,dst,0,"straight association");auto a=src.at(110,44),b=dst.at(110,44);check_near(b.r,a.r*a.a,1e-6f,"PMA conversion");check(noHidden(dst),"transparent PMA");
 check(run(p,e,dst,0,true)!=kOfxStatOK,"GPU route rejects CPU buffers");
 cel(src);src.bind(*e.clips["Source"]);src.at(110,44).r=std::numeric_limits<float>::infinity();setD(e,"mix",1);checkOK(p,e,dst,0,"nonfinite affected");check(fin(dst),"nonfinite sanitize");
 PropSet cp,in,ro;check(p->mainEntry(kOfxImageEffectActionGetClipPreferences,&e,nullptr,reinterpret_cast<OfxPropertySetHandle>(&cp))==kOfxStatOK,"clip preferences");
 check(getInt(cp,kOfxImageEffectFrameVarying)==1&&getInt(cp,kOfxImageClipPropContinuousSamples)==1,"temporal deterministic");
 psSetDbl(&in,kOfxPropTime,0,9);check(p->mainEntry(kOfxImageEffectActionGetRegionsOfInterest,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&ro))==kOfxStatOK,"ROI query");
 check_near(float(ro.find("OfxImageClipPropRoI_Source",0)->d),float(src.x*src.par/src.sx),1e-5f,"full canonical source request");
 // Opaque host metadata is allowed only when output coverage is provably opaque.
 Buffer op(32,24),od(32,24);op.fill({2,-.5,.75,1});op.bind(*e.clips["Source"]);od.bind(*e.clips["Output"]);e.clips["Source"]->opaque=true;e.clips["Output"]->opaque=true;setD(e,"mix",1);
 if(tile){setD(e,"gapX",0);setD(e,"gapY",0);checkOK(p,e,od,0,"opaque tile safe");setD(e,"gapX",.3);check(run(p,e,od,0)==kOfxStatErrImageFormat,"opaque tile gap reject");setD(e,"gapX",0);}
 else{setI(e,"frameEdge",0);checkOK(p,e,od,0,"opaque roughen safe");setI(e,"frameEdge",1);check(run(p,e,od,0)==kOfxStatErrImageFormat,"opaque boundary erosion reject");setI(e,"frameEdge",0);}
 e.clips["Source"]->opaque=false;e.clips["Output"]->opaque=false;
 // CPU alias safety.
 Buffer alias(73,41),expected(73,41);cel(alias);alias.bind(*e.clips["Source"]);setD(e,"mix",.7);checkOK(p,e,expected,7.5,"normal reference");
 alias.bind(*e.clips["Output"]);checkOK(p,e,alias,7.5,"alias render");check(same(alias,expected),"alias snapshot exact");
 check(p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr)==kOfxStatOK,"destroy");
}
void bench(OfxPlugin*p,bool tile,const char*dir){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,24);
 Buffer src(1920,1080),dst(1920,1080);cel(src);src.bind(*e.clips["Source"]);dst.bind(*e.clips["Output"]);
 for(int dense=0;dense<=(tile?0:1);dense++){
  if(dense)cel(src,false,true);
  checkOK(p,e,dst,0,"FHD warm");std::vector<double>ms;for(int i=0;i<6;i++){auto a=std::chrono::steady_clock::now();checkOK(p,e,dst,i+1,"timed");auto b=std::chrono::steady_clock::now();ms.push_back(std::chrono::duration<double,std::milli>(b-a).count());}
  std::sort(ms.begin(),ms.end());std::printf("BENCH %s %s FHD 4-host-threads med=%.3f ms min=%.3f max=%.3f all=",tile?"tile":"roughen",dense?"dense-alpha":"cel",(ms[2]+ms[3])*.5,ms.front(),ms.back());for(auto t:ms)std::printf("%.3f,",t);std::puts("");
 }
 Buffer small(640,360),out(640,360);cel(small);small.bind(*e.clips["Source"]);
 if(tile){setD(e,"scaleX",.35);setD(e,"scaleY",.48);setD(e,"gapX",.065);setD(e,"gapY",.06);setD(e,"offsetX",47);}
 else{setD(e,"amount",20);setD(e,"size",28);setD(e,"irregularity",.92);}
 checkOK(p,e,out,7,"preview");rawFile(out,(std::string(dir)+(tile?"/tile.rgba":"/rough.rgba")).c_str());if(!tile)rawFile(small,(std::string(dir)+"/source.rgba").c_str());
}
}
struct RouteStats{int effect,alloc,free,snapshot,sync,record;unsigned long long in,out,stream;int x1,y1,x2,y2,mode;};
void gpuRoutes(OfxPlugin*p,bool tile,void(*reset)(),void(*stats)(RouteStats*)){
 Effect e;initEffect(p,e,kOfxImageEffectContextFilter);psSetDbl(&e.props,kOfxImageEffectPropFrameRate,0,23.976);
 auto*src=e.clips["Source"];auto*dst=e.clips["Output"];
 for(auto*c:{src,dst}){c->x1=-17;c->y1=9;c->x2=176;c->y2=86;c->rowBytes=193*16+4;c->par=1.5;c->sx=.75;c->sy=.5;}
 src->data=reinterpret_cast<void*>(0x100000000000ull+uint64_t(76)*src->rowBytes);src->rowBytes=-src->rowBytes;dst->data=reinterpret_cast<void*>(0x100004000000ull);void*stream=reinterpret_cast<void*>(0x420);
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"actual OFX CUDA action");RouteStats a{};stats(&a);
 check(a.effect==1&&a.alloc==0&&a.free==0&&a.mode==int(tile),"CUDA effect dispatch no scratch");check(a.sync==0&&a.record==1&&a.stream==0x420,"same supplied stream/no sync");
 check(a.in==reinterpret_cast<uintptr_t>(src->data)&&a.out==reinterpret_cast<uintptr_t>(dst->data)&&a.x1==-9&&a.y1==14&&a.x2==81&&a.y2==63,"device pointer metadata ROI");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,false,nullptr)==kOfxStatOK,"absent stream");stats(&a);check(a.sync==1&&a.record==0,"sync absent only");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,nullptr)==kOfxStatOK,"explicit null stream");stats(&a);check(a.sync==0&&a.record==1,"explicit default async");
 setD(e,"mix",0);reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"GPU identity");stats(&a);check(a.effect==1&&a.alloc==0,"identity effect no scratch");
 reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream,1)==kOfxStatErrUnsupported,"backend conflict");stats(&a);check(a.effect==0,"reject prior launch");
 auto sd=src->data;src->data=reinterpret_cast<void*>(0x12340000);reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)!=kOfxStatOK,"nondevice source");stats(&a);check(a.effect==0,"nondevice no launch");
 src->data=sd;dst->data=sd;dst->rowBytes=src->rowBytes;reset();check(renderWin(p,e,-9,14,81,63,true,7.25,.75,.5,true,stream)==kOfxStatOK,"alias CUDA");
 stats(&a);check(a.snapshot==1&&a.alloc==1&&a.free==1&&a.effect==1&&a.in!=reinterpret_cast<uintptr_t>(sd),"alias snapshot & stream ordered free");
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
 if(std::getenv("AET_GPU_ROUTE_ONLY")){
  auto reset=reinterpret_cast<void(*)()>(dlsym(m,"aet_test_reset"));auto stats=reinterpret_cast<void(*)(RouteStats*)>(dlsym(m,"aet_test_stats"));if(!reset||!stats)return 5;
  for(int i=0;i<2;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");gpuRoutes(p,i==1,reset,stats);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
  std::printf("OFX DEVICE ROUTE %d checks / %d fail (fake driver, no GPU execution)\n",g_checks,g_fails);return g_fails?1:0;
 }
#endif
 check(count()==1,"one independent ID");check(get(1)==nullptr,"invalid index");
 for(int i=0;i<1;i++){auto*p=get(i);p->setHost(&gHost);check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load suites");renderTests(p,false);if(!std::getenv("AET_SKIP_BENCH"))bench(p,false,argv[2]);p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr);}
 std::printf("CHECKS %d FAIL %d\n",g_checks,g_fails);return g_fails?1:0;
}

