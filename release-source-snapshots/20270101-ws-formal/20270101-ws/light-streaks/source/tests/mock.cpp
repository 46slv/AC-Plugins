// Host harness adapted from user-owned AC Posterize Time offline QA scaffold.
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
#include "light_core.h"
#include <memory>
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
            } else if ((p->type == kOfxParamTypeRGB || p->type == kOfxParamTypeDouble2D)) {
                for (int c = 0; c < (p->type==kOfxParamTypeRGB?3:2); ++c)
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
    } else if (p->type == kOfxParamTypeDouble2D) {
        *va_arg(ap,double*)=p->rgb[0]; *va_arg(ap,double*)=p->rgb[1];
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
    } else if (p->type == kOfxParamTypeDouble2D) {
        *va_arg(ap,double*)=p->rgb[0]; *va_arg(ap,double*)=p->rgb[1];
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
    std::map<double,void*> frames;double lastRequest=-999;int requests=0;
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
OfxStatus hClipGetImage(OfxImageClipHandle ch, OfxTime t, const OfxRectD*, OfxPropertySetHandle* img) {
    Clip* c = reinterpret_cast<Clip*>(ch);
    if(!c||!c->connected)return kOfxStatFailed;
    c->lastRequest=t;c->requests++;void* data=c->data;
    if(!c->frames.empty()){auto it=c->frames.find(t);if(it==c->frames.end())return kOfxStatFailed;data=it->second;}
    if(!data)return kOfxStatFailed;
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
    psSetPtr(ps, kOfxImagePropData, 0, data);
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
    psSetInt(&gHostProps, kOfxImageEffectPropSupportsTiles, 0, 1);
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
    return plug->mainEntry(kOfxImageEffectActionRender, &e, reinterpret_cast<OfxPropertySetHandle>(&inArgs), reinterpret_cast<OfxPropertySetHandle>(&outArgs));
}

struct Pixel{float r,g,b,a;};
struct Buffer{
 int w,h,pitch,x,y;bool rev;std::vector<Pixel> p;
 Buffer(int W,int H,bool R=false,int X=0,int Y=0):w(W),h(H),pitch(W+5),x(X),y(Y),rev(R),p(size_t((W+5)*H)){}
 Pixel&at(int i,int j){return p[size_t(rev?h-1-j:j)*pitch+i];}
 void bind(Clip*c){c->x1=x;c->y1=y;c->x2=x+w;c->y2=y+h;c->data=&at(0,0);c->rowBytes=(rev?-1:1)*pitch*16;c->par=1.25;c->sx=.75;c->sy=.75;}
 void fill(Pixel z){std::fill(p.begin(),p.end(),z);}
 void pattern(int frame){for(int j=0;j<h;j++)for(int i=0;i<w;i++){float a=(i%4==0?0.f:i%4==1?.5f:1.f);at(i,j)={a*(float(frame)*.2f-1.5f),a*(i*.13f),a*(j*.17f+2.f),a};}}
};
bool same(Buffer&a,Buffer&b,int x0=0,int y0=0,int w=0,int h=0){if(!w)w=a.w;if(!h)h=a.h;for(int j=y0;j<y0+h;j++)for(int i=x0;i<x0+w;i++)if(memcmp(&a.at(i,j),&b.at(i,j),16))return false;return true;}
void setup(Effect&e,int w,int h,double rate=24,double par=1.,double scale=1.,int x=0,int y=0){
 psSetDbl(&e.props,kOfxImageEffectPropProjectSize,0,w*par/scale);
 psSetDbl(&e.props,kOfxImageEffectPropProjectSize,1,h/scale);
 psSetDbl(&e.props,kOfxImageEffectPropProjectOffset,0,x*par/scale);
 psSetDbl(&e.props,kOfxImageEffectPropProjectOffset,1,y/scale);
 for(auto n:{"Source","Output"})psSetDbl(&e.clips[n]->props,kOfxImageEffectPropFrameRate,0,rate);
}
OfxStatus action(OfxPlugin*p,Effect&e,const char* name,double t,PropSet&out){PropSet in;psSetDbl(&in,kOfxPropTime,0,t);return p->mainEntry(name,&e,reinterpret_cast<OfxPropertySetHandle>(&in),reinterpret_cast<OfxPropertySetHandle>(&out));}
void angularGeometry(){
 auto p=acl::Controls{};p.speed=0;p.drift=0;
 const acl::Canvas c{12,-7,1920,1080,1,1,1};
 const auto a=acl::ray(p,0,c.h,c.w,0,c),b=acl::ray(p,0,c.h,c.w,.61,c);
 const auto otherA=acl::ray(p,3,c.h,c.w,0,c),otherB=acl::ray(p,3,c.h,c.w,.61,c);
 check(a.origin.x==b.origin.x&&a.origin.y==b.origin.y,"anchored start over time");
 check(a.origin.x==otherA.origin.x&&a.origin.y==otherA.origin.y,"shared start across rays");
 check(a.enter==b.enter&&a.exit==b.exit&&a.length==b.length&&a.width==b.width,"angle mode does not change breaks length width");
 const auto dir=[](const acl::Ray&r){return std::atan2(r.d.y,r.d.x)*180/acl::PI;};
 const double delta=dir(b)-dir(a), otherDelta=dir(otherB)-dir(otherA);
 check(std::abs(delta)>.01&&std::abs(delta)<2*p.angleDrift,"small angular change");
 check(std::abs(delta-otherDelta)>.01,"independent ray angular motion");
 p.angleDrift=0;
 const auto still=acl::ray(p,0,c.h,c.w,0,c),still2=acl::ray(p,0,c.h,c.w,1,c);
 check(dir(still)==dir(still2),"zero angle static geometric axis");
 p.angleDrift=.7;p.angleRate=0;
 check(dir(acl::ray(p,0,c.h,c.w,10,c))==dir(still),"zero rate sticks to base direction");
}
void tests(OfxPlugin*p,const char*ctx){
 Effect e;initEffect(p,e,ctx);
 check(e.paramSet.params.size()==16,"complete parameter contract");
 check(getStr(e.props,kOfxPropLabel).find("AC Light Streaks")==0,"visible product name");
 check(getStr(e.props,kOfxImageEffectPluginPropGrouping)=="AC - Lighting","menu category");
 check(e.clips.size()==2,"RGBA Source and Output");
 PropSet pr;
 check(action(p,e,kOfxImageEffectActionGetClipPreferences,0,pr)==kOfxStatOK,"clip preferences");
 check(getInt(pr,kOfxImageEffectFrameVarying)==1,"frames explicitly vary");
 check(getStr(pr,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied,"PMA requested");
 constexpr int W=654,H=410,X=-11,Y=17;const auto out=e.clips["Output"],src=e.clips["Source"];
 setup(e,W,H,24,1.25,1,X,Y);
 Buffer a(W,H,true,X,Y),b(W,H,false,X,Y),c(W,H,true,X,Y);
 a.pattern(3);a.bind(src);b.bind(out);
 auto render=[&](double t){return renderWin(p,e,X,Y,X+W,Y+H,false,t);};
 for(int f:{0,1,6,24,25,1,-9,0,67}){
  b.fill({-11,-11,-11,-11});
  check(render(f)==kOfxStatOK,"composite render on mixed stride");
  size_t changed=0; bool untouched=true, valid=true;
  for(int i=0;i<W;i++)for(int j=0;j<H;j++){
   const auto v=b.at(i,j),ref=a.at(i,j);
   changed+=std::memcmp(&v,&ref,16)!=0;
   if(i<7)untouched&=std::memcmp(&v,&ref,16)==0;
   valid&=std::isfinite(v.r)&&std::isfinite(v.g)&&std::isfinite(v.b)&&v.a>=0.f&&v.a<=1.0000001f;
  }
  check(changed>50&&changed<W*H/12,"sparse ray pixels");check(untouched,"outside pixels bit-exact incl HDR");check(valid,"valid RGBA");
  check(b.at(W,0).r==-11,"row padding never written");check(src->lastRequest==f,"source sampled at current frame");
 }
 b.bind(out);check(render(6)==kOfxStatOK,"6 full"); c.bind(out);c.fill({-11,-11,-11,-11});
 for(int k=0;k<4;++k){
  int x0=k%2*W/2,y0=k/2*H/2;
  check(renderWin(p,e,X+x0,Y+y0,X+x0+W/2,Y+y0+H/2,false,6)==kOfxStatOK,"tile render");
 }
 check(same(b,c),"tile/full byte exact, negative origin and mixed strides");
 c.bind(out);check(render(77)==kOfxStatOK&&!same(b,c),"motion changes");
 c.bind(out);check(render(6)==kOfxStatOK&&same(b,c),"out-of-order seek deterministic");
 setD(e,"speed",0);b.bind(out);check(render(-10)==kOfxStatOK,"angle-only negative time");
 c.bind(out);check(render(74)==kOfxStatOK&&!same(b,c),"orientation changes with travel disabled");
 setD(e,"angleDrift",0);b.bind(out);check(render(-10)==kOfxStatOK,"all movement static");
 c.bind(out);check(render(74)==kOfxStatOK&&same(b,c),"zero axial and angular motion freezes");
 setD(e,"angleDrift",1.2);setD(e,"angleRate",0);check(render(74)==kOfxStatOK&&same(b,c),"zero rate returns to base orientations");
 setD(e,"angleDrift",0);setD(e,"angleRate",.28);
 setI(e,"seed",777);check(render(74)==kOfxStatOK&&!same(b,c),"seed changes pattern");
 setD(e,"strength",0); check(render(13)==kOfxStatOK&&same(a,c),"zero intensity preserves input exact");
 PropSet id;
 check(action(p,e,kOfxImageEffectActionIsIdentity,13,id)==kOfxStatOK&&getStr(id,kOfxPropName)=="Source","zero strength identity");
 setD(e,"strength",6);setI(e,"mode",1);int req=src->requests; b.bind(out);check(render(8)==kOfxStatOK,"streaks-only render");
 check(src->requests==req,"streaks-only skips input image fetch");
 float maxv=0;size_t clear=0,visible=0;bool pm=true;
 for(int i=0;i<W;i++)for(int j=0;j<H;j++){
  const auto v=b.at(i,j); maxv=std::max(maxv,v.r);
  if(v.a==0){clear++;pm&=v.r==0&&v.g==0&&v.b==0;}else{visible++;pm&=v.a>0&&v.a<=1&&v.r>0;}
 }
 check(pm&&clear>W*H*0.90&&visible>50,"transparent PMA sparse output");check(maxv>1.1f,"HDR intensity not clamped");
 setI(e,"breaks",0);c.bind(out);check(render(8)==kOfxStatOK&&!same(b,c),"zero gaps changes line pattern");
 setI(e,"breaks",12);check(render(8)==kOfxStatOK&&!same(b,c),"twelve irregular breaks");
 setI(e,"mode",0);setD(e,"strength",1.2);b.bind(out);check(render(8)==kOfxStatOK,"reference for true alias");
 a.bind(out);check(render(8)==kOfxStatOK&&same(a,b),"exact in-place alias");
 a.pattern(3);a.bind(src);c.bind(out);out->rowBytes=1;
 check(render(0)==kOfxStatErrImageFormat,"invalid row pitch rejected");
 c.bind(out);check(renderWin(p,e,X,Y,X+W,Y+H,false,0,1e-200,1)==kOfxStatErrImageFormat,"malformed render scale rejected");
 e.abortFlag=1;c.fill({-12,-12,-12,-12});check(render(0)==kOfxStatOK&&c.at(20,20).r==-12,"abort before write");e.abortFlag=0;
 p->mainEntry(kOfxActionDestroyInstance,&e,nullptr,nullptr);
}
}
int main(int argc,char**argv){
 if(argc!=2)return 2;initHost();angularGeometry();
#ifdef _WIN32
 HMODULE m=LoadLibraryA(argv[1]);if(!m)return 3;auto get=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(m,"OfxGetPlugin"));
#else
 HMODULE m=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);if(!m){puts(dlerror());return 3;}auto get=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(m,"OfxGetPlugin"));
#endif
 if(!get)return 4;auto*p=get(0);p->setHost(&gHost);
 check(!std::strcmp(p->pluginIdentifier,"com.46slv.ac.lightstreaks"),"stable OFX identifier");
 check(p->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==kOfxStatOK,"load");
 tests(p,kOfxImageEffectContextFilter);tests(p,kOfxImageEffectContextGeneral);
 check(p->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==kOfxStatOK,"clean unload action");
#ifdef _WIN32
 check(FreeLibrary(m)!=0,"DLL unload");
#else
 check(dlclose(m)==0,"shared library unload");
#endif
 printf("AC Light Streaks / OFX module: %d checks, %d fails\n",g_checks,g_fails);return g_fails?1:0;
}
