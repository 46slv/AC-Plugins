// Independent AnimeComp shooting candidate. Original cell is the authority.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <cstdint>
#include <vector>
namespace celpalette {
struct RGB{float r,g,b;};
struct Pixel{float r,g,b,a;};
enum Mode:int { ContactFast=0, ContinuousField=1, ClassicGaussian=2, LocalSmooth=3 };
struct Params{
    std::array<RGB,8> colors{{{.65f,.45f,.34f},{.32f,.24f,.20f},{.82f,.67f,.50f},{.49f,.33f,.25f},{.92f,.80f,.62f},{.32f,.42f,.57f},{.63f,.73f,.80f},{.15f,.24f,.37f}}};
    int first=2,second=0;
    float width=24.f,amount=1.f,tolerance=.015f,lineThreshold=.08f;
    float scaleX=1,scaleY=1,par=1;
    int aaBridge=2,mode=ContinuousField;
    bool protectLines=true;
    float toneBalance=0.f; // artist control: conserve visible brightness proxy per accepted component
    float narrowProtection=.5f; // LocalSmooth only. 0=unrestricted, 1=pair-specific narrow-tone width
    bool extractedLayerAlpha=true; // selected-layer alpha divided by original coverage, not alpha Over
};
struct Result {
    int width=0,height=0;
    std::vector<Pixel> pixels; // native source association and alpha
    std::vector<uint8_t> domain; // 0 none, 1 group A, 2 group B; diagnostic, unchanged topology
    int selected=0,active=0,components=0,multiColorComponents=0,bridgePixels=0,changed=0;
};
bool render(const Pixel* source,int width,int height,bool premult,const float* matteA,const float* matteB,
            const Params&,Result&);
}
extern "C" {
struct CPStats{int selected,active,components,multi,bridge,changed;};
// Straight or premult storage; output association matches input. Optional mattes are aligned single-channel.
int cel_palette_render(const float* src,float* dst,int w,int h,int premult,const float* ma,const float* mb,
    const float* color8x3,int first,int second,int mode,float width,float amount,float tol,
    int protect,float lineThreshold,int aaBridge,int extractedAlpha,float sx,float sy,float par,
    unsigned char* domain,CPStats* stats);
}
