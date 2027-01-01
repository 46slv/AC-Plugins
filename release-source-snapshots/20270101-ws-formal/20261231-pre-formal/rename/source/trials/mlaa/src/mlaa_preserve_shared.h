#pragma once
// Port of the owner-provided fixed AC MLAA Preserve Fuse, SHA c9f4859c... .
// Pixel grid, original Rec601*luma alpha and 7-neighbor shape search remain exact.
#include "cel_replace_shared.h"
struct MPColor{float x,y,z,w;};
struct MPColor3{float x,y,z;};
struct MPPlane{float lum;int flags;};
struct MPParams{int showEdgesOnly,protectDetails;};
struct MPTex{CPView view;const MPPlane* plane;};
CPHD MPColor mp_color(float x,float y,float z,float w){return {x,y,z,w};}
CPHD MPColor3 mp_color3(float x,float y,float z){return {x,y,z};}
CPHD float mp_abs(float f){return f<0?-f:f;}
CPHD float mp_sqrt(float f){
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
 return sqrtf(f);
#else
 return std::sqrt(f);
#endif
}
#define MAX_EDGE_COUNT_BITS 4
#define fInvEdgeDetectionThreshold (1.0f / 32.0f)

#define kNumCountBits MAX_EDGE_COUNT_BITS
#define kStopBit_BitPosition (kNumCountBits - 1)
#define kStopBit (1 << kStopBit_BitPosition)
#define kMaxEdgeLength (kStopBit - 1)
#define kNegCountShift (kNumCountBits)
#define kPosCountShift (0)
#define kCountShiftMask ((1 << kNumCountBits) - 1)

#define kUpperMask_BitPosition (0)
#define kUpperMask (1 << kUpperMask_BitPosition)
#define kRightMask_BitPosition (1)
#define kRightMask (1 << kRightMask_BitPosition)

#define upperU 0x00
#define risingZ 0x01
#define fallingZ 0x02
#define lowerU 0x03

typedef struct {
    int x;
    int y;
} Vec2i;

CPHD Vec2i make_vec2i(int x, int y)
{
    Vec2i result;
    result.x = x;
    result.y = y;
    return result;
}

CPHD int clamp_int(int v, int lo, int hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

CPHD MPColor read_rgba_clamped(MPTex src, int x, int y, int width, int height)
{
    int cx = clamp_int(x, 0, width - 1);
    int cy = clamp_int(y, 0, height - 1);
    const CPFloat4 p=*reinterpret_cast<const CPFloat4*>(src.view.p+static_cast<long long>(cy)*src.view.stride+static_cast<long long>(cx)*16);return {p.r,p.g,p.b,p.a};
}

CPHD float mp_luma_raw(MPTex src,int x,int y,int width,int height){
    MPColor col=read_rgba_clamped(src,x,y,width,height);
    return (0.299f * col.x + 0.587f * col.y + 0.114f * col.z) * col.w;
}
CPHD float get_lum(MPTex src, int x, int y, int width, int height){
    if(src.plane)return src.plane[clamp_int(y,0,height-1)*width+clamp_int(x,0,width-1)].lum;
    return mp_luma_raw(src,x,y,width,height);
}
CPHD bool compare_colors(float a, float b)
{
    return (mp_abs(a - b) > fInvEdgeDetectionThreshold);
}

CPHD bool is_bit_set(int value, int bit)
{
    return ((value & (1 << bit)) != 0);
}

CPHD int remove_stop_bit(int a)
{
    return a & (kStopBit - 1);
}

CPHD int decode_count_no_stop_bit(int count, int shift)
{
    return remove_stop_bit((count >> shift) & kCountShiftMask);
}

CPHD int encode_count(int negCount, int posCount)
{
    return ((negCount & kCountShiftMask) << kNegCountShift) | (posCount & kCountShiftMask);
}

CPHD int mlaa_separating_lines(MPTex src, int ox, int oy, int width, int height)
{
    float center = get_lum(src, ox, oy, width, height);
    float upLum = get_lum(src, ox, oy - 1, width, height);
    float rightLum = get_lum(src, ox + 1, oy, width, height);

    int rVal = 0;
    if (compare_colors(center, upLum))
        rVal |= kUpperMask;
    if (compare_colors(center, rightLum))
        rVal |= kRightMask;

    return rVal;
}

// Only inspect the edge orientation needed by the requested count.
// The original scan's first missing edge permanently sets its stop bit;
// returning at that same sample gives the same encoded count.
CPHD bool mlaa_edge_at(MPTex src, int ox, int oy, int mask, int width, int height)
{
    if(src.plane){
        if(mask==kUpperMask&&(oy<=0||oy>=height))return false;
        if(mask==kRightMask&&(ox<0||ox>=width-1))return false;
        int ix=clamp_int(ox,0,width-1),iy=clamp_int(oy,0,height-1);
        return (src.plane[iy*width+ix].flags&mask)!=0;
    }
    float center = get_lum(src, ox, oy, width, height);
    float neighbor = mask == kUpperMask ?
        get_lum(src, ox, oy - 1, width, height) : get_lum(src, ox + 1, oy, width, height);
    return compare_colors(center, neighbor);
}

CPHD int mlaa_scan_direction(MPTex src, int ox, int oy,
                                   int dx, int dy, int mask, int width, int height)
{
    int n = 0;
    for (int i = 1; i <= kMaxEdgeLength; i++)
    {
        if (!mlaa_edge_at(src, ox + dx * i, oy + dy * i, mask, width, height))
            return n | kStopBit;
        n++;
    }
    return n;
}

CPHD int mlaa_compute_count(MPTex src, int ox, int oy, int mask, int width, int height)
{
    if (!mlaa_edge_at(src, ox, oy, mask, width, height))
        return 0;
    int dx = mask == kUpperMask ? -1 : 0;
    int dy = mask == kUpperMask ? 0 : 1;
    int negCount = mlaa_scan_direction(src, ox, oy, dx, dy, mask, width, height);
    int posCount = mlaa_scan_direction(src, ox, oy, -dx, -dy, mask, width, height);
    return encode_count(negCount, posCount);
}

CPHD MPColor sqrt_MPColor(MPColor a)
{
    return mp_color(mp_sqrt(a.x), mp_sqrt(a.y), mp_sqrt(a.z), mp_sqrt(a.w));
}

CPHD MPColor lerp_sq(MPColor a, MPColor b, float w)
{
    float iw = 1.0f - w;
    return mp_color(
        (a.x * a.x) * iw + (b.x * b.x) * w,
        (a.y * a.y) * iw + (b.y * b.y) * w,
        (a.z * a.z) * iw + (b.z * b.z) * w,
        (a.w * a.w) * iw + (b.w * b.w) * w
    );
}

CPHD MPColor blend_color(
    MPTex src,
    int count,
    int posx,
    int posy,
    int dirx,
    int diry,
    int orthox,
    int orthoy,
    int inverse,
    MPColor color,
    int width,
    int height)
{
    MPColor tmpColor = color;

    if (is_bit_set(count, kStopBit_BitPosition + kPosCountShift) || is_bit_set(count, kStopBit_BitPosition + kNegCountShift))
    {
        int negCount = decode_count_no_stop_bit(count, kNegCountShift);
        int posCount = decode_count_no_stop_bit(count, kPosCountShift);

        MPColor adjacentColor = read_rgba_clamped(src, posx + dirx, posy + diry, width, height);

        if ((negCount + posCount) == 0)
        {
            float weight = 1.0f / 8.0f;
            return sqrt_MPColor(lerp_sq(tmpColor, adjacentColor, weight));
        }

        if (!is_bit_set(count, (kStopBit_BitPosition + kPosCountShift)))
            posCount = kMaxEdgeLength + 1;
        if (!is_bit_set(count, (kStopBit_BitPosition + kNegCountShift)))
            negCount = kMaxEdgeLength + 1;

        float length = (float)(negCount + posCount) + 1.0f;
        float midPoint = length / 2.0f;
        float distance = (float)negCount;

        int shape = 0x00;

        if (compare_colors(
                get_lum(src, posx - (orthox * negCount), posy - (orthoy * negCount), width, height),
                get_lum(src, posx - (orthox * (negCount + 1)), posy - (orthoy * (negCount + 1)), width, height)))
        {
            shape |= risingZ;
        }

        if (compare_colors(
                get_lum(src, posx + (orthox * posCount), posy + (orthoy * posCount), width, height),
                get_lum(src, posx + (orthox * (posCount + 1)), posy + (orthoy * (posCount + 1)), width, height)))
        {
            shape |= fallingZ;
        }

        bool applyBlend = false;

        if (inverse)
        {
            applyBlend =
                ((shape == fallingZ) && ((float)negCount <= midPoint)) ||
                ((shape == risingZ) && ((float)negCount >= midPoint)) ||
                (shape == upperU);
        }
        else
        {
            applyBlend =
                ((shape == fallingZ) && ((float)negCount >= midPoint)) ||
                ((shape == risingZ) && ((float)negCount <= midPoint)) ||
                (shape == lowerU);
        }

        if (applyBlend)
        {
            float h0 = mp_abs((1.0f / length) * (length - distance) - 0.5f);
            float h1 = mp_abs((1.0f / length) * (length - distance - 1.0f) - 0.5f);
            float area = 0.5f * (h0 + h1);
            return sqrt_MPColor(lerp_sq(tmpColor, adjacentColor, area));
        }
    }

    return color;
}


// Preserve the existing linear-resize coverage and its associated RGB exactly.
// This is not an alternate alpha reconstruction method.
CPHD float max_cel(float a,float b){return a>b?a:b;}
CPHD float min_cel(float a,float b){return a<b?a:b;}
CPHD float rgb_delta(MPColor a,MPColor b){
    return max_cel(max_cel(mp_abs(a.x-b.x),mp_abs(a.y-b.y)),mp_abs(a.z-b.z));
}
CPHD bool opaque_cel(MPColor c){
    return c.w==1.0f && c.x>=0.0f && c.x<=1.0f &&
           c.y>=0.0f && c.y<=1.0f && c.z>=0.0f && c.z<=1.0f;
}
CPHD bool opaque_at(MPTex src,int x,int y,int width,int height){
    if(src.plane)return (src.plane[clamp_int(y,0,height-1)*width+clamp_int(x,0,width-1)].flags&4)!=0;
    return opaque_cel(read_rgba_clamped(src,x,y,width,height));
}
CPHD bool opaque_cross(MPTex src,int x,int y,int width,int height){
    return opaque_at(src,x,y,width,height)&&opaque_at(src,x-1,y,width,height)&&opaque_at(src,x+1,y,width,height)&&
           opaque_at(src,x,y-1,width,height)&&opaque_at(src,x,y+1,width,height);
}
CPHD bool thin_detail(MPTex src,int x,int y,int width,int height){
    MPColor c=read_rgba_clamped(src,x,y,width,height);
    if(!opaque_cel(c))return false;
    const float k=1.0f/32.0f;
    for(int axis=0;axis<2;axis++){
        int dx=axis==0?1:0,dy=axis==1?1:0;
        int n=1,p=1;
        while(n<=2 && rgb_delta(c,read_rgba_clamped(src,x-n*dx,y-n*dy,width,height))<=k)n++;
        while(p<=2 && rgb_delta(c,read_rgba_clamped(src,x+p*dx,y+p*dy,width,height))<=k)p++;
        if(n<=2 && p<=2 && n+p-1<=2)return true;
    }
    return false;
}
CPHD bool thin_near(MPTex src,int x,int y,int width,int height){
    return thin_detail(src,x,y,width,height) || thin_detail(src,x-1,y,width,height) ||
           thin_detail(src,x+1,y,width,height) || thin_detail(src,x,y-1,width,height) ||
           thin_detail(src,x,y+1,width,height);
}
CPHD bool third_color(MPTex src,int x,int y,int width,int height){
    MPColor a=read_rgba_clamped(src,x,y,width,height);
    MPColor b=a;float d=0.0f;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        MPColor q=read_rgba_clamped(src,x+i,y+j,width,height);
        if(!opaque_cel(q))continue;
        float r=rgb_delta(a,q);if(r>d){b=q;d=r;}
    }
    if(d<=1.0f/32.0f)return false;
    float vx=b.x-a.x,vy=b.y-a.y,vz=b.z-a.z;
    float n=vx*vx+vy*vy+vz*vz;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        MPColor q=read_rgba_clamped(src,x+i,y+j,width,height);
        if(!opaque_cel(q))continue;
        float u=max_cel(0.0f,min_cel(1.0f,((q.x-a.x)*vx+(q.y-a.y)*vy+(q.z-a.z)*vz)/n));
        if(rgb_delta(q,mp_color(a.x+u*vx,a.y+u*vy,a.z+u*vz,1.0f))>1.0f/32.0f)return true;
    }
    return false;
}
CPHD bool preserve_cel_pixel(MPTex src,int x,int y,int width,int height,int protectDetails){
    if(!opaque_cross(src,x,y,width,height))return true;
    if(!protectDetails)return false;
    MPColor c=read_rgba_clamped(src,x,y,width,height);
    float d=max_cel(max_cel(rgb_delta(c,read_rgba_clamped(src,x-1,y,width,height)),
                            rgb_delta(c,read_rgba_clamped(src,x+1,y,width,height))),
                    max_cel(rgb_delta(c,read_rgba_clamped(src,x,y-1,width,height)),
                            rgb_delta(c,read_rgba_clamped(src,x,y+1,width,height))));
    return d>1.0f/32.0f && (thin_near(src,x,y,width,height)||third_color(src,x,y,width,height));
}

// Build both directed edge bits and opaque status from precisely the same
// source-value luma expression. No quantization and no resampling.
CPHD MPPlane mp_make_plane(MPTex src,int x,int y,int w,int h){
    MPColor c=read_rgba_clamped(src,x,y,w,h);
    float l=(0.299f*c.x+0.587f*c.y+0.114f*c.z)*c.w;
    int e=0;
    if(y>0&&compare_colors(l,mp_luma_raw(src,x,y-1,w,h)))e|=kUpperMask;
    if(x+1<w&&compare_colors(l,mp_luma_raw(src,x+1,y,w,h)))e|=kRightMask;
    if(opaque_cel(c))e|=4;
    return {l,e};
}
CPHD MPColor mp_pixel(MPTex src,int px,int py,int width,int height,MPParams p){
        MPColor srcColor = read_rgba_clamped(src, px, py, width, height);
        float alpha = srcColor.w;
        if(p.showEdgesOnly==0&&!opaque_cel(srcColor))return srcColor;
        if(p.showEdgesOnly==0&&!opaque_cross(src,px,py,width,height))return srcColor;
        if(p.showEdgesOnly==0&&!mlaa_edge_at(src,px,py,kUpperMask,width,height)&&
           !mlaa_edge_at(src,px,py,kRightMask,width,height)&&!mlaa_edge_at(src,px,py+1,kUpperMask,width,height)&&
           !mlaa_edge_at(src,px-1,py,kRightMask,width,height))return srcColor;
        if (p.showEdgesOnly == 0 &&
            p.protectDetails && preserve_cel_pixel(src,px,py,width,height,p.protectDetails))
        {
            return srcColor;
        }


        int hcount = mlaa_compute_count(src, px, py, kUpperMask, width, height);
        int vcount = mlaa_compute_count(src, px, py, kRightMask, width, height);
        int hcountup = mlaa_compute_count(src, px, py + 1, kUpperMask, width, height);
        int vcountright = mlaa_compute_count(src, px - 1, py, kRightMask, width, height);

        MPColor outColor;

        if (p.showEdgesOnly != 0)
        {
            float luminance = get_lum(src, px, py, width, height);
            MPColor3 rVal = mp_color3(luminance, luminance, luminance);

            if ((hcount != 0) || (vcount != 0))
            {
                rVal = mp_color3(0.0f, 1.0f, 0.0f);

                if ((is_bit_set(hcount, kStopBit_BitPosition + kPosCountShift) || is_bit_set(hcount, kStopBit_BitPosition + kNegCountShift)) ||
                    (is_bit_set(vcount, kStopBit_BitPosition + kPosCountShift) || is_bit_set(vcount, kStopBit_BitPosition + kNegCountShift)))
                {
                    rVal = mp_color3(0.0f, 0.0f, 1.0f);

                    int totalCount = 0;
                    totalCount += decode_count_no_stop_bit(hcount, kNegCountShift);
                    totalCount += decode_count_no_stop_bit(hcount, kPosCountShift);
                    totalCount += decode_count_no_stop_bit(vcount, kNegCountShift);
                    totalCount += decode_count_no_stop_bit(vcount, kPosCountShift);

                    if (totalCount != 0)
                    {
                        rVal = mp_color3(
                            1.0f + (float)decode_count_no_stop_bit(hcountup, kNegCountShift),
                            1.0f + (float)decode_count_no_stop_bit(hcountup, kPosCountShift),
                            0.0f);
                    }
                }
            }

            outColor = mp_color(rVal.x, rVal.y, rVal.z, alpha);
        }
        else
        {
            MPColor rVal = srcColor;

            if (hcount != 0)
                rVal = blend_color(src, hcount, px, py, 0, -1, 1, 0, 0, rVal, width, height);

            if (hcountup != 0)
                rVal = blend_color(src, hcountup, px, py + 1, 0, 0, 1, 0, 1, rVal, width, height);

            if (vcount != 0)
                rVal = blend_color(src, vcount, px, py, 1, 0, 0, -1, 0, rVal, width, height);

            if (vcountright != 0)
                rVal = blend_color(src, vcountright, px - 1, py, 0, 0, 0, -1, 1, rVal, width, height);

            outColor = rVal;
            outColor.w = alpha;
        }

        return outColor;
}
