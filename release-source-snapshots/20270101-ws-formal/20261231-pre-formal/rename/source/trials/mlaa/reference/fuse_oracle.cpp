
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <cstdint>

struct float4 {float x,y,z,w;};
struct float3 {float x,y,z;};
static inline float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
static inline float3 make_float3(float x,float y,float z){return {x,y,z};}
struct Tex {const float4* in;float4* out;int w,h;};
struct ACMLAAPreserveTrialParams {int srcsize[2];int showEdgesOnly;int protectDetails;};
#define __DEVICE__ static inline
#define __KERNEL__ static
#define __TEXTURE2D__ Tex
#define __TEXTURE2D_WRITE__ Tex
#define __CONSTANTREF__ const
#define _fabs std::fabs
#define _sqrtf std::sqrt
#define _tex2DVecN(t,x,y,flags) (t.in[int(y)*t.w+int(x)])
#define _tex2DVec4Write(t,x,y,c) (t.out[(y)*t.w+(x)]=(c))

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

__DEVICE__ Vec2i make_vec2i(int x, int y)
{
    Vec2i result;
    result.x = x;
    result.y = y;
    return result;
}

__DEVICE__ int clamp_int(int v, int lo, int hi)
{
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

__DEVICE__ float4 read_rgba_clamped(__TEXTURE2D__ src, int x, int y, int width, int height)
{
    int cx = clamp_int(x, 0, width - 1);
    int cy = clamp_int(y, 0, height - 1);
    return _tex2DVecN(src, (float)cx, (float)cy, 15);
}

__DEVICE__ float get_lum(__TEXTURE2D__ src, int x, int y, int width, int height)
{
    float4 col = read_rgba_clamped(src, x, y, width, height);
    return (0.299f * col.x + 0.587f * col.y + 0.114f * col.z) * col.w;
}

__DEVICE__ bool compare_colors(float a, float b)
{
    return (_fabs(a - b) > fInvEdgeDetectionThreshold);
}

__DEVICE__ bool is_bit_set(int value, int bit)
{
    return ((value & (1 << bit)) != 0);
}

__DEVICE__ int remove_stop_bit(int a)
{
    return a & (kStopBit - 1);
}

__DEVICE__ int decode_count_no_stop_bit(int count, int shift)
{
    return remove_stop_bit((count >> shift) & kCountShiftMask);
}

__DEVICE__ int encode_count(int negCount, int posCount)
{
    return ((negCount & kCountShiftMask) << kNegCountShift) | (posCount & kCountShiftMask);
}

__DEVICE__ int mlaa_separating_lines(__TEXTURE2D__ src, int ox, int oy, int width, int height)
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
__DEVICE__ bool mlaa_edge_at(__TEXTURE2D__ src, int ox, int oy, int mask, int width, int height)
{
    float center = get_lum(src, ox, oy, width, height);
    float neighbor = mask == kUpperMask ?
        get_lum(src, ox, oy - 1, width, height) : get_lum(src, ox + 1, oy, width, height);
    return compare_colors(center, neighbor);
}

__DEVICE__ int mlaa_scan_direction(__TEXTURE2D__ src, int ox, int oy,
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

__DEVICE__ int mlaa_compute_count(__TEXTURE2D__ src, int ox, int oy, int mask, int width, int height)
{
    if (!mlaa_edge_at(src, ox, oy, mask, width, height))
        return 0;
    int dx = mask == kUpperMask ? -1 : 0;
    int dy = mask == kUpperMask ? 0 : 1;
    int negCount = mlaa_scan_direction(src, ox, oy, dx, dy, mask, width, height);
    int posCount = mlaa_scan_direction(src, ox, oy, -dx, -dy, mask, width, height);
    return encode_count(negCount, posCount);
}

__DEVICE__ float4 sqrt_float4(float4 a)
{
    return make_float4(_sqrtf(a.x), _sqrtf(a.y), _sqrtf(a.z), _sqrtf(a.w));
}

__DEVICE__ float4 lerp_sq(float4 a, float4 b, float w)
{
    float iw = 1.0f - w;
    return make_float4(
        (a.x * a.x) * iw + (b.x * b.x) * w,
        (a.y * a.y) * iw + (b.y * b.y) * w,
        (a.z * a.z) * iw + (b.z * b.z) * w,
        (a.w * a.w) * iw + (b.w * b.w) * w
    );
}

__DEVICE__ float4 blend_color(
    __TEXTURE2D__ src,
    int count,
    int posx,
    int posy,
    int dirx,
    int diry,
    int orthox,
    int orthoy,
    int inverse,
    float4 color,
    int width,
    int height)
{
    float4 tmpColor = color;

    if (is_bit_set(count, kStopBit_BitPosition + kPosCountShift) || is_bit_set(count, kStopBit_BitPosition + kNegCountShift))
    {
        int negCount = decode_count_no_stop_bit(count, kNegCountShift);
        int posCount = decode_count_no_stop_bit(count, kPosCountShift);

        float4 adjacentColor = read_rgba_clamped(src, posx + dirx, posy + diry, width, height);

        if ((negCount + posCount) == 0)
        {
            float weight = 1.0f / 8.0f;
            return sqrt_float4(lerp_sq(tmpColor, adjacentColor, weight));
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
            float h0 = _fabs((1.0f / length) * (length - distance) - 0.5f);
            float h1 = _fabs((1.0f / length) * (length - distance - 1.0f) - 0.5f);
            float area = 0.5f * (h0 + h1);
            return sqrt_float4(lerp_sq(tmpColor, adjacentColor, area));
        }
    }

    return color;
}


// Preserve the existing linear-resize coverage and its associated RGB exactly.
// This is not an alternate alpha reconstruction method.
__DEVICE__ float max_cel(float a,float b){return a>b?a:b;}
__DEVICE__ float min_cel(float a,float b){return a<b?a:b;}
__DEVICE__ float rgb_delta(float4 a,float4 b){
    return max_cel(max_cel(_fabs(a.x-b.x),_fabs(a.y-b.y)),_fabs(a.z-b.z));
}
__DEVICE__ bool opaque_cel(float4 c){
    return c.w==1.0f && c.x>=0.0f && c.x<=1.0f &&
           c.y>=0.0f && c.y<=1.0f && c.z>=0.0f && c.z<=1.0f;
}
__DEVICE__ bool opaque_cross(__TEXTURE2D__ src,int x,int y,int width,int height){
    return opaque_cel(read_rgba_clamped(src,x,y,width,height)) &&
           opaque_cel(read_rgba_clamped(src,x-1,y,width,height)) &&
           opaque_cel(read_rgba_clamped(src,x+1,y,width,height)) &&
           opaque_cel(read_rgba_clamped(src,x,y-1,width,height)) &&
           opaque_cel(read_rgba_clamped(src,x,y+1,width,height));
}
__DEVICE__ bool thin_detail(__TEXTURE2D__ src,int x,int y,int width,int height){
    float4 c=read_rgba_clamped(src,x,y,width,height);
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
__DEVICE__ bool thin_near(__TEXTURE2D__ src,int x,int y,int width,int height){
    return thin_detail(src,x,y,width,height) || thin_detail(src,x-1,y,width,height) ||
           thin_detail(src,x+1,y,width,height) || thin_detail(src,x,y-1,width,height) ||
           thin_detail(src,x,y+1,width,height);
}
__DEVICE__ bool third_color(__TEXTURE2D__ src,int x,int y,int width,int height){
    float4 a=read_rgba_clamped(src,x,y,width,height);
    float4 b=a;float d=0.0f;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        float4 q=read_rgba_clamped(src,x+i,y+j,width,height);
        if(!opaque_cel(q))continue;
        float r=rgb_delta(a,q);if(r>d){b=q;d=r;}
    }
    if(d<=1.0f/32.0f)return false;
    float vx=b.x-a.x,vy=b.y-a.y,vz=b.z-a.z;
    float n=vx*vx+vy*vy+vz*vz;
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
        float4 q=read_rgba_clamped(src,x+i,y+j,width,height);
        if(!opaque_cel(q))continue;
        float u=max_cel(0.0f,min_cel(1.0f,((q.x-a.x)*vx+(q.y-a.y)*vy+(q.z-a.z)*vz)/n));
        if(rgb_delta(q,make_float4(a.x+u*vx,a.y+u*vy,a.z+u*vz,1.0f))>1.0f/32.0f)return true;
    }
    return false;
}
__DEVICE__ bool preserve_cel_pixel(__TEXTURE2D__ src,int x,int y,int width,int height,int protectDetails){
    if(!opaque_cross(src,x,y,width,height))return true;
    if(!protectDetails)return false;
    float4 c=read_rgba_clamped(src,x,y,width,height);
    float d=max_cel(max_cel(rgb_delta(c,read_rgba_clamped(src,x-1,y,width,height)),
                            rgb_delta(c,read_rgba_clamped(src,x+1,y,width,height))),
                    max_cel(rgb_delta(c,read_rgba_clamped(src,x,y-1,width,height)),
                            rgb_delta(c,read_rgba_clamped(src,x,y+1,width,height))));
    return d>1.0f/32.0f && (thin_near(src,x,y,width,height)||third_color(src,x,y,width,height));
}

__KERNEL__ void ACMLAAPreserveTrialKernel(__CONSTANTREF__ ACMLAAPreserveTrialParams *params, __TEXTURE2D__ src, __TEXTURE2D_WRITE__ dst, int x, int y)
{


    if (x < params->srcsize[0] && y < params->srcsize[1])
    {
        int width = params->srcsize[0];
        int height = params->srcsize[1];

        int px = x;
        int py = y;

        float4 srcColor = read_rgba_clamped(src, px, py, width, height);
        float alpha = srcColor.w;
        if (params->showEdgesOnly == 0 &&
            preserve_cel_pixel(src,px,py,width,height,params->protectDetails))
        {
            _tex2DVec4Write(dst,x,y,srcColor);
            return;
        }


        int hcount = mlaa_compute_count(src, px, py, kUpperMask, width, height);
        int vcount = mlaa_compute_count(src, px, py, kRightMask, width, height);
        int hcountup = mlaa_compute_count(src, px, py + 1, kUpperMask, width, height);
        int vcountright = mlaa_compute_count(src, px - 1, py, kRightMask, width, height);

        float4 outColor;

        if (params->showEdgesOnly != 0)
        {
            float luminance = get_lum(src, px, py, width, height);
            float3 rVal = make_float3(luminance, luminance, luminance);

            if ((hcount != 0) || (vcount != 0))
            {
                rVal = make_float3(0.0f, 1.0f, 0.0f);

                if ((is_bit_set(hcount, kStopBit_BitPosition + kPosCountShift) || is_bit_set(hcount, kStopBit_BitPosition + kNegCountShift)) ||
                    (is_bit_set(vcount, kStopBit_BitPosition + kPosCountShift) || is_bit_set(vcount, kStopBit_BitPosition + kNegCountShift)))
                {
                    rVal = make_float3(0.0f, 0.0f, 1.0f);

                    int totalCount = 0;
                    totalCount += decode_count_no_stop_bit(hcount, kNegCountShift);
                    totalCount += decode_count_no_stop_bit(hcount, kPosCountShift);
                    totalCount += decode_count_no_stop_bit(vcount, kNegCountShift);
                    totalCount += decode_count_no_stop_bit(vcount, kPosCountShift);

                    if (totalCount != 0)
                    {
                        rVal = make_float3(
                            1.0f + (float)decode_count_no_stop_bit(hcountup, kNegCountShift),
                            1.0f + (float)decode_count_no_stop_bit(hcountup, kPosCountShift),
                            0.0f);
                    }
                }
            }

            outColor = make_float4(rVal.x, rVal.y, rVal.z, alpha);
        }
        else
        {
            float4 rVal = srcColor;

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

        _tex2DVec4Write(dst, x, y, outColor);
    }
}

extern "C" void preserve_filter(const float* src,float* dst,int w,int h,int protect,int show){
 Tex in{reinterpret_cast<const float4*>(src),nullptr,w,h},out{nullptr,reinterpret_cast<float4*>(dst),w,h};
 ACMLAAPreserveTrialParams p{{w,h},show,protect};
 #pragma omp parallel for schedule(static)
 for(int y=0;y<h;y++)for(int x=0;x<w;x++)ACMLAAPreserveTrialKernel(&p,in,out,x,y);
}
