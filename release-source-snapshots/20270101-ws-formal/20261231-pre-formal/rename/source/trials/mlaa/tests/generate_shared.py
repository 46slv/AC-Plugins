from pathlib import Path
import hashlib,re
d=Path(__file__).resolve().parent.parent
f=d/'reference/ACMLAAPreserveTrial.fuse';assert hashlib.sha256(f.read_bytes()).hexdigest()=='c9f4859c935134df243fe1a422649ae941c53fb20968300eb03340b61e781f09'
s=f.read_text().split('ACMLAAPreserveTrialKernelSource = [[\n',1)[1].split('\n]]',1)[0]
# Keep the original morphology and detail protection functions. Use an exact
# cached luma/edge plane, source-local coordinate reader, and return a color.
s=s.replace('__DEVICE__','CPHD').replace('__TEXTURE2D__','MPTex').replace('float4','MPColor').replace('float3','MPColor3').replace('make_MPColor','mp_color').replace('make_MPColor3','mp_color3').replace('_fabs','mp_abs').replace('_sqrtf','mp_sqrt')
# Replacement order may have transformed make_float4 to make_MPColor first.
s=s.replace('mp_color3','mp_color3')
s=s.replace('return _tex2DVecN(src, (float)cx, (float)cy, 15);','const CPFloat4 p=*reinterpret_cast<const CPFloat4*>(src.view.p+static_cast<long long>(cy)*src.view.stride+static_cast<long long>(cx)*16);return {p.r,p.g,p.b,p.a};')
a=s.index('CPHD float get_lum(');b=s.index('CPHD bool compare_colors',a)
s=s[:a]+'''CPHD float mp_luma_raw(MPTex src,int x,int y,int width,int height){
    MPColor col=read_rgba_clamped(src,x,y,width,height);
    return (0.299f * col.x + 0.587f * col.y + 0.114f * col.z) * col.w;
}
CPHD float get_lum(MPTex src, int x, int y, int width, int height){
    if(src.plane)return src.plane[clamp_int(y,0,height-1)*width+clamp_int(x,0,width-1)].lum;
    return mp_luma_raw(src,x,y,width,height);
}
'''+s[b:]
# Same edge predicate, including clamped outer-coordinate behavior.
old='''    float center = get_lum(src, ox, oy, width, height);
    float neighbor = mask == kUpperMask ?
        get_lum(src, ox, oy - 1, width, height) : get_lum(src, ox + 1, oy, width, height);
    return compare_colors(center, neighbor);'''
new='''    if(src.plane){
        if(mask==kUpperMask&&(oy<=0||oy>=height))return false;
        if(mask==kRightMask&&(ox<0||ox>=width-1))return false;
        int ix=clamp_int(ox,0,width-1),iy=clamp_int(oy,0,height-1);
        return (src.plane[iy*width+ix].flags&mask)!=0;
    }
    float center = get_lum(src, ox, oy, width, height);
    float neighbor = mask == kUpperMask ?
        get_lum(src, ox, oy - 1, width, height) : get_lum(src, ox + 1, oy, width, height);
    return compare_colors(center, neighbor);'''
assert old in s;s=s.replace(old,new)
a=s.index('CPHD bool opaque_cross(');b=s.index('CPHD bool thin_detail',a)
s=s[:a]+'''CPHD bool opaque_at(MPTex src,int x,int y,int width,int height){
    if(src.plane)return (src.plane[clamp_int(y,0,height-1)*width+clamp_int(x,0,width-1)].flags&4)!=0;
    return opaque_cel(read_rgba_clamped(src,x,y,width,height));
}
CPHD bool opaque_cross(MPTex src,int x,int y,int width,int height){
    return opaque_at(src,x,y,width,height)&&opaque_at(src,x-1,y,width,height)&&opaque_at(src,x+1,y,width,height)&&
           opaque_at(src,x,y-1,width,height)&&opaque_at(src,x,y+1,width,height);
}
'''+s[b:]
s=s[:s.index('__KERNEL__ void ACMLAAPreserveTrialKernel')]+'''// Build both directed edge bits and opaque status from precisely the same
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
'''
orig=f.read_text().split('__KERNEL__ void ACMLAAPreserveTrialKernel',1)[1].split('\n]]',1)[0]
body=orig[orig.index('        MPColor srcColor'):] if '        MPColor srcColor' in orig else orig[orig.index('        float4 srcColor'):]
body=body.replace('float4','MPColor').replace('float3','MPColor3').replace('make_MPColor','mp_color').replace('params->showEdgesOnly','p.showEdgesOnly').replace('params->protectDetails','p.protectDetails')
body=body.replace('_tex2DVec4Write(dst,x,y,srcColor);\n            return;','return srcColor;')
end=body.index('        _tex2DVec4Write(dst, x, y, outColor);')
body=body[:end]+'        return outColor;\n}\n'
# Skip flat interiors only if all four counts would be zero. Preserve guard
# remains exact at actual boundaries. Diagnostic bypasses this optimization.
first='''        if (p.showEdgesOnly == 0 &&
            preserve_cel_pixel(src,px,py,width,height,p.protectDetails))'''
replacement='''        if(p.showEdgesOnly==0&&!opaque_cel(srcColor))return srcColor;
        if(p.showEdgesOnly==0&&!opaque_cross(src,px,py,width,height))return srcColor;
        if(p.showEdgesOnly==0&&!mlaa_edge_at(src,px,py,kUpperMask,width,height)&&
           !mlaa_edge_at(src,px,py,kRightMask,width,height)&&!mlaa_edge_at(src,px,py+1,kUpperMask,width,height)&&
           !mlaa_edge_at(src,px-1,py,kRightMask,width,height))return srcColor;
        if (p.showEdgesOnly == 0 &&
            p.protectDetails && preserve_cel_pixel(src,px,py,width,height,p.protectDetails))'''
assert first in body;body=body.replace(first,replacement)
s+='CPHD MPColor mp_pixel(MPTex src,int px,int py,int width,int height,MPParams p){\n'+body
header='''#pragma once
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
'''
s=header+s
assert '_tex2D' not in s and 'params->' not in s and 'make_MPColor' not in s
(d/'src/mlaa_preserve_shared.h').write_text(s)
