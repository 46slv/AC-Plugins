#include "celrestore/celrestore_core.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace celrestore;

static void require(bool ok,const char* reason) {if(!ok) throw std::runtime_error(reason);}
static bool equal(const std::vector<float>& a,const std::vector<float>& b) {
    return a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0;
}
int main(){
    constexpr int W=521,H=512,S=W*4+8;
    const float sentinel=-123.0f;
    std::vector<float> image((size_t)S*H,sentinel);
    for(int y=0;y<H;++y)for(int x=0;x<W;++x){
        float* a=image.data()+(size_t)y*S+x*4;
        a[0]=x<W/3?0.f:x<W*2/3?.35f:1.f;
        a[1]=y<H/2?.1f:.65f;
        a[2]=(x%121==0)?0.01f:.55f;
        if(x==19) a[0]=-0.f;
        a[3]=1.f;
    }
    Params par;par.useAutoColors=true;par.thinLineProtection=true;
    par.blendGate=par.thinLineAutoColors=par.linePreserve=true;
    par.colors={{0,0,0,1},{1,1,1,1}};
    std::vector<float> expected(image.size(),sentinel), output(expected);
    int cases=0;
    auto valid=[&](const std::vector<float>& in,const Params& params,bool opaque) {
        std::fill(expected.begin(),expected.end(),sentinel);
        std::fill(output.begin(),output.end(),sentinel);
        Render(in.data(),S,expected.data(),S,W,H,params,BitDepth::F32);
        require(RenderVerifiedFloat(in.data(),S,output.data(),S,W,H,params,opaque),"verified route refused eligible source");
        require(equal(expected,output),"verified result or padded stride differs");
        ++cases;
    };
    auto invalid=[&](const std::vector<float>& in,const Params& params,bool opaque,int w=521,int h=512) {
        std::fill(output.begin(),output.end(),sentinel);
        require(!RenderVerifiedFloat(in.data(),S,output.data(),S,w,h,params,opaque),"unexpected proof success");
        require(std::all_of(output.begin(),output.end(),[&](float v){return v==sentinel;}),"failed proof changed output");
        ++cases;
    };
    valid(image,par,true);
    valid(image,par,false);
    Params legacy=par;legacy.blendGate=legacy.thinLineAutoColors=legacy.linePreserve=false;
    valid(image,legacy,true);
    Params single=par;single.threads=1;valid(image,single,true);
    Params high=par;high.threads=32;valid(image,high,true);
    auto changed=image;changed[(size_t)127*S+274*4+3]=.5f;
    invalid(changed,par,true);
    valid(changed,par,false);
    changed=image;changed[0]=std::numeric_limits<float>::quiet_NaN();invalid(changed,par,true);
    changed=image;changed[(size_t)(H-1)*S+(W-1)*4+2]=std::numeric_limits<float>::infinity();invalid(changed,par,false);
    changed=image;changed[(size_t)127*S+274*4]=2.f;invalid(changed,par,true); // conservative exponent-OR
    Params tol=par;tol.autoColorTolerance=.01f;invalid(image,tol,true);
    Params man=par;man.useAutoColors=false;invalid(image,man,true);
    Params bad=par;bad.colors.push_back({std::numeric_limits<float>::infinity(),0,0,1});invalid(image,bad,true);
    invalid(image,par,true,17,11);
    auto alias=image;
    std::fill(expected.begin(),expected.end(),sentinel);
    Render(image.data(),S,expected.data(),S,W,H,par,BitDepth::F32);
    require(RenderVerifiedFloat(alias.data(),S,alias.data(),S,W,H,par,true),"alias proof refused");
    require(equal(expected,alias),"alias output differs");
    ++cases;
    std::cout<<"Verified float proofs passed "<<cases<<"/"<<cases<<"\n";
}
