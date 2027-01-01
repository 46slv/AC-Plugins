// Independent component-reference test; no OFX/Resolve, no real footage.
#include "ac_colorkey_core.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <queue>
using namespace ac;
static int checks=0,fail=0;
static void ck(bool x,const char* name){++checks;if(!x){++fail;std::printf("FAIL %s\n",name);}}
static size_t at(int x,int y,int w){return size_t(y)*w+x;}
static void px(std::vector<float>& s,size_t i,float r,float g,float b,float a){s[4*i]=r*a;s[4*i+1]=g*a;s[4*i+2]=b*a;s[4*i+3]=a;}
static std::vector<float> render(const std::vector<float>& s,int w,int h,ColorKeyParams p){std::vector<float> d(s.size(),-123);render_colorkey(s.data(),d.data(),w,h,MaskView{},p);return d;}
static ColorKeyParams setup(){ColorKeyParams p;p.colors[0][0]=.8f;p.colors[0][1]=.6f;p.colors[0][2]=.4f;p.enabled[1]=true;p.colors[1][0]=.42f;p.colors[1][1]=.35f;p.colors[1][2]=.28f;p.tolerance=.02f;p.output_mode=KEY_OUT_RGBA;return p;}
static void oracle(const std::vector<float>& s,int w,int h,ColorKeyParams p){
 ColorKeyParams off=p;off.isolated_max_area=0;off.output_mode=KEY_OUT_MATTE;
 const auto matte=render(s,w,h,off);const size_t n=size_t(w)*h;
 std::vector<uint8_t> seen(n,0),keep(n,0);std::vector<size_t> q;
 for(size_t i=0;i<n;++i){if(seen[i]||matte[4*i+3]<=0)continue;q.clear();q.push_back(i);seen[i]=1;bool exact=false;
   for(size_t j=0;j<q.size();++j){size_t k=q[j];float a=s[k*4+3];float v[3]={0,0,0};if(a>kAlphaEps)for(int c=0;c<3;++c)v[c]=std::clamp(s[k*4+c]/a,0.f,1.f);
     float md=10.f;for(int slot=0;slot<kMaxKeyColors;++slot)if(p.enabled[slot]){float dist=0;for(int c=0;c<3;++c)dist=std::max(dist,std::abs(v[c]-p.colors[slot][c]));md=std::min(md,dist);}if(md<=std::min(p.tolerance,p.isolated_core_tolerance))exact=true;
     int x=int(k%w),y=int(k/w);for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){if(!dx&&!dy)continue;int xx=x+dx,yy=y+dy;if(xx<0||xx>=w||yy<0||yy>=h)continue;size_t b=at(xx,yy,w);if(matte[4*b+3]>0&&!seen[b]){seen[b]=1;q.push_back(b);}}
   }
   if(p.isolated_max_area==0||q.size()>size_t(p.isolated_max_area)||(p.preserve_exact_small&&exact))for(size_t k:q)keep[k]=1;
 }
 p.output_mode=KEY_OUT_RGBA;off.output_mode=KEY_OUT_RGBA;const auto old=render(s,w,h,off),got=render(s,w,h,p);bool equal=true,subset=true;
 for(size_t i=0;i<n;++i)for(int c=0;c<4;++c){const float expect=keep[i]?old[i*4+c]:0.f;if(got[i*4+c]!=expect)equal=false;if(got[4*i+3]>old[4*i+3])subset=false;}
 ck(equal,"full independent BFS oracle exact RGBA");ck(subset,"no invented selection/alpha");
}
int main(){
 int w=48,h=32;std::vector<float>s(size_t(w)*h*4,0.f);auto p=setup();
 for(int y=3;y<12;++y)for(int x=3;x<10;++x)px(s,at(x,y,w),.8f,.6f,.4f,1.f);
 // Near-match antialiased fringe attached to true selected fill: retain including partial alpha.
 px(s,at(10,8,w),.812f,.6f,.4f,.25f);
 // Four weak pixels, isolated, remove. Same color exact single intentional highlight survives.
 for(int x=20;x<24;++x)px(s,at(x,3,w),.814f,.6f,.4f,1.f);
 px(s,at(26,3,w),.8f,.6f,.4f,1.f);px(s,at(29,3,w),.8f,.6f,.4f,.25f);
 // Five weak pixels with diagonal-only connectivity: retain.
 for(int j=0;j<5;++j)px(s,at(20+j,10+j,w),.814f,.6f,.4f,1.f);
 // Mixed colors touching in selected palette; protect even 1px width.
 px(s,at(35,12,w),.42f,.35f,.28f,1.f);px(s,at(36,13,w),.812f,.6f,.4f,1.f);
 // Weak selected pixel separated by a transparent gap and an unrelated ink pixel.
 px(s,at(38,13,w),.812f,.6f,.4f,1.f);px(s,at(37,13,w),.05f,.05f,.05f,1.f);
 p.isolated_max_area=4;auto got=render(s,w,h,p);auto off=p;off.isolated_max_area=0;auto old=render(s,w,h,off);
 ck(got[4*at(10,8,w)+3]==.25f,"attached transparent coverage preserved");ck(got[4*at(20,3,w)+3]==0.f,"isolated weak group removed");ck(got[4*at(26,3,w)+3]==1.f,"exact tiny opaque detail preserved");ck(got[4*at(29,3,w)+3]==.25f,"exact tiny partial alpha preserved");ck(got[4*at(24,14,w)+3]==1.f,"thin diagonal 5px near-match stroke preserved");ck(got[4*at(36,13,w)+3]==1.f,"multicolor contact keeps weak neighbor");ck(got[4*at(38,13,w)+3]==0.f,"transparent/unselected gap not bridged");ck(old[4*at(20,3,w)+3]==1.f,"off retains legacy selection");
 oracle(s,w,h,p);p.preserve_exact_small=false;got=render(s,w,h,p);ck(got[4*at(26,3,w)+3]==0.f,"explicit no-preserve tiny exact removed");oracle(s,w,h,p);
 // Differential property-test across deterministic sparse, dense and irregular components.
 std::mt19937 rng(20261230);
 for(int trial=0;trial<80;++trial){w=5+int(rng()%47);h=5+int(rng()%49);s.assign(size_t(w)*h*4,0.f);p=setup();
  for(size_t i=0;i<size_t(w)*h;++i){unsigned mode=rng()%10;float a=mode<2?0.f:(mode<4?.25f:1.f);if(mode==2||mode==4)px(s,i,.8f,.6f,.4f,a);else if(mode==3||mode==5||mode==6)px(s,i,.813f,.6f,.4f,a);else if(mode==7||mode==8)px(s,i,.433f,.35f,.28f,a);else px(s,i,.1f,.1f,.11f,a);}
  for(int count:{0,1,4,16,64}){p.isolated_max_area=count;p.preserve_exact_small=bool(trial%2);oracle(s,w,h,p);}
 }
 std::printf("Region trial checks=%d failures=%d\n",checks,fail);return fail?1:0;
}
