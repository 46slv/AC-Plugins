#include "cuda_bind.h"
#include "cuda_driver_abi.h"
#include <vector>
#include <cmath>
#include <array>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <cstring>
#include <chrono>
#include <string>
#include <numeric>
#include <limits>
#include <memory>
namespace {
void cu(CUresult r,const char*n){if(r!=CUDA_SUCCESS){const char*s=nullptr;cuGetErrorName(r,&s);throw std::runtime_error(std::string(n)+": "+(s?s:"unknown"));}}
void ck(bool x,const char*n){if(!x)throw std::runtime_error(n);}
struct Dev {
 CUdeviceptr p=0;size_t n=0;
 explicit Dev(size_t size):n(size){cu(cuMemAlloc(&p,size),"alloc test device");}
 ~Dev(){if(p)cuMemFree(p);}
 Dev(const Dev&)=delete;Dev& operator=(const Dev&)=delete;
 void put(const void* v){cu(cuMemcpyHtoD(p,v,n),"upload test");}
 void get(void*v){cu(cuMemcpyDtoH(v,p,n),"download test");}
};
struct Stream {CUstream s=nullptr;Stream(){cu(cuStreamCreate(&s,CU_STREAM_NON_BLOCKING),"stream create");}~Stream(){if(s){cuStreamSynchronize(s);cuStreamDestroy(s);}}};
const char* cp(CUdeviceptr p){return reinterpret_cast<const char*>(uintptr_t(p));}
char* mp(CUdeviceptr p){return reinterpret_cast<char*>(uintptr_t(p));}
using acps::Pixel;using acps::Params;using acps::Geometry;
float val(float x){return acps::fin(x)?acps::cl(x,0.f,1.f):0.f;}
void store(std::vector<char>&x,int stride,int x0,int y0,Pixel p){std::memcpy(x.data()+size_t(y0)*stride+x0*16,&p,16);}
Pixel read(const std::vector<char>&x,int stride,int x0,int y0){Pixel p;std::memcpy(&p,x.data()+size_t(y0)*stride+x0*16,16);return p;}
int passed=0,alphaExact=0,byteExact=0;double worst=0;uint64_t checkedPixels=0;
void compare(Pixel a,Pixel b){
 ck(std::memcmp(&a.a,&b.a,4)==0,"alpha changed");
 ++alphaExact;++checkedPixels;
 float aa[]={a.r,a.g,a.b},bb[]={b.r,b.g,b.b};
 for(int i=0;i<3;i++){
  if(std::memcmp(aa+i,bb+i,4)==0)continue;
  ck(std::isfinite(aa[i])&&std::isfinite(bb[i]),"nonfinite mismatch");
  double diff=std::abs(double(aa[i])-bb[i]);worst=std::max(worst,diff);
  ck(diff<=2e-5*(1+std::abs(double(aa[i]))),"GPU vs CPU RGB mismatch");
 }
 if(!std::memcmp(&a,&b,16))++byteExact;
}
Pixel convert(Pixel p,int pmSrc,int pmDst){
 if(pmSrc==pmDst)return p;
 if(!acps::validColor(p)){p.r=p.g=p.b=0;}
 else if(pmSrc)p=acps::straight(p,1);
 else{p.r*=p.a;p.g*=p.a;p.b*=p.a;}return p;
}
void one(int j,CUstream stream){
 int w=1+(j*43)%287,h=1+(j*67)%193;
 if(j%16==0){w=721;h=401;} // nontrivial runs, odd bounds
 int x0=-13+j%9,y0=-7-j%3,pm=j&1,dstPm=j%3?pm:!pm;
 bool hasMask=j%3==0,crop=j%4==0,padded=j%2==0;
 int stride=w*16+(padded?48:0);
 std::vector<char> srcBytes(size_t(stride)*h,0x42);
 std::vector<Pixel> src(size_t(w)*h),ref(size_t(w)*h);std::vector<float> mask(size_t(w)*h,0);
 std::mt19937 rng(0x43+j);
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){
  float alpha=(x+y+j)%13==0?0.f:float((rng()%20)+1)/20;
  auto sample=[&](){return float(int(rng()%2001)-400)/200;};
  Pixel p{sample(),sample(),sample(),alpha};
  if(pm&&alpha>0){p.r*=alpha;p.g*=alpha;p.b*=alpha;}
  if(!alpha)p={99,-2,8,0}; // zero-alpha hidden RGB never migrates
  if(j%7==0&&x==2&&y==3)p.r=std::numeric_limits<float>::quiet_NaN();
  src[y*w+x]=p;store(srcBytes,stride,x,y,p);
 }
 Dev devSrc(srcBytes.size());devSrc.put(srcBytes.data());
 acps::DeviceImage si{cp(devSrc.p),stride,x0,y0,x0+w,y0+h,x0,y0,x0+w,y0+h,4,pm};
 int mx=x0+2,my=y0+1,mw=std::max(1,w-4),mh=std::max(1,h-2),ch=j%2?1:4;
 int ms=mw*ch*4+16;std::vector<char> maskBytes(size_t(ms)*mh,0);
 acps::DeviceImage mi{};std::unique_ptr<Dev> dm;
 if(hasMask){
   for(int yy=0;yy<mh;yy++)for(int xx=0;xx<mw;xx++){
    float m=(xx+yy)%7==0?0.f:((xx+yy)%3==0?.35f:1.f);
    float v[4]={m,m,m,1};std::memcpy(maskBytes.data()+size_t(yy)*ms+xx*ch*4,v,ch*4);
    int gx=mx+xx-x0,gy=my+yy-y0;
    if(gx>=0&&gx<w&&gy>=0&&gy<h)mask[gy*w+gx]=ch==1?m:val(.2126f*m+.7152f*m+.0722f*m);
   }
   dm=std::make_unique<Dev>(maskBytes.size());dm->put(maskBytes.data());
   mi={cp(dm->p),ms,mx,my,mx+mw,my+mh,mx,my,mx+mw,my+mh,ch,1};
 }
 std::array<float,12>a={0,90,180,-90,45,33,135,315,-11,87,179,225};
 Params p;p.direction=a[j%12];p.low=j%4==0?-1:0.1f;p.high=j%5==0?10.f:1.f;p.mix=j%10==0?0.f:j%4==0?.6f:1.f;
 p.mode=j%4;p.maxSegment=2+(j*17)%255;p.centerX=.5f;p.centerY=.5f;p.sizeX=j%3==0?.7f:1.f;p.sizeY=j%7==0?.8f:1.f;
 float sx=j%5==0?.5f:1.f,sy=j%8==0?.75f:1.f,par=j%10==0?1.25f:1.f;
 auto g=acps::geometry(w,h,p,sx,sy,par);p=acps::normalize(p);
 acps::process(src.data(),ref.data(),hasMask?mask.data():nullptr,g,p,pm);
 int ox=x0,oy=y0,ow=w,oh=h;
 if(crop){ox=x0-2;oy=y0-1;ow=w+4;oh=h+2;}
 int os=ow*16+(padded?32:0);
 std::vector<char> dest(size_t(os)*oh,0x5d);Dev dd(dest.size());dd.put(dest.data());
 acps::DeviceOutput di{mp(dd.p),os,ox,oy,ox+ow,oy+oh,dstPm};
 acps::Window win{ox,oy,ox+ow,oy+oh};
 if(crop&&ow>4&&oh>4){win.x1++;win.y1++;win.x2--;win.y2--;}
 acps::GPUReport rep;std::string err;
 if(!acps::cuda_render(si,di,hasMask?&mi:nullptr,win,g,p,stream,true,true,rep,err))throw std::runtime_error("GPU render "+std::to_string(j)+" "+err);
 ck(rep.overflow==0&&rep.segments<=unsigned(w*h/2),"segment capacity");
 dd.get(dest.data());
 for(int y=oy;y<oy+oh;y++)for(int x=ox;x<ox+ow;x++){
  Pixel got=read(dest,os,x-ox,y-oy);
  if(x<win.x1||x>=win.x2||y<win.y1||y>=win.y2){
   unsigned char sentinel[16];memset(sentinel,0x5d,16);ck(!memcmp(&got,sentinel,16),"outside window changed");continue;
  }
  Pixel want{};
  if(x>=x0&&x<x0+w&&y>=y0&&y<y0+h)want=convert(ref[size_t(y-y0)*w+x-x0],pm,dstPm);
  compare(want,got);
 }
 for(int y=0;y<oh;y++)for(int i=ow*16;i<os;i++)ck((unsigned char)dest[size_t(y)*os+i]==0x5d,"row padding changed");
 ++passed;
}
void streamOrdering(CUstream s){
 const int w=512,h=128;size_t bytes=size_t(w)*h*16;
 Pixel* pinned=nullptr;cu(cuMemAllocHost((void**)&pinned,bytes),"pinned");
 std::vector<Pixel> expected(size_t(w)*h),out(expected.size());
 for(int i=0;i<w*h;i++){float x=float(i%97)/97;pinned[i]={x,.2f,.8f,1};}
 Dev a(bytes),b(bytes);
 // The upload is queued on a nonblocking stream, then the output is queued
 // without an intervening sync. A renderer using the default stream is racy.
 cu(cuMemcpyHtoDAsync(a.p,pinned,bytes,s),"stream upload");
 Params p;p.low=0;p.high=1;auto g=acps::geometry(w,h,p);
 acps::process(pinned,expected.data(),nullptr,g,p,0);
 acps::DeviceImage si{cp(a.p),w*16,0,0,w,h,0,0,w,h,4,0};
 acps::DeviceOutput di{mp(b.p),w*16,0,0,w,h,0};acps::GPUReport rep;std::string err;
 ck(acps::cuda_render(si,di,nullptr,{0,0,w,h},g,p,s,true,false,rep,err),err.c_str());
 cu(cuStreamSynchronize(s),"stream order fence");b.get(out.data());
 for(size_t i=0;i<out.size();i++)compare(expected[i],out[i]);
 cu(cuMemFreeHost(pinned),"pinned free");std::cout<<"nondefault stream ordered PASS\n";
}
double med(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
void bench(int w,int h,float angle,int limit,CUstream s,bool dense=false){
 size_t n=size_t(w)*h,bytes=n*16;
 std::vector<Pixel> host(n);
 std::mt19937 rng(723);
 for(int y=0;y<h;y++)for(int x=0;x<w;x++){
  float r=dense?float(rng()%1000)/1000.f:(std::sin(x/19.f)+1)*.5f;
  float g=dense?float(rng()%1000)/1000.f:(std::cos(y/47.f)+1)*.5f;
  host[size_t(y)*w+x]={r,g,float(x%211)/211,1};
 }
 Dev a(bytes),b(bytes);a.put(host.data());
 Params p;p.direction=angle;p.maxSegment=limit;p.low=dense?0.f:.25f;p.high=1;auto geom=acps::geometry(w,h,p);
 acps::DeviceImage si{cp(a.p),w*16,0,0,w,h,0,0,w,h,4,0};acps::DeviceOutput di{mp(b.p),w*16,0,0,w,h,0};
 acps::GPUReport rep;std::string err;
 CUevent start,end;cu(cuEventCreate(&start,0),"event start");cu(cuEventCreate(&end,0),"event end");
 for(int i=0;i<2;i++){ck(acps::cuda_render(si,di,nullptr,{0,0,w,h},geom,p,s,true,false,rep,err),err.c_str());cu(cuStreamSynchronize(s),"warmup");}
 std::vector<double> gpu,wall;
 for(int i=0;i<(h==1080?9:5);i++){
  auto now=std::chrono::steady_clock::now();
  cu(cuEventRecord(start,s),"begin timing");
  ck(acps::cuda_render(si,di,nullptr,{0,0,w,h},geom,p,s,true,false,rep,err),err.c_str());
  cu(cuEventRecord(end,s),"end timing");cu(cuEventSynchronize(end),"measure stream fence");
  float ms=0;cu(cuEventElapsedTime(&ms,start,end),"event elapsed");gpu.push_back(ms);
  wall.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-now).count());
 }
 cu(cuEventDestroy(start),"event destroy");cu(cuEventDestroy(end),"event destroy");
 std::cout<<std::fixed<<std::setprecision(3)<<"BENCH "<<w<<"x"<<h<<" angle="<<angle<<" cap="<<limit<<" dense="<<dense
          <<" gpuMedianMs="<<med(gpu)<<" gpuMaxMs="<<*std::max_element(gpu.begin(),gpu.end())
          <<" wallMedianMs="<<med(wall)<<" scratchMiB="<<rep.scratchBytes/1048576.0
          <<" directInput="<<rep.directInput<<" directOutput="<<rep.directOutput<<" asyncAlloc="<<rep.asyncAlloc<<"\n";
}
}
int main(int argc,char**argv){
 try{
  cu(cuInit(0),"cuInit");CUdevice dev;cu(cuDeviceGet(&dev,0),"device0");
  char name[256]={};cu(cuDeviceGetName(name,sizeof(name),dev),"name");int major,minor;cu(cuDeviceGetAttribute(&major,75,dev),"major");cu(cuDeviceGetAttribute(&minor,76,dev),"minor");
  std::cout<<"GPU "<<name<<" compute "<<major<<"."<<minor<<"\n";
  CUcontext ctx;cu(cuDevicePrimaryCtxRetain(&ctx,dev),"primary context");cu(cuCtxSetCurrent(ctx),"set context");
  {Stream oneStream,secondStream;
   for(int j=0;j<72;j++){/* reverse test evaluation order, two non-default streams */int ix=(j%2)?71-j/2:j/2;one(ix,j%2?secondStream.s:oneStream.s);}
   std::cout<<"GPU parity PASS "<<passed<<"/72; pixels="<<checkedPixels<<" alpha exact="<<alphaExact<<" RGBA byte exact="<<byteExact<<" maxRGBAbs="<<worst<<"\n";
   streamOrdering(oneStream.s);
   for(float angle:{0.f,33.f,90.f})bench(1920,1080,angle,96,oneStream.s);
   bench(1920,1080,33,96,oneStream.s,true);
   for(float angle:{0.f,33.f,90.f})bench(3840,2160,angle,96,oneStream.s);
   acps::cuda_cleanup();
  }
  cu(cuDevicePrimaryCtxRelease(dev),"release context");std::cout<<"PASS\n";return 0;
 }catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}
}
