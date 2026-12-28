// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
#pragma once
#include <bit>
#include <cstdint>
#include <deque>
#include <cmath>
#include <string>
#include <cstring>
#include <algorithm>
#include <vector>
#include "xenithium/util/gumbel.hpp"
namespace diag808 {
constexpr int V=248320;
static std::vector<uint16_t> bookp,books;
static bool enable(){return std::getenv("ARC_TRACE808")!=nullptr;}
static void book(const char*nm,void*p,size_t n){
 if(!enable())return;
 if(n!=size_t(V)*256*2)throw std::runtime_error("808 tables");
 auto &v=std::strstr(nm,"predecessor")?bookp:books;
 v.resize(n/2);std::memcpy(v.data(),p,n);
}
static float bf(uint16_t u){return std::bit_cast<float>(uint32_t(u)<<16);}
static float br(float v){
 const uint32_t u=std::bit_cast<uint32_t>(v);
 return bf(uint16_t((u+32767+((u>>16)&1))>>16));
}
struct Frame {
 float raw[7][16],delta[7][16],pair[7][16][16];
 int32_t ids[7][16];int32_t where[7];int step,req,start,inv,n;
};
static std::deque<Frame> pending;
static Frame next;
static bool active=false;
static void start(const uint64_t *key,const float*hp,int first,uint64_t salt,uint64_t pos,float inv,int sub,int special){
 if(first<0||first>=V||bookp.empty()||books.empty())throw std::runtime_error("808 bad predecessor");
 Frame& f=next; f.n=0;f.inv=int(1000*inv+.5f);
 for(int i=0;i<7;i++){
  auto h=hp+256*(i+1);
  for(int j=0;j<16;j++){
   uint64_t v=key[(i+1)*16+j]; int idx=int(0xfffffffeu-uint32_t(v));
   if(sub>0&&idx>=sub)idx=idx-sub+special;
   if(idx<0||idx>=V)throw std::runtime_error("808 key");
   const uint16_t u=uint16_t(v>>32); f.ids[i][j]=idx;
   f.raw[i][j]=bf((u&0x8000)?u&0x7fff:~u);
   const float g=inv>0?xenithium::util::gumbel(salt,pos+i,idx):0;
   f.delta[i][j]=std::isfinite(g)?g:0;
  }
  for(int p=0;p<(i?16:1);p++){
   auto a=bookp.data()+256*(i?f.ids[i-1][p]:first);
   float prod[256];
   for(int l=0;l<256;l++)prod[l]=br(bf(a[l])*br(h[l]));
   for(int j=0;j<16;j++){
    auto v=books.data()+256*f.ids[i][j];float sum=0;
    for(int k=0;k<16;k++){
     float z=0;for(int l=k*16;l<(k+1)*16;l++)z=std::fma(prod[l],bf(v[l]),z);
     sum+=z;
    }
    f.pair[i][p][j]=sum;
   }
  }
 }
 active=true;
}
static void save(const Frame&f){
 static FILE*fp=std::fopen(std::getenv("ARC_TRACE808"),"wbx");
 int32_t a[12]={808,f.req,f.start,f.step,f.inv};
 std::copy_n(f.where,7,a+5);
  (void)a;(void)fp;
}
}
extern "C" void probe808(unsigned req,int q,const int32_t *nx,int keep){
 using namespace diag808;
 if(!active||!nx||keep<1||keep>8)return;
 active=false;
  static FILE*rec=std::fopen(std::getenv("ARC_IDENT825"),"wbx");
  int32_t ix[12]={825,int32_t(req),q,keep};
  std::copy_n(nx,keep,ix+4);
  if(!rec||std::fwrite(ix,4,12,rec)!=12||std::fwrite(next.ids,4,112,rec)!=112)throw std::runtime_error("S825 save");
  if(!pending.empty()&&(pending.back().req!=int(req)||pending.back().start+pending.back().step!=q))pending.clear();
 next.req=req;next.start=q;next.step=keep;pending.push_back(next);
 for(auto&f:pending){
  if(f.start+f.n!=q)throw std::runtime_error("808 off by one");
  for(int j=0;j<keep&&f.n<7;j++,f.n++){
   int k=f.n;f.where[k]=-1;
   for(int b=0;b<16;b++)if(f.ids[k][b]==nx[j])f.where[k]=b;
  }
 }
 while(!pending.empty()&&pending.front().n==7){save(pending.front());pending.pop_front();}
}
