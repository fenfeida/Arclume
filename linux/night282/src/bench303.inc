// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.

} // anon
} // xenithium::kernels
#include <cstdio>
#include <numeric>
#include <vector>
#include <chrono>
#include <sycl/ext/oneapi/experimental/graph.hpp>
using namespace xenithium::kernels;
namespace sx=sycl::ext::oneapi::experimental;
using namespace std::chrono;
int main(int argc,char**argv) try {
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  unsigned seed=732947;auto rd=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  constexpr int cap=262144,N=cap/64,R=64,L=10,BS=cap/4;
  static_assert(sizeof(qsa_bf16)==2);
  std::vector<void*> refs;
  auto dev=[&](size_t bytes){void*p=sycl::malloc_device(bytes,q);if(!p)throw std::bad_alloc();refs.push_back(p);return p;};
  auto up=[&](auto&v){auto p=dev(v.size()*sizeof(v[0]));q.memcpy(p,v.data(),v.size()*sizeof(v[0])).wait_and_throw();return (decltype(v.data()))p;};
  auto gen=[&](size_t n){std::vector<qsa_bf16> x(n);for(auto&v:x)v=qsa_bf16(std::ldexp(float(int(rd()%1025)-512),int(rd()%13)-16));return up(x);};
  std::vector<int> idx(N*2);
  for(int i=0;i<N;i++){idx[i]=(i*73+613)%N;idx[i+N]=(i*917+731)%N;}
  QsaCache cache[L];QsaScratch u[L],u2[L];
  int32_t* rec=(int32_t*)dev(2*kSegRec*4);
  const int* pg=up(idx);
  uint32_t*scorebuf=(uint32_t*)dev((size_t(R)*BS+256)*4);
  for(int j=0;j<L;j++){
    auto&c=cache[j];c.pages=pg;c.max_tokens=cap;c.slot_pages=N;
    c.kc=gen(size_t(BS)*128);c.tkc=gen(R*128);
    u[j].iq=gen(size_t(R+4)*512);u[j].score=scorebuf+128;
    u2[j]=u[j];
    std::vector<qsa_bf16> iq(4096),p(4096);
    q.memcpy(iq.data(),u[j].iq,8192).wait_and_throw();
    for(int r=0;r<8;r++)for(int h=0;h<4;h++)for(int d=0;d<128;d++)
       p[(r/2)*1024+(d/16)*128+((d%16)/2)*16+(r%2)*8+h*2+(d&1)]=iq[r*512+h*128+d];
    u2[j].iq=up(p);
  }
  int cases=0;size_t checked=0;
  auto go=[&](bool tree,int rows,int seg,int pos,bool time){
    int32_t r[kSegRec*2]{};
    auto len=seg?seg:rows;
    if(pos+len>cap)throw std::runtime_error("pos");
    for(int s=0;s<(seg?2:1);s++){
       auto*p=r+s*kSegRec;p[kSegPos]=pos-s*29;p[kSegSlot]=s;
       if(tree && !s){
          int par[16]{-1,0,1,2,3,2,1,0,7,8,9,10,11,12,13,14};
          const uint64_t tw=tree_word(par,len);
          p[kSegTree]=int32_t(tw);p[kSegTreeHi]=int32_t(tw>>32);
       }
    }
    q.memcpy(rec,r,sizeof(r)).wait_and_throw();
    const int bound=(pos+len)/4, stride=std::min(BS,((bound+15)/16)*16);
    const SegW sw{rec,kSegRec,seg};
    const int ne=rows*stride+256;
    std::vector<uint32_t>a(ne),b(ne);
    auto run=[&](int v,int j){
      auto&c=cache[j];auto&sc=u[j];
      if(v==0) {if(tree)score<true>(q,rows,c,sw,bound,sc,stride);else score<false>(q,rows,c,sw,bound,sc,stride);return;}
      if(v==2) {if(tree)score290<true,2>(q,rows,c,sw,bound,sc,stride);else score290<false,2>(q,rows,c,sw,bound,sc,stride);return;}
      if(v==4) {if(tree)score290<true,4>(q,rows,c,sw,bound,sc,stride);else score290<false,4>(q,rows,c,sw,bound,sc,stride);return;}
      if(v==5){score300<2>(q,c,sw,bound,u2[j],stride);return;}
      if(v==6){score300<4>(q,c,sw,bound,u2[j],stride);return;}
      if(v==8){score300<8>(q,c,sw,bound,u2[j],stride);return;}
      throw std::runtime_error("variant");
    };
    const uint32_t sentinel=0xfefeefef;
    std::vector<int> vs{0,2,4,5,6,8};
    for(int v:vs){
      auto& y=v?b:a;
      for(int trial=0;trial<(v?2:1);trial++){
        q.fill(scorebuf,sentinel,size_t(ne));run(v,0);q.memcpy(y.data(),scorebuf,ne*4).wait_and_throw();
        for(int i=0;i<ne;i++){
          if((i<128||i>=ne-128)?(y[i]!=sentinel):(y[i]!=sentinel&&(y[i]&0x7f800000u)==0x7f800000u)){
            printf("guard/nf tree=%d rows=%d seg=%d p=%d v=%d i=%d %08x\n",tree,rows,seg,pos,v,i,y[i]);throw std::runtime_error("bounds");
          }
          if(v && y[i]!=a[i]){
            printf("different tree=%d rows=%d seg=%d p=%d v=%d i=%d %08x vs %08x\n",tree,rows,seg,pos,v,i,a[i],y[i]);throw std::runtime_error("diff");
          }
        }
        if(v){checked+=ne;cases++;}
      }
    }
    if(!time)return;
    auto graph=[&](int v){
      sx::command_graph g(q.get_context(),q.get_device());g.begin_recording(q);
      for(int j=0;j<L;j++)run(v,j);g.end_recording();return g.finalize();
    };
    using G=decltype(graph(0));
    std::vector<G> gs;
    for(int v:vs)gs.emplace_back(graph(v));
    std::vector<double>times[9];
    for(int rep=0;rep<10;rep++){
      for(int i=0;i<int(vs.size());i++){
        int k=(rep&1)?vs.size()-i-1:i;
        auto t=steady_clock::now();q.ext_oneapi_graph(gs[k]).wait_and_throw();
        if(rep>=2)times[vs[k]].push_back(duration<double,std::micro>(steady_clock::now()-t).count()/L);
      }
    }
    printf("tree=%d rows=%d p=%d",tree,rows,pos);
    for(int v:vs){
      auto&ts=times[v];std::sort(ts.begin(),ts.end());printf(" v%d=%.3f",v,(ts[3]+ts[4])*.5);
    }puts("");fflush(stdout);
  };
  for(int k:{2048,4096,8192,16384,32768,65536,131072,262144}){
    go(true,8,0,k-8,true);
    for(int i=0;i<32;i++)go(true,8,0,k-8-i,false);
    for(int i:{1,3,7,10,28,31})go(false,8,0,k-8-i,false);
  }
  for(auto p:refs)sycl::free(p,q);
  printf("QSCORE_OK cases=%d words=%zu diff=0 nf=0\n",cases,checked);
  return 0;
}catch(std::exception&e){fprintf(stderr,"ex: %s\n",e.what());return 1;}
