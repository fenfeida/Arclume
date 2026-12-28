// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
namespace k=xenithium::kernels;
using namespace xenithium::kernels::dg2pf;
using namespace std::chrono;
class Trim429;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 2;
  const auto eng=dnnl::sycl_interop::make_engine(q.get_device(),q.get_context());
  auto stream=dnnl::sycl_interop::make_stream(eng,q);
  auto mk=[&](const Md &md,void *d){return dnnl::sycl_interop::make_memory(md,eng,dnnl::sycl_interop::memory_kind::usm,d);};
  constexpr int M=1280,K=2048,N=272,P=1280,Guard=256;
  std::vector<void*> all;
  auto dev=[&]<class T>(size_t n){
    auto p=sycl::aligned_alloc_device<T>(4096,n,q);if(!p)throw std::bad_alloc();all.push_back(p);return p;
  };
  auto a=dev.template operator()<bf16>(M*K*2);
  auto w=dev.template operator()<bf16>(P*K);
  auto packed=dev.template operator()<bf16>(N*K);
  auto z=dev.template operator()<float>(M*P+Guard);
  auto y=dev.template operator()<float>(M*N+Guard);
  uint32_t seed=11072429;
  auto rand=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  auto value=[&](int lim){return bf16(std::ldexp(float(int(rand()%2049)-1024),int(rand()%lim)-10-lim/2));};
  std::vector<bf16> inp(M*K*2),plain(P*K,bf16(0.f)),pack(N*K);
  int i=0;
  for(auto &v:inp)v=value(i++<M*K?6:25);
  for(int n=0;n<N;n++)for(int x=0;x<K;x++){
    int j=x/16,t=n/16,c=n%16,b=x%16;
    int off=((j/8)*(N/16)+t)*2048+(j&7)*256+c*2+(b/2)*32+b%2;
    pack[off]=plain[n*K+x]=value(10);
  }
  q.memcpy(a,inp.data(),inp.size()*2);q.memcpy(w,plain.data(),plain.size()*2);
  q.memcpy(packed,pack.data(),pack.size()*2).wait_and_throw();
  size_t total=0;
  int failures=0;
  const std::array<int,8> widths={1280,272,320,384,512,640,768,0};
  unsigned reject=0;
  for(int m:{128,129,192,255,256,320,384,512,640,768,1024,1152,1279,1280}){
    const size_t len=m*N;
    std::vector<float> ref[2],out(len+Guard),guard(Guard);
    std::vector<BPrimitive> mm;
    std::array<std::array<std::unordered_map<int,dnnl::memory>,2>,8> args;
    mm.reserve(widths.size());
    for(int j=0;j<int(widths.size())-1;j++){
      int n=widths[j];mm.emplace_back(eng,m,n,K,K,n,1);auto &p=mm.back();
      for(int h=0;h<2;h++)args[j][h]={{DNNL_ARG_SRC,mk(p.src,a+h*M*K)},{DNNL_ARG_WEIGHTS,mk(p.wei,w)},{DNNL_ARG_DST,mk(p.dst,n==N?y:z)}};
    }
    auto run=[&](int j,int h){
      int n=widths[j];
      if(!n){k::narrow387::run<4,16,4,false>(q,m,N,a+h*M*K,K,packed,y,N);return;}
      dnnl::sycl_interop::execute(mm[j].mm,stream,args[j][h]);
      if(n!=N)q.parallel_for<Trim429>(sycl::range<1>(size_t(m)*17),[=](sycl::id<1> ii) SYCL_ESIMD_KERNEL {
        int row=ii[0]/17,col=(ii[0]%17)*16;
        es::block_store<float,16>(y+size_t(row)*N+col,es::block_load<float,16>(z+size_t(row)*n+col));
      });
    };
    for(unsigned j=0;j<widths.size();j++){
      size_t bad=0,inf=0;
      for(int trial=0;trial<4;trial++){
        int h=trial%2,n=widths[j];
        q.memset(y,255,4*(len+Guard));q.memset(z,255,4*(size_t(m)*P+Guard));
        run(j,h);
        q.memcpy(out.data(),y,out.size()*4);
        q.memcpy(guard.data(),z+size_t(m)*n,Guard*4).wait_and_throw();
        if(!j&&trial<2)ref[h]=out;
        for(size_t l=0;l<len;l++){
          bad+=std::memcmp(&out[l],&ref[h][l],4)!=0;
          inf+=!std::isfinite(out[l]);
        }
        for(int l=0;l<Guard;l++){
          uint32_t c,d;std::memcpy(&c,&out[len+l],4);std::memcpy(&d,&guard[l],4);
          if(c!=0xffffffffu||d!=0xffffffffu)throw std::runtime_error("bounds");
        }
        total+=len;
      }
      if(inf||!j&&bad)throw std::runtime_error("reference");
      if(bad)reject|=1u<<j;
      printf("W429 m=%d n=%d samples=%zu diff=%zu nf=%zu\n",m,widths[j],len*4,bad,inf);fflush(stdout);
    }
    std::array<std::vector<double>,8> points;
    for(int rep=0;rep<18;rep++)for(int idx=0;idx<8;idx++){
      int j=(rep&1)?idx:7-idx;
      auto t0=steady_clock::now();
      for(int r=0;r<4;r++)run(j,r&1);
      q.wait_and_throw();
      if(rep>3)points[j].push_back(duration<double,std::micro>(steady_clock::now()-t0).count()/4);
    }
    printf("T429 m=%d",m);
    for(int j=0;j<8;j++){
      auto &p=points[j];std::sort(p.begin(),p.end());
      printf(" n%d=%.2f",widths[j],(p[6]+p[7])/2);
    }
    puts("");fflush(stdout);
  }
  for(auto p:all)sycl::free(p,q);
  printf("REVIEW429 samples=%zu reject=%u\n",total,reject);
  return failures;
}catch(std::exception &e){fprintf(stderr,"429 %s\n",e.what());return 8;}
