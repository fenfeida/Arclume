// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
using namespace xenithium::kernels;
using namespace xenithium::kernels::dg2pf;
using namespace std::chrono;
class Validate342;
int main()try{
  sycl::queue q(sycl::gpu_selector_v,sycl::property::queue::in_order{});
  if(q.get_device().get_info<sycl::info::device::name>().find("A770")==std::string::npos)return 4;
  constexpr int MR=2560,MC=6144,N=MR*MC,dim=MR*(MC+64)+128;
  std::vector<void*> owned;
  auto dev=[&](size_t n){auto p=sycl::malloc_device(n,q);if(!p)throw std::bad_alloc();owned.push_back(p);return p;};
  auto upload=[&](auto&h){size_t n=h.size()*sizeof(h[0]);auto p=dev(n);q.memcpy(p,h.data(),n).wait_and_throw();return (decltype(h.data()))p;};
  unsigned seed=1915123;
  auto rd=[&](){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;};
  std::vector<int32_t> x(N);
  std::vector<float> row(MR),col(MC);
  for(auto&v:x)v=int(rd()%250000001)-125000000;
  for(int i=0;i<N;i+=4091)x[i]=0;
  for(auto*buf:{&row,&col})for(auto&v:*buf)v=float(rd()%1000001)*1.516641e-8f;
  row[0]=0.f;col[32]=0.0f;
  auto *dz=upload(x);auto *dr=upload(row),*dc=upload(col);
  auto *out=(uint32_t*)dev(dim*4),*ref=(uint32_t*)dev(dim*4);
  auto *err=(uint32_t*)dev(4);
  constexpr int NV=8;
  size_t words=0;
  int total=0;
  auto shape=[&]<bool B>(int m,int n,int pad,bool timed){
    int ld=n+pad;
    constexpr int per=B?2:1;
    const int nc=m*ld/per+128;
    if(m>MR||n>MC||nc>dim||n%128)throw std::runtime_error("bounds");
    auto go=[&](int id,uint32_t*buf){
      PfOut dst;
      dst.ld=ld;
      if constexpr(B)dst.b16=(bf16*)(buf+64);else dst.f32=(float*)(buf+64);
      switch(id){
        case 0:unscale<B>(q,m,n,dz,dr,dc,dst);break;
        case 1:us342<B,32,1>(q,m,n,dz,dr,dc,dst);break;
        case 2:us342<B,64,1>(q,m,n,dz,dr,dc,dst);break;
        case 3:us342<B,128,1>(q,m,n,dz,dr,dc,dst);break;
        case 4:us342<B,64,2>(q,m,n,dz,dr,dc,dst);break;
        case 5:us342<B,64,4>(q,m,n,dz,dr,dc,dst);break;
        case 6:us342<B,64,1,1>(q,m,n,dz,dr,dc,dst);break;
        case 7:us342<B,64,1,3>(q,m,n,dz,dr,dc,dst);break;
      }
    };
    constexpr uint32_t guard=0xeade5321u;
    q.fill(ref,guard,nc);go(0,ref);
    for(int i=1;i<NV;i++){
      q.fill(out,guard,nc);go(i,out);
      q.fill(err,0u,1);
      q.parallel_for(sycl::range<1>(nc),[=](sycl::id<1> idx){
        const int t=idx[0],p=t-64;
        bool pad=t<64||t>=nc-64||(p*per)%ld>=n;
        unsigned a=ref[t],b=out[t];
        bool nf=B ? ((a&0x7f80u)==0x7f80u||(a&0x7f800000u)==0x7f800000u) : (a&0x7f800000u)==0x7f800000u;
        if(a!=b || (pad?a!=guard:(nf||a==guard))){
          sycl::atomic_ref<uint32_t,sycl::memory_order::relaxed,sycl::memory_scope::device,sycl::access::address_space::global_space> bad(*err);bad.fetch_add(1);
        }
      });
      uint32_t bad=0;q.memcpy(&bad,err,4).wait_and_throw();
      if(bad){printf("S342 fail b=%d m=%d n=%d p=%d id=%d bad=%u\n",int(B),m,n,pad,i,bad);throw std::runtime_error("diff");}
      words+=nc;total++;
    }
    if(!timed)return;
    std::vector<double> ts[NV];
    for(int trial=0;trial<19;trial++){
      for(int t=0;t<NV;t++){
        int k=((trial&1?NV-1-t:t)+trial/2)%NV;
        auto start=steady_clock::now();
        for(int j=0;j<5;j++)go(k,out);
        q.wait_and_throw();
        if(trial>=4)ts[k].push_back(duration<double,std::micro>(steady_clock::now()-start).count()/5);
      }
    }
    printf("S342 b=%d m=%d n=%d p=%d",int(B),m,n,pad);
    for(int i=0;i<NV;i++){
      auto&t=ts[i];std::sort(t.begin(),t.end());printf(" v%d=%.2f",i,t[t.size()/2]);
    }
    puts("");fflush(stdout);
  };
  auto suite=[&]<bool B>(){
    shape.template operator()<B>(17,128,16,false);
    shape.template operator()<B>(219,1536,32,false);
    shape.template operator()<B>(1281,2048,48,false);
    shape.template operator()<B>(2560,6144,0,true);
    shape.template operator()<B>(2560,2048,0,true);
    shape.template operator()<B>(1963,4608,0,true);
    shape.template operator()<B>(512,2048,0,true);
    shape.template operator()<B>(2560,512,0,true);
  };
  suite.template operator()<false>();suite.template operator()<true>();
  for(auto*p:owned)sycl::free(p,q);
  printf("SCALE_OK cases=%d words=%zu bad=0\n",total,words);
  return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 2;}
