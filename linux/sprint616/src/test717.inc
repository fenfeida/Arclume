// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
using namespace xenithium::kernels::dg2pf;
template<class T>struct Mem{
 sycl::queue&q;
 size_t n;
 T*p;
 Mem(sycl::queue &s,size_t count):q(s),n(count),p(sycl::aligned_alloc_device<T>(256,n,q)){ if(!p)throw std::bad_alloc(); }
 ~Mem(){sycl::free(p,q);}
 void reset(){q.memset(p,0xa6,n*sizeof(T));}
 std::vector<T> get(){std::vector<T> b(n);q.memcpy(b.data(),p,n*sizeof(T)).wait_and_throw();return b;}
};
template<int K>void suite(sycl::queue&q){
 std::mt19937 rng(978624+K);
 for(int rows: {1,5,16,37,63,64,65,127,128,129,256,384,511,512,768,1024,1280,1729,2048,2179,2560}){
  const int lda=K+(rows%3==1?64:0);
  const int tile=rows>=512?128:64;
  const int pad=(rows+tile-1)/tile*tile;
  constexpr int edge=256;
  Mem<bf16> x(q,size_t(rows)*lda);
  std::vector<bf16> val(x.n);
  for(int i=0;i<rows;i++){
    float step=std::ldexp(1.f,(int(rng()%35)-17));
    for(int j=0;j<lda;j++){
      float v=(int(rng()%507)-253)*step;
      if(i%23==3)v=0.f;
      if(i%23==4)v=((j&1)?1.f:-1.f)*step*((j%127)+.5f);
      if(i%23==5)v=(i*13%17==j)?-step:0.f;
      if(i%23==6)v=(j==K-1)?-0.f:0.f;
      if(i%23==7)v=(j==0)?127.f:float((j%255)-127)*.5f;
      if(j>=K)v=1.e18f;
      val[size_t(i)*lda+j]=bf16(v);
    }
  }
  q.memcpy(x.p,val.data(),x.n*sizeof(bf16)).wait_and_throw();
  Mem<int8_t> orig(q,size_t(rows)*K+edge*2),tmp(q,orig.n),oref(q,size_t(pad)*K+edge*2),out(q,oref.n);
  Mem<float> osc(q,rows+2*edge),tsc(q,osc.n),ps(q,pad+2*edge),ys(q,ps.n);
  auto ref=[&](){
   launch_a8_quant_row(q,x.p,lda,rows,K,orig.p+edge,osc.p+edge);
   if(rows!=pad)apack714<K,true>(q,rows,pad,orig.p+edge,osc.p+edge,oref.p+edge,ps.p+edge);
   else apack714<K,false>(q,rows,pad,orig.p+edge,osc.p+edge,oref.p+edge,ps.p+edge);
  };
  auto go=[&]<bool Block>(){
   quant717<K,Block>(q,rows,pad,x.p,lda,tmp.p+edge,tsc.p+edge,out.p+edge,ys.p+edge);
  };
  orig.reset();osc.reset();oref.reset();ps.reset();
  ref();q.wait_and_throw();
  const auto a=orig.get(),b=oref.get();
  const auto s=osc.get(),t=ps.get();
  auto test=[&](int v){
    tmp.reset();tsc.reset();out.reset();ys.reset();
    if(v==1)go.template operator()<true>();
    else go.template operator()<false>();
    q.wait_and_throw();
    auto cc=tmp.get(),dc=out.get();
    auto sc=tsc.get(),tc=ys.get();
    int bad=std::memcmp(cc.data(),a.data(),a.size())!=0;
    bad|=(std::memcmp(dc.data(),b.data(),b.size())!=0)*2;
    bad|=(std::memcmp(sc.data(),s.data(),4*s.size())!=0)*4;
    bad|=(std::memcmp(tc.data(),t.data(),4*t.size())!=0)*8;
    if(bad){printf("DIFF bits=%d mode=%d m=%d k=%d\n",bad,v,rows,K);fflush(stdout);throw std::runtime_error("mismatch");}
  };
  test(1);test(2);
  using clk=std::chrono::steady_clock;
  std::vector<double> tt[3];
  for(int run=0;run<21;run++)for(int pos=0;pos<3;pos++){
    const int mode=(pos+run)%3;
    constexpr int iter=28;
    auto start=clk::now();
    for(int n=0;n<iter;n++){
      if(mode==0)ref();else if(mode==1)go.template operator()<true>();else go.template operator()<false>();
    }
    q.wait_and_throw();
    if(run>=4)tt[mode].push_back(std::chrono::duration<double,std::micro>(clk::now()-start).count()/iter);
  }
  test(2);test(1);
  for(auto &v:tt)std::sort(v.begin(),v.end());
  printf("TIMING %d %d rows=%d lda=%d bytes=%zu diff=0 base=%.3f block=%.3f step=%.3f us\n",rows,K,pad,lda,
   size_t(4)*(a.size()+b.size()+4*(s.size()+t.size())),tt[0][8],tt[1][8],tt[2][8]);
  fflush(stdout);
 }
}
int main(){
 sycl::queue q(sycl::gpu_selector_v,sycl::property_list{sycl::property::queue::in_order(),sycl::ext::intel::property::queue::no_immediate_command_list()});
 suite<512>(q);suite<2048>(q);puts("DONE717");
}
