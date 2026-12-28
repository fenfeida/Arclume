// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// Private registration is keyed on the *original* inbox identity.
// Fallback launches never touch the colored payload or its counters.
struct State{ U* ring; U* epoch; int rank,kind; };
struct View{ U* tx{};U* rx{};U* epoch{};int kind{};};
static std::mutex lk;
static std::map<U*,State> map;
extern "C" void q4_linkmap179(U*key,U*ring,U*epoch,int rank,int kind,sycl::queue* q){
 std::lock_guard<std::mutex> hold(lk);
 if(ring){
    if(!key||!epoch||rank<0||rank>1||kind<0||kind>=3||!map.emplace(key,State{ring,epoch,rank,kind}).second)
      throw std::runtime_error("Q4_LINK179 duplicate/null key");
    std::fprintf(stderr,"Q4_LINK179 rank=%d channel=%d separate ring\n",rank,kind);
 }else{
    auto i=map.find(key);if(i==map.end())return;
    if(std::getenv("Q4_LINK_CHECK"))try{
      const auto st=i->second;
      std::array<U,1024> step{},guard{};
      q->memcpy(step.data(),st.epoch,4096).wait_and_throw();
      q->memcpy(guard.data(),st.ring+2*S,4096).wait_and_throw();
      int bad=0;
      for(int j=0;j<1024;j++)bad+=step[j]!=(j<S/64?step[0]:0u)||guard[j]!=~0u;
      std::fprintf(stderr,"Q4_LINK_CHECK rank=%d channel=%d rounds=%u bad=%d\n",st.rank,st.kind,step[0],bad);
    }catch(...){std::fprintf(stderr,"Q4_LINK_CHECK failed readback\n");}
    map.erase(i);
 }
}
inline View lookup(U* rx,U*tx,int moe){
 std::lock_guard<std::mutex> hold(lk);
 if(map.empty())return {};
 auto i=map.find(rx),j=map.find(tx);
 if(i==map.end()&&j==map.end())return {};
 if(i==map.end()||j==map.end()||i->second.kind!=j->second.kind||i->second.rank==j->second.rank||(i->second.kind==1)!=bool(moe))
   throw std::runtime_error("Q4_LINK179 asymmetric channel");
 return {j->second.ring,i->second.ring,i->second.epoch,i->second.kind};
}
}
sycl::event pair_reduce(sycl::queue &q,int rows,int n,const float*part,const PairWire*w,int parity,sycl::ext::oneapi::bfloat16*out){
 if(w&&w->bf16&&!w->i8&&!w->owner.on()&&!w->quad.on()&&w->inbox&&w->peer_inbox&&w->error&&rows==8&&n==2048){
   const auto v=v179::lookup(w->inbox,w->peer_inbox,0);
   if(v.rx)return v179::pair<64>(q,part,out,v.tx,v.rx,v.epoch,w->error,w->wait_cycles);
 }
 static auto orig=reinterpret_cast<decltype(&pair_reduce)>(dlsym(RTLD_NEXT,"_ZN9xenithium7kernels11pair_reduceERN4sycl3_V15queueEiiPKfPKNS0_8PairWireEiPNS2_3ext6oneapi8bfloat16E"));
 if(!orig)throw std::runtime_error("missing base pair wire");
 return orig(q,rows,n,part,w,parity,out);
}
}
