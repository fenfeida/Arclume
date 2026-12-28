#pragma once
// A host-side descriptor lasts only for one call to submit_step. The device
// kernels capture explicit pointers into the same model-owned allocations
// as before. An accepted receipt is consumed exactly once, by the very next
// mixer of this card. There is no map shared across graphs, queues or models.
#include <optional>
#include <stdexcept>
#include "xenithium/kernels/residual/hc.hpp"
#include "xenithium/kernels/moe/moe.hpp"
namespace xenithium::kernels {
struct MoENorm842 {
    int mode=0, next=-1, count=0;
    sycl::queue* queue=nullptr;
    const HcShape* shape=nullptr;
    hc_bf16 *res=nullptr, *block=nullptr, *xn=nullptr;
    const hc_bf16 *weight=nullptr;
    const float* inj=nullptr;
    int ld=0;
    std::optional<sycl::event> ready;
    void bind(int m,int layer,sycl::queue& q,const HcShape& s,const HcState& st,
              const HcWeights& w,const HcScratch& sc,hc_bf16* out){
        if(ready || !out || st.lora_ld!=272 || !st.residual() || !st.down_out() ||
           !w.norm || !sc.xn || !q.is_in_order() || (m!=2 && m!=5) || layer<1)
            throw std::logic_error("S842 joined MoE descriptor");
        mode=m;next=layer;queue=&q;shape=&s;res=st.residual();block=out;xn=sc.xn;
        weight=w.norm;inj=st.down_out();ld=st.lora_ld;
    }
    void check(int layer,sycl::queue& q,const HcShape& s,const HcState& st,
               const HcWeights& w,const HcScratch& sc,const hc_bf16* result)const{
        if(!ready || layer!=next || &q!=queue || &s!=shape || st.residual()!=res ||
           st.down_out()!=inj || w.norm!=weight || sc.xn!=xn || result!=block ||
           st.lora_ld!=ld || !q.is_in_order() || (mode!=2 && mode!=5))
            throw std::logic_error("S842 joined MoE receipt identity mismatch");
    }
};
MoeEvents moe_then_norm842(sycl::queue&,const MoeShape&,int,const moe_bf16*,const MoeWeights&,
                           const MoeScratch&,const MoeWire*,int,moe_bf16*,int,int,const MoeCpuLink*,MoENorm842*);
HcEvents hc_after_norm842(sycl::queue&,const HcShape&,RowRange,HcState&,const hc_bf16*,const HcWeights&,
                          const HcScratch&,hc_bf16*,HcPath,int,int,const HcPairSum*,MoENorm842*,int);
}