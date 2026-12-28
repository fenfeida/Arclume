#pragma once
#include "bridge.hpp"
#include "gdn.hpp"
namespace sp2 {
// The caller supplies a reduction of the local [8, H] BF16 partials on
// each rank. Stages are separable so the test harness can profile them.
template<class Add>
inline void layer(sycl::queue& q,const Store& w,int i,Activations t,Work u,
                  Gdn gd,Bridge br,const Prefix& cache,int limit,const float* state,Add add){
    const std::string name=std::to_string(i)+".";
    mix_before(q,w,name+"a",u,t.h,t.ctx+i*H);
    qsa(q,w,name,u.attn,u.x,u.a,cache,limit);
    add(u.a);
    adapt(q,w,name,u.attn,u.a);
    if(i>=2){
        gdn(q,w,name,i,gd,u.x,t.bnd+(i==4?3*H:0),state,u.g);
        add(u.g);
    }
    mix_after(q,w,name+"a",u,t.h,u.a,i>=2?u.g:nullptr);
    if(i>=3)bridge(q,w,i-3,br,t.h,t.embed);
    mlp(q,w,name,u,t.h);add(u.d);
    mix_after(q,w,name+"m",u,t.h,u.d);
}
} // namespace sp2
