// Modified for Arclume S842, dual Arc A770, 2026. See NOTICE.
// S699: weighted BF16 gate output directly from oneDNN, in the existing gate buffer.
// Unavailable or slow reference primitives fall back to S411.
struct Gate699{
  Md src,wei,out,col,temporary631; size_t bytes631=0;
  dnnl::matmul mm;
  bool ready=false;
  Gate699(const dnnl::engine &e,int m){
    constexpr int k=256,n=8192;
    using dims=dnnl::memory::dims;
    src=Md({m,k},dt::bf16,dims{k,1});wei=Md({k,n},dt::bf16,Tag::ba);
    out=Md({m,n},dt::bf16,dims{n,1});col=Md({n},dt::f32,Tag::a);
    dnnl::primitive_attr attr;attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    attr.set_deterministic(true);attr.set_scales_mask(DNNL_ARG_WEIGHTS,2);
    try{
      auto pd=dnnl::matmul::primitive_desc(e,src,wei,out,attr,true);
      if(!pd||std::string(pd.impl_info_str()).find("ref")!=std::string::npos)return;
      temporary631=pd.scratchpad_desc();
      bytes631=temporary631.get_size();
      if(bytes631>kWork631)return;
      mm=dnnl::matmul(pd);ready=true;
    }catch(const dnnl::error&ex){if(ex.status!=dnnl_unimplemented)throw;}
  }
};
