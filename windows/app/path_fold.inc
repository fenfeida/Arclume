// Single request, TP2. One work-item owns a fixed 16-byte column in
// either a QSA cache, the PLE ring or the staged drafter feature matrix.
// The map descends a verified tree. A later source row is strictly greater
// than every earlier destination. Repeated feature pad reads are staged.
namespace path270 {
using Line=sycl::uint4;
constexpr int Layers=10,Chunks=16;
static_assert(sizeof(Line)==16 && k::kQsaDim==256 && k::kQsaIdxDim==128);
static_assert(k::kQsaRing>=8 && k::kPleRing>=8 && k::kQsaPage==64);
struct Layer {
    Line *key,*value,*vscale,*ring,*compressed;
    const Line *candidate;
    const int32_t *pages;
    float *kscale;
};
struct Group {
    Layer caches[Layers];
    Line *ple,*features;
    int ple_cols,feat_cols;
};
struct Info {int start,n; int row[8];};
inline bool aligned(const void *x){return x && (uintptr_t(x)&15)==0;}
inline Layer bind(const k::QsaCache &c,int slot,int start) {
    if(!aligned(c.k)||!aligned(c.v)||!c.ks||!aligned(c.vs)||!aligned(c.kc)||!aligned(c.ring)||
       !aligned(c.tkc)||!c.pages||start+8>c.max_tokens||slot<0||(slot&&c.slot_pages<=0))
       throw std::logic_error("S842 invalid commit cache");
    return {reinterpret_cast<Line*>(c.k),reinterpret_cast<Line*>(c.v),reinterpret_cast<Line*>(c.vs),
            reinterpret_cast<Line*>(c.ring+size_t(slot)*k::kQsaRing*k::kQsaIdxDim),
            reinterpret_cast<Line*>(c.kc),reinterpret_cast<const Line*>(c.tkc),
            c.pages+size_t(slot)*c.slot_pages,c.ks};
}
inline void transfer(Group const& b,Info const& meta,int idx) {
    const int p0=meta.start;
    if(idx<Layers*Chunks){
        const auto& L=b.caches[idx/Chunks];
        const int c=idx%Chunks;
        auto slot_of=[&](int r){return size_t(L.pages[r/64])*64u+r%64;};
        #pragma unroll 1
        for(int j=1;j<meta.n;j++){
            const int from=meta.row[j];
            if(from==j)continue;
            const auto dst=slot_of(p0+j),src=slot_of(p0+from);
            L.key[dst*16+c]=L.key[src*16+c];
            if(c<8)L.value[dst*8+c]=L.value[src*8+c];
            if(!c){L.kscale[dst]=L.kscale[src];L.vscale[dst]=L.vscale[src];}
            L.ring[((p0+j)%k::kQsaRing)*16+c]=L.ring[((p0+from)%k::kQsaRing)*16+c];
            if((p0+j+1)%k::kQsaCompress==0) {
                const int block=(p0+j)/k::kQsaCompress;
                const size_t kr=size_t(L.pages[block/k::kQsaPageBlocks])*k::kQsaPageBlocks+block%k::kQsaPageBlocks;
                L.compressed[kr*16+c]=L.candidate[from*16+c];
            }
        }
    }else if(idx<Layers*Chunks+b.ple_cols){
        const int c=idx-Layers*Chunks;
        Line tmp[8];
        #pragma unroll
        for(int j=1;j<8;++j)if(j<meta.n&&meta.row[j]!=j)
            tmp[j]=b.ple[((p0+meta.row[j])%k::kPleRing)*b.ple_cols+c];
        #pragma unroll
        for(int j=1;j<8;++j)if(j<meta.n&&meta.row[j]!=j)
            b.ple[((p0+j)%k::kPleRing)*b.ple_cols+c]=tmp[j];
    }else{
        const int c=idx-Layers*Chunks-b.ple_cols;
        if(c>=b.feat_cols)return;
        Line tmp[8];
        #pragma unroll
        for(int j=1;j<8;++j)tmp[j]=b.features[meta.row[j]*b.feat_cols+c];
        #pragma unroll
        for(int j=1;j<8;++j)b.features[j*b.feat_cols+c]=tmp[j];
    }
}

inline sycl::event push(sycl::queue& q,const Group& buffers,Info info,const int* words) {
    int jobs=Layers*Chunks+buffers.ple_cols+buffers.feat_cols;
    if(words) {
        return q.parallel_for(sycl::range<1>(jobs),[=](sycl::id<1> i) {
            Info live;
            live.start=words[0];live.n=words[1];
            #pragma unroll
            for(int k=0;k<8;k++)live.row[k]=words[2+k];
            transfer(buffers,live,int(i[0]));
        });
    }
    return q.parallel_for(sycl::range<1>(jobs),[=](sycl::id<1> i) {
        transfer(buffers,info,int(i[0]));
    });
}
using Exec=sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
struct Cached {
    Group bindings{};
    const int* data=nullptr;
    std::vector<Exec> runs;
    void send(sycl::queue& q,const Group& buffers,const Info& info,int* words) {
        namespace sx=sycl::ext::oneapi::experimental;
        if(!q.is_in_order()||!words)throw std::logic_error("S842 path scheduling");
        words[0]=info.start;words[1]=info.n;
        for(int k=0;k<8;k++)words[k+2]=info.row[k];
        if(runs.empty()) {
            sx::command_graph<sx::graph_state::modifiable> g(q.get_context(),q.get_device());
            g.begin_recording(q);
            try{push(q,buffers,Info{},words);}catch(...){g.end_recording();throw;}
            g.end_recording();
            runs.push_back(g.finalize());bindings=buffers;data=words;
        }
        if(data!=words||std::memcmp(&bindings,&buffers,sizeof(Group))!=0)
            throw std::logic_error("S842 changed path binding");
        q.ext_oneapi_graph(runs.front());
    }
};
inline int mode(){
    static const int n=[](){
        const char* x=std::getenv("S842_PATH");
        if(!x||!*x)return 0;
        if(*x<'0'||*x>'2'||x[1])throw std::invalid_argument("S842_PATH expects 0..2");
        return int(*x-'0');
    }();
    return n;
}
inline thread_local const void* handoff=nullptr;
extern "C" bool handoff270(const void* p){return p&&handoff==p;}
struct Bound {
    explicit Bound(const void* p){
        if(handoff)throw std::logic_error("nested path handoff");
        handoff=p;
    }
    Bound(const Bound&)=delete;
    ~Bound(){handoff=nullptr;}
};
}
