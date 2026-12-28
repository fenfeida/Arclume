#pragma once
#include "linear.hpp"
#include <memory>
#include <vector>
#include <array>
#include <map>
#include <string>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <type_traits>
namespace sp2 {
struct Header { char magic[8];uint32_t version,rank,entries,flags;uint64_t bytes,start; };
struct Entry { char key[64];uint32_t kind,rows,cols,flags;uint64_t offset,bytes; };
static_assert(sizeof(Header)==40 && sizeof(Entry)==96);
class Store {
    std::map<std::string,Entry> table_;
    sycl::queue q_;
    uint8_t* buf_=nullptr;
public:
    Store(const Store&)=delete;
    Store&operator=(const Store&)=delete;
    explicit Store(sycl::queue q):q_(q){}
    ~Store(){if(buf_){try{q_.wait();sycl::free(buf_,q_);}catch(...){}}}
    size_t bytes=0;
    void load(int rank) {
        if(buf_||rank<0||rank>1)throw std::invalid_argument("SP2 rank/duplicate load");
        std::string file="models/sp2-dg2/rank"+std::to_string(rank)+".bin";
        std::unique_ptr<FILE,decltype(&fclose)> f(std::fopen(file.c_str(),"rb"),fclose);
        if(!f)throw std::runtime_error("SP2 load "+file);
        auto read=[&](void* p,size_t n) {
            if(std::fread(p,1,n,f.get())!=n)throw std::runtime_error("SP2 truncated file");
        };
        Header h;read(&h,sizeof(h));
        if(std::memcmp(h.magic,"S842SP02",8)||h.version!=2||h.rank!=unsigned(rank)||h.start!=65536||
           h.entries!=(rank?207u:215u)||h.bytes!=(rank?363937792ull:405970944ull)||h.flags)
            throw std::runtime_error("SP2 header mismatch");
        uint64_t end=h.start;
        for(unsigned i=0;i<h.entries;++i){
            Entry t;read(&t,sizeof(t));
            if(!t.key[0]||!std::memchr(t.key,0,sizeof(t.key))||t.flags||!t.kind||t.kind>4||
                !t.rows||!t.cols||t.rows>65536||t.cols>65536||t.offset%256||t.offset<end||
                t.offset>=h.bytes||t.bytes>h.bytes-t.offset||
                t.bytes!=static_cast<uint64_t>(t.rows)*t.cols*(t.kind<3?t.kind:4)||
                !table_.emplace(t.key,t).second)throw std::runtime_error("SP2 tensor bounds");
            end=t.offset+t.bytes;
        }
        if(end!=h.bytes||_fseeki64(f.get(),0,SEEK_END)||_ftelli64(f.get())!=h.bytes||_fseeki64(f.get(),0,SEEK_SET))
            throw std::runtime_error("SP2 invalid file length");
        bytes=static_cast<size_t>(h.bytes);
        buf_=static_cast<uint8_t*>(sycl::aligned_alloc_device(4096,bytes,q_));
        if(!buf_)throw std::bad_alloc();
        std::vector<uint8_t> stage(16ull<<20);
        for(size_t p=0;p<bytes;p+=stage.size()){
            const auto n=std::min(stage.size(),bytes-p);
            read(stage.data(),n);q_.memcpy(buf_+p,stage.data(),n).wait_and_throw();
        }
    }
    const Entry& at(const std::string& name)const{
        auto it=table_.find(name);
        if(!buf_||it==table_.end())throw std::runtime_error("SP2 missing "+name);
        return it->second;
    }
    const float* coeff(const std::string& name,size_t n)const{
        auto& t=at(name);
        if(t.kind!=3 || t.bytes!=4*n)throw std::runtime_error("SP2 coefficient shape "+name);
        return reinterpret_cast<const float*>(buf_+t.offset);
    }
    const bf* bf16(const std::string& name,size_t n)const{
        auto& t=at(name);
        if(t.kind!=2 || t.bytes!=2*n)throw std::runtime_error("SP2 BF16 shape "+name);
        return reinterpret_cast<const bf*>(buf_+t.offset);
    }
    Matrix mat(const std::string& name,int n,int k)const{
        auto& t=at(name);
        if(t.kind!=1||t.rows!=unsigned(n)||t.cols!=unsigned(k))throw std::runtime_error("SP2 projection shape "+name);
        return {reinterpret_cast<const int8_t*>(buf_+t.offset),coeff(name+".scale",n),n,k};
    }
    const auto& entries()const{return table_;}
};
} // namespace sp2