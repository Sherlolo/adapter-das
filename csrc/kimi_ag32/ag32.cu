// Private extension of installed AITER allgather_vec, Apache-2.0.
#include "ag32_minimal.cuh"
#include <pybind11/pybind11.h>
#include <cstddef>
#include <cstring>
namespace py = pybind11;
static_assert(offsetof(aiter::HandlePrefixLayout,sg_)==16);
static_assert(offsetof(aiter::HandlePrefixLayout,input_buffer)==336);
static_assert(offsetof(aiter::HandlePrefixLayout,self_sg_)==448);

// Access only the unconditionally declared prefix before any build-macro-dependent fields.
struct HandleView {
 int rank_,world_size_;aiter::ARTransport transport_;aiter::RankSignals sg_;
 aiter::Signal* self_sg_;aiter::RankData* rd;
};
static HandleView checked(uint64_t address,uint64_t registered,int rank){
 if(!address||rank<0||rank>=32)throw std::invalid_argument("invalid AG32 handle/rank");
 HandleView h{};
 // memcpy scalar/POD fields; access only the actual std::unordered_map subobject.
 auto* base=reinterpret_cast<const char*>(address);
 std::memcpy(&h.rank_,base,4);std::memcpy(&h.world_size_,base+4,4);
 std::memcpy(&h.transport_,base+12,4);std::memcpy(&h.sg_,base+16,sizeof(h.sg_));
 std::memcpy(&h.self_sg_,base+448,sizeof(h.self_sg_));
 if(h.rank_!=rank||h.world_size_!=32||int(h.transport_)!=1||!h.self_sg_||h.sg_.signals[rank]!=h.self_sg_)
  throw std::invalid_argument("AG32 requires matching 32-rank Fabric handle");
 using Map=std::unordered_map<void*,aiter::RankData*>;
 auto* inputs=reinterpret_cast<Map*>(address+336);
 auto found=inputs->find(reinterpret_cast<void*>(registered));
 if(found==inputs->end())throw std::invalid_argument("AG32 staging not registered");
 h.rd=found->second;return h;
}
static py::dict inspect_handle(uint64_t address, uint64_t registered, int rank) {
    auto h=checked(address,registered,rank);py::dict result;
    int device=-1;HIP_CHECK_ERROR(hipGetDevice(&device));
    hipPointerAttribute_t attrs{};HIP_CHECK_ERROR(hipPointerGetAttributes(&attrs,reinterpret_cast<void*>(registered)));
    if(attrs.device!=device)throw std::invalid_argument("AG32 staging belongs to another GPU");
    aiter::RankData table{};
    HIP_CHECK_ERROR(hipMemcpy(&table,h.rd,sizeof(table),hipMemcpyDeviceToHost));
    if(reinterpret_cast<uint64_t>(table.ptrs[rank])!=registered)throw std::invalid_argument("AG32 registered RankData ABI mismatch");
    for(int peer=0;peer<32;peer++)if(!table.ptrs[peer]||!h.sg_.signals[peer])throw std::invalid_argument("AG32 missing peer pointers");
    result["device"]=device;result["rank_data_self_verified"]=true;
    result["rank"]=h.rank_;result["world"]=h.world_size_;result["transport"]=int(h.transport_);
    result["rank_data"]=reinterpret_cast<uint64_t>(h.rd);
    result["signal"]=reinterpret_cast<uint64_t>(h.self_sg_);
    result["signals_offset"]=offsetof(aiter::HandlePrefixLayout,sg_);
    result["input_map_offset"]=offsetof(aiter::HandlePrefixLayout,input_buffer);
    result["signal_offset"]=offsetof(aiter::HandlePrefixLayout,self_sg_);
    return result;
}
static void all_gather32(uint64_t address,uint64_t input,uint64_t output,int64_t elements,
                         uint64_t registered,int64_t registered_bytes,uint64_t stream_address,int rank,int blocks) {
    if(!input || !output || !registered || elements<=0 || elements%8 || elements>256*7168 || elements*2>registered_bytes ||
       input%16 || output%16 || registered%16 || blocks<1 || blocks>80)
        throw std::invalid_argument("AG32 BF16/16-byte-aligned size/capacity contract");
    if((output<input+elements*2 && input<output+elements*64) ||
       (output<registered+registered_bytes && registered<output+elements*64))
        throw std::invalid_argument("AG32 input/staging/output must not alias");
    auto h=checked(address,registered,rank);
    hipStream_t stream=reinterpret_cast<hipStream_t>(stream_address);
    HIP_CHECK_ERROR(hipMemcpyAsync(reinterpret_cast<void*>(registered),reinterpret_cast<void*>(input),elements*2,hipMemcpyDeviceToDevice,stream));
    // Match the pinned AITER ordinary normal_communication launch policy.
    // No new SDK scope flags or peer synchronization protocol are introduced.
    auto* rd=h.rd;
    int packed=elements/8;dim3 block(512),grid(std::min(blocks,(packed+15)/16));
    aiter::launch_kernel(aiter::launch_policy::normal_communication,
       aiter::allgather_vec<uint16_t,32>,grid,block,stream,rd,h.sg_,h.self_sg_,
       reinterpret_cast<uint16_t*>(output),rank,packed);
    HIP_CHECK_ERROR(hipGetLastError());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("inspect_handle",&inspect_handle);m.def("all_gather32",&all_gather32);}
