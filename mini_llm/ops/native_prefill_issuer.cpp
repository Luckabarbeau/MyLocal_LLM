// Bounded prefill issuer and optional prepared kernel submission. No CUDA headers or callbacks.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
uint64_t ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}
void message(char* out, size_t n, const std::string& text) {
    if (n) { auto len=std::min(n-1,text.size()); std::memcpy(out,text.data(),len); out[len]=0; }
}
// CUDA runtime streams/events interoperate with CUstream/CUevent. Only the
// current primary context is supported; the caller and all workers use device 0.
struct Driver {
    void* library=nullptr;
    int (*init)(unsigned);
    int (*device_get)(int*,int);
    int (*retain)(void**,int);
    int (*release)(int);
    int (*current)(void**);
    int (*set_current)(void*);
    int (*query)(void*);
    int (*record)(void*,void*);
    int (*wait)(void*,void*,unsigned);
    int (*copy)(uint64_t,const void*,size_t,void*);
    int (*launch)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**);
    int (*error_name)(int,const char**);
    int (*error_string)(int,const char**);
    template<class T> T symbol(const char* name) {
        auto p=dlsym(library,name);
        if (!p) throw std::runtime_error(std::string("missing CUDA driver symbol: ")+name);
        return reinterpret_cast<T>(p);
    }
    Driver() {
        library=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
        if (!library) throw std::runtime_error("cannot load libcuda.so.1");
#define LOAD(field, name) field=symbol<decltype(field)>(name)
        LOAD(init,"cuInit"); LOAD(device_get,"cuDeviceGet");
        LOAD(retain,"cuDevicePrimaryCtxRetain"); LOAD(release,"cuDevicePrimaryCtxRelease_v2");
        LOAD(current,"cuCtxGetCurrent"); LOAD(set_current,"cuCtxSetCurrent");
        LOAD(query,"cuEventQuery"); LOAD(record,"cuEventRecord");
        LOAD(wait,"cuStreamWaitEvent"); LOAD(copy,"cuMemcpyHtoDAsync_v2");
        LOAD(launch,"cuLaunchKernel");
        LOAD(error_name,"cuGetErrorName"); LOAD(error_string,"cuGetErrorString");
#undef LOAD
        check(init(0),"cuInit");
    }
    void check(int code,const char* operation) {
        if (!code) return;
        const char *name=nullptr,*detail=nullptr;
        error_name(code,&name); error_string(code,&detail);
        throw std::runtime_error(std::string(operation)+": CUDA "+std::to_string(code)+
            " "+(name?name:"")+" "+(detail?detail:""));
    }
    bool done(uint64_t event) {
        int code=query(reinterpret_cast<void*>(event));
        if (code==600) return false; // CUDA_ERROR_NOT_READY, not an error.
        check(code,"cuEventQuery"); return true;
    }
    void record_event(uint64_t event,uint64_t stream) {
        check(record(reinterpret_cast<void*>(event),reinterpret_cast<void*>(stream)),"cuEventRecord");
    }
    void wait_event(uint64_t stream,uint64_t event) {
        check(wait(reinterpret_cast<void*>(stream),reinterpret_cast<void*>(event),0),"cuStreamWaitEvent");
    }
};
Driver& driver() { static Driver d; return d; }

// ABI v2: matching ctypes declarations live in native_prefill_issuer.py.
struct Blob { uint64_t host[3], sizes[3], direct; uint32_t layer,expert; };
struct Layer { uint64_t counts,event; uint32_t experts,reserved; };
struct Config {
    uint64_t entries,layers,nentries,nlayers,host,device,stride,stream,copied,used,dma,queue;
    uint32_t capacity,host_depth,workers,queue_depth,routed,selective,wave_fences,reserved;
};
struct Execution {
    uint64_t gu,down,ptrs,gu_row,d_row,scratch,xa,src,H,Dm,grouped_weights,output,sequences,stream,routes;
    uint32_t experts,persistent,gu_columns,down_columns,gu_smem,down_smem,layer,reserved;
};
struct Result { uint64_t batches=0,issued=0,consumed=0; };
static_assert(sizeof(Execution)==152 && sizeof(Result)==24,"execution ABI layout");
struct Stats {
    uint64_t weight_bytes_streamed=0,experts_streamed=0,direct_dma_bytes=0,direct_dma_copies=0;
    uint64_t bounce_dma_bytes=0,bounce_dma_copies=0,host_copy_bytes=0,host_copies=0;
    uint64_t skipped_bytes=0,skipped_copies=0,native_host_copy_ns=0,native_issue_ns=0;
    uint64_t native_wait_issued_ns=0,native_route_wait_ns=0,native_copied_records=0,native_used_records=0;
    uint64_t native_used_slots=0,native_wave_records=0,native_used_waits=0,native_used_waits_deduplicated=0;
    uint64_t native_wave_fence_reuses=0;
    uint64_t issued=0,consumed=0,next_job=0,live_threads=0;
};
static_assert(sizeof(Blob)==64 && sizeof(Layer)==24 && sizeof(Config)==128,"ABI layout");

struct Plan {
    Driver& cuda;
    Config cfg;
    std::vector<Blob> blobs;
    std::vector<Layer> layers;
    std::vector<uint64_t> copied,used,dma,queue,ready;
    std::vector<uint8_t> submitted,counts_ready;
    // A pool event can be re-recorded only after all references have captured
    // that generation in cuStreamWaitEvent. Pending references are host-side,
    // not GPU completion counts; previously enqueued waits keep their snapshot.
    std::vector<uint64_t> release_fence,release_generation,release_sequence;
    std::vector<uint64_t> fence_generation,fence_pending;
    uint64_t next_fence=0;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable cv;
    bool stop=false;
    std::string error;
    Stats stats;
    uint64_t copies=0;
    void* context=nullptr;
    int device=0;

    static std::vector<uint64_t> handles(uint64_t ptr,size_t count) {
        if (!ptr && count) throw std::invalid_argument("null event array");
        auto p=reinterpret_cast<const uint64_t*>(ptr);
        std::vector<uint64_t> result;
        if (count) result.assign(p,p+count);
        for (auto event:result) if (!event) throw std::invalid_argument("null CUDA event");
        return result;
    }
    explicit Plan(const Config& c):cuda(driver()),cfg(c) {
        if (cfg.capacity<2 || !cfg.host_depth || !cfg.workers || !cfg.stride ||
            !cfg.host || !cfg.device || !cfg.nlayers || !cfg.layers ||
            (cfg.nentries && !cfg.entries) || (cfg.selective && !cfg.routed) ||
            (cfg.routed && !cfg.queue_depth)) throw std::invalid_argument("invalid issuer configuration");
        auto b=reinterpret_cast<const Blob*>(cfg.entries);
        if (cfg.nentries) blobs.assign(b,b+cfg.nentries);
        auto l=reinterpret_cast<const Layer*>(cfg.layers);
        layers.assign(l,l+cfg.nlayers);
        for (const auto& layer:layers) {
            if (!layer.experts || (cfg.routed &&
                (layer.experts>512 || !layer.counts || !layer.event)))
                throw std::invalid_argument("invalid route-count descriptor");
        }
        for (const auto& blob:blobs) {
            if (blob.layer>=layers.size() || blob.expert>=layers[blob.layer].experts)
                throw std::invalid_argument("invalid blob layer/expert");
            uint64_t total=0;
            for (int j=0;j<3;++j) {
                if (!blob.host[j] || !blob.sizes[j] || blob.sizes[j]>cfg.stride-total)
                    throw std::invalid_argument("invalid blob pointer/size");
                if (blob.direct && blob.host[j]!=blob.direct+total)
                    throw std::invalid_argument("invalid direct blob layout");
                total+=blob.sizes[j];
            }
        }
        copied=handles(cfg.copied,cfg.capacity); used=handles(cfg.used,cfg.capacity);
        dma=handles(cfg.dma,cfg.host_depth); queue=handles(cfg.queue,cfg.routed?cfg.queue_depth:0);
        if (cfg.wave_fences) {
            release_fence.resize(cfg.capacity); release_generation.resize(cfg.capacity);
            release_sequence.assign(cfg.capacity,0);
            fence_generation.assign(cfg.capacity,0); fence_pending.assign(cfg.capacity,0);
        }
        ready.assign(cfg.host_depth,std::numeric_limits<uint64_t>::max());
        submitted.assign(layers.size(),0); counts_ready.assign(layers.size(),0);
        cuda.check(cuda.device_get(&device,0),"cuDeviceGet(0)");
        void* caller=nullptr;
        cuda.check(cuda.current(&caller),"cuCtxGetCurrent");
        cuda.check(cuda.retain(&context,device),"cuDevicePrimaryCtxRetain");
        if (caller!=context) {
            cuda.release(device); context=nullptr;
            throw std::invalid_argument("native issuer requires caller on CUDA device 0 primary context");
        }
    }
    ~Plan() { stop_join(); if (context) cuda.release(device); }
    void fail(const std::string& text) {
        std::lock_guard<std::mutex> lock(mutex);
        if (error.empty()) error=text;
        stop=true; cv.notify_all();
    }
    void pause(std::unique_lock<std::mutex>& lock) { cv.wait_for(lock,std::chrono::microseconds(100)); }
    // Caller holds mutex. A submitted flag is set only after the parent's
    // compute-stream D2H and event record. Event completion precedes host reads.
    int route(uint64_t idx) {
        if (!cfg.routed) return -1;
        const auto& b=blobs[idx]; auto li=b.layer;
        if (!submitted[li]) return -1;
        if (!counts_ready[li]) {
            if (!cuda.done(layers[li].event)) return -1;
            counts_ready[li]=1;
        }
        return reinterpret_cast<const int32_t*>(layers[li].counts)[b.expert]>0?1:0;
    }
    template<class F> void worker(const char* name,F body) noexcept {
        { std::lock_guard<std::mutex> lock(mutex); ++stats.live_threads; }
        try { cuda.check(cuda.set_current(context),"cuCtxSetCurrent(device 0)"); body(); }
        catch (const std::exception& e) { fail(std::string(name)+": "+e.what()); }
        catch (...) { fail(std::string(name)+": unknown exception"); }
        { std::lock_guard<std::mutex> lock(mutex); --stats.live_threads; cv.notify_all(); }
    }
    void start() {
        bool bounce=std::any_of(blobs.begin(),blobs.end(),[](const Blob& b){return !b.direct;});
        if (bounce) for (uint32_t i=0;i<cfg.workers;++i)
            threads.emplace_back([this]{worker("stager",[this]{stage();});});
        threads.emplace_back([this]{worker("issuer",[this]{issue();});});
    }
    void stage() {
        for (;;) {
            uint64_t idx,hs;
            bool skip;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (stop || stats.next_job>=blobs.size()) return;
                idx=stats.next_job++;
                if (blobs[idx].direct) continue;
                hs=idx%cfg.host_depth;
                while (!stop && idx>=stats.issued+cfg.host_depth) pause(lock);
                auto begin=Clock::now();
                if (cfg.selective) while (!stop && route(idx)<0) pause(lock);
                stats.native_route_wait_ns+=ns(begin);
                // A reused host slot's last DMA must have landed. Queries keep
                // stop responsive, including partial/future-layer retirement.
                if (idx>=cfg.host_depth) while (!stop && !cuda.done(dma[hs])) pause(lock);
                if (stop) return;
                skip=route(idx)==0;
            }
            if (!skip) {
                auto begin=Clock::now();
                const auto& b=blobs[idx]; uint64_t offset=0;
                for (int j=0;j<3;++j) {
                    std::memcpy(reinterpret_cast<void*>(cfg.host+hs*cfg.stride+offset),
                        reinterpret_cast<const void*>(b.host[j]),b.sizes[j]);
                    offset+=b.sizes[j];
                }
                std::lock_guard<std::mutex> lock(mutex);
                stats.host_copy_bytes+=offset; stats.host_copies+=3; stats.native_host_copy_ns+=ns(begin);
            }
            { std::lock_guard<std::mutex> lock(mutex); ready[hs]=idx; cv.notify_all(); }
        }
    }
    void issue() {
        uint64_t last_fence=std::numeric_limits<uint64_t>::max(),last_generation=0;
        for (uint64_t idx=0;idx<blobs.size();++idx) {
            const auto& b=blobs[idx]; auto sl=idx%cfg.capacity,hs=idx%cfg.host_depth;
            bool skip;
            {
                std::unique_lock<std::mutex> lock(mutex);
                while (!stop && (idx>=stats.consumed+cfg.capacity || (!b.direct && ready[hs]!=idx))) pause(lock);
                if (cfg.routed) while (!stop && route(idx)!=0 && copies>=cfg.queue_depth &&
                    !cuda.done(queue[copies%cfg.queue_depth])) pause(lock);
                if (stop) return;
                skip=route(idx)==0;
            }
            auto begin=Clock::now();
            if (idx>=cfg.capacity) {
                if (cfg.wave_fences) {
                    std::lock_guard<std::mutex> lock(mutex);
                    const auto fence=release_fence[sl],generation=release_generation[sl];
                    if (release_sequence[sl]!=idx-cfg.capacity+1 || !generation ||
                        generation!=fence_generation[fence] || !fence_pending[fence])
                        throw std::runtime_error("invalid wave release generation");
                    if (last_fence==fence && last_generation==generation) {
                        ++stats.native_used_waits_deduplicated;
                    } else {
                        // Keep the lock until the driver captures this record;
                        // consume cannot recycle the pool event in the meantime.
                        cuda.wait_event(cfg.stream,used[fence]);
                        ++stats.native_used_waits;
                        last_fence=fence; last_generation=generation;
                    }
                    --fence_pending[fence];
                } else {
                    cuda.wait_event(cfg.stream,used[sl]);
                }
            }
            auto size=b.sizes[0]+b.sizes[1]+b.sizes[2];
            if (!skip) {
                cuda.check(cuda.copy(cfg.device+sl*cfg.stride,
                    reinterpret_cast<const void*>(b.direct?b.direct:cfg.host+hs*cfg.stride),
                    size,reinterpret_cast<void*>(cfg.stream)),"cuMemcpyHtoDAsync");
                if (!b.direct) cuda.record_event(dma[hs],cfg.stream);
                if (cfg.routed) cuda.record_event(queue[copies%cfg.queue_depth],cfg.stream);
                ++copies;
            }
            // Publish every generation, even skipped entries. The consumer may
            // wait on the last entry of a wave and all slots still need reuse fences.
            cuda.record_event(copied[sl],cfg.stream);
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (skip) { stats.skipped_bytes+=size; ++stats.skipped_copies; }
                else {
                    stats.weight_bytes_streamed+=size; ++stats.experts_streamed;
                    if (b.direct) { stats.direct_dma_bytes+=size; ++stats.direct_dma_copies; }
                    else { stats.bounce_dma_bytes+=size; ++stats.bounce_dma_copies; }
                }
                if (!cfg.wave_fences && idx>=cfg.capacity) ++stats.native_used_waits;
                stats.native_issue_ns+=ns(begin); ++stats.native_copied_records;
                stats.issued=idx+1; cv.notify_all();
            }
        }
    }
    void publish(uint64_t layer) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!cfg.routed || layer>=layers.size() || submitted[layer])
            throw std::invalid_argument("invalid/duplicate route publication");
        submitted[layer]=1; cv.notify_all();
    }
    void check_locked() {
        if (!error.empty()) throw std::runtime_error(error);
        if (stop) throw std::runtime_error("native issuer stopped before request completed");
    }
    uint64_t wait_issued(uint64_t end,uint64_t stream) {
        auto begin=Clock::now();
        std::unique_lock<std::mutex> lock(mutex);
        if (!end || end>blobs.size() || end<=stats.consumed || end>stats.consumed+cfg.capacity)
            throw std::invalid_argument("invalid issued generation request");
        while (!stop && stats.issued<end) cv.wait(lock);
        check_locked();
        cuda.wait_event(stream,copied[(end-1)%cfg.capacity]);
        stats.native_wait_issued_ns+=ns(begin);
        return stats.issued;
    }
    void consume(uint64_t end,uint64_t stream) {
        std::lock_guard<std::mutex> lock(mutex);
        check_locked();
        if (end<=stats.consumed || end>stats.issued) throw std::invalid_argument("invalid consumed generation");
        if (cfg.wave_fences) {
            // Consumed slots have already dropped their previous references on
            // issuance. Therefore at least one of capacity pool events is free,
            // even for a whole-ring consume or a wave crossing a ring boundary.
            uint64_t fence=next_fence,scanned=0;
            while (fence_pending[fence] && scanned<cfg.capacity) {
                fence=(fence+1)%cfg.capacity; ++scanned;
            }
            if (scanned==cfg.capacity) throw std::runtime_error("no free wave release fence");
            cuda.record_event(used[fence],stream);
            ++stats.native_used_records; ++stats.native_wave_records;
            if (fence_generation[fence]) ++stats.native_wave_fence_reuses;
            const auto generation=++fence_generation[fence];
            fence_pending[fence]=end-stats.consumed;
            for (auto idx=stats.consumed;idx<end;++idx) {
                const auto slot=idx%cfg.capacity;
                release_fence[slot]=fence; release_generation[slot]=generation;
                release_sequence[slot]=idx+1;
            }
            next_fence=(fence+1)%cfg.capacity;
        } else {
            for (auto idx=stats.consumed;idx<end;++idx) {
                cuda.record_event(used[idx%cfg.capacity],stream); ++stats.native_used_records;
            }
        }
        stats.native_used_slots+=end-stats.consumed;
        stats.consumed=end; cv.notify_all();
    }
    void run_layer(const Execution& x,Result& result) {
        const bool atomic = x.grouped_weights && x.output;
        if (bool(x.grouped_weights) != bool(x.output) || (atomic ? bool(x.Dm) : !x.Dm) ||
            !x.gu || !x.down || !x.ptrs || !x.scratch || !x.xa || !x.src || !x.H ||
            !x.sequences || !x.routes || !x.experts || x.experts>1024 || !x.persistent ||
            !x.gu_columns || !x.down_columns || !x.gu_row || !x.d_row ||
            x.layer>=layers.size() || x.experts!=layers[x.layer].experts)
            throw std::invalid_argument("invalid layer execution descriptor");
        const auto* sequences=reinterpret_cast<const int64_t*>(x.sequences);
        uint64_t next;
        {
            std::lock_guard<std::mutex> lock(mutex);
            check_locked(); next=stats.consumed;
        }
        // Validate the complete mapping before issuing any kernel or waiting.
        for (uint32_t e=0;e<x.experts;++e) {
            auto seq=sequences[e];
            if (seq==-1) continue;
            if (seq<0 || uint64_t(seq)!=next || next>=blobs.size() ||
                blobs[next].layer!=x.layer || blobs[next].expert!=e)
                throw std::invalid_argument("invalid layer expert sequence");
            ++next;
        }
        for (int32_t e0=0;e0<int32_t(x.experts);) {
            int32_t e1=e0;
            uint32_t streamed=0;
            uint64_t end=0;
            while (e1<int32_t(x.experts) && e1-e0<128) {
                auto seq=sequences[e1];
                if (seq!=-1) {
                    if (streamed==std::max(1u,cfg.capacity/3)) break;
                    ++streamed; end=uint64_t(seq)+1;
                }
                ++e1;
            }
            if (end) wait_issued(end,x.stream);
            // cuLaunchKernel copies argument VALUES before returning. Never pass
            // addresses into a temporary Python argument pack or a device table.
            uint64_t ptrs=x.ptrs,gr=x.gu_row,dr=x.d_row,scratch=x.scratch;
            uint64_t act=x.xa,src=x.src,h=x.H,dm=x.Dm;
            uint64_t grouped_weights=x.grouped_weights,output=x.output;
            int32_t experts=x.experts;
            void* args[]={&e0,&e1,&ptrs,&gr,&dr,&scratch,&experts,&act,&src,&h,&dm,
                          &grouped_weights,&output};
            uint64_t tiles=(x.routes+63)/64+e1-e0;
            auto launch=[&](uint64_t function,uint32_t columns,uint32_t smem) {
                auto grid=std::min<uint64_t>(tiles*columns,x.persistent);
                cuda.check(cuda.launch(reinterpret_cast<void*>(function),unsigned(grid),1,1,
                    512,1,1,smem,reinterpret_cast<void*>(x.stream),args,nullptr),"cuLaunchKernel");
            };
            launch(x.gu,x.gu_columns,x.gu_smem);
            act=x.H;
            launch(x.down,x.down_columns,x.down_smem);
            if (end) consume(end,x.stream);
            ++result.batches; e0=e1;
        }
        std::lock_guard<std::mutex> lock(mutex);
        result.issued=stats.issued; result.consumed=stats.consumed;
    }
    void stop_join() noexcept {
        { std::lock_guard<std::mutex> lock(mutex); stop=true; cv.notify_all(); }
        for (auto& t:threads) if (t.joinable()) t.join();
    }
};

template<class F> int invoke(Plan* p,F f) noexcept {
    try { f(); return 0; }
    catch (const std::exception& e) { p->fail(e.what()); return 1; }
    catch (...) { p->fail("unknown native issuer API exception"); return 1; }
}
} // namespace

extern "C" {
int npi_abi() { return 3; }
void* npi_create(const Config* config,char* error,size_t size) noexcept {
    try {
        if (!config) throw std::invalid_argument("null issuer config");
        auto p=std::make_unique<Plan>(*config); p->start(); return p.release();
    } catch (const std::exception& e) { message(error,size,e.what()); return nullptr; }
      catch (...) { message(error,size,"unknown native issuer creation failure"); return nullptr; }
}
int npi_publish(Plan* p,uint64_t layer) { return invoke(p,[&]{p->publish(layer);}); }
int npi_wait(Plan* p,uint64_t end,uint64_t stream,uint64_t* issued) {
    return invoke(p,[&]{*issued=p->wait_issued(end,stream);});
}
int npi_consume(Plan* p,uint64_t end,uint64_t stream) { return invoke(p,[&]{p->consume(end,stream);}); }
int npi_run_layer(Plan* p,const Execution* execution,Result* result) {
    return invoke(p,[&]{
        if (!execution || !result) throw std::invalid_argument("null layer execution/result");
        *result=Result{}; p->run_layer(*execution,*result);
    });
}
void npi_fail(Plan* p,const char* reason) { p->fail(reason?reason:"external native issuer failure"); }
int npi_error(Plan* p,char* out,size_t size) {
    std::lock_guard<std::mutex> lock(p->mutex); message(out,size,p->error); return !p->error.empty();
}
void npi_stats(Plan* p,Stats* out) { std::lock_guard<std::mutex> lock(p->mutex); *out=p->stats; }
void npi_stop_join(Plan* p) { p->stop_join(); }
void npi_destroy(Plan* p) { delete p; }
}
