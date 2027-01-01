#pragma once
// Render-scoped parallelism. No OpenMP/vcomp/libomp DLL, no background worker
// left in the host at the end of render. Caller threads share a bounded budget.
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
namespace animecomp::adjacent_detail {
inline int desired_threads(){
    const char* e=std::getenv("AC_CELBLUR_THREADS");
    if(!e)e=std::getenv("OMP_NUM_THREADS"); // compatible with offline QA
    if(e){char* end=nullptr;long n=std::strtol(e,&end,10);if(end!=e&&*end=='\0'&&n>0)return int(std::min<long>(8,n));}
    unsigned hw=std::thread::hardware_concurrency();return int(hw?std::min<unsigned>(hw,8):4);
}
inline std::atomic<int>& worker_budget(){static std::atomic<int> active{0};return active;}
class RenderPool {
    using Job=std::function<void(int64_t,int64_t)>;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_,done_;
    Job job_;
    int64_t tasks_=0;
    unsigned gen_=0;
    int total_=1,remaining_=0,reserved_=0;
    bool stop_=false;
    std::exception_ptr failure_;
    void execute(int index,int total,int64_t n){
        try{
            const int64_t begin=n*index/total,end=n*(index+1)/total;
            if(begin<end)job_(begin,end);
        }catch(...){std::lock_guard<std::mutex> lock(mutex_);if(!failure_)failure_=std::current_exception();}
    }
    void worker(int index){
        unsigned seen=0;
        for(;;){
            std::unique_lock<std::mutex> lock(mutex_);
            start_.wait(lock,[&]{return stop_||gen_!=seen;});
            if(stop_)return;
            seen=gen_;
            const int total=total_;const int64_t n=tasks_;
            lock.unlock();
            execute(index,total,n);
            lock.lock();if(--remaining_==0)done_.notify_one();
        }
    }
public:
    explicit RenderPool(bool parallel){
        if(!parallel)return;
        int want=std::max(0,desired_threads()-1),old=worker_budget().load();
        for(;;){
            reserved_=std::max(0,std::min(want,7-old));
            if(worker_budget().compare_exchange_weak(old,old+reserved_))break;
        }
        try{
            workers_.reserve(reserved_);
            for(int i=0;i<reserved_;++i)workers_.emplace_back([this,i]{worker(i+1);});
        }catch(...){
            int used=int(workers_.size());worker_budget().fetch_sub(reserved_-used);reserved_=used;
        }
    }
    RenderPool(const RenderPool&)=delete;RenderPool& operator=(const RenderPool&)=delete;
    ~RenderPool(){
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;}start_.notify_all();
        for(auto& t:workers_)t.join();
        worker_budget().fetch_sub(reserved_);
    }
    template<class F> void ranges(int64_t n,bool parallel,F&& f){
        if(n<=0)return;
        if(!parallel||workers_.empty()||n<=1){f(0,n);return;}
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_=std::forward<F>(f);tasks_=n;total_=int(workers_.size())+1;
            remaining_=int(workers_.size());failure_=nullptr;++gen_;
        }
        start_.notify_all();
        execute(0,total_,n);
        std::unique_lock<std::mutex> lock(mutex_);done_.wait(lock,[&]{return remaining_==0;});
        auto error=failure_;job_=nullptr;lock.unlock();
        if(error)std::rethrow_exception(error);
    }
};
}
