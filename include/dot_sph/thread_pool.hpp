// include/dot_sph/thread_pool.hpp
// =============================================================================
// Persistent RAII ThreadPool with:
//   1. Nested `parallel_for` inline fallback (`tls_in_worker`) — zero self-deadlock.
//   2. POSIX `pthread_atfork` + atomic PID fast-path for post-fork pool re-init.
//      NOTE: Per POSIX rules, for multi-threaded Python `multiprocessing`, prefer
//      `spawn` or `forkserver` start methods over `fork()` during active index ops.
//   3. Clean worker exception capture & rethrow.
//   4. Reader-Writer concurrency primitives (`std::shared_mutex`).
//
// License: DOT Spherical VecDB Non-Commercial Research License v1.0 (see LICENSE).
// No patent license is granted for commercial use.
// =============================================================================
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <vector>

#if !defined(_WIN32)
  #include <pthread.h>
  #include <unistd.h>
#endif

namespace dot_sph {

using RwMutex   = std::shared_mutex;
using ReadLock  = std::shared_lock<std::shared_mutex>;
using WriteLock = std::unique_lock<std::shared_mutex>;

class ThreadPool {
public:
    static ThreadPool& instance() {
#if !defined(_WIN32)
        struct Registry {
            std::mutex inst_mtx;
            std::atomic<ThreadPool*> current_pool{nullptr};
            std::atomic<pid_t> current_pid{0};
            // Intrusive reachable root for parent pools abandoned after POSIX fork() (0 heap allocs; LSan-clean).
            ThreadPool* abandoned_head{nullptr};

            ~Registry() noexcept {
                // Cleanly join workers belonging to THIS process at normal exit (prevents stray live
                // threads during atexit / libtsan finalization) while never touching parent pools
                // abandoned across POSIX fork().
                ThreadPool* p = nullptr;
                {
                    std::lock_guard<std::mutex> lk(inst_mtx);
                    if (current_pid.load(std::memory_order_relaxed) == ::getpid()) {
                        p = current_pool.exchange(nullptr, std::memory_order_acq_rel);
                        current_pid.store(0, std::memory_order_relaxed);
                    }
                }
                try {
                    delete p;
                } catch (...) {
                }
            }
        };
        static Registry& reg = []() -> Registry& {
            static Registry r;
            return r;
        }();
        static std::once_flag atfork_once;
        std::call_once(atfork_once, []() {
            ::pthread_atfork(
                []() { reg.inst_mtx.lock(); },
                []() { reg.inst_mtx.unlock(); },
                []() {
                    // Child process: keep abandoned parent pool reachable for LSan without joining dead threads.
                    if (ThreadPool* old_p = reg.current_pool.load(std::memory_order_relaxed)) {
                        old_p->next_abandoned_ = reg.abandoned_head;
                        reg.abandoned_head = old_p;
                    }
                    reg.current_pool.store(nullptr, std::memory_order_relaxed);
                    reg.current_pid.store(0, std::memory_order_relaxed);
                    reg.inst_mtx.unlock();
                }
            );
        });

        const pid_t pid = ::getpid();
        ThreadPool* p = reg.current_pool.load(std::memory_order_acquire);
        if (p != nullptr && reg.current_pid.load(std::memory_order_acquire) == pid) {
            return *p;
        }
        std::lock_guard<std::mutex> lk(reg.inst_mtx);
        p = reg.current_pool.load(std::memory_order_relaxed);
        if (p == nullptr || reg.current_pid.load(std::memory_order_relaxed) != pid) {
            p = new ThreadPool();
            reg.current_pid.store(pid, std::memory_order_release);
            reg.current_pool.store(p, std::memory_order_release);
        }
        return *p;
#else
        // Intentional process-lifetime heap singleton on Windows: avoids joining `std::thread`
        // workers under the Windows Loader Lock during `DllMain(DLL_PROCESS_DETACH)` when
        // `libsph_vecdb_neon.dll` is unloaded by Python / `ExitProcess`.
        static ThreadPool* pool = new ThreadPool();
        return *pool;
#endif
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> dlk(dispatch_mtx_);
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    static constexpr int32_t kMaxPoolWorkers = 64;

    void parallel_for(int32_t n_tasks, const std::function<void(int32_t)>& fn) {
        if (n_tasks <= 1) {
            if (n_tasks == 1) fn(0);
            return;
        }
        // Prevent self-deadlock if a pool worker invokes an inner parallel routine
        if (in_worker_flag()) {
            for (int32_t t = 0; t < n_tasks; ++t) {
                fn(t);
            }
            return;
        }

        std::lock_guard<std::mutex> dispatch_lock(dispatch_mtx_);
        std::exception_ptr first_exc = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            const int32_t needed = std::min<int32_t>(n_tasks - 1, kMaxPoolWorkers);
            const int32_t cur = static_cast<int32_t>(workers_.size());
            if (cur < needed) {
                const uint64_t init_gen = gen_;
                for (int32_t id = cur; id < needed; ++id) {
                    workers_.emplace_back([this, id, init_gen]() { worker_loop(id, init_gen); });
                }
            }
            task_fn_ = &fn;
            worker_exc_ = nullptr;
            total_tasks_ = n_tasks;
            next_task_.store(1, std::memory_order_relaxed);
            active_workers_ = needed;
            pending_ = needed;
            ++gen_;
        }
        cv_work_.notify_all();

        // Caller thread executes slice 0 + participates in lock-free dynamic work-stealing if n_tasks > kMaxPoolWorkers + 1
        in_worker_flag() = true;
        try {
            fn(0);
            while (true) {
                const int32_t t = next_task_.fetch_add(1, std::memory_order_relaxed);
                if (t >= n_tasks) break;
                fn(t);
            }
        } catch (...) {
            next_task_.store(n_tasks, std::memory_order_relaxed);
            first_exc = std::current_exception();
        }
        in_worker_flag() = false;

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_ == 0; });
            task_fn_ = nullptr;
            if (!first_exc && worker_exc_) {
                first_exc = worker_exc_;
            }
            worker_exc_ = nullptr;
        }
        if (first_exc) {
            std::rethrow_exception(first_exc);
        }
    }

private:
    ThreadPool() = default;
    ThreadPool* next_abandoned_{nullptr};

    static bool& in_worker_flag() noexcept {
        thread_local bool flag = false;
        return flag;
    }

    void worker_loop(int32_t worker_id, uint64_t seen_gen) {
        in_worker_flag() = true;
        std::unique_lock<std::mutex> lk(mtx_);
        while (true) {
            cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
            if (stop_) return;
            seen_gen = gen_;
            if (worker_id < active_workers_ && task_fn_ != nullptr) {
                const auto* fn = task_fn_;
                const int32_t total = total_tasks_;
                lk.unlock();
                std::exception_ptr local_exc = nullptr;
                try {
                    while (true) {
                        const int32_t slice = next_task_.fetch_add(1, std::memory_order_relaxed);
                        if (slice >= total) break;
                        (*fn)(slice);
                    }
                } catch (...) {
                    next_task_.store(total, std::memory_order_relaxed);
                    local_exc = std::current_exception();
                }
                lk.lock();
                if (local_exc && !worker_exc_) {
                    worker_exc_ = local_exc;
                }
                if (--pending_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(int32_t)>* task_fn_ = nullptr;
    std::exception_ptr worker_exc_ = nullptr;
    std::atomic<int32_t> next_task_{0};
    uint64_t gen_ = 0;
    int32_t total_tasks_ = 0;
    int32_t active_workers_ = 0;
    int32_t pending_ = 0;
    bool stop_ = false;
};

} // namespace dot_sph
