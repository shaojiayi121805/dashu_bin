// GJ-PAR v0.6 extension: work-stealing pool, nested-parallel guard, and a
// portable SIMD-friendly parallel-for benchmark.
// Header-only C++17; workers own deques, idle workers steal from the back.
#ifndef GJ_PAR_STEAL_H
#define GJ_PAR_STEAL_H

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace gjpar {

inline thread_local int gPoolWorkerDepth = 0;

class WorkStealingPool {
public:
    using Task = std::function<void()>;

    explicit WorkStealingPool(unsigned threads = 0) {
        if (threads == 0) threads = std::thread::hardware_concurrency();
        if (threads == 0) threads = 1;
        if (threads > 64) threads = 64;
        n_ = threads;
        queues_.resize(n_);
        qm_.reserve(n_);
        for (unsigned i = 0; i < n_; ++i) qm_.emplace_back(new std::mutex());
        for (unsigned i = 0; i < n_; ++i) {
            workers_.emplace_back([this, i]() { workerLoop(i); });
        }
    }

    ~WorkStealingPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &t : workers_) if (t.joinable()) t.join();
    }

    WorkStealingPool(const WorkStealingPool &) = delete;
    WorkStealingPool &operator=(const WorkStealingPool &) = delete;

    unsigned threads() const { return n_; }

    // Submit n independent tasks. Blocks until all finish. Nested calls from a
    // worker execute inline to avoid deadlock (nested-parallel guard).
    void parallelFor(unsigned tasks, const std::function<void(unsigned)> &fn) {
        if (tasks == 0) return;
        thread_local int depth = 0;
        if (gPoolWorkerDepth > 0 || depth > 0 || n_ == 1) {
            for (unsigned i = 0; i < tasks; ++i) fn(i);
            return;
        }
        struct DepthGuard {
            int &d;
            explicit DepthGuard(int &x) : d(x) { ++d; }
            ~DepthGuard() { --d; }
        } guard(depth);

        if (tasks <= 1) { fn(0); return; }
        {
            std::lock_guard<std::mutex> lk(m_);
            pending_ += tasks;
            for (unsigned i = 0; i < tasks; ++i) {
                unsigned q = i % n_;
                std::lock_guard<std::mutex> qlk(*qm_[q]);
                queues_[q].push_back([this, &fn, i]() { fn(i); });
            }
        }
        cv_.notify_all();
        std::unique_lock<std::mutex> lk(m_);
        doneCv_.wait(lk, [this]() { return pending_ == 0; });
    }

    // Number of successful steals since construction (for tests/diagnostics).
    std::uint64_t stolen() const { return stolen_.load(); }

private:
    void workerLoop(unsigned id) {
        gPoolWorkerDepth++;
        struct WorkerDepthReset { ~WorkerDepthReset() { gPoolWorkerDepth--; } } reset;
        for (;;) {
            Task t;
            bool got = false;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this, id]() {
                    if (stop_) return true;
                    if (!queues_[id].empty()) return true;
                    for (unsigned j = 0; j < n_; ++j) if (j != id && !queues_[j].empty()) return true;
                    return false;
                });
                if (stop_) return;
            }
            // Prefer own front.
            {
                std::lock_guard<std::mutex> qlk(*qm_[id]);
                if (!queues_[id].empty()) {
                    t = std::move(queues_[id].front());
                    queues_[id].pop_front();
                    got = true;
                }
            }
            // Steal from another worker's back.
            if (!got) {
                for (unsigned off = 1; off < n_ && !got; ++off) {
                    unsigned j = (id + off) % n_;
                    std::lock_guard<std::mutex> qlk(*qm_[j]);
                    if (!queues_[j].empty()) {
                        t = std::move(queues_[j].back());
                        queues_[j].pop_back();
                        stolen_.fetch_add(1, std::memory_order_relaxed);
                        got = true;
                    }
                }
            }
            if (!got) continue;
            try { t(); } catch (...) { /* task exceptions are the caller's responsibility */ }
            {
                std::lock_guard<std::mutex> lk(m_);
                if (--pending_ == 0) doneCv_.notify_all();
            }
        }
    }

    unsigned n_ = 1;
    std::vector<std::thread> workers_;
    std::vector<std::deque<Task>> queues_;
    std::vector<std::unique_ptr<std::mutex>> qm_;
    std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable doneCv_;
    unsigned pending_ = 0;
    bool stop_ = false;
    std::atomic<std::uint64_t> stolen_{0};
};

// Auto-vectorizable dense u64 add. The caller can compare it against a scalar
// volatile-style loop; GCC/Clang emit AVX2/NEON for this form when enabled.
inline void simdAdd(const std::uint64_t *a, const std::uint64_t *b,
                    std::uint64_t *out, std::size_t n) {
#if defined(__GNUC__)
#pragma GCC ivdep
#endif
    for (std::size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}

// Simple independent-work benchmark helper: split [0, n) into tasks chunks.
inline std::uint64_t parallelChunkSum(WorkStealingPool &pool, std::size_t n,
                                      unsigned chunks) {
    if (chunks == 0) chunks = 1;
    std::vector<std::atomic<std::uint64_t>> partial(chunks);
    for (auto &p : partial) p.store(0, std::memory_order_relaxed);
    pool.parallelFor(chunks, [&](unsigned c) {
        std::size_t lo = (n * c) / chunks, hi = (n * (c + 1)) / chunks;
        std::uint64_t s = 0;
        for (std::size_t i = lo; i < hi; ++i) s += i;
        partial[c].store(s, std::memory_order_relaxed);
    });
    std::uint64_t total = 0;
    for (auto &p : partial) total += p.load(std::memory_order_relaxed);
    return total;
}

} // namespace gjpar

#endif