// GJ-PAR v0.5 (L2/L4) - task-graph executor, policy, parallel Karatsuba and NTT.
// Portable C++17 header: no dashu_bin/GMP dependency, usable on x86-64 and aarch64.
#ifndef GJ_PAR_H
#define GJ_PAR_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gjpar {

using u64 = std::uint64_t;
using u32 = std::uint32_t;
using u128 = unsigned __int128;

// ============================================================================
// PAR-01: task graph + persistent thread pool with dependencies, cap, errors
// ============================================================================
using TaskFn = std::function<void()>;

struct TaskGraph {
    struct Node {
        TaskFn fn;
        std::vector<std::size_t> deps;
    };
    std::vector<Node> nodes;

    std::size_t addTask(TaskFn fn, std::vector<std::size_t> deps = {}) {
        const std::size_t id = nodes.size();
        for (std::size_t d : deps) {
            if (d >= id) throw std::invalid_argument("TaskGraph: dependency id must be smaller than task id");
        }
        Node n;
        n.fn = std::move(fn);
        n.deps = std::move(deps);
        nodes.push_back(std::move(n));
        return id;
    }
    std::size_t size() const { return nodes.size(); }
};

struct ExecStats {
    std::size_t tasks = 0;
    std::size_t executed = 0;
    std::size_t maxConcurrency = 0;
    unsigned workerLimit = 1;
};

class Executor {
public:
    explicit Executor(unsigned maxThreads) {
        if (maxThreads == 0) maxThreads = 1;
        if (maxThreads > 64) maxThreads = 64;
        maxThreads_ = maxThreads;
        for (unsigned i = 0; i < maxThreads_; ++i) {
            workers_.emplace_back([this]() { workerLoop(); });
        }
    }
    ~Executor() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto &t : workers_) {
            if (t.joinable()) t.join();
        }
    }
    Executor(const Executor &) = delete;
    Executor &operator=(const Executor &) = delete;

    unsigned maxThreads() const { return maxThreads_; }

    // maxParallel == 0 uses all pool threads; otherwise caps concurrency for this run.
    // Exceptions from tasks are captured, remaining queued tasks are cancelled, running
    // tasks are joined, and the first exception is rethrown to the caller.
    ExecStats run(const TaskGraph &g, unsigned maxParallel = 0) {
        std::unique_lock<std::mutex> lk(m_);
        if (busy_) throw std::logic_error("Executor::run: concurrent run() on the same executor");
        unsigned limit = (maxParallel == 0) ? maxThreads_ : std::min<unsigned>(maxParallel, maxThreads_);
        if (limit == 0) limit = 1;
        limit_ = limit;

        busy_ = true;
        graph_ = &g;
        ready_.clear();
        const std::size_t n = g.nodes.size();
        remaining_.assign(n, 0);
        dependents_.assign(n, {});
        for (std::size_t i = 0; i < n; ++i) {
            remaining_[i] = g.nodes[i].deps.size();
            for (std::size_t d : g.nodes[i].deps) dependents_[d].push_back(i);
        }
        pending_ = n;
        active_ = 0;
        executed_ = 0;
        maxConc_ = 0;
        failed_ = false;
        firstError_ = nullptr;
        for (std::size_t i = 0; i < n; ++i) {
            if (remaining_[i] == 0) ready_.push_back(i);
        }
        cv_.notify_all();

        while (active_ > 0 || (pending_ > 0 && !failed_)) cvDone_.wait(lk);

        ExecStats st;
        st.tasks = n;
        st.executed = executed_;
        st.maxConcurrency = maxConc_;
        st.workerLimit = limit;
        std::exception_ptr err = firstError_;

        busy_ = false;
        graph_ = nullptr;
        ready_.clear();
        cv_.notify_all();
        lk.unlock();
        if (err) std::rethrow_exception(err);
        return st;
    }

private:
    void workerLoop() {
        for (;;) {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [this]() {
                return stop_ || (busy_ && (failed_ || (!ready_.empty() && active_ < limit_)));
            });
            if (stop_) return;
            if (failed_) {
                cv_.wait(lk, [this]() { return stop_ || !busy_; });
                continue;
            }
            if (!busy_ || ready_.empty() || active_ >= limit_) continue;
            const std::size_t id = ready_.front();
            ready_.pop_front();
            ++active_;
            if (active_ > maxConc_) maxConc_ = active_;
            const TaskGraph *g = graph_;
            lk.unlock();

            bool threw = false;
            std::exception_ptr ep;
            try {
                g->nodes[id].fn();
            } catch (...) {
                threw = true;
                ep = std::current_exception();
            }

            lk.lock();
            --active_;
            if (threw) {
                if (!failed_) {
                    failed_ = true;
                    firstError_ = ep;
                    pending_ = 0;
                    ready_.clear();
                }
            } else {
                ++executed_;
                if (!failed_) {
                    --pending_;
                    for (std::size_t dep : dependents_[id]) {
                        if (--remaining_[dep] == 0) ready_.push_back(dep);
                    }
                }
            }
            cv_.notify_all();
            cvDone_.notify_all();
        }
    }

    unsigned maxThreads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_;
    std::condition_variable cvDone_;
    bool stop_ = false;
    bool busy_ = false;
    bool failed_ = false;
    std::exception_ptr firstError_;
    const TaskGraph *graph_ = nullptr;
    std::deque<std::size_t> ready_;
    std::vector<std::size_t> remaining_;
    std::vector<std::vector<std::size_t>> dependents_;
    std::size_t pending_ = 0;
    std::size_t active_ = 0;
    std::size_t executed_ = 0;
    std::size_t maxConc_ = 0;
    unsigned limit_ = 1;
};

// ============================================================================
// PAR-04: threshold and adaptive thread policy
// ============================================================================
struct ParallelPolicy {
    unsigned maxThreadsCap = 4;       // hard cap even on high-core hosts
    unsigned hardwareThreads = 0;     // 0 => std::thread::hardware_concurrency()
    std::size_t karaMinLimbs = 1024;  // below this (64 Kbit) => serial Karatsuba
    std::size_t karaLeafLimbs = 16;   // base case for schoolbook
    std::size_t karaUnitLimbs = 256;  // adaptive granularity: 1024->3, 2048+->3
    std::size_t nttMinLen = 131072;   // below this => serial NTT (128 Ki points)
    std::size_t nttUnitLen = 65536;   // adaptive granularity: 131072->2, 262144+->4

    static unsigned runtimeHardware() {
        unsigned h = std::thread::hardware_concurrency();
        return h ? h : 1u;
    }
    unsigned allowedThreads(unsigned requestedCap = 0) const {
        unsigned hw = hardwareThreads ? hardwareThreads : runtimeHardware();
        unsigned cap = maxThreadsCap ? maxThreadsCap : hw;
        unsigned v = std::min(hw, cap);
        if (requestedCap) v = std::min(v, requestedCap);
        return std::max(1u, v);
    }
    unsigned chooseKaraThreads(std::size_t minLimbs, unsigned requestedCap = 0) const {
        unsigned v = allowedThreads(requestedCap);
        if (minLimbs < karaMinLimbs || v <= 1) return 1;
        std::size_t unit = karaUnitLimbs ? karaUnitLimbs : 1;
        std::size_t want = minLimbs / unit;
        if (want < 2) want = 2;
        if (want > 3) want = 3; // Karatsuba has exactly three subproducts
        return std::max(1u, std::min<unsigned>(v, (unsigned)want));
    }
    unsigned chooseNttThreads(std::size_t len, unsigned requestedCap = 0) const {
        unsigned v = allowedThreads(requestedCap);
        if (len < nttMinLen || v <= 1) return 1;
        std::size_t unit = nttUnitLen ? nttUnitLen : 1;
        std::size_t want = len / unit;
        if (want < 2) want = 2;
        if (want > v) want = v;
        return std::max(1u, std::min<unsigned>(v, (unsigned)want));
    }
};

struct ParallelCounters {
    std::atomic<std::uint64_t> parallelKaraCalls{0};
    std::atomic<std::uint64_t> serialKaraCalls{0};
    std::atomic<std::uint64_t> parallelTasks{0};
    std::atomic<std::uint64_t> parallelNttStages{0};
    std::atomic<std::uint64_t> serialNttStages{0};
    std::atomic<std::uint64_t> parallelNttTasks{0};
    std::atomic<std::uint64_t> parallelNttButterflies{0};

    void reset() {
        parallelKaraCalls.store(0);
        serialKaraCalls.store(0);
        parallelTasks.store(0);
        parallelNttStages.store(0);
        serialNttStages.store(0);
        parallelNttTasks.store(0);
        parallelNttButterflies.store(0);
    }
};

struct ParallelContext {
    ParallelPolicy policy;
    unsigned requestedCap = 0;
    Executor executor;
    ParallelCounters counters;

    explicit ParallelContext(const ParallelPolicy &p = ParallelPolicy(), unsigned cap = 0)
        : policy(p), requestedCap(cap), executor(p.allowedThreads(cap)) {}
    unsigned maxThreads() const { return executor.maxThreads(); }
};

// ============================================================================
// Binary limb helpers (little-endian uint64 limbs, no trailing zero limbs)
// ============================================================================
using Limb = std::uint64_t;
using Limbs = std::vector<Limb>;

inline void trimLimbs(Limbs &a) {
    while (!a.empty() && a.back() == 0) a.pop_back();
}
inline int cmpLimbs(const Limbs &a, const Limbs &b) {
    if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
    for (std::size_t i = a.size(); i-- > 0;) {
        if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    }
    return 0;
}
inline Limbs addLimbs(const Limbs &a, const Limbs &b) {
    const std::size_t n = std::max(a.size(), b.size());
    Limbs r(n, 0);
    u128 carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        u128 cur = (u128)(i < a.size() ? a[i] : 0) + (i < b.size() ? b[i] : 0) + carry;
        r[i] = (Limb)cur;
        carry = cur >> 64;
    }
    if (carry) r.push_back((Limb)carry);
    trimLimbs(r);
    return r;
}
inline Limbs subLimbs(const Limbs &a, const Limbs &b) {
    if (cmpLimbs(a, b) < 0) throw std::logic_error("subLimbs: negative result");
    Limbs r(a.size(), 0);
    u128 borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        u128 sub = (u128)(i < b.size() ? b[i] : 0) + borrow;
        u128 ai = a[i];
        r[i] = (Limb)(ai - sub);
        borrow = (ai < sub) ? 1 : 0;
    }
    trimLimbs(r);
    return r;
}

inline Limbs schoolbookMul(const Limbs &a, const Limbs &b) {
    if (a.empty() || b.empty()) return {};
    Limbs r(a.size() + b.size(), 0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        u128 carry = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            u128 cur = (u128)a[i] * b[j] + r[i + j] + carry;
            r[i + j] = (Limb)cur;
            carry = cur >> 64;
        }
        std::size_t k = i + b.size();
        while (carry) {
            u128 cur = (u128)r[k] + carry;
            r[k] = (Limb)cur;
            carry = cur >> 64;
            ++k;
        }
    }
    trimLimbs(r);
    return r;
}

inline Limbs lowPart(const Limbs &a, std::size_t k) {
    if (k >= a.size()) return a;
    Limbs r(a.begin(), a.begin() + (std::ptrdiff_t)k);
    trimLimbs(r);
    return r;
}
inline Limbs highPart(const Limbs &a, std::size_t k) {
    if (k >= a.size()) return {};
    Limbs r(a.begin() + (std::ptrdiff_t)k, a.end());
    trimLimbs(r);
    return r;
}
inline Limbs addShifted(const Limbs &acc, const Limbs &v, std::size_t shift) {
    if (v.empty()) return acc;
    Limbs r = acc;
    if (r.size() < v.size() + shift) r.resize(v.size() + shift, 0);
    u128 carry = 0;
    std::size_t i = 0;
    for (; i < v.size(); ++i) {
        u128 cur = (u128)r[i + shift] + v[i] + carry;
        r[i + shift] = (Limb)cur;
        carry = cur >> 64;
    }
    std::size_t k = i + shift;
    while (carry) {
        if (k >= r.size()) r.push_back(0);
        u128 cur = (u128)r[k] + carry;
        r[k] = (Limb)cur;
        carry = cur >> 64;
        ++k;
    }
    trimLimbs(r);
    return r;
}

// Serial Karatsuba; base case schoolbook when min(size) <= cutoff.
inline Limbs karaSerialRec(const Limbs &a, const Limbs &b, std::size_t cutoff) {
    if (a.empty() || b.empty()) return {};
    if (std::min(a.size(), b.size()) <= cutoff) return schoolbookMul(a, b);
    const std::size_t k = std::max(a.size(), b.size()) / 2;
    if (k == 0) return schoolbookMul(a, b);
    Limbs a0 = lowPart(a, k), a1 = highPart(a, k);
    Limbs b0 = lowPart(b, k), b1 = highPart(b, k);
    Limbs z0 = karaSerialRec(a0, b0, cutoff);
    Limbs z2 = karaSerialRec(a1, b1, cutoff);
    Limbs z01 = karaSerialRec(addLimbs(a0, a1), addLimbs(b0, b1), cutoff);
    Limbs z1 = subLimbs(subLimbs(z01, z0), z2);
    Limbs r = addShifted(z0, z1, k);
    r = addShifted(r, z2, 2 * k);
    return r;
}
inline Limbs karatsubaSerial(const Limbs &a, const Limbs &b, const ParallelPolicy &policy) {
    return karaSerialRec(a, b, policy.karaLeafLimbs);
}

// PAR-02: three independent subproducts (z0, z2, z01) run as three tasks.
// Each task writes only its own slot in `parts`; no shared output writes.
inline Limbs karatsubaParallel(const Limbs &a, const Limbs &b, ParallelContext &ctx) {
    if (a.empty() || b.empty()) return {};
    const std::size_t minLen = std::min(a.size(), b.size());
    const unsigned threads = ctx.policy.chooseKaraThreads(minLen, ctx.requestedCap);
    if (threads <= 1 || minLen <= ctx.policy.karaLeafLimbs) {
        ctx.counters.serialKaraCalls.fetch_add(1, std::memory_order_relaxed);
        return karaSerialRec(a, b, ctx.policy.karaLeafLimbs);
    }
    const std::size_t k = std::max(a.size(), b.size()) / 2;
    if (k == 0) {
        ctx.counters.serialKaraCalls.fetch_add(1, std::memory_order_relaxed);
        return schoolbookMul(a, b);
    }
    Limbs a0 = lowPart(a, k), a1 = highPart(a, k);
    Limbs b0 = lowPart(b, k), b1 = highPart(b, k);
    Limbs a01 = addLimbs(a0, a1);
    Limbs b01 = addLimbs(b0, b1);
    std::vector<Limbs> parts(3);
    TaskGraph graph;
    const std::size_t cutoff = ctx.policy.karaLeafLimbs;
    graph.addTask([&]() { parts[0] = karaSerialRec(a0, b0, cutoff); });
    graph.addTask([&]() { parts[1] = karaSerialRec(a1, b1, cutoff); });
    graph.addTask([&]() { parts[2] = karaSerialRec(a01, b01, cutoff); });
    ctx.counters.parallelKaraCalls.fetch_add(1, std::memory_order_relaxed);
    ctx.counters.parallelTasks.fetch_add(3, std::memory_order_relaxed);
    unsigned limit = std::min<unsigned>(threads, 3u);
    ctx.executor.run(graph, limit);
    const Limbs &z0 = parts[0];
    const Limbs &z2 = parts[1];
    const Limbs &z01 = parts[2];
    Limbs z1 = subLimbs(subLimbs(z01, z0), z2);
    Limbs r = addShifted(z0, z1, k);
    r = addShifted(r, z2, 2 * k);
    return r;
}

// ============================================================================
// PAR-03: NTT butterfly scheduling by stage / disjoint butterfly ranges
// ============================================================================
static const u32 kDefaultNttMod = 998244353u;
static const u32 kDefaultNttRoot = 3u;

inline u32 modPow(u32 a, u64 e, u32 mod) {
    u64 r = 1, base = a % mod;
    while (e) {
        if (e & 1) r = (r * base) % mod;
        base = (base * base) % mod;
        e >>= 1;
    }
    return (u32)r;
}

inline void bitReverse(std::vector<u32> &a) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
}

template <u32 ModConst>
inline u32 mulMod(u32 a, u32 b, u32 mod) {
    if constexpr (ModConst != 0) {
        return (u32)((u64)a * b % ModConst);
    } else {
        return (u32)((u64)a * b % mod);
    }
}

// ModConst != 0 lets hot butterfly loops use a compile-time modulus (magic
// multiply instead of hardware division); ModConst == 0 supports arbitrary mod.
template <u32 ModConst>
inline void nttSerialT(std::vector<u32> &a, bool invert, u32 mod, u32 root) {
    const u32 M = (ModConst != 0) ? ModConst : mod;
    const std::size_t n = a.size();
    if (n <= 1) return;
    if (n & (n - 1)) throw std::invalid_argument("ntt: length must be a power of two");
    bitReverse(a);
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const std::size_t half = len >> 1;
        u32 wlen = modPow(root, (M - 1u) / len, M);
        if (invert) wlen = modPow(wlen, M - 2u, M);
        for (std::size_t i = 0; i < n; i += len) {
            u32 w = 1;
            for (std::size_t j = 0; j < half; ++j) {
                const u32 u = a[i + j];
                const u32 v = mulMod<ModConst>(a[i + j + half], w, M);
                u32 x = u + v;
                if (x >= M) x -= M;
                u32 y = (u >= v) ? (u - v) : (u + M - v);
                a[i + j] = x;
                a[i + j + half] = y;
                w = mulMod<ModConst>(w, wlen, M);
            }
        }
    }
    if (invert) {
        const u32 invN = modPow((u32)(n % M), M - 2u, M);
        for (auto &x : a) x = mulMod<ModConst>(x, invN, M);
    }
}

inline void nttSerial(std::vector<u32> &a, bool invert, u32 mod = kDefaultNttMod, u32 root = kDefaultNttRoot) {
    if (mod == kDefaultNttMod) nttSerialT<kDefaultNttMod>(a, invert, mod, root);
    else nttSerialT<0>(a, invert, mod, root);
}

// Parallel stages use ping-pong buffers: each task reads immutable src and writes
// a disjoint range of dst (pairs [i+j], [i+j+half]); no two tasks write the same
// element, so there is no shared-write data race. Twiddle table is read-only.
template <u32 ModConst>
inline void nttParallelT(std::vector<u32> &a, bool invert, ParallelContext &ctx, u32 mod, u32 root) {
    const u32 M = (ModConst != 0) ? ModConst : mod;
    const std::size_t n = a.size();
    if (n <= 1) return;
    if (n & (n - 1)) throw std::invalid_argument("ntt: length must be a power of two");
    const unsigned threads = ctx.policy.chooseNttThreads(n, ctx.requestedCap);
    unsigned stages = 0;
    for (std::size_t len = 2; len <= n; len <<= 1) ++stages;
    if (threads <= 1) {
        ctx.counters.serialNttStages.fetch_add(stages, std::memory_order_relaxed);
        nttSerialT<ModConst>(a, invert, mod, root);
        return;
    }
    bitReverse(a);
    std::vector<u32> tmp(n, 0);
    std::vector<u32> *src = &a;
    std::vector<u32> *dst = &tmp;
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const std::size_t half = len >> 1;
        u32 wlen = modPow(root, (M - 1u) / len, M);
        if (invert) wlen = modPow(wlen, M - 2u, M);
        std::vector<u32> tw(half);
        u32 w = 1;
        for (std::size_t j = 0; j < half; ++j) {
            tw[j] = w;
            w = mulMod<ModConst>(w, wlen, M);
        }
        const std::size_t total = n >> 1;
        const unsigned want = std::min<unsigned>(threads, (unsigned)std::max<std::size_t>(1, total));
        TaskGraph graph;
        std::size_t begin = 0;
        for (unsigned t = 0; t < want; ++t) {
            std::size_t end = begin + (total - begin) / (want - t);
            if (t + 1 == want) end = total;
            if (begin >= end) {
                graph.addTask([]() {});
                continue;
            }
            std::vector<u32> *s = src;
            std::vector<u32> *d = dst;
            const std::vector<u32> *twp = &tw;
            const std::size_t lo = begin, hi = end, h = half, L = len;
            graph.addTask([s, d, twp, lo, hi, h, L, M]() {
                std::size_t idx = lo;
                const std::size_t block = idx / h;
                std::size_t j = idx % h;
                std::size_t base = block * L;
                while (idx < hi) {
                    const std::size_t take = std::min(h - j, hi - idx);
                    for (std::size_t k = 0; k < take; ++k) {
                        const u32 u = (*s)[base + j + k];
                        const u32 v = mulMod<ModConst>((*s)[base + j + k + h], (*twp)[j + k], M);
                        u32 x = u + v;
                        if (x >= M) x -= M;
                        u32 y = (u >= v) ? (u - v) : (u + M - v);
                        (*d)[base + j + k] = x;
                        (*d)[base + j + k + h] = y;
                    }
                    idx += take;
                    j = 0;
                    base += L;
                }
            });
            begin = end;
        }
        ctx.executor.run(graph, want);
        ctx.counters.parallelNttStages.fetch_add(1, std::memory_order_relaxed);
        ctx.counters.parallelNttTasks.fetch_add(want, std::memory_order_relaxed);
        ctx.counters.parallelNttButterflies.fetch_add(total, std::memory_order_relaxed);
        std::swap(src, dst);
    }
    if (src != &a) a = *src;
    if (invert) {
        const u32 invN = modPow((u32)(n % M), M - 2u, M);
        for (auto &x : a) x = mulMod<ModConst>(x, invN, M);
    }
}

inline void nttParallel(std::vector<u32> &a, bool invert, ParallelContext &ctx,
                        u32 mod = kDefaultNttMod, u32 root = kDefaultNttRoot) {
    if (mod == kDefaultNttMod) nttParallelT<kDefaultNttMod>(a, invert, ctx, mod, root);
    else nttParallelT<0>(a, invert, ctx, mod, root);
}

inline std::size_t nextPow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) {
        if (p > (std::numeric_limits<std::size_t>::max() >> 1)) throw std::overflow_error("nextPow2 overflow");
        p <<= 1;
    }
    return p;
}

inline std::vector<u32> convolutionSerial(const std::vector<u32> &a, const std::vector<u32> &b,
                                          u32 mod = kDefaultNttMod) {
    if (a.empty() || b.empty()) return {};
    const std::size_t need = a.size() + b.size() - 1;
    const std::size_t n = nextPow2(need);
    std::vector<u32> fa(n, 0), fb(n, 0);
    for (std::size_t i = 0; i < a.size(); ++i) fa[i] = a[i] % mod;
    for (std::size_t i = 0; i < b.size(); ++i) fb[i] = b[i] % mod;
    nttSerial(fa, false, mod);
    nttSerial(fb, false, mod);
    for (std::size_t i = 0; i < n; ++i) fa[i] = (u32)((u64)fa[i] * fb[i] % mod);
    nttSerial(fa, true, mod);
    fa.resize(need);
    return fa;
}

inline std::vector<u32> convolutionParallel(const std::vector<u32> &a, const std::vector<u32> &b,
                                            ParallelContext &ctx, u32 mod = kDefaultNttMod) {
    if (a.empty() || b.empty()) return {};
    const std::size_t need = a.size() + b.size() - 1;
    const std::size_t n = nextPow2(need);
    std::vector<u32> fa(n, 0), fb(n, 0);
    for (std::size_t i = 0; i < a.size(); ++i) fa[i] = a[i] % mod;
    for (std::size_t i = 0; i < b.size(); ++i) fb[i] = b[i] % mod;
    nttParallel(fa, false, ctx, mod);
    nttParallel(fb, false, ctx, mod);
    for (std::size_t i = 0; i < n; ++i) fa[i] = (u32)((u64)fa[i] * fb[i] % mod);
    nttParallel(fa, true, ctx, mod);
    fa.resize(need);
    return fa;
}

} // namespace gjpar

#endif // GJ_PAR_H