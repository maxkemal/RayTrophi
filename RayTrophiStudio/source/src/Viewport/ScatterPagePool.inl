// Included once from ResidencyManager.cpp. Asset metadata is immutable and
// shared with the renderer. Only payloads in the IO queues count as staging RAM.
#include "Viewport/ScatterPagePool.h"
#include "Viewport/ScatterPageCache.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <list>
#include <mutex>
#include <SDL_thread.h>
#include <utility>
#include <unordered_map>

namespace Streaming::Pages {

struct Pool::Impl {
    enum class State { Missing, Reading, Resident, Retiring, Failed };

    struct Page {
        uint64_t key = 0;
        uint64_t touched = 0;
        uint32_t group = 0;
        uint32_t priority = 0;
        uint32_t first = UINT32_MAX;
        uint32_t slots = 0;
        uint32_t readers = 0;
        State state = State::Missing;
        bool root = false;
        bool loadedBefore = false;
    };

    struct Asset {
        std::shared_ptr<const Manifest> manifest;
        std::vector<Page> pages;
        uint32_t rootsMissing = 0;
        bool failed = false;
    };

    struct Job {
        std::shared_ptr<const Manifest> manifest;
        uint64_t generation;
        uint32_t group;
        uint64_t bytes;
        std::vector<uint32_t> payload;
        uint64_t latencyUs = 0;
        bool valid = false;
    };

    Stats counters;
    uint64_t frame = 1;
    uint64_t limit = 0;
    uint32_t pageBytes = 0;
    std::unordered_map<uint64_t, Asset> assets;
    std::vector<Page*> owners;
    std::vector<Page*> candidates;

    // IO never touches the live allocator. Keep the reservation for a stale
    // in-progress read across reset until its payload is actually destroyed.
    std::mutex mutex;
    std::condition_variable wake;
    SDL_Thread* worker = nullptr;
    std::list<Job> queued;
    std::list<Job> completed;
    uint64_t activeBytes = 0;
    uint64_t activeGeneration = 0;
    uint64_t staleBytes = 0;
    uint64_t generation = 0;
    bool stopping = false;

    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        if (worker) {
            SDL_WaitThread(worker, nullptr);
        }
    }

    // SDL reports thread creation failure without requiring C++ unwinding.
    static int SDLCALL workerMain(void* context) {
        static_cast<Impl*>(context)->run();
        return 0;
    }

    template<class Operation>
    static bool attempt(Operation operation) {
#if defined(_CPPUNWIND) || defined(__EXCEPTIONS) || defined(__cpp_exceptions)
        try {
            return operation();
        } catch (...) {
            return false;
        }
#else
        return operation();
#endif
    }

    void run() {
        // Optional latency injection on the IO worker only. Bound even
        // malformed test values so shutdown cannot wait indefinitely.
        const char* delay = std::getenv("RAYTROPHI_SCATTER_PAGE_DELAY_MS");
        const auto latency = std::chrono::milliseconds(delay ?
            (std::min)(250ul, std::strtoul(delay,nullptr,10)) : 0ul);
        std::list<Job> current;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            wake.wait(lock, [this] { return stopping || !queued.empty(); });
            if (stopping) {
                return;
            }
            current.splice(current.end(), queued, queued.begin());
            Job& job = current.front();
            activeBytes = job.bytes;
            activeGeneration = job.generation;
            const auto start = std::chrono::steady_clock::now();
            if (latency.count() && wake.wait_for(lock, latency, [this,&job] {
                    return stopping || job.generation != generation;
                }) && stopping) return;
            lock.unlock();

            job.valid = attempt([&] {
                std::string why;
                return read(*job.manifest, job.group, job.payload, why) &&
                       job.payload.size() == job.bytes / sizeof(uint32_t);
            });
            job.latencyUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - start).count());

            lock.lock();
            if (job.generation == generation) {
                completed.splice(completed.end(), current);
            } else {
                current.clear();
            }
            activeBytes = 0;
        }
    }

    void release(Page& page) {
        std::fill_n(owners.begin() + page.first, page.slots, nullptr);
        counters.usedSlots -= page.slots;
        if (page.root) {
            counters.rootSlots -= page.slots;
        }
        if (page.state == State::Retiring) {
            --counters.pendingEvictions;
        }
        page.first = UINT32_MAX;
        page.state = State::Missing;
    }

    void unpublish(Page& page) {
        --counters.residentGroups;
        if (page.readers) {
            page.state = State::Retiring;
            ++counters.pendingEvictions;
        } else {
            release(page);
        }
    }

    void invalidate(Asset& asset, Page& page) {
        ++counters.failures;
        release(page);
        page.state = State::Failed;
        if (!page.root || asset.failed) {
            return;
        }
        // A partial set of roots cannot cover the prototype. Other outstanding
        // reads keep their reservations until the completion queue drains.
        asset.failed = true;
        for (auto& p : asset.pages) {
            if (p.state == State::Resident) {
                unpublish(p);
            } else if (p.state == State::Missing && p.first != UINT32_MAX) {
                release(p);
            }
        }
    }

    void reserve(Page& page, uint32_t first) {
        page.first = first;
        std::fill_n(owners.begin() + first, page.slots, &page);
        counters.usedSlots += page.slots;
        if (page.root) {
            counters.rootSlots += page.slots;
        }
    }

    // Find the oldest contiguous run capable of holding the entire group.
    // Count a retiring span as reserved for the next retry, never reusable.
    bool acquire(Page& page) {
        uint32_t best = UINT32_MAX;
        uint64_t oldest = UINT64_MAX;
        for (uint32_t first = 0; first + page.slots <= owners.size();) {
            uint32_t next = first + 1;
            uint64_t newest = 0;
            bool feasible = true;
            for (uint32_t i = first; i < first + page.slots;) {
                const auto* p = owners[i];
                if (!p) {
                    ++i;
                    continue;
                }
                const uint32_t end = p->first + p->slots;
                if (i == first) {
                    next = end;
                }
                const bool higherDemand = p->touched > page.touched ||
                    (p->touched == page.touched && p->priority >= page.priority);
                if (p->root || p->state == State::Reading ||
                    (p->state != State::Retiring && higherDemand)) {
                    next = end;
                    feasible = false;
                    break;
                }
                if (p->state != State::Retiring) {
                    newest = (std::max)(newest, p->touched);
                }
                i = end;
            }
            if (feasible && newest < oldest) {
                oldest = newest;
                best = first;
                if (!newest) {
                    break;
                }
            }
            first = next;
        }
        if (best == UINT32_MAX) {
            ++counters.overflows;
            return false;
        }
        bool busy = false;
        for (uint32_t i = best; i < best + page.slots;) {
            Page* victim = owners[i];
            if (!victim) {
                ++i;
                continue;
            }
            i = victim->first + victim->slots;
            if (victim->state == State::Resident) {
                ++counters.evictions;
                unpublish(*victim);
            }
            busy |= victim->state == State::Retiring;
        }
        if (!busy) {
            reserve(page, best);
        }
        return !busy;
    }

    void publish(uint32_t quota, const Upload& upload) {
        std::list<Job> ready;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto it = completed.begin(); it != completed.end() && quota; --quota) {
                ready.splice(ready.end(), completed, it++);
            }
        }
        for (const auto& job : ready) {
            auto& asset = assets.at(job.manifest->key);
            auto& p = asset.pages[job.group];
            counters.readLatencyUs += job.latencyUs;
            if (job.valid) {
                counters.readBytes += job.bytes;
            }
            bool ok = false;
            if (job.valid && !asset.failed) {
                ok = attempt([&] { return upload(p.first, job.payload); });
            }
            if (asset.failed) {
                release(p);
            } else if (!ok) {
                invalidate(asset, p);
            } else {
                p.state = State::Resident;
                if (p.root) {
                    --asset.rootsMissing;
                }
                if (p.loadedBefore) {
                    ++counters.reloads;
                }
                p.loadedBefore = true;
                ++counters.residentGroups;
                ++counters.uploads;
                counters.uploadedBytes += job.bytes;
            }
            --counters.pendingGroups;
            counters.ramBytes -= job.bytes;
        }
    }
};

Pool::Pool() : impl_(std::make_unique<Impl>()) {}
Pool::~Pool() = default;

void Pool::reset(uint32_t pageBytes, uint32_t capacity, uint64_t ramBytes) {
    auto& d = *impl_;
    d.counters = {};
    {
        std::lock_guard<std::mutex> lock(d.mutex);
        d.queued.clear();
        d.completed.clear();
        d.counters.generation = ++d.generation;
        d.staleBytes = d.activeBytes;
        d.counters.ramBytes = d.staleBytes;
        d.counters.peakRamBytes = d.staleBytes;
    }
    d.candidates.clear();
    d.assets.clear();
    d.frame = 1;
    d.limit = ramBytes;
    d.pageBytes = pageBytes;
    // Slot offsets must fit the 32-bit indirect draw fields.
    if ((pageBytes != 65536 && pageBytes != 131072) ||
        uint64_t(capacity) * pageBytes > (uint64_t(1) << 32)) {
        capacity = 0;
    }
    d.owners.assign(capacity, nullptr);
    d.counters.capacity = capacity;
}

bool Pool::add(std::shared_ptr<const Manifest> asset) {
    auto& d = *impl_;
    if (!asset || asset->pageBytes != d.pageBytes || asset->groups.empty() ||
        !d.counters.capacity || asset->groups.size() > UINT32_MAX) {
        return false;
    }
    const auto known = d.assets.find(asset->key);
    if (known != d.assets.end()) {
        return !known->second.failed;
    }
    uint64_t roots = 0;
    for (const auto& g : asset->groups) {
        if (!g.slots) {
            return false;
        }
        if (g.root) {
            roots += g.slots;
            if (roots > d.counters.capacity || uint64_t(g.slots)*d.pageBytes > d.limit) {
                ++d.counters.overflows;
                return false;
            }
        }
    }
    if (!roots || roots + d.counters.rootSlots > d.counters.capacity) {
        ++d.counters.overflows;
        return false;
    }
    // Roots occupy contiguous physical runs and are reserved as one transaction.
    uint32_t run = 0;
    uint32_t first = 0;
    for (uint32_t i = 0; i < d.owners.size(); ++i) {
        run = d.owners[i] ? 0u : run + 1u;
        if (run == roots) {
            first = i + 1 - run;
            break;
        }
    }
    if (run != roots) {
        ++d.counters.overflows;
        return false;
    }
    if (!d.worker) {
        d.worker = SDL_CreateThread(&Impl::workerMain, "ScatterPageIO", &d);
        if (!d.worker) {
            ++d.counters.failures;
            return false;
        }
    }
    const uint32_t fineCapacity = d.counters.capacity - d.counters.rootSlots -
                                  static_cast<uint32_t>(roots);
    Impl::Asset entry;
    entry.manifest = asset;
    entry.pages.resize(asset->groups.size());
    auto& dest = d.assets.emplace(asset->key, std::move(entry)).first->second;
    for (uint32_t i = 0; i < asset->groups.size(); ++i) {
        auto& p = dest.pages[i];
        p.key = asset->key;
        p.group = i;
        p.slots = asset->groups[i].slots;
        p.root = asset->groups[i].root;
        if (p.root) {
            ++dest.rootsMissing;
            d.reserve(p, first);
            first += p.slots;
        } else if (p.slots > fineCapacity ||
                   uint64_t(p.slots) * d.pageBytes > d.limit) {
            // A whole multi-slot payload must fit staging RAM. This cannot
            // improve as uploads drain, so count the rejection only once.
            ++d.counters.overflows;
            p.state = Impl::State::Failed;
        }
    }
    return true;
}

void Pool::retire(uint32_t frameSlot) {
    if (frameSlot >= 32) {
        return;
    }
    auto& d = *impl_;
    for (auto& pair : d.assets) {
        for (auto& page : pair.second.pages) {
            page.readers &= ~(1u << frameSlot);
            if (!page.readers && page.state == Impl::State::Retiring) {
                d.release(page);
            }
        }
    }
}

void Pool::request(uint64_t key, uint32_t group, uint32_t priority) {
    auto& d = *impl_;
    auto found = d.assets.find(key);
    if (found == d.assets.end() || found->second.failed || group >= found->second.pages.size()) {
        return;
    }
    auto& page = found->second.pages[group];
    if (page.state == Impl::State::Failed) {
        return;
    }
    if (page.touched != d.frame) {
        ++d.counters.requests;
        if (page.state == Impl::State::Resident) {
            ++d.counters.hits;
        }
        page.touched = d.frame;
        page.priority = priority;
    } else {
        page.priority = (std::max)(page.priority, priority);
    }
}

void Pool::pump(uint32_t maxReads, uint32_t maxUploads, const Upload& upload) {
    auto& d = *impl_;
    if (d.staleBytes) {
        std::lock_guard<std::mutex> lock(d.mutex);
        if (!d.activeBytes || d.activeGeneration == d.generation) {
            d.counters.ramBytes -= d.staleBytes;
            d.staleBytes = 0;
        }
    }
    if (upload) {
        d.publish(maxUploads, upload);
    }
    d.candidates.clear();
    for (auto& pair : d.assets) {
        auto& entry = pair.second;
        if (entry.failed) {
            continue;
        }
        for (auto& p : entry.pages) {
            if (p.state != Impl::State::Missing) {
                continue;
            }
            if (p.root || (!entry.rootsMissing && p.touched && d.frame - p.touched <= 3)) {
                d.candidates.push_back(&p);
            }
        }
    }
    std::sort(d.candidates.begin(), d.candidates.end(), [](const auto* a, const auto* b) {
        if (a->root != b->root) return a->root;
        if (a->touched != b->touched) return a->touched > b->touched;
        if (a->priority != b->priority) return a->priority > b->priority;
        if (a->key != b->key) return a->key < b->key;
        return a->group < b->group;
    });
    for (auto* p : d.candidates) {
        if (!maxReads || d.counters.ramBytes >= d.limit) {
            break;
        }
        const uint64_t bytes = uint64_t(p->slots) * d.pageBytes;
        if (bytes > d.limit - d.counters.ramBytes) {
            continue;
        }
        if (!p->root) {
            if (p->slots > d.counters.capacity - d.counters.rootSlots) {
                p->state = Impl::State::Failed;
                ++d.counters.overflows;
                continue;
            }
            if (!d.acquire(*p)) {
                // Do not churn lesser-priority groups while a victim drains.
                if (d.counters.pendingEvictions) {
                    break;
                }
                continue;
            }
        }
        const auto& entry = d.assets.at(p->key);
        {
            std::lock_guard<std::mutex> lock(d.mutex);
            d.queued.push_back({entry.manifest, d.generation, p->group, bytes, {}});
        }
        p->state = Impl::State::Reading;
        ++d.counters.reads;
        ++d.counters.pendingGroups;
        d.counters.ramBytes += bytes;
        d.counters.peakRamBytes = (std::max)(d.counters.peakRamBytes, d.counters.ramBytes);
        --maxReads;
        d.wake.notify_one();
    }
    ++d.frame;
}

uint32_t Pool::lookup(uint64_t key, uint32_t group, uint32_t frameSlot) {
    auto found = impl_->assets.find(key);
    if (frameSlot >= 32 || found == impl_->assets.end() || found->second.failed ||
        found->second.rootsMissing || group >= found->second.pages.size()) {
        return UINT32_MAX;
    }
    auto& page = found->second.pages[group];
    if (page.state != Impl::State::Resident) {
        return UINT32_MAX;
    }
    page.readers |= 1u << frameSlot;
    return page.first;
}

Stats Pool::stats() const {
    return impl_->counters;
}

} // namespace Streaming::Pages
