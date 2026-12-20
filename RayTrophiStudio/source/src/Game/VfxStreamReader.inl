// Private implementation compiled once by TransientVfx.cpp.
#include "Game/VfxStreamFormat.h"
#include <condition_variable>
#include <thread>

#include "VfxPlayback.h"
#include <chrono>

namespace Game::TransientVfx {
using Timer = std::chrono::steady_clock;
static double elapsed(Timer::time_point start) {
    return std::chrono::duration<double, std::milli>(Timer::now() - start).count();
}

// IEEE CRC32 slicing-by-eight. Wire order is little endian.
static uint32_t streamCrc(const uint8_t* p, size_t n) {
    static const auto table = [] {
        std::array<std::array<uint32_t, 256>, 8> t{};
        for (unsigned i = 0; i < 256; ++i) {
            uint32_t v = i;
            for (unsigned bit = 0; bit < 8; ++bit) {
                v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0u);
            }
            t[0][i] = v;
        }
        for (unsigned k = 1; k < 8; ++k) {
            for (unsigned i = 0; i < 256; ++i) {
                const auto v = t[k - 1][i];
                t[k][i] = (v >> 8) ^ t[0][v & 255];
            }
        }
        return t;
    }();
    uint32_t crc = UINT32_MAX;
    for (; n >= 8; p += 8, n -= 8) {
        const auto a = crc ^ Wire5::get(p);
        crc = table[7][a & 255] ^ table[6][(a >> 8) & 255] ^
              table[5][(a >> 16) & 255] ^ table[4][a >> 24] ^
              table[3][p[4]] ^ table[2][p[5]] ^ table[1][p[6]] ^ table[0][p[7]];
    }
    while (n--) {
        crc = table[0][(crc ^ *p++) & 255] ^ (crc >> 8);
    }
    return ~crc;
}

struct StreamReader {
    std::ifstream file;
    std::vector<uint8_t> index;
    size_t frameBytes{};
    std::mutex io;

    const char* decode(uint32_t frame, std::vector<uint8_t>& packed,
                       std::vector<uint8_t>& raw, double& readMs) {
        const auto start = Timer::now();
        const auto* row = index.data() + frame * Wire5::entryBytes;
        packed.resize(Wire5::get(row + 8));
        {
            std::lock_guard<std::mutex> lock(io);
            file.clear();
            file.seekg(static_cast<std::streamoff>(Wire5::offset(row)));
            if (!file.read(reinterpret_cast<char*>(packed.data()), packed.size())) {
                return "vfx_stream_read";
            }
        }
        readMs = elapsed(start);
        if (streamCrc(packed.data(), packed.size()) != Wire5::get(row + 20)) {
            return "vfx_stream_block_crc";
        }
        size_t bytes = 0;
        if (blosc_cbuffer_validate(packed.data(), packed.size(), &bytes) != 0 ||
            bytes != frameBytes) {
            return "vfx_stream_block_size";
        }
        raw.resize(frameBytes);
        if (blosc_decompress_ctx(packed.data(), raw.data(), raw.size(), 1) != int(frameBytes)) {
            return "vfx_stream_decode";
        }
        if (streamCrc(raw.data(), raw.size()) != Wire5::get(row + 12)) {
            return "vfx_stream_frame_crc";
        }
        return Wire5::validPoints(raw, Wire5::get(row + 16)) ? nullptr : "vfx_stream_points";
    }
};

// Owned by a raster slot. Eviction joins workers and releases scratch even if
// the asset stays in the project cache. Only seek/read share a critical section.
struct Playback {
    struct Job {
        uint32_t frame = UINT32_MAX;
        bool busy{}, ready{};
        std::vector<uint8_t> data;
        const char* error{};
        double readMs{}, decodeMs{};
    };
    std::shared_ptr<StreamReader> reader;
    std::vector<Job> jobs;
    std::vector<uint32_t> queue;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable wake;
    bool stop{};

    ~Playback() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        wake.notify_all();
        for (auto& thread : threads) {
            thread.join();
        }
    }

    Job* find(uint32_t frame) {
        for (auto& job : jobs) {
            if (job.frame == frame) {
                return &job;
            }
        }
        return nullptr;
    }

    Job* next() {
        for (auto frame : queue) {
            if (find(frame)) {
                continue;
            }
            for (auto& job : jobs) {
                if (!job.busy && job.frame == UINT32_MAX) {
                    job.frame = frame;
                    job.busy = true;
                    return &job;
                }
            }
            break;
        }
        return nullptr;
    }

    void run() {
        std::vector<uint8_t> packed;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            Job* job = nullptr;
            wake.wait(lock, [&] { return stop || (job = next()); });
            if (stop) {
                return;
            }
            lock.unlock();
            const auto start = Timer::now();
            job->readMs = 0;
            try {
                packed.reserve(reader->frameBytes + BLOSC_MAX_OVERHEAD);
                job->error = reader->decode(job->frame, packed, job->data, job->readMs);
            } catch (...) {
                job->error = "vfx_stream_decode_failed";
            }
            job->decodeMs = elapsed(start) - job->readMs;
            lock.lock();
            job->busy = false;
            job->ready = true;
            const auto keep = queue.begin() + (std::min)(jobs.size(), queue.size());
            if (std::find(queue.begin(), keep, job->frame) == keep) {
                job->frame = UINT32_MAX;
                job->ready = false;
            }
            wake.notify_all();
        }
    }
};

std::shared_ptr<Playback> startPlayback(const Asset& clip, unsigned slots, unsigned workers) {
    auto p = std::make_shared<Playback>();
    p->reader = clip.stream;
    p->jobs.resize(slots);
    try {
        for (unsigned i = 0; i < workers; ++i) {
            p->threads.emplace_back(&Playback::run, p.get());
        }
    } catch (...) {
        if (p->threads.empty()) {
            return {};
        }
    }
    return p;
}

uint32_t playbackWorkers(const Playback& p) {
    return uint32_t(p.threads.size());
}

void planPlayback(Playback& p, const std::vector<uint32_t>& demand,
                  const std::vector<uint32_t>& predictions) {
    std::lock_guard<std::mutex> lock(p.mutex);
    // Keep all predictions queued. Every consumed frame frees a job for
    // the next useful read, even while other uploads are still pending.
    p.queue = demand;
    for (auto frame : predictions) {
        if (std::find(p.queue.begin(), p.queue.end(), frame) == p.queue.end()) {
            p.queue.push_back(frame);
        }
    }
    // Retained predictions must never occupy a slot required by a seek.
    const auto keep = p.queue.begin() + (std::min)(p.jobs.size(), p.queue.size());
    for (auto& job : p.jobs) {
        if (!job.busy && std::find(p.queue.begin(), keep, job.frame) == keep) {
            job.frame = UINT32_MAX;
            job.ready = false;
        }
    }
    p.wake.notify_all();
}

// One consumer per slot. Transfer whichever required frame finishes first.
// Only uploads change order. Draws still use their original logical frames.
const char* takeFrame(Playback& p, const std::vector<uint32_t>& demand, uint32_t& frame,
                      std::vector<uint8_t>& data, uint32_t& count, PlaybackStats& stats) {
    std::unique_lock<std::mutex> lock(p.mutex);
    Playback::Job* job = nullptr;
    const auto available = [&] {
        for (auto f : demand) {
            job = p.find(f);
            if (job && job->ready) {
                return true;
            }
        }
        return false;
    };
    if (available()) {
        ++stats.ready;
    } else {
        const auto start = Timer::now();
        p.wake.wait(lock, available);
        stats.waitMs += elapsed(start);
    }
    frame = job->frame;
    stats.readMs += job->readMs;
    stats.decodeMs += job->decodeMs;
    count = Wire5::get(p.reader->index.data() + frame * Wire5::entryBytes + 16);
    data.swap(job->data);
    const auto error = job->error;
    job->ready = false;
    job->frame = UINT32_MAX;
    p.queue.erase(std::remove(p.queue.begin(), p.queue.end(), frame), p.queue.end());
    p.wake.notify_all();
    return error;
}

const char* openStream(std::ifstream& file, Asset& asset, Wire5::Header header, uint64_t length) {
    const auto* h = header.data();
    asset.edge = Wire5::get(h + 8);
    asset.frames = Wire5::get(h + 12);
    asset.crc = Wire5::get(h + 16);
    asset.kind = Wire5::get(h + 20);
    const auto flags = Wire5::get(h + 24);
    asset.format = flags & 65535u;
    asset.loop = (flags >> 16) == 1;
    const auto n = Wire5::get(h + 28);
    if ((asset.kind != 8 && asset.kind != 9) || asset.format != 2 || (flags >> 16) > 1 ||
        asset.edge < 8 || asset.edge > 512 || asset.edge % 8 ||
        asset.frames < 2 || asset.frames > Wire5::maxFrames || !n || n > 16384) {
        return "vfx_asset_dimensions";
    }
    auto reader = std::make_shared<StreamReader>();
    reader->frameBytes = size_t(asset.edge) * asset.edge * 8;
    auto& index = reader->index;
    index.resize(asset.frames * Wire5::entryBytes);
    std::string meta(n, '\0');
    if (!file.read(meta.data(), n) ||
        !file.read(reinterpret_cast<char*>(index.data()), index.size()) ||
        Wire5::checksum(header, meta, index) != asset.crc) {
        return "vfx_stream_index_crc";
    }
    auto& doc = asset.metadata;
    doc = nlohmann::json::parse(meta, nullptr, false);
    if (!doc.is_object() || doc["kind"] != (asset.kind == 8 ? "liquid" : "dem") ||
        doc["codec"] != "blosc-lz4" || !doc["recipe"].is_object() ||
        !doc["duration_s"].is_number()) {
        return "vfx_asset_metadata";
    }
    asset.duration = doc["duration_s"].get<float>();
    if (!std::isfinite(asset.duration) || asset.duration <= 0 || asset.duration > 600) {
        return "vfx_asset_duration";
    }
    uint64_t cursor = header.size() + meta.size() + index.size();
    for (size_t i = 0; i < index.size(); i += Wire5::entryBytes) {
        const auto* row = index.data() + i;
        const auto packed = Wire5::get(row + 8);
        const auto count = Wire5::get(row + 16);
        if (Wire5::offset(row) != cursor || packed < BLOSC_MIN_HEADER_LENGTH ||
            packed > reader->frameBytes + BLOSC_MAX_OVERHEAD || !count ||
            count > reader->frameBytes / 16 || cursor + packed > length) {
            return "vfx_stream_index";
        }
        cursor += packed;
        asset.packedBytes += packed;
    }
    if (cursor != length) {
        return "vfx_asset_size";
    }
    reader->file = std::move(file);
    asset.stream = std::move(reader);
    return nullptr;
}

const char* readStreamFrame(const Asset& asset, uint32_t frame, std::vector<uint8_t>& data,
                            uint32_t& count) {
    if (!asset.stream || frame >= asset.frames) {
        return "vfx_stream_frame";
    }
    std::vector<uint8_t> packed;
    double ms{};
    count = Wire5::get(asset.stream->index.data() + frame * Wire5::entryBytes + 16);
    try {
        return asset.stream->decode(frame, packed, data, ms);
    } catch (...) {
        return "vfx_stream_decode_failed";
    }
}
} // namespace Game::TransientVfx
