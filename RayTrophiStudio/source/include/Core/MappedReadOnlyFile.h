#pragma once

#include <cstddef>
#include <filesystem>

namespace RayTrophi::Core {

// Cross-platform read-only memory-mapped file (Windows CreateFileMapping / POSIX mmap).
// Avoids allocating and zero-filling hundreds of megabytes when opening large .rtp.bin
// sidecars, while enabling zero-copy views for geometry, textures, and animation blobs.
class MappedReadOnlyFile {
public:
    MappedReadOnlyFile() = default;
    ~MappedReadOnlyFile();

    MappedReadOnlyFile(const MappedReadOnlyFile&) = delete;
    MappedReadOnlyFile& operator=(const MappedReadOnlyFile&) = delete;

    MappedReadOnlyFile(MappedReadOnlyFile&& other) noexcept;
    MappedReadOnlyFile& operator=(MappedReadOnlyFile&& other) noexcept;

    // Maps the entire file read-only. Returns false for empty files or OS errors
    // (caller can cleanly fall back to stream-based reading).
    bool open(const std::filesystem::path& path);

    void close() noexcept;

    bool isOpen() const noexcept { return data_ != nullptr && size_ > 0; }
    const char* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }

private:
    const char* data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    void* file_handle_ = nullptr;
    void* mapping_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

} // namespace RayTrophi::Core
