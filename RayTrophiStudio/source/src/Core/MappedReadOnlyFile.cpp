#include "Core/MappedReadOnlyFile.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace RayTrophi::Core {

MappedReadOnlyFile::~MappedReadOnlyFile() {
    close();
}

MappedReadOnlyFile::MappedReadOnlyFile(MappedReadOnlyFile&& other) noexcept
    : data_(other.data_),
      size_(other.size_)
#ifdef _WIN32
      ,
      file_handle_(other.file_handle_),
      mapping_handle_(other.mapping_handle_)
#else
      ,
      fd_(other.fd_)
#endif
{
    other.data_ = nullptr;
    other.size_ = 0;
#ifdef _WIN32
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    other.fd_ = -1;
#endif
}

MappedReadOnlyFile& MappedReadOnlyFile::operator=(MappedReadOnlyFile&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    close();
    data_ = other.data_;
    size_ = other.size_;
#ifdef _WIN32
    file_handle_ = other.file_handle_;
    mapping_handle_ = other.mapping_handle_;
    other.file_handle_ = nullptr;
    other.mapping_handle_ = nullptr;
#else
    fd_ = other.fd_;
    other.fd_ = -1;
#endif
    other.data_ = nullptr;
    other.size_ = 0;
    return *this;
}

bool MappedReadOnlyFile::open(const std::filesystem::path& path) {
    close();

#ifdef _WIN32
    HANDLE file = ::CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        return false;
    }

    LARGE_INTEGER file_size{};
    if (!::GetFileSizeEx(file, &file_size) || file_size.QuadPart <= 0) {
        ::CloseHandle(file);
        return false;
    }

    HANDLE mapping = ::CreateFileMappingW(
        file,
        nullptr,
        PAGE_READONLY,
        0,
        0,
        nullptr);
    if (!mapping) {
        ::CloseHandle(file);
        return false;
    }

    void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        ::CloseHandle(mapping);
        ::CloseHandle(file);
        return false;
    }

    file_handle_ = file;
    mapping_handle_ = mapping;
    data_ = static_cast<const char*>(view);
    size_ = static_cast<size_t>(file_size.QuadPart);
    return true;
#else
    const std::string path_str = path.string();
    const int fd = ::open(path_str.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        return false;
    }

    const size_t file_size = static_cast<size_t>(st.st_size);
    void* view = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        return false;
    }

    (void)::madvise(view, file_size, MADV_SEQUENTIAL);
    fd_ = fd;
    data_ = static_cast<const char*>(view);
    size_ = file_size;
    return true;
#endif
}

void MappedReadOnlyFile::close() noexcept {
#ifdef _WIN32
    if (data_ != nullptr) {
        ::UnmapViewOfFile(data_);
        data_ = nullptr;
    }
    if (mapping_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
    }
    if (file_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (data_ != nullptr && size_ > 0) {
        ::munmap(const_cast<char*>(data_), size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
#endif
    size_ = 0;
}

} // namespace RayTrophi::Core
