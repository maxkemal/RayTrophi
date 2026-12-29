// Included inside VulkanRT by VulkanRTPipelineBuild.cpp. A VkPipeline is
// device-local. Only immutable SPIR-V and a driver cache cross the process
// boundary. The long, non-cancellable driver call never owns Studio's device.
namespace {
namespace fsrt = std::filesystem;

bool useLinkedPipeline() {
#ifdef RT_PLAYER
    return false;
#else
    return !envEquals("RT_VK_PIPELINE_LIBRARIES", "0");
#endif
}

bool automaticPipeline() {
    return useLinkedPipeline() && !envEquals("RT_VK_PIPELINE_LIBRARIES", "1");
}

struct OptimizerOutput {
    fsrt::path file;
    std::atomic<bool> cancel{false};
    ~OptimizerOutput() {
        if (file.empty()) return;
        std::error_code ec;
        fsrt::remove(file, ec);
        fsrt::remove(cacheShaderStamp(file), ec);
        auto tmp = file;
        tmp += ".tmp";
        fsrt::remove(tmp, ec);
    }
    bool publish(const fsrt::path& target, uint64_t hash) {
        if (file.empty() || cancel.load()) return false;
        uint64_t saved = 0;
        std::ifstream(cacheShaderStamp(file)) >> std::hex >> saved;
        if (saved != hash) return false;
        std::error_code ec;
        // A missing stamp is a miss, never associate the old stamp with new data.
        fsrt::remove(cacheShaderStamp(target), ec);
        if (ec) return false;
        fsrt::rename(file, target, ec);
        if (ec) return false;
        fsrt::rename(cacheShaderStamp(file), cacheShaderStamp(target), ec);
        return !ec;
    }
};

#if defined(_WIN32) && !defined(RT_PLAYER)
using ShaderSet = VulkanDevice::RTPipelineShaderSet;
using Words = std::vector<uint32_t>;
constexpr Words ShaderSet::* stagesToCopy[] = {
    &ShaderSet::raygen, &ShaderSet::miss, &ShaderSet::closestHit, &ShaderSet::anyHit,
    &ShaderSet::volumeClosestHit, &ShaderSet::volumeIntersection, &ShaderSet::volumeSurfaceClosestHit,
    &ShaderSet::hairClosestHit, &ShaderSet::hairIntersection, &ShaderSet::hairAnyHit,
    &ShaderSet::shadowMiss, &ShaderSet::sphereIntersection, &ShaderSet::photonRaygen,
    &ShaderSet::cloudCallable
};
constexpr size_t maxWords = 64u * 1024u * 1024u;
struct WinHandle {
    HANDLE value = nullptr;
    ~WinHandle() {
        if (value) CloseHandle(value);
    }
};
struct MappedWords {
    void* data;
    ~MappedWords() {
        if (data) UnmapViewOfFile(data);
    }
};
fsrt::path workerCache(fsrt::path path, DWORD pid) {
    path += ".worker-" + std::to_string(pid);
    return path;
}

bool compileIsolated(const ShaderSet& shaders, const fsrt::path& target, OptimizerOutput& out) {
    size_t count = 0;
    for (auto member : stagesToCopy) count += 1 + (shaders.*member).size();
    if (count > maxWords || target.empty() || out.cancel.load()) return false;
    const auto bytes = static_cast<DWORD>(count * sizeof(uint32_t));
    WinHandle mapping{CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, bytes, nullptr)};
    if (!mapping.value) return false;
    MappedWords view{MapViewOfFile(mapping.value, FILE_MAP_WRITE, 0, 0, bytes)};
    if (!view.data) return false;
    auto* dst = static_cast<uint32_t*>(view.data);
    for (auto member : stagesToCopy) {
        const auto& words = shaders.*member;
        *dst++ = static_cast<uint32_t>(words.size());
        dst = std::copy(words.begin(), words.end(), dst);
    }

    WinHandle group{CreateJobObjectW(nullptr, nullptr)};
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!group.value || !SetInformationJobObject(group.value, JobObjectExtendedLimitInformation,
                                                &limits, sizeof(limits))) return false;

    // Restrict inheritance to a read-only anonymous mapping. Do not inherit
    // Studio's windows, IPC handles or other workers' job handles.
    WinHandle input;
    if (!DuplicateHandle(GetCurrentProcess(), mapping.value, GetCurrentProcess(), &input.value,
                         FILE_MAP_READ, TRUE, 0)) return false;
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<unsigned char> storage(size);
    auto* list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(storage.data());
    if (!InitializeProcThreadAttributeList(list, 1, 0, &size)) return false;
    struct AttributeCleanup {
        LPPROC_THREAD_ATTRIBUTE_LIST list;
        ~AttributeCleanup() { DeleteProcThreadAttributeList(list); }
    } cleanup{list};
    if (!UpdateProcThreadAttribute(list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                   &input.value, sizeof(HANDLE), nullptr, nullptr)) return false;
    std::wstring exe(32768, L'\0');
    const DWORD len = GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
    if (!len || len >= exe.size()) return false;
    exe.resize(len);
    std::wstring cmd = L"\"" + exe + L"\" --rt-cache-worker " +
        std::to_wstring(reinterpret_cast<uintptr_t>(input.value)) + L" " + std::to_wstring(count);
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.lpAttributeList = list;
    PROCESS_INFORMATION info{};
    constexpr DWORD flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS |
                            EXTENDED_STARTUPINFO_PRESENT;
    if (!CreateProcessW(exe.c_str(), cmd.data(), nullptr, nullptr, TRUE, flags, nullptr,
                        nullptr, &startup.StartupInfo, &info)) return false;
    WinHandle process{info.hProcess};
    WinHandle mainThread{info.hThread};
    if (!AssignProcessToJobObject(group.value, process.value)) {
        TerminateProcess(process.value, 1); // Still suspended, never entered user code.
        return false;
    }
    out.file = workerCache(target, info.dwProcessId);
    if (ResumeThread(mainThread.value) == DWORD(-1)) return false;
    while (!out.cancel.load()) {
        DWORD wait = WaitForSingleObject(process.value, 25);
        if (wait == WAIT_TIMEOUT) continue;
        DWORD exitCode = 1;
        return wait == WAIT_OBJECT_0 && GetExitCodeProcess(process.value, &exitCode) &&
               exitCode == 0;
    }
    return false; // Closing the job kills only this private compiler process.
}

bool importOptimizerCache(VkPhysicalDevice gpu, VkDevice device, const OptimizerOutput& output,
                          uint64_t hash, VkPipelineCache& cache) {
    uint64_t saved = 0;
    std::ifstream(cacheShaderStamp(output.file)) >> std::hex >> saved;
    if (saved != hash) return false;
    std::ifstream in(output.file, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = in.tellg();
    if (bytes <= 0 || output.cancel.load()) return false;
    std::vector<char> data(static_cast<size_t>(bytes));
    in.seekg(0);
    if (!in.read(data.data(), bytes) || output.cancel.load()) return false;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(gpu, &props);
    if (!validateCacheBlob(data, props).empty()) return false;
    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = data.size();
    info.pInitialData = data.data();
    return vkCreatePipelineCache(device, &info, nullptr, &cache) == VK_SUCCESS;
}
#endif
} // namespace

int runRTOptimizerIfRequested(int argc, char** argv) {
    if (argc < 2 || std::strcmp(argv[1], "--rt-cache-worker") != 0) return -1;
#if defined(_WIN32) && !defined(RT_PLAYER)
    if (argc != 4) return 2;
    WinHandle input{reinterpret_cast<HANDLE>(std::strtoull(argv[2], nullptr, 10))};
    const size_t count = std::strtoull(argv[3], nullptr, 10);
    if (!count || count > maxWords || !input.value) return 2;
    MappedWords view{MapViewOfFile(input.value, FILE_MAP_READ, 0, 0, count * sizeof(uint32_t))};
    if (!view.data) return 2;
    const auto* pos = static_cast<const uint32_t*>(view.data);
    const auto* end = pos + count;
    ShaderSet shaders;
    for (auto member : stagesToCopy) {
        if (pos == end) return 2;
        const size_t n = *pos++;
        if (n > static_cast<size_t>(end - pos)) return 2;
        (shaders.*member).assign(pos, pos + n);
        pos += n;
    }
    if (pos != end || _putenv_s("RT_VK_PIPELINE_LIBRARIES", "0") != 0) return 2;
    auto device = std::make_unique<VulkanDevice>();
    if (!device->initialize(true, false) || !device->hasHardwareRT()) return 3;
    auto& path = device->m_rtBuildStatus.cachePath;
    if (path.empty()) return 3;
    path = pathToUtf8(workerCache(utf8ToPath(path), GetCurrentProcessId()));
    if (device->requestRTPipelineBuild(std::move(shaders)) !=
        Backend::RTPipelineStatus::State::Compiling) return 4;
    return device->pollRTPipelineBuild(true) ? 0 : 5;
#else
    return 2;
#endif
}
