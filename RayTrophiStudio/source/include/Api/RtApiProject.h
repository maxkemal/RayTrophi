#pragma once
/*
* RtApiProject.h - rtapi facade, project and timeline.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"

#include <cstdint>
#include <optional>
#include <string>

namespace rtapi {

// ---------------------------------------------------------------------------
// Project and timeline. Project loading is synchronous and clears selection +
// undo history because commands from the previous scene must never survive.
// Passing an empty path to saveProject() saves to the current project path.
// setFrame() schedules normal TimelineWidget evaluation in the same UI frame.
// ---------------------------------------------------------------------------
std::string currentProjectPath();
Result saveProject(const std::string& filepath = {});

// Writes a separate PC Player package with eligible DDS textures embedded.
// The source project's path and modified state remain unchanged.
Result savePlayerProject(const std::string& filepath, bool overwrite = false);
// The menu submits the same export against a snapshot of the saved files.
Result beginPlayerProjectSave(const std::string& filepath);
bool playerProjectSaveRunning();
std::optional<Result> pollPlayerProjectSave();

// Incremental BC texture bake. The service reuses validated entries and reports
// progress without exposing its worker-thread implementation to IPC callers.
struct TextureBakeStatus {
    bool running = false;
    int done = 0;
    int total = 0;
    int reused = 0;
    int migrated = 0;
    int built = 0;
    int failed = 0;
    bool project_changed = false;
    bool locked = false;

    template<class Dictionary>
    Dictionary asDictionary() const {
        Dictionary output;
        output["running"] = running;
        output["done"] = done;
        output["total"] = total;
        output["reused"] = reused;
        output["migrated"] = migrated;
        output["built"] = built;
        output["failed"] = failed;
        output["project_changed"] = project_changed;
        output["locked"] = locked;
        return output;
    }
};
Result textureBakeStart();
Result textureBakeStatus(TextureBakeStatus& out);

// Autosave. Ayar, geri yukleme yolu ve Hub dugmesi vardi; dosyayi YAZAN
// kimse yoktu (2026-09-16). Status yalnizca ayari degil SONUCU raporlar:
// write_count 0 iken skipped_unmodified buyuyorsa arizali olan autosave
// degil, `is_modified` bayragidir.
struct AutosaveStatus {
    bool enabled = false;
    int interval_sec = 0;
    std::string path;
    bool file_exists = false;
    uint64_t file_bytes = 0;
    double seconds_since_last_write = -1.0;
    double seconds_until_next = -1.0;
    double last_write_ms = 0.0;
    std::string last_reason;
    bool last_ok = false;
    std::string last_error;
    uint64_t write_count = 0;
    uint64_t skipped_unmodified = 0;
    bool scene_is_modified = false;
    bool writing = false;        // an interval write is running in the background
};
Result autosaveNow(const std::string& reason, AutosaveStatus& out);
Result autosaveStatus(AutosaveStatus& out);
// Persisted autosave preferences. Unset fields are left alone; an interval
// outside [30, 86400] s is rejected, not clamped. Returns the new status.
Result setAutosaveSettings(std::optional<bool> enabled, std::optional<int> interval_sec,
                           AutosaveStatus& out);

// OptiX birikim aleti. "Sayac ilerliyor ama goruntu birikmiyor" sorusunu
// cevaplar: wipe_count, accumulated_samples'tan BAGIMSIZ sayilir, cunku
// cozunurluk dalinda tampon sifirlanirken sayac sifirlanmaz -- yani ikisi
// birbirini yalanlar ve hangisinin dogru oldugu ancak silinmeyi sayarak bilinir.
struct OptixAccumStatus {
    bool available = false;         // OptiX backend etkin degilse false
    int accumulated_samples = 0;
    uint64_t wipe_count = 0;        // tampon kac kez sifirlandi
    uint64_t wipe_resolution = 0;   // bunlarin kaci cozunurluk degisimi yuzunden
    uint64_t wipe_camera = 0;       // kamera degisimi dali (AYRI mekanizma: memset)
    int last_wipe_from[2]{0, 0};
    int last_wipe_to[2]{0, 0};
    // Birikim tamponunun KENDISINDEN okunan ornek sayisi (.w). Host sayaci
    // ile bunun ayrismasi arizanin ta kendisidir: sayac 35 derken buffer_w 1
    // ise birikim yazilmiyor demektir.
    bool  buffer_w_read = false;
    float buffer_w_mean = -1.0f;
    float buffer_w_max = -1.0f;
    float buffer_w_center = -1.0f;
    bool  adaptive_sampling = false;
    int   min_samples = 0;
    float variance_threshold = 0.0f;
    int   samples_per_pixel = 0;
    // Cekirdegin son launch'ta "gecmis ornek yok" gordugu piksel sayisi.
    // Host tarafindaki her okuma, olcmeye calistigi bellegin aynisini kullanir;
    // bu alan o kor noktayi kapatir.
    unsigned int prev_zero_pixels = 0;
    // Aletin KENDISINI dogrulamak icin: okunan bolge ile cizilen bolge.
    // Ayrisiyorlarsa buffer_w_* degerleri yanlis yeri olcuyordur.
    int read_w = 0, read_h = 0, image_w = 0, image_h = 0;
    // resetBuffers() cagri sayisi ve setRenderParams kapisini ACAN alan.
    // Ikisi birlikte okunur: kapi her kare aciliyorsa neden buradadir.
    uint64_t reset_buffers_calls = 0;
    uint64_t set_render_params_calls = 0;
    std::string set_render_params_reason;
    // ★ 719 YAPISKANDIR: baglam bozulunca her cagri onu dondurur, yani hatanin
    //   raporlandigi satir kokeni GOSTERMEZ. Bu iki alan ilk gorulen hatayi ve
    //   nerede gorunduğunu tutar.
    int first_cuda_error = 0;
    std::string first_cuda_error_site;
};
Result optixAccumStatus(OptixAccumStatus& out);

// TDR / cihaz kaybi kurtarma aleti. `viewport_alive` bir POINTER kontrolu
// degildir tek basina yeterli degildir -- rebuild_pending ile birlikte okunur.
struct ViewportRecoveryStatus {
    bool viewport_alive = false;      // g_viewport_backend != nullptr
    bool rebuild_pending = false;     // cihaz kaybindan sonra yeniden kurulmayi bekliyor
    int  device_lost_count = 0;       // oturum boyunca kac kez cihaz kaybedildi
    int  rebuild_attempts = 0;        // kac kez yeniden kurmayi denedik
    double gate_remaining_ms = 0.0;   // >0 ise surucunun sifirlanmasini bekliyoruz
    int  consecutive_losses = 0;      // ART ARDA kayip -- dongu gostergesi
    bool given_up = false;            // butce doldu, otomatik kurtarma durdu
    int  max_streak = 0;              // butce degeri
};
Result viewportRecoveryStatus(ViewportRecoveryStatus& out);
// "Biraktim" durumunu temizler ve bir deneme daha planlar. TDR'yi ureten is
// sahnede duruyorsa bu yeni bir surucu sifirlamasi demektir -- o yuzden
// otomatik degil, ISTEK uzerine.
Result viewportRetryDeviceRecovery();
Result openProject(const std::string& filepath);
int currentFrame();
Result setFrame(int frame);
// Authored timeline range [start_frame, end_frame] (saved with the project).
// setFrame refuses frames outside it rather than silently clamping.
Result setTimelineRange(int start_frame, int end_frame);

} // namespace rtapi
