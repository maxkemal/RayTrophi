#pragma once
/*
* RtApiCamera.h - rtapi facade, scene camera and viewport camera navigation.
* One of the domain slices RtApi.h was split into (docs/dev/RTAPI_HEADER_SPLIT.md):
* include only the slices you use; add new capabilities to their own slice, never
* to a catch-all header. Rules for every function: see Api/RtApiCore.h.
*/
#include "Api/RtApiResult.h"
#include "Vec3.h"

#include <string>
#include <vector>

namespace rtapi {

// ---------------------------------------------------------------------------
// Camera (Faz 5.1a). Operates on the scene's active camera. position=lookfrom,
// target=lookat, fov in vertical degrees, aperture drives depth-of-field.
// Not undoable (camera is treated like viewport navigation); each setter marks
// the camera dirty, resets accumulation, and requests a render.
// ---------------------------------------------------------------------------
struct CameraState {
    Vec3 position;
    Vec3 target;
    Vec3 up;
    float fov = 45.0f;
    float focus_distance = 10.0f;
    // ★★ DoF diyaframi. Pozlamayi ETKILEMEZ -- fiziksel bir kamerada ederdi,
    //   burada etmiyor cunku bu alan yillardir yalnizca lens yaricapini
    //   suruyor ve anlamini degistirmek her mevcut sahnenin gorunumunu
    //   sessizce degistirirdi. Pozlamanin f-sayisi ayri: exposure_f_number.
    float aperture = 0.0f;

    // ★★★★ AYRI BIR OLGU: lens diski ORNEKLENIYOR mu (2026-09-06 II).
    //   `aperture == 0` yillarca hem "aciklik" hem "kapali" demekti; f-stop
    //   kadrani aciklaga baglaninca o sentinel'e geri donmenin yolu kalmadi.
    //   Artik `aperture` her zaman fiziksel aciklik, `depth_of_field` ise
    //   anahtar. ★★ Bulanikligin gercek olcusu `effective_lens_radius`:
    //   anahtar kapaliysa 0 doner, aciklik degeri KORUNUR. Bir ajanin
    //   "bulaniklik olacak mi" sorusuna cevap veren alan budur, `aperture`
    //   degil.
    bool  depth_of_field = false;
    float effective_lens_radius = 0.0f;

    // Radial lens distortion k applied to primary rays (Vulkan RT, OptiX, CPU;
    // RayFusion raster does NOT apply it). |k| <= 0.001 is not applied.
    // auto_lens: Cinema-mode Auto Lens Characteristics owns k (and CA,
    // vignetting); setCameraLensDistortion refuses while it is active.
    float lens_distortion = 0.0f;
    bool  auto_lens = false;

    // ── Fiziksel pozlama (MEVCUT model, preset tabanli) ────────────────────
    // ★★★ Bu alanlar yeni bir model DEGIL: motorun yillardir kullandigi
    //   ISO/enstantane/f-stop preset zincirini disari acar. Carpan GORELIDIR
    //   (`current_val / baseline_val`), mutlak fotometrik formul degil -- bu
    //   motorda isik siddeti keyfi birimde ve mutlak formul her sahneyi
    //   karartirdi. Tek tanim: Camera::exposureFactor().
    //
    // ★★★★ ONCELIK SIRASININ SAHIBI ARTIK POST ZINCIRIDIR (2026-09-06).
    //   Kadranlarin okunup okunmadigina `post.get_exposure`in `mode` alani
    //   karar verir: "physical" ise ISO/enstantane/f-stop OKUNUR, "manual" ve
    //   "auto_histogram" modlarinda HIC okunmaz ve kamera terimi 1.0'dir.
    //   ★★ Asagidaki iki bayrak MIRASTIR: `rtpost::syncDisplay` physical modda
    //   ikisini de zorlar, yani realtime/Rendered goruntusunu DEGISTIRMEZLER.
    //   Hala CPU render dongusu ve OptiX yolu tarafindan okunuyorlar -- onlari
    //   ayni kapiya baglamak ayri bir parti (bkz. docs/dev/NEXT_BUILD_CHECKS).
    //   Kadran cevirmeden once modu ayarla: post.configure_exposure {mode}.
    bool  auto_exposure = true;
    bool  use_physical_exposure = false;
    int   iso_preset_index = 1;
    int   shutter_preset_index = 1;
    int   fstop_preset_index = 4;
    float ev_compensation = 0.0f;
    // Cozulmus preset degerleri + uygulanan carpan. ★ AYAR DEGIL SONUCTUR:
    // bir ajanin kadranin gercekten ise yaradigini gorebilmesi icin doner.
    // ★★★ `exposure_factor` UYGULANAN degerdir (`g_display_post.camera_exposure`),
    // kameranin kendi hesabi degil: mod physical degilse 1.0 doner. "Ayarladim
    // ama sayi kimildamadi" cevabi budur, ve dogru cevaptir.
    float iso_value = 100.0f;
    float shutter_seconds = 0.004f;
    float f_number = 2.8f;
    float exposure_factor = 1.0f;
};

Result getCamera(CameraState& out);
Result setCameraPosition(const Vec3& position);
Result setCameraTarget(const Vec3& target);
Result setCameraFov(float fov);
Result setCameraFocusDistance(float focus_distance);
Result setCameraAperture(float aperture);
// k in [-0.5, 0.5]: negative = barrel, positive = pincushion. Rejected (not
// clamped) outside the range, and while Cinema auto lens owns the value.
Result setCameraLensDistortion(float k);
// ★ Anahtar aciklaga DOKUNMAZ: kapatip acmak eski bulanikligi geri getirir.
Result setCameraDepthOfField(bool enabled);

// Fiziksel pozlama. ★★ `auto_exposure` acikken diger uc kadran OKUNMAZ;
// setCameraAutoExposure(false) + setCameraUsePhysicalExposure(true) yapilmadan
// ISO/enstantane/diyafram degistirmek goruntuye DOKUNMAZ. Bu bir ariza degil,
// modelin oncelik sirasi -- ve tam bu yuzden `camera.get` cozulmus degerleri ve
// uygulanan carpani da dondurur.
Result setCameraAutoExposure(bool enabled);
Result setCameraUsePhysicalExposure(bool enabled);
Result setCameraIsoPreset(int index);
Result setCameraShutterPreset(int index);
Result setCameraFStopPreset(int index);
Result setCameraEvCompensation(float ev);
// ---------------------------------------------------------------------------
// Viewport camera NAVIGATION (Api/RtApiCameraNav.cpp).
//
// ★★★ These are the gestures the mouse and numpad drive, exposed as values so
//   they can be tested. They were panel-only until 2026-09-23, which made the
//   bug they were built for structurally invisible: the orbit pivot and the
//   lens focal plane were the same number, so focusing near collapsed the
//   navigation radius and the viewport stopped responding to pan and dolly --
//   no error, no log, and nothing a screenshot could show.
//
// ★★★★★ THE PIVOT IS DERIVED, NOT STORED. In "selection" mode it is recomputed
//   from the current selection at the start of every gesture, so it cannot go
//   stale and it follows an animated object for free. In "free" mode the
//   navigation anchor is the camera's own target, as before.
// ---------------------------------------------------------------------------
struct CameraPivotState {
    std::string mode;             // "free" | "selection"
    bool  locked = false;         // an anchor is armed (selection mode with a selection)
    Vec3  pivot;                  // the anchor navigation actually turns around
    // ★★★ nav_distance and focus_distance are SEPARATE FACTS and this pairing is
    //   the measurement that proves it. One is the orbit radius, the other is
    //   the lens focal plane. Moving the focus ring must not move nav_distance.
    float nav_distance = 10.0f;
    float focus_distance = 10.0f;
    bool  orthographic = false;
    float ortho_height = 10.0f;
    std::string selection_name;   // empty when nothing is selected
};

// ★★★★★ WHICH CAMERA ARE WE BOUND TO. Added 2026-09-24 as an INSTRUMENT, before
//   hunting the bug it exists to measure: the raster viewport does not refresh
//   when the default scene's camera is translated, but it does after a project
//   open / scene import / File>New. Those three are exactly the paths that
//   REGISTER the camera (`SceneData::setActiveCamera` → `cameras` + `camera`).
//   ★★★ Until this call existed the question "is the active camera actually in
//   the camera list" had no answer, and three separate root-cause guesses were
//   made about a thing nobody could measure. All three were wrong. Add the
//   instrument first; then look.
struct CameraInfo {
    int index = -1;
    std::string name;             // Camera::nodeName, empty when unnamed
    Vec3 position;
    Vec3 target;
    float fov = 45.0f;
    bool active = false;          // same object as SceneData::camera (pointer identity)
};

struct CameraListState {
    int count = 0;                // scene.cameras.size()
    int active_index = 0;         // scene.active_camera_index
    bool has_active_camera = false;   // scene.camera != nullptr
    // ★★★ THE MEASUREMENT. True when an active camera exists but is NOT in the
    //   registry — the scene is being driven through a camera nothing else
    //   knows about. A consumer that resolves the view through `cameras`
    //   (rather than through `camera`) would silently follow a different
    //   object, which is exactly "the viewport does not follow my camera".
    bool active_is_orphan = false;
    // active_index points past the end of `cameras`. Separate from orphan on
    // purpose: an empty registry and a stale index are different faults and
    // collapsing them would hide whichever is not being looked for.
    bool active_index_out_of_range = false;
    std::vector<CameraInfo> cameras;
};

Result listCameras(CameraListState& out);

Result getCameraPivot(CameraPivotState& out);
// "free" disarms the anchor; "selection" locks it to the selection's bounds centre.
Result setCameraPivotMode(const std::string& mode);
// Re-derive the anchor from the current selection. Cheap and idempotent; the
// mouse/numpad handlers call it at the start of each gesture. A no-op in free mode.
Result refreshPivotFromSelection();

// Orbit around the pivot: world-Y yaw, camera-right pitch, in degrees.
Result orbitCamera(float yaw_degrees, float pitch_degrees);
// Distance MULTIPLIER toward the pivot (0.5 = half as far, 2.0 = twice as far).
// ★ Does not touch focus_distance: dollying is not refocusing.
Result dollyCamera(float factor);
// Slide the camera in world units along its own right/up axes. The pivot rides
// along, so a pan does not break the lock or change pan speed mid-gesture.
Result panCamera(float right, float up);
// Frame the selection's bounding sphere. lock_pivot also switches to "selection".
Result frameSelected(bool lock_pivot);

} // namespace rtapi
