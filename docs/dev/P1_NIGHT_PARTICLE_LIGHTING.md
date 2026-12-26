# P1 — Gece parlak tanecikler (teşhis notu)

> **Durum:** **REFERANS 2026-12-23** — Yaşayan Dünya §4.0.9 **P1**. Yalnız teşhis; kod değişikliği yapılmadı.

## Kök neden

CPU ışıklı yağmur, kar ve duman billboard levhaları gece gökyüzünün güneş→ay ışık devrini (`m_cachedLights`) görmüyor; bunun yerine yazarın sahne ışığı listesini (`scene.lights`) okuyor:

- **`RayTrophiStudio/source/src/UI/ParticleBillboardBuilder.cpp:105–126` (`litLightsFor`)**
  - Satır `107`: `for (const auto &light : scene.lights)` — doğrudan sahnedeki yazar ışıklarını dolaşır (gece bile gündüz güneşini içerir).
  - Satır `114`: `if (light->type() == LightType::Directional)` — yönlü güneşi `1e4 m` uzakta `color * intensity * 1e8` noktasal ışık olarak paketler.
  - Satır `386`: `const LitLights lights = litLightsFor(scene);` — en güçlü 8 ışığı (`kLitMaxLights = 8`) LUT'a yazar.

## Studio ve Player yolları (aynı ortak hata)

- **Studio:** `src/UI/scene_ui_gizmos.cpp:1014` → `AppRuntime::uploadParticleBillboards(*vpb, ctx.scene, ...)` → `src/Core/VulkanSceneSync.cpp:298` → `ParticleBillboardBuilder::build(scene, viewport_device, upload)`.
- **Player:** `src/Core/RuntimeSceneViewer.cpp:1037` → `uploadParticleBillboards(*vulkan, scene, false)` → `src/Core/VulkanSceneSync.cpp:298` → `ParticleBillboardBuilder::build(scene, viewport_device, upload)`.

Diğer sistemlerle karşılaştırma (doğru yolu kullananlar):
- `src/Backend/VulkanCloudScenePass.cpp:116` (`selectSnowLights(m_cachedLights, ...)`) — **`m_cachedLights`** kullanıyor (doğru).
- `src/Backend/VulkanViewportBackend.cpp:5912, 6709` (`TransientVfxRaster::record(..., m_cachedLights)`) — **`m_cachedLights`** kullanıyor (doğru).

## `m_cachedLights` ile değişmesi yeter mi?

- **Büyük ölçüde evet**, ama üç küçük şartla:
  1. **`ParticleBillboardBuilder::build` imzası / çağrı yeri:** `litLightsFor` şu an yalnızca `const SceneData&` alıyor; `VulkanBackendAdapter::m_cachedLights`'a erişemiyor. `VulkanSceneSync.cpp:298` noktasında etkin ışık listesini (`m_cachedLights`) parametre olarak geçmek hem Studio hem Player yolunu tek seferde düzeltir.
  2. **Boş ışık listesi yedeği (`ParticleBillboardBuilder.cpp:126–128`):** `out.lights.empty()` olduğunda üst-önden yumuşak yedek anahtar ışık ekliyor. Aysız gecede `m_cachedLights` bilinçli olarak boş geldiğinde bu yedek yağmur/karı yine parlatır; gece durumunda sıfır ışık korunmalıdır.
  3. **Ayrı VFX güneş yönü (`src/Game/TransientVfx.cpp:349–359`, `skyDirection`):** `followSun` kullanan transient VFX klipleri `rtapi::getWorld(sky)` üzerinden Nishita güneş yönünü okuyor (`sun_intensity <= 0` iken `{0, 0.8, 0.6}` yedeğine düşüyor). Ay ışığı takibi gerekiyorsa bu kaynak da `currentNight` ile beslenmelidir.
