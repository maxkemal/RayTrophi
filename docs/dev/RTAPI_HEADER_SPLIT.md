# RtApi.h bölme planı — derleme süresi

> **Durum:** AKTİF — 2026-12-14: A0+A1+A2+A4+A5 ve LTCG kapatma CANLI (Studio+Player TAM derleme 0 hata, bağlama belirgin hızlı); kalan: artımlı ölçüm, CPU A/B, A3. Yetim AssimpLoader.h/AnimatedObject.h silindi. Bir değişikliğin 331 .cpp'yi yeniden derletmesinin kaynağı ve onu ~8'e indirecek sıralı plan.

Ölçüm aracı: `python scripts/rtapi_include_map.py RayTrophiStudio/source` (her adımdan sonra
yeniden koştur; sayılar bu notun kabul ölçütü).

## 0. Ölçülen durum (2026-12-14)

| Ölçü | Değer |
|---|---|
| `RtApi.h` | 7401 satır, 73 bölüm, ~800 bildirim, 14 alt başlığı kendisi içeriyor |
| Doğrudan içeren | 204 dosya (163 .cpp + 41 .h); 82'si UI |
| **Dolaylı içeren .cpp** | **331** (Studio projesinde ~1200 .cpp var) |
| `RtApi.h`'yi içeren başlık | 58; **26 alan başlığı (`RtApiGame*.h`, `DomainCreationApi.h`…) onu YALNIZ `Result` için içeriyor** |
| Hiçbir `RtApi.h` sembolü kullanmayan içerici | 36 dosya (gereken şey ya bir alt başlık ya da hiçbir şey) |
| İçerici başına kullanılan bölüm | medyan 1; 84 dosya tek bölüm, yalnız 3 dosya ≥10 bölüm |
| En çok kullanılan bölüm | `Result` (101), Render control (35), Undo (20), Selection (18), Lifecycle (17) |
| En büyük bölümler | Fluid 1580 satır (15 kullanıcı), Particle 632 (6), Terrain 592 (6), Physics 242 (7), Scatter 258 (7) |
| Bölünmüş düzende bir bölüm değişikliği | **satır ağırlıklı ortalama ~8 dosya** (bugün 331) |
| Dağıtım dosyaları | `RtIpc.cpp` 9206, `RtPython.cpp` 8491 satır (pybind — en yavaş TU'lar), her yeni yetenekte ikisi de değişiyor |
| PCH | yok |

★ Asıl çarpan `RtApi.h`'nin büyüklüğü değil **`Result`'ın orada yaşaması**: alan başlıkları kendi
alanlarına ayrılmış olsa bile hepsi 7400 satırı geri çekiyor, yani mevcut "ayrı başlık" deseni
derleme açısından hiç işe yaramıyor.

★ Sessizce makul görünen başarısızlık: içerme zinciri kırılınca derleyici hata vermez, ta ki bir dosya
bir sembolü dolaylı yoldan almayı bırakana kadar. Her adım TAM derlemeyle kapanır ve ölçüm betiği
yeniden koşturulur — "derlendi" tek başına kabul değildir, **dolaylı erişim sayısı düşmüş olmalı.**

## 1. Adımlar (sıralı; A0+A1 tek TAM derleme)

### A0 — `Result` çekirdeğini ayır (mekanik, en büyük kazanç)
- Yeni `include/Api/RtApiResult.h`: `rtapi::Version`, `rtapi::Result` + `class UIContext;` ileri bildirimi.
  Yalnız `<string>` içerir.
- 26 alan başlığı + `PlayerCamera.h`, `PlayerGameSettings.h`, `PlayerOperator.h`,
  `RuntimeProjectHost.h`, `RtApiInternal.h`, `RtPyCommon.h`… `RtApi.h` yerine bunu içerir
  (betiğin "uses: ['Result']" / `UIContext` listesi). `ObjectInfo` kullanan tek başlık
  `RtApiObserve.h`; o A2'de sahne başlığını alır.
- "uses: []" olan başlıklardan (`PlayerBodyOverlay.h`, `MaterialCoverageUI.h`, `RtIpcLiquidEmission.h`…)
  include tamamen silinir; derleme hata verirse eksik olanı **doğru dar başlıktan** ekle.
- Kabul: dolaylı .cpp sayısı 331 → ölç (beklenti: doğrudan içerici sayısına, ~165'e yakın).

### A1 — şemsiye içermeleri sök
- `RtApi.h`'nin içerdiği 14 alt başlık (`RtApiRayFusion.h`, `RtApiRig*.h`, `RtApiDenoiser.h`,
  `RtApiUpscale.h`, `RtApiMotion.h`…) ve `Fluid/*` başlıkları oradan çıkar; kullanan dosya doğrudan içerir.
- Sembol kullanmayan 36 içericiden `RtApi.h` include'u silinir (çoğu yalnız bir alt başlığa ihtiyaç duyuyor:
  `RtIpcRayFusion.cpp` → `RtApiRayFusion.h` gibi).
- Kabul: betik "files using NO RtApi.h symbol: 0".

### A2 — `RtApi.h`'yi alan başlıklarına böl
Kümeler (bölüm kullanıcılarından; bir dosya çoğunlukla tek küme kullanıyor):

| Yeni başlık | Bölümler |
|---|---|
| `RtApiCore.h` (= eski `RtApi.h`'nin geriye kalanı) | lifecycle, main-thread dispatch, events, template open |
| `RtApiScene.h` | scene queries, visibility, transform, object lifecycle, selection, undo/redo, raycast, mesh data, lights |
| `RtApiProject.h` | project/timeline, keyframes, raw imported clips |
| `RtApiRender.h` | render control, viewport/TAA/kare zamanlamaları, material preview lighting |
| `RtApiMaterial.h` | material assets |
| `RtApiEditor.h` | editor view state (`rt.editor`) |
| `RtApiFluid.h` / `RtApiParticle.h` / `RtApiTerrain.h` / `RtApiScatter.h` / `RtApiPhysics.h` | ilgili büyük bölümler (her biri ayrı) |

- ★ Şemsiye `RtApi.h` **kalmaz** (CLAUDE.md §5: iki yol yaşatma). Kalırsa yeni yetenekler yine oraya
  eklenir ve 6 ay sonra bugüne döneriz. Kesin sınır tablosu A2 başında betiğin `per_file`
  çıktısıyla yeniden üretilir — bu tablo bir başlangıç, ölçüm değil.
- `.cpp` tarafı zaten büyük ölçüde alan dosyalarına bölünmüş (`RtApiMaterial.cpp`, `RtApiParticle.cpp`…);
  değişiklik başlık tarafında.
- Kabul: betik "expected TUs rebuilt per section edit" ≤ ~10.

### A3 — IPC ve Python dağıtımını alanlara böl
- `RtIpc.cpp` 9,2 bin satır → `RtIpc<Alan>.cpp`; desen zaten var (`dispatchGameIpc`, 82 `RtIpc*` dosyası).
  `RtIpc.cpp` yalnız zincir + ortak yardımcılar kalır.
- `RtPython.cpp` → her `def_submodule` (scene, mesh, scatter, physics, fluid, gas, matter…) kendi
  `RtPython<Alan>.cpp`'sine (`RtPythonImport.cpp` deseni). pybind TU'ları en pahalıları; paralel derlenirler.
- `gen_ipc_descriptors.py` dispatch'i birden çok dosyadan zaten okuyor mu — A3 başında kontrol et;
  okumuyorsa audit FAIL eder (iyi: bayat tablo yakalanır).
- Kabul: yeni bir yetenek eklemek yalnız kendi `RtApiX.*`, `RtIpcX.cpp`, `RtPythonX.cpp`,
  `RtIpcSecurity.cpp` ve üretilmiş tanım dosyasını derletir.

### A4 — PCH (ölçerek)
- STL + nlohmann/json + Vulkan + ImGui için ortak PCH; pybind11 için yalnız `RtPython*.cpp`'ye ayrı PCH.
- ★ `RtApi*.h` ve proje başlıkları PCH'ye **girmez**: girerse her değişiklik PCH'yi, yani her şeyi
  yeniden derletir — bütün planın tersi.
- Player projesi ve Android CMake (`player_sources.cmake`) aynı kararı almalı.

### A5 — kural + bekçi
- CLAUDE.md §1 tablosuna not: "yeni yetenek = yeni `RtApiX.h`; çekirdek başlığa ekleme yok".
- `scripts/rtapi_include_map.py` audit'e eklenir: `RtApiCore.h` satır tavanı ve "dolaylı erişim"
  sayısı eşiği aşılırsa FAIL.

## 1b. A0+A1 sonucu (2026-12-14, yazıldı — TAM derleme bekliyor)

| Ölçü | Önce | Sonra |
|---|---|---|
| `RtApi.h`'yi doğrudan içeren dosya | 204 | 115 |
| `RtApi.h`'yi çeken başlık | 58 | 22 |
| `RtApi.h`'ye dolaylı ulaşan .cpp | 331 | 225 |
| Hiç sembol kullanmayan içerici | 36 | 0 |

- `Api/RtApiResult.h`: `Result`, `Version`, `version()`, `struct UIContext;` (yalnız `<string>`, `<utility>`).
  29 başlık + 50 cpp RtApi.h yerine bunu içeriyor; 18 cpp include'u tümden sildi.
- `RtApi.h` 14 `RtApiX.h` alt başlığını artık içermiyor. Gövdesi bunların hiçbirini kullanmıyordu; yalnız
  `RayFusion::ScreenGiStatus`/`ReflectionStatus` değerle kullanılıyor → `RayFusion/ScreenGi.h` + `Reflection.h`
  doğrudan alındı. Bu sayede `json.hpp`, `Animation/Rig*`, `KinematicCollider*`, `ProbeField` artık her TU'ya gitmiyor.
- **Plandan sapma 1:** `Fluid/*` üç başlık KALDI — `MixedGpuStageStats`, `SourceSplatGeometry`, `ParticleLabelReport`
  bilgi struct'larında DEĞERLE kullanılıyor. Fluid bölümü A2'de ayrılınca onlarla birlikte gider.
- **Plandan sapma 2:** dolaylı 225, tahmin edilen ~165 değil. Kalan 22 hub başlık (`MaterialCoverageUI.h`,
  `PlayerRenderHud.h`, `MatterFogSpreadUI.h`, `PlayerBodyOverlay.h`, `RtIpcLiquidEmission.h`…) RtApi.h'yi
  gerçekten kullanıyor: içlerinde `inline` gövde var. Ölçüm betiğinin eski "uses: []" kontrolü yalnız 5 adı
  arıyordu, bu yüzden onları yanlışlıkla "silinebilir" gösterdi. A2'de dar alan başlığına geçecekler.
- Yöntem: kaldırılan her include için dosyanın eski ve yeni geçişli kümesi karşılaştırıldı; kaybolan başlıkta
  bildirilen (ileri bildirim hariç, yeni kümede başka yerde bildirilmeyen) bir sembol dosyada geçiyorsa o başlık
  doğrudan eklendi (56 dosya). Kaybolan standart başlıklar (`json.hpp` üzerinden gelen `<map>`, `<sstream>`…) ve
  makrolar ayrıca tarandı: kullanan 0 dosya.

## 1c. A2 + A4 + A5 + LTCG sonucu (2026-12-14, yazıldı — aynı TAM derleme)

**A2.** `RtApi.h` SİLİNDİ. Gövdesi 19 dilime bölündü (her satır tam bir kez; betik doğruladı):
Core 100, Scene 767, Camera 192, Material 115, World 251, Render 564, Viewport 690, SimGraph 390,
Editor 59, Perf 136, Project 120, Animation 211, Nodes 176, Scatter 275, Physics 359, Particle 650,
Fluid 1605, Terrain 710, MeshTools 244 satır. Dilimler arası tek bağımlılık Fluid → Particle (döngü yok).
Her dilim kendi kendine yeterli (`RtApiResult.h` + gereken std/proje başlıkları + ileri bildirimler).
186 dosyanın include satırı değişti; tek dosyada tek include'u değil, kullandığı dilimleri alıyor.

| Ölçü | A1 sonrası | A2 sonrası |
|---|---|---|
| Bir dilim düzenlemesinde yeniden derlenen .cpp (satır ağırlıklı ortalama) | 225 (tek başlık) | **22.6** |
| En çok ulaşılan dilim | — | Render 52, Scene 49, Core 48 |
| `RtApiResult.h` erişimi | — | 310 (Result değişmez; kabul) |

- Plandan sapma: `RtApiInternal.h` Render dilimini yalnız `renderJobActive()` satır içi gövdesi için
  çekiyordu → Render erişimi 135'ti. Fonksiyon `RtApi.cpp`'ye taşındı, `RenderJobInfo` ileri bildirildi → 52.
- Hedef "~8" tutmadı (22.6): Core/Scene/Render gerçekten geniş kullanılıyor. Sonraki daraltma A3'ün işi
  (`RtIpc.cpp`/`RtPython.cpp` her dilimi içeriyor; bölününce her alan yalnız kendi dilimini görür).
- RtApi.h'yi okuyan 7 denetim betiği doğru dilime yönlendirildi (`audit_raster_*`, `check_sparse_*`,
  `check_surface_sdf_empty`, `check_volume_light_cache_contracts`).

**A4 — PCH (yalnız STL).** `include/RtPch.h` (24 standart başlık) + `src/Core/RtPch.cpp` (Create).
x64 Debug/Release/ReleaseDev: `PrecompiledHeader=Use` + `ForcedIncludeFiles=RtPch.h`. 762 birinci parti
dosya kullanıyor; 419 dosya (254 `ExceptionHandling=Sync` — bütün pybind dosyaları dahil —, üçüncü parti
Jolt/ozz/imgui…, 4 `.c`) `NotUsing` + `RT_PCH_SKIP` (başlık gövdesi boş kalır, eski davranış).
- Plandan sapma: json / Vulkan / ImGui PCH'ye GİRMEDİ. İki farklı `json.hpp` kopyası var (aynı include
  guard → hangisinin kazandığı TU'ya göre değişir); Vulkan/ImGui öncesinde makro isteyen başlıklar.
  pybind için ayrı PCH yok: Sync dosyaları ayrı EH ayarıyla derleniyor, ölçmeden eklenmedi.
- ★ Android Player derlemesinde PCH yok: Windows'ta `<vector>` unutan dosya derlenir, Android'de kırılır.

**LTCG kapatıldı** (Release|x64, Studio + Player üreticiden): `/GL` + `/LTCG` kalktı, `/O2`, `/OPT:REF`,
`/OPT:ICF` kaldı. Bağlama artık kod üretmiyor; artımlı derlemede yalnız değişen .obj yeniden üretilir.
Bedel: modüller arası satır içi açma yok, CPU tarafında birkaç yüzde olabilir → derleme sonrası `rt.perf` A/B.

**A5.** CLAUDE.md §1 tablosu + kural paragrafı, AGENTS.md kural satırı. Bekçi:
`python scripts/rtapi_include_map.py RayTrophiStudio/source --check` → `RtApi.h` geri gelirse, bir dilim
2000 satırı geçerse, izinsiz dilimler arası bağımlılık eklenirse ya da `RtPch.h` proje başlığı içerirse FAIL.

## 2. Ölçüm (kullanıcı derlemesi; ajan derlemez)
A0 öncesi ve A1 sonrası birer kez: tek bir alan başlığına boş satır ekleyip artımlı derleme süresi, ve
`msbuild ... -bl` (ya da `vcperf`) ile TU başına süre. Darboğaz bağlama (link) çıkarsa A3/A4'ten önce
`/INCREMENTAL` ve `/DEBUG:FASTLINK` ayarına bakılır — o zaman reçete farklıdır.

## 3. DLL kararı
Derleme süresi için DLL'e **gerek yok**: kazancı veren şey bağımlılık sınırıdır, DLL değil. Bu kod
tabanında DLL'in özel riski: `Game::registry()`, `static MethodRegistration` kayıtları, ImGui bağlamı ve
singleton'lar DLL başına ayrı kopya olur — hatasız, sessiz arıza. Ayrıca sınırdan STL geçiyor (CRT eşleşmesi)
ve struct düzeni değişince iki taraf yine derlenir.
DLL yalnız doğal dar arayüzü olan yerde düşünülür: **oyun modülleri** (§9, `ModuleHooks`) — kazancı sıcak
yeniden yükleme. Önce, gerekirse, alt sistemleri aynı çözümde statik `.lib` projelerine ayırmak.

## 4. Koordinasyon riski
A0–A2 yüzlerce dosyanın include satırına dokunur ve paralel ajanlar (Codex, Antigravity) `RtApi.h`'ye
her gün ekleme yapıyor. Her adım: `AJAN_KOORDINASYON.md` §1'e "RtApi bölme — RtApi.h ve include satırları
kilitli" satırı, §2'ye arayüz notu, kısa ve tek oturumda bitir, kilidi hemen kaldır. A2 sırasında
`RtApi.h`'ye yeni ekleme yapan iş, eklemesini yeni alan başlığına taşır.
