# Off-Road Çamur, Su ve İz Envanteri (`OFF-1`)

> **Durum:** ENVANTER — 2026-12-29 (kod değişikliği yok; tasarım kararı kullanıcı + Claude'da)

## 1. Şu An ÇALIŞAN Sistemler

| Sistem | Dosya : Satır | Ne Yapıyor |
|---|---|---|
| `terrain.tracks.*` IPC / Python / API | `src/Api/RtIpcGroundTracks.cpp:1-8`, `src/Api/RtApiGroundTracks.cpp`, `src/Api/RtPythonGroundTracks.cpp`, `include/Api/RtApiTerrain.h` | Arazi iz servisi yapılandırması, okuma ve durum raporlaması (`RtIpcSecurity.cpp` yetkili). |
| Teker izi fiziği (D2/D3) | `src/Terrain/GroundTrackService.cpp:20-35`, `include/Terrain/GroundTrackService.h`, `src/Terrain/GroundTrackField.cpp:29-36` | `stampWheel()` yük/patinaj/zemin sınıfına göre `sinkageM`, `rollingDragN`, `tractionN`, `peakTractionN` üretir (`dry_soil` 1 cm, `damp_soil` 4.5 cm, `snow` 10 cm, `wet_mud` 17.9 cm, `rock` 0 cm; `kMaxBermM = 0.25`). |
| Arazi katmanı → toprak eşlemesi | `src/Terrain/GroundTrackTerrainBinding.cpp:21-40` | `resolveSlot()` önce `t.layer_soil[ch]` açık alanını, sonra ad sezgisini kullanır. |
| `Mech*` teker teması (Jolt) | `src/Mech/MechVehicleJolt.cpp:701-718` | `loadN > 10.0f` ve `grounded` tekerler `GroundTrackService::instance().stampWheel(...)` çağırır; `wheelLastSink`, `wheelLastDrag`, `wheelLastTraction` güncellenir. |
| MPM / granüler / ıslak madde | `src/Physics/Fluid/MatterGrainMpmContact.cpp`, `MatterMpmSleep.cpp`, `MatterMpmSoftening.cpp` | Tane–MPM teması, uyku ve yumuşama çözücüleri mevcut (genel sıvı/çamur alanı). |
| `wet` / `dirt` kaplama ve parçacık | `src/Physics/Fluid/MatterWetAppearance.cpp`, `MatterWetResponse.cpp`, `src/Paint/WetPaintGpu.cpp`, `include/Paint/WetPaintMobileBudget.h`, `src/Paint/WetPaintGeometryBake.cpp` | Sıvı/çamur sıçraması ve yüzey ıslaklık/malzeme durumu (`MaterialStateField`) boyama altyapısı mevcut. |
| Simülasyon saati | `src/Core/RuntimeSimulationClock.cpp:2` | `GroundTrackService.h` çalışma zamanı döngüsüne bağlı. |

## 2. Boşluk Listesi ve Tahmini Maliyet (PC RTX 3060, 1680×945)

| Özellik | Eksik Kod | Tahmini GPU | Tahmini VRAM |
|---|---|---:|---:|
| **1. İzin görünür çökmesi (D4)** | `GroundTrackField` çökme + yan set (`kMaxBermM`) yüksekliğini arazi/displacement/normal haritasına (`R16F`/`RG16F` kayan pencere) yazan GPU pass + terrain vertex/fragment & RT `closesthit` okuması. | **0.3–0.7 ms** | **4–16 MB** (1024²–2048² kayan pencere) |
| **2. İze su dolması** | D4 derinlik alanı ile `water_y` / ıslaklık eşiği karşılaştırması; çökmüş çukurlarda düşük pürüzlülük (`roughness 0.05–0.12`), koyulaşma ve düz yansıma maskesi (`Terrain` fragment + `closesthit`). | **0.1–0.3 ms** (D4 ile ortak pencere) | **2–4 MB** (ek kanal) |
| **3. Teker çevresi küçük hareketli MPM alanı** | Araç merkezli kayan kutu (ör. `6×3×6 m`, teker başına/araç altında) ile `MatterGrainMpmContact` / sıvı ızgarasını senkronlayan köprü; sınır dışı parçacık geri dönüşümü. | **1.5–4.0 ms** (çözünürlüğe bağlı) | **16–48 MB** (ızgara + parçacık) |
| **4. Sıçramanın araca bulaşması** | Teker `slip` / `wet_mud` temasına göre sıçrama parçacığı üretimi → araç gövde/çamurluk `MaterialStateField` / `WetPaintGpu` kanalına UV/triplanar transferi. | **0.2–0.6 ms** | **4–12 MB** (gövde ıslaklık/kir maskesi) |

## 3. Özet

- Fiziksel teker–toprak etkileşimi (`D2/D3`) ve genel `MPM` / `WetPaint` yapı taşları **hazır**.
- Eksik olan: iz derinliğinin **görsel** haritaya yazılması (`D4`), su birikmesi maskesi, araç çevresi **kayan** küçük MPM kutusu ve sıçramadan **gövde kaplamasına** köprü.
- Toplam tahmini bütçe: D4 + su dolması (**~0.4–1.0 ms**, 6–20 MB) en yüksek görsel/maliyet oranına sahiptir; hareketli MPM kutusu ve gövde sıçraması aşama 2 olarak önerilir.
