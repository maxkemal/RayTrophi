# VEG0 — Vegetation Studio kaynak denetimi

> **Durum:** REFERANS — 2026-12-20 statik kaynak denetimi. Build, çalışma zamanı testi ve performans ölçümü YAPILMADI. VEG1 kullanıcı onayı bekliyor.

İlgili görev belgesi: [VEGETATION_STUDIO_ROADMAP.md](VEGETATION_STUDIO_ROADMAP.md)

| Depo | Commit | Not |
|---|---|---|
| RayTrophi | `6dbb0007` | Çalışma ağacı kirli (~500 değişik dosya). Satır numaraları bu ağaca aittir, commit'e değil. |
| ProcThreeTree | `3f0e5cf` (v2.20.0) | Scratchpad'e klonlandı, repoya alınmadı. |

Yollar aksi yazılmadıkça `RayTrophiStudio/source/` altındadır.

## 1. Sonuç

1. **Üretilen bitki, kütüphaneye normal bir `.glb` asset olarak yazılırsa** mevcut Asset Library → scatter source → terrain FoliageLayer → instance → raster/RT → proje kaydı zinciri kod değişmeden onu kullanır. İkinci scatter sistemi, yeni proje formatı, yeni renderer gerekmez.
2. **Ama kütüphane kaynakları bugün scatter LOD zincirini (LOD1/LOD2) ve hiyerarşik GPU rüzgârını ALMIYOR.** Bu yol haritasının varsayımıyla çelişen en önemli bulgu (§3.1).
3. Asset "UUID + revizyon" sözleşmesi **yok**: kimlik göreli dosya yolu. Asset'i yerinde yeniden üretmek canlı gruplara ve malzemelere yansımaz (§3.2, §3.3).
4. glTF yazıcısı ve okuyucusu yaprak alpha cutout'unu gidiş-dönüşte korumuyor (§3.4).
5. Scatter işlemlerinde undo **yok**; yol haritasındaki "mevcut undo" bu alanda karşılıksız (§3.5).
6. ProcThreeTree'nin çekirdeği Three.js'e sıkı bağlı değil ama tek parça ve büyük; kapsam kararı sonradan tam porta çevrildi (§5.2).

## 2. Gerçek entegrasyon haritası

### 2.1 Katmanlar

| Sistem | Sembol / dosya | Veri sahibi | Vegetation için |
|---|---|---|---|
| Asset Library | `AssetRegistry`, `AssetRecord` — `include/AssetRegistry.h`, `src/Scene/AssetRegistry.cpp` | Disk klasörü + `<stem>.asset.json` + önizleme | Aynen kullan |
| Kütüphane → geometri | `FoliageAssets::loadScatterSource` — `src/Scene/FoliageAssetLibrary.cpp:155` | `g_geometryCache` (yol + mtime + material generation) | Kullan; §3.1 için genişlet |
| Scatter verisi | `ScatterSource`, `InstanceGroup` — `include/InstanceGroup.h:61,157` | `InstanceManager` singleton | Aynen kullan |
| Terrain / biome dağılımı | `FoliageLayerNode` (`include/TerrainNodesV2.h:4503`), `FoliageOutputNode` — `src/Physics/TerrainNodesV2.cpp:6730-6772` | Node yalnız `AssetRef` tutar, transformlar `InstanceGroup`'ta | Değişiklik yok |
| Yerleştirme maskeleri | `BrushSettings.density/exclusion/scale_mask_attribute`, `scatterFillTerrain` | Terrain analiz alanları (`terrain.list_fields`) | Aynen kullan |
| Proje kaydı | `InstanceManager::serialize` / `deserializeFast` — `src/Scene/InstanceManager.cpp:686,1361` | `.rtp` + `.rtp.bin` (`ProjectManager.cpp:2288,3147`) | Format değişmez |
| RT | `src/Backend/VulkanBackend.cpp:16365-16440` | BLAS kaynağı: `m_meshRegistry`; TLAS instance başına transform | Değişiklik yok |
| Raster | `src/Backend/VulkanViewportBackend.cpp:9551-9648` | `m_rasterMeshes` | §3.1 |
| LOD / kümeler | `VulkanBackend_ScatterLod.cpp:76`, `src/Viewport/ScatterLodBuilder`, `MeshletBuilder.cpp:486` | Backend | §3.1. **Codex (RV8) şu an bu dosyalarda çalışıyor** (`AJAN_KOORDINASYON.md` §1) |
| GPU rüzgâr | `include/Viewport/FoliageWindBake.h`, `VulkanBackend_FoliageWind.cpp:81` | Saf CPU bake + GPU tabloları | Üretici geometrisi buna uymalı (§4) |
| Malzeme | `MaterialManager::getOrCreateMaterialID` — `src/Scene/MaterialManager.cpp:418` | İsimle anahtarlı | §3.3 |
| glTF yazıcı | `rtgltf::writeScene` — `include/GltfDirectWriter.h`, `src/Utils/GltfDirectWriter.cpp` | — | Küçük düzeltme (§3.4) |
| glTF okuyucu | `src/Import/GltfDirectReader.cpp:668-690` | — | COLOR_0 okunduğuna dair iz yok |
| Script / IPC | `include/Api/RtApiScatter.h`; `scatter.list_assets`, `add_library_source`, `fill`, `set_lod`, `wind_hierarchy` … | rtapi | Yeni `vegetation.*` alanı |
| Editor görünümü | `rtapi::EditorState` — `include/Api/RtApiEditor.h` | UI | VEG2'de yeni panel buraya raporlanmalı |

Meshlet/küme DAG, `ResidencyManager` ve sayfa havuzu viewport geometri katmanının iç işi; üreticinin bunlara doğrudan bağlanmasına gerek yok. Streaming davranışı bu denetimde incelenmedi.

### 2.2 İzlenen zincir (mevcut bir ağaç asset'i)

```
assets/vegetation/trees/X.glb
 → FoliageAssets::catalog → AssetRegistry::refresh
 → addLibraryScatterSource (RtApi.cpp:3528)  |  FoliageLayer: synchronizeFoliageLibrarySources
 → loadScatterSource → rtimport::loadModel (emitSingleFacadePerMesh=false → Triangle facade'leri)
 → InstanceGroup.sources[].triangles   (flat_meshes BOŞ)
 → fillScatterGroup (RtApi.cpp:3617) → scatterFillTerrain / scatterFillMesh
 → raster: VulkanViewportBackend.cpp:9615-9647 ("[Raster-Group]-…")
 → RT:     VulkanBackend.cpp:16391-16408   ("[InstGroup]-…")
 → CPU:    InstanceManager::rebuildSceneObjects → HittableInstance (InstanceManager.cpp:1406)
 → kayıt:  asset_relative_path + ayarlar + transformlar (geometri gömülmez)
 → açılış: deserializeFast → loadScatterSource (InstanceManager.cpp:1361)
```

| İşlem | Bugünkü davranış |
|---|---|
| Asset dosyası değişir | Cache yalnız `loadScatterSource` yeniden çağrılırsa tazelenir; canlı grup eski geometriyi tutar |
| Asset dosyası silinir | Proje açılışında yükleme başarısız olur, kaynak geometrisiz kalır; dönüş değerinin `else` dalı yok, yani sessiz |
| Kaynak silinir (`removeScatterSource`) | Grubun TÜM instance'ları silinir (`RtApi.cpp:3567-3569`). `source_index` yeniden eşlenmediği için |
| Undo | Yok |
| Save/load | Yol + transform korunur |

## 3. Eksikler ve engeller

### 3.1 Kütüphane kaynakları LOD ve hiyerarşik rüzgâr dışında

`ensureScatterLodMeshes` (`VulkanViewportBackend.cpp:9589`) ve `bakeFoliageWindSource` (`:9612`) yalnız `!source.flat_meshes.empty()` dalında çağrılıyor. Depoda başka çağrı yeri yok. `loadScatterSource` ise facade üretiyor, `flat_meshes` boş kalıyor. Sebep kodda yazılı: kütüphane prototipi sahne nesnesi olmadığından mesh registry'de BLAS'ı yok (`FoliageAssetLibrary.cpp:197-204`).

`son_sinyal_roadwalley/RoadValley.rtp` içinde hiç `asset_relative_path` yok, yani canlı onaylanan LOD/rüzgâr kütüphane yolunu hiç sınamamış.

**Karar gerekiyor:** kütüphane prototiplerine flat mesh kaydı kazandırmak (raster + RT registry). Vegetation'a özgü değil, mevcut kütüphane ağaçlarını da düzeltir. VEG3'ün ön koşulu olarak ayrı ve küçük bir iş öneriyorum. Çalışma zamanında `scatter.wind_hierarchy` ile doğrulanmalı; bu bulgu yalnız koddan çıkarıldı.

### 3.2 Kimlik ve revizyon

- `ScatterSource.asset_id = dosya stem'i` (`FoliageAssetLibrary.cpp:232`); çözümleme `asset_relative_path` ile.
- UUID ve içerik revizyonu yok. Yeniden adlandırma/taşıma referansı koparır.
- `synchronizeFoliageLibrarySources` mevcut kaynağı yol eşleşirse **yeniden yüklemeden** taşıyor (`TerrainNodesV2.cpp:6744-6750`).

İlk dilimde öneri: yol = kimlik kabul edilsin, UUID ertelensin; "bu yolu yeniden yükle" diye tek bir refresh işlemi eklensin (cache at, canlı kaynakları `loadScatterSource` ile yenile, ayar ve transformları koru, raster/RT'yi kirlet).

### 3.3 Malzeme adı çakışması

Aynı yoldan yeniden import aynı malzeme adlarını üretir; `getOrCreateMaterialID` mevcut malzemeyi korur ve yalnız **eksik** dokuları doldurur (`MaterialManager.cpp:423-465`). Yeni yaprak rengi ya da değişen doku görünmez. §3.2'deki refresh, o asset'in malzemelerini açıkça güncellemek zorunda.

### 3.4 Alpha cutout gidiş-dönüşü

Yazıcı alpha varsa hep `BLEND` yazıyor (`GltfDirectWriter.cpp:1247-1249`); okuyucu `coverage.alphaCutout`'u yalnız `MASK` + cutoff 0.5 için açıyor (`GltfDirectReader.cpp:673`). Üretilen yaprak malzemesi kütüphaneden geri gelince cutout olmaz. Düzeltme: malzeme `alphaCutout` ise yazıcı `MASK`/0.5 yazsın.

İkinci yazıcı engeli: `writeScene` her zaman `collectScatter()` çağırıyor ve global `InstanceManager`'ı dışa aktarıyor (`:1313, :2332`). Geçici bir `SceneData` ile tek bitki yazılırsa sahnedeki bütün scatter dosyaya girer. `ExportSettings`'e `export_scatter` (varsayılan `true`) gerekiyor. Geçici `SceneData` kurmanın yan etkisiz olduğu doğrulanmadı.

### 3.5 Diğer

- **Undo:** `scene_ui_scatter.cpp` ve rtapi scatter fonksiyonları `SceneHistory` kullanmıyor. `SceneCommand.h`'de scatter/asset komutu yok. VEG2'nin kabul maddesi "undo/redo" yeni bir komut türü demek.
- **IPC boşluğu:** `rtapi::removeScatterSource` ve `addScatterInstance` var, `RtIpc.cpp`'de karşılıkları görünmüyor. CLAUDE.md kural 1'e aykırı; VEG3'te kapatılmalı.
- **Vertex color:** ProcThreeTree ton varyasyonunu vertex color'da taşıyor. İlk dilimde dokuya/malzemeye pişirilmeli ya da atlanmalı.
- **Node editörü / sculpt / paint:** kütüphane kaynağı sahne nesnesi değil; sculpt/paint için önce asset sahneye eklenmeli. "Aynı asset bağlamıyla sculpt" mevcut değil (VEG6).
- **Lisans:** kök `LICENSE.txt` MIT şablonu ve `[year] [fullname]` doldurulmamış. Üçüncü parti MIT bildirimi eklemeden önce düzeltilmeli.
- **Depo/dağıtım:** `assets/vegetation/*` gitignore'da (yalnız yerel). Üretilen asset'i kullanan proje, kütüphane dosyasına bağımlıdır; Player paketlemesinin bu dosyaları taşıdığı doğrulanmadı.

## 4. Üreticinin uyması gereken geometri sözleşmesi

`FoliageWindBake` hiyerarşiyi geometriden çıkarıyor, veri almıyor:

- Ada çapı `< 0.18 × bitki yüksekliği` ise **yaprak** sayılır (`FoliageWindBake.cpp:308`). Yapraklar ayrı adalar olmalı. Gövdeden ayrık ve kısa ince dallar yaprak gibi titrer.
- Gövde çekirdeği dışındaki bağlı bileşenler dal sayılır; dal tüpleri kendi içinde bağlı olmalı.
- +Y yukarı, taban pivot alt-merkez, birim metre.
- En çok 4000 dal; 1,2 m altı bitkiler analitik çim yolunu kullanır.
- Flat SoA + `indices`; bark ve leaf ayrı mesh / ayrı malzeme.

`GrowthTopology` doğrudan rüzgâr bake'ine verilebilir (daha doğru olurdu) ama `.glb` bunu taşımaz. İlk dilimde yapılmamalı.

## 5. ProcThreeTree analizi

### 5.1 Üretim çekirdeği

| Parça | Dosya | Not |
|---|---|---|
| Giriş | `src/tree.js` `createTree` → `src/grow.js:177` `grow(recipe)` → `{wood, foliage, leaves}` | `tree.js` tamamen Three.js; alınmaz |
| Reçete | `src/rules.js:2385` `rules()` / `baseRecipe` | Düz nesne: `base` varsayılanları + tür preset'i + kullanıcı; `limits`'e kırpma, renk/seçenek doğrulaması |
| PRNG | `src/random.js` | mulberry32 (32 bit). C++'a birebir `uint32_t` ile taşınır |
| RNG akışları | `grow.js` | Dal `seed`, yaprak `seed+893`, büyüme modunda `seed+104729*(i+1)`, kart/organ/kök için ayrı akışlar |
| Gövde/dal | `grow.js` iç içe `limb()` | Kontrol noktaları (kemer, burulma, gürültü) → 0.26/0.48/0.26 yumuşatma → Catmull-Rom → halka tüp; yarıçap üstel yaka + `(1-t)^k` incelme |
| Dal dizilişi | `grow.js` ana döngü, `shoot-layout.js` | Altın açı (2.39996 rad) filotaksi, 3 seviye |
| Birleşim | `src/junction.js` (150 satır) | Dal tabanını gövde yüzeyine oturtan yaka; UV devam ettirir |
| Yaprak | `grow.js` `blade`/`spray`/`branchCard`, `foliage.js`, `plants/profiles.js` | Kart/ızgara; profil tabanlı |
| Dokular | `maps.js`, `bark.js`, `bark-patterns.js`, `noise.js` | CPU'da prosedürel; çıktı `THREE.Texture` |
| LOD / wind / rig / impostor | `lod.js`, `leaf-wind.js`, `rig.js`, `impostor.js` | **Alınmaz**: RayTrophi'de karşılıkları var |

### 5.2 Port değerlendirmesi

- `grow()` tek bir ~2500 satırlık kapanış (`growBase`); onlarca tür adına özel dal (`p.species === 'Babul'` vb.), paylaşılan RNG ve tamponlar. Satır satır port büyük ve kırılgan.
- Three.js bağımlılığı küçük yüzeyli: `Vector3`, `CatmullRomCurve3`, `Color`, `BufferGeometry`, `applyAxisAngle`, `MathUtils`. `Vec3` + yaklaşık 100 satır spline yardımcısı yeter.
- **Kullanıcı kararı (2026-12-20):** üretim sisteminin tamamı, ölçülen parite ile port edilecek. Algoritmalar C++ olarak yazılır ama RNG tüketim sırası ve sayısal davranış korunur, upstream fixture'larıyla sınanır. Kapsam ve eşikler [yol haritası §10](VEGETATION_STUDIO_ROADMAP.md). Bu, ilk önerideki "parite hedefleme" maddesinin yerine geçer.
- Preset sayıları (English Oak, Scots Pine, Weeping Willow) MIT kapsamında alınabilir; attribution ile.

### 5.3 Lisans ve köken

| Öğe | Lisans | Karar |
|---|---|---|
| Kod, preset'ler | MIT, "SamG-Coder and contributors" | Alınan kısımlar için bildirim + `THIRD_PARTY` kaydı |
| `src/studies/*` ölçüm verileri | CC BY 4.0 (`studies/NOTICE.md`) | Alma |
| three (peer), dev bağımlılıkları | ayrı lisanslar | Hiçbiri taşınmaz |
| Fotoğraflar, fontlar, ülke/tür listeleri | Köken denetlenmedi | Alma |

Preset değerlerinin ya da kodun üçüncü bir kaynaktan uyarlanıp uyarlanmadığı yalnız anahtar kelime taramasıyla bakıldı; kanıt bulunmadı, garanti değil.

## 6. Değiştirilecek / eklenecek dosyalar

### VEG1 — çekirdek (mevcut davranışa dokunmaz)

| Dosya | İş |
|---|---|
| yeni `include/Vegetation/VegetationRecipe.h` | Sürümlü reçete, JSON, limit kırpma |
| yeni `include/Vegetation/TreeGen.h`, `src/Vegetation/TreeGen.cpp` | Saf CPU: reçete → topoloji → bark + leaf flat dizileri |
| yeni `src/Vegetation/VegetationAssetWriter.cpp` | Mesh + malzeme + yaprak dokusu → kütüphane `.glb`, `.asset.json`, `.recipe.json`, önizleme |
| yeni `include/Api/RtApiVegetation.h`, `src/Api/RtApiVegetation.cpp`, `RtIpcVegetation.cpp`, `RtPythonVegetation.cpp` | `vegetation.presets`, `vegetation.build`, `vegetation.stats` |
| `src/Api/RtIpcSecurity.cpp`, `scripts/ipc_descriptor_overlay.json` | Yetki + tarif; `gen_ipc_descriptors.py` |
| `src/Utils/GltfDirectWriter.cpp`, `ExportSettings` (`include/SceneExporter.h`) | `MASK` yazımı, `export_scatter` |
| `RayTrophiStudio.vcxproj(.filters)` | Yeni `.cpp`'ler. Player'a eklenmez (editör aracı) |
| yeni `tests/vegetation_treegen_test.cpp`, `scripts/test_vegetation.py` | Aşağıdaki kabul |

`SceneExporter.h` geniş include edildiği için etkisi build öncesi kontrol edilmeli.

### VEG2 — Studio
Yeni panel (`src/UI/scene_ui_vegetation.cpp`), asset refresh (`FoliageAssetLibrary.{h,cpp}`, §3.2/3.3), undo komutu (`SceneCommand.h`), `EditorState`, i18n `en.json`/`tr.json`.

### VEG3 — scatter/biome
Flat kayıt, raster/RT prototipi ve LOD/rüzgâr bağlantısını 2026-12-20 itibarıyla **Codex üstlendi** (`AJAN_KOORDINASYON.md` §1/§4). Kütüphane kaynağına flat mesh kaydı (§3.1: `FoliageAssetLibrary.cpp`, `VulkanBackend.cpp`, `VulkanViewportBackend.cpp`), eksik scatter IPC'leri. **Codex'in RV8 işiyle aynı bölge; başlamadan panoda anlaşılmalı.**

## 7. İlk dikey dilim (VEG1 onayı istenen kapsam)

"Bir reçeteden bir ağaç üret, kütüphaneye yaz, mevcut scatter ile ek."

Küçük commit sırası:

1. `MASK` + `export_scatter` düzeltmeleri, test: yaprak malzemeli bir nesneyi export → import, cutout korunuyor.
2. Reçete + PRNG + gövde/dal tüpü; birim test (aynı seed → aynı hash, NaN yok, indeks sınırda).
3. Yaprak kartları + prosedürel yaprak ve kabuk dokusu (düz renk + alpha yeterli).
4. Üç form: meşe, çam, söğüt preset'i.
5. Asset writer + `vegetation.build` IPC.
6. Uçtan uca IPC testi, boş sahnede: `vegetation.build` → `scatter.list_assets` → `add_library_source` → `fill` → kaydet → aç → instance sayısı aynı → render görüntüsü.

VEG1'de **yok:** UI paneli, undo, UUID, dal düzenleme, junction yakası, LOD, rüzgâr garantisi, variant set.

**Kabul:** üç form görsel olarak ayırt edilir; determinism testi geçer; yapraklar RT ve raster'da cutout; proje yeniden açılınca asset gelir. Üreticide hata olursa geri dönüş: yeni dosyalar çıkarılır, iki yazıcı düzeltmesi bağımsız kalabilir.

## 8. Riskler

| Risk | Etki | Önlem |
|---|---|---|
| §3.1 çözülmeden orman | 100k ağaçta tam çözünürlük çizimi, rüzgâr hiyerarşisi yok | VEG3 kapısı |
| Malzeme/cache eski kalır | "Ürettim, değişmedi" | Refresh + test |
| `loadScatterSource` sessiz başarısızlık | Proje boş kaynakla açılır | En azından log/uyarı |
| Facade yolunda büyük ağaç | Üçgen başına `Triangle` + Embree BVH; bellek ve açılış süresi | VEG1'de üçgen bütçesi (≤150k), ölç |
| Çok malzemeli kaynakta RT/raster | Grup başına ilk üçgenin malzemesi okunuyor (`VulkanBackend.cpp:16404`); per-triangle malzemenin korunduğu doğrulanmadı | VEG1 görsel kabulde bark ≠ leaf kontrolü |
| Paralel ajan çakışması | Codex aynı backend dosyalarında | Pano |

## 9. Ölçülmeyenler

Yol haritasındaki VEG0 "baseline" maddesi **karşılanmadı**: uygulama çalıştırılmadı. VEG1'in ilk build'inden sonra, değişiklik öncesi RoadValley kopyasında sabit kamerayla `perf.list` GPU/CPU kare süresi, VRAM ve üçgen sayısı alınmalı. Performans eşikleri o ölçümden sonra kararlaştırılmalı.

Ayrıca incelenmedi: streaming/residency davranışı, OptiX scatter yolu, CPU path tracer'da yaprak alpha, GeometryNodesV2 "Scatter Instances" node'unun kütüphane kaynaklarıyla ilişkisi.
