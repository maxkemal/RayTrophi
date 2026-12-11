# Oyun katmanı — fizik, patlama, yangın: Studio yeteneklerini oyunda kullanma planı

> **Durum:** TASLAK — 2026-12-10: üç alt ajan araştırması (salt okuma, ölçüm yok) + öneri. Uygulanmadı. Önce §4'teki üç ölçüm.

> **Devir 2026-12-10 gece geç:** O1, O2, P2, HUD stili, karakter itmesi, culling düzeltmesi CANLI. Büyük parti YAZILDI (/Zs PASS, TAM derleme bekliyor, 4 alt ajan): **O3** `physics.break` + Player önceden kesilmiş grupları yükler; **O4** havuz `entity.activate/release` + IPC `game.pools` (`GamePools.*`); **§3c** collider `{mode:"all_static", exclude}` + hayalet mesh sayısı; **§3b** HUD `icon`/`icon_counter`/`anim` + `hud.animate`; **O7** sim bütçesi uygulanıyor (uyku sırası öncelik→uzaklık, ömür, gaz tavanı). `look_delta` hatası ölçüm betiğinin piksel değeriydi (4π kırpması) → artık reddediliyor. Son Sinyal ilk tüketici (parça havuzu, ikon sayacı). Kontrol listesi `NEXT_BUILD_CHECKS.md` en üst. Kalan: O5 yangın verisi, O6 VDB oynatma (önce ölç), iskelet P1/P3/P4.

## 0. İlke

Film kalitesindeki çözücüler (pyro/gaz, karma madde MPM/DEM, çalışma anında Voronoi kırılma) **oyun karesine
girmez**. Oyun, aynı motor verisini kullanan **ucuz, bütçeli bir katman** üzerinden onlara erişir. Pahalı çözücü
yalnız kısa "olay anları" için çalışır, sonucu statik mesh/decal'e kilitlenir (bkz. `OYUNDA_BIRLESIK_MADDE_CALISMA_MODELI.md`
G4). Her yeni parça CLAUDE.md §9'a uyar: çekirdekte tür ya da oyun adı yok, hepsi `game_design` verisi + kural aksiyonu,
ve §1'e uyar: IPC/Python/panel paritesi.

## 1. Ölçülmüş maliyetler (kaynak + tarih; yeniden ölçülmeden kesin değil)

| Ne | Maliyet | Kaynak |
|---|---|---|
| Canlı gaz, Vulkan RT, tek alan | +7…14 ms (5.1 → 12.6/19.3 ms) | `RT_GAS_COST_MATRIX_20261030.md` (2026-10-30) |
| İki gaz üst üste | ~80–123 ms (toplamsal DEĞİL) | `RT_GAS_OVERLAP_COST_20261030.md` (2026-10-30) |
| Tek patlama hacmi (nuke.rtp) | 414 ms | aynı (2026-10-30) |
| Karma madde 64³ (su+kar 147k) | 239 ms/adım (G3a sonrası) | `OYUNDA_BIRLESIK_MADDE_CALISMA_MODELI.md` (2026-12-04) |
| Çamur MPM 20k | GPU 3.5 ms, çözücü 15 ms (host gidiş-dönüş) | `KIOSK_IKINCI_OYUN_FIZIK_OLCUMLERI.md` (2026-12-05) |
| DEM 5k / 14.5k top | çözücü ~7 / ~19 ms; 6k uykuda ~6 ms (4 ms sabit host) | aynı (2026-12-05) |
| Partikül 32k balistik (CPU) | ~1.2 ms; GPU yolu sabit 0.85–1.2 ms | `PARTICLE_SYSTEM_GPU_ROADMAP.md` (2026-09-25) |
| Raster/RayFusion hacim, Android, iGPU | **ÖLÇÜM YOK** — ucuz sayma | — |

Sonuç: 16 ms karede canlı gaz/pyro ve karma madde **oyun yolu olamaz**; partikül, rigid body, ışın, küçük ve
uyuyan DEM olabilir.

## 2. Bugün oyunda kullanılabilenler (Player'da da)

- Jolt rigid body, kısıt, raycast/overlap, karakter çarpışması (Player IPC politikası açık).
- `physics.impulse` — kütle merkezine sabit vektör; `character.hit → physics.impulse {entity:"$target"}` çalışır.
- `sim.emit_burst` (`$position`/`$normal`), `light.set`, `audio.cue`, `camera.shake`, `msf.ignite`, `sim.domain_*`.
- Önceden yazılmış kırılabilir gruplar: Jolt temas eşiğiyle kırılır (`processFractureImpacts`). Kurala bağlı kırma
  (`physics.break_fracture_group`) yalnız Studio IPC'de; Player `fracture_recipes` içeren projeyi reddediyor
  (`RuntimeSceneViewer.cpp:93`).
- `entity.spawn` Player'da KAPALI (`GameCoreActionsWorld.cpp:162`, prefab kütüphanesi Studio yazımı).

## 3. Önerilen genel oyun katmanı (öncelik sırasıyla)

| # | Parça | Yeniden kullandığı | Yeni genel parça |
|---|---|---|---|
| O1 | **Efekt hazır ayarı** `effect.play {preset, position:"$position", normal:"$normal"}` | emit_burst, light.set, audio.cue, camera.shake | `game_design.effects.<ad>` = burst + kendiliğinden sönen ışık darbesi (havuzlu ışıklar) + ses + sarsıntı (+ ileride decal). Son Sinyal'in 4 kurallık "ışık yak / zamanlayıcı / söndür" kalıbı tek satır olur. |
| O2 | **İsabet noktasında itme** | physics.impulse | `position:"$position"`, `direction:"$direction"` (atış yönü), `magnitude`; noktaya uygulanan itme → tork. Olaya atış yönü alanı. |
| O3 ✍ | **Kural ile kırma** `physics.break {group, position?, speed?}` | breakFractureGroup | Player'da önceden kesilmiş shard gruplarının (düz rigid body) yüklenmesini doğrula; kesici Player'a girmez. |
| O4 ✍ | **Varlık havuzu** `entity.activate {pool, position, …}` | entity.despawn defteri, set_visible, move, impulse | Önceden yerleştirilmiş gizli varlıklar (`pool:<ad>` etiketi), üst sınır, taşmada en eskiyi geri dönüştür. Mermi, toplanabilir, düşman, enkaz hepsi buradan; Player'da çalışma anı örnekleme yok. |
| O5 | **Yangın = oyun verisi** | resources (regen<0), trigger/overlap, tags, O1 | Genel "yayılma" bileşeni: ısı/yakıt kaynağı + komşulara yayılma (etiket ya da kaba ızgara), IPC'den okunur durum. Görsel O1'den, gerçek ısı alanı yalnız set-piece'te `msf.ignite`. |
| O6 | **Pişmiş hacim oynatma** `volume.play {asset, position}` | VDB dizisi (`VDBVolume.h:77`), hacim render | Havuz + oyun kalite profili (adım/çözünürlük tavanı). ★ Maliyeti bilinmiyor — önce ölç (§4). |
| O7 ✍ | **Canlı sim bütçesi** | SimDomainScheduler, domain uykusu | `sim_budget_ms` raporlanıyor ama UYGULANMIYOR → aşınca en uzak domain uyusun; ömür sınırı dolunca sonucu kilitle ve domain'i bırak. Aynı anda görünürde tek gaz. |
| O8 | **Çatışma döngüsü** (kullanıcı 2026-12-10: "can alma, kapı, düşman ateşi planda var mı" — yoktu) | `entity.damage/heal`, sağlık bileşeni, `GameNpc` (devriye/kovala/görüş VAR, saldırı YOK), `GameDoors`, `FireConfig` raycast | NPC saldırısı (oyuncunun atış yolunu paylaşan genel "silah" bileşeni: menzil, isabet sapması, bekleme, `fire.cost`), oyuncuya hasar + `character.damaged` olayı + HUD hasar animasyonu, ölüm/yeniden doğma kuralı, tehlike bölgesi (tetikleyici içinde saniye başı hasar), kapının kural/anahtar ile açılması. Son Sinyal ilk tüketici. |

Bilerek dışarıda: çalışma anında Voronoi kırma, oyunda karma madde, Android'de canlı gaz.

## 3b. HUD yönü (kullanıcı, 2026-12-10)

Bugünkü durum: kutusuz metin + gölge/kontur, saydamlaşan plaka + kenar şeridi (CANLI, kullanıcı "daha iyi").
Hedef: **tam saydam, sembol/ikon ağırlıklı, animasyonlu** HUD. Motor tarafında gereken genel parçalar:
- `image`/`icon` widget'ı (doku atlası + renk tonu; ikon seti proje varlığı, motor ikon adı bilmez);
- widget animasyonu: değer değişiminde nabız/ölçek, eşik altında yanıp sönme, giriş/çıkış (toast'taki
  `message` pozunun genel hali) — tetik bir `visible_expr`/değer kenarı ya da kural aksiyonu `hud.animate`;
- segmentli/ikon tekrarlı sayaç (ör. şarjördeki mermi sayısı kadar ikon) — `progress_bar`'ın ayrık hali.
Sırası gelince ayrı parti; Son Sinyal ilk tüketici. **2026-12-10: `icon`, `icon_counter`, `anim` bloğu, `hud.animate` YAZILDI (derlenmedi).**

## 3c. Collider listesi "dahil et" modunda — hayalet mesh sınıfı (2026-12-10)

`character_controller.colliders` yalnız adı yazılan meshleri fizik dünyasına koyar. Son Sinyal'de
`ss_station_trim` (backstop, hedef ayağı, yan paneller) listede yoktu → itilen sandık backstop'un 8 cm
İÇİNE girdi (canlı, kullanıcı gördü). Hata vermez, ipucu vermez: görünen her statik mesh katı sanılır.
Öneri (genel): `colliders: {mode: "all_static", exclude: [...]}` — görünür, gövdesiz, view-model olmayan
her mesh varsayılan katı; istisnalar açıkça yazılır (ör. göz hizasındaki görsel trim). Ayrıca status'ta
"görünür ama collider'sız mesh" sayısı. **2026-12-10 YAZILDI (derlenmedi): `colliders {mode, include, exclude}`, status `colliders.visible_without_collider` + `sample`; yazılmış kapılar `exclude`'da olmak zorunda.**

## 3d. Hareketli rigid gövdenin kare maliyeti — kalabalık sahne riski (2026-12-10, koddan; ölçülmedi)

Kullanıcı sorusu: "parça düzeltmesi ucuz yol mu?" Cevap iki katmanlı:
- **Etkinleştirme başına** (havuz düzeltmesi): bir kimlik bake = O(köşe) CPU + tek düğüm refit + yüzey önbelleği
  yeniden kurulumu. Olay başına bir kez → ihmal edilir. Player'da `deform_refit_active_` hep açık
  (`RuntimeSceneViewer.cpp:648`), yani tam sahne yeniden kurulumu DEĞİL, düğüm başına refit.
- **★ Asıl maliyet her HAREKETLİ rigid gövdenin HER karesi** (mevcut mimari, havuza özgü değil): poz dönüşüme değil
  köşeye pişirilir (`applyRigidBakedTransform`) → kare başı O(köşe) CPU + raster köşe yüklemesi + sınır kutusu
  yeniden hesap (culling düzeltmesi) + RT modunda düğüm başına BLAS refit + TLAS güncellemesi. 6 parça × 24 köşe
  önemsiz; 200 enkaz × 1k köşe = kare başı 200 BLAS refit + 200k köşe yüklemesi → kalabalık sahnede pahalı.
- **Ucuz yol (motorda zaten var):** pozu DÖNÜŞÜME yazmak → raster örnek matrisi (`syncRasterInstanceTransforms`,
  toplu) + TLAS örnek dönüşümü; köşe/BLAS işi SIFIR. Pişirme yolu içe aktarılmış/TRS olmayan meshler bozulduğu
  için seçilmişti (`scene_data.h` `applyRigidBakedTransform` notu) — pivotu merkezde, TRS'li üretilmiş
  meshlerde (havuz üyeleri, enkaz, mermi, sandık) dönüşüm yolu doğru. Öneri: gövde başına
  `render_writeback: "bake"|"transform"`; havuz üyeleri ve küçük dinamik gövdeler varsayılan `transform`.
  Uyuyan gövde zaten yazılmaz (kontrol edilecek).
- **ÖLÇÜLDÜ (Player, raster, 2026-12-10, havuz düzeltmesi derlenmemiş binary, `perf.list` farkı, 2 s pencere):**
  boşta `raster.solid.soa_refit` kare başı 1 çağrı (0,011 ms — bir düğüm HER KARE refit ediliyor, oyuncu dururken
  bile; büyük olasılıkla view-model, kontrol edilecek); 6 parça havada → kare başı 7 çağrı, çağrı başı 0,012 ms
  CPU, `simulation_tick` 0,08 → 0,34 ms (Jolt 0,005 → 0,22 ms; parçalar o binary'de serbest düşüyor). Hareketli
  gövde başına ≈ 0,012 ms raster refit CPU + pişirme. Doğrusal tahmin: 200 gövde ≈ 2,5–3 ms CPU/kare (60 Hz
  bütçesinin ~%17'si) + GPU yüklemesi (ölçülmedi) + RT modunda 200 BLAS refit (ölçülmedi). Dönüşüm yolunda
  beklenen: gövde başına bir matris, toplu senkron.
- **Ölçü aleti eksik:** Player'ın `raster_refits / raster_refit_nodes / raster_refit_total_ms /
  direct_rt_blas_refit_nodes` sayaçları (`RuntimeSceneViewer::simulationStatus`) IPC'ye AÇIK DEĞİL (`viewport.status`,
  `perf.list`'te yok) → kalabalık sahne maliyeti ölçülemiyor. Önce bunu aç, sonra 200 gövdeli A/B.

## 4. Karar öncesi ölçülecekler (derlemeden sonra, IPC, boş sahne)

1. Raster/RayFusion'da tek gaz hacmi oyun çözünürlüğünde kaç ms? (O6/O7'nin yapılabilirliği)
2. Pişmiş VDB dizisi Player'da çözücüsüz oynuyor mu, kaç ms?
3. `sim.emit_burst` 26–512 partikül + ışık darbesi kaç ms? (O1 bütçesi; muhtemelen ihmal edilir)

## 5. Bulunan küçük hatalar

- `character.fire_blocked` ve `resource.*` olayları kural olay listesinde (`GameModule.cpp` `registerAll`) yoktu →
  bu olaylara bağlı kural yüklenmez. Düzeltme 2026-12-10'da yazılacak (dosya derleme sırasında kilitliydi).
- `physics.impulse` varlık gövdesini `scene.rigid_bodies` üzerinde doğrusal tarıyor (çok gövdede O(n) / olay).
