# HIZ-1 / 4 — Gerçek performans ve geometri kabul betiği (2026-12-30)

**Offline PASS; canlı performans 20 fps ve görüntü/kürk kabulü henüz ölçülmedi.** HIZ-1 değişiklikleriyle Studio açılmadı, Windows proje build yapılmadı. Tek mevcut M-1/M-1B betiği genişletildi:

    python -B scripts/test/rt_cinematic_character_ipc.py --offline --report docs/dev/.captures/hiz1_review/offline_verification.json

Kullanıcı tek Release build yapıp ayrı BOŞ Studio / Vulkan RT oturumu açtıktan sonra:

    python -B scripts/test/rt_cinematic_character_ipc.py --live --confirm-empty-scene --report docs/dev/.captures/hiz1_review/live_verification.json

Eski M-1/M-1B kanonik IPC, backend mask, görünür parça Python konum, xray material restore, seçili klip/pose-mode sırası, RTP ve oyun/yüz kapıları korunur. Önceki 16:08 kabulünden sonraki HIZ-1 kuyruk düzeltmesi: yürüyüş FleshSwing/karın ve jaw ölçüsü yürüyüşte kalır; gerçek tail local angle authored ham local vs post-secondary world joint geometrisi dörtnalda seçili native 12-cycle klipte 3 ayrı ilerlemiş, tutulmuş karede okunur. Aynı >0,05° eşik; 0,01° walk ve 1,25° gallop eski canlı gözlemlerdir.

## Baseline ve post-build hedef

Kaynak docs/dev/ANATOMY_WORK_PACKAGES.md HIZ-1 (Claude 16:08 derleme sonrası gerçek ölçüm, biz tekrar koşmadık). Boş sahne, Material, 24fps timeline, viewport.capture açık. Ana kare ~130 ms: animasyon22ms, accel.vulkan_rt.update_geometry17ms, çizim9ms, kalan sayaçsız. Yığın örnekleri updateShapeBase4, applySkinning3, resetCPUAccumulation2, diğer1.

| Durum (aynı sahne) | Eski canlı fps | Yeni ölçülen FPS | Kapı |
|---|---:|---:|---|
| Game | 19,5 | NOT_RUN | karşılaştırma |
| Cinematic, default effort .8 + swing 1 | 5,7 | NOT_RUN | ≥20 gerçek presented fps |
| Cinematic, effort 0 + swing disabled | 12 | NOT_RUN | yalnız teşhis |

Aynı aktör, aynı 12-cycle native walk seçili, sabit kamera/çözünürlük, Material fast_raster, capture enabled=true, no hair. Her case ön ısınma 0,65s ve 2×4s gerçek doğal playback window (clip süresine göre yalnız güvenli kısalma). Gerçekte timeline.transport fps=24 koşulu, authored_clip kaynak kontrolü. Ölçüm penceresinde per-frame IPC, samples, CPU demand veya screenshot yok. perf.reset warmup SONRA; viewport.frame_telemetry başlangıç/son monitonic orta-zamanları. FPS = **display_frames farkı / gerçek saniye**, timeline frame ilerlemesi ayrı kaydedilir; 24 fps hedefi veya atlanan timeline kareleri render throughput değildir. Ayrıca actual raster frames_submitted/consumed ve stale counters, loop.viewport_render ve whole loop perf.list ham kayıt. İki pencerede toplam actual presented frame / toplam süre ≥20. Her case gerçekten görünür raster at mesh maskı, sinematik dense 95.074/190.144 source sayıları; timed window SONRASI capture render.probe available, NaN=0 ve all-black değil (görsel sanity, piksel-eşitliği iddiası değil). Birinci ve ikinci süre, hız, zaman kayıtları ayrı. Capture synchronous koşulu önceki ölçümle aynı; throttle sleep dahil, FPS'den çıkarılmaz.

## HIZ-1 scoped kanıt (ölçüm aralığında pause/sample yok)

- accel.vulkan_shape.prepare / static_upload / record: warm stable cinematic'de gerçek record çağrısı bulunur, static upload/fallback tekrar gözlenmez; timed window CPU demand yok.
- anim.authoring.pose / secondary / cpu_skin / cpu_demand ve model no-samples get cpu_skin_deferred_meshes / cpu_skin_updated_meshes: actual steady playback visible GPU meshes defer=visible>0, hidden mesh count>0 ve CPU updated=0. Sonra pause ve samples=true açık on-demand CPU güncellemesi, cpu_samples_fresh=true ve görünür gerçek world positions bağımsız Python referansından ≤0,5 mm. GPU cihaz pozisyon doğrudan geri okunmuyor (gpu_readback=false), bunu GPU readback olarak saymıyoruz.
- render.cpu.accum_invalidate ve render.cpu.accum_clear: Material boyunca invalidation olabilir; gerçek CPU görüntü temizliği warm window'da olmamalı.
- anim.renderer.graph, anim.renderer.state, render.hair.upload, accel.renderer.backend_geometry, render.stylize.aov_pull ve loop.scene_update, loop.timeline_post_update ve loop.* / accel.* / render.* diğer ham scope kayıtları. Nested scopes otomatik toplanarak sahte exclusive frame süresi türetilmez; her count / total / mean / max ayrı. Scope yokluğu sayı sıfır diye gösterilmez. Perf profili ölçülen window sonrasında AMA timeline.pause öncesi okunur; pause/sample CPU güncellemesi steady profile'a karışmaz.

## Kürk kökü regresyonu (FPS ölçümüne DAHİL DEĞİL)

128 guide×4 child kısa test groom, actual cinematic skin üzerinde. hair.get(include_strands=true) gerçek guide root world points, same held frame exact baked endpoint + gerçek effort/swing/abd/skin palette/actor transformdan bütün posed skin üçgenleri. Actual nearest triangle (skin_contact.ExactNearest) max guide root uzaklığı ≤0,3mm; skin CPU sample parity ≤0,5mm ve cpu_samples_fresh. Rest vs gerçek selected roll playback sonrası held karede guide hareket max>10mm; source authored_clip ve gerçek frame>0. Aktif roll'de üç bracket denemesi: hair sample ve get aynı timeline kare ise ayrıca aynı gerçek ölçüm; farklı kareye denk geldiğinde FRAME_CROSSED, ölçülmüş gibi gösterilmez. IPC procedural GPU child koordinatlarını sunmadığından GPU child doğrudan yeni HIZ canlı ölçümü değildir; K-1A'nın ayrı gerçek GPU fixture'ı önceki ölçüm, root shader değişmedi. Rapor açıkça NOT_AVAILABLE, görüntü/kürk canlı kabulü mevcudiyet sınırında.

## Mevcut offline sonuç

Değişmeyen RTANAT01 80.583.629 B, 55 joint, gerçek 5 parça source ve endpoint/weight/effort/flesh/abd testleri PASS; 4 arşiv motion matrix bit eşit Python, en büyük float32-double transport farkı 0,000419 mm. Çıkış 0, AST parse PASS. Ayrıntı docs/dev/.captures/hiz1_review/offline_verification.json. HIZ-1 canlı FPS, CPU cache/defer kanıtları, xray/pose/guide roots NOT_RUN. Kullanıcı gerçek build'den sonra tek test command ile rapor alınmalıdır.
