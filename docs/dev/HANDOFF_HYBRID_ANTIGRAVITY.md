# Devir: hibrit raster işleri → Antigravity

> **Durum:** AKTİF — 2026-12-25, Claude'dan Antigravity'ye. Kod yazılmadı, yalnız ölçüldü.

Önce oku: `CLAUDE.md`, `AJAN_KOORDINASYON.md` §1–§2, `HYBRID_RASTER_COST_ROADVALLEY.md` (ölçümler).
C++ derlemesini kullanıcı alır. Commit yok, `git add -A` yok: ağaçta başka ajanların işi var.
İşleri sırayla yap; her iş ayrı parti, sonunda `NEXT_BUILD_CHECKS.md`.

## Dosya sahipliği (pano §1'e istisna)

- Yama değil, **doğrudan kaynağa yaz**: `MaterialPreviewProbeField.cpp`, `RayFusionBounce.cpp`, `RayFusion/ProbeField.{h,cpp}`,
  `rayfusion_probe_bounce.glsl`, `RtPlayerIpcPolicy.h` bu iş boyunca Antigravity'nin.
- 26 Aralık: `material_preview_*` ve `MaterialPreviewShadow.cpp` de devredildi; `PROBE_READ.patch` doğrudan uygulanabilir.
  Commit edilmemiş işin üstüne yaz, geri alma. `material_preview_frag` tek geçişli çizimde `RT_VISIBILITY_RESOLVE`
  türeviyle de derlenir: bütün türevleri derle, `visibility_*` ile uyumunu bozma.
- Player'ı kendi geçici kopyanla açabilirsin; başka bir Studio/Player açıkken ölçme.

## İş 1 — Prob alanı sürekli sıfırlanıyor (önce bu)

- Belirti: sıçrama açıkken oyuncu dursa bile saniyede ~14 sert sıfırlama, 3564 probun 32–1250'si geçerli.
- Yer: `source/src/Viewport/MaterialPreviewProbeField.cpp`, `hardSignature` (~satır 513) `bounceSignature`
  içeriyor; imza `source/src/Viewport/RayFusionBounce.cpp` (~350) tüm tabloların hash'i.
- Önce ayır: imzaya giren parçalardan (hit, malzeme, ışık, emissive, güneş) hangisi her karede değişiyor?
  Silah salınımı yalnız TAHMİN. Parça başına sayaç ekle, `rayfusion.bake_counters`'ta göster.
- Düzelt: taşınma ve şiddet değişimi `refresh` (yumuşak) olsun. `invalidate` (sert) yalnız gök, geometri
  kümesi, üretici türü ve sıçramanın açılıp kapanması için kalsın.
- Kabul: sıçrama açık, oyuncu duruyor ve yürüyor; geçerli ≥ 3200/3564, `cause_bounce` artsa da sert
  sıfırlama 0. Işık kapatılınca dolaylı ışık birkaç saniyede sönmeli.
- Sinsi hata: alan dolu ama BAYAT. Işığı kapatma testini atlama.

## İş 2 — Güneş her seferinde hesaba katılsın

- `source/shaders/rayfusion_probe_bounce.glsl` ~419 ve ~470: ışıklardan biri rastgele seçiliyor (RoadValley'de 6).
- Directional ışığı her isabette hesapla, kalanlardan birini rastgele seç; olasılık çarpanını buna göre
  düzelt, yoksa parlaklık kayar. Bir ek gölge ışını demek: ışın bütçesini de güncelle (İş 1 dosyası, 192).
- Bu dosyayı ekran GI ve yansıma da kullanıyor; include eden bütün shader'ları derle
  (bayraklar `compile_shaders.ps1`'den), `.spv`'yi iki shader klasörüne koy.

## İş 3 — Prob okuması pahalı

- Işın izleme 0,2–0,4 ms; main_pass içindeki 8 komşu okuması +2–4 ms. Yarım çözünürlükte ayrı geçiş ya da
  daha az komşu dene. Kabul: 1080p'de toplam prob maliyeti < 1,5 ms, kenarda ışık sızıntısı yok.

## İş 4 — Küçük ölçümler

- `rayfusion.set_reflections` ve `set_screen_gi` Player izin listesinde yok (`source/src/Api/RtPlayerIpcPolicy.h`).
  Ekle, sonra ıslak yolda yansımayı ölç.
- RT gölge açıkken `advance_ms` ~1 ms+ artıyor; CPU tarafında hangi iş, `perf.list` ile bul.

## Ölçüm yöntemi

Player, 1920×1080, `--project <RoadValley.rtp kopyası> --continuous --pacing 0 --no-hud`; kendi
`RAYTROPHI_IPC_INSTANCE` adın. Ayarlar `player.operator operation="render.configure"` (`presentation_tier`,
`rt_shadow`, `probe_enabled`, `probe_producer`, `probe_bounce`). Yürütme `game.input_inject`. `camera.dolly`
oyuncuyu OYNATMAZ. GPU saati ~1,9 GHz değilse sayı geçersiz. Sonda `fast_raster`'a dön, geçici kopyayı sil.
