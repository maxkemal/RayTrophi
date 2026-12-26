# Ada Karakter Dökümü — RoadValley Kaynak Envanteri (A11)

> **Durum:** REFERANS — 2026-12-23 · Kaynak: [`RoadValley.rtp`](../../RayTrophiStudio/assets/scenes/son_sinyal_roadwalley/RoadValley.rtp) (yalnız okunur inceleme, hiçbir RoadValley dosyası değiştirilmedi).

## 1. Özet Tablo (Oyuncu ve NPC Karakterleri)

RoadValley projesinde karakter modelleri doğrudan `RoadValley.rtp.bin` içine gömülü (`importedModelContexts`) ve `game_design.components` altında `npc_agent` olarak tanımlıdır.

| Rol / Kimlik (RoadValley) | Model / Gövde | İskelet (Düğüm) | Animasyonlar | Lisans | Üçgen / Doku | Ada Hikâyesi Karşılığı & Değişiklik |
|---|---|---|---|---|---|---|
| **Oyuncu** (`player`, `character: ""`) | Birinci şahıs kapsül (`1,72 m` boy, `0,29 m` yarıçap) + el modeli `importName="5"` (`h2`, `m4a1`) | `h2_skeleton` (`115` düğüm, FP eller + silah) | FP tutuş/ateş/şarjör (`son_sinyal.reload_*`) | `UNKNOWN` (Sketchfab `ab25487b58b043d09a956bcac5cbf842.fbx`) | `RoadValley.rtp.bin` gömülü; silahsız yürüyüş için el mesh'i ayrılmalı | **Yürüyüşçü (Oyuncu):** `m4a1` ve atış/şarjör bağlamı kapatılır; `character_controller` (1,72 m kapsül, `air_control: 0.32`, adım sesleri) aynen kullanılır. |
| **İç Muhafız** (`swat_guard_indoor`, `character: "12"`) | `Armature` + `Ch15` (gömülü `RoadValley.rtp.bin`) | Mixamo `mixamorig:*` (`68` düğüm) | `12_Idle`, `12_Run`, `12_WalkBack`, `12_Kneel`, `12_Fire`, `12_Dying`, `12_Collapse`, `12_Stumble` | `UNKNOWN` (Mixamo `Ch15` / arşiv kontrolü gerekli) | `RoadValley.rtp.bin` gömülü *(doğrudan disk GLB yok; dışa aktarılacak)* | **İstasyon Görevlisi:** Silah kaldırılır, iş tulumu / yağmurluk renk tonuna çekilir; yalnız `Idle`, `Walk`, `Kneel` (onarım) klipleri kullanılır. |
| **Dış Muhafız (×10)** (`swat_guard_outdoor`..`09`, `character: "10,16..32"`) | `Armature` + `Soldier_body` / `Soldier_head` | Mixamo `mixamorig:*` (`74` düğüm) | `10_ReadyIdle`, `10_ReadyWalk`, `10_ReadyBack`, `10_ReadyCrouch`, `10_CrouchAction`, `10_Dying`, `10_Collapse` | `UNKNOWN` (Mixamo `swat_rifle` arşivi: `E:/3d model_arsiv/characters/mixamo_arsiv/swat_rifle/`) | `RoadValley.rtp.bin` gömülü *(her kopya aynı 74 düğümlü rig)* | **Balıkçı / Yürüyüşçü:** Silah sökülür, tek taban rig paylaşılır; materyal renk farkıyla (lacivert/haki/sarı yağmurluk) sahilde balıkçı ve patikada yürüyüşçüye dönüştürülür. |
| **Nöbetçi Robot (×2)** (`ss_sentry`, `ss_sentry_east`, `character: "8","9"`) | `R07` (`R07_Body`, `tracks`, `wheel_L0..`) | Özel mekanik (`25` düğüm) | `8_Idle`, `8_Patrol`, `8_Alert`, `8_Aim`, `8_Fire`, `8_Shutdown` | `UNKNOWN` (`RayTrophiStudio/assets/scenes/son_sinyal/R07.glb`, `6,9 MB`) | `R07.glb` / `Relay07.glb` (ayrıca `RoadValley.rtp.bin` gömülü) | **İstasyon Bakım Dronu (isteğe bağlı):** `Aim`/`Fire` çıkarılıp yalnız `Idle`/`Patrol`/`Shutdown` bırakılırsa istasyonda arızalı bakım robotu olarak yeniden kullanılabilir. |

*Not:* `RoadValley.rtp` içinde `animationGraphs` boştur (`0`); NPC klipleri doğrudan `npc_agent.animations` sözlüğü üzerinden oynatılır.

## 2. Ses Envanteri (`game_design.audio_cues` — 25 kayıt)

| Kategori | Cue ID'leri | Kullanım (Ada) |
|---|---|---|
| **Adım sesleri (11)** | `son_sinyal.player_footstep`, `step_grass`, `step_rock`, `step_mud`, `step_ice`, `step_snow`, `step_snow_packed`, `step_water`, `step_wood`, `step_metal`, `step_concrete`, `step_wet` | **Doğrudan alınır** (sahil kumu/ıslak, orman çim/çamur, dere suyu, köprü ahşap, istasyon metal/beton). |
| **İstasyon / Arayüz (4)** | `ss_ops_key`, `ss_ops_accept`, `ss_ops_reject`, `son_sinyal.sentry_powerdown` | **Doğrudan alınır** (telsiz dolabı tuş ve görev tamamlandı sesleri). |
| **Nefes / Hareket (1)** | `son_sinyal.exhale` (`breath`, `0.9 s`) | **Doğrudan alınır** (yokuş yukarı yorgunluk / rüzgârda nefes). |
| **Çatışma (çıkarılacak, 9)** | `player_fire`, `guard_fire`, `impact`, `impact_damped`, `reload_open`, `reload_close`, `case_eject`, `bullet_whiz` | **Ada'da kullanılmaz.** |

`RoadValley_audio/` klasöründe 57 `.wav` dosyası mevcut (`audio_asset_1.wav`..`178.wav` ve `roadvalley_blast_close.wav`).

## 3. Lisans ve Dağıtım Uyarısı

- `RoadValley.rtp` içindeki hiçbir karakterde (`h2`/Sketchfab, `Ch15`/Mixamo, `Soldier`/Mixamo, `R07`) gömülü lisans metni doğrulanmadı (`UNKNOWN`).
- **Yayın öncesi:** Halka açık Player sürümünden önce Mixamo/Sketchfab kaynak lisansları tek tek doğrulanmalı; özellikle `ab25487b58b043d09a956bcac5cbf842.fbx` (Sketchfab FP kollar) açık kaynak/ticari uygunluk kontrolü gerektirir.
