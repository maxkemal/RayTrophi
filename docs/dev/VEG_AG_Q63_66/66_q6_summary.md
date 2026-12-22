# Parti 66 / Q6 — Yakın / Game / Scatter / Kart Maliyet ve Öncelik Özeti

> **Betik:** [part66_q6_summary.mjs](../../../scripts/vegetation/quality_ag/part66_q6_summary.mjs)
> **Girdi kanıtları:** [VEG_LOD_MEASUREMENTS_BATCH.md](../VEG_LOD_MEASUREMENTS_BATCH.md) (`12` tür), [VEG_MIP_ALPHA_LOSS_BATCH.md](../VEG_MIP_ALPHA_LOSS_BATCH.md) (`6` tür), Parti `61–65`.

## 1. Senaryo Bazlı Üçgen & Doku Okuma Tahmini (GPU Süresi Boş)

| Senaryo | Örnek | Üçgen / Örnek | Toplam Üçgen | Doku Okuma / px | Canlı GPU (ms) |
|---|---:|---:|---:|---:|---|
| `leafless_control` | 1 | 63248 | 63248 | 1 | *(boş — Codex ölçecek)* |
| `single_tree_near` | 1 | 215772 | 215772 | 3 | *(boş)* |
| `dense_grove_game_lod` | 64 | 65000 | 4160000 | 2 | *(boş)* |
| `far_card_impostor` | 256 | 4 | 1024 | 1 | *(boş)* |

## 2. En Yüksek Getirili İlk 3 Uygulanabilir Değişiklik

1. **Seyrek taçlar için mip alfa-kapsam koruması:** Örneğin `Aleppo Pine` `mip 4 (12×12)` seviyesinde `0.8506` kapsam (`1.162×` telafi ölçeği) — uzak siluet seyrelmesini en yüksek getiriyle önler.
2. **Tek-alan yaprak damar haritası (`height` → `normal` + `thickness`):** Game (`512²`, `3 MB`) ve Sinematik (`1024²`, `12 MB`) arasında ortak, `mip 2`'de kayıpsız (`0.1047 → 0.1048`).
3. **Enerji koruyan iki yüzlü ince yaprak geçirgenliği (`Q1`):** Ön/arka ışıkta `(1 - T)` / `T` difüz paylaşımı (`63_q1_analytic.json`, `48/48` korundu).
