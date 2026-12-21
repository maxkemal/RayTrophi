# Seyrek ve Geniş Taçlarda Mip Alfa Kapsamı Kaybı (Parti 10)

> **Durum:** Çevrimdışı referans analiz paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, `three@0.187.0`).
> **Kapsam:** 3 **seyrek taç** (`Scots Pine`, `Aleppo Pine`, `Gray Pine`) + 3 **geniş taç** (`English Oak`, `Weeping Willow`, `American Basswood`) × seed `1/7/42` × 8 azimut yön (`192×192` → `3×3`, 7 mip seviyesi) + ham yaprak atlası mip zinciri. Çekirdek, shader, UI, katalog ve runtime dosyalarına dokunulmadı.
> **Üretim betiği:** [export_mip_alpha_loss.mjs](../../scripts/vegetation/export_mip_alpha_loss.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/mip_alpha_loss/manifest.json)

---

## 1. Seed 1 Özet Tablosu (8-Yön Ortalama `cutoff=0.50`)

| Tür | Taç Sınıfı | Ham Atlas M0 | Atlas M3 Koruma | 8-Yön M0 | M2 (`48×48`) Koruma | M3 (`24×24`) Koruma | M4 (`12×12`) Koruma | M3 Telafi Ölçeği (`s*`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Aleppo Pine** | seyrek | 0.234295 | 1.0441 | 0.118422 | 1.0215 | 1.0004 | **0.8506** | 1.0339 |
| **Scots Pine** | seyrek | 0.254482 | 1.0515 | 0.194743 | 1.0485 | 1.0517 | 0.9714 | 1.0000 |
| **Gray Pine** | seyrek | 0.302647 | 1.0100 | 0.246168 | 1.0411 | 1.0118 | 0.9804 | 1.0259 |
| **English Oak** | geniş | 0.547550 | 1.0001 | 0.189026 | 1.0699 | 1.0631 | **1.0094** | 1.0000 |
| **Weeping Willow** | geniş | 0.518959 | 1.0020 | 0.224508 | 1.0311 | 1.0052 | 0.9976 | 1.0162 |
| **American Basswood** | geniş | 0.497547 | 1.0059 | 0.247782 | 1.0321 | 1.0200 | 0.9867 | 1.0081 |

## 2. Kritik Karşılaştırma: `Aleppo Pine` (Seyrek) vs `English Oak` (Geniş)

| Mip | Boyut | `Aleppo Pine` (`0.43` / `0.50` / maks. kayıp@`0.50` / `s*`) | `English Oak` (`0.43` / `0.50` / maks. kayıp@`0.50` / `s*`) |
|---:|---|---|---|
| 0 | `192×192` | `1.0000` / `1.0000` / `%0.00` / `1.000×` | `1.0000` / `1.0000` / `%0.00` / `1.000×` |
| 1 | `96×96` | `1.0472` / `1.0472` / `%-4.20` / `1.000×` | `1.1173` / `1.1173` / `%-9.98` / `1.000×` |
| 2 | `48×48` | `1.0555` / `1.0215` / `%0.89` / `1.036×` | `1.1311` / `1.0699` / `%-4.57` / `1.000×` |
| 3 | `24×24` | `1.0518` / `1.0004` / `%1.88` / `1.034×` | `1.1438` / `1.0631` / `%-5.97` / `1.000×` |
| 4 | `12×12` | `1.0113` / **`0.8506`** / **`%19.59`** / **`1.162×`** | `1.1101` / `1.0094` / `%2.96` / `1.018×` |
| 5 | `6×6` | `0.5852` / **`0.4692`** / **`%54.05`** / **`1.793×`** | `1.2490` / `0.9877` / `%23.08` / `1.015×` |
| 6 | `3×3` | `0.9385` / `0.9385` / `%8.10` / `2.715×` | `0.5895` / `0.5895` / `%45.47` / `1.597×` |

## 3. Sonuç

- **`0.43` ↔ `0.50` ayrışması mip zincirinde belirginleşiyor:** Parti 9'da mip 0'da `0.0` olan fark, **Aleppo Pine** gibi seyrek taçlarda `mip 4 (12×12)`'de **`%19.59`** kayba (`1.162×` telafi), `mip 5 (6×6)`'de **`%54.05`** kayba (`1.793×` telafi) ulaşıyor.
- **Geniş taçlar** (`English Oak`, `Weeping Willow`, `American Basswood`) `mip 4`'e kadar `0.987–1.009` koruma ile kararlı; kayıp esasen `mip 5–6`'da (çok küçük ekran boyutunda) başlıyor.
- Bu veriler, `foliage-mips.js` tarzı **mip başına kapsam koruyucu alfa ölçeklemesinin** özellikle seyrek çamlarda öncelikli olduğunu doğruluyor.
