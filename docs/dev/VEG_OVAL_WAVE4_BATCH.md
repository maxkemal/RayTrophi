# `oval/furrowed` Doğrulama ve `oval_wave4` Referans Paketi (Parti 21)

> **Durum:** Çevrimdışı doğrulama ve referans paketi hazır (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kaynak liste:** [missing_trees_scan.json](../../tests/vegetation_fixtures/birch_wave1/missing_trees_scan.json) (Parti 19 taraması — **tarihsel olarak dokunulmadan bırakıldı**).
> **Üretim betiği:** [export_oval_wave4.mjs](../../scripts/vegetation/export_oval_wave4.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/oval_wave4/manifest.json)

---

## 1. Özet Sonuç (12 Aday)

- **Dışa aktarılan (`exportedSpecies`):** **11 / 12** (seed `1/7/42` profil, reçete, geometri/sınır özeti, yaprak atlas ref, kabuk örnek istatistikleri ve SHA-256 özetleriyle `tests/vegetation_fixtures/oval_wave4/<slug>/` altında).
- **Özel kök/büyüme yolu nedeniyle ayrılan (`heldBackSpecies`):** **1 / 12** (`Cariniana legalis` — `crownForm.buttress=true`).

---

## 2. Dışa Aktarılan 11 Tür (`oval/furrowed`)

Tümü `grow.js`'de türe özgü kol içermez, `nativeBark=null` (genel `bark-patterns.js` `furrowed` kırılma yoluna düşer), `broadleaves.js` tablosunda yoktur, `margin="native"`, `spire=false`, `tiers=0`, `buttress=null`, `bole=null`, `lowerDrop=0`, `habit="natural"`, `organ="native"`, `arrangement!="opposite"`, `branchCards="off"`.

| Tür | `foliage.form` | Ek Yaprak Bayrağı | `forkStart` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---|---|---:|---:|---:|
| **Camphor Tree** | `ovate` | **`arcuate=true`** ⚠️ | `null` → `0.17` | 24891 / 160044 | 24941 / 160244 | 24894 / 160056 |
| **Chinese Tallow Tree** | **`diamond`** ⚠️ | — | `null` → `0.17` | 18545 / 120196 | 18240 / 118976 | 18319 / 119132 |
| **Fremont Cottonwood** | **`triangle`** ⚠️ | — | `null` → `0.17` | 19285 / 126420 | 19302 / 126328 | 19284 / 126416 |
| **Grey Willow** | `obovate` | — | `null` → `0.17` | 12969 / 90852 | 13104 / 91392 | 13028 / 91088 |
| **Japanese Elm** | `elm` | — | `null` → `0.17` | 24002 / 154216 | 24088 / 154720 | 23764 / 153264 |
| **Japanese Linden** | `cordate` | `pointedHeart=true` | `null` → `0.17` | 23704 / 148832 | 23628 / 148688 | 23686 / 148920 |
| **Large-leaved Lime** | `cordate` | `pointedHeart=true` | `null` → `0.17` | 24857 / 155844 | 24750 / 155256 | 24835 / 155756 |
| **Lombardy** | **`triangle`** ⚠️ | — | `crownForm` (bkz. JSON) | 16715 / 119948 | 16591 / 119772 | 16572 / 120176 |
| **Sal** | `ovate` | — | `null` → `0.17` | 14088 / 98208 | 14168 / 98528 | 14226 / 98600 |
| **Silver Lime** | `cordate` | `pointedHeart=true` | `null` → `0.17` | 21828 / 139568 | 21480 / 138176 | 21579 / 138572 |
| **Water Tupelo** | `ovate` | — | `null` → `0.17` | 17841 / 121540 | 17875 / 121516 | 17980 / 122096 |

### C++ Paritesi İçin Önemli Notlar
1. **`triangle` yaprak formu:** `Fremont Cottonwood` ve `Lombardy` `foliage.form="triangle"` kullanıyor — katalog açılışından önce `PttLeaves.cpp` / `BladeKind` desteği kontrol edilmeli.
2. **`diamond` yaprak formu:** `Chinese Tallow Tree` `foliage.form="diamond"` kullanıyor (`oval_wave3`'teki `White Alder` ile ortak). Ayrıca `Chinese Tallow Tree`, `White Beam` ile üç tohumda aynı toplam yaprak/üçgen sayısına sahip (`18545/120196`, `18240/118976`, `18319/119132`).
3. **`arcuate=true`:** `Camphor Tree` kavisli damar bayrağı (`arcuate=true`) taşıyor.
4. **`cordate` + `pointedHeart=true`:** `Japanese Linden`, `Large-leaved Lime` ve `Silver Lime`.
5. **`Grey Willow`:** Adında "Willow" geçmesine rağmen `grow.js` salkım söğüt koluna girmiyor; `oval/furrowed` + `obovate` genel yolunda.
6. **`forkStart`:** `10/11` türde `crownForm.forkStart=null` → `0.17` varsayılanı (`grow.js:2305-2325`); `Lombardy` ise kendi `crownForm` değerini kullanıyor.

---

## 3. Özel Yol Gerektirdiği İçin Ayrılan (1 Tür)

| Tür | `foliage.form` | Engel | Not |
|---|---|---|---|
| **Cariniana legalis** | `ovate` | `crownForm.buttress=true` | Destek kökleri etkinleştiriyor; `forkStart=null` |

*(Ortak çekirdek, katalog, UI, üretilen `.inl`, proje dosyaları, ortak testler ve Parti 19 `missing_trees_scan.json` değiştirilmedi.)*
