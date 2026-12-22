# `oval/smooth` Doğrulama ve `oval_wave3` Referans Paketi (Parti 20)

> **Durum:** Çevrimdışı doğrulama ve referans paketi hazır (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kaynak liste:** [missing_trees_scan.json](../../tests/vegetation_fixtures/birch_wave1/missing_trees_scan.json) (Parti 19 taraması — **tarihsel olarak dokunulmadan bırakıldı**).
> **Üretim betiği:** [export_oval_wave3.mjs](../../scripts/vegetation/export_oval_wave3.mjs)
> **Manifest:** [manifest.json](../../tests/vegetation_fixtures/oval_wave3/manifest.json)

---

## 1. Özet Sonuç (12 Aday)

- **Dışa aktarılan (`exportedSpecies`):** **10 / 12** (seed `1/7/42` profil, reçete, geometri/sınır özeti, yaprak atlas ref, kabuk örnek istatistikleri ve SHA-256 özetleriyle `tests/vegetation_fixtures/oval_wave3/<slug>/` altında).
- **Özel büyüme yolu nedeniyle ayrılan (`heldBackSpecies`):** **2 / 12** (`Giant Yellow Fig`, `Wild Fig` — her ikisi de `crownForm.buttress=true`).

---

## 2. Dışa Aktarılan 10 Tür (`oval/smooth`)

Tümü `grow.js`'de türe özgü kol içermez, `nativeBark=null` (genel `bark-patterns.js:510-520` `case 'smooth':` yoluna düşer), `spire=false`, `tiers=0`, `buttress=null`, `bole=null`, `habit="natural"`, `organ="native"`, `arrangement!="opposite"`, `branchCards="off"` ve `crownForm.forkStart=null` (varsayılan `0.17`, `grow.js:2305-2325`).

| Tür | `foliage.form` | `margin` | `broadleaves.js` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) |
|---|---|---|---|---:|---:|---:|
| **Breadfruit** | `lobed` ⚠️ | `native` | **Evet** (`crown`+`blade`+`defaults`) | 16846 / 112024 | 16870 / 112120 | 16754 / 111656 |
| **Grey Alder** | `ovate` | `native` | Hayır | 22900 / 145936 | 22562 / 144424 | 22657 / 144804 |
| **Japanese Blue Oak** | `ellipse` | `native` | Hayır | 22577 / 142244 | 22517 / 142324 | 22550 / 142456 |
| **Japanese Hornbeam** | `ovate` | `native` | Hayır | 20709 / 133012 | 20428 / 131888 | 20491 / 132140 |
| **Karaka** | `ellipse` | `native` | Hayır | 22900 / 145936 | 22562 / 144424 | 22657 / 144804 |
| **Oriental Hackberry** | `elm` | `native` | Hayır | 10159 / 77564 | 10209 / 77764 | 10220 / 77648 |
| **South American Sapote** | `cordate` (`pointedHeart`) | `native` | Hayır | 11152 / 83936 | 11169 / 84164 | 11234 / 84264 |
| **White Alder** | `diamond` ⚠️ | `serrate` | Hayır | 22900 / 145936 | 22562 / 144424 | 22657 / 144804 |
| **White Beam** | `ellipse` | `native` | Hayır | 18545 / 120196 | 18240 / 118976 | 18319 / 119132 |
| **White Stinkwood** | `pointed` | `native` | Hayır | 18591 / 120732 | 18627 / 121036 | 18470 / 120248 |

### C++ Paritesi İçin Önemli Notlar
1. **`Breadfruit`:** `broadleaves.js` tablosunda kayıtlı (`crown: {lower:1.21, upper:1.05, fork:0.76, tip:-0.08}`, `blade: {petiole:0.114}`, `leafFold:0.21`, `leafTwist:0.12`, `veins:1`, `spots:0.09`) **ve** `foliage.form="lobed"`. Katalog açılışında bu iki alan birlikte kontrol edilmeli.
2. **`White Alder`:** `foliage.form="diamond"` + `margin="serrate"` (`TreeProfiles.h` `BladeKind` listesinde `Diamond` ayrıca yoksa kontrol gerekir).
3. **`Grey Alder`, `Karaka`, `White Alder`:** Üç tohumda da aynı toplam yaprak/üçgen sayısına (`22900/145936`, `22562/144424`, `22657/144804`) sahip — farkları yaprak atlası (`form`/`margin`) ve renk/doku katmanlarında.
4. **Unicode / UTF-8 tarama notu:** Parti 19 `missing_trees_scan.json` tarihsel olarak korundu; bundan sonraki taramalarda C++ UTF-8 kaçışları çözülerek `Erman’s Birch` tek tür sayılacaktır.

---

## 3. Özel Yol Gerektirdiği İçin Ayrılanlar (2 Tür)

| Tür | `foliage.form` | Engel | Not |
|---|---|---|---|
| **Giant Yellow Fig** | `obovate` | `crownForm.buttress=true` | Destek kökleri etkinleştiriyor; `forkStart=null` |
| **Wild Fig** | `oblong` | `crownForm.buttress=true` | Destek kökleri etkinleştiriyor; `forkStart=null` |

*(Ortak çekirdek, katalog, UI, üretilen `.inl`, mevcut testler ve Parti 19 `missing_trees_scan.json` dosyasına dokunulmadı.)*
