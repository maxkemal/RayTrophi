# At Yürüyüş Açıları ve Kemik Boy Oranı

> **Durum:** Güncellendi (D-1 madde 4 — 2026-12-30). Yalnız ölçüm ve literatür özetidir; iskelete (`rigs/horse.json`) dokunulmadı.

## 1. Düzeltme Notu (`TESLIM: H-1` vs. Önceki Dosya)

- `TESLIM: H-1` özetinde **He (2023)** (`femur/tibia = 1.123` vs. rig `0.733`) geçerken, sonraki bir ajan yazımında (`CEVAP: H-1 (HELYUM madde 4)`, `AJAN_KOORDINASYON.md:230`) `HORSE_GAIT_ANGLES.md` üzerine yazılarak hem **PeerJ (2023)** yürüyüş adım-filtresi sınırları tablosu hem de **He, Banks & Biedrzycki (2023)** değerleri dosyadan düştü.
- Bu sürüm her iki doğrulanmış kaydı geri koyar ve tam metni/tablosu doğrudan okunmamış her kaynağı **`doğrulanmadı`** olarak işaretler.

## 2. Yürüyüş Adım-Filtresi Sınırları (PeerJ, 2023)

> **Önemli:** Aşağıdaki değerler **adım filtresi sınırlarıdır (stride-filter bounds)**; düz hat yürüyüşü için **ortalama ± SS (mean ± SD) ROM değildir**.

| Eklem | Yürüyüş (adım filtresi sınırı) | Not |
|---|---|---|
| Kalça (Hip) | `>10°` – `<33°` | Stride-filter bounds (ROM ortalaması değildir) |
| Diz (Stifle) | `>25°` – `<57°` | Stride-filter bounds (ROM ortalaması değildir) |
| Topuk (Hock) | `>25°` – `<55°` | Stride-filter bounds (ROM ortalaması değildir) |

- Kaynak: **PeerJ (2023)** (tam metin/tablo yerel depoda yok; yazar/sayfa bilgisi eklenmeden bırakıldı).
- Tırıs ve dörtnal için doğrulanmış eklem açısı tablosu eklenmedi (boş bırakıldı; uydurulmaz).
- Motor kabul hedefleri (`ANATOMY_WORK_PACKAGES.md` H-1): yürüyüş/tırıs kalça bükülmesi `≤ 50°`, dörtnal `≤ 60°` — bunlar kas sınırından türetilmiş motor hedefleridir, yayın değeri değildir.

## 3. Femur / Tibia Boy Oranı

### 3.1. Mevcut Rig Ölçümleri (`rigs/horse.json`)

| Segment | Eklem aralığı | Uzunluk (m) |
|---|---|---:|
| Femur (uyluk) | `{side}_hind.upper` → `{side}_hind.lower` | `0.3068` (`~0.307`) |
| Tibia (kaval / gaskin) | `{side}_hind.lower` → `{side}_hind.wrist` | `0.4189` (`~0.419`) |
| Metatarsus (tarak) | `{side}_hind.wrist` → `{side}_hind.toe` | `0.3900` |

- **Uyluk / kaval oranı (F/T):** `0.3068 / 0.4189 = 0.732` (yuvarlanmış: `0.307 / 0.419 ≈ 0.733`).
- **Kaval / uyluk oranı (T/F):** `0.4189 / 0.3068 = 1.366`.
- Sol ve sağ bacak birebir simetriktir.

### 3.2. Literatür Karşılaştırması

| Kaynak | Femur | Tibia | F/T Oranı | Doğrulama durumu |
|---|---:|---:|---:|---|
| **He, Banks & Biedrzycki (2023)**, *PLOS ONE* (CT SSM) | `460.6 mm` | `410.3 mm` | `1.123` | Doğrulandı (görev/önceki teslim kaydı; yerel PDF yok) |
| **Rig** (`rigs/horse.json`) | `306.8 mm` (`0.307 m`) | `418.9 mm` (`0.419 m`) | `0.732` (`0.733`) | Doğrulandı (rig ölçümü) |
| Bone Identification (*Equus caballus* osteoloji aralığı) | `305–532 mm` | `279–472 mm` | `~1.09–1.13` (uçlar arası kaba oran) | **`doğrulanmadı`** (tam metin/tablo doğrudan okunmadı) |
| Payne et al. (2005), *Journal of Anatomy*, "Functional specialisation of pelvic limb anatomy in horses (*Equus caballus*)" | — | — | — | **`doğrulanmadı`** (tam metin/sayfa doğrudan okunmadı) |
| Stubbs et al. (2006) ölçüm protokolü | — | — | — | **`doğrulanmadı`** (tam metin/tablo doğrudan okunmadı) |

### 3.3. Değerlendirme

- **He, Banks & Biedrzycki (2023)** CT SSM değerleriyle kıyaslandığında rig'deki **femur (`306.8 mm`)** yaklaşık `%33` kısadır (`460.6 mm` yerine), **tibia (`418.9 mm`)** ise yakındır (`410.3 mm`).
- Sonuç olarak **`F/T = 0.733`** (`0.307 / 0.419 m`), referans **`1.123`** oranının belirgin biçimde altındadır. Kısa uyluk kolu aynı ayak açıklığı için kalçada daha büyük dönme açısı üretir ve diz–topuk katlanmasını etkiler.
- Bu madde yalnız **rapordur**; iskelete (`rigs/horse.json`) dokunulmadı.

## 4. Kas `source` Alanları Notu

- `D-1 madde 4` gereği **16 kasın `source` alanını arama durduruldu**; önceki durumda (`16/16` boş / `draft`) bırakıldı.
