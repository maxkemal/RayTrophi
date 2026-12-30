# GÖZ-1 · Göz çevresi katlanma tanısı (HELYUM, 2026-12-30)

> **Durum:** Kök neden doğrulandı; yalnız veriyle `>25° == 0` hedefine ulaşılamıyor. `body_cage.py` + `BodyCage.cpp` değişikliği için onay bekleniyor (dosya değiştirilmedi).

## 1. Göz ölçüsü küçülünce katlanma bitiyor mu?

**Hayır, artıyor** (at, sol göz merkezinden 7 cm yarıçap):

| Göz ölçeği (`radius/width/height`) | `>25°` kenar | `>90°` kenar | En büyük açı | Ters yüz |
|---:|---:|---:|---:|---:|
| `1.00` | 102 | 14 | 179.5° | 2 |
| `0.85` | 108 | 19 | 176.2° | 1 |
| `0.70` | 114 | 20 | 175.7° | 2 |
| `0.50` | 134 | 21 | 171.0° | 3 |
| `0.30` | 148 | 16 | 172.7° | 5 |
| `0.10` | 227 | 26 | 154.9° | 6 |

## 2. 11 dört ayaklıda aynı ölçüm (7 cm yarıçap, sol göz)

| Tür | `>25°` | `>90°` | En büyük açı | Ters yüz |
|---|---:|---:|---:|---:|
| bear | 104 | 4 | 129.8° | 0 |
| horse | 102 | 14 | 179.5° | 2 |
| red_deer | 122 | 15 | 178.7° | 4 |
| puma | 151 | 14 | 163.3° | 4 |
| wolf | 170 | 11 | 172.8° | 1 |
| dog | 336 | 21 | 166.0° | 1 |
| hare | 355 | 52 | 176.5° | 5 |
| lynx | 410 | 34 | 172.1° | 9 |
| jackal | 413 | 26 | 151.4° | 2 |
| fox | 465 | 30 | 173.4° | 6 |
| cat | 929 | 98 | 178.7° | 16 |

## 3. Kök neden

- `sculpt` kapalıyken bile katlanma aynı (`114` kenar, `178.2°`, `flip=2`).
- At `102` kenarın dağılımı: **`(0,0)` Body–Body = 67** (en kötü 10 kenarın tamamı burada, 179.5° ve 178.2°), `(0,2)` = 19, `(2,2)` = 16.
- `body_cage.py:210-218` (`BodyCage.cpp` eşi): dış halka `ring 0` (`wide=1.75, high=2.3, lift=0.30`) `flat = 45–50 mm` ürettiğinde `depth = sqrt(max((r*1.3)^2 - flat^2, (r*0.38)^2))` **düz `10.3 mm`'ye kırpılıyor** (`x = 0.095 + 0.0103 = 0.105 m`), oysa `head[1..3]` yan kafes köşeleri `0.110–0.112 m`'de. `bridge(base, ring 0)` içeri dalıp yanağa/şakağa **179.5°** katlanıyor.

## 4. Yalnız veriyle (`bodies/horse.json`) deneme

`head[1..3]` genişliğini (`index 4`) `0.80` ile çarpmak (göz boyutu/yeri 0 mm değişti, boyun/gövde/bacak köşeleri bit bit aynı):
- `>90°`: `14 → 0`
- Ters yüz: `2 → 0`
- En büyük açı: `179.5° → 70.4°`
- **Ama `>25°` Body–Body hâlâ `75` kenar (`max = 70.4°`).** `w*0.65`'te bile `max = 70.1°`.

## 5. Öneri (onay bekleniyor)

`body_cage.py:210-218` ve `BodyCage.cpp` içinde `ring 0` derinlik kırpması yerine `base` kafes düzlemine yumuşak oturtma (ör. `base` noktalarının normal derinliğini `ring 0`'a taşıma veya kademeli geçiş). Bu hem atta hem 11 türün tamamında katlanmayı kökten çözer.
