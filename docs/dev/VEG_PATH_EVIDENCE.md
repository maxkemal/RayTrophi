# Sarmaşık ve Çit Davranış Doğrulaması — Parti 55–57 (`VEG_PATH_EVIDENCE`)

> **Durum:** Tamamlandı — **`VERIFY PATH_REFS EVIDENCE PASS`**, **`3/3` negatif test geçti**, **`0` hata** (2026-12-22).
> **Karşılaştırılan SHA'lar:** `3f0e5cf` (v2.20.0) ↔ `2bb8c3a` (v2.21.0) — geçici worktree temizlendi.
> **Betikler:** [scripts/vegetation/path_evidence/](../../scripts/vegetation/path_evidence/) (`build_path_evidence.mjs`, `verify_path_evidence.mjs`).
> **Çıktılar:** [tests/vegetation_fixtures/path_evidence/](../../tests/vegetation_fixtures/path_evidence/) (`55/`, `56/`, `57/`).

## Tek Doğrulama Komutu (Satır + Seed + Negatif Testler)

```powershell
$node = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe"
& $node scripts/vegetation/path_evidence/verify_path_evidence.mjs
```

```
VERIFY PATH_REFS EVIDENCE PASS:
  55: rows=30, 2 SHAs x 3 seeds checked = 180 checks
  56: hedge A/B verified on 4 species (Z compressed, X expanded)
  57: priority_6_table=6 species
  negative tests: wrongCount=true, missingSeed=true, corruptedTris=true
```

---

## 1. Parti 55 — 30 Aday × 2 SHA (`3f0e5cf` ↔ `2bb8c3a`) × 3 Tohum (`1/7/42`)

- **`sha_compare_30x2x3.jsonl`:** `30/30` aday her iki SHA'da da `rules().species === name` doğrulamasıyla ölçüldü (**`180/180` koşu, `0` hata**).
- **`speciesWithDiff = 0`:** Bu 30 adayın tamamında `3f0e5cf` ve `2bb8c3a` üçgen/köşe/yaprak sayıları **birebir aynı**.

---

## 2. Parti 56 — Gerçek Üretici Kodu & A/B Kanıtları

### `wrapsTrunk` / `usesSupportSurface` Düzeltmesi
- **`English Ivy` (`557`, `climber`):** `src/nature/geometry.js -> growNature()`. Tekil serbest tırmanıcı mesh üretir (`29.280` üçgen, seed 1); **dış hedef yüzey ışın taraması veya gövdeye sarılma parametresi YOKTUR**. Parti 52'deki ad/etiket eşleşmesi bu iki bayrağı fazla geniş işaretlemişti.
- **`Ground Ivy` (`1556`, `flower`):** `English Ivy`'den tamamen farklıdır — `3/6` üçgenli çapraz kart örtü çiçeğidir; tırmanma/sarılma mantığı yoktur.

### `supportsTrimmedLine` — Gerçek `variant='natural'` ↔ `variant='hedge'` A/B (`src/plants/shrub.js:62,68,78,82-86,109`)
Upstream `variant="hedge"` sürekli eğri takip eden çit **değildir**; tek çalıyı **Z'de sıkıştırıp (`origin.z*=0.46`, `step.z=0.41*r*sin(a)`) X'te genişleten (`step.x=1.56*r*cos(a)`)** budanmış tek çalı biçimidir:

| Tür | `natural` Üçgen | `hedge` Üçgen | Z Sıkışma (`hedge/natural`) | X Genişleme (`hedge/natural`) | `2bb8c3a` Aynı |
|---|---:|---:|---:|---:|---|
| **Common Box** | 138522 | 137784 | **`0.7835×`** | **`2.3564×`** | Evet |
| **Wild Privet** | 102872 | 103906 | **`0.7177×`** | **`1.7496×`** | Evet |
| **Blackthorn** | 132070 | 132070 | **`0.7163×`** | **`1.7358×`** | Evet |
| **Common Hazel** | 64546 | 63412 | **`0.6970×`** | **`1.8104×`** | Evet |

*(Eğri boyunca çit ve destek yüzeyine sarılan sarmaşık RayTrophi'nin yerel `PlantPath` yetenekleridir.)*

---

## 3. Parti 57 — 6 Öncelikli Tür Tablosu & Öncelik Önerisi

1. **`English Ivy` (`557`, `climber`):** `29.280` üçgen — duvar/gövde `PlantPath` sarmaşığı için #1 öncelik.
2. **`Common Box` (`103`, `shrub`):** `138.522` üçgen (`hedge` A/B doğrulandı) — yoğun budanmış çit için #1 çalı.
3. **`Wild Privet` (`1691`, `shrub`):** `102.872` üçgen (`hedge` A/B doğrulandı) — uzun doğrusal çit için #2 çalı.
4. **`Japanese Wisteria` (`558`, `climber`):** `39.996` üçgen — salkım çiçekli pergola sarmaşığı.
5. **`Grapevine` (`559`, `climber`):** `45.792` üçgen — bağ/asma çardağı.
6. **`Climbing Rose` (`562`, `climber`):** `27.336` üçgen — dikenli çiçekli çit/kemer tırmanıcısı.

*(Ölçülmemiş `lodCost` alanları `null` + gerekçe. Studio kaynaklarına ve önceki teslimlere dokunulmadı; derleme ve dış paylaşım yapılmadı.)*
