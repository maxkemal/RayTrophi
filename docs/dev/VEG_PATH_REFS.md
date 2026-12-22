# Sarmaşık ve Çit Referansları — Parti 52–54 (`VEG_PATH_REFS`)

> **Durum:** Tamamlandı — **`VERIFY PATH_REFS PASS`**, **`0` varsayılan düşüş hatası** (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Betikler:** [scripts/vegetation/path_refs/](../../scripts/vegetation/path_refs/) (`build_path_refs.mjs`, `verify_path_refs.mjs`).
> **Çıktılar:** [tests/vegetation_fixtures/path_refs/](../../tests/vegetation_fixtures/path_refs/) (`52/`, `53/`, `54/`).

## Tek Doğrulama Komutu

```powershell
$node = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe"
& $node scripts/vegetation/path_refs/verify_path_refs.mjs
```

```
VERIFY PATH_REFS PASS:
  52 (climbers): total=19, measured=19, cardOnly=6, fallbackErr=0
  53 (hedges):   total=11, measured=11, trimmed=8, fallbackErr=0
  54 (paths):    total=8, accepted=7, rejected=1
```

---

## 1. Parti 52 — Sarmaşık ve Tırmanıcılar (`19` Aday × `seed 1/7/42`)

- **Destek yüzeyi / gövde sarılma (`support_surface_or_trunk_wrap`):**
  - `557 English Ivy` (*climber*, `wrap=true`, `376 / 29.280` üçgen)
  - `1556 Ground Ivy` (*flower*, `wrap=true`, `cardOnly=true`, `3 / 6` üçgen)
- **Serbest tırmanıcı geometrisi (`free_climber_geometry`):**
  - `558 Japanese Wisteria` (`1.632 / 39.996`), `559 Grapevine` (`666 / 45.792`), `560 Rainforest Liana` (`wrap=true`, `1.040 / 20.830`), `561 Golden Pothos` (`282 / 30.792`), `562 Climbing Rose` (`582 / 27.336`)
- **Diğer ilgili kayıtlar:** `5` çalı (`Cape Honeysuckle`, `Himalayan Honeysuckle`, `Climbing Fuchsia`, `Northern Bush-honeysuckle`, `Fly Honeysuckle`), `2` ağaç (`Vine Maple`, `Tree Wisteria`), `3` kart-tabanlı tarım bitkisi (`Pumpkin`, `Cucumber`, `Watermelon`), `2` kart-tabanlı çiçek (`Wild Honeysuckle`, `Old Man's Beard`).
- Tüm `19/19` kayıtta `rules().species === name` doğrulandı (`fallbackErr=0`). Başsız koşuda ölçülmeyen `lodCost` alanı `null` + gerekçe olarak bırakıldı.

---

## 2. Parti 53 — Şimşir, Kurtbağrı ve Çit Bitkileri (`11` Aday × `seed 1/7/42`)

- **Öne çıkan gerçek çit çalıları (`trimmedLine=true`):**
  - `103 Common Box` (`25.793 / 138.522`), `1691 Wild Privet` (`19.462 / 102.872`), `314 Blackthorn` (`24.316 / 132.070`), `171 Common Hazel` (`11.131 / 64.546`), `315 Dog Rose` (`9.234 / 53.254`).
- **Diğer çalılar:** `237 Mountain Laurel` (`94.728`), `1558 Spindle` (`51.348`), `1680 Spurge Laurel` (`36.688`).
- **Kart-tabanlı çit otsuları:** `1610 Hedge Woundwort`, `1629 Hedge Bedstraw`, `1736 Upright Hedge-Parsley` (her biri `3 / 6` üçgen).
- Tüm `11/11` kayıtta `fallbackErr=0`; ölçülmemiş `lodCost` alanı `null` + gerekçe.

---

## 3. Parti 54 — 8 Bağımsız Metrik Referans Yolu (`reference_paths.json`)

| ID | Açıklama | Kapalı | Beklenen | Uzunluk (m) | Aralık (m) | Normal |
|---|---|---|---|---:|---:|---|
| `straight` | Düz (4 m) | Hayır | Kabul | `4.0` | `0.5` | `(0, 1, 0)` |
| `l_shape` | L Şekli (3+3 m) | Hayır | Kabul | `6.0` | `0.5` | `(0, 1, 0)` |
| `s_curve` | S Eğrisi (6 m açıklık) | Hayır | Kabul | (bkz. JSON) | `0.5` | `(0, 1, 0)` |
| `closed_loop` | Kapalı Halka (`r=2.5` m) | Evet | Kabul | (bkz. JSON) | `0.6` | `(0, 1, 0)` |
| `sloped_ground` | Eğimli Zemin (`25°`) | Hayır | Kabul | (bkz. JSON) | `0.5` | `(-0.4226, 0.9063, 0)` |
| `vertical_wall` | Dik Duvar (`+Y` tırmanış) | Hayır | Kabul | `3.0` | `0.4` | `(0, 0, 1)` |
| `corner_wrap` | Köşe Dönüşü (`90°` duvar) | Hayır | Kabul | (bkz. JSON) | `0.4` | `(0.7071, 0, 0.7071)` |
| `gap_reject` | Boşluk (`5 m` atlama > `2 m`) | Hayır | **Ret** (`segment_gap_exceeds_max_step`) | `6.0` | `0.5` | `(0, 1, 0)` |

*(Studio kaynaklarına, eski teslimlere ve seçim listelerine dokunulmadı; Windows derlemesi ve dış paylaşım yapılmadı.)*
