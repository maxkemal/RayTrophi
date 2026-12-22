# Parti 46–48 Teslim Raporu (`VEG_AG46_48`)

> **Durum:** Tamamlandı — **`VERIFY AG46_48 PASS`**, **`0` hata** (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Betikler:** [scripts/vegetation/ag46_48/](../../scripts/vegetation/ag46_48/) (`part46_measure.mjs`, `part47_australian.mjs`, `part48_leaves_and_477.mjs`, `verify_ag46_48.mjs`).
> **Çıktılar:** [tests/vegetation_fixtures/ag46_48/](../../tests/vegetation_fixtures/ag46_48/) (`46/`, `47/`, `48/`).

## Bağımsız Çevrimdışı Doğrulama Komutu

```powershell
$node = "C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Microsoft\VisualStudio\NodeJs\node.exe"
& $node scripts/vegetation/ag46_48/verify_ag46_48.mjs
```

```
VERIFY AG46_48 PASS:
  46: approx88=88, remaining964=964, repro=true
  47: linked=66, models=19, traces=60, err=0
  48: special7Runs=21, live=229, remaining=477, linked=477
```

---

## 1. Parti 46 — Gerçek Upstream Ağaç Dışı Ölçümler (`1.052` Kayıt)

Sabit `seedMeasured` listesi kullanılmadan gerçek `grow(rules({ species, seed }))` + `generateMaps()` çalıştırıldı:
- **`approx_88_measured.jsonl`:** **`88 / 88` ölçüldü** (`0` fallback, `0` hata; `seed 1/7/42` + seed 1 `leaf.albedo` alfa kapsamı `0.43`/`0.50` ve SHA-256).
  - Örnek (`Blue Fescue`, `grass`, ID `113`): `barkTriangles=0`, `leafTriangles=6`, `leaves=3`, `alphaCoverage043=0.20336`.
- **`remaining_964_measured.jsonl`:** **`964 / 964` ölçüldü** (`0` fallback, `0` hata; seed `1`).
- **`reproducibility.json`:** `22` farklı `kind` temsilcisinde çift koşu bit-aynı (`allReproducible = true`).

---

## 2. Parti 47 — 66 Avustralya Tacı → 19 Model ve `20 × 3 = 60` Enstrümanlı İz

- **`crown_models_66_linked.json`:** `66` Avustralya ağacı **`19`** ayrı taç modeline bağlandı (`Blackwood` **66'ya dahil değil**).
- **`traces_20x3.jsonl` (`60 / 60 ok`, `0` hata):** `19` model temsilcisi + **`Blackwood`** (`blackwood_3seed.json`) × `seed 1/7/42` için enstrümanlı `fixture.mjs --wood` koşusu:
  - `leadersLevel1Count`, `limbsByLevel`, `totalLimbs`, `level1RadiusRatios`
  - `rngStreamCount`, `rngDrawsPerStream`
  - `boleRadiusBase`, `trunkVertexCount`, `usesGumScaffold`, `usesGumSkin`, `adultLength`

---

## 3. Parti 48 — 7 Özel Yaprak Referansı + `229` Tabanına Göre `477` Ağaç

- **`special_7_leaves.jsonl` (`21 / 21` koşu):** `Bur Oak`, `Shagbark Hickory`, `Lancewood`, `Hungarian Oak`, `Pyrenean Oak`, `Japanese Emperor Oak`, `Chilean Hazelnut` × `seed 1/7/42`:
  - `uvBounds`, `atlasSize`, `contourAt043`/`contourAt050` (`coverage`, `bboxPx`, `bboxUv`), `leafVertices`/`leafTriangles`/`barkVertices`/`barkTriangles`, `leafAlbedoSha256`.
- **`remaining_477.jsonl`:** Güncel **`229`** canlı ağaç tabanına (`PttRecipePresets.inl`) göre **`477`** ağaç yeniden sınıflandı (`477/477` tarihsel fixture bağlı, **`0` çift sayım**).

### Birbirinden Ayrık İlk 10 Motor İşi (`477` Ağaç)

| # | Birincil İş | Kazanım (`+tür`) | Örnek Tür |
|---:|---|---:|---|
| 1 | `shape:bloom` | **+46** | `Andesanthus lepidotus` |
| 2 | `conifer:non_spruce_needle` | **+39** | `Bald Cypress` |
| 3 | `grow:species_custom` | **+35** | `Andean Oak` |
| 4 | `shape:maple` | **+33** | `Amazon Grape` |
| 5 | `shape:frond` | **+32** | `Açaí Palm` |
| 6 | `arrangement:opposite` | **+30** | `Beach Calophyllum` |
| 7 | `organ:flower` | **+24** | `African Tulip Tree` |
| 8 | `shape:palmate` | **+19** | `African Baobab` |
| 9 | `compound:bipinnate` | **+18** | `African Locust Bean` |
| 10 | `crown:spire` | **+16** | `American Holly` |

*(Not: `ready_to_wire`: **`+16`** (`Broad-leaved Paperbark` vb. — `48/manifest.json` içinde listelendi). Eski teslimler, Studio kodu, sabit manifestler ve seçim dosyaları değiştirilmedi; dış paylaşım ve Windows derlemesi yapılmadı.)*
