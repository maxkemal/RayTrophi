# Palmiye Kök ve Gövde Tabanı Karşılaştırması — Parti 59 / P2 (`VEG_PALM_BASE_DIFF`)

> **Durum:** **`219c834` yerel checkout'ta YOK — kısmi teslim / engel bildirimi** (2026-12-22).
> **Sabit checkout:** `tests/vegetation_fixtures/local/upstream/ptt` → **`3f0e5cf63ac037567bad71b8d886efa21f92c377`** (`v2.20.0`).
> **Engel kanıtı:**
> ```
> git -C "tests/vegetation_fixtures/local/upstream/ptt" cat-file -t 219c834
> fatal: Not a valid object name 219c834
> ```
> Ortak kural gereği sabit checkout'a `fetch` veya değişiklik **yapılmadı**; bu nedenle `219c834` kodu uydurulmadı. Aşağıda `3f0e5cf` tabanının salt-okunur tam incelemesi ve `219c834` eklendiğinde uygulanacak kabul adımları yer alır.

---

## 1. `3f0e5cf` Referans Taban Davranışı (`src/grow.js`)

| Konu | `3f0e5cf` Konumu | Davranış |
|---|---|---|
| **Gövde tabanı** | `src/grow.js:845-858` | `base = new V()` (`0,0,0`), `limb(base, leader, p.radius, 36, 32, 0, 0, ...)`. |
| **Normal yüzey kökleri (`palm`)** | `src/grow.js:894-911` | `const rootCount = canes ? 0 : palm ? 5 : 9`. `5` adet kısa radyal kök (`t = 0.015 + 0.026 * rng()`), uzunluk `p.radius * anchor * (1.72 + p.flare + r() * 0.48)`, `y = -p.radius * scale * 0.63`, kesit `p.radius * (0.24 + p.flare * 0.21)`, `8` satır × `10` kenar. |
| **`uprooted` yolu** | `src/grow.js:859-884` | `random(p.seed + 719)` ile ayrı akış (`rootRng`), **`17` ana kök** (`t = 0.019`), her birinde **`5` yan kök** (`t = 0.42 + 0.13 * q`), toplam `17 + 85 = 102` kök segmenti. |
| **Kök `grids` ayrımı (RNG izolasyonu)** | `src/grow.js:917` | `const rootForks = (grids.length - rootStart) / 3 - rootCount` — ekstra kök ağlarının taç RNG akışını kaydırmasını önler. |
| **Halka (`ringed`) kabuk bayrağı** | `src/grow.js:240` | `const bands = p.barkType === 'paper' || p.barkType === 'ringed'` — her iki pilot da `ringed` kullanır. |
| **Washingtonia gövde yüksekliği** | `src/grow.js:815` | `if (washingtonia) stemHeight = 0.727 + 0.11 * p.start`. |

## 2. Rüzgârda Sabit Kalması Gereken Noktalar
- Gövde tabanı (`y ≈ 0`, ilk kesit halkası) ve kök-toprak temas uçları (`root` seviye 1–2 alt noktaları) **sabit kök (`windLevel = 3`)** olarak kalmalıdır (bkz. `AJAN_KOORDINASYON.md` §2 `VEG kök rüzgârı`).
- `Canary Island Date Palm` (`54` sap) ve `California Fan Palm` (`55` sap) taç bağlantıları (`t ≈ 0.95..1.0`) gövde tepesine kilitli kalmalıdır.

## 3. `219c834` Geldiğinde Uygulanacak Kabul Adımları
1. `219c834` ayrı salt-okunur worktree'ye alınıp `git diff 3f0e5cf..219c834 -- src/grow.js src/surface-roots.js` çalıştırılmalı.
2. Normal ve `uprooted` modlarda `rootCount`, ince kök sayısı, `y` min sınırı (`< 0`), halka UV sürekliliği ve **taç RNG çekiliş sayısının (`rootForks` izolasyonu)** değişip değişmediği kontrol edilmeli.
3. Eski `3f0e5cf` referansları (`48.512 / 37.152` ve `16.436 / 25.440`) korunarak yeni ince kök tabanı ayrı kabul kapısı olarak test edilmeli.
