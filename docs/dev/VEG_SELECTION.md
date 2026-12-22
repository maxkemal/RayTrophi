# Öncelikli Seçki Denetimi — 18 Tür (`VEG_SELECTION`)

> **Durum:** Tamamlandı — `9` ağaç + `9` ağaç dışı (`18/18`), `seed 1/7/42`, `36` mevsim koşusu, `0` hata (2026-12-22).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Kapsam:** [VEG_HANDOFF.md](VEG_HANDOFF.md) "Tür öncelikleri" seçkisi. **Parti 49–51 beklemede tutuldu.**
> **Betik:** [audit_selection.mjs](../../scripts/vegetation/selection/audit_selection.mjs)
> **Çıktılar:** [tests/vegetation_fixtures/selection/](../../tests/vegetation_fixtures/selection/) (`manifest.json`, `trees_9_audit.jsonl`, `trees_9_season.jsonl`, `nontree_9_audit.jsonl`).

---

## 1. Ağaçlar (`9` Tür × `seed 1/7/42`)

Tüm `9` ağacın mevcut tarihsel fixture yolları bağlıdır.

| Tür | Aile | `grow.js` Özel Dal | `a43` | Seed 1 (yaprak / üçgen) | Seed 7 (yaprak / üçgen) | Seed 42 (yaprak / üçgen) | Mevcut Fixture |
|---|---|---|---:|---:|---:|---:|---|
| **White Poplar** | `maple/lenticel` | Yok | **`0.3482`** ⚠️ | 25776 / 161600 | 25779 / 161452 | 25891 / 161740 | `remaining_refs/white_poplar` |
| **European Aspen** | `round/lenticel` | Yok | `0.55393` | 18285 / 122804 | 18256 / 123168 | 18219 / 122700 | `remaining_refs/european_aspen` |
| **Apple Tree** | `apple/plate` | **`satır 698`** | `0.50224` | 16003 / 105708 | 16093 / 106228 | 16053 / 106068 | `custom_growth/apple_tree` |
| **Pear Tree** | `apple/furrowed` | Yok | `0.57414` | 13328 / 94336 | 13317 / 94452 | 13121 / 93668 | `remaining_refs/pear_tree` |
| **Sweet Cherry Tree** | `apple/satin` | Yok | `0.55679` | 16716 / 112880 | 16797 / 113204 | 16578 / 112168 | `remaining_refs/sweet_cherry_tree` |
| **Peach Tree** | `apple/satin` | Yok | `0.53608` | 13801 / 94980 | 13806 / 95000 | 13609 / 94212 | `remaining_refs/peach_tree` |
| **Apricot Tree** | `apple/satin` | Yok | `0.53432` | 12947 / 90764 | 12956 / 90800 | 12758 / 90008 | `remaining_refs/apricot_tree` |
| **Almond Tree** | `apple/satin` | Yok | `0.53604` | 12567 / 89756 | 12600 / 89888 | 12404 / 89104 | `remaining_refs/almond_tree` |
| **Mediterranean Olive** | `lance/furrowed` | **`satır 784`** | `0.57530` | 20461 / 124148 | 20391 / 124028 | 20312 / 123392 | `arrangement/mediterranean_olive` |

### Önemli Bulgular (Ağaçlar)
1. **Kavak ikilisi:** `White Poplar` (`maple/lenticel`, **`a43=0.3482`** — seçkideki en düşük alfa kapsamı, uzak mip seyrelmesine dikkat) ve `European Aspen` (`round/lenticel`, `a43=0.55393`) `grow.js` özel dalı istemiyor.
2. **6 bahçe meyvesi:** Tümü **`shape="apple"`** paylaşır (`Sweet Cherry`, `Peach`, `Apricot`, `Almond` dördü de `apple/satin`!). Yalnız **`Apple Tree`** `grow.js:698`'de özel dal içeriyor.
3. **`Mediterranean Olive`:** `grow.js:784` (`olive = p.species === 'Mediterranean Olive'`) ayrı gövde/taç yolu istiyor.
4. **Mevsim (`seasonDay` / `phenologyId`) bulgusu:** Dokuz ağacın hiçbirinde `phenologyId` yok. **`36 / 36`** mevsim örneği `trees_9_season.jsonl` içinde **`calendarSupport: "no_calendar_support"` (`takvim desteği yok`)** olarak işaretlendi ve ölçülmemiş geometri alanları `null` bırakıldı.
5. **Scatter / kart maliyeti:** Başsız (headless) upstream koşusunda ölçülmeyen `scatterLod1Triangles`, `scatterEstimateTriangles` ve `cardTriangles` alanları `null` + gerekçe olarak bırakıldı (yalnız gerçek ölçülen `nearTriangles` sayısal).

---

## 2. Çim, Çalı ve Çiçekler (`9` Tür × `seed 1/7/42`)

| Tür | `kind` | ID | `approx88` | Upstream Seed 1 (yaprak / üçgen) | Ayırt Edici Organ / Not |
|---|---|---:|---|---:|---|
| **Blue Fescue** | `grass` | `113` | Evet | `3 / 6` (kart) | `form='fine'`, `h=0.36 m`, `count=740` |
| **Common Reed** | `grass` | `142` | Evet | `3 / 6` (kart) | `form='reed'`, `h=2.36 m`, **başak/püskül gerekir** |
| **Fountain Grass** | `grass` | `116` | Evet | `3 / 6` (kart) | `form='brush'`, `h=0.95 m`, `count=510`, **başak/püskül gerekir** |
| **Common Lilac** | `shrub` | `948` | Evet | `11426 / 62800` | `vase`, `furrowed`, `bloom='panicle'`, `leaf='cordate'` (`shrub-lilac-v2` devirde canlı) |
| **Rosemary** | `shrub` | `107` | Hayır | **`22287 / 126776`** | **Seçkideki en ağır çalı** (`barkT=37628`, `leafT=89148`) |
| **Bigleaf Hydrangea** | `shrub` | `106` | Hayır | `9800 / 61734` | `barkT=22534`, `leafT=39200` |
| **English Lavender** | `flower` | **`534`** | Hayır | **`1190 / 41300`** | `rules().species` doğrulandı (`Lavender` yerine **English Lavender 534**; yerel `flower-lavender-v2` karşılığı) |
| **Common Poppy** | `flower` | `122` | Evet | `3 / 6` (kart) | `form='cup'`, `h=0.62 m`, belirgin taç yaprak |
| **Daisy** | `flower` | `1684` | Hayır | `3 / 6` (kart) | `form='bellis'`, `h=0.104 m`, **yerel `Daisy` ile ad çakışması** (`flower:1684`) |

*(Studio koduna ve eski teslimlere dokunulmadı; Windows derlemesi ve dış paylaşım yapılmadı.)*
