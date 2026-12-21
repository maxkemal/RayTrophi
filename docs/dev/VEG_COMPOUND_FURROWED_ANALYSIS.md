# `compound/furrowed` Ağaç Ailesi Analizi (30 Aday — En Büyük Tek Aile)

> **Durum:** Çevrimdışı analiz raporu (2026-12-21).
> **Upstream SHA:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (ProcThreeTree v2.20.0, MIT).
> **Özet:** 1.758 bitkinin **en büyük tek ağaç ailesi** olan `compound/furrowed` (30 tür) son derece temiz bir ortak kod yoluna sahiptir.

## 1. Neden En Yüksek Getirili Sonraki Modül?

| Özellik | Değer | Anlamı |
|---|---:|---|
| Toplam aday | **30** | Tek bir `shape = "compound"` yaprak atlası üreticisiyle açılabilir |
| `spire = true` | **0 / 30** | `spire` dallanma gereksinimi yok! |
| `tiers > 0` | **0 / 30** | Katmanlı dallanma gereksinimi yok! |
| `pinnae > 0` | **0 / 30** | Çift-tüysü (bipinnate) ek karmaşıklık yok! |
| `habit != "natural"` | **0 / 30** | Tümü doğal büyüme biçiminde |
| `organ == "native"` | **26 / 30** | 4 tür `organ: "flower"` (`Black Locust`, `Golden Rain Tree`, `Japanese Pagoda Tree`, `Silky Oak`) |
| `CrownForm` (`woodlandCrowns`) | **27 / 30** | `TreeProfiles.h` içinde zaten hazır (`Flat-top Acacia`, `Ghaf Tree`, `Guanacaste` varsayılan) |
| `arrangement` | `native` / `opposite` | Sadece `Boxelder` ve `Narrow-leaved Ash` `opposite` (mevcut `PttLeaves.cpp` zaten destekliyor) |

## 2. Codex İçin Gereken En Küçük Ortak Yapı

1. **`PttMaps.cpp`:** `shape == "compound"` bileşik yaprak (rachis + `pairs` yaprakçık çifti + opsiyonel `terminal` uç yaprakçık + `width`) 4 karolu alfa kesimli atlas boyayıcısı.
2. **`TreeProfile`:** Ortak `LeafShapeProfile` (`width`, `pairs`, `terminal`) ve mevcut `CrownForm` işaretçisi.
3. **`PttGrow.cpp`:** `barkType == "furrowed"` zaten mevcut; `26 / 30` tür doğrudan `organ == "native"` kapısından geçer.

*(Ayrıca `compound/plate` ailesindeki 17 ağaç da aynı `compound` atlas üreticisini paylaşır — toplam **47 ağaç**!)*

## 3. 30 Türün Öne Çıkan Örnekleri

- **Doğrudan `organ="native"` + `CrownForm`:** `African Locust Bean`, `Andean Cedar`, `Baron’s Rosewood`, `Bigleaf Mahogany`, `Boxelder` (`opposite`), `Camel Thorn`, `Carob`, `Mopane`, `Narrow-leaved Ash` (`opposite`), `Neem`, `Pacara Earpod Tree`, `Parapiptadenia rigida`, `Schinopsis brasiliensis`, `South American Cedar`, `Spanish Cedar`, `Sweet Thorn`, `Tamarind`, `Velvet Mesquite`, `Wild Plum`.
- **`CrownForm` yok (varsayılan):** `Flat-top Acacia`, `Ghaf Tree`, `Guanacaste`.
- **`organ="flower"` (çiçek desteği sonra):** `Black Locust`, `Golden Rain Tree`, `Japanese Pagoda Tree`, `Silky Oak`.
