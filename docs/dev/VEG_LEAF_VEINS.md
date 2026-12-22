# Yaprak Damar Üretimi Prototipi — Parti 62 (`VEG_LEAF_VEINS`)

> **Durum:** Tamamlandı — `EXIT=0`, `nonUnitNormals = 0` (2026-12-22).
> **Sabit Upstream:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`v2.20.0`).
> **Betik:** [part62_leaf_veins.mjs](../../scripts/vegetation/leaf_quality/part62_leaf_veins.mjs)

## 1. Mevcut Upstream Yaprak Atlas Ölçümleri (`generateMaps(r, 'leaf')`)

| Tür | Çözünürlük | Süre (ms) | Bellek (bayt) | `alphaCoverage050` |
|---|---:|---:|---:|---:|
| `English Oak` | `512²` | `245.74` | `3.145.728` (3 MB) | `0.54755` |
| `English Oak` | `1024²` | `723.63` | `12.582.912` (12 MB) | `0.54764` |
| `Silver Birch` | `512²` | `229.98` | `3.145.728` (3 MB) | `0.44989` |
| `Silver Birch` | `1024²` | `909.96` | `12.582.912` (12 MB) | `0.44965` |

## 2. Tek-Alan Damar Prototipi (Ana + 7 Çift İkincil Damar → Yükseklik / Kalınlık / Tangent Normal)

| Çözünürlük | Süre (ms) | Bellek (bayt) | Yükseklik Aralığı | Damar Kapsamı | `mip2` Kapsamı | `nonUnitNormals` |
|---:|---:|---:|---|---:|---:|---:|
| `512²` | `50.55` | `3.145.728` (3 MB) | `[0, 0.9511]` | `0.10453` | `0.10767` | `0` |
| `1024²` | `129.84` | `12.582.912` (12 MB) | `[0, 0.9756]` | `0.10474` | `0.10483` | `0` |

## Öneri
- Tek bir yükseklik alanından (`height`) türetilen `thickness` ve tangent-space `normal`, `mip 2`'de dahi damar kapsamını kayıpsız koruyor (`0.1047 → 0.1048`).
- Studio tarafındaki mevcut `PttMaps` yolu öncelikli korunmalı; `thickness` kanalı **Parti 63 / Q1** yaprak ışık geçirgenliğine modülasyon girdisi olarak bağlanabilir.
