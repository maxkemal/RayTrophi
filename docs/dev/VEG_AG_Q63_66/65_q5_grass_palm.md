# Parti 65 / Q5 — Çim ve Palmiye Geometrik Bütçeleri

> **Betik:** [part65_q5_grass_palm.mjs](../../../scripts/vegetation/quality_ag/part65_q5_grass_palm.mjs)
> **Palmiye kaynağı:** [VEG_PALM_CROWNS.md](../VEG_PALM_CROWNS.md) (`export_palm_crowns.mjs` değiştirilmedi).

## 1. Çim Bütçeleri (`Short Meadow` & `Sparse Tall`)

| Preset | Detay | Yaprak | Seg/Yaprak | Köşe | Üçgen | Sabit Kök Y | Kat / Uç Kıvrımı |
|---|---|---:|---:|---:|---:|---:|---|
| `Short Meadow` | `Low` | 48 | 4 | 432 | 336 | `0.0` | `cross-V optional` / `1` seg |
| `Short Meadow` | `High` | 96 | 7 | 1440 | 1248 | `0.0` | `3-col V-fold ready` / `2` seg |
| `Sparse Tall` | `Low` | 28 | 5 | 308 | 252 | `0.0` | `cross-V optional` / `1` seg |
| `Sparse Tall` | `High` | 56 | 8 | 952 | 840 | `0.0` | `3-col V-fold ready` / `2` seg |

## 2. Palmiye Sap ↔ Yaprakçık Bütçesi (Parti 58'den)

| Tür | Sap | Kuru Etek | Canlı Sap | Odun Üçgen | Yaprak Üçgen | Sap/Yaprak Oranı |
|---|---:|---:|---:|---:|---:|---:|
| `Canary Island Date Palm` | 54 | 0 | 54 | 48512 | 37152 | `1.306` |
| `California Fan Palm` | 55 | 17 | 38 | 16436 | 25440 | `0.646` |
