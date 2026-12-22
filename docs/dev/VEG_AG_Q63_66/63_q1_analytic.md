# Parti 63 / Q1 — İki Yüzlü İnce Yaprak Analitik Enerji Referansı

> **Uyarı:** Bu dosya **yalnız çevrimdışı analitik beklenen referanstır**; canlı GPU / renderer ölçümü **değildir**.
> **Betik:** [part63_q1_analytic.mjs](../../../scripts/vegetation/quality_ag/part63_q1_analytic.mjs)
> **JSON Çıktısı:** [63_q1_analytic.json](63_q1_analytic.json) (`48` satır, `allConserved = true`).

- Model: ince Lambertian iki yüzlü yaprak, `albedo = 0.5`.
- Ön/arka ışık (`front`/`back`), geliş açıları (`0°`, `45°`, `85°`), normal çevirme (`false`/`true`), geçirgenlik (`T ∈ {0, 0.25, 0.5, 1.0}`).
- Enerji paylaşımı: `reflected = (albedo * |N·L| / π) * (1 - T)`, `transmitted = (albedo * |N·L| / π) * T`.
- `0–3` aralığındaki tarif değerleri doğrudan malzeme olasılığı sayılmaz; fiziksel `T ∈ [0, 1]` eşlemesi renderer/Codex tarafında tanımlanır.
