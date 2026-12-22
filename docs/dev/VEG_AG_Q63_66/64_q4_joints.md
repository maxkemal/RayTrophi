# Parti 64 / Q4 — Gövde/Dal Birleşimleri, UV Dikişi ve Kök Teması (`seed 7`)

> **Sabit Upstream:** `3f0e5cf63ac037567bad71b8d886efa21f92c377` (`v2.20.0`).
> **Betik:** [part64_q4_joints.mjs](../../../scripts/vegetation/quality_ag/part64_q4_joints.mjs)

| Tür | Tohum | Kabuk Köşe | Kabuk Üçgen | `limbs` | Seviye Dağılımı | `y < 0` Kök | `nonUnitNormals` | UV Max |
|---|---:|---:|---:|---:|---|---:|---:|---|
| `English Oak` | 7 | 45577 | 63248 | 1711 | `0:1, 1:30, 2:168, term:1512` | `0` | `0` | `[6.5464, 15.7753]` |
| `Silver Birch` | 7 | 63520 | 93084 | 1310 | `0:1, 1:35, 2:182, term:1092` | `0` | `0` | `[6.5464, 11.9856]` |

## Not ve Öneri
- Her iki türde `nonUnitNormals = 0`, `rootVerticesBelowZeroY = 0` ve gövde tabanı temiz `y = 0` düzlemindedir.
- `fixture.mjs` izinde kardeş dallar düz stack dışında üretildiğinden ham `parent` sayacı topolojik ebeveyn kontrolü için doğrudan kullanılamaz; kopuk bağlantı denetimi için **dal başlangıç noktasının üst dal segmentine en yakın mesafesini (`< parentRadius * 1.15`)** ölçen geometrik test önerilir.
