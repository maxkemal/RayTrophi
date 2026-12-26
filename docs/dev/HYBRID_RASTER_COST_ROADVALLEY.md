# Hibrit raster maliyeti — RoadValley ölçümü (2026-12-25)

> **Durum:** REFERANS — ölçüm + bulunan prob hatası (düzeltme yazılmadı)

Player, 1920×1080, `quality=full`, sınırsız tempo, RTX 3060 ~1,95 GHz, sahnenin başlangıç
görünümü. Her durum iki kez, ters sırayla ölçüldü (fark ≤ 0,2 ms).

| Durum | GPU ms | FPS | Not |
|---|---|---|---|
| Fast Raster | 8,8 | 105 | shadow_atlas 0,35 |
| Hibrit, ışın yok | 8,8 | 105 | |
| + RT gölge | 9,8–10,0 | 83–86 | rt_shadow 1,66–1,78; 3 kaskad çizilmiyor |
| + prob (gök) | 11,6–11,7 | 70–72 | main_pass +1,9; görüntüyü değiştirmesi beklenmez |
| + prob (ışın + sıçrama) | 13,5 | 46 | main_pass +3,9; izleme yalnız ~0,2–0,4 ms |
| + prob (ışın, sıçrama yok) | 15,4 | 41 | alan dolu olduğu için okuma daha pahalı |

- RT gölgede FPS farkı kare başına ~2,2–2,5 ms, GPU farkı ~1,1 ms: kalanı CPU tarafında
  (`advance_ms` 3,7 → 4,6–5,7).
- Probda pahalı olan ışın değil, main_pass içindeki 8 komşu okumasıdır. FPS düşüşü GPU
  farkından büyük; yayın öncesi `drainInteractiveViewportInFlight()` olası neden, ayrı ölçülmedi.

Player'ın IPC izin listesi `rayfusion.set_screen_gi` ve `set_reflections`'ı açmıyor; bu ikisi
Studio'da (1680×945, tek ölçüm) ölçüldü, **yalnız geçiş süreleri** okunur:

- Ekran GI, 1 örnek: 22,4 (izleme) + 6,4 (süzme) ms. Tam çözünürlükte oyunda kullanılamaz.
- Yansıma: 0,35 ms, ama yalnız 18 piksel ışın attı. Islak yüzey maliyeti ÖLÇÜLMEDİ.

## Prob alanı neden bozuk

| | geçerli prob (3564 içinden) | sert sıfırlama (~5 sn) |
|---|---|---|
| Işın, sıçrama kapalı, duran oyuncu | 3564 | 0 |
| Işın, sıçrama kapalı, yürüyen (4,6 m) | 3234–3564 | 0 |
| Işın + sıçrama, duran | 32–704 | 73 |
| Işın + sıçrama, yürüyen (1,8 m) | 32–1056 | 60 (4 sn) |

Sorun kameraya özgü değil: sıçrama açıkken alan saniyede ~14 kez baştan atılıyor.
`MaterialPreviewProbeField.cpp` içinde `hardSignature`, `bounceSignature`'ı içeriyor; o da
(`RayFusionBounce.cpp`) hit/malzeme/ışık/emissive tablolarının hash'i. Sahnede sürekli bir şey
oynadığı için tablo değişiyor ve `refresh` yerine `invalidate` çalışıyor. Hangi girdinin
değiştiği (elde salınan silahın emissive üçgenleri, titreyen ışık?) ayrılmadı.

Düzeltme yönü: yalnız taşınma/şiddet değişimi olduğunda yumuşak yenileme; sert sıfırlama
yalnız gök, geometri kümesi ya da üretici türü değişince.

## Güneş

`RAYFUSION_PROBE_BOUNCE.md`'nin "analitik güneş yok" satırı eski: güneş sıçramaya sahnedeki
directional ışık üzerinden giriyor. Ama her isabette ışıklardan biri rastgele seçiliyor
(RoadValley'de 6), probda 64 ana ışın var ve hedef tek güncelleme. Güneş sıçramasının gürültülü
olması bundan beklenir; görsel olarak ayrıca doğrulanmadı.
