# ÖNB-1B / KAS-2 aynı rutin – tek yeniden koşu (2026-12-30)

**KISMİ, kabul değil.** Paket 4. madde: KAS-2 üçüncü iyileştirme turu yapılmadı; yeni gerçek kaba kafes ve baş ağırlıkları üzerinde mevcut TUR2 rutini yalnız bir kez çalıştırıldı. Çözücü, fiziksel kas geometrisi ve efor profili değiştirilmedi. Kırık ön-bacak kenarları sıfırlandı; fakat açısal P95 kapısı hâlâ geçilmiyor. Bağlı deride saydam görünümün bilinen girişi sürüyor; dörtnal P99 yaklaşık 12,3 mm. Kullanıcı görsel kabulü gereklidir.

## Kaynak ve yöntem

- `python -B scripts/test/check_onb1b_skin.py --run` gerçek veri üzerinde bir kez çalıştırıldı; programın çıkışı 1 (orijinal KAS-2 ölçüm kapıları FAIL), tüm ölçüm, geometri ve görsel çıktılar hazır. `--audit-only` çözümü tekrarlamadan mevcut sonucu okur.
- `rebase_kaval_skin.run` güncel `body_topology.make` ile 23.770 köşe/23.768 quad ve bir Catmull-Clark bölme ile 95.074 köşe/190.144 üçgen üretti. Eski yoğun üçgen sıralaması farklı; eski indekse uydurulmadı. 71.481 karşılıklı gerçek koordinat eşleşmesi ve 23.593 en yakın gerçek kaynak üçgeninde barycentric eşleme, max 59,030 mm, P95 15,267 mm; değişen ön-bacak kökünü de kapsar. Eski R/K alanı taşındı, yeni fiziksel kas hacim uyumu yapılmadı.
- Güncel kafes ağırlıkları (55 kemik kanalı, en çok 4 etkili) tam; toplam satır hatası <=3,34e-16. GÖZ-1 3.824 kilitli köşede max oynama 0 mm; göz bölgesinde max kenar açısı 38,452°, >45° ve >90° 0.
- Önceki fiziksel KAT-2 geometri ve 14 arşiv dosyası SHA256 ile değiştirilmedi (`historical_hashes.json`). Dört poz matrisi önceki TUR2 ile bit-bit aynı.

## Ön iç/arka kol pürüzü

Aynı uzay ROI'si her ağ için: ortak üçgen kenarının orta noktası y=[0,60;0,95], |x|=[0,08;0,29], z=[0,24;0,65] m; ortalama ilgili ön-kol kemik ağırlığı >0,5; iç veya arka (|x|<0,172 ya da z<0,36+(0,93-y)/0,46*0,08). Yüz normalleri arasındaki gerçek açı. Her iki taraf ayrı. Eşik >30° sayısı ≤35; P95 ≤7°.

| Ağ | Sol >30° / P95 | Sağ >30° / P95 |
|---|---:|---:|
| KAVAL-1 | 35 / 6.872° | 35 / 6.872° |
| Eski ÖNB-1 | 164 / 21.848° | 161 / 21.893° |
| Eski KAS-2 TUR2 | 199 / 23.135° | 208 / 23.499° |
| Yeni ÖNB-1B taban | 0 / 7.355° | 0 / 7.355° |
| Yeni, aynı rutin sonu | 0 / 7.465° | 0 / 7.465° |

Yeni taban max 24,810°, rutin sonu 24,819°; >30° iki yanda hiç oluşmadı. P95 artışı +0,110°, 7° sınırı ikisinde de aşılmış. "Pürüz artmıyor" kapısı tam PASS olarak gösterilmedi. ÖNB-1B kaba kafes/baş kapsamının diğer ölçüleri ayrı raporlardadır.

## Aynı KAS-2 rutininin dört pozu (bağlar açık)

| Poz (kare) | İç köşe eski → yeni | İç P99 mm eski → yeni | Kemik max mm eski → yeni | Deri gerilme P95 % eski → yeni | Yağ hacmi hata % | Çözüm s |
|---|---:|---:|---:|---:|---:|---:|
| rest (0) | 608 → 619 | 7.140 → 7.139 | 5.860 → 5.861 | 0.540 → 0.409 | 0.01117 | 20.933 |
| walk (12) | 745 → 758 | 7.176 → 7.171 | 5.235 → 5.234 | 17.244 → 16.630 | 0.00258 | 18.983 |
| gallop (22) | 798 → 808 | 12.297 → 12.298 | 4.243 → 4.246 | 24.239 → 24.143 | 0.00699 | 21.898 |
| graze (163) | 966 → 763 | 7.831 → 7.183 | 58.691 → 15.025 | 40.178 → 37.871 | 0.00262 | 21.316 |

Gerçek kapalı destek üçgenine en yakın mesafe, içeride kalan köşelerin P99'u, kemik için tüm deri köşeleri ve üçgen merkezleri kullanıldı. Graze bütün-vücut kemik maksimumu 58,691→15,025 mm; artık en kötü örnek (x,y,z)=(-0,000819; 0,685415; 0,275865) m, baş değil. Baş özel ölçümü ayrı baş-bağlama raporundadır. Rest/walk/gallop/graze bağ açık max destek girişi 8,225/9,131/12,962/8,811 mm; ters ilişki (destek derinin dışında) köşe sayısı 1172/1269/1418/1319. Orijinal TUR2 eşikleri 2 mm giriş, 3 mm kemik, 30% gerilme ve 10 s süreyle aynen koşuldu; bu nedenle tüm dört poz FAIL, graze ayrıca gerilme FAIL. Yeni şart KAS-2 kusuru bilinen olarak bırakılacağından ek iyileştirme yok. Yağ hacmi hata %0,012 altında, göz kilidi bütün örneklerde 0 mm. Bağ kapalı ölçüleri de `measured.json` içindedir.

## Görsel / çıktı

- `docs/dev/.captures/onb1b_review/rest_front_under_old_new.png`: aynı ölçek ve ışıkta gerçek üçgenler. Sol eski iç/arka ön bacakta keskin buruşturmalar; sağ yeni ağda bunlar kaybolmuş, göğüs-bacak geçişi düzgün. 
- `graze_side_old_new.png`: boyun/baş birleşimi, çene ve ön göğüsteki eski bozulma belirgin azalmış; ancak omuz arka/alt çizgisi boyunca hâlâ katlanma ve karın alt kenarında yer yer dişlenme var. Pürüzsüz görsel kabul iddiası yok. 
- `kas2_viewer.npz`: gerçek yeni rest efor0/1 dış deri, destek0/1, taban, yeni üçgenler ve güncel ağırlıklar, tüm diziler sonlu. `kas2_viewer_transferred.npz` sadece önceki çözüm transferi, nihai değildir.
- `base.npz`, `frozen.npz`, `source_map.npz`, `kas2_compare.npz`, `kas2_geometry.npz`, `kas2_game_bake.npz`, `measured.json`, `kas2_routine_audit.json`: yeni gerçek kaynak ve ölçümler. Önceki arşivler korunmuştur.

KAS-2 optimizasyonu devam ettirilmedi.
