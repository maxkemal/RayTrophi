# ÖNB-1 — ön bacak bağlantısı ve ayrı karın kütlesi

**KISMİ.** Veri, aynı indeksli geçiş, ölçümler, Python/C++ referans yolu ve eski/yeni altı görüntü hazır. Anatomik boş deri, 12 mm ön kol yakınlığı ve mutlak girişim ölçütleri tamamlanmadı. KAVAL-1'den sonraki tek aday ve tek yerel düzeltme sınırında duruldu. Studio çalıştırılmadı; tam C++ derleme/link yapılmadı.

## Değişen yol

- `bodies/horse.json`: `front_attachment_shape` (actual humerus/ulna/radius + dondurulmuş KAT2 triceps/deltoid/forearm kas kabuğu; 25 mm y satırı, 32 ışın yönü, periyodik/y düzeltmesi, 6 mm tahmini örtü) ve `abdominal_motion` (tek iç kütle tarifi, tüm mutlak genlik/sönüm/deri gecikmesi `tahmin`). Diğer türlerde opt-in profil yok: eski yol. Yeni chart, eklem veya marching/remesh oluşturmuyor. `body_cage.py::front_attachment_shape` ve `BodyCage.cpp::frontAttachmentShape` aynı parametrik radyal sıkıştırmayı bölme sonunda uyguluyor; ön göğüs korunur, arkadaki perde daralır, normal yönünü bozan hareket yerel geometrik trust-region ile azaltılır. Bu normal ölçümünü gevşetmez. Kontrol köşesi/ağırlık/rig temas değişikliği yok.
- `anatomy/horse_muscle_map.json` KAS-2 skin regions: `axilla_loose_fold` bind .02 / deri 1.8 mm + yağ 3.2 mm / slide45 mm; `inguinal_loose_fold` .02 / 1.3+3.5 mm / slide42 mm. Bunlar sadece tahmini yerel kıvrım alanları, bone anchors'dan önce. İkinci KAS-2 fiziksel solve için veridir, bu aşamada fiziksel derinin kaymasını yeniden çözmüş sayılmaz.
- `soft_swing.py`: `swing(clip,body)` eski dört bacak salınımını korur, eski beşinci karın ofsetini sıfırlar. `abdominal_channels`: 2.3 Hz sönümlü tek y/z iç kütle (sönüm .55, taşıma .52, hoof strike 0, sınırlamalar 12 ve16 mm), deri .035 s takip gecikmesi, efor .65 düşürme; gallop/sprint 1 nefes/adım, idle .20 Hz, walk .28 Hz bağımsız. Göğüs denetim katsayısı .020 m × ön temas ortalaması. `abdominal_basis` kompakt birinci-mertebe hacim koruyan curl alanları + gerçek üçgen alanlarına dayalı akı düzeltmesi; son kaburga ve alt/yan karın kütlesi, iki uzamsal Y/Z taşıyıcı alanıyla önde dolup arkada boşalır. Mevcut rig çözümü ve toynak konumları aynıdır. Bu organ veya sonlu-eleman simülasyonu değil, dolu viseral torbanın düşük dereceli yaklaşık hareketi. Motor eş yolu `ONB1_ENGINE.md` (motor ajanının raporu); `FleshSwing` eski karın vektörünü aynı anda uygulamaz. Kaynak/şekil formülü fixture karşılaştırması max 5.55e-17; gerçek Studio runtime henüz doğrulanmadı. Göğüs katsayısı 20 mm, deri üzerindeki gerçek maksimum uzamsal etki yalnız **4.93 mm**; tam fiziksel kürek kayması veya 1–3 cm göğüs düşüşü onaylanmış değildir. Nefes deri etkisi max 2.90 mm.

## Kaynak

[PMID21059059](https://pubmed.ncbi.nlm.nih.gov/21059059/) (DOI 10.1111/j.2042-3306.2010.00289.x): tek Thoroughbred ön çalışması, kürek kraniokaudal kayma 80 mm'ye kadar, dorsoventral değişim gait'e bağlı. Buradaki 20 mm hedef göğüs hareketi doğrudan ölçüm değil, tahmin. [Young et al. PMID1602274](https://pubmed.ncbi.nlm.nih.gov/1602274/): 9 ve11 m/s canter, nefes/adım 1:1; viseral piston tek mekanizma değil. [Attenburrow&Goss PMID8061904](https://pubmed.ncbi.nlm.nih.gov/8061904/): basış, intraabdominal basınç, solunum ve kaburga hacmi faz ilişkisini saha ölçümüyle inceler. Tam genlik/frekans/sönüm ve kıvrım özellikleri tasarım tahminidir.

## Gerçek sonuçlar — `python -B scripts/character/onb1_review.py` 44.20 s

| Ölçü | KAVAL giriş | Son ÖNB | Kapı |
|---|---:|---:|---|
| Bacak ağırlıklı y .60–.95, >25 mm boş deri, 6486 nokta | %60.53 | %33.61 | FAIL ≤%3 |
| y .60–.88 ön kol en yakın gerçek kas/kemik örnek P95 | 94.96 mm | 83.34 mm | FAIL ≤12 mm; max135.16 mm |
| y .60–.88 ≤12 mm oranı | %21.19 | %43.86 | FAIL |
| Lokal alan dışındaki maksimum deri kayması | — | 1.55 mm | PASS ≤3 mm |
| Rest üçgen eski normale karşı yön değişimi | aday 656 | 0 | PASS (oryantasyon koruması; tüm karmaşık kendine-kesişimlerin kanıtı değil) |
| Aktarım | 95,074 v /190,144 t | aynı | PASS, ağırlık/tri/source map aynı, GÖZ protected 3824 bit-eşit |

En yakın ölçüm doğrudan anatomik shell/kemik örnek KD mesafesidir, kapalı üçgen yüzeye kesin analitik mesafe değildir. İlk aday %7.92 boş deri / 25.00 mm P95 iyileşmesi verdi fakat 656 normal karşıtlığı ve omuzda kaba çizgi yarattı; tek düzeltmede göğüs önü korunarak fiziksel yön koruma öncelendi. %33.61 sonuç dürüstçe kısmi. Daha ileri iyileşme bölgesel ağı yeniden kurmayı ve KAS-2 fiziki solve'ı gerektirir. Aynı kaynak sırası korunmuştur.

12 örnek/kilp, 24 gerçek kapalı appendicular kas kabuğu + ön humerus/radius/ulna ve arka femur/tibia/fibula/patella kapalı meshlerinde çift eksenli ray-parity:

| Klip | Kapalı yerel karın patch hacmi max sapma | Kemik içi köşe max (statik yeni şekil → dinamik; yeni eklenen max) | Kas içi max (statik → dinamik) |
|---|---:|---:|---:|
| walk | %0.0148 | 6→6; 0 yeni | 0→0 |
| gallop | %0.0394 | 34→35; 2 yeni | 4→4; 0 yeni |
| rear | %0.1114 | 26→26; 0 yeni | 0→0 |
| idle | %0.0094 | 0→0; 0 yeni | 0→0 |

Hacim ±%2 kapısı bu kapalı yerel karın patch/kapatma modeli için PASS; bütün bağırsak iç hacmi ayrı çözülmüş değil. Mutlak girişim 0 kapısı FAIL, gallop 2 yeni köşe bile kalıyor; gerçek dinamik temas geri-beslemesi yok, motor GPU katı hacim çarpışma çözümü değildir. Yeni belly-only karşıt normal tüm örneklerde 0. Deri takip kanalı duruşta y peak .084 mm, z=0; walk y/z 2.20/.026 mm, gallop 5.50/.438 mm, rear 5.52/8.24 mm (kontrol değerleri). Eski dört limb swing dizisi her klipte bit-eşit; eski belly kanalının tamamı 0. Temas/toynak girdi SHA walk `3965400e9907d967a01757b02c4637b15246d036270845bb7a81dfce45894988`, gallop `6a26056a9940535eea958a434fbf55ab9ad7bab948b704a8159ce0fd72e69988`, rear `4dd04ef207784b0b59abebfb884b14a75bfcb0589f1e415a44c4bbc3a80b79db`. Pose/IK/step verileri değiştirilmedi, iki görüntü aynı frame matrisi. `soft_swing.py` legacy self-test PASS (0.8s), değişen `BodyCage.cpp` MSVC /Zs PASS (koruyucu düzeltmeden sonra tekrar; tam link yok). Motor ayrı parity doğrulaması; kullanıcı canlı derleme yapacak.

## Teslim dosyaları

`docs/dev/.captures/onb1_review/`:
- `base.npz`, `frozen.npz`, `kas2_viewer.npz`, `source_map.npz`: KAVAL-1 yeni göz tabanından aynı indeksli, tam subdivide taban ve aktarılan önizleme uçları. **KAS-2 ikinci fiziksel solve bu tabanı ve eşlenik donmuş dosyayı kullanabilir; eski arşiv değişmedi.**
- `metrics.json`: tam bağımsız ölçüm çıktısı.
- `rest_side_old_new.png`, `rest_front_under_old_new.png`, `walk_side_old_new.png`, `walk_front_under_old_new.png`, `gallop_side_old_new.png`, `gallop_front_under_old_new.png` (sol eski, sağ yeni), aynı gerçek kaynak ağ ve ekran ölçeği. Yan: daha dar ön kol perdesi; gallop'ta medial kırışıklıklar ve tam çözülmemiş gövde bağlantısı hâlâ görülüyor.
- Canlı sayfa `docs/dev/.captures/horse_live/index.html` ana CΟDEX tarafından güncellenir, görüntü kapısına hazır.
