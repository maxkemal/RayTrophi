# D-1K — açı ızgarası (1. aşama, kısmi teslim)

> **Durum:** REFERANS — deri düzeltmesi, açı ızgarası ölçümleri; aşama 1 kabul, 2026-12-30.

> 2026-12-30. İki ayar denemesi tamamlandı. Tekme tepe hatası 8 mm kapısını 0,313 mm aştığı için paket talimatı gereği ikinci aşamaya (kabartma) başlanmadı.

## Uygulama
- `skin_effects.py`: 5 kalça × 4 diz × 4 topuk = 80 sentetik FK pozu; her iki bacak aynı açı ızgarasında. Diz/topuk sınırları rig tanımından doğrudan türetildi, iki uç ve dinlenme dahil. Kalça rig'de açık limit taşımıyor: -80/-45/0/35/70° yalnız sayısal eğitim kapsamı, zoolojik limit iddiası değil.
- Eğitimde animasyon klibi, zaman veya klip adı yok. Dörtnal/tekme yalnız test. Her iki yönde ve her iki bacakta test açı kapsamı dışına taşma 0,000°; sentetik diz/topuk rig limiti taşması 0,000°.
- Sert 16 mm kesme yerine 12,8 mm'de başlayan C1-sürekli üstel yumuşak doyma (16 mm asimptotu). Küçük etkiler aynen korunur; sınırda türev süreklidir.
- Deneme 1: sabit 12 açı taban fonksiyonuna ridge fit. Deneme 2: örnek farkların Gram/PCA rank-12 sıkıştırması, açıya göre thin-plate RBF sürücüsü ve dinlenme bias çıkarması. 12 biçim/bacak / 24 toplam; MusclePose formatı ve rig bağımsız açı sürücüsü korunuyor. C++ katmanı değişmedi; motor sürücüsü ileride ayrıca eşlenmeli.

## Değişmeyen ölçütlerle test

| Ölçüt | Sınır | Deneme 1 dörtnal / tekme | Deneme 2 dörtnal / tekme |
|---|---:|---:|---:|
| Aktif ort. fark mm | ≤2 | 0,895 / 0,814 | 0,465 / 0,562 |
| En büyük fark mm | ≤8 | 9,298 / 12,388 | 4,747 / **8,313** |
| Minimum hacim B % | ≥98,8 | 99,09 / 98,98 | 99,10 / 98,98 |
| Sıkışan yüz tepe B (A) | ≤A | 68(68) / 48(64) | 68(68) / 48(64) |
| Sıkışan yüz toplam B (A) | ≤A | 1229(1232) / 415(430) | 1232(1232) / 399(430) |
| Titreme ort. B (A), mm | ≤A+0,01 | 3,930(3,930) / 8,855(8,857) | 3,930(3,930) / 8,857(8,857) |
| Titreme tepe B (A), mm | ≤A+0,01 | 55,53(55,58) / 119,88(119,88) | 55,52(55,58) / 119,88(119,88) |
| Dinlenme (tam/yaklaşık) mm | 0 | 0/0 | 0/0 |
| Süre | ≤60 sn | 51,51 sn | 53,15 sn |

Deneme 2 dörtnal bölge tepe etkileri (mm): kalça/sağrı 9,69; arka uyluk 15,91; yan uyluk 14,46; baldır/Aşil 14,12.
Tekme: 12,85 / 16,06 / 14,87 / 14,59 mm. Etki sıfıra kaçmadı; dörtnal kalça/arka uyluk ≥5 mm kapısı PASS.
MusclePose format/API ve açı deterministik testi PASS, mevcut 5 sentetik hata enjekte etme self-test PASS.
Deneme 2 dörtnal tüm kapılar PASS; tekme ortalama, hacim, sıkışma, titreme ve dinlenme PASS. Tekme tepe 8,313 > 8,000 mm **FAIL** (0,313 mm); eşik gevşetilmedi.

## Durdurma
İki deneme hakkı bittiği için başka parametre denemesi yapılmadı. Daha fazla ileri çalışma için ayrı karar gerekir (ör. 12 mod altında tepe hatayı oluşturan grid aralığını/enterpolasyonu yerinde ölçmek; bu teslimde kesin kök neden olarak ilan edilmedi).
Kabartma dokusu, UV dikişi, A/B/C ve yan ışık düğmesi Aşama 2/3'e bırakıldı; kullanıcı görsel kabulü yok. `body_viewer.py/.html`, kas modeli, motions/rigs ve C++ dokunulmadı. Doku pişirilmedi, commit ve derleme yok.

