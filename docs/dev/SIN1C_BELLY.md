# SİN-1C · Dörtnalda ön karın çizgileri

**Durum:** Kıl yönü kusuru ölçüldü ve kaynakta düzeltildi. Yeni çalıştırılabilir dosya ve görsel kabul bekliyor. Eski motorla üretilmiş bir görsel, yeni C++ kodunun kanıtı sayılamaz.

## Aynı karede ayrıştırma

- Referans: `docs/dev/.captures/sin1b/isik_denemesi_dortnal.png`. Ölçüm 18:13 Studio'nun Sin1Horse / Sin1Gallop, Animated kare 15'te verdiği gerçek 55 skin matrisi, efor katsayıları ve kanonik UV'li ağ üzerindedir. 257 gerçek CPU dünya konumuna en büyük fark 0,000316 mm. GPU readback değildir.
- 1680×945 yan kamerada ön karın penceresi x=(775,886), y=(486,572); +X dış yüz, aynen her deneye uygulanır. 1.027 üçgen, 590 köşe, 1.466 ortak kenar. UV dikişleri kaynak yüz indeksleriyle yeniden eşlenir; dikişleri gerçek kıvrım saymayız.
- Abdominal dört katsayı ve 4×3 et hareketi bu karede **tam sıfır**. Geometrik komşu diyhedral P95: rest 3,71°, yalnız efor 3,84°, yalnız LBS 6,49°, gerçek poz+efor 6,49°; son durumda >30° kenar 0. Gerçek pozu saklamadık. Gölgelendirmede kullanılan taşınan normal ile pozlanmış üçgenlerden hesaplanan düzgün köşe normali arasındaki fark P95 36,22°; bu bir normal haritası boyası değil.
- Ayrı yerel ağırlık yumuşatma denemesi P95'i yalnız 6,49→6,37° indirdi, bazı köşeleri 17,18 mm oynattı ve Laplasyen P99'u kötüleştirdi; reddedildi. Kanonik skin/fascia, kemik ağırlıkları, morf, renk ve normal haritaları değiştirilmedi.

## Kanıtlanan neden ve düzeltme

Eskiden her guide için teğet eksen yalnız üçgenin **ilk kenarından** çıkıyordu. Kayma / eşit olmayan uzama altında aynı sürekli tüy akışı komşu yüzün farklı ilk kenarına göre farklı dönüyordu. Üçgenlerin kök konumları doğru kalsa da tel yönü ve yansıması şeritlenebiliyordu. Deri üzerindeki her tonal çizginin tek sebebi olduğunu iddia etmiyoruz.

`HairSystem_Skinning.cpp` artık yalnız kısa (≤25 mm) ve dinamiği kapalı guide'da iki üçgen kenarından teğet deformasyonunun **polar dönüşünü** kullanır. Özel `HairGuideFramePolar.h` 2×2 kapalı formdur; ters matris, iterasyon, ek tampon veya per-child işlem yoktur. Dejenere/ters yüz eski güvenli çerçeveye düşer. Kök, uzunluk ve tüm uzun/dinamik tellerin özgün yolu değişmez. Tek referans guide üretimi; CPU child hazırlığı ve `hair_expand.comp` aynı pozlanmış guide CP'lerini kullanır. Shader/descriptor/ABI ve kanonik asset değişmedi.

| Aynı örnekler, komşu yön farkı | Bind P95 | Eski kare 15 | Yeni kare 15 |
|---|---:|---:|---:|
| Sürekli alan, 1.466 ortak kenar | 2,99° | 35,41° | 4,39° |
| RTP'den okunan gerçek guide (635 yerel, 446 çift), P95 | 2,98° | 31,99° | 5,44° |
| Aynı gerçek çiftler P99 | 4,68° | 42,92° | 9,13° |

Çiftler: ROI içinden, ayrı yüzlerde, bind pozunda ≤25 mm mesafede en yakın guide; her çift bir kez. 25.000 gerçek guide okundu. Ek kök hareketi 0, uzunluk hatası <0,000001 mm. Sonuç tüm milyonlarca GPU child için okunmuş ölçüm değildir.

## Doğrulama ve tek derleme

- Release tlog + proje IncludePath ile `cl /std:c++20 /Y- /Zs`: `HairSystem_Skinning.cpp` Studio 4,43 s ve Player 4,38 s **PASS**, gerçek cl çıkışı 0; mevcut C4530 uyarısı. Tam derleme yapılmadı.
- `scripts/test/test_hair_guide_frame.cpp` (gerçek helper): özdeş, dönme/ölçek, saf gerinim, köşe sırası, dejenere/ters ve mikrometrik ölçek için 7/7 PASS, çalıştırma 0,05 s. C++ ile 190.144 gerçek yüz 0,045 s; bağımsız NumPy formülünden maksimum hedef bölge farkı 0,000012°. Tüm yüz denetimi 2,58 s; 25.000 yerel guide denetimi 2,50 s.
- Sonraki **tek** Studio/Player derlemesine yalnız `HairSystem_Skinning.cpp` (yeni özel başlık ile) eklenir. Aynı kamera/ışık/yoğunluk, Sin1Gallop kare 15 ile kısa kürk açık-kapalı değerlendirilip karın şeritleri, kök ve uzun yele kontrol edilir.
- Yerel yeniden üretim: depo kökünde `python -B docs/dev/.captures/sin1c/check_belly_zs.py`, `belly_verify.py` ve `belly_native_guides.py` (son ikisi de aynı klasörde). Kanıt `belly_frame15.json`, `belly_verified.json`, `belly_guides_verified.json`, `belly_syntax_results.json`. Hatalı/saat farkı olan tahminî zamanlayıcı paleti kullanılmadı; frame15 için kaydedilmiş motor paleti zorunlu.


## 18:13 motoruyla doğrudan tüy A/B (kaynak düzeltmesi ÖNCESİ)

- Aynı Animated Sin1Gallop kare 15, kamera/ışık/pozlama: `sin1c/02_gallop_side.png` (128 spp, 50,25 s) ve `sin1c/diagnostic_gallop_skin_only.png` (Sin1Coat gizli, 16 spp, 9,20 s). Deri yalnız çizimde ciddi enine kırışık görünmüyor; tüy açıldığında bu alanda yeniden yönlü ton şeritleri beliriyor. Yele ve poz korunuyor. Bu gerçek native A/B, yukarıdaki yön ayrıştırmasını destekler.
- Sabit iç karın ROI: x=[788,862), y=[492,526); 2 px ve 8 px Gaussian farkı ile bant-sınırlı sRGB kodlu luma, RMS **2,503 → 1,566** (8 bit düzeyinde), |fark| P95 **5,568 → 3,030**. Farklı spp ve örtücülük nedeniyle bunlar mutlak gürültü/ışık kalitesi ölçüsü ya da yeni kodun kabul eşiği değildir. Yeni C++ çerçevesi bu iki eski exe render'ında henüz yok.

