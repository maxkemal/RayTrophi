# R4 — ReSTIR maliyeti ve yerel ışık deneyi

## R4-1

RESTIR_GI_PLAN.md sonuçlarında 840×472 için zamansal 1,8 ms, uzamsal 1,3 ms
ve RT farkı yaklaşık 3 ms. Bunlar eski ölçümlerdir. Toplam yaklaşık 6,1 ms
karşılığında GI kazancı %1–9. Dolaylı varyans payı gündüz 0,04, gece 0,14 ve
içeride 0,19. Doğrudan ışık seçimi bu üç örnekte daha çok gürültüyü etkileyebilir.

- Önceki 1/8 yeniden gölgeleme tam katılımda kare başına ortalama 49.560
  ek yol demekti. Yeni sürüm normal ikinci vuruşu kullanır, ek yolu kaldırır.
  Yaş 0–7. Söndürülen ışığı sekiz kare ve sonrasında SVGF öncesinde kontrol et.
- Uzamsal görünürlük üst sınırı 396.480 sorgu. Taze yerel kazanan için sıfır,
  aktarılan kazanan için görünürlük açıkken bir. Tasarruf kazanan oranına bağlı.
  İstatistik sayaçları 8×8 grupta birleştirilir.
- 24 B kayıt, tam hassasiyetli xyz, RGB9E5, iki signed normalized 8 bit normal,
  FP16 ağırlık ve 32 bit etiket içerir. FP16 sınırı 65504. İki tampon eskiden
  1680×945×64 = 101.606.400 B. R4-H ile 840×472×48 = 19.031.040 B,
  960×540×48 = 24.883.200 B. Boyut değişiminde geçmiş sıfırlanmalı.

## R4-2 deney paketi

Kaynak shader klasöründe raygen, closesthit, restir_gi_temporal ve
restir_gi_spatial için standart .spv GI, _di.spv DI sürümüdür.
Toplu derleme RT_RESTIR_DI=1 ile ikinci seti oluşturur. Çalışan süreci
kapatıp yalnız test çalışma dizininde dördünü aynı anda standart dosya
adlarına eşle. Geri dönüşte standart dörtlüyü yükle. Paket değişiminde
geçmişi koruma. R4-H gerekir. Varsayılan kapalı, mevcut render.set_restir_gi
anahtarı deney paketinde DI'yi yönetir. GI ile aynı anda çalışmaz.

İlk opak kamera yüzeyinde güneş örneği bağımsızdır. Yerel ışık ağırlığı
mevcut ışık önemini ve geliş kosinüsünü kullanır. Alan ışığı desteği için
kosinüs tabanı 0,03. Taze adayın kütlesi hedef / seçim olasılığı, önceki
önerininki güncel hedef × W × M. Kazanan W = toplam kütle / (toplam M ×
kazanan hedefi). Görünürlük ve BSDF yalnız güncel yüzeyde hesaplanır.
İlk vuruştan önce boş AOV sözcükleri girdiyi, statik yüzeyde kullanılmayan
önceki deri konumu dönüşü taşır. Set0 ve payload boyutu değişmez.

Önceki piksel veya %50 olasılıkla yakın komşu önerilir. spatial_samples=0
komşuyu kapatır, 1–3 piksel yarıçapını seçer. Hareket vektörüyle yeniden
izdüşüm yapılmaz. Malzeme, normal ve kamera mesafesi uyuşmazsa taze seçime
dönülür. Geçmiş M en çok 7. Sayaçlar birleştirilen merkez ve komşu
önerilerini sayar. Hareket, değişen ışık listesi, spot sınırı, kısmi
örtülme ve parlak malzemelerde seçim yanlılığı ayrıca ölçülmelidir.
Tek yerel ışıkta veya gürültü yalnız gölge örneğinden geliyorsa ışık kimliği
seçimi kazanç sağlamayabilir.

## Kabul

python -B scripts/test/test_restir_r4.py ile kayıt, tam destekli iki dağılımın
analitik ortalaması ve yerel SPIR-V kontrol edilir. Canlı A/B için aynı kamera
yolu, ışıklar, SVGF, FSR ve örnek sayısını sabit tut. Kapalı, GI ve DI
ölçümlerinde RT farkı ve iki compute süresini topla. GI toplam hedefi ≤2,5 ms.
DI gece ve iç mekânda hareket gürültüsü hedefi −%35, ek süre ≤2,5 ms.
Her ikisinde ortalama doğrusal parlaklık farkı ±%2 içinde kalmalı.
Bu hedefler sürücü üzerinde henüz doğrulanmadı.
