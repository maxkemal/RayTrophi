# Sıkı MAC karosu P2G A/B

**Rafa kaldırıldı.** 7×6×6 shader yolu ve deneme betiği aktif ağaçtan
çıkarıldı. [Arşiv yaması](archive/P2G_SIKI_MAC_KARO_2026-12-09.patch)
deneyin çalıştırılabilir kaynaklarını saklıyor. Ölçüm kayıtları aşağıda.

4³ hücreli bir parçacık bloğunda ikinci dereceden MAC stencil'i, yüz
bileşeninin kendi ekseninde 7 düğüme, kaydırılmış iki eksende 6 düğüme
uzanır. Sıkı varyant momentum, ağırlık ve gerilme için iş grubu başına
2.268 float (8,86 KiB) paylaşımlı bellek ayırır. 9³ varyantı 6.561 float
(25,63 KiB) ayırır. Karo sınırını aşan bir katkı mevcut global atomik
yazımdan geçer. İki varyant aynı 21 descriptor bağlamasını ve 64 baytlık
push constant düzenini kullanır.

## RTX 3060 ölçümü

Bağımsız Vulkan probunda NVIDIA 621.24 sürücüsü, aynı GPU tamponları ve
8 parçacık/hücreli deterministik kar yerleşimi kullanıldı. İlk 5 çift
ısınma örneği çıkarıldı. Kalan 12 çiftte A/B sırası her örnekte ters
çevrildi. Tabloda bir P2G çağrısının GPU medyanları, milisaniye
cinsinden. Toplam sütunu her örneğin toplamından ayrı hesaplandı.
Sort sütunu dört geçişin tamamını, scatter sütunu iş grubunun
paylaşımlı karoyu sıfırlamasını ve grid'e yazmasını içerir.

| Parçacık | Karo | Clear | Sort | Scatter | Normalize | Toplam |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100.000 | 9³ | 0,037 | 2,845 | 1,400 | 0,053 | 4,358 |
| 100.000 | 7×6×6 | 0,037 | 2,809 | 2,383 | 0,057 | 5,346 |
| 1.000.000 | 9³ | 0,290 | 20,197 | 13,350 | 0,497 | 34,135 |
| 1.000.000 | 7×6×6 | 0,290 | 19,671 | 23,628 | 0,503 | 44,425 |

Her iki ölçekte de toplam ve scatter süresi arttı. Dar karoda her yüz
için adresi tek kez hesaplayan ayrı deneme de sonucu değiştirmedi.
Daha küçük karo, paylaşımlı bellek taramasını küçültmesine rağmen
scatter zamanını düşürmedi. 9³ dağıtım varsayılanı olarak kaldı.

### Kütle ve momentum

Grid ağırlıkları ile APIC momentumu, scatter sonrası ve normalize
öncesi okundu. Tabloda sıkı karo eksi 9³ sonucu var. Parçacıklar
sıfırdan farklı affine hız ve gerilme içeriyordu.

| Parçacık | Kütle farkı XYZ (kg) | Momentum farkı XYZ (kg·m/s) |
| ---: | --- | --- |
| 100.000 | +4,14e-08 / -9,09e-08 / +4,46e-08 | +2,61e-08 / +7,28e-09 / +4,32e-08 |
| 1.000.000 | +1,26e-07 / -4,86e-07 / +7,26e-07 | -4,55e-08 / -1,98e-08 / -7,16e-08 |

Grid yüzü başına en büyük fark yaklaşık 1,03e−8 kg ve 2,10e−9 kg·m/s.
Ek 96 parçacıklı GPU denemesi, FLIP kapalı ve açıkken kısmi blokları,
karo kenarını ve clamped sorter nedeniyle global atomik yola giden
parçacıkları kapsadı. Her iki deneme parite eşiğini geçti.

C++ sözdizimi denetimi ve SPIR-V Vulkan 1.2/1.1 doğrulaması geçti.
Buradaki ölçümler Studio'dan bağımsızdır. Uçtan uca Studio A/B'si
yapılmadan deney kapatıldı.
