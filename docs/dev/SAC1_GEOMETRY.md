# SAÇ-1 · At yelesi, perçemi ve kuyruğu

> **Durum:** ARŞİV — 20:58 derlemesinde canlı kabul: yele, malzeme, temas, kökler geçti; tam kürk hızı 0,63 kare/s kaldı, devamı `ANATOMY_WORK_PACKAGES.md` HIZ-2.

30 Aralık 2026. Kullanıcının son görsel tarifi **C**: yele/kuyruk hafif dalgalı, gevşek bukleli; çocuk tellerin dipleri ayrık, uçları yalnız biraz toplanır. Bu rapor üretim geometrisi ve çevrimdışı hareket denetimidir. Canlı görsel, VRAM ve FPS sonucunu SAÇ-1 ana teslimi verir.

## Üretim ve dosya eşliği

- `BodyMane.cpp` yeni atı gerçek bağ pozu derisinden üretir. Özel `HorseLongGroom.h` C++ çekirdeği yalnız at için çalışır. Yele yönü iki taraflı, tutam aralıkları ve kat fazları düzensizdir. S kıvrımı kılavuza işlenir; kökler yer değiştirmez. Perçemde üç asimetrik üst üste düşen uç, kuyrukta kök normali çevresinde radyal açılma ve sonra aşağıda gevşek toplanma vardır. Siyah/boyalı kart, tel shader değişikliği veya sahneye özel görüntü hilesi yok.
- **A:** hacim ve parlama geldi ama yele kenarı çok düz, perçem tek kama görünüyordu. **B:** düzensiz tutamlar ve belirgin uçlar; ilk tarif için seçildi. **C:** ayrıca istenen yumuşak S/bukle ve gevşek tutam uçları. Yönlendirme tabanda sıfırdır; kat başına uçtaki kılavuz yönlendirmesi B’de %50–69 iken C’de %36–47. Bu değer çocuk telinin çekimi değildir.
- Sinematikte üç native groom vardır. Oyun/kart yolunda üç geometrinin kılavuzları bir `*_mane` içinde kalır: tek kart bütçesi, eski ad ve atomik undo korunur. Gerçek yeni oyun atı, `RtApiRigBody.cpp` içinde çağrılan **iki subdivision** seviyesinde de üç kök bölgesini üretti (126/12/3.218 yüz). Bir seviyeli kaba önizleme kafesinde güvenli 4 cm şerit çıkmazsa eski yol korunur; bunu yüksek ayrıntılı teslim saymıyoruz.
- Yalnız yeni, eşleşen at gövde groom’unda kısa kıl .34/.36/.76 ve .25 sıcak tint; önceden düzenlenmiş gövde malzemesi kart pişirmede değiştirilmez. Uzunlarda melanin .31 / kızıllık .12, roughness .16 / radial .22, specular tint .10 / tint 0, hue/value .018/.035, devam sekmesi 3. Uzun kılın paketlenmiş coat rengi kapalıdır. Diğer türlerin varsayılanları değişmedi.
- 20:09 exe’nin doğal native v3 kıl blokları ve `boundFaceSubset` JSON’u **aynı C++ üreticiden** geldi; Python yalnız taşıma ve doğrulamadır. Kalıcı kaynaktan yeniden çıkarılan `geometry_selected` üç JSON ve üç `.bin`, render edilen `geometry_c` kopyasıyla **bayt bayt aynı**. Kabul edilen kanonik `horse.rtanat` değişmedi.

| Groom | Kılavuz + çocuk | Kök hata maks. (mm, kılavuz) | Boy P05 / P50 / P95 (cm) |
|---|---:|---:|---:|
| Yele | 1.312 + 59.040 | 0,000164 | 23,8 / 33,8 / 43,7 |
| Perçem | 224 + 10.080 | 0,000177 | 14,3 / 19,7 / 25,0 |
| Kuyruk | 896 + 40.320 | 0,000159 | 55,2 / 68,3 / 80,4 |
| Toplam | **111.872** | **<0,00018** | Sınır 150.000 |

Kuyruk ortası 268 mm, uç 118 mm genişliğinde. 12.866 kuyruk yüzünün 12.832'sinde ortalama kuyruk kemiği ağırlığı >%50; diğer 34 yüz sağrı-kuyruk geçişindedir. Medyan kuyruk kemiği ağırlığı %100. Yelede 57, perçemde 10 serbest kılavuz var; kılavuz çiftlerinin arasındaki kollar da örtüşüyor.

## Çocuk teller: taban mı uç mu?

Mevcut CPU/Vulkan kök yolu: alan CDF → barycentrik gerçek deri kökü → en yakın üç kılavuz. Çekim vektörü çocuk kökünden kılavuz merkezine; uzunluğu 12 mm ile sınırlı, katsayı **0,33 × t²**. Tabanda sıfır; uçta en çok 3,96 mm. Kökleri bir merkeze yığmıyoruz. İplik uçları iğne gibi tek noktaya çökmez.

Tüm **109.440** çocuk üzerinde aynı PCG/alan/nearest-3 hesabıyla bağ pozu referansı: 109.440 farklı kök, en yüksek barycentrik yuvarlama farkı **0,000211 mm**. Yele çocuklarının kök şeridi **39,45 mm**; dipte en yakın komşu medyanı 0,300 mm (kuyruk 0,558 mm). Çocuk ucu çekimi medyan/P95: yele **0,38/1,00 mm**, kuyruk **0,71/1,81 mm**. Bunlar ekran ölçümü değil, native genişletmenin aritmetik denetimidir.

## Dörtnal ve boyun teması

- İlk mevcut kapsül çözümü C++ hareketi üretiyor fakat tek başına yeterli değildi: B’de 160 kılavuzluk örnek turunda 25. tikte 212/2.640 örnek deri içinde, en derin **44,9 mm**. Kontrol merkezlerini kıpırdatmayan kök kanıtı, boyuna temas kanıtı değildir.
- Ek düzeltme: `HorseNeckSupportRuntime.h` / `HorseNeckContacts.h`. Yalnız atın gerçek boyun şeridinde uzun dinamik kılavuz için, bağ anında kontrol ve segment ortasına yakın deri vertex’leri seçilir. Serbest uçların ileri/geri komşu desteği de önbellektedir. Dinamik alt adımda capsule/Verlet korunur; zaten pozlanmış gerçek vertex konumu ve normaline göre sadece içeri giden kontrol düzeltilir. Kök asla oynatılmaz, temastan sahte hız çıkmaması için önceki konum aynı miktarda taşınır. Desteğin kayıtlı iki sunum pozu gerektiğinde sabit 60 Hz adım zamanına enterpole edilir. Her karede 190 bin üçgen taranmaz; çocuk teller ayrıca simüle edilmez.
- Gerçek sinematik at, 24 dörtnal aralığı / 1 saniye, **1.312 yele kılavuzunun tamamı, 61 poz** (60 Hz), 16 nokta ve 24 at kapsülü. Doku effort’u kaydedilmiş 15. kare değerinde sabittir. Kökler üçgenin üç köşesi ayrı ayrı skinlendikten sonra barycentrik alınmıştır. Kuvvetsiz native çözücü; performans testinin yerine geçmez.
- Tüm 15 kontrol ve 15 segment ortası gerçek üçgen deriye karşı test edildi: **2.400.960 örnekte 0 içeri giriş**. En yüksek kılavuz kök hatası **0,000084 mm**. Yele uçlarının hedefe göre RMS gecikmesi **17,45 mm**; tutamlar arası gecikme vektörü dağılımı medyan **15,69 mm**. C’de tek yüz desteğiyle en uçta kalan 3,88 mm çene-boyun kaçağı, komşu destekle kapandı. Sayaç seçilmiş birkaç pozla sınırlı değil.
- Bu test 61 örnek zamanında kılavuzları denetler; sürekli zaman, B-spline üzerindeki her nokta, her çocuk tel ve her klip için çarpışmasızlık kanıtı değildir. Yeni temas yolu **20:09 exe’de yoktur**. O makinenin gerçek crop/render görüntüsü geometri ve malzeme içindir; kaynak düzeltmesinin tam yükte canlı kabulü bir sonraki derlemededir.

## Doğrulama

- `python -B scripts/test/check_horse_long_groom.py` → kanonik asset’ten üretim, native v3 ve kökler. `scripts/test/horse_long_fixture.cpp` aynı dar üretim başlığını çağırır.
- `python -B scripts/test/check_horse_long_children.py docs/dev/.captures/sac1/geometry_c` → tüm uzun çocuk kökleri ve zayıf uç çekimi.
- `python -B scripts/test/check_horse_long_motion.py geometry_c --full --all-ticks` → arşivlenmiş gerçek SİN-1 gallop sahnesi/15. kare ve kanonik veri gerekir. `geometry_c/all_ticks_motion_checks.json` kare kare sonuç. Tek iş parçacıklı /O2 kanıt koşusunda ek yerel temas ortalaması 1,82 ms; mevcut kapsül çözücüsünün o testteki maliyeti canlı Studio süresi veya FPS olarak yorumlanamaz.
- Gerçek Release tlog seçenekleri, `/Y- /Zs /std:c++20`: **Studio ve Player** `BodyMane.cpp, HairSystem.cpp, HairSystem_Skinning.cpp` geçti. `RtApiGameFur.cpp` yalnız Studio hedefinde, geçti (Player projesine kayıtlı değil). Kaynak/değer değişikliği dışında shader ve SPV yok. Herkese açık `BodyMane.h` maliyeti 3 TU. Tam ürün derlemesi veya canlı yeni-binary performans kabulü burada yapılmadı.
