# Fauna • C1, G7 ve G8

## Birey ve tür

Tür ayarları [M9](FAUNA_INDIVIDUAL_VARIATION.md) şemasını kullanır. Tohum, kalıcı birey anahtarı ve ayrı rastgele akışlar aynı boyu, cinsiyeti ve renk tonunu verir. Geyikte dişi olasılığı 0,75, kurt ve tilkide 0,5'tir. Belirli bir sürüde tam sayı kotası uygulanmaz. Dişi geyik modelinin boyu dosyaya işlendiği için ek ölçek 1'dir. Türde variation alanı yoksa eski boylandırma ve malzeme korunur. Kademe mesafeleri 12 ve 35 metredir.

IPC ve Python aynı servisi kullanır. `fauna.animals.around` yanıtında çeşitlendirilmiş bireyin `sex`, `scale` ve `coat_tint` değerleri yer alır. Paketli tonun düşük baytı parlaklığı, yüksek baytı sıcaklığı temsil eder. Sıfır nötrdür. Diğer değerlerde her bayttan 128 çıkarılıp 600'e bölünür. Renk doğrusal uzayda çarpılır. Modelin kademe bileşeninin kesirli kısmı 16 bit tonu taşır. GPU satırı yine 64 bayttır.

## Önbellek

İşçi iplik GLB içeriğini, biçim sürümünü, tür grubunu, ekseni, ölçeği ve klip eşlemesini anahtara katar. Yerel GLB'ler kendinden içeriklidir. Ayrı yan dosyalara başvuran glTF dosyaları disk önbelleğine alınmaz. Sürüm veya özet uyuşmazlığı yeniden pişirme başlatır. Geçici dosya aynı dizinde kapatılıp yeniden adlandırılır. Yazma başarısız olursa canlı bellekten çalışır. Tablo yerleşimi veya pişirme algoritması değiştiğinde CreatureBakeCache.cpp içindeki version artırılmalıdır.

Windows varsayılanı LOCALAPPDATA altında RayTrophiStudio/fauna_cache, Android'de uygulama veri kökü altında fauna_cache kullanılır. RAYTROPHI_FAUNA_CACHE ile konum değiştirilebilir. Yazılamayan dizin veya desteklenmeyen bayt sıralamasında disk adımı atlanır. BDA yoksa geçici şekil çizilir. GLB'ler yerel test varlıklarıdır.

`fauna.status.models` her varyantın toplam tablo boyutunu memory_bytes ve içindeki doku payını texture_bytes olarak verir. Dişi model varsa female altında aynı alanlar bulunur. cache alanı none, bypass, written veya hit olur. gpu_bytes o anda ayrılmış tablo verisidir. gpu_resident, gpu_idle_seconds, gpu_retiring ve rt_referenced alanları son kullanımı ve bırakma durumunu gösterir. Durum sorgusu GPU tablosu ayırmaz.

Çizim veya gölgede kullanılan tabloların süresi gerçek saatle yenilenir. RT yansımaları için kamera dışındaki geometri de kullanıcı sayılır. Son kullanımdan 60 saniye sonra kare başında işaretlenen tamponlar kuyruk çiti başarıyla tamamlandığında bırakılır. RT'den rastera geçerken eski RT kayıtları önce aynı kuyrukta sıfırlanır. Tekrar RT'ye dönünce yüzey yeniden kurulur. Bu sırada yeniden kullanılan tablo bırakılmaz. Kare üretilmediği sürede temizlik ilk sonraki kareye kalır.

## Çevrimdışı doğrulama

| Yerel GLB | Poz MB | Doku MB | İlk pişirme ve yazma ms | Diskten okuma ms |
|---|---:|---:|---:|---:|
| red_deer | 24,80 | 68,51 | 4277 | 429 |
| red_deer_female | 19,16 | 44,74 | 2722 | 289 |
| wolf | 23,27 | 44,74 | 3103 | 311 |
| fox | 20,55 | 44,74 | 2634 | 291 |

Her süre bağımsız testin tek koşusudur. Model başına ek konum hatası en çok 1,95 mm oldu. Güncel erkek geyik GLB'sinde eksik UV1, konumlar, normaller, UV0 ve indeksler eşleştirildikten sonra arşivden aktarıldı. Yeniden dışa aktarımda bu kanal korunmalıdır. Kaynak arşivi değişmedi.

Testler için scripts/test altındaki build_animal_test.bat, build_creature_model_gpu_test.bat, build_creature_model_budget_test.bat ve tests/lw_r2.bat kullanılabilir. Canlı kabul [NEXT_BUILD_CHECKS.md](NEXT_BUILD_CHECKS.md) başındadır.

## Böcek modelleri ve hazır kademeler

Tür JSON'unda "model" isteğe bağlıdır. "path" ana dosyadır. "lods" verilirse
ana dosyanın klasörüne göre iki ek dosya beklenir. Örneğin kelebekte
"../models/butterfly.glb" ile ["butterfly_lod1.glb", "butterfly_lod2.glb"] kullanılır.
Eksik dosya veya uyumsuz klip süreleri hata üretir. Hazır dosyalarda sadeleştirme
atlanır. Üç tablo aynı poz saatini kullanır. "lods" yoksa otomatik yöntem korunur.

İlk seçimde 90, 20 ve 5 piksel eşikleri kullanılır. Geçiş payı yüzde 15'tir.
En büyük dört aday LOD0 alabilir. Damga 1,5 pikselde kaybolur ve 1,725 pikselde
geri gelir. RT bütçesi sıkışırsa önce daha kaba geometri seçilir. Model yüklenirken,
hata durumunda veya cihazda model yolu kullanılamadığında eski böcek çizimi kalır.
Ateş böceği ve sinek sürüsü model istemez.

Uçuşta fly bir çırpıştır. Saat ve bireyin wing_hz aralığındaki sabit hızı fazı belirler.
Konmada yerel y=0 temas noktası ve yüzey normali kullanılır. Çiçekte graze, diğer
konmalarda rest ve idle, ürkünce alert seçilir. TEXCOORD_1.x metre cinsinden kıl
uzunluğu, y kanat maskesidir. G12 arkadan aydınlanan kanada ışık geçirir.
### G14 saydam kanatlar

Böceklerde wing_clear ve Blender'ın noktalı kopyaları için BLEND veya MASK ile
baseColorTexture alfası etkinleşir. Zarın düşük alfa değerleri kesilmez. Örtme
olasılığı doğrudan doğrusal alfadır. Damar, gövde ve kelebek opak kalır.
Arı, uğur böceği ve yusufçukta üç kademede, çekirgede ilk ikisinde zar vardır.

Raster çiziminde TAA'dan önce, derinlik yazan mevcut model geçişinde örnek
elenir. TAA kapalıysa desen sabittir. Gölge atlasında en büyük dört yakın
böcek (en az 20 px) sabit desenle çizilir. Vulkan RT any-hit aynı olasılığı
kamera, yansıma ve gölge ışınlarına uygular. RT türev alamadığı için seçili
kademenin ilk mip düzeyini, raster piksel ayak izine göre komşu mipleri okur.
Android dahil BDA model yolu olmayan cihazlarda önceki böcek çizimi korunur.
Yeni bir ayar yoktur. Betik ve IPC ile türün yüklenmesi fauna.status üzerinden
denetlenir.

Malzeme renk haritası sözcüğünün yüksek biti saydam kanadı belirtir.
Önbellek sürümü ve ilgili shaderlar birlikte güncellenmelidir. Yeni
fauna_model_shadow_frag.spv Player dağıtım listesine dahildir. Eski EXE ve
yeni shaderları karıştırmayın.

Çevrimdışı build_creature_model_gpu_test.bat gerçek LOD tablolarında opak ve
saydam malzemeleri, düşük alfa ve damar örneklerini denetler. Canlı kabulde
gökyüzü önünde iki çakışan kanadı TAA açık ve kapalı, RT ve gölge atlasıyla
inceleyin. Kademeler arasında geçerken gövde ve kelebekte delik olmamalıdır.

Python içinde rt.fauna.status()["models"] ve dış IPC'de fauna.status aynı satırları
verir. kind değeri insects olur. memory_bytes toplam tabloyu, pose_bytes sıkıştırılmış
pozları ve texture_bytes dokuları sayar. Poz hedefi tür başına 8.000.000 bayttır.
Saniyede örnek sayısı idle/rest/graze için 3, glide için 4, fly için 20, diğerlerinde 8'dir.
Klip süreleri değişmez.

| Tür | Üçgenler | Üç kademenin poz baytı |
|---|---|---:|
| butterfly | 8004 / 604 / 28 | 4.426.852 |
| bee | 8082 / 458 / 56 | 4.481.908 |
| ladybug | 6608 / 628 / 80 | 1.507.212 |
| dragonfly | 8306 / 526 / 58 | 3.135.472 |
| grasshopper | 5796 / 438 / 68 | 1.691.392 |

Bağımsız ölçüm için scripts/test/build_creature_model_gpu_test.bat ardından
scripts/test/build_creature_model_raster_probe.bat "%TEMP%\rt_creature_model_gpu\butterfly.bin"
çalıştırılır. RTX 3060, 1280×720, 4 LOD0 ve 496 LOD2, 45.904 üçgen, beş ısınma ve
30 ölçümde medyan 0,109 ms ve p95 0,112 ms. Kelebeğin tüm tablosu 28.632.208 bayttır.
Bu süre yalnız raster çizimidir. RoadValley'de raster ve RT modlarında kamera yaklaşırken
çift görüntü, kanat fazı, ayak teması ve gün batımında arkadan ışık ayrıca kontrol edilir.

## Kuş modelleri ve kemik pozları (G15–G17)

Büyük modellerde poz bütçesi 8.000.000 bayttır. Köşe tablosu bu bütçeyi aşarsa
ortak faunaModel yolu her köşeyi en fazla dört kemikle büker. Her kare ve kemik
için 3×4 float matris (48 bayt), her köşe için bağlama pozisyonu, normal,
dört 16 bit indeks ve dört float ağırlık (48 bayt) tutulur. Büyük pişirmelerde
sınırlar hesaplanırken ilk kare dışındaki köşe pozları bellekte birikmez.
Küçük modellerde önceki sıkıştırma sürer. Hazır kuş kademeleri saniyede 24
örnek alır ve kemik gösterimi daha küçükse onu seçer. Poz ofsetinin en yüksek
iki biti 11 ise kemik, 10 ise sıkıştırılmış köşe tablosudur. Disk önbelleği
sürüm 4 ile yeniden oluşur. İki gösterim de bütçeyi aşarsa model hata verir,
eski gövde çizimi kalır.

Serçede 365 kare × 56 kemik × 48 bayt + 11.719 × 48 bayt + 8 bayt başlık
LOD0 için 1.543.640 bayttır. Üç kademenin pose_bytes toplamı 2.784.516 bayt.
Dokular ve üçgenler bu poz bütçesine dahil değildir. Kızıl geyikte otomatik
kademeler aynı 2.436.200 baytlık kemik tablosunu paylaşır.

Kuşlar kendi dört LOD0 hakkını kullanır. Eşikler 90, 20 ve 5 piksel, geçiş payı
yüzde 15'tir. Daha uzakta raster iki üçgenli damga, RT LOD2 kullanır. 1,5 piksel
ve altında çizim durur. Kamera dışı kuşlar yansımalar için RT seçiminde kalır.
Kabuklar yalnız LOD0'da, tüy boyu ekranda en az bir piksel olunca ve fur_nearest
izin verdiğinde çizilir. Serçede iki kabuk vardır. Gözün uzunluğu sıfırdır.

Serçe JSON'unda model.walk_stride_m ve model.run_stride_m metre cinsinden bir
sekmenin mesafesidir (0,062 ve 0,105). Uçuşta bir fly çevrimi bir çırpıştır.
Gövde 10 Hz güncellenirken kanat fazı alt adımlarda 12 Hz'i korur. Tüneme ve
yerde beslenmede temas noktası modelin ayak kökenidir. Tehdit sırasında kısa
tetikte bekleyişi yerde kaçış sekmeleri ve kalkış izler. Tünekten kaçarken
yerde sekme yoktur. Kuş kayıt biçimi v3, v2 kayıtları okunur.

Python rt.fauna.birds.around(at=[0,10,0], radius=250) ve IPC fauna.birds.around
aynı satırlarda speed_mps ve action döndürür. Mevcut state değerleri korunur.
Action 0 olağan davranış, 1 tetikte, 2 kaçış, 3 dinlenme, 4 konma yaklaşmasıdır.
Model durumu ve poz boyutu rt.fauna.status() veya fauna.status ile okunur.

### Tekrar ölçüm

İlgili SPV'ler güncellendikten sonra komut satırında sırayla çalıştırılır.

```bat
scripts\test\build_bird_test.bat
scripts\test\build_creature_model_gpu_test.bat
scripts\test\build_creature_model_rt_probe.bat "%TEMP%\rt_creature_model_gpu"
scripts\test\build_creature_model_raster_probe.bat "%TEMP%\rt_creature_model_gpu\deer.bin"
scripts\test\build_creature_model_raster_probe.bat "%TEMP%\rt_creature_model_gpu\sparrow.bin"
```

RTX 3060, 1280×720 bağımsız gövde geçişi, 5 ısınma ve 30 ölçüm. Tek geyik
LOD0 15.960 üçgen, medyan 0,278 ms. Dört yakın ve 296 uzak serçe 75.024 üçgen,
medyan 0,146 ms, p95 0,165 ms. Bu ölçümde tüy boyu bir pikselin altındadır.
RT hesaplama shaderında sekiz karede 354.240 köşenin CPU referansından en
büyük farkı 0,0000167 mm. Canlı RoadValley kontrolünde dal ve yer teması,
kamera yaklaşırken kademe ve tüy geçişi, kaçış, RT yansıma ve gözler izlenir.
