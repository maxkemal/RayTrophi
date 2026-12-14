# RoadValley yol aydınlatması

Yerel RoadValley projesine sekiz adet A_05 gömülür. Yol istasyonları 25, 39,
53, 66 ve 78 metredir. Direkler iki omuzda sırayla yer alır. Cam, ampul
ve metal başlık ayrı bir statik düğüm oluşturur. Her ışık camın hemen
altında aşağı bakan, gölgeli 70° spottur. Yoldaki beş lambanın menzili 15,5 m,
07 girişinin iki yanındaki ve batı servis alanındaki üç lambanın menzili
12 metredir. Avlu ışıklarının etki kutusu Z=6,85 m sınırında kesilir.

## Davranış

Oyuncu Z=6,8 m sınırından dışarı geçtiğinde 32 iç aydınlatma ve iki durum
ışığı gizlenir. İçeri dönüşte yalnız sağlam aydınlatmalar görünür olur.
Görevlerin seçtiği şiddet korunur. Güneş, anten ve geçici efektler
bu gruba dahil değildir. Yol lambalarının görünürlük sırası sabittir.
Şiddet değişimi ışık tamponunu günceller. Arızalar gölge atlasında
yeni bir ışık veya hareketli geometri oluşturmaz.

Oyun sahnesi sayısal `scene.environment.daylight` değişkenini tanımlarsa
ortak çalışma zamanı her 0,5 saniyede oyuncu konumunda değerini günceller.
Oyuncu yoksa kamera, o da yoksa dünya merkezi kullanılır. Değer 0–1
aralığında bir tahmindir. Güneş yüksekliği, alçak ve orta katmanların
örtüsü ve yerel fırtına hücreleri hesaba katılır. Şimşek parlaması ve
kamera pozlaması bu değere girmez. Hava verisi yayımlanmayan platformlarda
varsayılan 1'dir. Bulut dokusundaki tek tek delikler örneklenmez.

Giriş eşikleri 0,28–0,35 arasındadır. Kapanma eşiği her lambada 0,11
daha yüksektir. Kontrol aralıkları 0,81–2,39 saniyedir. 2, 5 ve 7 numaralı
lambaların düşüşleri farklı güç, bekleme ve toparlanma süreleri kullanan
uzun diziler halinde tekrarlanır. Başlık hasarı `persistent` kapsamına
yazılır. Aynı oyun akışında hava, bölge veya arıza döngüsü bunu sıfırlamaz.
Yeni oyun için varsayılan değer sağlamdır. Disk kaydı otomatik oluşturulmaz.

## Sorgulama ve kabul

Python ve dış IPC aynı oyun verisini okur.

```python
query = dict(scope="scene", name="environment.daylight")
rt.game.blackboard("get", query)
client.call("game.blackboard", operation="get", config=query)
client.call("game.blackboard", operation="get",
            config=dict(scope="persistent", name="ss_valley_pole_2.broken"))
```

Tanımsız anahtarda `exists=false` döner. Eksik veya metin olmayan ad
isteği reddedilir. Sahne kurallarını `game.rules_v2` ile izleyin.

1. `python -B scripts/test/check_valley_street_lights.py` ile yerel RTP8
   gruplarını, kuralları ve yedekteki ikili verinin korunduğunu denetleyin.
2. x64 Release artımlı derlemeden sonra RoadValley'i Player'da açın.
   Açık gündüz, yoğun bulut, gün batımı ve yeniden gündüz geçişlerini deneyin.
   Sabit havada tek bir şimşek anahtarlama yapmamalı.
3. İlk kesintiyi lamba yandıktan sonra ölçün. 2 numara 2,4 sn sonra
   0,72 sn söner, 0,36 sn sonra kısılır. 07 girişinin doğusundaki 7 numara
   4,2 sn sonra 0,86 sn söner. 5 numara 7,1 sn sonra 0,94 sn kısılır.
   Gündüz ve bölgeden çıkış bekleyen arıza ve toparlanma sayaçlarını siler.
   Hasarlı başlık aydınlanmamalı. İstasyona girip çıkarken kırık iç
   lambaların kapalı kaldığını denetleyin.
4. Player'da sabit kamerayla kar ve geceye geçin. `viewport.frame_timings`
   yanıtındaki `shadow_lights` listesini arıza öncesi ve sırasında karşılaştırın.
   Her seçili spot bir gölge yüzü kullanır. Kısa kesinti gölge isteğini korur.
   Kalite bütçesi tüm ışıkların aynı anda seçilmesini sınırlayabilir.
5. Yalnız 2, 5 ve 7 için cam ve ampul ayrı malzemelerdir. Kesinti sırasında
   ilgili başlığın parıltısı ışıkla birlikte azalmalı ve geri gelmeli.
   Başka bir başlığın parıltısı bu kesintiden etkilenmemeli.

Python ve IPC üzerinden `game.rules_v2` kurallarında `light.set` eylemine
isteğe bağlı `"emission":{"material_name":1.0}` alanı eklenebilir.
1–8 malzeme adı (1–128 bayt) ve 0–10000 arası şiddet kabul edilir.
Geçersiz eşleme `light_set_invalid_emission`, bulunamayan ad
`light_set_material_not_found` döndürür. Paylaşılan malzeme tüm kullanıcılarını etkiler.

## Yerel sahneyi yeniden üretme

İlk kurulum için lambasız RoadValley kopyasında Blender 5.3 ile
`blender --background --factory-startup --python scripts/son_sinyal/export_street_light.py`
çalıştırın. Ardından `python -B scripts/son_sinyal/valley_street_lights.py`
ile ön kontrol yapın. Kapalı projede aynı komuta `--apply` ekleyin.
Beş lambalı sürüm de yükseltilebilir. İlk üç dosya sıfırdan kurulumda
`.rtp.before_street_lights`, yükseltmede `.rtp.before_yard_lights` dizininde saklanır.
Geri dönüşte RTP, .shared ve .bin birlikte geri alınmalıdır.

Sekiz lambalı, nöbetçileri eklenmiş 262 malzemeli sürümde son adım olarak
`python -B scripts/son_sinyal/roadvalley_lamp_links.py` ile ön kontrol yapın.
Kapalı projede bir kez `--write` ile uygulayın. 268 malzemeli sürümde tekrarlamayın.
İkili karşılaştırma için kabul testine `--baseline <yedek_dizini>` ekleyin.
