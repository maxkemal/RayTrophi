# Sarmaşık ve çit kabul planı

## İkinci aşama kabul ölçütleri

Climbing Ivy için Sample world guide > Follow mesh ya da vegetation.path içinde
`projection="follow"` kullan. İlk normal dışarı bakmalı. Başlangıç aralığı
0,08 m. Her noktada önceki normal çevresindeki beş yönden uygun teması seçer.
İlk mesh adını kilitler. Aynı adlı farklı nesneler için benzersiz ad kullan.
Yol hareketli bir yüzeye bağlı kalmaz. Keskin dönüşlerde kılavuzu sıklaştır.

Privet Hedgerow ve Wild Rose Hedgerow yerel Tall Privet ile Wild Rose
üreticilerinin üç tohumlu örneklerini kullanır. Gül formu mevcut çalı
modelidir. Yeni bir çiçek modeli içermez. Mixed Border için plant1, plant2 ve
plant3 alanlarında 14 temel türden seç. Sıra tekrar eder. spacing hedef aralığı
belirler ve tam aralık sayısına yuvarlanır. variation ölçeği, scatterWidth
yanal sapmayı, tint ortak rengi yönetir. Eğimli yolda tam temas için yanal
sapmayı sıfırla. Kökler yana kaydırıldıktan sonra ikinci kez ışın atılmaz.
Her hat tek düzenlenebilir nesnedir. En fazla 96 bitki ve 450 bin üçgen.

Örnek IPC parametreleri

```json
{"species":"Mixed Border","save":false,"parameters":{"path":[[0,0,0],[3,0,0],[3,0,2]],"plant1":"Lavender","plant2":"Daisy","plant3":"Short Meadow","spacing":0.5,"scatterWidth":0.06,"seed":7}}
```

- Follow mesh ile eğri duvarda ilerle, yüzey adı değişince veya destek kesilince
  taslağın değişmediğini kontrol et. Karşı yüzdeki ikinci duvara atlamamalı.
- Doğal çitlerde ayrı çalı siluetleri ve eğimli yolda dik büyüme beklenir.
  Mixed Border için üç türü değiştir, aralık ve sapmayı ayarla. Açık yolda uçları,
  kapalı yolda başlangıcın tek kez eklenmesini denetle.
- Dar ve geniş panelde klavye ve fare, geri alma, RTP ve iki kalite için
  tür sırasını, kök konumlarını ve çiçek renklerini karşılaştır.

- Landscape > Climbing Ivy ve Boxwood Hedge için Shape > Quick edit içinde yerel XYZ
  değerlerini klavye ve fareyle değiştir. Nokta ekle, sil, geri al ve yinele.
  320 ve 560 px genişlikte, %100 ve %150 ölçekte alanlara erişimi ve canlı önizlemeyi kontrol et.
- Dönüşümlü bir sahne spline'ını seç. Açık eğride başlangıç, dirsek ve sonu karşılaştır.
  Kaynak spline değişirse yeniden örnekle. Kapalı çit dikişini ayrıca incele.
- Duvar için Mesh seç, dış normali gir ve hedefin adını ver. Yanlış ad, boşluk veya
  yetersiz menzil eski yolu korumalı. Terrain ile eğimli zeminde çitin dik kalmasını kontrol et.
- Scene Apply, geri alma, yeniden düzenleme ve RTP açılışında yolu karşılaştır.
  Mevcut nesnenin yerel yolu düzenlenebilir. Dünya örneklemesi yeni taslakta yapılır.
- Reference ve Scatter görsellerini yakından ve uzak kartta karşılaştır. Keskin köşelerde
  iç içe geçen yüzler, duvarın arkasına sarkan yapraklar ve dalların temasını kontrol et.

## Kullanım ve sınırlar

Yeni taslakta Sample world guide ile Current points veya sahne spline'ı seçilir.
Origin nesnenin dünya konumudur. Mesh yönü yüzeyden dışarı bakar, Terrain varsayılanı
+Y'dir. Reach iki yöndeki mesafedir. Target en yakın mesh adını doğrular, engelleri
atlamaz. Step kılavuzun örnekleme aralığıdır. Spacing bitki yoğunluğunu belirler.
Kılavuz 2–256 nokta, en çok 100 m, ardışık mesafe 1 mm üzerinde olmalıdır.
Çit için tahmini 40 bin yaprağın üstünde aralığı artır veya hattı böl.

IPC `vegetation.path` ve Python `rt.vegetation.path` aynı istek nesnesini alır.
Örnek bir Python çağrısı aşağıdaki gibi kullanılabilir.

```python
guide = rt.vegetation.path(dict(species="Boxwood Hedge",
                                points=[[2, 0, 1], [5, 0, 1], [5, 0, 3]], step=0.25))
params = dict(path=guide["path"], height=1.2, width=0.6)
preview = rt.vegetation.build(guide["species"], parameters=params, save=False, preview={})
```

IPC `vegetation.scene_apply` için türü ve konumu yanıttan alıp `parameters.path`
alanına yerel diziyi ver. Her kayıt XYZ ve dış normalden oluşur. Doğrudan verilen
XYZ üçlüleri sarmaşık için +Z, çit için +Y kullanır. Spline için points yerine
spline adı, duvar için projection=mesh, normal ve gerekirse target gönder.
İşlem sahneyi değiştirmez. Geçersiz parametre veya kaçırılan yüzey hata döndürür.
Yalnızca kılavuz örnekleri yüzeye oturur. Yan dallarda çarpışma çözümü yoktur.
