# Palmiye sistemi · iki pilot · 22 Aralık 2026

## Tekrarlanabilir başlangıç

Depo kökünden `node scripts/vegetation/check_palm_profiles.mjs` çalıştır.
`upstream.mjs` içindeki yerel v2.20.0 ve three 0.187.0 kullanılır. Betik
3f0e5cf commit kimliğini ve src temizliğini denetler. Katalogda `type === 'Palm'`
40 kayıt verir. Bunların 32'si frond, 8'i pleated. Bu bir katalog sınıfı.
Adında Palm geçen kayıtlar veya botanik ailelerle aynı küme değil.

`grow({species, seed})` varsayılan geometri, seed 1 / 7 / 42. Her satırda
üçgen sayıları üç tohumda da aynı. Son sütun foliage konumlarının Y aralığı.

| Pilot | Odun üçgeni | Yaprak üçgeni | Y aralığı, tohum sırasıyla |
|---|---:|---:|---|
| Canary Island Date Palm | 48 512 | 37 152 | 2,248–11,042 / 2,397–11,133 / 1,743–11,199 |
| California Fan Palm | 16 436 | 25 440 | 6,363–14,136 / 6,488–14,186 / 6,182–14,121 |

Altı örnek iki kez üretildi. Sonlu konumlar, indeks aralığı, üçgenler,
leaves sayacı ve tekrarlanan sınır kutuları denetlendi. leaves değeri 9288
ve 53. Bu değerleri taçtaki bütün yaprak adedi olarak kullanma.
Ölçüm TreeGen tarafına ait. Yerel üretici ve görsel eşleşme henüz yok.

## Uygulama sırası

1. Ortak gövde merkez çizgisi, kesit yarıçapı, boyuna UV ve tepe bağlantısını
   çıkar. İki pilot ringed kullanıyor. Gövde eğimini, halka aralığını ve
   taban siluetini ayrı ölç. Yükseklik oranını doğrudan taç çapına uygulama.
2. Canary için src/plants/fronds.js içindeki feather profilini ve src/grow.js
   içindeki date yolunu izle. Ana eksenin yayı ile sağ ve sol yaprakçıkların
   yönünü ayır. California için washingtonia, curvedFans ve fanBlade yolunda
   kat izleri, radyal dilimler, uç sarkması ve kurumuş eteği koru.
3. Güncel 219c834 gövde altında ince kökler kullanıyor. Sabit sürüm ve yeni
   sürüm sonuçlarını ayrı tut. Önce sabit sürüme göre eşleştir. Güncel tabanı
   ayrıca değerlendir. Mevcut yüzey kökü rüzgâr kuralını ince köklerde sına.
4. C++ üretimini aynı reçeteden UI, IPC ve Python'a bağla. Yaş ve budama
   desteği doğrulanmadan genel ağaç davranışı vaat etme. Üç tohumda yakın,
   LOD, gölge ve uzak kartı aynı kamera ile karşılaştır. Ters ışıkta
   yaprakçık aralarını, fan kıvrımlarını ve kart kenarlarını denetle.
   Rüzgâr kapalı ve yüksekken taban sabit, saplar bağlı kalmalı.
5. İki pilot kabul edilirse Date Palm ve Coconut Palm ile teleksi profili,
   Windmill Palm ile lifli kabuk ve yelpaze profilini sınayarak genişlet.
   40 kaydı topluca kataloğa ekleme.
