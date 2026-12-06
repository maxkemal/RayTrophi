# Oyunlarda birleşik domain etkileşimleri

## Önce temel kabul

Signal Relay, oyun üretim ve yayın hattının küçük ve sabit regresyon oyunu olarak
kalır. İlk kabul, güncel Studio'dan örneği üretmek ve yeni Windows Player'ı
ZIP'ten iki kez çalıştırmaktır. İlk çalıştırmada ikinci sahnede checkpoint
alınır. Farklı dizindeki ikinci çalıştırmada Continue aynı sahne ve kayıtlı
sinyal durumunu geri yükler. Android paketi aynı sahne kataloğuyla fiziksel
ARM64 cihazda açılır ve aynı akışı tamamlar.

Windows kabulünün [test adımları](RELEASE_TEMPLATE_ACCEPTANCE.md) hazırdır.
Kurulu Studio'da kaynak çalışma alanına bağlı dışa aktarma, dosyaları gerçek bir
temiz makineye taşıma ve Android cihaz testi ayrı kabul kapılarıdır.

## İlk domain deneyi

Signal Relay'den ayrı, tek odalı bir **Kıvılcım Odası** sahnesi kullan.
Oyuncu bir oyun içi kibriti alır ve bir yanıcı sahne varlığına uygular.
Etkileşim bir kez, sınırlı bir sanal ısı etkisi başlatır. Solver malzemenin
etkinleşip etkinleşmediğini kendi ısı ve yakıt alanlarından belirler.
Oyunda yetersiz ısınma, tutuşma ve sönme farklı sonuçlardır. Gerçek dünya
kalibrasyonu bu örneğin hedefi değildir.

İlk sahnede oyuncu sıcak bölgeye girmeden alevi ve dumanı gözleyebilmeli.
Komşu güvenli bölge, etkiyi duraklatıp aynı fiziksel durumdan sürdürmeyi
göstermeli. Ayrı bir söndürme etkileşimi solver üzerinden sıcaklığı
düşürmeli. Odadan dönüş, söndürülmüş ateşi kendiliğinden tutuşturmamalı.

## İki ayrı durum

| Boyut | Durumlar ve sorumluluk |
| --- | --- |
| Fiziksel süreç | Isınma → yanma → soğuma → sönmüş. Geçişler solver verisinden gelir. Başarılı bir ısı isteği tutuşma anlamına gelmez. |
| Çalıştırma politikası | Etkin → uyku. Bu, solver'ın ne zaman adım alacağını belirler. Uyku yanmayı durdurup aynı sahnedeki alan durumunu korur. |

Üç oyuncu eylemi ayrı tutulur.

- **Alandan uzaklaşma.** Kibrit kullanımı sona erer ve oyuncuya dönük yakın ses
  veya ekrandaki uyarı susar. Oyuncu komşu alana geçtiğinde ve süreçten
  etkilenen etkin bir aktör yoksa domain kısa bir gecikmeyle uykuya geçer.
  Giriş ve çıkış eşikleri farklı olmalı. Sınırda ileri geri adımlamak
  solver'ı sürekli açıp kapatmamalı.
- **Geri dönme.** Domain aynı sahnede korunan durumdan, oyun saatine göre
  kaldığı yerden sürer. Kibrit etkisi bir daha uygulanmaz. Uykuda geçirilen
  süreyi GPU'da sonradan tek büyük adımda yakalamaya çalışma.
- **Söndürme veya yeniden başlatma.** Söndürme, sanal soğutma veya yanma
  baskılama etkisini solver'a iletir. Sönme ancak solver ölçümüyle onaylanır.
  Yeniden başlatma sahnenin tanımlı başlangıç halini yükleyen bilinçli bir oyun
  eylemidir. İki işlem de bölgeye yeniden girmeye bağlanmaz.

İlk sürümde **uyku aynı sahne içinde** desteklenir. Oyuncu başka bir RTP
sahnesine geçerken ilerleme kaydı yalnızca oyuna ait sonucu taşır.
Örneğin görevin tamamlandığı veya çıkışın açıldığı saklanabilir. Sıcaklık,
duman ve yakıt gridlerini checkpoint ile bire bir geri yüklemek ayrı bir
iştir. Sahne dışında gelişmesi gereken yangınlar için daha sonra aynı
kurallara bağlı, düşük maliyetli bir zaman modeli tanımlanabilir.

## Mevcut motorla bağ

- Kural eylemi `msf.ignite` hazır. Kısa ısı etkisi için mevcut yolu dene.
  Aynı işi yapan ikinci bir yanma çözücüsü kurma.
  [Eylem kaydı](../../RayTrophiStudio/source/src/Game/GameCoreActionsWorld.cpp#L529)
- `zone.enter` ve `zone.exit` hazır. Oyuncunun etkin alanı belirlenebilir.
  Domain uyku kararı için yalnızca oyuncu konumunu kullanma. Etkin
  etkileşimler, yakın etkilenen nesneler ve bekleyen solver işi de
  dikkate alınmalı.
  [Bölge olayları](../../RayTrophiStudio/source/src/Game/GameRuntime.cpp#L142)
- Mevcut `hazard.fire`, oyuncunun gaz hacmi kutusuna girişini görüyor.
  Boş, soğuk veya uyuyan hacmi hasar göstergesi olarak kullanmadan önce
  örneklenen etkin yanma veya ısı alanına dayanan bir risk sonucu gerekir.
  [Bugünkü olay örneklemesi](../../RayTrophiStudio/source/src/Game/GameSimBridge.cpp#L72)
- Yaşam döngüsü, motorun tek adımlama ve veri sahipliği yolunda kalmalı.
  Oyun Inspector'ı etki kaynağı, etkin bölge ve uyku politikası seçer.
  Oyun kuralları komut verir, solver sonucu yayımlar. UI, Python ve IPC
  aynı işlemleri kullanır.
  [Birleşik madde domain kararı](BIRLESIK_MADDE_DOMAIN_TASARIMI.md)

## Uygulama ve kabul sırası

1. **Isı etkisinden sonuca.** Tek oyuncu etkileşimi tek istek üretir.
   Yetersiz sanal ısı alev oluşturmaz. Tutuşma görüldüğünde solver
   kaynaklı olay bir kez yayımlanır. Soğuk gaz kutusunda hasar olayı yoktur.
2. **Etkin alan ve uyku.** Oyuncu çıkar, bölge sınırında gidip gelir ve
   geri döner. Etkin domain sayısı, solver adım sayısı ve fiziksel sonuç
   IPC izinde görülebilir. Uyuyan domain adım almaz. Geri dönüşte yeni
   ısı etkisi, ses veya tutuşma olayı iki kez üretilmez.
3. **Sönme ve sıfırlama.** Söndürülen ateş geri dönüşte kapalı kalır.
   Sıfırlama temiz başlangıç üretir. Tekrarlanan IPC isteği veya Playtest
   Stop, etkin kaynak ve olay bırakmaz.
4. **Windows ve Android bütçesi.** Aynı sahne için frame zamanı ve
   uyanma süresi kaydedilir. İlk deneyde bir etkin domain kullanılır.
   Birden çok odanın aynı anda çalışması, ölçülen cihaz bütçesine göre
   sonraki kabul olarak ele alınır.
