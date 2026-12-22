# Yaşayan Dünya: böcekler (`fauna.*`)

> **Durum:** TASLAK — 2026-12-22, Claude. Antigravity için görev tarifi, ana planın A3 aşaması ([LIVING_WORLD_PLAN.md](LIVING_WORLD_PLAN.md)). Claude `Fauna/` başlıklarını yazınca başlar.

Amaç: sahneye yerleştirme yapmadan, çevreye göre kendiliğinden ortaya çıkan ve davranan ucuz böcekler.
Kapsam yalnız böcektir ve böcek yalnız izleyicinin (oyuncu ya da kamera) yakınında yaşar. Hayvanlar ana planın A4 aşamasındadır.

## 1. Balon kelebeği örnek değildir

Balon oyununun kelebeği en çok 16 birey için yazılmış, sahne nesnesi kullanıyor ve boyaya bağlı. Kodu taşınmaz, o oyunun kodu da değişmez.

## 2. Temel fikir

- **Yalnız yakın halka:** PC'de 25 m ve 200 birey, mobilde 12 m ve 40 birey. Dışarıda birey, karar ve çizim yoktur.
- Karar saniyede 2–5 kez verilir ve karelere dağıtılır. Aradaki yol kısa bir eğridir, konumu CPU hesaplar.
- Çekirdeğin çıktısı düz bir listedir: konum, yön, boy, kanat evresi, tür, parlama. Çizimi Claude yazar, kanat vertex shader'da çırpar.
- Sahne nesnesi, collider ve gölge yoktur. Işın izlemede görünmezler.
- Uçan böcek komşusunu ızgaradan bulur, herkes herkesle karşılaştırılmaz.

## 3. Çevreyi okuma

Böcek sistemi kendi hava ya da arazi verisini **tutmaz**. Tek küçük arayüzden okur; ortak dünya sorgusu gelince yalnız arayüzün içi değişir.

| Girdi | Bugünkü kaynak |
|---|---|
| Sıcaklık, nem, rüzgâr | `rtapi::sampleWorldClimate` |
| Zemin, ıslaklık, su, kar | `Game::querySurface` |
| Oyuncu ve tehdit | Oyun olayları ve oyuncu konumu |
| Çiçek, ışık, su kıyısı | `Attractor` listesi: konum, tür, yarıçap, kapasite |

İlk partide çekim noktaları elle ya da scatter grubu seçerek verilir. Bitki tarafının bunu kendiliğinden yayımlaması Codex'le ayrıca konuşulur.
Okunamayan girdi sıfır sayılmaz: tür o koşulu değerlendiremediğini bildirir.

## 4. Tür bir veri dosyasıdır

`assets/fauna/insects/<ad>.json`. Yeni tür derleme istemez. Alanlar: boy, kanat hızı, uçuş hızı ve yüksekliği, saat, sıcaklık, yağış ve rüzgâr eğrileri,
çekim türleri, kaçış uzaklığı, sürü boyu, yoğunluk, görünüm (renk, parlama). Davranış şu genel parçaların karışımıdır:
**gez, kon, sürü ol, ışığa dön, kaç, saklan.** Kodda tür adına göre dal açılmaz.

İlk dört tür farklı parçaları sınar: kelebek (kon, kaç), ateş böceği (gece, parlama), yusufçuk (su kıyısı), sinek sürüsü (sürü).

## 5. Nüfus

- Dünya hücrelere bölünür. Hücrenin nüfusu uygunluktan ve sabit tohumdan hesaplanır, kaydedilmez.
- Yalnız halkadaki hücreler birey taşır. Halka izleyicinin yerine göredir, bakış yönüne göre değil: kamera dönünce kimse yok olmaz.
- Böcekler görüş dışında, saklandıkları yerde ya da yavaşça belirir.
- Yağmur başlayınca silinmezler: saklanır, dinince çıkarlar.
- Oyunu etkileyen durum (yakalanan böcek, bozulan yuva) kalıcı değişiklik kaydına gider, bu sistem kendi kaydını açmaz.

## 6. Bütçe

Ana planın §5'i geçerlidir: böceklerin toplamı PC'de 0,2 ms, mobilde 0,3 ms (hedef, ölçülmedi). Sayılar ayardır, kodda sabit tavan değildir.

## 7. Kim neyi yazar

- **Antigravity:** `src/Fauna/` içinde tür okuma, nüfus, karar ve uçuş; `assets/fauna/insects/*.json`; uygulamasız test programı. Vulkan, UI, `Game/`, `Paint/`, `Vegetation/` include edilmez.
- **Claude:** `include/Fauna/` başlıkları, örnekli çizim ve shader, Studio ve Player bağlantısı, IPC ve Python: `fauna.species`, `fauna.get`, `fauna.set`,
  `fauna.status`, `fauna.sample` (hangi tür var, hangisi neden yok), `fauna.disturb` (noktada ürküt).
- **Codex:** çiçek ve su kıyısı çekim noktaları.

## 8. Partiler

1. **B1 (Antigravity):** çekirdek, kelebek ve ateş böceği, test. Bitince panoya sonuç yazar ve durur.
2. **B2 (Claude):** çizim, bağlantı, `fauna.*`.
3. **B3 (Antigravity):** yusufçuk, sinek sürüsü, yağmur ve rüzgâr tepkisi, oyuncudan kaçış, ses kancası.

## 9. Kabul

1. Aynı tohum ve saat iki koşuda aynı dağılımı verir; 30 ve 120 kare/sn'de de.
2. Halka dışına çıkınca birey sayısı, karar sayısı ve çizim sıfıra iner; geri dönünce aynı saatte aynı dağılım gelir.
3. Gece ateş böceği var, kelebek yok. Yağmurda uçan sayısı düşer, dinince döner.
4. Oyuncu yaklaşınca konan kelebek kalkar, uzaklaşınca bir çiçeğe konar.
5. 200 böcek açık ve kapalıyken CPU ve GPU farkı ölçülür, bütçeyle karşılaştırılır. Mobil ölçüm RELEASE APK ile.
6. Kapalıyken maliyet sıfır, eski `.rtp` aynı açılır.

★ Sinsi olanlar:
- **Hiç böcek çıkmaması.** Hata vermez, "bugün hava uygun değil" gibi görünür. `fauna.sample` her türün elenme nedenini söylemeli.
- **Arka planda donma.** Pencere arkadayken bazı güncellemeler durabilir; test `viewport.capture` ile kare ilerletip durumu iki kez okumalı.
- **Rüzgârda sallanan çiçek.** Konan böcek havada asılı kalabilir. B2'de sallanmayan nokta kullan, bitki rüzgârıyla eşleme ayrı iş.
