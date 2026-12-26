# Yaşayan Dünya: böcekler (`fauna.*`)

> **Durum:** TASLAK — 2026-12-22, Claude. Antigravity için görev tarifi, ana planın A3 aşaması ([LIVING_WORLD_PLAN.md](LIVING_WORLD_PLAN.md)). Paketler, dosya sahipliği ve kurallar: [LIVING_WORLD_WORK_PACKAGES.md](LIVING_WORLD_WORK_PACKAGES.md).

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

## 5. Davranış

**Adım sabittir:** davranış dünya saatinde 10 Hz ilerler, çizim iki adım arasını yumuşatır. Böylece 30 ve 120 kare/sn aynı sonucu verir.

### 5.1 Öncelik

Her adımda yukarıdan aşağı bakılır, tutan ilk satır uygulanır:

| Sıra | Koşul | Davranış | Biter |
|---|---|---|---|
| 1 | Tehdit, kaçış uzaklığı içinde | **Kaç:** tehditten uzağa, hızlı ve düzensiz | Uzaklık 1,5 katına çıkıp 2–5 sn geçince |
| 2 | Yağış ya da rüzgâr türün sınırını aştı | **Saklan:** en yakın bitkiye ya da yere in, görünmez ol | Koşul 10–30 sn boyunca uygunsa |
| 3 | Türün saati bitti | **Çekil:** saklan ve hücre nüfusundan çık | Saat gelince |
| 4 | Konmuş, süresi dolmadı | **Kon:** kanat yavaş, yer sabit | Süre bitince ya da çekim noktası kapanınca |
| 5 | Karar zamanı geldi | **Hedef seç** (§5.2) | Hedefe varınca |
| 6 | Diğer | **Gez ya da sürü ol** | Sonraki karar |

Sıra 1 her adımda denetlenir. Diğerleri bireyin kendi karar zamanında çalışır; karar zamanları tohumla dağıtılır, aynı karede yığılmaz.

### 5.2 Hedef seçme

- Yalnız bireyin hücresi ve komşu sekiz hücredeki çekim noktaları tartılır.
- Puan = türün ilgisi × gücü × uzaklık eğrisi × boş yer oranı − son konduğu yere ceza + küçük tohumlu sapma.
- Dolu nokta seçilmez. Yer, uçuş başlarken **ayrılır**; iki böcek aynı çiçeğe yönelmez.
- Puan eşiğin altındaysa konmaz, gezer. Çevrede çekim noktası yoksa tür, dosyasındaki `attraction.absent_factor` kadar seyrelir (kelebek 0,3, yusufçuk 0); kalanlar konmaz, gezer.

### 5.3 Uçuş

- Yol: başlangıç, bitiş ve tohumlu iki ara noktadan geçen eğri. Kalkış ve iniş yumuşaktır, iniş son 0,3–0,5 m'de dikleşir.
- Üstüne türün titremesi biner: kelebekte iri ve yavaş, sinekte küçük ve hızlı, yusufçukta düz uçuş ve asılı kalma.
- Rüzgâr yolu kaydırır; sınırın yarısından sonra uçuş alçalır.
- Zeminin en az 0,1 m üstünde kalınır. Engelden kaçış yoktur: ağaç gövdesinden geçebilir, bilinen sınır.
- Ayrışma yalnız aynı hücredekilerle yapılır.

### 5.4 Türler

Sayılar başlangıç ayarıdır, tür dosyasında durur.

| | Kelebek | Ateş böceği | Yusufçuk | Sinek sürüsü |
|---|---|---|---|---|
| Saat | Gündüz | Alacakaranlık ve gece | Gündüz | Gündüz, akşamüstü yoğun |
| Hız m/s | 0,8–1,5 | 0,3–0,6 | 3–6, asılı kalır | 0,5–1 |
| Yükseklik m | 0,3–1,5 | 0,3–1,2 | 0,5–2, su üstü | 1–2 |
| Çekim | Çiçek | Çalı, kıyı | Kıyı | Işık, leş |
| Konma sn | 4–20 | 5–30 | 3–15 | Konmaz |
| Kaçış m | 1,2 | 0,8 | 2,5 | 0,5, sürü yarılır |
| En yüksek rüzgâr m/s | 5 | 4 | 8 | 3 |
| Yağışta | Saklanır | Saklanır | Saklanır | Dağılır |
| Özel | Kanat konunca yavaşça açılıp kapanır | Tohumlu evreyle yanıp söner | Ani yön değişimi | Ortak merkez çevresinde döner |

Kod bu dört ada bakmaz; yalnız dosyadaki alanlara bakar.

### 5.5 Zaman ve üç kullanım

- **Oyun:** dünya saati gerçek zamanla akar, tehdit oyuncudur.
- **Simülasyon:** saat hızlanınca adım sayısı artar. Kare başına en çok 20 adım atılır; fazlası varsa birey yolu simüle edilmez, nüfus yeni saate göre kurulur.
- **Sinematik:** çekim başından sabit adımla ilerler. Geri sarınca en yakın durum kopyasından (10 sn'de bir) yeniden oynatılır. Kamera kendiliğinden tehdit sayılmaz.
- Saat atlarsa (`jumped`) bütün yollar bırakılır, nüfus tohumdan kurulur: bireyler tam boy belirir, olay listesi boştur, bekleyen `disturb` silinir.

## 6. Nüfus

- Dünya 8 m hücrelere bölünür. Adaylar `tohum + tür + hücre` ile üretilir; uygunluk o adayların ne kadarının etkin olduğunu belirler.
- Uygunluk = saat × sıcaklık × yağış × rüzgâr × çevrede çekim noktası. Her çarpan ayrı saklanır: "neden yok?" yanıtı en küçük çarpanı söyler.
- Girdi bilinmiyorsa çarpan 1 sayılır ve yanıtta "bilinmiyor" yazar. Çekim noktasında bu ayrım tür başınadır: kimsenin yayımlamadığı ışık bilinmiyordur, yayımlanıp da yakında olmayan çiçek yoktur.
- Halka izleyicinin yerine göredir, bakış yönüne göre değil: kamera dönünce kimse yok olmaz. Halka sınırında 2 m pay vardır.
- Halkaya giren birey boyu sıfırdan büyüyerek, çıkan küçülerek 0,5 sn'de belirir ve kaybolur.
- Bütçe dolunca izleyiciye uzak bireyler eksilir; seçim tohumludur, her karede değişmez.
- Oyunu etkileyen durum (yakalanan böcek) değişiklik defterine gider. Çekirdek defteri `InsectInput::ledger` üzerinden okur, kendi kaydını açmaz.

## 7. Bütçe

Ana planın §5'i geçerlidir: böceklerin toplamı PC'de 0,2 ms, mobilde 0,3 ms (hedef, ölçülmedi). Sayılar ayardır, kodda sabit tavan değildir.
Adım sırasında bellek ayrılmaz; diziler baştan açılır.

## 8. Kim neyi yazar

| Parça | Kim | Paket |
|---|---|---|
| Tür dosyası ve okuyucu | Antigravity | B1 |
| Halka, nüfus, elenme nedeni | Antigravity | B2 |
| Davranış ve uçuş | Antigravity | B3 |
| İz görüntüleyici | Antigravity | B4 |
| Çizim ve shader | Claude | R1 |
| `fauna.species`, `get`, `set`, `status`, `sample`, `disturb`; Studio ve Player bağlantısı | Claude | R2 |
| Çiçek ve kıyı çekim noktaları | Codex | P3 |
| Panel | Codex | P4 |

Çekirdek (`src/Fauna/Insects/`) yalnız `LiveWorld/` ve `Fauna/` başlıklarını, `Vec3.h` ve `json.hpp`'yi içerir.

## 9. Uygulamasız kabul

1. Aynı tohum ve saatte iki koşu bayt bayt aynıdır; 30, 60 ve 120 kare/sn çağrısında da.
2. Halka boşalınca birey ve karar sayısı sıfırdır. Geri dönünce aynı saatte aynı adaylar etkindir.
3. Gece ateş böceği var, kelebek yok; gündüz tersi.
4. Yağış başlayınca uçan sayısı 30 sn içinde sıfıra iner, dinince döner.
5. Tehdit yaklaşınca konan böcek kalkar. Hiçbir çekim noktası kapasitesini aşmaz.
6. 10 dakikalık koşuda konum bir adımda tür hızının izin verdiğinden fazla değişmez, NaN yoktur, kimse zeminin altına inmez.
7. Her elenen tür için neden döner; boş çevrede "bilinmiyor" yazar.
8. 200 bireyde adım süresi raporlanır. Durum kopyasından devam eden koşu, kesintisiz koşuyla aynıdır.

**Canlı kabul (kapı 2):** böcek açık ve kapalıyken CPU ve GPU farkı; kapalıyken maliyet yok; eski `.rtp` aynı açılır; mobil ölçüm RELEASE APK ile.

★ Sinsi olanlar:
- **Hiç böcek çıkmaması.** Hata vermez, "hava uygun değil" gibi görünür. `fauna.sample` nedeni söyler.
- **Herkesin aynı anda karar vermesi.** Ortalama süre iyi, saniyede birkaç kez takılma. Ortalama değil en uzun adım raporlanır.
- **Arka planda donma.** Pencere arkadayken bazı güncellemeler durabilir; canlı test `viewport.capture` ile kare ilerletip durumu iki kez okur.
- **Rüzgârda sallanan çiçek.** Konan böcek havada asılı kalabilir. İlk sürümde sallanmayan nokta kullanılır, eşleme ayrı iştir.
