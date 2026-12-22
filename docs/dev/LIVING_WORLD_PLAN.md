# Yaşayan Dünya: uygulama planı ve iş bölümü

> **Durum:** AKTİF — 2026-12-22. Kararlar ve ağır çekirdek Claude'da (kullanıcı kararı). Kod yazılmadı. Sıra ve sorumluluk için **bu dosya** geçerlidir;
> [LIVING_WORLD_ROADMAP.md](LIVING_WORLD_ROADMAP.md) ekosistem tasarımının ayrıntısı olarak kalır.

Hedef: **izleyicinin** yakınında canlı, uzağında ucuz, gidip dönünce tutarlı bir dünya. İzleyici oyuncu, film kamerası ya da simülasyon gözlemcisi olabilir.
Hazır asset kütüphanesi kurulmaz: asseti olan içe aktarır, olmayan ajana ürettirir. Motor davranışı, bütçeyi ve doğrulamayı sağlar.

**Birleşik temel, kullanıcı kararı (2026-12-22):** ekosistem hiçbir oyun türüne bağlı değildir. Aynı dünya üç biçimde kullanılır:

| Kullanım | Zaman | Ne farklı |
|---|---|---|
| Simülasyon | Hızlandırılabilir | Nüfus ve büyüme ölçülür, etkileşen kimse olmayabilir |
| Sinematik | Zaman çizelgesi, sabit tohum | Aynı kare her çekimde aynı; kalite bütçesi yüksek |
| Oyun | Gerçek zaman | Oyuncu dünyayı değiştirir, değişiklik kaydedilir |

`World/` ve `Fauna/` bu yüzden `Game/` include etmez. Oyun katmanı onları kullanır, tersi olmaz.
Yeni ölçüm turu açılmaz: eldeki ölçümler yeterli, her parti yalnız kendi maliyetini kontrol eder.

## 1. Kodda bulunan durum

| Bulgu | Sonuç |
|---|---|
| NPC'lerde üç katman var: 36 m'ye kadar tam, 85 m'ye kadar 10 Hz, ötesi uyku; uyananı geçen süreye göre ileri sarar (`GameNpcLocomotion`) | Hayvan için yeniden yazılmaz, bu desen kullanılır |
| ★ 17 Aralık ölçümünde **13 uyuyan NPC** varken animasyon hâlâ ~2,7 ms (`ROADVALLEY_NPC_PLANI.md`) | "Uzaktaki aktif değil" bugün tam doğru olmayabilir. Hayvan partisinde (A4) çözülür |
| Player çalışırken nesne yaratamaz; önceden konmuş nesneler havuzdan alınır (`GamePools`) | **İlk doldurulacak boşluk.** Çalışırken ekleme ve çıkarma sistemi (A1) |
| Kayıt dosyası yalnız `persistent` değişkenleri taşır (`GameFlow::saveProgress`) | Dünya değişiklikleri için yeni bölüm gerekir |
| `InstanceTransform` yalnız konum, dönüş, ölçek ve kaynak sırası taşır, kimliği yoktur | "Bu ağaç kesildi" bugün saklanamaz |
| Balon kelebeği en çok 16 birey, birey başına 3 sahne nesnesi | Örnek alınmaz |

## 2. Kararlar

**K1. Canlı bir kayıttır, görünüşü değişir.** Aynı hayvan mesafeye göre üç biçimde yaşar, kimliği değişmez:

| Biçim | Ne zaman | Ne çalışır |
|---|---|---|
| **Uyuyan** | Uzak | Hiçbir şey. Yeri ve durumu sorulduğunda saatten ve tohumdan hesaplanır |
| **Hafif** | Orta mesafe | Örnekli çizim, hazır pişmiş animasyon, seyrek karar. Sahne nesnesi yok |
| **Tam** | Yakın ve önemli | İskeletli nesne, yol bulma, çarpışma, isabet |

**K2. Böcek yalnız yakında yaşar.** Uyuyan ya da tam biçimi yoktur. Halkanın dışında kayıt bile tutulmaz, girince tohumdan yeniden doğar.

**K3. Başlangıç mesafeleri** (ayar, ölçümle değişir):

| | PC | Mobil |
|---|---|---|
| Böcek | 25 m, 200 birey | 12 m, 40 birey |
| Hafif hayvan | 120 m, 60 birey | 60 m, 20 birey |
| Tam hayvan | 35 m, 8 birey | 20 m, 3 birey |

Geçişte pay bırakılır, sınırda gidip gelen hayvan biçim değiştirip durmaz. Geçiş görüş dışında ya da kısa solmayla yapılır.

**K4. Tek örnekli çizim yolu.** Böcek ve hafif hayvan aynı çiziciyi kullanır: bir örnek tamponu, kanat ya da pişmiş animasyon vertex shader'da.
Sayı küçük olduğu için konumu CPU hesaplar. Böcek tarifinin ilk halindeki "yolu GPU hesaplasın" fikri **bırakıldı**: 200 bireyde kazancı yok, iki yolun ayrışma riski var.

**K5. Her üretilen şeyin kimliği var:** `(kaynak, hücre, sıra)` ve tohum. Bitki, eşya ve hayvan aynı düzeni kullanır.

**K6. Dünya = tohum + değişiklik defteri.** Kesilen ağaç, toplanan mantar, ölen geyik deftere yazılır. Kayıt dosyasına yalnız defter girer.

**K7. Zaman hesaplanır, biriktirilmez.** Büyüme ve yenilenme `olay zamanı + süre` ile bulunur. Üç gün sonra dönmek, üç gün beklemekle aynı sonucu verir.

**K8. Dünya sorgusu tektir ve kopya tutmaz.** İklimi `sampleWorldClimate`, zemini `querySurface` verir. Toprak neminin sahibi dünya sorgusudur:
son yağış, akış ve arazi ıslaklığından hesaplanır, tahmin olarak işaretlenir. Eksik girdi sıfır sayılmaz.

**K9. Nesne çalışırken doğar ve silinir.** Studio ve Player aynı yolu kullanır. Aynı mesh'in kopyası yalnız örnek ekler, yeni mesh yalnız kendi GPU kopyasını kurar;
sahne baştan kurulmaz. Yıpranma işinde yazılan tek nesne takası (`MeshTopologyEdits`) bunun başlangıcıdır. Silme, GPU o nesneyi bitirince yapılır.
Envanter bu yolun üstünde isteğe bağlı bir mekaniktir: topla, taşı, kuşan, kullan, bırak. Ekosistem ona bağlı değildir.

**K10. Işın izleme:** tam hayvan görünür. Böcek ve hafif hayvan ilk sürümde görünmez, durum yanıtı bunu yazar.

## 3. İş bölümü

| Ajan | Yük | Sahip olduğu alan |
|---|---|---|
| **Claude** | Ağır | Çalışırken nesne ekleme/çıkarma, dünya sorgusu, kimlik, defter ve kayıt, canlı yöneticisi, örnekli çizim ve shader, uyku maliyeti, envanter çekirdeği. Bütün arayüz başlıkları ve birleştirme incelemesi |
| **Codex** | Orta | Bitki tarafı: scatter kimliği, kesilen/toplanan bitkinin gizlenmesi, besin ve çiçek noktaları, biyom yoğunluğu, Dünya paneli |
| **Antigravity** | Hafif | Böcek davranışı (uygulamasız), tür ve eşya veri dosyaları, envanter HUD'u, ses kancaları, test betikleri |

Çalışma kuralı: **önce Claude başlığı yazar, sonra diğerleri başlar.** Başlığı yalnız sahibi değiştirir; değişiklik isteği panoda §4'e yazılır.
Her parti ayrı klasörde biter, ortak dosyaya dokunan panoda §1'e yazar. Her yetenek IPC, Python, yetki ve ajan tarifiyle gelir (CLAUDE.md §1).

## 4. Aşamalar

Her aşama tek başına işe yarar; sonraki, önceki geçmeden başlamaz.

### A0 · Sağlam nokta
- Bütün değişiklikler commit edilip gönderilir. Açık elle kontroller `NEXT_BUILD_CHECKS.md` içinde kalır.

### A1 · Çalışırken nesne ekleme ve çıkarma
- **Claude:** ortak çekirdek ve `world.spawn`, `world.despawn`, `world.spawned`. Kaynak: sahnedeki nesne, paketteki mesh ya da çalışırken üretilen geometri.
  Raster, RayFusion ve Vulkan RT; çarpışma ve fizik gövdesi isteğe bağlı. Studio'da oynatma durunca sahne eski haline döner.
- **Antigravity:** test betikleri: art arda ekle/sil, aynı adı yeniden kullan, sahne değiştir.
- **Geçer:** Player'da 500 kopya eklenip silinir; sahne baştan kurulmaz, bellek başa döner, silinen nesneye çarpılmaz ve gölgesi kalmaz.

### A2 · Birleşik dünya temeli
- **Claude:** `WorldQuery`, `EntityKey`, `ChangeLedger`, kayıt dosyası bölümü ve proje kaydı. **Codex:** scatter kimliği, kesilen bitkinin gizlenmesi ve yenilenmesi.
- **Geçer:** üç kullanımın üçünde aynı dünya: hızlandırılmış simülasyonda bitki yenilenir, sinematikte aynı kare aynı çıkar, oyunda toplanan bitki kaydet/aç sonrası dönmez.

### A3 · Canlı çayır
- **Antigravity:** böcek çekirdeği ([LIVING_WORLD_INSECTS.md](LIVING_WORLD_INSECTS.md)). **Claude:** örnekli çizim ve `fauna.*`. **Codex:** çiçek çekim noktaları.
- **Geçer:** yerleştirme yapmadan çayırda kelebek, gece ateş böceği. Uzaklaşınca sayı ve maliyet sıfıra iner.

### A4 · Hayvanlar
- **Claude:** üç biçim ve geçiş, animasyon pişirme, uyuyan karakterin animasyon maliyetini kaldırma, otçul davranışı. **Codex:** otlak ve su kaynağı. **Antigravity:** tür dosyaları, sesler, sürü testleri.
- **Geçer:** bir küçük ve bir büyük otçul. Yaklaşınca aynı birey üç biçimden geçer, yeri sıçramaz. 100 kayıtlı hayvanda maliyet yalnız yakındakiler kadardır.

### A5 · Ekosistem
- **Codex:** biyom kuralları ve önizleme. **Claude:** nüfusun besine ve suya bağlanması, mevsim. **Antigravity:** örnek bölgeler ve panel testleri.
- **Geçer:** yol haritasındaki vadi örneği; "burada neden yok?" sorusu bitki ve hayvan için cevaplanır.

### İsteğe bağlı: envanter
A1 ve A2'den sonra her an yapılabilir. **Claude:** çekirdek ve `inventory.*`. **Antigravity:** HUD ve örnek eşya dosyaları.

### Sonraya
Gerçek coğrafya ve canlı hava, yırtıcı–av dengesi, üreme, çok oyunculu.

## 5. Bütçe (hedef, ölçülmedi)

| Kare başına | PC | Mobil |
|---|---|---|
| Böcek, CPU + GPU | 0,2 ms | 0,3 ms |
| Hafif hayvan, CPU + GPU | 0,4 ms | 0,6 ms |
| Tam hayvan, toplam | 1,5 ms | 2,0 ms |
| Uyuyan, 1000 kayıt | ölçülemez | ölçülemez |

Bütçe aşılınca sıra: karar sıklığı düşer, hafif bireyler azalır, tam hayvan hafife iner. Önündeki hayvan yok edilmez.

## 6. Sessiz hatalar

- ★ **Silinen nesneden kalan iz.** Görüntüden gider ama gölgesi, çarpışması ya da ışın izleme kopyası kalır. A1 testi üçünü ayrı ayrı sorar.
- ★ **Yeniden kullanılan ad.** Aynı adla doğan yeni nesne eskisinin dokusunu ya da silinme kaydını alır; bu depoda ikisi de yaşandı. Kimlik ad değildir.
- ★ **Uyuyan ama para harcayan hayvan.** Görüntü doğru, kare yavaş. Her testte uyuyan sayısı artırılıp sürenin sabit kaldığı ölçülür.
- ★ **Biçim değişince başka hayvan.** Geyik ağacın arkasına girer, başka geyik çıkar. Test kimliği ve konumu geçişin iki yanında karşılaştırır.
- ★ **Kaymış kimlik.** Yoğunluk değişince scatter sırası kayar ve defter başka ağacı keser. Kimlik sıraya değil hücredeki adaya bağlanmalı; uymayan kayıt yok sayılıp bildirilir.
- ★ **Hiç canlı olmaması.** "Hava uygun değil" gibi görünür. `fauna.sample` elenme nedenini verir.
- **Boş çevre verisi.** Arazisiz sahnede uygunluk sıfır değil "bilinmiyor" döner.
