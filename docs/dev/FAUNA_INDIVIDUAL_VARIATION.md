# Canlılarda Birey Farkı — Tasarım Notu (M9)

> **Durum:** Tasarım notu (2026-12-23) · Kod yok, yalnız veri ve tablo yerleşimi.

## Amaç

Aynı türden yan yana duran geyik, kurt veya tilkilerin klon gibi görünmesini önlemek. Bütün farklar bireyin sabit tohumundan (`EntityKey`) deterministik üretilir; kaydet/yükle, ağ ve yeniden kurulum sonrası aynı birey aynı görünür.

## Tohumdan Türetilen Özellikler

Her birey için `EntityKey` tabanlı üç bağımsız alt-akış çekilir (mevcut `random01` yardımcıları, derleyici bağımsız):

- **Boy çarpanı (`scale`):** Tür dosyasında belirlenen simetrik aralık (`1.0 ± scale_jitter`). Örnek: geyikte `%±7`, tilkide `%±6`. Çarpışma kapsülü ve adım hızı (`stride_m`) bu çarpanla orantılı ölçeklenir; ayak zemine yapışık kalır.
- **Renk tonu (`tint`):** Sıcaklık/koyuluk ve doygunlukta küçük kayma (`±tint_range`). G3b'deki doğrusal/sRGB albedo dokusu örneklenirken piksel başına uygulanır; göz, boynuz ve ağız gibi dokusuz veya maskeli bölgeler çarpanı hafifletilmiş alır (veya malzeme kimliğiyle hariç tutulur).
- **Cinsiyet (`sex`):** Sürü veya birey tohumu `female_ratio` eşiğine göre erkek/dişi seçer. Cinsiyet, ayrı tür dosyası yerine aynı türün isteğe bağlı ikinci modelini (`model_female` / varyant) kullanır; ikinci model yoksa tüm bireyler ana modeli kullanır, boy/renk farkı yine sürer.

## Tür Dosyasındaki Alanlar

`assets/fauna/animals/*.json` içinde isteğe bağlı `variation` bloğu (yoksa tüm farklar kapalı, bugünkü görüntü bit-aynı):

| Alan | Tür | Varsayılan | Anlam |
|---|---|---|---|
| `scale_jitter` | sayı (`0..0.25`) | `0.0` | Boy çarpanı sapması (`1 ± değer`) |
| `tint_value_jitter` | sayı (`0..0.20`) | `0.0` | Parlaklık / koyuluk sapması |
| `tint_hue_shift` | sayı (`0..0.08`) | `0.0` | Hafif renk sıcaklığı kayması (kızıl ↔ boz) |
| `female_ratio` | sayı (`0..1`) | `0.5` | Dişi oranı (erkek oranı `1 - female_ratio`) |
| `female_model` | metin (yol) | boş | İsteğe bağlı dişi GLB (ör. `red_deer_female.glb`) |
| `female_scale` | sayı (`0.5..1.2`) | `1.0` | Dişi modelinin ek göreli ölçeği (model zaten ölçekliyse `1.0`) |

**Sürüde cinsiyet oranı:** `herd_min..herd_max` büyüklüğündeki geyik sürülerinde tipik olarak 1 erkek + kalan dişi/yavru (ör. `female_ratio = 0.75`); kurt ve tilkide `0.5`. Sürü liderinin sabit tohumu en az bir yetişkin erkek üretmeye yönlendirilse bile bireysel tohumlar deterministiktir; hiçbir karede cinsiyet veya boy yeniden çekilmez.

## Tek Doku Takımıyla Uygulama

Birey başına ek doku, atlas kopyası veya bellek **gerekmez**:

1. **Tek albedo/normal/roughness takımı** tür başına VRAM'de bir kez tutulur (G3b).
2. Cinsiyet varyantları (`red_deer.glb` ↔ `red_deer_female.glb`) aynı UV yerleşimini paylaştığından tek doku takımını ortak okuyabilir (doku yolu farklıysa G3b tekilleştirmesi ayrı kayıt açar).
3. `tint` (3 kanal RGB çarpanı) ve `scale` (tek skaler) canlı örnek satırında taşınır; fragment/closesthit shader albedo okuduktan sonra `albedo *= tint` uygular. Uzak kademede (köşe rengi) aynı çarpan kullanılır.
4. `tint` değeri `0.85..1.15` bandında tutulur; gece/ay ışığında yapay parlama yaratmaması için ışık öncesi lineer albedo uzayında çarpılır, asla tonlama sonrasında eklenmez.

## Codex'in G3b Tablosunda Gereken Yer

`Fauna/Render/CreatureInstances` ve G3b'nin örnek başına GPU kaydında **yalnız 16 baytlık ek yük** yeterlidir:

- `tint` (RGB, 3× `float16` veya 3× `unorm8` + `w`: cinsiyet/varyant bayrağı veya kürk uzunluğu çarpanı — toplam **4 bayt** paketli)
- `scale` zaten model dönüşüm matrisinde (`mat4` / konum+ölçek) taşınıyorsa ek alan gerekmez; ayrık tutuluyorsa mevcut `InstanceData` hizalamasındaki boş 4 bayt kullanılır.
- `model_variant` (0 = ana/erkek, 1 = dişi): tek bit; `CreatureModelGpu` tablosunda tür başına en çok iki `ModelEntry` yuvasına indeksler. Ek descriptor bağlaması gerekmez; `fauna.status.models` her varyantın doku belleğini tekilleştirerek raporlar.

## Doğrulama Ölçütleri (Uygulama Sırasında)

- Aynı tohum iki çalıştırmada birebir aynı boy, renk ve cinsiyet listesini verir.
- `variation` bloğu yokken görsel ve bellek maliyeti bugünküyle aynıdır.
- Geyik sürüsünde (100 birey) gözlenen dişi oranı hedefe `±%10` yakındır; boy ve renk dağılımında aykırı değer (dev/cüce veya floresan ton) yoktur.
