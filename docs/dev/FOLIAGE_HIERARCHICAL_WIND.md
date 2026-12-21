# Hiyerarşik bitki rüzgârı (çalı/ağaç): pivot bake + bitki yay durumu

> **Durum:** REFERANS — 2026-12-15 uygulandı: F0+F1+F2 Studio + Player PASS. Kalibrasyon ve faz sarma düzeltmesi kullanıcı tarafından görsel olarak onaylandı.

## Güncel raster yolu ve uzak kartlar

Vulkan raster çiziminde eski CPU sinüs hesabı devre dışıdır.
FoliageWindSystem::update bu hesap başlamadan döner. GPU rüzgârını kapatmak
CPU yolunu açmaz. Ayrı CUDA çizicisinin uyumsuz profilleri için CPU yedeği
korunur. PC'de varsayılan hiyerarşik eşik 0 m, Android ve düşük güç
uyumluluk modunda 1,2 m'dir. Kullanıcı eşiği değiştirebilir. Hiyerarşi
dışında kalan kısa çim mesh'leri GPU'daki analitik yolu kullanabilir.

Yönlü uzak kartlarda yalnız GPU yay kaydı kullanılır. raster_cull.comp
seviye 3 için aynı bitki kimliğini taşır. Kayıtta yalnız gövde başlığı
bulunur. plant_card.glsl taç hareketini evalWindRecord ile alır ve tabanda
sıfıra indirir. Kayıt yoksa kart sabit kalır. İki üçgenli kartta ayrı
dal ve yaprak hareketi yoktur. Kısa bitkilerin mesafe sönümü korunur.
Bu kart değişikliğinin canlı kabulü henüz yapılmadı.

## Neden

RoadValley'deki instanced bitki rüzgârı çimde yeterliydi, çalı ve ağaçta değildi:

- Tüm vertex'ler yükseklikle ölçeklenen tek bir **kesme (shear)** ile kayıyordu. Dal ve yaprak ayrımı yoktu.
- Ağaç, gövde ve taç tek parça hareket ediyordu. Güçlü rüzgârda dalın gövdeyi çekmesi ve rüzgâr dinince salınım
  gibi **ataletli** davranışlar yoktu. Sistem durumsuzdu (stateless), her kare yalnızca `sin(t)` okuyordu.
- Yön 4 bit'e nicemleniyordu. Grubun kendi `direction` ayarı GPU yolunda yok sayılıyordu.
- Rüzgâr düzenlemesi `rasterCullBindingsSignature`'a girdiği için her değişiklik bağlamayı yeniden kurup drenaj ödüyordu.

Kemik/skin yolu reddedildi: binlerce instance için kemik paleti ve skin compute çok pahalı.

## Model (üç katman)

1. **F0 — Rüzgâr alanı (GPU):** `rtGustNoise`, rüzgâr yönünde akan 2B değer gürültüsü (CPU `gustNoise` ile aynı hash).
   Grup başına tablo (`WindGroupGPU`, 3×vec4: yön, güç, hız, türbülans, dalga boyu, dört tepki çarpanı)
   **her kare** yüklenir. Bu yüzden rüzgâr düzenlemesi artık bağlamayı yeniden kurmuyor. Çim analitik yolda kaldı, ama
   grubun yönünü (6 bit açı) ve hamle (gust) modülasyonunu alıyor.
2. **F1 — Bitki yayı (GPU durumu)** Dünya yüksekliği etkin hiyerarşi eşiğine ulaşan her uygun scatter örneği bir bitkidir. Her bitki için
   `raster_cull.comp` pass 2 bir 2B sönümlü yayı entegre eder (θ, θ'):
   - θ'' = ω0²(θeq − θ) − 2ζω0θ'
   - θeq = yön · L · uyum · trunk_bend
   - L = min((güç°/25)·u², 2), u = 1 + 0,6·hamle. ★ `strength` **derece** cinsinden (CPU yolu rotasyona ekliyor, CUDA 25'e bölüyor); ham verilirse yük hep tavanda kalır.
   - ζ = 0,10 + 0,15·min(L, 1), alt adım ω0·dt/0,25 (1..8), |θ| ≤ 0,6 rad
   - Doğal frekans yükseklikle düşer: 1,6/H^0,6 Hz, aralık 0,25..1,8.
   - Uyum (compliance): 0,22·clamp(4/H, 0,6..1,6)·taç faktörü. Taç faktörü = yapraklı alanın yüksekliğe göre ağırlığı.

   Pass 2 bütün bitkiler için pass 0'dan önce bir kez koşar. Kabuk ve yaprak mesh'i aynı bitki durumunu okur, kopamazlar.
   Durum 6 vec4'tür ve önceki kare değerleri de saklanır (hareket vektörü için). Tablo yeniden kurulunca yaylar
   denge konumunda başlar (sıçrama yok).
3. **F2 — Pivot bake + hiyerarşik vertex dönüşü:** `Viewport/FoliageWindBake.{h,cpp}`. Bake her scatter kaynağı için
   bir kez yapılır (kabuk + yaprak mesh'leri birlikte) ve yükleme anahtarıyla önbelleğe alınır.
   - Gövde: alt bant tabanı ve medyan yarıçap.
   - Adalar: konum kaynaklı + üçgen union-find. Küçük ada yaprak sayılır.
   - Dallar: çekirdek dışındaki odun vertex'lerinin bağlı bileşenleri; pivot = gövdeye en yakın nokta.
   - Yapraklar: yaprak en yakın dala bağlanır. Dal yoksa 8 azimut × 3 bant sentetik dal kurulur.
   - Vertex kelimesi: seviye, dal, t, yaprak ağırlığı, faz.

   LOD1/LOD2 mesh'leri en yakın vertex aktarımıyla kayıt alır. Proxy kart ve eski üçgen kaynakları yalnızca
   başlık alır (yalnız gövde hareketi). Vertex shader (`foliage_wind.glsl` `applyFoliageHier`) sırayla uygular:
   - yaprak çırpınması
   - dal pivot dönüşü: rüzgâr bileşeni + gövde açısal hızının ters izi (atalet) + düşey sallanma
   - gövde dönüşü: konsol eğrisi profiliyle, kökte sıfır

   Dönüş normal'e de uygulanır. Konum yolu ana geçiş, derinlik ön geçişi ve gölgede birebir aynıdır
   (`invariant gl_Position`).

## Veri yolu

| Ne | Nerede |
|---|---|
| Statik tablo (`hwStatic`) | başlık 8 kelime, bitki tanımı ×8, src→(bitki, cull mesh) ×2, mesh→4 kayıt ofseti, kayıtlar |
| Bitki durumu (`hwState`) | bitki × 6 vec4, `RasterGpuCull` sahibi, ensure büyümesinden bağımsız |
| Grup tablosu | slot başına CPU_TO_GPU, `flushSlot`'ta kopyalanır |
| Vertex aşaması bağlamaları | material preview seti binding 30 (durum), 31 (statik). Hazır değilse sıfır başlıklı dummy |
| Instance taşıyıcısı | `c3.w`/`p3.w` = `packHierWind(src·4 + seviye)` (işaret 1, üs 0x81..0xFE; çimin `packFoliageWind`'inden ayrılır) |

`rebuildRasterCullBindings` → `buildFoliageWindTables` (windGroup ataması + tablo) → drenaj → `uploadFoliageWindTables`
→ `ensureFoliageWindDescriptors(true)`. Cull modülü yıkılırken durum/statik tamponları `waitIdle` ile bırakılır ve
set dummy'ye geri döner.

## Ayarlar (panel + RTP + IPC + Python)

`InstanceGroup::WindSettings`'e dört yeni çarpan eklendi. Hepsi 1 = ayarlı varsayılan:

| Alan | Etkisi | Aralık |
|---|---|---|
| `trunk_bend` | gövde yayının denge eğikliği | 0..5 |
| `branch_bend` | dalın pivot etrafındaki dönüşü | 0..5 |
| `leaf_flutter` | yaprak çırpınması | 0..5 |
| `sway_frequency` | gövdenin doğal frekansı ve dal/yaprak ritmi | 0,1..5 |

Erişim yolları: panelde "Tree / Bush Response (GPU)" bölümü, `scatter.get_wind/set_wind`, `rt.scatter.set_wind(...)`.
Tanılama:
- `scatter.wind_hierarchy`: kaynak başına bake raporu.
- `scatter.wind_probe`: bitki yayının geri okuması (θ, yük, hamle). Bir ya da iki kare eskidir.

Yetki Read; ikisi de Player politikasında açık.

## Bilinen sınırlar

- Yalnız Vulkan raster viewport'u. RT yolu (BLAS) ve CPU/CUDA rüzgârı bu hiyerarşiyi görmez. Bu bir görünüş farkıdır;
  RT'de bitki eskisi gibi sabit kalır.
- İndeksli raster mesh'in CPU indeks listesi yoksa bake o mesh'i boş geçer (yanlış üçgen okumamak için). O mesh
  yalnız gövdeyle hareket eder.
- Dal 4000 ile sınırlı (12 bit). Fazlası en yakın tutulan dala bağlanır.
- Dal bükülmesi tek eklemli: alt dallar kendi dallarının pivotuyla döner, zincir yok.

## Kabul

Canlı test: `python -B scripts/test/rt_foliage_hier_wind_live.py --open <RoadValley.rtp>`. Kontrol edilenler:
- bake modları
- güçle büyüyen gövde eğikliği
- `trunk_bend` 0 ile sıfırlanma
- düzenlemede yayların sıfırlanmaması

Sonuçlar `NEXT_BUILD_CHECKS.md`'de.
