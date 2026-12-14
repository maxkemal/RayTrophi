# Geçici hacim efektleri • 12 Aralık 2026

## Kullanım ve kabul ölçütleri

Game Design → Effects içinde bir preset seçin veya ad verip **Add preset** ile oluşturun.
**Add VFX action** ile efekt ekleyin. Tür, yarıçap, süre, gecikme, rüzgâr ve seed değerlerini
ayarlayın. Sayısal alanları sürükleyin veya Ctrl+tıklayarak kesin değer girin.
**Place 3 m ahead** ile kameranın önüne yerleştirin. **At event position** seçiliyse
çağıran olayın dünya konumu kullanılır. Bu durumda paneldeki önizleme kamera önündedir.

**Preview** taslağı geçici olarak RayFusion'da gösterir. **Stop preview** yalnız önizlemeleri
sonlandırır. **Discard preset edits** uygulanmamış Effects değişikliklerinin tamamını geri
alır. **Apply** doğrulanmış listeyi oyun tasarımına işler. Kalıcı olması için projeyi kaydedin.
Oyun kuralında `effect.play` ile preset adını çağırın. Aynı preset içine mevcut
`light.pulse`, ses ve parçacık eylemleri eklenebilir.

Kabul için dar ve geniş dock'ta desteklenen arayüz ölçeklerinde etiketler, hassas giriş,
Tab ile erişim, kamera önüne yerleştirme, hatalı JSON uyarısı, önizlemeyi iptal, taslağı
geri al ve kaydet/aç adımları sınanmalı. Playtest düzenleme kilidi korunmalı.
Bu kontroller henüz canlı yapılmadı.

## Tek ortak servis

RTP alanı `game_design.effects`. Aynı eylem oyun kuralında doğrudan da kullanılabilir.
Python örneği şu şekilde çalışır.

```python
action = dict(type="vfx.spawn", kind="smoke", radius=1.2, duration_s=3.5,
              position=[14.5, 1.4, -3.8], offset=[0, 0, 0], wind=[0.12, 0, 0], seed=71)
rt.game.effects("preview", {"action": action})
print(rt.game.effects("status")["vfx"])
rt.game.effects("stop_preview")
```

Harici ajan için `scripts/test/rt_ipc.py` ile ayrı süreçten kullanın.
`configure` tüm listeyi değiştirir. Mevcut listeyi önce okuyun, diğer presetleri koruyun.
Aşağıdaki kayıt adımı yalnız Studio'da Playtest kapalıyken çalışır.

```python
from rt_ipc import RtIpc
ipc = RtIpc()
try:
    effects = ipc.call("game.effects", operation="status")["authored"]
    effects["service.vent"] = {"actions": [
        {"type": "vfx.spawn", "kind": "steam", "position": "$position",
         "duration_s": 2.5, "radius": 0.9, "wind": [0.15, 0, 0], "seed": 42}
    ]}
    ipc.call("game.effects", operation="configure", config={"effects": effects})
    ipc.call("game.effects", operation="play",
             config={"preset": "service.vent", "position": [14.5, 1.2, -3.8]})
finally:
    ipc.close()
```

| Alan | Sınır ve varsayılan |
|---|---|
| kind | fire, smoke, explosion, steam veya dust, zorunlu |
| position | Dünya koordinatı ±1.000.000 m veya varsayılan $position. Olay taşımayan doğrudan API önizlemesinde olay konumu sıfır |
| offset, wind | Üç bileşen, ±1000 m ve ±100 m/s, başlangıçta sıfır |
| radius | 0,05–50 m, varsayılan 1. Yerel küpün yarı kenarı |
| duration_s, delay_s | 0,05–60 s ve 0–30 s, varsayılan 2 ve 0 |
| seed | 0–16777215 tamsayı, varsayılan 1 |
| light_gain | 0–4. Alev 0,65, patlama 1, diğerleri 0 |
| particles | 0–96 tamsayı. Alev 24, patlama 64, toz 28, diğerleri 0 |
| quality | auto (varsayılan), low veya high |
| physics_response | Varsayılan false. Darbe ya da kırılma olayına göre boyut, yön ve sayı |
| min_impact | 0–100000, varsayılan 0. Darbe için N·s, kırılma için m/s |

Geçersiz istekler `vfx_invalid_fields`, `vfx_invalid_kind`, `vfx_invalid_vector`,
`vfx_invalid_options`, `vfx_invalid_range`, `vfx_invalid_preview_event` veya
`vfx_invalid_position` döndürür. Gecikenler dahil en fazla
12 eşzamanlı örnek kabul edilir. Doluysa `vfx_instance_limit` döner. Birden çok eylem
içeren presetin daha önce çalıştırılmış eylemleri hata halinde geri sarılmaz.
`status.vfx.active` içinde negatif yaş bekleyen örnektir. `gpu_bytes` yalnız ayrılmış
efekt görüntüsü belleğini ölçer. Sürücü ve pipeline maliyetini kapsamaz.
`stop` tüm geçici efektleri ve ışık darbelerini keser.

## Fizik ve önizleme

Game Design → Effects içinde **Physics response** seçin. **Minimum impact** değerini
ayarlayın. **Preview fracture** test hızını, kapalıyken test darbesini kullanır.
Test değerleri taslağa yazılmaz. **Reset VFX options** yeni alanları türün
varsayılanına döndürür. **Discard preset edits** ile taslağı geri alabilirsiniz.
Dar ve geniş dock'ta klavye ve fare ile eşik altı uyarısını, eşik üstü önizlemeyi,
ayarların kayıt sonrası geri yüklenmesini ve durum sayaçlarının sıfırlanmasını sınayın.

Oyun için Rules bölümünde hedefe göre filtrelenmiş `physics.impact` veya
`fracture.broken` olayını `effect.play` ile presete bağlayın. Aynı olay için
iki kural varsa üst üste toz oluşabilir. İlk olay yeni temaslarda 0,5 N·s ve
üstünde üretilir. İkinci olay önceden parçalanmış gruplarda `physics.break`
ve başarılı otomatik kırılma darbelerinden gelir. Gerçek parçaları mevcut katı
cisim sistemi yönetir. Görsel kırıntılar derinlikte kesilir, çarpışma üretmez.
Efekt kendi başına bina kırmaz. Eşik altı geçerli istekte örnek oluşturulmaz.
Boyut ve parçacık sayısı darbenin 12 N·s veya hızın 4 m/s referansına oranının
kareköküyle, 0,45–2 kat arasında değişir. Normal rüzgâra eklenir. Olay konumundaki
toz tabanı temas noktasına taşınır.

Python ve IPC aynı önizleme isteğini kabul eder. Bu örnek sahneye olay göndermez.

```python
cfg = {"action": {"type": "vfx.spawn", "kind": "dust", "position": "$position",
                  "physics_response": True, "min_impact": 3, "particles": 32,
                  "quality": "auto", "light_gain": 0},
       "event": {"type": "fracture.broken", "value": 6, "normal": [0, 1, 0],
                 "position": [1, 0, 2]}}
rt.game.effects("preview", cfg)
# Harici süreçte eşdeğer çağrı
# ipc.call("game.effects", operation="preview", config=cfg)
```

Olay türü ve 0–100000 arası değer zorunludur. Konum varsayılanı orijin, normal
varsayılanı +Y, normal bileşenleri −1 ile 1 arasındadır. Olay verilmezse temel
ayarlar kullanılır. Oyun efektleri duraklatmayla donar, önizleme çalışmaya devam eder.

## GPU ömrü ve platformlar

- İlk görünür efektle Vulkan kaynakları oluşturulur. Kapalı veya gecikmede alan için
  dispatch yoktur. Oyun zamanı duraklatmaya uyar, editör önizlemesi monoton saat kullanır.
  Kare atlandığında önceki adımlar tekrar çözülmez. Bu görsel sistem fiziksel gaz, sıcaklık
  aktarımı veya geometriden etkilenerek yayılan akış simülasyonu yapmaz.
- PC RayFusion raster yolu aynı 44³ RGBA8 görüntüyü görüş alanındaki efektler için
  sırayla işler. Compute yazımı ile fragment okuması iki yönde bariyerle sıralanır.
  Yerel kutu içinde low 12, auto 24, high 36 adım kullanır. 96 pikselden küçük
  kutularda high dışındaki adımlar yarıya iner. Auto toplam izdüşüm alanı ekranın
  1,6 katını geçince veya filtreli kare aralığı 23 ms üstüne çıkınca low kullanır.
  Süreye bağlı kısıtlama 19 ms altında kalkar. Kare aralığı GPU süresi değildir.
  HDR'da TAA veya FSR açıkken sekiz fazlı örnek kaydırma kullanılır. TAA
  ve ton eşlemeden önce, diğer raster modlarında renk geçişinden sonra sahne derinliği
  kullanılır. Birbirine geçen hacimler merkez uzaklığına göre sıralanır.
- Android raster yolu ilk görünür karede beş tür için 16'şar karelik 64×64 RGBA8
  dizi üretir. İki komşu kare karıştırılır, seed yatay yansımayı seçer. GPU alanı
  bütün etkin efektlerce paylaşılır. Atlas hacim içindeki kamera için sınırlıdır.
- Işık derinlikten türetilen görünür yüzeylere eklenir. Gölge, sahne ışığı,
  yansıma veya perde arkasındaki engeller için görünürlük testi üretmez.
  PC kare başına 6 ışık ve 320 parçacık, Android 2 ışık ve 96 parçacıkla sınırlıdır.
  Low parçacık sayısını yarıya indirir. Android'de hacim adımı yerine atlas kullanılır.
  `status.vfx` içindeki `draw_lights`, `draw_particles` ve `peak_steps` son kaydedilen
  çizimin ışık, parçacık ve en yüksek hacim adımı sayaçlarıdır. Atlas adımı sıfırdır.
  Bunlar GPU zaman ölçümü veya görünür piksel sayısı değildir.
- Son etkin kareden sonra ilk raster bakımında önce bekleyen viewport işleri tamamlanır.
  Görüntü, bellek, sampler, descriptor pool, pipeline, render pass ve framebuffer serbest
  bırakılır. Yeniden boyutlandırma ve viewport kapatma da aynı temizliği kullanır.
  Yeniden tetikleme yeni GPU kurulumu gerektirir. İlk kare ve son kare beklemesi ölçülmeli.
- Ayrı Direct RT ve çevrimdışı render bu geçişi kullanmaz. Raster kaynak kurulumu
  başarısızsa efekt atlanır ve `vfx_raster_unavailable` raporlanır. Diğer oyun eylemleri
  bağımsız kalır. Derinliksiz SPV varyantları derlenir, otomatik olarak seçilmez.

## Son Sinyal ve doğrulama

12 Aralık 2026, Player 17.55, 1280×720. IPC testi beş tür, eşik, örnek darbe ve
kırılma, low/high sayaçları, tekrar başlatma ve kapanış için geçti. Oyun sırasında
başka bir efekt tetiklenirse boş alan kontrolünü etkiler. Test sırasında oyun içi
tetiklerden kaçının. Alev ve patlama shader ayarından sonraki kısa canlı ölçümde
üç efekt 56,8–57,1 FPS, öncesinde 56,6–56,7 FPS görüldü. İki ışık, 88 → 44
parçacık ve 24 → 12 adım kaydedildi. Alan 432 KiB → 0. Bu örnek GPU süresini
ölçmez. Studio arayüzü, gerçek kırılma ve duraklatma ayrıca sınanmalı.
Ana harita ve Son_Sinyal_VFX.rtp 232 kural içeriyor. Yerel yedek
`.pre_vfx_20261212` klasöründe. `install_station_fx.py` bu yedekten bir
`Son_Sinyal_Stage.rtp` üçlüsü üretir. Canlı sahnenin üzerine yazmaz.

- 32 aydınlatma devresinin mercekleri hedef alınabilir. Bir devrenin tüpleri
  birlikte söner. İşaret şeritleri, ekran pikselleri ve geçici efekt ışıkları ayrı
  lambalar değildir. Kırılma ışık görünürlüğünü de kapatır.
- 01 tahliye vanası ve boru isabeti buhar üretir. 02 raf fanı soğuk hava,
  03 taşıyıcı kesintisi alev ve duman, 04 aktifken ilk yaklaşma toz üretir.
  Transfer ve depodaki açık uçlar arızalı devreyle kıvılcım verir.
- İki devriyenin isabetleri kısa alev çıkarır. Hücre parlaması mevcut 50 can ve
  17 hasardan hesaplanan üçüncü isabette, en fazla bir kez çalışır. Can ve
  hasar dengesi değişirse eşik de yeniden üretilmeli. Otomatik testte
  `game.post_event` ve Python `rt.game.post_event` için `other` alanı gerekir.
  Hedef ve diğer taraf için ayrı ayrı 128 bayt üst sınırı vardır.
- Yeni 10 oda kaplaması özgün UV0 ve özel materyal kullanır. İlk 24 boya
  yüzeyi `impact_paint.surfaces` içinde, geri kalanı `additional_surfaces`
  içinde saklanır. Birleşik üst sınır 40. Eski sürüm ilk 24 yüzeyi okur.
  **Eski Studio ile projeyi kaydetmek ek yüzey tanımlarını düşürür.**
  Testte 10 yeni yüzey ayrı yüklenerek her birinde GPU boya izi doğrulandı.
  Birleşik 34 yüzey için güncel C++ derlemesi gerekir.
- Yeni Player ile temiz bir deneme oturumunda
  `python -B scripts/test/test_station_impacts_ipc.py --run` canlı oyun
  durumunu değiştirir. Sonrasında sahneyi yeniden açın. Bu test isabet
  olaylarını doğrudan gönderir. Merceklerin fiziksel erişimi ayrıca sınanmalı.

```powershell
python -B scripts/test/test_transient_vfx_gpu.py
python -B scripts/test/test_transient_vfx_scene.py
python -B scripts/test/test_son_sinyal_sector.py RayTrophiStudio/assets/scenes/son_sinyal/Son_Sinyal_VFX.rtp
python -B scripts/gen_player_vcxproj.py --check
python -B scripts/gen_player_android_cmake.py --check
python -B scripts/audit_player_includes.py --check
```

Windows C++ derlemesi kullanıcıda. Yeni Studio veya Player açıkken, başka efekt çalışmayan
RayFusion görünümünde ayrı terminalden aşağıdaki komutu çalıştırın. Studio için
`--player` seçeneğini kaldırın. Önizleme sırasında GPU alanının ayrılmasını ve süre sonu,
durdurma ve tekrar tetiklemede bırakılmasını sınar. Tetik öncesi, ilk kare, kararlı
kare ve kapanış GPU/CPU süreleri ile VRAM değişimi ayrıca ölçülmeli.

```powershell
python -B scripts/test/test_transient_vfx_ipc.py --run --player
```
