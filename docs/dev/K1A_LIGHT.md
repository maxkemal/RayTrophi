# K-1A/1 — Kürk dolaylı ışık, Vulkan RT
Durum: kaynak/SPV ve çevrimdışı matematik denetimleri hazır. Gerçek GPU görüntü,
zaman ve kayıt-yeniden açma kabulü kullanıcının tek derlemesinden sonra. SİN-1
başlatılmadı; CPU/OptiX ve raster tel çizimi değişmedi.

## Kullanım ve saklama
- Mevcut `hair.get({"name": "Mane"})` / `hair.list` üst düzey
  `cinematic_bounces` alanını döndürür. `hair.update({"name": "Mane",
  "cinematic_bounces": 8})` ya da Python `rt.hair.update("Mane",
  cinematic_bounces=8)` yalnız aydınlatmayı ayarlar. 0 eski doğrusal/direct
  kip (varsayılan), 1–16 gerçek tel etkileşimi devam bütçesi. Geometri
  anahtarlarıyla aynı çağrıda verilirse açık hata, hiçbir değişiklik yok.
  Bütçe genel render sekme kapağını büyütmez; tek-ışın/probe kipi yerine
  path, genel max_bounces en az 2 (örneğin 8 tel devamı için 9+).
- Her groom bağımsız. `HairCinematicLighting.h` dar kaynak içi yaşam
  döngüsü kaydı; yalnız sıfırdan büyük değerler tutulur. HairSystem JSON
  `grooms[].material.cinematic_bounces` alanına yazılır; eski projede
  yoksa 0, aralık dışı/kusurluysa etkinleştirilmez. Silme/clear/destructor
  temizler, rename aynı değeri taşır, mevcut API groom snapshot işlemleri
  bu değeri de alır/geri yükler. Ayrı hafif aydınlatma undo işlemi.
  Eski rename kendi undo kaydı değildir; adı değiştirildikten sonra daha
  eski isimle kaydedilmiş aydınlatma undo kaydı, diğer ad-tabanlı eski
  komutlar gibi o isme bağlıdır. Paylaşımlı saç materyalinin rengini
  kopyalamak opt-in ayarı başka groom'a bulaştırmaz.
- HairBSDF.h, HairUI.h, IBackend.h, VulkanBackend.h ve RayPayload layout
  değişmedi. Vulkan'a özel geçici transfer kelimesi 0x48410000 etiketi,
  bit8..12 bütçe, düşük 8 bit mevcut renk modu; Vulkan uploader normal
  colorMode'u geri alır, SSBO'daki **144 B** mevcut enableGradient word
  bit0 gradyan, bit1..5 bütçe. Varsayılan transfer 0..3 aynıdır. RayFusion
  bounce tablosu yalnız geri açılmış renk modunu okur, gradyan word'deki
  yüksek bitleri yorumlamaz. API yeni yetki eklemez, eski hair.update
  SceneWrite, get Read. Player'ın önceki hair düzenleme politikası aynı.
- Renderer hem gerçek GPU child expand hem CPU fallback için kanonik
  visible/valid materyal sırasını kullanır. Ayar değişimi yeni guide
  üretmez, CPU BVH oluşturmaz; mevcut Vulkan upload/refit yolu kullanılır
  (sadece buffer güncellemesi değil; GPU yükü ölçümü canlı bekler).
  Varsayılan UI material-only yolu korunur; opt-in olan groom varsa
  kanonik yüklemeye yönlenir (eski all-groom materyal dizisi gizli groom
  slotlarını yanlış kaydırabiliyordu).

## Işık taşıma
- `hair_closesthit.rchit` eski R/TT/TRT/MS doğrudan yolunu ve B-spline
  intersection/deep-shadow verisini korur. Emisyon artık ışık döngüsü
  dışında, bir kez; doğrudan ışık sayısına, görünürlüğe ve ışık yönüne
  bağlı değil. Eski 0.01*hairColor, el yapımı sky ambient ve yerel exposure
  yalnız legacy'de kalır. Cinematic'te emisyon + gerçek görünür NEE +
  raygen devamından gelen ortam/başka yüzey/tel radiance; raygen exposure
  bir kez. Ayrı ambient veya diffuseSoftness güç taklidi yok.
- `hair_transport.glsl`: var olan dört tel lobunun açısal aileleri
  (sin(theta) Gauss, azimut logistic) ve isteğe bağlı coat korunur.
  Gauss [-1,1]'e kesilip normalize, MS sin(theta) uniform; logistic
  [-pi,pi]'ye kesilip sarılır. dOmega=d(sin theta)*d(phi), doğrudan
  integral ve örnek PDF aynıdır.
- R, TT, TRT, MS achromatic seçim kütleleri
  F, (1-F)^2, (1-F)^2 F, (1-F)F^2: toplam tam 1.
  Coat varsa gövde (1-Fcoat), ek coat Fcoat; toplam yine 1.
  A=exp(-sigma_a L), sigma_a>=0; TT A, TRT A², artık iç
  yansımaların MS survival A³(1-F)/(1-F A), R/tint/coat renkleri
  [0,1]. Bu yüzden tüm spektral kanallarda integral <=1 ve örnek
  f/pdf<=1 (path roulette öncesi); bir güç clamp'i ile kapı geçirilmez.
  Softness artık yalnız MS genişliğini etkiler; telden tele saçılma
  gerçek ray traversal'dan gelir. Bu enerji-korumalı fiber yaklaşımıdır,
  tam dalga-optik saç/Chiang çözümünün eşdeğeri iddia edilmez.
- Cinematic gerçek hit cone chord'unun radial normalini kullanır
  (legacy view normalinde h=0'dı). Yeni ray, aynı mevcut yuvarlatılmış
  koni/cap'i geçecekse çıkıştan başlar; yansıma dıştan. Deep shadow
  ışık rayı da bu çıkışı kullanır. 1 µm sonraki tMin + birkaç float ULP
  offset, eski 1 mm kaçırma payına göre kısa tüyü korur. B-spline
  geometrisine ve intersection shader'a değişiklik yok.
- `hair_transport_contract.glsl`: mevcut bounceType 17..32, bütçe 1..16.
  Raygen kendine ait sayaçla araya başka cisim sekmeleri girse de tel
  devamını sayar; Lambert probe/photon sınıfı sayılmaz, tam ileri TT
  transparent-free-pass sayılmaz. Bulut hit geçişi bu kodu korur.
  Photon no-sky yolunda eski terminal davranış. Global spp/roulette/
  gen. bounce cap aynıdır. Çarpılan ortam ve gerçek miss görünürlüğü
  kullanılır (ayrı environment NEE/MIS eklenmedi).

## Testler — gerçek sayılar
- `python -B scripts/test/check_hair_transport.py`: PASS 3.07 s.
  1440 ayrı quadrature (grazing, renk, kaba/ince, coat, cuticle):
  beyaz fırın max 1.000000237, beyaz en düşük 0.999999827,
  PDF integral hatası 2.37e-7 (sonlu quadrature/CDF yaklaşımı;
  analitik toplam <=1, enerji eşiğini gevşeten gain yok).
  384000 örnek: max f/pdf 0.928234128, maksimum ortalama hatası
  0.002529; 0–16 tel olaylı karanlık yol/emisyon sayısı PASS;
  4200 koni/cap çıkışı en kötü +0.0012 µm (içeride yok).
  `--self-test`: MS kütlesine +.075 enjekte edildi, 1.075000237,
  white-furnace kapısı doğru reddetti.
  Bu Python oracle GLSL formüllerine karşı sayısal denetimdir; GPU
  white-furnace framebuffer ölçülmedi.
- `scripts/test/check_hair_cinematic_registry.cpp` standalone gerçek
  dar C++ yardımcı: PASS 136 renk/budget/gradient kombinasyonu,
  bağımsız aynı isimli sistemler/groom, rename/remove/clear;
  2.43 s. Motor exe derlenmedi.
- 4 SPV mevcut `compile_shaders.ps1 -ListPlan` flags ile glslc
  ve spirv-val Vulkan 1.3 scalar-block-layout PASS (4.31 s + paralel ray
  guard olan hair shader yeniden PASS). Hem source/shaders hem
  x64/Release/shaders SHA eşit; yeni bat girdisi gerekmiyor, mevcut
  dört hedef zaten planda:
  hair_closesthit 67896 B 9b8c949ae7c78f20,
  raygen 308708 B 763fab24ff911b7c,
  raygen_di 305440 B e0fb3be4e849e8fc,
  raygen_r5 308828 B 5f4908a0d62fe6ac (SHA-256 ilk 16).
- `gen_ipc_descriptors.py --check`: PASS 1101 yöntem /1036 belgeli/
  791 parametreli. `audit_ipc_capabilities.py`: PASS 1115 yöntem,
  49 namespace; yeni izin yok.
- C++ /Zs: Studio VulkanBackend PASS 11.27 s; Studio RtApiHair,
  RtIpc,RtPython,RtIpcMethodDescriptors PASS 56.45 s; Player RtApiHair,
  RtIpc,VulkanBackend PASS 43.69 s; Player RtIpcMethodDescriptors
  PASS 3.58 s. Ortak HairSystem/Renderer için son kaynak denetimi
  K-1A dinamik/kök ajanının raporunda.
  İlk VulkanBackend sözdizimi komutu eksik FSR include nedeniyle
  durdu; gerçek proje FidelityFX include ile düzeltildi.
- Canlı IPC hazır: `python -B scripts/test/rt_hair_cinematic_lighting_ipc.py
  --groom Mane --disposable-scene` (Studio kullanıcı derlemesi, var olan
  atıl test groom'u, 0/1/4/16, hatalı/tamsayı olmayan değerler, karışık
  çağrı reddi, geometri sayıları aynı, önceki ayar geri yüklenir).
  Varsayılan 0 ve save/open 8 değeri canlı olarak doğrulanacak.
- Canlı render: disposable test groom + beyaz sigma_a=0 (explicit
  absorption), beyaz solid world=1, ışık 0, emission 0, atmosfer/volume/
  probe yok; linear HDR, exposure=1, global bounces yeterli, crop/mean
  energy ve görüntüyü raporla. Aynı sahnede env=0 ve ışık 0 -> cinematic
  siyah. Emission testinde 0 ve N sıfır-güç ışıkla sabit emission aynı.
  Engel arkasındaki tüyde ortam/kök gölgesi ve 1/4/8 sekme A/B görüntüsü,
  RTX süresi; legacy 0 tekrar. R5 JPEG ekran görüntüsü enerji kanıtı
  sayılmaz. Bu canlı testler kullanıcı derlemesinden sonra; görüntü
  yok, başarı iddiası yok.
