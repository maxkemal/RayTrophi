# SAÇ-1 / 2: tel üretiminden bağımsız saç malzemesi

> **Durum:** ARŞİV — 20:58 derlemesinde canlı kabul: yele, malzeme, temas, kökler geçti; tam kürk hızı 0,63 kare/s kaldı, devamı `ANATOMY_WORK_PACKAGES.md` HIZ-2.

**Durum:** kaynak, dar yerel test ve gerçek Release derleyici seçenekleriyle sözdizimi tamam. Yeni Studio ile canlı uçtan uca kabul bekliyor. Bu iş için Studio/Player başlatılmadı, tam derleme alınmadı, shader ya da yaygın başlık değiştirilmedi.

## Sözleşme

Mevcut `hair.get.material` paylaşımlı malzeme **adıdır**; türü değişmedi. Yeni `material_params` nesnesi etkin fiziksel malzemenin 23 alanıdır. IPC ve Studio Python aynı alan adlarını (RTP malzemesinin yazımı) kullanır.

```python
before = rt.hair.get("Yele")["material_params"]
rt.hair.update("Yele", material_params={"roughness": 0.16, "radialRoughness": 0.22,
    "specularTint": 0.10, "tint": 0.0, "colorMode": 2,
    "absorptionCoefficient": [1.2, 1.8, 2.4], "randomValue": 0.06})
```

- `colorMode`: tamsayı 0 (doğrudan), 1 (melanin), 2 (soğurma), 3 (kök UV). `enableRootTipGradient`: boolean.
- 0..1: `melanin`, `melaninRedness`, `tint`, `roughness`, `radialRoughness`, `randomHue`, `randomValue`, `coat`, `rootTipBalance`, `specularTint`, `diffuseSoftness`, `selfShadow`.
- `cuticleAngle`: −90..90 derece; `ior`: 1..3; `emissionStrength`: negatif olmayan sonlu float.
- `color`, `tintColor`, `coatTint`, `tipColor`: tam üç 0..1 bileşen; `absorptionCoefficient`, `emission`: tam üç negatif olmayan sonlu float.
- Yalnızca gönderilen alanlar değişir. Doğrulama mutasyondan önce tamamlanır. Boş/yanlış nesne, bilinmeyen alan, boolean yerine sayı/sayı yerine boolean, aralık dışı değer ve geometriyle karışık çağrı reddedilir. Top-level `roughness` hâlâ geometri ayarıdır; `cinematic_bounces` hâlâ ayrı çağrıyla verilir. Özel doku nesneleri yeniden yüklenmez, kimlikleri korunur.
- Paylaşımlı bir malzemede gerçek değişiklik yalnız hedef groom için yerel kopya oluşturur; kardeş groom'lar değişmez. Aynı değeri yazmak komut kaydetmez. Undo eski bağlantıyı ve önceki yerel kopyayı, redo değişikliği geri getirir. Kalıcılık var olan RTP material serileştiricisindendir.

## Çalışma yolu

`RtApiHair.cpp` malzeme komutu iki küçük malzeme/anabağ kaydı tutar, tel/çocuk/verteks snapshot'ı tutmaz. İlk uygulama, undo ve redo aynı malzeme yoluna gider. Vulkan yalnızca canlı groom materyal sırasına uyan tabloyu yükler (görünmeyen/boş yok, compute yolunda P<4 hariç); renk modu ve sinematik sekme bütçesi birlikte korunur. OptiX var olan malzeme/SBT güncellemesini, CPU güncel groom/malzeme kaydını kullanır. Tam guide upload, child expansion ve BLAS/BVH inşası bu çağrı yolunda yoktur. Solid/Matcap çizgi kaplamasının verteks içine önceden pişmiş rengi bu işlem için yeniden inşa edilmez.

Yeni atın `hair.create` geçmişinde kök, yele, perçem ve kuyruk komutları kendi groom'u hâlâ hayattayken sinematik bütçeyi alır. Önce registry girdisini silip sonra 0 yakalama hatası düzeltildi. Gruplar tek bir atomik oluşturma/geri alma işlemidir.

## Doğrulama

| /Zs /std:c++20 /Y- (gerçek hedef seçenekleri) | Studio | Player |
|---|---:|---:|
| RtApiHair.cpp | 0 / 14.29 s | 0 / 14.78 s |
| RtIpc.cpp | 0 / 25.82 s | 0 / 27.77 s |
| RtIpcMethodDescriptors.cpp | 0 / 1.91 s | 0 / 2.29 s |
| Renderer.cpp | 0 / 21.06 s | 0 / 21.54 s |
| RtPython.cpp | 0 / 14.64 s | bu hedefte yok |

Her satır gerçek işlem çıkış kodu; **9/9**. Komut, loglar ve sonuçlar: `.captures/sac1/api/{verify_zs.py,results.json,*.log}`. `scripts/test/test_hair_material_patch.cpp` gerçek HairMaterialParams, üretim alan tablosu ve Vec3 ile ayrı derlenip çalıştı (0.039 s): 23 alan, 17 atomik hata vakası, tam değer geri yükleme/yineleme, özel doku kimliği ve gönderilmeyen alanların eşitliği geçti. Bu **SceneHistory canlı testi değildir**.

`scripts/test/check_hair_material_scope.py` üretim çağrı yolunda tel üretimi olmadığını, iki Vulkan yerleşiminin ölçütlerini, OptiX malzeme yolunu ve registry silinmeden önce snapshot alınmasını doğruladı. `python scripts/gen_ipc_descriptors.py --check`: 1101 metot, 1036 belgeli, 791 parametreli. Yeni başlık maliyetleri 3 ve 1 TU; RtApi.h/Renderer.h/HairBSDF.h değişmedi.

**Yeni Studio / canlı kabul:** duraklatılmış, atın bulunduğu atılabilir bir sahnede
`python scripts/test/rt_hair_material_ipc.py --groom <varolan-yele> --horse-mesh <at>__Anatomy_skin --disposable-scene`.
Bu test geçersiz çağrıları, malzemeyi, geometri sayıları ve örneklenmiş ilk 1000 kılavuzun nokta özeti eşitliğini, gerçek undo/redo'yu ve yeni üç uzun grup için hem oluşturmada hem redo'da üç sekmeyi sınar; sonunda kendi değişikliklerini geri alır, sahneyi kaydetmez. Diskteki 20:09 motoru bu yeni API'yi içermediğinden bu testi onun üzerinde geçmiş saymadık.
