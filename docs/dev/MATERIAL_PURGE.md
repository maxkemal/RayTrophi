# C18 · Malzeme belleği ve temizlik

ASSET_CONTENT_REFRESH.patch üzerine uygulanır. Studio’da Edit → Purge unused
materials... önizleme açar. Ad ve Vulkan baytlarını inceleyin. Cancel veya Esc
işlem yapmadan kapatır. Purge geri alınamaz. Liste onaydan önce değişirse
işlem reddedilir. Dar ve geniş pencere, klavye, fare ve farklı DPI değerleri
canlı kabul kapsamındadır.

IPC ve Python aynı material.memory() ve material.purge_unused(dry_run=True)
işlemlerini kullanır. IPC yöntem adlarında parantez yoktur. false ile uygulama
malzeme kimliklerini kaydırmaz. Boşalan yerler RTP içinde işaretli kalır.
Yalnız Principled malzemeler adaydır. İlk yuva, dışarıdan sahiplenilen varlıklar,
düz DNA, kart, scatter, bağlı prefab adları, arazi katmanları, su, nehir, akışkan,
saç, bulut ve malzeme grafiği bağları korunur. Düz verisi olmayan eski scatter
kaynaklarında tarama hata verir. Yükleme veya son render sırasında temizlik kilitlidir.
GPU havuzu güvenli kare sınırında bir defa yenilenir. Dosya silinmez.

memory içindeki textures dizisinde names, örnek uid, material_ids, shares
(farklı malzeme sayısı), bindings (yuva sayısı) ve gpu_bytes bulunur.
Bayt değeri kayıtlı Vulkan görüntülerinin format ve mip boyutlarından gelir.
OptiX, sürücü ek yükü, sistem belleği ve kayıtsız kaynaklar dahil değildir.
Kayıt yoksa sıfırdır. Paylaşılan bir görüntü adayların her birinde görülebilir.
Aday satırlarını toplamak serbest kalacak bellek miktarını vermez.

C17 piksel kimliği, rol, renk uzayı ve kanal yorumu aynı olan görüntüler
Vulkan cihazı başına tek kopya kullanır. Alfa mevcut ve aynı görüntüyse
renk görünümünün A kanalı kullanılır. İlk piksel değişikliğinde özel anahtara
geçilir. Bir yuvanın reddedilmesi daha önce renderer.material_update_fallback_all
üzerinden tüm tabloyu gönderiyor, uploadMaterials cihazın boşalmasını bekliyordu.
Tek doku yolunda artık bu geri dönüş yoktur. Kullanılan malzemenin güncellemesi
reddedilirse eski bağ geri alınır. material.texture_edit, material.texture_edit.backends
ve renderer.material_slot_refused ölçümlerini kontrol edin. 15 sn canlıda ayrıştırılmadı.

scripts/test/rt_material_purge.py Island a–d dosyalarını çevrimdışı karşılaştırır.
31 GLB, 93 renk/alfa yuvası, 10 ayrı RGBA görüntüsü. RTX 3060 üzerinde ayrı
Vulkan sorgusunda 1024 ve 2048 kare RGBA8 sRGB/UNORM tam mip zincirleri için
vkGetImageMemoryRequirements sırasıyla 5594112 ve 22371328 bayt verdi.
Bu varsayımla 1560439808 → 190158848 bayt. BC sıkıştırma, ölçek sınırı ve aktif
yuvalar gerçek sonucu değiştirir. Canlı doğrulama için aynı boş sahnede aynı
GLB’leri yükleyip material.memory kayıtlarını ve sürücü belleğini karşılaştırın.
--scratch ile docs/dev/.captures altında açık, gözden çıkarılabilir bir RTP
kopyasında IPC testi çalışır. Kopyadaki tüm kullanılmayan malzemeleri temizler.
