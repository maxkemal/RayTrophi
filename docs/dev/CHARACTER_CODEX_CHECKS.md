# Karakter paketleri için kabul kontrolleri

Studio ve Player x64 Release tam derleme bekliyor. Windows uygulaması başlatılmadı.

| Paket | Kaynak ve çalışma yolu | Çevrimdışı sonuç |
|---|---|---|
| P2 | DNA/MeshShapes, GeometryDetail, TriangleMesh, EmbreeBVH, VulkanShapePass, VulkanBackend, VulkanViewportBackend, RayFusionSceneAS. ProjectManager ve RtpShapeSerialization, TemplateLoader, GltfDirectReader/Writer, MorphTargetImport/Export, GltfMorphTargets, UfbxReader, RtApi/RtIpc/RtPythonMeshShapes | mesh_shapes.spv Vulkan 1.2 doğrulaması geçti. RTP9 yazılır, RTP8 okunur. Eski program RTP9 açmaz. |
| P8 | rig_motion.py, rig_actions.py, check_port.py, RigMotionSolver, RigBodyMotion, RigMotionRecipeUI, RtIpc/RtPythonRigIK | Beş yürüyüş, çoklu döngü, tohum ve ayna geçti. |
| P4 | RuntimeFrameStep → Renderer → PhysicalAnimation::applySecondary → SecondaryMotion, rigs/wolf.json secondary | 30/60/120 Hz tepe açıları 0,148389 / 0,148815 / 0,148921 derece. Profil veya eklem yoksa atlanır. |
| P9 | RigBodyMotion → Motion::route → klip anahtarları | 20 derece eğim, ±3 m dönüş, walk → gallop ve gallop → leap tutuşta 0,000 mm/kare. Python başvurusu. Yükseklik fonksiyonu düzlemsel eğim kullanır. |

P2 ağırlık değiştiğinde ön geçiş geçici tampon kullanır ve eşzamanlı tamamlanır. Shader veya uygun tampon yoksa CPU toplamı kullanılır. Şekilsiz mesh ek GPU tamponu almaz. CPU ters devrik ve GPU doğrudan normal dönüşümü arasındaki fark (2,1,1) ölçek ve (1,1,0) normal için matematiksel olarak 36,8699 derecedir. Gerçek cihaz ölçümü bekliyor.

## Komutlar

Depo kökünden her betiği python -B ile çalıştırın.

- scripts/test/check_rtp_shape_persistence.py kaynak sözleşmesini denetler.
- scripts/test/check_character_variation.py, check_secondary_motion.py ve check_character_paths.py sayısal başvuruları sınar.
- scripts/gen_ipc_descriptors.py --check ve scripts/audit_ipc_capabilities.py yetki ve tarifleri denetler.
- Studio açıkken geçici test projesinde scripts/test/rt_mesh_shapes_ipc.py NESNE ve scripts/test/rt_character_variation_ipc.py çalıştırın. İkisi de sahneyi değiştirir. Sonra scripts/test/check_secondary_motion.py --ipc-character VariationCheckWolf çalıştırın.
- Sabit iskelette şekil ağırlığını 0 → 1 → 0 yapın. CPU ve GPU konum farkı en çok 0,05 mm olmalı. Raster, gölge, hareket vektörü ve Vulkan RT aynı karede değişmeli. RTP9 kaydet/aç, RTP8 aç, FBX şekil oku, glTF dışa aktar ve scripts/test/check_gltf_morph_contract.py DOSYA.gltf ile kontrol edin. Player içinde aynı pozu doğrulayın.
- P4 için 32 karakterin CPU bütçesi 0,3 ms. P8 için scripts/character/check_port.py CPP.json --variation 1 --seed 11 --cycles 3 --mirror ve bozulmuş kopyası ile ters deneme gerekir. Paneli dar ve geniş, farklı ölçeklerde klavye ve fareyle sınayın. Bunlar canlı kabul bekliyor.

## P10 ve P11

- Kurt v2, yedi ifade ve toplam 14 hareket. P10 için python -B scripts/test/check_p10_contacts.py bütün karelerde en düşük gövde noktasını ölçer. Yatma +0,889 mm, yuvarlanma −4,916 mm. scripts/test/check_bite_clips.py üç olayda sabit hedefe uzaklığı 0 mm ölçtü. Bunlar Python sonuçları.
- Yeni Studio ile boş projede python -B scripts/test/rt_rig_motion_ipc.py ve ardından scripts/test/rt_face_motion_ipc.py --character KURT_ADI çalıştırın. rig.face.get eski iskelette missing_joints döndürmeli. rig.face.set için character, enabled, expression, strength (0..1), jaw (0..35), tongue (rest/pant/lick), target (dünya XYZ veya null). Python rt.rig.face.set sözlük alır. Arkadan geçen hedefte göz yatay ±25°, dikey ±15° ve baş yönünü 30/60/120 FPS karşılaştırın. C++ hareket dökümünü check_port.py ile ve bir konumu bozarak sınayın.
- Boş sahnede python -B scripts/test/rt_animals_attack_player.py ve python -B scripts/test/rt_fauna_attack.py --live çalıştırın. fauna.behavior.probe yalnız attack=true ile geçici dünya ve test can sağlayıcısı kullanır. Iska, tek isabet, ölüm, avın kaçışı, iki saldırgan ve 32 hayvanda adım başına ortalama 0,3 ms sınanır.
- Gerçek Player ve Studio Play’de sağlık bileşeni etkin player ile Animals panelinde Allow predators to attack player seçeneğini sınayın. Varsayılan kapalı. Türde attack_player izni ve attack profili gerekir. fauna.animals.set ile aynı ayarı değiştirin. Mevcut kurt ayarı 1,05 m, 35 hasar, 2,5 s bekleme. Temas, klipteki bite zamanını geçen ilk 10 Hz adımında mesafe, yön ve görüşle sınanır. Çene ağının fiziksel çarpışması veya sürüde klip oynatımı kullanılmaz. Profil tanımsız türler eski av yolunu kullanır.
- ANIM v4 can ve devam eden saldırıyı saklar, v2/v3 okur. Eski yürütülebilir dosyalarda v4 yüklenmez. Yeni kayıtları kopya projede deneyin. Canlı sonuçlar ve zamanlama henüz ölçülmedi.
