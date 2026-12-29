# Next Build Checks — Kuşlar, Character Studio ve mekanik araç (15. derleme sonrası)

> **Durum:** CANLI — 2026-12-28 gün sonu. Aşağıdaki her madde kendi başına, boş sahnede koşar.

## Sıradaki derleme: hayvan yürüyüşü (30 Aralık)

`RigMotionSolver.cpp` + yeni `MusclePose.cpp` (hiçbir yerden çağrılmıyor); yeni `motions/{bear,cat,small_canid,wild_feline}.json` derlemeyle kopyalanır.

1. At, yürüyüş ve dörtnal: arka bacak öne gelirken kalça katlanıp dizi karna çekmiyor. Eskisi gibiyse derleme ya da `ungulate.json` kopyası eski.
2. Köpek ve kurt: hiçbir fark olmamalı. Fark varsa varsayılan 22 / -24 değeri bozulmuş.
3. Kedi, puma, vaşak, ayı, tilki, çakal açılıyor ve yürüyor. "motion bulunamadı" çıkarsa yeni JSON kopyalanmamış.
4. **Sinsi:** at yürüyüşü "biraz farklı" görünür ama Python ile aynı değildir. Aynı karede kalça açısı karşılaştırılmadan C++ tarafı doğrulanmış sayılmaz.

## Shader: sis mesafesi halkaları (derleme gerekmez, Studio/Player yeniden açılır)

1. (✔ Player, kullanıcı 29 Aralık) Karlı/yağışlı sahnede göğe bak, kamerayı çevir: ekran ortasında kamerayla gezen iç içe halka YOK. Varsa eski `atmosphere_aerial_froxel.spv` okunuyor.
2. Ufukta ve arazide sis öncekiyle aynı; gökte sis biraz (~%10) daha yoğun olabilir (artık tam `fog_distance` kadar).
3. RT görünümünde aynı bakış aynı sonucu verir (`raygen.spv` değişti).

## Derleme 44 — bulut şekli bölümü

1. World > Clouds > **Cloud shape**: Puffiness 0 → 1 kümülüste kubbe açar; `world.get_clouds` aynı değeri döner.
2. Fırtına hücresi varken Anvil spread / Updraft turrets / Cell volumes bu bölümden değişir ve sonraki karede **geri sıçramaz** (sıçrarsa alan kayıt yamasında eksik).
3. Hava bölümündeki fırtına ayarları (hücre sayısı, yarıçap, ömür) çalışmaya devam eder; nesne özelliklerindeki World clouds panelinde de aynı bölüm görünür.

## Derleme 43 — önce bunlar (29 Aralık gün sonu)

1. **Hızlı shader derlemesi:** `raygen.spv` değiştir, Studio aç, Rendered'a geç → `render.rt_pipeline_status` `variant=linked`, ~5 sn; bir süre sonra `optimizing=false`. Çökerse `RT_VK_PIPELINE_LIBRARIES=0` ile aç. Kapanış derlemeyi beklememeli.
2. **Tam hız geri geldi mi:** RoadValley FSR performance, 2 sekme: tek parça hatta RT ~22 ms, parçalıda ~25 ms.
3. **Oyun kipi:** `render.set_settings` `max_bounces=1, diffuse_bounces=1, indirect_source=probe` → ekran parlaklığı RoadValley'de 2 sekmenin ±%3'ü, Trail'de çamur 30,6 / orman 68,0'ın ±%5'i; `path`e göre en çok +1 ms.
4. **Trail'de hareket karanlığı:** kamera yürürken zemin durağan hâlinin en az %90'ı parlaklıkta kalır (SVGF 1,5σ eşiği).
5. **★ En sinsisi:** prob modu makul görünür ama duvar arkasından ışık sızar ya da kamera ışınlanınca ilk saniye karanlık kalır.

## Önceki parti

1. **Araba yere oturur ve yürür:** `python -B scripts/test/rt_mech_drive_ipc.py` → `SUMMARY PASS`. `rests_on_wheels` FAIL ise teker bağlantı noktası ya da kasa sınırı yine dünya koordinatından geliyor. En sinsisi: sürüş maddeleri geçer, araba zeminin altında gider.
2. **Mekanik temel:** `python -B scripts/test/rt_mech_ipc.py` → 10 m yolda teker 3,4387 rad (mod 2π).
3. **Kuşlar Yaşayan Dünya'da:** `python -B scripts/test/rt_birds_ipc.py` → 7/7. Sonra Valley sahnesinde konan bir kargayı yakından izle: ayak yerde, bacak zamanında iner. Studio donup kapanırsa `SceneLog.txt` içinde `model table:` ve `Device lost` ara.
4. **Character Studio:** `python -B scripts/test/rt_character_studio_ipc.py` → PASS. Elle: şahin seç; kemikler kapalı gelir, kemik ağacı öneksiz, hareketler listelenir, sağ panel tam boy.
5. **Oyun kolu:** şimdilik gaz, direksiyon ve el freni bırakılınca takılı kalır (M2c bekliyor); bunu yeni hata sanma.
6. **Player:** Valley açılır, karga ve şahin uçar. Player bu partide canlı denenmedi.

## Ekran GI: yarım çözünürlük + zamansal birikim + kısa ışın → prob (Claude, canlı denenmedi)

Önce shader'lar derlenmeli (`compile_shaders.ps1`); eski `.spv` ile yeni exe ekran GI'yi sessizce kapatır. Sıra:

1. **Kapalıyken fark yok:** `rayfusion.set_screen_gi {enabled:false}` görüntüsü eski exe ile aynı. Farklıysa `material_preview_frag.frag` AO satırı ya da binding 24 başlığı.
2. **Açılıyor:** `set_screen_gi {enabled:true}` → `rayfusion.screen_gi`: `ready`, `trace_width` = genişlik/2, `mean_history_length` 1 → ~32, `rejected_fraction` duran kamerada < 0,05. Hep 1 kalıyorsa geçmiş her kare sıfırlanıyor.
3. **Süre:** `viewport.frame_timings` ScreenGiTrace (eski tam çözünürlük 32–36 ms). `probe_ray_fraction` 0 ise izlenen prob alanı yok ve ışınlar `max_distance`e gidiyor.
4. **İnce ot ve yaprak kenarı:** arkasındaki zeminin ışığını almıyor, parlak/koyu saçak yok.
5. **Güneşi çevir:** değişim aynı karede görünür, 1 sn içinde oturur, iz bırakmaz.
6. **Yürü, dön, ışınlan:** iz yok; rüzgârlı yaprak ve karakter daha gürültülü olabilir, sürüklenmemeli.
7. **Kayıt:** kaydet, aç → ayarlar geri; `project.new` → kapalı, `near_distance` 8, `resolution_scale` 2.
8. **★ En sinsisi:** gölgeli zemin makul ama hâlâ kahverengi, ya da kapalı mekân prob sınırında açık gök rengi alıyor. `render.start` referansıyla aynı kareyi sayıyla karşılaştır.
