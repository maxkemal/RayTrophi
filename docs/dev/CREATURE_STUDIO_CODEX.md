# Creature Studio · Codex teslimi

26 Aralık 2026. Kaynak kontrolü yapıldı. Windows derlemesi, çalışma zamanı ve görsel kabul bekliyor.

## Bağlantılar · Claude

- Studio, Player ve Android için `source/src/Fauna/SpeciesCatalog.cpp` ve
  `Fauna/Authoring/` altında CreatureRecipe, CreatureGlb, RecipeBake, SourceChecks,
  BodySurface, CreatureSkin, QuadrupedFamily ve ArthropodFamily .cpp dosyalarını ekle.
  Yeni aile dosyası geldiğinde CreatureRecipe.cpp tekrar derlenmeli.
  Android'de geçici klasör yazılamıyorsa hazırlama hata döndürür. Uygulama önbellek yolunu doğrula.
- Studio için ayrıca `Fauna/Authoring/{AuthorPreview,PreviewSheet}.cpp`,
  `UI/CreatureAuthorPanel.cpp`, `Api/{RtApiFaunaAuthor,RtApiFaunaCharacter}.cpp` gerekli.
  LivingWorldPanel yeni paneli çağırıyor. Eksik kaynak bağlantı hatası verir.
- Render tarafında `bakeModelAsset` başında spec.recipe doluysa yerel
  `Authoring::RecipeFiles files` ve `ModelSpec resolved` oluştur.
  `files.prepare(spec,resolved,error)` başarısızsa ModelBake.error döndür.
  Başarıda aynı kapsam içinde `bakeModelAsset(resolved,kind)` çağır.
  Pozitif walkStride ve runStride değerlerini kullan. GLB extras içinde kanonik tarif
  ve aile sürümü var. Dosyalar kapsam sonunda temizlenir.
- IPC ve Python kayıtları için aşağıdaki aynı adlı rtapi işlevlerini kullan.
  Tümü istek ve çıktı JSON'u alır. Dışa aktarmada yazma iznini ve hedef yolu denetle.

| IPC | rtapi | İstek |
| --- | --- | --- |
| fauna.species_set | faunaSpeciesSet | group, id, isteğe bağlı enabled, density (0–10 çarpan), definition (tam tür) |
| fauna.species_remove | faunaSpeciesRemove | group, id ile proje katmanını kaldır |
| fauna.reload | faunaReload | isteğe bağlı group |
| fauna.author.families | faunaAuthorFamilies | boş nesne özet, family ayrıntı |
| fauna.author.build | faunaAuthorBuild | recipe veya draft, isteğe bağlı set |
| fauna.author.preview | faunaAuthorPreview | recipe veya draft, isteğe bağlı level, clip, frame |
| fauna.author.save | faunaAuthorSave | recipe veya draft, base davranış türünün kimliği, isteğe bağlı name |
| fauna.author.export | faunaAuthorExport | recipe veya draft, yeni path, isteğe bağlı level |
| fauna.author.add_character | faunaAuthorAddCharacter | recipe |

Gruplar animals, birds, fish, insects. Proje katmanı RTP fauna.catalog içinde tutulur.
Tür listesi fauna.species.groups, dosya hataları fauna.status.species_errors ile okunur.
Böcek kataloğu sırası veya bileşimi değişirse böceklerin yeniden doğması mümkün.

## Tarif ve sınırlar

Örnekler [creature_recipes](creature_recipes/) içinde. mix ağırlıkları toplamı en çok 1.
Kalan pay ana ön ayara aittir. Sayı ve renkler karışır, seçimler ana ön ayardan gelir.
params son sözü söyler. GLB düğümünde extras.role anatomik rolü taşır.
build en fazla 32 geçici tarif tutar. set içinde doğrudan alan adı kullanılır.
Bir parametreye null vermek elle girilmiş değeri kaldırır. min_limb_estimate_mm,
alt bacak eklemine baskın ağırlıkla bağlı köşelerin en dar ekseninden tahmindir.
Ölçüm yoksa null döner. PNG dört görünüşü tek 512×512 görüntüde verir.

Panelde eski sonuçlar atılır, başlamış üretim sonuna kadar çalışır. Hızlı deri dört
ayaklılarda etkin. Tıklama en güçlü eklemi kullanır. SkinSample henüz region sunmuyor.
S1 düzenlenebilir mesh eylemi ve aynı nesneye iskelet bağlama açık.
Karakter aktarımı geçici GLB üzerinden yapılır. Rig sahipliği kısıtları korunur.
İçe aktarımdan sonraki doğrulama hatası sahnede nesne bırakabilir.
İnce uzuvlarda CreatureSkin kullanılır. BodySurface uzak kademede uzuv kaybedebilir.

## Kabul sırası

1. Studio ve Player x64 Release bağlantılarından sonra tests/fauna_*_test.cpp içinden
   animal, bird, fish, recipe, body ve quadruped testlerini ayrı çalıştır.
   Ekleme, silme, sıralama ve bozuk kayıtları kontrol et. X1 geçmeden A5 dağıtma.
2. Ayrı terminalde `python -B scripts/test/fauna_author_test.py --live` ile taslak,
   geçersiz değerler ve PNG kontrolü yap. Katalog testi proje yazar, yalnızca
   tek kullanımlık kopyada `fauna_catalog_test.py --help` yönergelerini uygula.
3. 240 ve 640 px, desteklenen ölçekler, klavye ve fare ile ön ayar karıştırma,
   hızlı sürükleme, altı tohum, geri al/yinele, ekleme, dışa aktarma ve yeniden açmayı dene.
   Altı çağrı ve 2.000 token hedefini, taslak süresini ve ayak kaymasını ölç.
4. Dört ayaklı ve böcek için rig.preflight, IK, klip ve kaydet/aç kontrolü yap.
   A2 zincirinde femur, tibia ve tarsus rolleri gerekir.
5. X6 için BirdRest.cpp yalnız çevrimdışı test girdisidir. fauna_bird_rest_test çıktısını
   geçici olarak docs/dev/.captures/ altında SVG'ye yönlendir. Altı kuşun kapalı
   kanadını önden, yandan ve üstten kontrol edip SVG'yi sil. Görsel kabulden sonra
   klipler, uzak kademeler, aile kaydı ve ardından X7–X8 gelir.
