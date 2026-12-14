# Yüzey teması ve adım sesleri

## Kullanım

Game Design içinde karakterin **Footstep stride** değeri metre cinsindendir.
Sıfır oyuncu adımlarını kapatır. Son Sinyal'de varsayılan yürüyüş aralığı
0,65 m. NPC hareketi de 0,65 m yatay yer değiştirince bir olay üretir.
Bekleme, yerinde dönüş ve engellenen hareket adım üretmez. NPC için hedef
kendi varlık kimliğidir. Oyuncuyu dinleyen algı kuralları bundan etkilenmez.

Sesler sahne yüklenirken mono 48 kHz PCM olarak hazırlanır. Adım anında
hazırlanan varyantlar sırayla, ayak konumunda **Effects** grubundan çalınır.
Hız m/s olarak olayın `value` alanından gelir. Hız 1–5 m/s aralığında
ses kazancını 0,78–1,28, perdeyi 0,93–1,09 katsayısıyla değiştirir.
Yüzey eşlemeli adımlarda oyuncu kazanç çarpanı 0,56, NPC çarpanı en çok
0,40'tır. NPC sesi 2–12 m arasında yumuşakça sıfıra iner. Kamera yoksa veya
mesafe en az 12 m ise NPC için zemin sorgusu ve ses çalma atlanır.
Aktör başına iki ses arasında yürüyüşte en az 310 ms, koşuda en az 220 ms
geçer. 3,2–4,8 m/s arasında bu süre doğrusal değişir. Olay sayısı ve izler
korunur. Kar sesi tek basışta süzülmüş gürültü ve düzensiz taneciklerden
oluşur. Sıkışmış karın başlangıcı daha hızlı, kuyruğu daha kısadır.

Son Sinyal sahnelerini güncellemek için `python -B scripts/son_sinyal/surface_audio.py SAHNE.rtp`
ile önce değişiklik planını kontrol edin. `--write` seçeneği yalnızca eski
ahşap adım tarifini, ilgili kuralı ve 1,2 m olan aralığı günceller. Geometri ve
paylaşılan kaynak dosyaları aynı kalır. Yeni sahne verisi güncel Player ve Studio gerektirir.

## Ortak sorgu

Python ve IPC aynı `game.surface_query` uygulamasına ulaşır.
Yürüyen karakterin ayak merkezini veya araçta her tekerleğin zemin
temas noktasını dünya koordinatlarında verin. `actor` fizik sorgusunda
aynı isimli gövdeyi dışarıda bırakır.

```python
sample = rt.game.surface_query({"position": [x, y, z], "actor": "player"})
contact = sample["contact"]
print(contact["material_tag"], contact["sound_tag"], contact["water_mm"])
```

```python
sample = ipc.call("game.surface_query", position=[x, y, z], actor="player")
```

Üst düzey alanlar eski arazi ve akışkan sorgusunu korur. Yalnız `x,z`
verilirse sorgu temas yüksekliği olarak arazi yüksekliğini kullanır.
Eksik koordinat çifti, geçersiz üçlü, sayısal olmayan veya ±1.000.000 m
dışındaki konum ve metin olmayan `actor` reddedilir.

- `contact.valid` desteğin bulunup bulunmadığını, `source` fizik gövdesinin
  kaynak adını, `height` destek yüksekliğini bildirir. Fizik dünyası yoksa
  32 cm içinde arazi örneği kullanılır. Destek yoksa temel ses `ground` olur.
- `material_tag` arazi analizi veya çarpışma kaynağı adından gelir.
  Ahşap için wood/plank, metal için metal/steel/grate, beton için
  floor/concrete/asphalt gibi adlar tanınır. Adı tanınmayan yüzeylerde
  fiziksel kaplama kesin olarak bilinemez.
- `snow_depth_m` metre, `water_mm` milimetre, `wetness` 0–1,
  `track_relief` bağıl ezilme ve `covered` yağış örtüsüdür.
  Üst katlarda ve yerel alan dışında açık yüzeyin genel hava örtüsü
  kullanılır. Alt zemindeki su ve ezilme üst kata aktarılmaz.
- `sound_tag` önce en az 3 mm karda `snow` veya ezilme −0,20'nin
  altındaysa `snow_packed` seçer. Sonra su yüzeyi veya en az 0,75 mm
  birikinti `water` olur. Islaklık 0,18'den itibaren `wet`, toprakta
  0,55'ten itibaren `mud` seçilir. Kuru zeminde malzeme etiketi geçerlidir.
- Oyuncunun 5 Hz sahne değişkenleri arasında `surface.material`,
  `surface.sound_tag`, `surface.water_mm`, `surface.snow_depth_m`,
  `surface.wetness` ve `surface.covered` bulunur. NPC sesi kendi konumunu
  kullanır. Araçlar için temas sorgusu hazırdır, tekerlek izi sonraki fazdadır.

## Kurallar ve ses tarifleri

`game_design.audio_cues` ve `rules_v2` mevcut kayıt yolunu kullanır.
Sesleri `audio_cues.configure`, kuralları `game.rules_v2` ile düzenleyin.
Tek kuralda oyuncu ve NPC örneği aşağıdadır. Kimlikler hazırlanmış
seslere karşılık gelmelidir.

```json
{
  "id": "steps",
  "when": {"type": "any", "conditions": [
    {"type": "event", "event": "character.footstep", "target": "player"},
    {"type": "event", "event": "npc.footstep"}
  ]},
  "actions": [{
    "type": "audio.cue", "id": "default_step", "gain": 1.12, "npc_gain": 0.88,
    "surface_cues": {"snow": "fresh_snow", "water": "puddle", "wet": "wet_floor"}
  }]
}
```

Eşlemede bulunmayan etiket için `id` kullanılır. Hazırlanmamış bir kimlik
ses servisi hatası verir. Boş eşleme, bilinmeyen etiket veya 1–64 bayt
dışında kimlik reddedilir. `npc_gain` 0–4 arasındadır ve eşleme gerektirir.
Eşlemesiz eski `audio.cue` eylemleri aynı davranışı korur.
Sentez önayarları `step_` önekiyle ground, grass, rock, mud, ice, snow,
snow_packed, water, wood, metal, concrete ve wet etiketlerini kullanır.
Sahne sınırı 32 ses ve toplam 4 MiB PCM'dir.

## Kabul

1. `python -B scripts/test/test_surface_contacts.py` ile sahne kurallarını
   ve PCM bütçesini kontrol edin. RoadValley'de uzak devriyeler çalışırken
   kamerayı sabit tutup aynı komuta `--live --idle` ekleyin. Üç saniye boyunca
   ses konumları örneklenir. Boş sonuç yakın NPC'nin duyulduğunu kanıtlamaz.
2. Kuru alanda yürüyün, koşun, durun ve yerinizde dönün. Adımlar harekete
   uymalı. Kar üstünde daha önce basılan yere dönüp sesleri karşılaştırın.
3. Yağmurda ıslak yol ve su birikintisini geçin, sonra kapalı zemine girin.
   Sığınak içinde dış yağış sesi ayağa taşınmamalı.
4. NPC geçerken sağ ve soldan dinleyin. `game.rules_v2` tetiklenme
   sayısını ve `audio_cues.status` içindeki played/dropped değerlerini kontrol edin.
