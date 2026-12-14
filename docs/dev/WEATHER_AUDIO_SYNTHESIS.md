# Hava sesi sentezi

## Kapsam

Bu belge Designer içindeki üç hava presetinin sözleşmesini tanımlar. Presetler
yalnız hava sesi üretiminde kullanılır. Mevcut metal, wood, tone ve wind
tarifleri ile mevcut sahne ayarları korunur.

| Preset | Varsayılan süre | Frekans | Sönüm |
| --- | ---: | ---: | ---: |
| `thunder` | 12 s | 72 Hz | 4 s |
| `rain` | 8 s | 1800 Hz | 0.18 s |
| `storm_wind` | 10 s | 240 Hz | 2.4 s |

Hava presetlerinde süre aralığı 0.05 ile 30 saniye arasındadır. Sönüm aralığı
0.01 ile 30 saniye arasındadır. `brightness`, `gain`, `seed` ve `frequency_hz`
mevcut anlamını ve doğrulama aralığını korur. Diğer sentez presetleri mevcut
limitlerini korur. Hava tarifleri ölçülmüş meteorolojik akustik veya fiziksel
gök gürültüsü olayı iddiası taşımaz.

## Designer akışı

Studio içindeki Sound recipe ve Character alanları aynı katalogdan beslenir.
`design_catalogue` tam tarifleri, `synth_presets` Character listesini döndürür.
UI tarafında `AudioSoundDesignerUI.cpp` bu iki servisi çağırır. Hava presetleri
aynı `design_render` doğrulamasından geçer.

Örnek Python kullanımı

```python
import rt

for preset in rt.audio.synth_presets()["presets"]:
    print(preset["id"], preset.get("duration_seconds", 2), preset["decay_seconds"])

recipe = {
    "mode": "synth",
    "preset": "thunder",
    "duration_seconds": 12.0,
    "frequency_hz": 72.0,
    "decay_seconds": 4.0,
    "brightness": 0.55,
    "gain": 0.5,
    "seed": 17,
}
rendered = rt.audio.design_render(recipe=recipe)
```

WAV üretimi için mevcut `audio.synth_generate` ve katalog sorgusu kullanılabilir.
`path` mutlak ve yeni bir WAV yolu olmalıdır.

```python
presets = rt.audio.synth_presets()
report = rt.audio.synth_generate(
    path=r"E:\temp\thunder.wav",
    preset="thunder",
    duration_seconds=12.0,
    frequency_hz=72.0,
    decay_seconds=4.0,
    brightness=0.55,
    gain=0.5,
    seed=17,
)
```

IPC karşılığı aynı alanları `audio.synth_presets`, `audio.synth_generate` ve
`audio.design_render` çağrılarına taşır.

```python
client.call("audio.synth_presets")
client.call("audio.synth_generate", path=str(output), preset="rain",
            duration_seconds=8.0, frequency_hz=1800.0,
            decay_seconds=0.18, brightness=0.6, gain=0.45, seed=3)
client.call("audio.design_render", recipe={
    "mode": "synth", "preset": "storm_wind", "duration_seconds": 10.0,
    "frequency_hz": 240.0, "decay_seconds": 2.4, "brightness": 0.5,
    "gain": 0.5, "seed": 9})
```

## Doğrulama ve taşıma

Bilinmeyen preset, sonsuz veya aralık dışı sayı, eksik mutlak WAV yolu, mevcut
hedef dosya ve 30 saniyeyi aşan süre ya da sönüm atomik hata vermelidir. Hata
mevcut tarif veya asset durumunu değiştirmemelidir. WAV yayınlama mevcut Windows
geçici dosya ve no-replace taşıma yolunu kullanır.

Android Player mevcut RTP ses dosyalarını kullanır. Yeni ses üretmek için
Windows'ta Designer üzerinden WAV hazırlayıp proje ile paketleyin.

## RoadValley

RoadValley'de 2450 metreden yakın tüm olaylarda 01–06 ve 13–15,
diğerlerinde 07–12 ve 16–18 kullanılır. Yakın kayıtlarda gerçek fırtına
kaydının ilk 0,89 saniyesi, sentezlenmiş şakırdama ve yaygın yankıyla
birleşir. Kesitin hızı ve şakırdamanın dağılımı kayda göre değişir.
14 numaralı kayıt B dinleme örneğini temel alır. Yakın bulut içi şimşeklerde oynatma
hızı ayrıca 0,92 ile çarpılır. Sesin gecikmesi ve zayıflaması gerçek
mesafeye bağlı kalır.

Elle üretilen olaylarda `in_cloud` isteğe bağlı bir boolean alandır. Varsayılan
`false` eski mesafe kuralını korur. Başka türler `audio_error` döndürür.
Python çağrısı `rt.audio.thunder_event(key="test/cloud", position=[0, 1200, 0], in_cloud=True)`
ve IPC çağrısı `client.call("audio.thunder_event", key="test/cloud", position=[0, 1200, 0], in_cloud=True)`
aynı seçim yolunu kullanır. İki liste bağımsız karışır. Her dokuz
seçimde grubun bütün kayıtları bir kez kullanılır. Yeni turun ilk kaydı önceki
turun son kaydından farklıdır. Bu kural sıraya alınan olaylar içindir.
Ses bütçesi nedeniyle atlanan bir olay yine de sırasını tüketir.

Sesin varış zamanı mesafe ve yayılma hızına bağlıdır. Daha sonra oluşan
yakın bir olay daha erken duyulabilir. Bu durumda henüz çalmayan aynı gruptaki
kayıtlar varış sırasına yeniden dağıtılır. `thunder_event` yanıtındaki
`asset_id` o andaki seçimdir. Son durumu `audio.status` içindeki
`thunder_runtime.pending` ve `thunder_voices` üzerinden izleyin.

Yerel sahne klasörü Git dışında tutulur. Yeniden oluşturulmuş, kapalı
RoadValley kopyasında `python -B scripts/son_sinyal/bind_valley_thunder.py`
ile sesleri yeniden bağlayabilirsiniz. Bu komut yakın ve uzak listeleri
değiştirir, eski sesleri silmez. `python -B scripts/test/check_roadvalley_thunder.py`
ile dosyaları ve grup eşleşmelerini doğrulayın.

## Test kontrol listesi

- Studio x64 Release içinde oynatma durmuşken ayrı bir RoadValley kopyasında
  harici terminalden `python -B scripts/test/rt_test_thunder_rotation.py`
  çalıştırın. Test ses kuyruğunu temizler, ayarları geri yükler.
- `python -B scripts/test/rt_test_audio_synthesis_ipc.py --output-dir .`
  ile toplam 11 karakteri ve üç hava tarifini sınayın.
- Designer Character ve Sound recipe listelerinde her üç sesi dar ve geniş
  panelde, desteklenen ölçeklerde fare ve klavye ile seçin. Önizlemeyi
  dinleyin, seed değiştirin ve kaydetmeden vazgeçin.
- Sürede 0.05 ve 30 saniye, sönümde 0.01 ve 30 saniye sınırlarını deneyin.
- Aynı tarif ve seed için `design_render` ve `synth_generate` deterministik rapor
  ve sonlu PCM üretir.
- Bilinmeyen preset, 30.001 saniye, 30.001 saniye sönüm ve geçersiz WAV yolu
  reddedilir, mevcut durum değişmez.
- WAV üretimi Windows geçici dosya yayınlama ve tekrar eden hedef dosya reddi
  kabulünü geçer.
- Player'da RoadValley'yi açın. Sesler arası geçişi ve gecikmeyi dinleyin.
  Android paketinde aynı 18 WAV'ın bulunduğunu ve çaldığını doğrulayın.
