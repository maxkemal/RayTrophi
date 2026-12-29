# VOL-1 · Gerçek hacim shader’ı ile tek kütüphane ölçümü

> **Durum:** AKTİF — 2026-12-29 ölçüldü: tek hacim 459 sn, vol1 463, sis 428, yüzey 31; suçlu sis yolu, boyut küçültmek etkisiz

## Ölçüm komutları

Depo kökünde x64 Visual Studio Developer Prompt kullanın. Her işlem bir adet
prosedürel hit grubu derler. Studio açılmaz. Kesişim shader’ı girdiyle aynı
dizindeki `volume_intersection.spv` dosyasıdır. Gerekirse `--rint <yol>` ile seçin.

```bat
set "VOLDIR=RayTrophiStudio\source\shaders"
set "BENCH=%TEMP%\rt_claude_vol1"
if not exist "%BENCH%" mkdir "%BENCH%"
python -B tests\rt_pipeline\verify_volume_candidate.py
cl /nologo /std:c++20 /EHsc /W4 /I"%VULKAN_SDK%\Include" tests\rt_volume_library_bench.cpp /Fo"%BENCH%\vol.obj" /Fe"%BENCH%\vol.exe" /link /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib
set "__GL_SHADER_DISK_CACHE=0"
"%BENCH%\vol.exe" "%VOLDIR%\volume_closesthit.spv"
"%BENCH%\vol.exe" "%VOLDIR%\volume_closesthit_vol1.spv"
```

Her çalıştırmada GPU ve sürücü numarasını kaydedin. `library_s` yalnızca
`vkCreateRayTracingPipelinesKHR` çağrısının duvar saati süresidir. Pipeline cache
ve deferred operation boş, son bağlama yok. Sürücü iç önbelleği uygulamadan bağımsız
olabilir. NVIDIA ortam değişkeni bütün sürücülerde soğuk çalışmayı garanti etmez.
Sıralamayı tersine çevirip tekrar edin. Anormal derecede hızlı isabetleri soğuk
sonuç olarak raporlamayın. `feedback_flags` bit 0 geçerliyse `driver_ns` okunabilir.
Studio paralel derleme kullandığından 337 sn ile kıyaslamadan önce araçtaki
referans süreyi ölçün. Test sonrası yalnız üretilen vol.obj ve vol.exe'yi kaldırın.

## Birinci aday

`powershell -NoProfile -File scripts\dev\Compile-VolumeCandidate.ps1` aynı SDK ile
üretim referansını geçici dizinde yeniden oluşturur. Özet eşleşirse sınırlı
ölü kod ve yerel yükleme/saklama temizliği, hata ayıklama bilgisini kaldırma ve
kimlik sıkıştırma uygular. Genel -Os/-O veya Modular yolu kullanılmaz.

| Ölçüt | Referans | VOL-1 |
|---|---:|---:|
| Bayt | 1.120.396 | 843.360 |
| Set 0 bağlaması | 18 | 18 |
| Fonksiyon / çağrı | 377 / 1.241 | 377 / 1.241 |
| Döngü / trace | 98 / 7 | 98 / 7 |

Yalnız kaynakta ayrı adla saklanır. `spirv-val` ve yapısal testler geçti.
Boyut azalması derleme hızını veya aynı görüntüyü kanıtlamaz. Kabul için önce
≤90 sn, ardından aynı kamera, seed ve örnek sayısında bit düzeyinde aynı ham
görüntü ve RT süresinde en çok %2 artış aranır. Hacim yürüyüşü ve ayrı
fog/SurfaceSDF kütüphaneleri ilk ölçüme göre değerlendirilecek.
