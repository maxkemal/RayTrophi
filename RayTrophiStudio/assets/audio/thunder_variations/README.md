# Gök gürültüsü dinleme paketi

[Dinleme sayfasını aç](../../../../docs/dev/thunder_audition/index.html).
Sayfa çevrimdışı çalışır. Yıldızla işaretlediğin sesleri sırayla dinleyebilir ve
seçimini metin dosyası olarak indirebilirsin. Tarayıcı yerel dosyalarda depolamayı
engelliyorsa sayfayı kapatmadan önce listeyi indir.

| Numara | Karakter | Önerilen grup |
| --- | --- | --- |
| 01–03 | Ani çakma | Yakın |
| 04–06 | Yakın yıldırım | Yakın |
| 07–09 | Derin gök gürültüsü | Uzak |
| 10–12 | Uzak fırtına | Uzak |
| 13–15 | Zincirleme şimşek | Yakın |
| 16–18 | Vadi yankısı | Uzak |

Her ses 48 kHz mono PCM16 WAV biçiminde tek seferlik bir olaydır. Sesin
dinleyiciye ulaşma gecikmesi kayda eklenmedi. Bu gecikmeyi motor hesaplıyor.
Bir projedeki yakın ve uzak ses listeleri kendiliğinden değişmez.

## Kaynaklar ve üretim

Saha kaydı [davidhrivnak, Thunder 2](../cc0_storm_thunder/README.md)
ve [SFXMint tarafından üretilmiş yedi ses](../cc0_thunder/README.md) kullanıldı.
Kaynak paketlerdeki CC0 bilgileri ve her dosyanın kullandığı örnekler
`.asset.json` kayıtlarında yer alıyor. Sentez katmanları frekans bantlarına
ayrılmış gürültü, farklı zamanlarda başlayan darbeler ve gecikmeli yansımalardan
oluşuyor. Vadi yankıları tasarlanmış seslerdir. Sahnenin geometrisinden ölçülmedi.

Depo kökünden Python, NumPy ve SciPy ile yeniden üretim ve kontrol

```powershell
python -B scripts/assets/prepare_thunder_variations.py
python -B scripts/test/check_thunder_variations.py
```

Üretim aynı numaralı varyantları, JSON kayıtlarını, dinleme sayfasının dalga
biçimlerini ve kısa önizlemeyi yeniler. Özgün kaynak paketlerini değiştirmez.
