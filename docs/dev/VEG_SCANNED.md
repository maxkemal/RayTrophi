# Taranmış ağaç ölçüleri ve Studio profilleri

Her satırda tarama / mevcut Studio / yeni profil medyanı var. Taramalar A–D,
ayar seçimi 1–4, tablodaki bağımsız doğrulama 11–14 tohumlarını kullanır.
İngiliz meşesi, keçi söğüdü ve Halep çamı doğrudan eşleşir.
Norveç akçaağacına en yakın katalog örneği aynı cinsten Boxelder,
kara kızılağaca karşılık aynı cinsten Red Alder kullanıldı. Bu ikisi yaklaşık
karşılaştırmadır. Varsayılan türler ve kayıtlı projeler değişmez.

Vegetation Studio hazır ayarlarından Scan_ ile başlayan profili seçin.
IPC vegetation.presets ve vegetation.load_preset ile Python
rt.vegetation.load_preset(preset, revision) aynı düzenlenebilir tarifi kullanır.
Geri alma taslak geçmişindedir. Beş JSON dosyasını çalışma zamanı
assets/vegetation/presets dizinine dağıtın. Sürüm ve alan doğrulaması
mevcut readPreset, resolve ve makeRecipe yolundan geçer.

## Yöntem ve sınırlar

- Kabuk iskeletinde en büyük alt ağacı taşıyan kol devam sayıldı. Bağlantıda
  yan kol ile devam yönü arasındaki açı derece cinsinden verildi. Uzunluk ve
  kalınlık oranları ana kola göredir. İncelme son ve ilk ölçülebilir yarıçapın
  oranıdır. Eksik yarıçap örnekleri atlandı. Ucu sıfır konumlu eklemler kesildi,
  köke yanlış bağlanan dallar ancak yakın bir eklem bulunduğunda bağlandı.
- Yaprak uzunluğu, TwoSided yüzlerindeki bağlı parçaların ana eksen açıklığıdır.
  Eğim, yüzey normaliyle düşey arasındaki dar açıdır. Bileşik yaprak, parçalı
  geometri ve iğne demetleri gerçek tek yaprağı temsil etmeyebilir.
  Uç yoğunluğu taramada yaprak taşıyan ağ yerleşimi, üreticide sürgün başına
  sayıdır. Bu iki yoğunluk doğrudan eşdeğer olmadığı için kalibrasyona girmedi.
  Taç oranı yükseklik / genişliktir. Tarama sınırları döndürülmüş yerel kutulardan
  geldiği için dışarıya taşabilir. İlk dal yüksekliği tabandan ölçüldü.
- Yükseklik, taç oranı, yaprak uzunluğu ve gövde eğriliği için logaritmik oran
  hatası küçültüldü. İlk sıra sayısı, başlangıcı ve uç kalınlığı aynı türün
  tarama medyanından alındı. Parametreler Studio'nun sınırlarında tutuldu.
  Tekil türlerde kötüleşen ölçüler de tabloda bırakıldı.
- PttMaps.cpp zaten kalıp, damar, renk dalgalanması ve lekeyi yükseklik ve
  pürüzlülüğe işliyor. leaf_paint.py içindeki taranmış kalıbın kopyalanması
  gerekmedi. Hiçbir tarama ağı çıktıya alınmadı.

## Tekrar

Python 3.10, numpy, scipy ve usd-core ile scripts/veg/measure_scanned_trees.py
TREE_PACK scans.json çalıştırın. Bağımsız ölçüm programı için
scripts/veg/measure_generated_trees.cpp ile PttBark, PttCurve, PttGrow, PttNoise,
PttLeaves, PttMaps, PttWood ve Recipe çeviri birimlerini C++20, /O2, /arch:AVX2,
 /fp:precise ve source/include ile kullanın. fit_scanned_profiles.py gen.exe
scans.json fit.json ölçüleri yeniden üretir. İki çıktının scans ve generated
bölümleri scanned_tree_measurements.json içinde birleştirildi.

## English Oak

|Ölçü|Tarama|Önce|Sonra|
|---|---:|---:|---:|
|height_m|14.22|10.18|14.31|
|crown_ratio|2.01|0.5904|1.853|
|leaf_length_m|0.07586|0.1699|0.07588|
|leaf_tilt_deg|56.08|38.66|40.19|
|leaves_per_tip|102.3|25.31|34.18|
|first_branch_height_m|2.793|2.094|2.781|
|trunk_curvature_deg_per_m|45.25|17.33|19.51|

|Sıra|Adet|Açı °|Uzunluk oranı|Kalınlık oranı|İncelme|
|---|---|---|---|---|---|
|1|21 / 21 / 21|45.01 / 68.23 / 45.67|0.1178 / 0.48 / 0.1411|0.6007 / 0.7519 / 0.7365|0.2324 / 0.02109 / 0.2324|
|2|81.5 / 168 / 168|48.41 / 48.81 / 35.06|0.2288 / 0.3892 / 0.2289|0.731 / 0.9 / 0.7502|0.533 / 0.02109 / 0.2324|
|3|73.5 / 1512 / 1909|51.11 / 59.49 / 52.95|0.2502 / 0.5249 / 0.8272|0.7675 / 0.5433 / 0.2978|0.7535 / 0.027 / 0.2974|
|4|45 / — / —|42.36 / — / —|0.2884 / — / —|0.8084 / — / —|0.9175 / — / —|
|5|6 / — / —|41.9 / — / —|0.3995 / — / —|1.034 / — / —|0.9941 / — / —|

## Boxelder

|Ölçü|Tarama|Önce|Sonra|
|---|---:|---:|---:|
|height_m|10.26|12.59|9.905|
|crown_ratio|1.483|0.6231|1.396|
|leaf_length_m|0.2486|0.4288|0.247|
|leaf_tilt_deg|49.32|37.95|39.6|
|leaves_per_tip|19.21|21.6|18.49|
|first_branch_height_m|2.302|1.548|1.845|
|trunk_curvature_deg_per_m|33.18|12.1|30.7|

|Sıra|Adet|Açı °|Uzunluk oranı|Kalınlık oranı|İncelme|
|---|---|---|---|---|---|
|1|15.5 / 14 / 16|35.57 / 36.9 / 36.72|0.1166 / 0.6963 / 0.4119|0.6828 / 0.6735 / 0.7318|0.4408 / 0.02109 / 0.3906|
|2|18.5 / 112 / 128|45.1 / 45.7 / 34.04|0.2266 / 0.3765 / 0.2667|0.8425 / 0.8816 / 0.5733|0.6188 / 0.02109 / 0.3906|
|3|4 / 672 / 768|38.66 / 69.31 / 76.2|0.2932 / 0.5062 / 0.5739|0.8382 / 0.5164 / 0.2613|0.7625 / 0.027 / 0.5|
|4|1 / — / —|27.88 / — / —|0.3334 / — / —|0.6104 / — / —|— / — / —|

## Red Alder

|Ölçü|Tarama|Önce|Sonra|
|---|---:|---:|---:|
|height_m|15.47|23.96|15.4|
|crown_ratio|1.498|0.9191|1.445|
|leaf_length_m|0.02114|0.5056|0.09242|
|leaf_tilt_deg|62.78|38.25|38.79|
|leaves_per_tip|75.74|19.72|13.95|
|first_branch_height_m|1.629|7.094|1.603|
|trunk_curvature_deg_per_m|16.89|1.212|13.24|

|Sıra|Adet|Açı °|Uzunluk oranı|Kalınlık oranı|İncelme|
|---|---|---|---|---|---|
|1|30 / 19 / 30|67.1 / 48.7 / 41.34|0.1898 / 0.2686 / 0.1736|0.4721 / 0.7627 / 0.6405|0.1966 / 0.02109 / 0.1966|
|2|153 / 152 / 240|62.38 / 47.94 / 38.13|0.3453 / 0.3733 / 0.2848|0.9464 / 0.882 / 0.7026|0.5864 / 0.02109 / 0.1966|
|3|64.5 / 912 / 1440|59.96 / 66.65 / 68.7|0.323 / 0.7073 / 0.7758|0.9472 / 0.5191 / 0.3221|0.7017 / 0.027 / 0.2516|
|4|39 / — / —|59.04 / — / —|0.3472 / — / —|0.8649 / — / —|0.3842 / — / —|

## Goat Willow

|Ölçü|Tarama|Önce|Sonra|
|---|---:|---:|---:|
|height_m|6.124|8.562|6.087|
|crown_ratio|0.9847|0.7391|1.028|
|leaf_length_m|0.09009|0.1732|0.0895|
|leaf_tilt_deg|58.16|39.06|39.36|
|leaves_per_tip|64.01|16.49|12.59|
|first_branch_height_m|0|1.663|0.2623|
|trunk_curvature_deg_per_m|55.92|14.36|41.22|

|Sıra|Adet|Açı °|Uzunluk oranı|Kalınlık oranı|İncelme|
|---|---|---|---|---|---|
|1|19 / 17 / 19|29.89 / 50.84 / 50.75|0.4561 / 0.3826 / 0.274|0.7088 / 0.6956 / 0.6073|0.1209 / 0.02109 / 0.1209|
|2|121 / 119 / 133|23.43 / 48.87 / 48.76|0.1913 / 0.3723 / 0.4034|0.5897 / 0.8843 / 0.7718|0.3505 / 0.02109 / 0.1209|
|3|178 / 714 / 798|24.06 / 70.03 / 70.29|0.2247 / 0.5896 / 0.6637|0.5972 / 0.5274 / 0.3811|0.511 / 0.027 / 0.1547|
|4|114 / — / —|24.06 / — / —|0.2253 / — / —|0.5043 / — / —|0.6284 / — / —|
|5|17 / — / —|22.43 / — / —|0.2491 / — / —|0.5641 / — / —|0.6023 / — / —|

## Aleppo Pine

|Ölçü|Tarama|Önce|Sonra|
|---|---:|---:|---:|
|height_m|13.01|16.97|13.13|
|crown_ratio|0.5206|0.5631|0.5098|
|leaf_length_m|0.1301|0.6342|0.1312|
|leaf_tilt_deg|61.75|38.83|39.47|
|leaves_per_tip|54.34|52.26|42.18|
|first_branch_height_m|4.307|8.712|3.825|
|trunk_curvature_deg_per_m|29.81|6.314|27.24|

|Sıra|Adet|Açı °|Uzunluk oranı|Kalınlık oranı|İncelme|
|---|---|---|---|---|---|
|1|9.5 / 10 / 10|44.32 / 50.27 / 70.68|0.3211 / 0.3691 / 0.4628|0.6773 / 1.47 / 0.8582|0.3092 / 0.02109 / 0.3092|
|2|35.5 / 100 / 100|48.71 / 45.11 / 43.69|0.2369 / 0.3908 / 0.4271|0.8455 / 0.9 / 0.8413|0.6932 / 0.02109 / 0.3092|
|3|35 / 600 / 600|41.61 / 65.22 / 65.22|0.2903 / 0.5195 / 0.4465|0.853 / 0.7031 / 0.3996|0.8237 / 0.027 / 0.3957|
|4|10.5 / — / —|33.06 / — / —|0.2819 / — / —|1.042 / — / —|0.9558 / — / —|
|5|4.5 / — / —|29.9 / — / —|0.4077 / — / —|0.8017 / — / —|0.6175 / — / —|

## Beş eşleşmede ortalama mutlak logaritmik hata

Yalnız beşinde de pozitif olan ölçüler kullanıldı. Dal ölçüleri ilk sırayı gösterir.

|Ölçü|Önce|Sonra|
|---|---:|---:|
|taper|2.420|0.024|
|trunk_curvature_deg_per_m|1.503|0.312|
|leaf_length_m|1.353|0.299|
|leaves_per_tip|0.851|0.941|
|length_ratio|0.771|0.481|
|crown_ratio|0.589|0.048|
|leaf_tilt_deg|0.398|0.374|
|height_m|0.315|0.012|
|thickness_ratio|0.302|0.194|
|angle_deg|0.286|0.305|
|count|0.144|0.017|
