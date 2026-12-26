# Native OpenUSD 26.08 vs Blender 5.3 pxr

Cold process per file. Time includes stage composition, budget check, geometry decoding and transforms, excluding Studio. Memory is peak process working set. Mesh paths and placements include the trunk. Last column checks all four counts against Blender.

|Variant|ms|peak MiB|Meshes|Placements|Triangles|If expanded|Match|
|---|---:|---:|---:|---:|---:|---:|---|
|Shrub_Beach_Rose_01_A|715|195.1|7|307|1094887|36912989|yes|
|Shrub_Beach_Rose_01_B|740|173.0|7|181|958777|21864592|yes|
|Shrub_Beach_Rose_01_C|992|266.5|10|166|1603640|26012086|yes|
|Shrub_Beach_Rose_01_D|548|155.2|7|129|854404|15100570|yes|
|Shrub_Greasewood_01_A|191|100.6|12|3942|225075|25191506|yes|
|Shrub_Greasewood_01_B|139|72.3|12|1535|178771|9709791|yes|
|Shrub_Greasewood_01_C|115|51.8|12|902|135007|5620714|yes|
|Shrub_Greasewood_01_D|74|44.5|8|236|84860|1709525|yes|
|Tree_Aleppo_Pine_01_A|251|93.8|12|73224|243678|355141118|yes|
|Tree_Aleppo_Pine_01_B|134|54.9|11|50033|90576|242627850|yes|
|Tree_Aleppo_Pine_01_C|100|46.8|12|36129|61068|174945908|yes|
|Tree_Aleppo_Pine_01_D|104|48.0|12|27477|71056|133127720|yes|
|Tree_Baltic_Pine_01_A|3032|565.7|11|551|4125883|238507388|yes|
|Tree_Baltic_Pine_01_B|2439|516.1|6|374|3537696|173054826|yes|
|Tree_Baltic_Pine_01_C|977|269.2|4|508|1405188|220890657|yes|
|Tree_Baltic_Pine_01_D|2510|512.6|6|584|3492770|259540428|yes|
|Tree_Black_Alder_01_A|637|173.3|4|2964|905771|756301411|yes|
|Tree_Black_Alder_01_B|600|159.7|4|671|848704|169910057|yes|
|Tree_Black_Alder_01_C|557|154.6|4|325|802759|81970134|yes|
|Tree_Black_Alder_01_D|671|171.8|4|1821|903503|464259991|yes|
|Tree_English_Oak_Forest_01_A|860|260.4|9|346|1188823|14220792|yes|
|Tree_English_Oak_Forest_01_B|633|215.2|11|682|860505|21604470|yes|
|Tree_English_Oak_Forest_01_C|780|252.0|10|506|1140127|16607056|yes|
|Tree_English_Oak_Forest_01_D|912|259.8|12|189|1143983|3680767|yes|
|Tree_Giant_Bamboo_01_A|64|39.4|6|199|58741|1221141|yes|
|Tree_Giant_Bamboo_01_B|98|40.1|6|215|59821|1316329|yes|
|Tree_Giant_Bamboo_01_C|114|42.3|6|142|75835|1431595|yes|
|Tree_Giant_Bamboo_01_D|116|43.0|6|185|77363|1827392|yes|
|Tree_Goat_Willow_01_A|1414|247.8|34|2374|1427029|22633212|yes|
|Tree_Goat_Willow_01_B|1068|172.1|34|1330|948373|12459313|yes|
|Tree_Goat_Willow_01_C|802|174.3|18|935|699919|6589701|yes|
|Tree_Goat_Willow_01_D|734|171.2|18|568|705673|3974077|yes|
|Tree_Norway_Maple_01_A|225|66.6|8|157|232894|5899916|yes|
|Tree_Norway_Maple_01_B|243|66.4|9|199|228751|6573661|yes|
|Tree_Norway_Maple_01_C|63|40.2|5|469|39117|269826|yes|
|Tree_Norway_Maple_01_D|42|29.3|4|63|6939|55345|yes|
|Tree_Yoshino_Cherry_01_A|1862|286.6|8|1182|2012005|233846683|yes|
|Tree_Yoshino_Cherry_01_B|1983|279.5|8|788|1962083|108173503|yes|
|Tree_Yoshino_Cherry_01_C|257|68.3|4|619|229442|39762672|yes|
|Tree_Yoshino_Cherry_01_D|243|67.8|4|147|222930|8084647|yes|
