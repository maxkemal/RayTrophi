# KAS-2 ikinci turu — bağımsız son kontrol (KISMİ)

ÖNB-1 güncel topoloji/weights, source ve fiziksel KAT2 muscle archive korunmuş. Yeni local nested support yönleri, fiziksel cap ve outward gerçek temas araması; eski accepted shape all archived. Final 4 poz NPZ ayrı klasör, kullanıcıya kabul değil. Aynı yeni baseline ilk→son sonuç:

| Poz | Kasa giriş ilk→son | P99 mm ilk→son | Final vertex+centroid kemik mm | Strain P95 % | Yağ hata % | Çözüm s |
|---|---:|---:|---:|---:|---:|---:|
| rest | 1039→608 | 6.85→7.14 | 5.86 | 0.54 | 0.01434 | 15.84 |
| walk | 1221→745 | 6.77→7.18 | 5.23 | 17.24 | 0.00098 | 17.08 |
| gallop | 1301→798 | 11.96→12.30 | 4.24 | 24.24 | 0.01032 | 16.63 |
| graze | 1450→966 | 7.40→7.83 | 58.69 | 40.18 | 0.00075 | 16.74 |

Gerçek P99 hedefi ≤2mm, kemik ≤3mm, gerilme ≤%30. İlk iki kapı 4/4 FAIL; graze strain de FAIL, süre hedefi aşılır. Graze güncel AT-1 min-head f163 (eski f75 değil), yeni base actual cranium 64,81mm, final 58,69; baş/rest referans ağırlıkları neck.3 ağırlıklı, aynı 20mm cap ile kalıntı fiziksel olarak giderilemedi. Bu önceki graze ile birebir poz değildir. Ters ve sharp/fat residual raporlanır, eşikler değiştirilmedi. Bağımsız ara tekrar son float32 mesh `skin_contact.audit` count/P99 608/7,1403;745/7,1758;798/12,2972;966/7,8305; hepsi ölçüm JSON ile aynı. NPZ base/triangles exact ÖNB1, göz 3824 köşesi e0/e1 delta0, max4 ağırlık, sum error 3,33e−16. Son rest e0/e1 değişimi medyan 0,0071/0,0063mm, P95 0,077/0,113mm, yerel max20mm.

Sekiz gerçek bound/unbound PNG ve final viewer screenshot `docs/dev/.captures/kas2b_round2_review/`. Graze pozunda baş/omuz belirgin kıvrımlar, yürüyüşte dirsek arkasında yerel koyu kıvrım. Tam kabul değil. `horse_live_viewer.py/html` 25 klip, 85,2 MB, son gerçek dinlenme uçları + mevcut ÖNB dinamik basis, 4 bacak q ile eski belly kapalı; WebGL headless PASS, `final_viewer_walk.png`. Runtime pose-by-pose solve değil, sadece iki offline endpoint taşıma; sorunlu graze game bake motor kabulü değildir. Kullanıcının son üç paketi teslim edildi. DUR.
