# BAP09 L3 — Gerçek veri formatı ve Tablo 2 tekrarı

> **Tüm sonuçlar sentetik veridir; gerçek araç verisi değildir.** Simülatör araç fiziğini, firmware'deki PID'i ve CAN nicemlemesini taklit eder. Arıza modelleri ve parametreleri bu çalışma için seçilmiş varsayımlardır.

## 1. Gerçek veri formatı (`katot_arka_aks_idf` firmware'inden)

Elde yalnızca **arka aks / motor sürücü kartının** kodu var. N1–N6, BMS, ROS2 köprüsü ve DBC henüz yok.

| | Başvuruda | Kodda |
|---|---|---|
| CAN hızı | 500 kbps | **250 kbit/s** (MCP2515, 8 MHz, CNF1=0x80) |
| Örnekleme | 10 Hz | **20 Hz** (0x21A, 50 ms kontrol döngüsü) |
| Sinyal | ~30 analog | 2 mesaj; anlamlı analog yalnız `steering_value` (8 bit komut), `steering_pot` (8 bit), `vel` (2 m/s adım) + UART'ta `rpm` |
| Akım / gerilim / sıcaklık | var | alanlar tanımlı ama **hiç doldurulmuyor** (hep 0) |

### 0x21A ARKA_AKS_DURUM — arka aks → hat, DLC 6, 20 Hz

| Bayt.bit | Sinyal | Bit | Anlam | Dolu mu |
|---|---|---|---|---|
| 0.0–1 | car_mode | 2 | 0 kumanda, 1 pedal, 2 PID | evet |
| 0.2 | gear | 1 | vites | evet |
| 0.3 | brake | 1 | fren lambası | evet |
| 0.4 | headlight | 1 | far | evet |
| 0.5 / 0.6 | left/right_signal | 1+1 | sinyaller (mod 2'de hiç set edilmez) | kısmen |
| 0.7 | underglow | 1 | alt ışık | evet |
| 1 | steering_value | 8 | direksiyon komutu, 127 orta, 0 tam sağ, 255 tam sol | evet |
| 2.0–1 / 2.2–4 / 2.5–7 | battery / amp / volt | 2/3/3 | — | **hayır** |
| 3.0–3 | vel | 4 | ⌊\|v\| m/s⌋ / 2, 15'te doyar | evet |
| 3.4–7 | temp | 4 | — | **hayır** |
| 4.0–3 / 4.4–7 | cpu / gpu | 4+4 | Jetson'dan gelen yük (0–15) | evet |
| 5 | estop | 8 | acil stop | evet |

### 0x7DF KONTROL — ? → arka aks, ≥ 2 bayt
Bayt 0 = package1 (mod/vites/ışık), bayt 1 = `steering_pot`. **Gönderen ve periyot kodda yok** (varsayım: N3, 50 ms).

### UART (CAN dışı) — arka aks → Jetson, 500000 baud, 20 Hz
`{"rpm": <teker rpm, 1 Hz 4. derece LPF, 4 ondalık>, "steer": <steering_pot>}`

### Önerilen ek mesajlar (bu çalışmada tanımlandı, 10 Hz, 8 bayt)
0x301 N1 (5 V rayı, LED akımı, sıcaklık) · 0x302 N2 (gaz konumu, fren komutu, fren konumu, fren akımı, sıcaklık) · 0x303 N3 (komut açısı, konum açısı, motor akımı, motor sıcaklığı) · 0x304 N4 (5 V, sıcaklık, CPU yükü) · 0x305 N5 (5 V, LED akımı, röle sıcaklığı) · 0x306 N6 (12 V, 5 V, sıcaklık, döngü süresi) · 0x310 Motor (teker rpm, akım, gerilim, sıcaklık) · 0x320 BMS (paket gerilimi, akım, hücre farkı, sıcaklık). Toplam 30 sinyal. Tam tanım: `sim/signals.py` (`to_dbc()`), standart `.dbc` çıktısı masaüstü uygulamasından ("DBC dışa aktar…") indirilebilir. 250 kbit/s'de hat yükü yaklaşık %5,8 (mevcut iki mesaj dahil, bit doldurma payı %20).

## 2. Yöntem notları

- **Veri bütçesi başvuruyla aynı:** 4 sa eğitim, 1 sa ayrı ölçekleme verisi, 20 sa yanlış alarm testi (her biri 1 saatlik ayrı oturum, farklı tohum). Her oturumdan önce 20 dk ısınma koşulup atılır; ısıl modellerin başlangıç dengesi yalnızca bu ısınma döneminden hesaplanır (arıza sonrası dönemden bilgi sızıntısı yoktur).
- **Arıza:** F1–F6 × 10 tohum, her koşu 15 dk. Arıza 5. dakikada başlar, 5 dk'da tam şiddete ulaşır, sonra sabit kalır. Gecikme = alarm penceresinin bitişi − arıza başlangıcı.
- **Oturumlar arası doğal değişkenlik:** ortam sıcaklığı 18–32 °C, başlangıç SOC 0,55–0,98, rastgele rota. Başvurudaki sentetik veride bu değişkenlik büyük olasılıkla yoktu; sonuç farkının ana nedeni bu (bkz. 3).
- **L3 hattı** başvurudaki 12 adımın birebir uygulaması (`sim/l3.py`). IF: 200 ağaç, 256 alt örnek. Zarf öznitelikleri: ortalama, std, değişim hızı. Eğitimde sabit kalan sinyaller (hiç doldurulmayan alanlar, mod bitleri) atılır.
- **"Tek IF" için doğru kart** tanımlı değil; parantez içindeki değer en büyük z-sapmalı sinyalin kartıdır.
- **Denenen iki iyileştirme** (başvuruda yok):
  - *Ortam kompanzasyonu:* her sıcaklıktan o anki tüm sıcaklıkların medyanı çıkarılır.
  - *Zarf payı:* [min − 0,25w, maks + 0,25w]; taşma oranı yine ham genişliğe (w) göre hesaplanır.

## 3. Sonuçlar

Ham çıktı: `sim/results/tablo2.csv`, `senaryo_bazli.csv`, `ayrinti.csv` (koşu bazında alarm anı, k*, ilk 3 sinyal, olası neden).

### 3.1 Ana tablo

| Sinyal seti | Yöntem | Tespit | Doğru kart | Yanlış alarm (20 sa) | Gecikme ort / min / maks [s] | İzleme bölgesi |
|---|---|---|---|---|---|---|
| **Başvuru (Tablo 2)** | Kart bazlı IF + zarf | 60/60 | 60/60 | 0 | 40–143 | ~%9 |
| Mevcut (7 sinyal) | Tek IF / Kart IF / Kart IF + zarf / Yalnız zarf | 0/60 · 0/60 · 0/60 · 0/60 | – | 0 · 0 · 3 · 3 | – | %3,1–7,6 |
| Tümü, başvurudaki hâli (37) | Tek IF | 0/60 | (0/60) | 0 | – | %3,5 |
| | Kart bazlı IF | 10/60 | 10/60 | 1 | 35 / 30 / 40 | %18,6 |
| | Kart bazlı IF + zarf | 41/60 | 41/60 | 10 | 127 / 30 / 540 | %49,0 |
| | Yalnız zarf (IF'siz) | 41/60 | 41/60 | 10 | 127 / 30 / 540 | %45,0 |
| + ortam kompanzasyonu | Kart bazlı IF + zarf | 53/60 | 51/60 | 20 | 116 / 30 / 540 | %38,3 |
| **+ ortam komp. + %25 zarf payı** | **Kart bazlı IF + zarf** | **50/60** | **50/60** | **8** | **118 / 30 / 530** | **%24,0** |
| + ortam komp. + %25 zarf payı | Yalnız zarf (IF'siz) | 50/60 | 50/60 | 4 | 118 / 30 / 530 | %1,6 |
| + ortam komp. + %25 pay + 12 sa eğitim | Kart bazlı IF + zarf | 50/60 | 50/60 | 28 | 119 / 30 / 530 | %29,6 |
| **+ ortam komp. + %25 pay + 12 sa eğitim + 3 sa ölçekleme** | **Kart bazlı IF + zarf** | **50/60** | **50/60** | **6** | **119 / 30 / 530** | **%21,4** |
| **+ ortam komp. + %25 pay + 12 sa eğitim + 3 sa ölçekleme** | **Yalnız zarf (IF'siz)** | **50/60** | **50/60** | **1** | **120 / 30 / 530** | **%0,1** |

12 + 3 sa ayarında arıza koşularında erken alarm (arıza başlamadan önce) 0. Senaryo bazında (`Kart bazlı IF + zarf`): F1 10/10 (ort. 348 s), **F2 0/10**, F3 10/10 (34 s), F4 10/10 (99 s), F5 10/10 (58 s), F6 10/10 (58 s); tespit edilen her arızada kart doğru. `Yalnız zarf` birebir aynı 50/60 tespiti ve 50/60 doğru kartı veriyor (yalnız F3 gecikmesi 34 → 37 s), üstelik yanlış alarmı 6 → 1'e ve izleme bölgesini %21,4 → %0,1'e indiriyor. Kaçırılan 10 koşunun hepsi F2.

Süreler (tüm-sinyal, kart bazlı): `Kart bazlı IF + zarf` eğitim 0,7–0,9 s ✔; çıkarım toplu işlemde 0,14 ms/pencere (8 model), tek pencerelik çağrı ~35 ms (scikit-learn çağrı yükü; 10 s'de bir çağrıldığı için sorun değil). `Yalnız zarf` eğitim ~0,01 s, tek pencere ~0,05 ms.

### 3.2 Başvurudaki veri bütçesiyle (4 + 1 sa) en iyi varyant, senaryo bazında (ortam komp. + %25 pay)

| Senaryo | Tespit | Doğru kart | Ort. gecikme |
|---|---|---|---|
| F1 Direksiyon sürtünmesi (N3) | 10/10 | 10/10 | 348 s |
| F2 Fren konum sensörü kayması (N2) | **0/10** | **0/10** | – |
| F3 5 V rayında düşme (N1) | 10/10 | 10/10 | 31 s |
| F4 Röle ısınması (N5) | 10/10 | 10/10 | 96 s |
| F5 Gaz pedalı aralıklı hata (N2) | 10/10 | 10/10 | 58 s |
| F6 Hücre dengesizliği (BMS) | 10/10 | 10/10 | 56 s |

### 3.3 Farkların nedenleri

1. **Mevcut CAN verisiyle hiçbir şey görülemiyor (0/60).** F1–F6'nın belirtileri (akım, ray gerilimi, sıcaklık, fren konumu, hücre farkı) mevcut mesajlarda yok. F1'de direksiyon zaman sabiti uzadığı için `steering_value` (komut) ile `steering_pot` (konum) arasındaki fark artsa da L3 sinyalleri ayrı ayrı özetlediği için bu komut–konum artığını görmez. Bu hem veri hattının hem de L2/L3 katman ayrımının sınırıdır.
2. **Tek IF ve zarfsız kart bazlı IF zayıf.** Bu başvurudaki bulguyla uyumlu (1/60 → burada 0/60 ve 10–12/60). Kart bazlı IF yalnız F3'ü (10/10) ve kısmen F4'ü (2/10) buluyor; ray gerilimi çok dar bir aralıkta yaşadığı için 0,55 V'luk düşüş IF için de belirgin. Diğer arızalarda değer eğitim aralığının dışına çıkınca IF skoru doyuyor; başvurudaki "neden zarf" gerekçesi sentetikte de doğrulanıyor.
3. **Ablation bulgusu — F1–F6'da yükü IF değil zarf taşıyor (`Yalnız zarf` vs `Kart bazlı IF + zarf`).**
   - 12 + 3 sa ayarında `Yalnız zarf` (IF'siz) 50/60 tespit ve 50/60 doğru kartla `Kart bazlı IF + zarf`'a eşit başarı verirken yanlış alarmı **6 → 1**'e, izleme bölgesini **%21,4 → %0,1**'e, tek pencere süresini **35 ms → 0,05 ms**'ye indiriyor.
   - Bunun iki nedeni var: (i) F1, F3, F4, F5, F6'nın tümü tek-sinyalli zarf dışına taşan arızalardır; (ii) 8 kartın her biri kendi `p99`'unu 0,35'e eşleyip `max_k s_k` alındığından çoklu karşılaştırma etkisi (`1 - 0,99^8 ≈ %7,7` taban + ısıl oturum kayması) normal sürüşte IF kaynaklı %21,3 izleme bölgesi ve 5 ekstra yanlış alarm üretir.
   - IF'in gerçek katma değeri **zarf içinde kalan çok-sinyalli korelasyon bozulmalarındadır** (ör. sinyallerin tek tek normal aralıkta kalıp birlikte olanaksız bir kombinasyon vermesi). Bu senaryolar için IF korunacaksa, kart sayısına göre daha sıkı ölçekleme yüzdeliği (ör. `p99,5` / `p99,8`) kullanılmalıdır.
4. **Zarf yanlış alarm üretiyor (başvuruda 0, burada 1–20).** Zarf "eğitimde görülen kesin [min, maks]" olduğu için oturumdan oturuma değişen yavaş durumlarda (ortam ve batarya sıcaklığı, SOC) 4 saatlik veri aralığı tam kapsamıyor. Ortam kompanzasyonu ve %25 pay `Yalnız zarf` yanlış alarmını 10'dan 4'e (12 sa eğitimde 1'e) indiriyor.
5. **12 saat eğitim tek başına IF yanlış alarmını artırdı (8 → 28); ölçekleme 3 saate çıkınca 6'ya düştü.**
   - Ölçeklemede payda p99 − medyan. Eğitim büyüyünce IF skorları sıkışıyor ve bu aralık daralıyor; tek oturumun p99'u test oturumlarının alt ucunda kalabiliyor.
   - Ölçekleme 3 ayrı oturumdan yapılınca: 50/60 tespit, 50/60 doğru kart, `Kart bazlı IF + zarf`'ta **20 saatte 6** (IF olmadan `Yalnız zarf`'ta **1**) yanlış alarm.
   - Yani IF kullanılıyorsa ölçekleme verisi eğitim verisi kadar önemli ve tek oturumdan alınmamalı.
6. **F2 (fren sensörü kayması) ve F5 (gaz pedalı) katman/mod sınırları.**
   - F2 kayması +%12; frenleme sırasında konumun normal aralığı (0–40 %) bunu örtüyor. Arıza yalnızca "komut 0 iken konum > 0" ilişkisinde görünür. Sinyal başına öznitelik çıkaran IF + zarf bu ilişkiyi yakalayamıyor; bu **L2'nin (komut–ölçüm artığı) işi**.
   - F5'in 10/10 yakalanması, aracın bu deneyde yalnızca Mod 2'de (otonom/PID; gaz pedalı hep boş ≈ 0) sürülmesine dayanır. Mod 1 (manuel pedal) verisi eğitime girerse gaz pedalı 0–100 % aralığına yayılacağından F5 de F2 gibi tek-sinyalli zarfın içinde gizlenecektir.
7. **Gecikme aralığı daha geniş (30–530 s).** F1, rampanın sonuna doğru (≈5 dk) yakalanıyor. F3/F5/F6 30–60 s'de yakalanıyor.
8. **F1 yalnızca direksiyon hareket ederken görünür; alarm kendiliğinden sönebiliyor.**
   - Arıza tam şiddetteyken N3 skoru ile pencere içindeki direksiyon komutu değişim hızı arasındaki korelasyon 0,78 (10 tohum, 250 pencere).
   - En sakin çeyrekte (< 0,42 °/s, düz yol) ortalama skor 0,36 ve pencerelerin yalnız %6'sı 0,65'i aşıyor. En hareketli çeyrekte (> 0,98 °/s) bu değerler 0,91 ve %98.
   - Mevcut doğrulama kuralı (eşik altında sayaç sıfırlanır) bu yüzden arıza sürerken alarmı düşürebiliyor (bkz. T7).
   - Öneri 1: alarm **kilitlensin**. Ya sürücü veya servis onayıyla ya da uzun süre (ör. 30 dk) normal kalınca sıfırlansın. Yavaş arızalar kendiliğinden düzelmez.
   - Öneri 2: kart skoru, o kartın **uyarıldığı** pencerelerde değerlendirilsin. Örneğin N3 skoru yalnız direksiyon hareketi belirli bir eşiğin üstündeyken sayaca yazılsın.
   - **Öneri 1 uygulandı ve ölçüldü** (`L3Config.latch_clear`, arayüzde "Alarm kilidi"). 12 + 3 sa ayarına 30 dk kilit eklenince:
     - Tespit, doğru kart ve gecikme değişmiyor (50/60, 50/60, ort. 119–120 s).
     - Tespit edilen 50 koşuda, arıza tam şiddetteyken alarmın açık olduğu süre ≈ %86'dan ≈ %98'e çıkıyor. Tabloda %71,4 → %81,4 görünüyor; bu değerler tespit edilemeyen F2 koşularını 0 sayıyor.
     - Bedeli: yanlış alarmlar da kilitleniyor. Normal sürüşte alarmın açık olduğu süre `Kart bazlı IF + zarf`'ta %0,10'dan %13,37'ye (4 ayrı kilitlenen yanlış alarm), `Yalnız zarf`'ta %0,03'ten %2,38'e (1 yanlış alarm) çıkıyor.
     - Kilit süresi, bu iki değer arasındaki bir tercih. Sürücü onayıyla sıfırlama bu bedeli azaltır. Canlı akışta (`OnlineL3`) kilit açıkken skor düşse bile alarmı tetikleyen kart, sinyal sıralaması ve olası neden ekranda korunur.
   - Öneri 2 (yalnız uyarılmış pencerelerde değerlendirme) uygulandı (`L3Config.gates`, kart başına sayaç) ama **kazanç yok**:
     - N3 kapısı (direksiyon komutu değişim hızı ≥ eğitimin %25 / %50'si) ile F1 gecikmesi değişmedi.
     - Tespit, doğru kart ve yanlış alarm değişmedi.
     - Neden: F1'i geciktiren, sayacın düz yolda sıfırlanması değil, skorun rampanın sonuna kadar 0,65'e ulaşmaması.
     - Varsayılan kapalı bırakıldı.

## 4. Başvuru metninde güncellenmesi gerekenler

1. **CAN hızı:** 500 kbps → 250 kbit/s (ya da firmware'in 500'e geçirileceği yazılmalı; tüm düğümler birlikte değişmeli).
2. **Örnekleme:** "10 Hz" → mevcut durum mesajı 20 Hz; L3 10 Hz'e yeniden örnekliyor.
3. **Veri kaynağı:** "~30 sinyal" bugün mevcut değil. Mevcut trafikte yalnız mod/ışık bayrakları, direksiyon komutu/potu ve kaba hız var. Akım/gerilim/sıcaklık alanları (`data4`, `temp`) doldurulmuyor. Metin "proje kapsamında kartlara eklenecek ölçümler" olarak düzeltilmeli ve önerilen mesaj seti (Bölüm 1) iş paketine konmalı.
4. **Tablo 2:** 60/60 tespit / 0 yanlış alarm, oturumlar arası değişkenlik (ortam, SOC, rota) içeren sentetik veride tekrarlanamadı. Önerilen ifade: "ortam kompanzasyonu, ±%25 zarf payı, 12 saat eğitim ve 3 oturumluk ölçekleme verisiyle 6 senaryoda 50/60 tespit, 50/60 doğru kart (`Kart bazlı IF + zarf` 20 saatte 6, `Yalnız zarf` 1 yanlış alarm); fren sensörü kayması (F2) L3'te değil L2'de yakalanmalıdır." Veri bütçesi buna göre güncellenmeli: 4+1 sa yerine en az 12 sa eğitim + 3 ayrı oturum ölçekleme.
5. **Zarf tanımı ve IF rolü:** "eğitimde görülen [min, maks]" yerine **paylı zarf + sıcaklıklar için ortam kompanzasyonu** yazılmalı. Tek-sinyalli arızalarda zarfın baskın olduğu, IF'in çok-sinyalli (zarf içi) korelasyon bozulmaları için tutulduğu ve 8 kartta `max_k` etkisine karşı ölçekleme yüzdeliğinin (p99 yerine p99,5+) sıkılaştırılabileceği belirtilmeli.
6. **Ölçekleme:** p99 tek bir 1 saatlik oturumdan değil, farklı günlerden en az 3 oturumdan hesaplanmalı. Ölçüldü: 12 sa eğitimde IF yanlış alarmı 28 → 6 (bkz. 3.3/5).
7. **Gecikme:** "40–143 s" → senaryoya göre 30–530 s; yavaş mekanik arızalar (F1) rampanın sonunda yakalanıyor.
8. **Katman ayrımı ve sürüş modu:** F2 (fren) ve mevcut CAN'daki direksiyon takip hatası gibi komut–ölçüm ilişkilerinde L2'nin rolü açıkça yazılmalı; F5'in yalnız Mod 2 (otonom) varsayımıyla test edildiği not edilmeli.
9. **Süreler:** "eğitim < 1 s" doğrulandı. "Pencere başına < 0,1 ms" `Yalnız zarf` için 0,05 ms, `Kart bazlı IF + zarf` için toplu işlemde 0,14 ms (8 model), tek çağrıda ~35 ms. 10 s'lik adım için fazlasıyla yeterli.
10. **0x7DF:** gönderen kart ve periyodu belgelenmeli.
11. **Alarm mantığı:** "3 pencere doğrulama" yanına alarmın kilitlenmesi (onayla ya da uzun normal süreyle sıfırlama) eklenmeli. Ölçüldü: 30 dk kilitle, arıza sürerken alarmın açık olduğu süre ≈ %86'dan ≈ %98'e çıkıyor.

## 5. Dosyalar

- `sim/signals.py` — sinyal/mesaj tanımları, kodlama/çözme, hat yükü, standart DBC üretici (`to_dbc`)
- `sim/generate.py` — üreteç (`python sim/generate.py --scenario F1 --seed 3 --csv x.csv --candump x.log`)
- `sim/l3.py` — L3 hattı (`Tek IF`, `Kart bazlı IF`, `Kart bazlı IF + zarf`, `Yalnız zarf`) + canlı akış (`OnlineL3`)
- `sim/experiment.py` — bu tablo (`python sim/experiment.py`, ~2,5 dk)
- `sim/masaustu.py` — **masaüstü uygulaması** (PySide6; DBC dışa aktarma dahil). Proje klasöründeki `L3 Ariza Tespiti.command` dosyasına çift tıklayarak ya da `.venv/bin/python sim/masaustu.py` ile açılır.
- `sim/figures/gorseller.py` — başvuru figürleri T1–T7 (`.venv/bin/python sim/figures/gorseller.py`). T5–T7 kaydedilen en iyi modelden üretilir; T7 gerçek bir F1 simülasyon koşusudur (alarm +330 s, k* = N3, neden: direksiyon akımı artışı).
- `tests/test_sim.py` ve `tests/test_l3.py` — CAN kodlama, DBC, üreteç (ısıl sızıntı kontrolü) ve L3 / `OnlineL3` parite testleri
- `requirements.txt` — Python bağımlılıkları
- `sim/results/` — tablolar (`tablo2.csv`, `senaryo_bazli.csv`, `ayrinti.csv`, `meta.json`) ve 7 varyantın kayıtlı `Kart bazlı IF + zarf` modelleri (arayüzden yüklenebilir)
