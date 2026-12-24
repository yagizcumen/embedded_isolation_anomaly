# embedded_isolation_anomaly

**CAN veri yolu üzerinden kart bazlı Isolation Forest + öğrenilmiş zarf ile araç içi arıza tespiti (L3 katmanı)**

Bu depo, KTÜ BAP09 projesi *"Yapay Zekâ Destekli Dağıtık Mimarili Araç Kontrol Birimi"* için geliştirilen L3 arıza tespit hattının simülatörünü, deney düzeneğini ve masaüstü uygulamasını içerir. Hedef araç, Katot Team'in elektrikli otonom aracıdır.

> ⚠️ **Buradaki tüm sonuçlar sentetik veriye dayanır, gerçek araç verisi değildir.** Simülatör aracın fiziğini, firmware'deki PID'i ve CAN nicemlemesini taklit eder. Arıza modelleri ve parametreleri bu çalışma için seçilmiş varsayımlardır.

<p align="center">
  <img src="sim/figures/T6_L3_mimari_kart_bazli.png" width="900" alt="Kart bazlı L3 mimarisi">
</p>

---

## İçindekiler

- [Ne yapıyor?](#ne-yapıyor)
- [Yöntem](#yöntem)
- [Öne çıkan sonuçlar](#öne-çıkan-sonuçlar)
- [Kurulum](#kurulum)
- [Kullanım](#kullanım)
- [Depo yapısı](#depo-yapısı)
- [CAN veri formatı](#can-veri-formatı)
- [Sınırlar ve açık noktalar](#sınırlar-ve-açık-noktalar)

---

## Ne yapıyor?

Araçtaki arıza tespiti üç katmandan oluşur:

| Katman | Nerede çalışır | Ne yakalar | Tepki süresi |
|---|---|---|---|
| **L1** Kural tabanlı | Kartların gömülü yazılımı | Heartbeat kaybı, CAN zaman aşımı, Hall çapraz kontrolü, akım limiti | ms |
| **L2** Model tabanlı artık | Kartların gömülü yazılımı | Komut ile ölçüm arasındaki fark (direksiyon konum hatası, pedal kanal farkı) | ms |
| **L3** Yapay zekâ | Araç bilgisayarı (yerel, bulut gerekmez) | Yavaş gelişen arızalar: sürtünme, ısınma, ray düşmesi, hücre dengesizliği | ~30–530 s |

Bu depo **L3 katmanıyla** ilgilenir. CAN trafiğinden aracın normal davranışını etiketsiz veriyle öğrenir, sapmayı 0–1 arası bir **anomali skoruna** çevirir ve arızanın **hangi kartta** olduğunu belirler.

İçinde dört parça var:

1. **Sentetik araç simülatörü** (`sim/generate.py`): Normal sürüşü ve altı arıza senaryosunu üretir. Çıktı hem çözülmüş sinyal CSV'si hem `candump` biçiminde ham CAN logudur.
2. **L3 hattı** (`sim/l3.py`): Pencereleme, öznitelik çıkarımı, kart bazlı IF + zarf, ölçekleme, doğrulama ve yerelleştirme adımlarını uygular. Hem toplu (batch) hem canlı akış (`OnlineL3`) modunda çalışır.
3. **Deney düzeneği** (`sim/experiment.py`): Başvurudaki Tablo 2'yi 7 varyant × 4 yöntem × 6 senaryo × 10 tohum için yeniden üretir.
4. **Masaüstü uygulaması** (`sim/masaustu.py`): Simülasyonu canlı izleme, gerçek karttan UART ile veri alma, simüle veriyi UART'a basma ve kendi kayıtlarınla model eğitme işlerini yapar.

---

## Yöntem

<p align="center">
  <img src="sim/figures/T1_yalitma_ilkesi.png" width="900" alt="Isolation Forest yalıtma ilkesi">
</p>

### Isolation Forest neden çalışır?

Isolation Forest, veriyi rastgele seçilen bir öznitelik ve rastgele bir eşikle art arda ikiye böler. Normalden farklı noktalar az sayıdadır ve kalabalıktan uzaktadır, bu yüzden **çok daha az bölmeyle yalıtılırlar**. Bir noktanın yalıtılma derinliğinin tüm ağaçlar üzerindeki ortalaması E[h(x)], o noktanın ne kadar "tuhaf" olduğunu gösterir:

$$
s(x) = 2^{-\frac{E[h(x)]}{c(n)}}, \qquad c(n) = 2H(n-1) - \frac{2(n-1)}{n}
$$

`c(n)`, `n` örnekli bir ağaçtaki ortalama yol uzunluğudur. Normalizasyon terimi olarak kullanılır. `s → 1` anomali, `s ≪ 0.5` normal demektir.

### Neden "zarf" gerekiyor?

<p align="center">
  <img src="sim/figures/T3_neden_zarf.png" width="760" alt="IF skorunun aralık dışında doyması">
</p>

Isolation Forest'ın bir kör noktası var: Eğitim aralığının **dışına taşan** bir değer, aralığın uçlarındaki normal noktalardan daha anomali görünmez, skor bir yerde doyar. Tek bir sinyalde yavaşça gelişen arızalar (ısınma, kayma) tam olarak bu şekilde ilerler. Bu yüzden her kartın skoru, öğrenilmiş **çalışma zarfının** ne kadar aşıldığıyla da yükseltilir.

### Hattın adımları

| # | Adım | Ayrıntı |
|---|---|---|
| 1 | Yeniden örnekleme | Her hızda gelen veri son-değer-tutma ile 10 Hz'e indirilir |
| 2 | Pencere | 60 s uzunluk, 10 s adım (600 örnek) |
| 3 | Öznitelik | Sinyal başına 6 öznitelik: ortalama, std, min, maks, değişim hızı, kısa dönem otokorelasyon |
| 4 | Model | **Kart başına ayrı** IF (8 grup: N1–N6, Motor sürücüsü, BMS), 200 ağaç, ağaç başına 256 alt örnek |
| 5 | Ölçekleme | `s' = 0.35 · (s − medyan_eğitim) / (p99_doğrulama − medyan_eğitim)`, sonuç [0,1]'e kırpılır |
| 6 | Zarf | `r = taşma / (maks − min)`; `r > 0` ise `s_zarf = 0.35 + 0.30 · r / 0.25` |
| 7 | Kart skoru | `s_k = max(s'_IF, s_zarf)` |
| 8 | Birleştirme | `s = max_k s_k`, arızalı kart `k* = argmax_k s_k` |
| 9 | Eşikler | `< 0.35` normal · `0.35–0.65` izleme · `> 0.65` belirgin sapma |
| 10 | Doğrulama | Art arda **3 pencere** `≥ 0.65` olursa alarm |
| 11 | Kilit (isteğe bağlı) | Alarm, N pencere boyunca normal kalınana kadar açık kalır |
| 12 | Yerelleştirme | `k*` kartının sinyalleri zarf taşmasına / z-sapmaya göre sıralanır, olası neden çıkarılır |

<p align="center">
  <img src="sim/figures/T4_olcekleme.png" width="900" alt="Ölçekleme ve zarf terimi">
</p>

<p align="center">
  <img src="sim/figures/T7_dogrulama_yerellestirme.png" width="900" alt="Doğrulama ve yerelleştirme">
</p>

### Karşılaştırılan yöntemler

| Yöntem | Açıklama |
|---|---|
| `Tek IF` | Tüm öznitelikler tek bir Isolation Forest'a verilir |
| `Kart bazlı IF` | Kart başına bir IF, zarf yok |
| `Kart bazlı IF + zarf` | Başvurudaki yöntem |
| `Yalnız zarf` | IF olmadan yalnızca zarf terimi (ablation) |

Bunların yanında başvuruda olmayan, sonradan denenmiş iyileştirmeler de var (`L3Config` içinde):

- **Ortam kompanzasyonu** (`cm_signals`): Her sıcaklıktan o anki tüm sıcaklıkların medyanı çıkarılır. Ortam ısınınca hepsi birlikte kayar, tek kartın ısınması ise medyanı neredeyse değiştirmez.
- **Zarf payı** (`env_margin`): Zarf `[min − p·w, maks + p·w]` olarak genişletilir.
- **Alarm kilidi** (`latch_clear`): Yavaş arızalar kendiliğinden düzelmediği için alarm hemen düşmez.
- **Uyarılma kapısı** (`gates`): Kart skoru yalnızca o kartın uyarıldığı pencerelerde sayılır. Denendi, ölçülebilir bir kazanç sağlamadı, varsayılan olarak kapalı.

---

## Öne çıkan sonuçlar

Altı yavaş arıza senaryosu, her biri 10 tohumla 60 koşu yapıldı. Her arıza 5. dakikada başlıyor ve 5 dakikada tam şiddete ulaşıyor. Yanlış alarm 20 saatlik ayrı normal veride ölçüldü.

| Ayar | Yöntem | Tespit | Doğru kart | Yanlış alarm (20 sa) | Gecikme ort / min / maks |
|---|---|---|---|---|---|
| Başvurudaki Tablo 2 (referans) | Kart bazlı IF + zarf | 60/60 | 60/60 | 0 | 40–143 s |
| Mevcut CAN (7 sinyal) | hepsi | 0/60 | – | 0–3 | – |
| Tüm sinyaller, başvurudaki hâli | Kart bazlı IF + zarf | 41/60 | 41/60 | 10 | 127 / 30 / 540 s |
| + ortam komp. + %25 zarf payı | Kart bazlı IF + zarf | 50/60 | 50/60 | 8 | 118 / 30 / 530 s |
| **+ 12 sa eğitim + 3 sa ölçekleme** | **Kart bazlı IF + zarf** | **50/60** | **50/60** | **6** | **119 / 30 / 530 s** |
| **+ 12 sa eğitim + 3 sa ölçekleme** | **Yalnız zarf** | **50/60** | **50/60** | **1** | **120 / 30 / 530 s** |

Senaryo bazında (en iyi ayar, `Kart bazlı IF + zarf`):

| Senaryo | Tespit | Ort. gecikme |
|---|---|---|
| F1 Direksiyonda sürtünme (N3) | 10/10 | 348 s |
| F2 Fren konum sensörü kayması (N2) | **0/10** | – |
| F3 5 V rayında düşme (N1) | 10/10 | 34 s |
| F4 Röle sürücüsünde ısınma (N5) | 10/10 | 99 s |
| F5 Gaz pedalında aralıklı hata (N2) | 10/10 | 58 s |
| F6 Hücre dengesizliği (BMS) | 10/10 | 58 s |

**Ana bulgular**

1. **Bugünkü CAN trafiğiyle L3 hiçbir arızayı göremiyor (0/60).** Akım, gerilim ve sıcaklık alanları firmware'de tanımlı ama hiç doldurulmuyor. L3'ün çalışması için kartlara ölçüm eklenmesi şart.
2. **Zarf olmadan Isolation Forest zayıf kalıyor** (0–12/60). Bu, başvurudaki "neden zarf" gerekçesini doğruluyor.
3. **Tek sinyalli arızalarda işi IF değil zarf yapıyor.** `Yalnız zarf` aynı tespiti veriyor; yanlış alarmı 6'dan 1'e, izleme bölgesini %21,4'ten %0,1'e, pencere süresini 35 ms'den 0,05 ms'ye indiriyor. IF'in gerçek katkısı, sinyallerin tek tek normal kalıp **birlikte** olanaksız bir kombinasyon verdiği durumlarda ortaya çıkar.
4. **F2, L3'ün değil L2'nin işi.** Fren konumundaki kayma, frenleme sırasındaki normal aralığın içinde kalıyor. Arıza yalnızca "komut 0 iken konum > 0" ilişkisinde görünüyor.
5. **Ölçekleme verisi en az eğitim verisi kadar önemli.** p99 tek bir oturumdan değil, en az 3 ayrı oturumdan hesaplanmalı (12 sa eğitimde yanlış alarm 28'den 6'ya düştü).

Bu bulguların tamamı, nedenleri ve başvuru metninde güncellenmesi gereken 11 madde için: **[RAPOR.md](RAPOR.md)**.

---

## Kurulum

Geliştirme Python 3.14 ile yapıldı. 3.11 ve sonrasının da çalışması beklenir, ama test edilmedi.

```bash
git clone https://github.com/yagizcumen/embedded_isolation_anomaly.git
cd embedded_isolation_anomaly
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Bağımlılıklar: `numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`, `PySide6`, `pyqtgraph`, `pyserial`, `pytest`.

---

## Kullanım

### Masaüstü uygulaması

```bash
.venv/bin/python sim/masaustu.py
```

macOS'ta proje klasöründeki **`L3 Ariza Tespiti.command`** dosyasına çift tıklayarak da açabilirsin. Bunun için `.venv` kurulu olmalı.

Uygulamada dört iş var:

| İş | Ne yapar |
|---|---|
| ▶ Arıza simülasyonu | Simüle sürüşte arızanın nasıl yakalandığını gerçek zamandan hızlı izler |
| 🔌 Gerçek kart (UART) | Karttan gelen veriyi canlı izler ve kaydeder |
| 📤 UART'a gönder | Simüle veriyi seri porttan başka bir cihaza gerçek zamanlı akıtır |
| 🧠 Kendi verimle eğit | Kendi CSV kayıtların ve sinyal adlarınla model kurar |

Sağ panel her işte aynıdır: durum, skor grafiği, arızalı kart ve olası neden. `sim/results/` altındaki kayıtlı modeller "Model aç…" ile yüklenebilir. "DBC dışa aktar…" düğmesi standart `.dbc` dosyası üretir.

### Veri üretimi

```bash
python sim/generate.py --scenario F1 --seed 3 --duration 900 \
    --csv out/f1_s3.csv --candump out/f1_s3.log
```

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--scenario` | `normal` | `normal`, `F1` … `F6` |
| `--seed` | `0` | Rastgele tohum (rota, ortam sıcaklığı, SOC) |
| `--duration` | `900` | Süre [s] |
| `--onset` | `300` | Arıza başlangıcı [s] |
| `--ramp` | `300` | Tam şiddete ulaşma süresi [s] |
| `--csv` | – | Çözülmüş sinyal tablosu |
| `--candump` | – | Ham CAN çerçeve logu |

### Tablo 2 deneyini yeniden üretmek

```bash
python sim/experiment.py          # 2 çekirdekte yaklaşık 2,5 dk
```

Çıktılar `sim/results/` altına yazılır: `tablo2.csv`, `tablo2.md`, `senaryo_bazli.csv`, `ayrinti.csv` (koşu bazında alarm anı, k*, ilk 3 sinyal, olası neden) ve `meta.json`.

### Python'dan L3

```python
import sys; sys.path.insert(0, "sim")
from generate import simulate
from l3 import L3Config, L3Model

cfg = L3Config(env_margin=0.25, latch_clear=180)   # %25 zarf payı, 30 dk kilit
# Eğitim, ölçekleme ve skorlama için sim/experiment.py'deki akışa bak.
```

### Figürler

```bash
.venv/bin/python sim/figures/gorseller.py
```

T1–T7 figürlerini `sim/figures/` altına üretir. T5–T7 kaydedilmiş en iyi modelden çizilir. T7 gerçek bir F1 simülasyon koşusudur (alarm +330 s, k* = N3, neden: direksiyon akımı artışı).

### Testler

```bash
pytest -q
```

Testler şunları kapsar: CAN kodlama ve çözme, `0x21A` yerleşiminin firmware ile birebir uyumu, DBC üretimi, üreteçte geleceğe bilgi sızıntısı olmaması, ortam kompanzasyonu, doğrulama/kilit/kapı mantığı ve `OnlineL3` ile toplu hattın birebir aynı sonucu vermesi (düzenli ve boşluklu akışta).

---

## Depo yapısı

```
embedded_isolation_anomaly/
├── README.md
├── RAPOR.md                      # Ayrıntılı deney raporu ve başvuru için öneriler
├── requirements.txt
├── L3 Ariza Tespiti.command      # macOS: çift tıkla, uygulamayı aç
├── sim/
│   ├── signals.py                # Sinyal/mesaj tanımları, kodlama/çözme, hat yükü, to_dbc()
│   ├── generate.py               # Sentetik araç simülatörü (20 Hz fizik)
│   ├── l3.py                     # L3 hattı + canlı akış (OnlineL3)
│   ├── experiment.py             # Tablo 2 tekrarı
│   ├── masaustu.py               # PySide6 masaüstü uygulaması
│   ├── figures/
│   │   ├── gorseller.py          # T1–T7 figürleri
│   │   └── T*.png
│   └── results/
│       ├── tablo2.{csv,md}
│       ├── senaryo_bazli.csv
│       ├── ayrinti.csv
│       ├── meta.json
│       └── model_*.pkl           # 7 varyantın kayıtlı modelleri
└── tests/
    ├── test_sim.py
    ├── test_l3.py
    ├── bap09_l3.dbc              # Mevcut + önerilen L3 mesajları
    └── bap09_vcu_full.dbc        # Tam araç DBC'si
```

---

## CAN veri formatı

Elde yalnızca arka aks / motor sürücüsü kartının firmware'i (`katot_arka_aks_idf`) var. Simülatör bu firmware ile birebir uyumludur.

| | Başvuruda | Firmware'de |
|---|---|---|
| CAN hızı | 500 kbps | **250 kbit/s** (MCP2515, 8 MHz) |
| Örnekleme | 10 Hz | **20 Hz** (50 ms kontrol döngüsü) |
| Analog sinyal | ~30 | `steering_value`, `steering_pot`, `vel` (+ UART'ta `rpm`) |

**Mevcut mesajlar:** `0x21A ARKA_AKS_DURUM` (DLC 6, 20 Hz), `0x7DF KONTROL`, UART JSON (`{"rpm": …, "steer": …}`, 500000 baud).

**Önerilen ek mesajlar** (bu çalışmada tanımlandı, 10 Hz, 8 bayt):

| ID | Kart | Sinyaller |
|---|---|---|
| `0x301` | N1 Ön aydınlatma | 5 V rayı, LED akımı, sıcaklık |
| `0x302` | N2 Pedal | gaz konumu, fren komutu, fren konumu, fren akımı, sıcaklık |
| `0x303` | N3 Direksiyon | komut açısı, konum açısı, motor akımı, motor sıcaklığı |
| `0x304` | N4 Ön panel | 5 V, sıcaklık, CPU yükü |
| `0x305` | N5 Arka aydınlatma | 5 V, LED akımı, röle sıcaklığı |
| `0x306` | N6 Ana kart | 12 V, 5 V, sıcaklık, döngü süresi |
| `0x310` | Motor sürücüsü | teker rpm, akım, gerilim, sıcaklık |
| `0x320` | BMS | paket gerilimi, akım, hücre farkı, sıcaklık |

Toplam 30 sinyal. 250 kbit/s'de hat yükü yaklaşık **%5,8** (mevcut iki mesaj dahil, %20 bit doldurma payıyla). Tam tanım `sim/signals.py` içindedir. DBC dosyaları `tests/` altındadır.

---

## Sınırlar ve açık noktalar

- **Sentetik veri.** Gerçek araçtaki gürültü, sürüş çeşitliliği ve arıza biçimleri tam yansıtılmıyor. Nihai başarım gerçek araç verisiyle ve kontrollü oluşturulan arızalarla ölçülmeli.
- **Ölçümler henüz yok.** Önerilen `0x301–0x320` mesajları kartlara eklenmeden L3 sahada çalışamaz.
- **Sürüş modu.** Deneyler yalnızca Mod 2'de (otonom/PID) yapıldı. Mod 1 (manuel pedal) verisi eğitime girerse F5 de F2 gibi zarfın içinde gizlenebilir.
- **Komut–ölçüm ilişkileri.** L3 sinyalleri ayrı ayrı özetlediği için komut–konum artıklarını görmez. Bu iş L2'ye aittir.
- **`0x7DF` mesajının** gönderen kartı ve periyodu firmware'de belgelenmemiş (simülatörde N3, 50 ms varsayıldı).

---

## Kaynak

F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," *Proc. IEEE ICDM*, 2008, pp. 413–422. doi: [10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)

---

**Proje:** KTÜ BAP09 · Proje ID 18610 · Yürütücü: Dr. Öğr. Üyesi Yahya Danayiyen
**Geliştiren:** Yağız Çümen · Katot Team, Karadeniz Teknik Üniversitesi
