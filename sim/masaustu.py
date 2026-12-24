"""L3 Arıza Tespiti — masaüstü uygulaması (PySide6).

    .venv/bin/python sim/masaustu.py

Soldan bir iş seç, ayarlarını yap, Başlat'a bas. Sağ taraf her işte aynıdır:
durum, skor grafiği, arızalı kart, olası neden.
Simülasyon verisi SENTETİKTİR; gerçek araç verisi değildir.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate import SCENARIOS, simulate  # noqa: E402
from l3 import FEATS, METHODS, L3Config, L3Model, OnlineL3, session_features  # noqa: E402
from signals import BOARDS, SIGNALS, signal_names, to_dbc  # noqa: E402

RESULTS = HERE / "results"
DEFAULT_MODELS = ["model_tumu_ortam_komp_25_pay_12_sa_egitim_3_sa_olcekleme_30_dk_alarm_kilidi.pkl",
                  "model_tumu_ortam_komp_25_pay_12_sa_egitim_3_sa_olcekleme.pkl"]
SCEN_TEXT = {"normal": "Normal sürüş (arıza yok)", "F1": "F1 · Direksiyonda sürtünme (N3)",
             "F2": "F2 · Fren konum sensörü kayması (N2)", "F3": "F3 · 5 V rayında düşme (N1)",
             "F4": "F4 · Röle sürücüsü ısınması (N5)", "F5": "F5 · Gaz pedalında aralıklı hata (N2)",
             "F6": "F6 · Hücre dengesizliği (BMS)"}
UART_TO_SIG = {"rpm": "rpm_uart", "steer": "steering_pot"}      # mevcut firmware JSON alanları
SIG_TO_UART = {v: k for k, v in UART_TO_SIG.items()}
WATCH, ALARM = 0.35, 0.65
FEAT_TEXT = {"ort": "ortalama", "std": "dalgalanma", "min": "en düşük", "maks": "en yüksek",
             "degisim": "değişim hızı", "otokor": "düzenlilik"}
COL = dict(ok="#2e7d32", watch="#c68a00", dev="#d35400", alarm="#b22222", idle="#607080",
           blue="#1f4e79", grey="#9aa3ad")

pg.setConfigOptions(antialias=True, background="w", foreground="#333")


# ====================================================================== yardımcılar
def ports() -> list[str]:
    try:
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except Exception:   # noqa: BLE001
        return []


def open_serial(port: str, baud: int, **kw):
    """Seri portu aç. Sanal portlar (pty, socat) 500000 gibi standart dışı hızı desteklemez:
    o durumda standart hızla açılır (sanal portta hızın anlamı yoktur)."""
    import serial
    try:
        return serial.Serial(port, baud, **kw)
    except OSError as exc:
        if getattr(exc, "errno", None) != 25:
            raise
        return serial.Serial(port, 115200, **kw)


def big_button(text: str, primary=False) -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    b.setMinimumHeight(38)
    if primary:
        b.setObjectName("primary")
    return b


def hint(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setObjectName("hint")
    return lab


def read_table(path: str, hz: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "t_ms" not in df:
        for c in ("timestamp", "time", "t", "zaman"):
            if c in df:
                tt = pd.to_datetime(df[c], errors="coerce")
                if tt.notna().all():
                    df.insert(0, "t_ms", ((tt - tt.iloc[0]).dt.total_seconds() * 1000).astype(np.int64))
                    break
        else:
            df.insert(0, "t_ms", (np.arange(len(df)) * 1000 / hz).astype(np.int64))
    return df


# ====================================================================== arka plan işi
class Worker(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception:   # noqa: BLE001
            self.failed.emit(traceback.format_exc(limit=3))


# ====================================================================== veri kaynakları
class SimSource:
    """Simülasyonu gerçek zamandan hızlı akıtır."""

    def __init__(self, df: pd.DataFrame, speed: float):
        self.df, self.speed, self.i, self.t0 = df, speed, 0, time.time()
        self.onset = df.attrs.get("onset_s")

    def poll(self, sink):
        target = min(len(self.df), int((time.time() - self.t0) * self.speed * 20))
        block = self.df.iloc[self.i:target]
        cols = [c for c in block.columns if c != "t_ms"]
        for t, row in zip(block.t_ms.to_numpy() / 1000, block[cols].to_numpy()):
            sink(float(t), dict(zip(cols, row)))
        self.i = target
        return self.i >= len(self.df), f"{self.i / 20 / 60:.1f} / {len(self.df) / 20 / 60:.0f} dk  ({self.speed:g}× hız)"

    def close(self):
        pass


class UartSource:
    """Satır satır JSON ({"rpm":..}) ya da virgüllü değer okur."""

    def __init__(self, port: str, baud: int, order: list[str]):
        self.ser = open_serial(port, baud, timeout=0)
        self.order, self.pend, self.t0 = order, b"", time.time()
        self.n_ok = self.n_bad = 0
        self.rows: list[dict] = []
        self.onset = None

    def poll(self, sink):
        data = self.ser.read(65536)
        lines = (self.pend + data).split(b"\n")
        self.pend = lines.pop()
        for ln in lines:
            txt = ln.decode("utf-8", "replace").strip()
            if not txt:
                continue
            try:
                if txt.startswith("{"):
                    obj = json.loads(txt)
                    t = float(obj.pop("t_ms", (time.time() - self.t0) * 1000)) / 1000
                    vals = {UART_TO_SIG.get(k, k): float(v) for k, v in obj.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)}
                else:
                    t = time.time() - self.t0
                    vals = dict(zip(self.order, (float(x) for x in txt.split(","))))
            except (ValueError, json.JSONDecodeError):
                self.n_bad += 1
                continue
            if not vals:
                self.n_bad += 1
                continue
            self.n_ok += 1
            self.rows.append({"t_ms": int(t * 1000), **vals})
            sink(t, vals)
        return False, f"{self.n_ok:,} satır alındı · {self.n_bad} hatalı satır"

    def close(self):
        self.ser.close()


class TxSource:
    """Simülasyonu seri porta JSON satırı olarak gerçek zamanlı yazar; aynı veriyi yerelde de izler."""

    def __init__(self, port: str, baud: int, df: pd.DataFrame, hz: int, cols: list[str]):
        self.ser = open_serial(port, baud, timeout=0, write_timeout=0)
        self.df = df.iloc[:: max(1, 20 // hz)].reset_index(drop=True)
        self.dt = 1.0 / hz
        self.cols, self.i, self.t0, self.sent = cols, 0, time.time(), 0
        self.onset = df.attrs.get("onset_s")
        self.out = b""          # porta henüz yazılamamış baytlar (bloklamayan yazma kısmi olabilir)

    def poll(self, sink):
        due = min(len(self.df), int((time.time() - self.t0) / self.dt))
        lines = []
        for r in self.df.iloc[self.i:due].itertuples(index=False):
            d = r._asdict()
            vals = {c: float(d[c]) for c in self.cols}
            lines.append(json.dumps({"t_ms": int(d["t_ms"]), **{SIG_TO_UART.get(c, c): round(v, 4) for c, v in vals.items()}}))
            sink(d["t_ms"] / 1000, vals)
        if lines:
            self.out += ("\n".join(lines) + "\n").encode()
            self.sent += len(lines)
        if self.out:
            try:
                n = self.ser.write(self.out) or 0
            except Exception as exc:   # noqa: BLE001  (pyserial: tampon dolu -> SerialTimeoutException)
                if type(exc).__name__ != "SerialTimeoutException":
                    raise
                n = 0
            self.out = self.out[n:]
        self.i = due
        done = self.i >= len(self.df) and not self.out
        return done, f"{self.sent:,} satır gönderildi · {self.i * self.dt / 60:.1f} / {len(self.df) * self.dt / 60:.0f} dk"

    def close(self):
        self.ser.close()


# ====================================================================== izleme paneli (sağ)
class Monitor(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        # durum kutusu + sayılar
        top = QtWidgets.QHBoxLayout()
        self.lamp = QtWidgets.QLabel("BEKLİYOR")
        self.lamp.setAlignment(Qt.AlignCenter)
        self.lamp.setMinimumSize(230, 92)
        self.lamp.setObjectName("lamp")
        top.addWidget(self.lamp)
        grid = QtWidgets.QGridLayout()
        self.vals = {}
        for i, (k, t) in enumerate([("s", "Skor"), ("k", "En şüpheli kart"), ("c", "Doğrulama"), ("t", "Süre")]):
            cap = QtWidgets.QLabel(t); cap.setObjectName("cap")
            v = QtWidgets.QLabel("–"); v.setObjectName("val")
            grid.addWidget(cap, 0, i); grid.addWidget(v, 1, i)
            self.vals[k] = v
        top.addLayout(grid, 1)
        lay.addLayout(top)
        self.cause = QtWidgets.QLabel("")
        self.cause.setObjectName("cause")
        self.cause.setWordWrap(True)
        lay.addWidget(self.cause)

        # skor grafiği
        self.plot = pg.PlotWidget()
        self.plot.setMinimumHeight(240)
        self.plot.setYRange(0, 1.02)
        self.plot.setLabel("bottom", "zaman (dk)")
        self.plot.setLabel("left", "anomali skoru")
        self.plot.showGrid(x=True, y=True, alpha=.15)
        for lo, hi, c in [(0, WATCH, (46, 125, 50, 28)), (WATCH, ALARM, (198, 138, 0, 34)), (ALARM, 1.02, (178, 34, 34, 30))]:
            r = pg.LinearRegionItem((lo, hi), orientation="horizontal", movable=False, brush=pg.mkBrush(*c),
                                    pen=pg.mkPen(None))
            self.plot.addItem(r)
        for y, c in [(WATCH, COL["watch"]), (ALARM, COL["alarm"])]:
            self.plot.addItem(pg.InfiniteLine(y, angle=0, pen=pg.mkPen(c, width=1, style=Qt.DashLine)))
        self.curve = self.plot.plot([], [], pen=pg.mkPen(COL["blue"], width=2.5), symbol="o", symbolSize=4,
                                    symbolBrush=COL["blue"], symbolPen=None)
        self.marks: list = []
        legend = QtWidgets.QLabel("<span style='color:#2e7d32'>■</span> normal &nbsp; "
                                  "<span style='color:#c68a00'>■</span> izleme (0,35) &nbsp; "
                                  "<span style='color:#b22222'>■</span> belirgin sapma (0,65) &nbsp; "
                                  "<span style='color:#b22222'>│</span> alarm &nbsp; "
                                  "<span style='color:#555'>┆</span> arıza başlangıcı (simülasyon)")
        legend.setObjectName("hint")
        lay.addWidget(self.plot, 3)
        lay.addWidget(legend)

        # alt: kartlar + sinyaller
        bottom = QtWidgets.QHBoxLayout()
        self.bars = pg.PlotWidget()
        self.bars.setMinimumHeight(200)
        self.bars.setXRange(0, 1.0)
        self.bars.setLabel("bottom", "kart skoru")
        self.bars.addItem(pg.InfiniteLine(ALARM, angle=90, pen=pg.mkPen(COL["alarm"], style=Qt.DashLine)))
        self.bars.addItem(pg.InfiniteLine(WATCH, angle=90, pen=pg.mkPen(COL["watch"], style=Qt.DashLine)))
        self.bars.setMouseEnabled(False, False)
        self.bar_item = None
        box1 = QtWidgets.QGroupBox("Kartlar (hangi kart normalden sapıyor?)")
        QtWidgets.QVBoxLayout(box1).addWidget(self.bars)
        bottom.addWidget(box1, 1)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Sinyal", "Ne değişti", "Zarf taşması", "Sapma (z)"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        box2 = QtWidgets.QGroupBox("Şüpheli kartta en çok sapan sinyaller")
        QtWidgets.QVBoxLayout(box2).addWidget(self.table)
        bottom.addWidget(box2, 1)
        lay.addLayout(bottom, 2)
        self.t_origin = 0.0
        self.n_seen = 0
        self.set_lamp("idle", "BEKLİYOR")

    def set_lamp(self, kind, text):
        self.lamp.setText(text)
        self.lamp.setStyleSheet(f"background:{COL[kind]};")

    def reset(self, model: L3Model | None):
        self.curve.setData([], [])
        for m in self.marks:
            self.plot.removeItem(m)
        self.marks = []
        self.table.setRowCount(0)
        self.cause.setText("")
        for v in self.vals.values():
            v.setText("–")
        if self.bar_item is not None:
            self.bars.removeItem(self.bar_item)
            self.bar_item = None
        self.boards = list(model.groups) if model else []
        self.t_origin = None
        self.n_seen = 0
        self.alarm_since = None
        ax = self.bars.getAxis("left")
        ax.setTicks([[(i, b) for i, b in enumerate(self.boards)]])
        self.bars.setYRange(-.6, max(len(self.boards) - .4, 1))
        self.set_lamp("idle", "BEKLİYOR")

    def add_onset(self, minute):
        ln = pg.InfiniteLine(minute, angle=90, pen=pg.mkPen("#555", width=1.5, style=Qt.DotLine))
        self.plot.addItem(ln)
        self.marks.append(ln)

    def update_from(self, on: OnlineL3, elapsed: str, filling: tuple[int, int] | None):
        h = on.history
        self.vals["t"].setText(elapsed.split("·")[0].strip() if "dk" in elapsed else elapsed)
        if not h:
            if filling:
                self.set_lamp("idle", f"İLK PENCERE\n%{100 * filling[0] / filling[1]:.0f}")
                self.cause.setText(f"Model bir karar vermek için {on.cfg.window_s:.0f} s veri topluyor…")
            return
        x = np.array([r["t"] - self.t_origin for r in h]) / 60
        y = np.array([r["s"] for r in h])
        self.curve.setData(x, y)
        for i in range(self.n_seen, len(h)):
            if h[i]["alarm"]:
                ln = pg.InfiniteLine(x[i], angle=90, pen=pg.mkPen(COL["alarm"], width=2))
                self.plot.addItem(ln)
                self.marks.append(ln)
        self.n_seen = len(h)
        self.plot.setXRange(max(0, x[-1] - 15), max(x[-1], 1) + .2, padding=0)
        last = h[-1]
        active = last.get("active", last["counter"] >= on.cfg.confirm)
        if active:
            if not getattr(self, "alarm_since", None):
                first = [r["t"] for r in h if r["alarm"]]
                self.alarm_since = (first[-1] - self.t_origin) / 60 if first else x[-1]
            sub = f"kilitli · {self.alarm_since:.1f}. dk'dan beri" if last["s"] < ALARM else f"{self.alarm_since:.1f}. dk'dan beri"
            self.set_lamp("alarm", f"ALARM\n{sub}")
        elif last["s"] >= ALARM:
            self.alarm_since = None
            self.set_lamp("dev", f"BELİRGİN SAPMA\ndoğrulanıyor {last['counter']}/{on.cfg.confirm}")
        elif last["s"] >= WATCH:
            self.set_lamp("watch", "İZLEME")
        else:
            self.set_lamp("ok", "NORMAL")
        self.vals["s"].setText(f"{last['s']:.2f}")
        self.vals["k"].setText(last["kstar"] if (active or last["s"] >= WATCH) else "–")
        self.vals["c"].setText(f"{min(last['counter'], on.cfg.confirm)} / {on.cfg.confirm} pencere")
        if active or last["s"] >= WATCH:
            self.cause.setText(f"Olası neden: <b>{last['cause'] or '–'}</b>")
        else:
            self.cause.setText("Tüm kartlar normal çalışma aralığında.")
        # kart çubukları
        vals = [last["S"].get(b, 0.0) for b in self.boards]
        if self.bar_item is not None:
            self.bars.removeItem(self.bar_item)
        brushes = [pg.mkBrush(COL["alarm"] if v >= ALARM else COL["watch"] if v >= WATCH else COL["grey"]) for v in vals]
        self.bar_item = pg.BarGraphItem(x0=0, y=list(range(len(vals))), height=.6, width=vals, brushes=brushes, pen=None)
        self.bars.addItem(self.bar_item)
        # sinyal tablosu
        rows = last["ranked"][:5]
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, v in enumerate([r["sinyal"], f"{FEAT_TEXT.get(r['oznitelik'], r['oznitelik'])} {r['yon']}",
                                   f"%{r['tasma_yuzde']:.0f}" if r["tasma_yuzde"] > 0 else "zarf içinde",
                                   f"{r['z']:+.1f}"]):
                self.table.setItem(i, j, QtWidgets.QTableWidgetItem(v))


# ====================================================================== sol paneller
class SimPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        f = QtWidgets.QFormLayout(self)
        self.scen = QtWidgets.QComboBox()
        for k in SCENARIOS:
            self.scen.addItem(SCEN_TEXT[k], k)
        self.scen.setCurrentIndex(1)
        self.speed = QtWidgets.QComboBox()
        for v in (1, 10, 30, 60, 120):
            self.speed.addItem(f"{v}× (15 dk → {15 * 60 / v:.0f} s)" if v > 1 else "1× (gerçek zaman)", v)
        self.speed.setCurrentIndex(2)
        self.seed = QtWidgets.QSpinBox(); self.seed.setRange(0, 9999); self.seed.setValue(0)
        f.addRow("Senaryo", self.scen)
        f.addRow("Hız", self.speed)
        f.addRow("Tohum", self.seed)
        f.addRow(hint("15 dakikalık sürüş. Arıza 5. dakikada başlar ve 10. dakikada tam şiddete ulaşır "
                      "(grafikte noktalı çizgi). Tohum farklı bir rota ve gürültü üretir."))


class UartPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        f = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.port = QtWidgets.QComboBox(); self.port.setEditable(True)
        ref = QtWidgets.QToolButton(); ref.setText("↻"); ref.clicked.connect(self.refresh)
        row.addWidget(self.port, 1); row.addWidget(ref)
        self.baud = QtWidgets.QComboBox()
        for b in (500000, 115200, 921600, 250000, 9600):
            self.baud.addItem(str(b), b)
        f.addRow("Port", row)
        f.addRow("Baud", self.baud)
        self.save_btn = QtWidgets.QPushButton("Son kaydı CSV olarak kaydet…")
        self.save_btn.setEnabled(False)
        f.addRow(self.save_btn)
        f.addRow(hint("Her satır bir JSON (ör. arka aks kartının {\"rpm\":12.3,\"steer\":127}) ya da virgüllü değerler. "
                      "Gelen her şey kaydedilir; 'Kendi verimle eğit' ile bu kayıttan model kurabilirsin."))
        self.refresh()

    def refresh(self):
        cur = self.port.currentText()
        self.port.clear()
        self.port.addItems(ports() or [])
        if cur:
            self.port.setCurrentText(cur)


class TxPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        f = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.port = QtWidgets.QComboBox(); self.port.setEditable(True)
        ref = QtWidgets.QToolButton(); ref.setText("↻"); ref.clicked.connect(self.refresh)
        row.addWidget(self.port, 1); row.addWidget(ref)
        self.baud = QtWidgets.QComboBox()
        for b in (500000, 115200, 921600):
            self.baud.addItem(str(b), b)
        self.scen = QtWidgets.QComboBox()
        for k in SCENARIOS:
            self.scen.addItem(SCEN_TEXT[k], k)
        self.scen.setCurrentIndex(1)
        self.hz = QtWidgets.QComboBox(); self.hz.addItem("20 Hz", 20); self.hz.addItem("10 Hz", 10)
        self.what = QtWidgets.QComboBox()
        self.what.addItem("Modelin tüm sinyalleri", "model")
        self.what.addItem("Yalnız arka aks kartı gibi (rpm, steer)", "uart")
        f.addRow("Port", row); f.addRow("Baud", self.baud); f.addRow("Senaryo", self.scen)
        f.addRow("Gönderim hızı", self.hz); f.addRow("Gönderilen", self.what)
        f.addRow(hint("Gerçek zamanlı akıtır (15 dk sürer). Karşı tarafta bu uygulamayı 'Gerçek kart (UART)' "
                      "ile açabilirsin. İki port arasında deneme için: socat -d -d pty,raw,echo=0 pty,raw,echo=0"))
        self.refresh()

    def refresh(self):
        cur = self.port.currentText()
        self.port.clear()
        self.port.addItems(ports() or [])
        if cur:
            self.port.setCurrentText(cur)


class TrainPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        self.src = QtWidgets.QComboBox()
        self.src.addItem("Simüle normal sürüşle (12 sa + 3 sa)", "sim")
        self.src.addItem("Kendi CSV dosyalarımla", "csv")
        v.addWidget(self.src)
        self.csv_box = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(self.csv_box); cv.setContentsMargins(0, 0, 0, 0)
        self.files = QtWidgets.QListWidget(); self.files.setMaximumHeight(90)
        b = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("CSV ekle…"); self.rm_btn = QtWidgets.QPushButton("Kaldır")
        b.addWidget(self.add_btn); b.addWidget(self.rm_btn)
        self.hz = QtWidgets.QDoubleSpinBox(); self.hz.setRange(1, 1000); self.hz.setValue(20); self.hz.setSuffix(" Hz")
        hz_row = QtWidgets.QFormLayout(); hz_row.addRow("t_ms sütunu yoksa hız", self.hz)
        cv.addWidget(QtWidgets.QLabel("Normal sürüş kayıtları:")); cv.addWidget(self.files); cv.addLayout(b); cv.addLayout(hz_row)
        cv.addWidget(hint("Çok dosyada son ~%20 (6+ dosyada en az 2–3 oturum), tek dosyada son %20 ölçekleme için ayrılır. Arıza içeren kayıt koyma."))
        v.addWidget(self.csv_box)
        v.addWidget(QtWidgets.QLabel("Sinyaller (işaretle; kart adını değiştirebilirsin):"))
        self.sig = QtWidgets.QTableWidget(0, 2)
        self.sig.setHorizontalHeaderLabels(["Sinyal", "Kart"])
        self.sig.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.sig.verticalHeader().setVisible(False)
        v.addWidget(self.sig, 1)
        rowb = QtWidgets.QHBoxLayout()
        self.add_sig = QtWidgets.QPushButton("+ Sinyal adı ekle")
        self.all_btn = QtWidgets.QPushButton("Tümünü seç")
        rowb.addWidget(self.add_sig); rowb.addWidget(self.all_btn)
        v.addLayout(rowb)
        self.method = QtWidgets.QComboBox()
        for k, t in METHODS.items():
            self.method.addItem(t, k)
        self.method.setCurrentIndex(max(0, self.method.findData("board_env")))
        self.latch = QtWidgets.QSpinBox(); self.latch.setRange(0, 120); self.latch.setValue(30); self.latch.setSuffix(" dk")
        f = QtWidgets.QFormLayout(); f.addRow("Yöntem", self.method); f.addRow("Alarm kilidi", self.latch)
        v.addLayout(f)
        self.status = hint("")
        v.addWidget(self.status)
        self.src.currentIndexChanged.connect(self._src_changed)
        self.add_btn.clicked.connect(self._add_files)
        self.rm_btn.clicked.connect(lambda: [self.files.takeItem(self.files.row(i)) for i in self.files.selectedItems()])
        self.add_sig.clicked.connect(self._add_sig)
        self.all_btn.clicked.connect(lambda: [self.sig.item(r, 0).setCheckState(Qt.Checked) for r in range(self.sig.rowCount())])
        self._src_changed()

    def _src_changed(self):
        sim = self.src.currentData() == "sim"
        self.csv_box.setVisible(not sim)
        if sim:
            self.set_signals(signal_names("all"))
        else:
            self._refresh_from_files()

    def set_signals(self, names, checked=True):
        self.sig.setRowCount(0)
        for n in names:
            if n in ("t_ms", "timestamp", "time", "t", "zaman"):
                continue
            r = self.sig.rowCount(); self.sig.insertRow(r)
            it = QtWidgets.QTableWidgetItem(n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setFlags(it.flags() & ~Qt.ItemIsEditable)
            it.setCheckState(Qt.Checked if checked else Qt.Unchecked)
            self.sig.setItem(r, 0, it)
            self.sig.setItem(r, 1, QtWidgets.QTableWidgetItem(SIGNALS[n][1].sender if n in SIGNALS else "Özel kart"))

    def _add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Normal sürüş kayıtları", "", "CSV (*.csv)")
        for p in paths:
            self.files.addItem(p)
        self._refresh_from_files()

    def _refresh_from_files(self):
        cols = []
        for i in range(self.files.count()):
            try:
                for c in pd.read_csv(self.files.item(i).text(), nrows=1).columns:
                    if c not in cols:
                        cols.append(c)
            except Exception:   # noqa: BLE001
                pass
        self.set_signals(cols)

    def _add_sig(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Sinyal ekle", "Sinyal adı (CSV sütunu / UART anahtarı):")
        if ok and name.strip():
            r = self.sig.rowCount(); self.set_signals([self.sig.item(i, 0).text() for i in range(r)] + [name.strip()])

    def chosen(self) -> dict[str, str]:
        return {self.sig.item(r, 0).text(): (self.sig.item(r, 1).text() or "Özel kart")
                for r in range(self.sig.rowCount()) if self.sig.item(r, 0).checkState() == Qt.Checked}


# ====================================================================== ana pencere
class Main(QtWidgets.QMainWindow):
    MODES = [("▶  Arıza simülasyonu", "Simüle sürüşte arızanın nasıl yakalandığını izle"),
             ("🔌  Gerçek kart (UART)", "Karttan gelen veriyi canlı izle ve kaydet"),
             ("📤  UART'a gönder", "Simüle veriyi seri porttan başka cihaza akıt"),
             ("🧠  Kendi verimle eğit", "Kendi kayıtların ve sinyal adlarınla model kur")]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("L3 Arıza Tespiti")
        self.resize(1320, 840)
        self.model: L3Model | None = None
        self.source = None
        self.online: OnlineL3 | None = None
        self.worker = None
        self.last_rows: list[dict] = []

        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # --- sol
        left = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("L3 Arıza Tespiti"); title.setObjectName("title")
        left.addWidget(title)
        self.model_lbl = hint("")
        left.addWidget(self.model_lbl)
        mrow = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Model aç…"); b2 = QtWidgets.QPushButton("Modeli kaydet…")
        b3 = QtWidgets.QPushButton("DBC dışa aktar…")
        b1.clicked.connect(self.open_model); b2.clicked.connect(self.save_model); b3.clicked.connect(self.export_dbc)
        mrow.addWidget(b1); mrow.addWidget(b2); mrow.addWidget(b3)
        left.addLayout(mrow)
        self.mode_list = QtWidgets.QListWidget(); self.mode_list.setObjectName("modes")
        for t, tip in self.MODES:
            it = QtWidgets.QListWidgetItem(t); it.setToolTip(tip); self.mode_list.addItem(it)
        self.mode_list.setFixedHeight(4 * 46 + 6)
        left.addWidget(self.mode_list)
        self.mode_desc = hint("")
        left.addWidget(self.mode_desc)
        self.stack = QtWidgets.QStackedWidget()
        self.p_sim, self.p_uart, self.p_tx, self.p_train = SimPanel(), UartPanel(), TxPanel(), TrainPanel()
        for p in (self.p_sim, self.p_uart, self.p_tx, self.p_train):
            self.stack.addWidget(p)
        left.addWidget(self.stack, 1)
        self.go = big_button("Başlat", primary=True)
        self.stop = big_button("Durdur")
        self.stop.setEnabled(False)
        left.addWidget(self.go); left.addWidget(self.stop)
        self.progress = hint("")
        left.addWidget(self.progress)
        lw = QtWidgets.QWidget(); lw.setLayout(left); lw.setFixedWidth(390)
        root.addWidget(lw)

        # --- sağ
        self.monitor = Monitor()
        root.addWidget(self.monitor, 1)
        self.statusBar().showMessage("Simülasyon verisi sentetiktir; gerçek araç verisi değildir.")

        self.mode_list.currentRowChanged.connect(self.mode_changed)
        self.go.clicked.connect(self.start)
        self.stop.clicked.connect(self.halt)
        self.p_uart.save_btn.clicked.connect(self.save_recording)
        self.timer = QtCore.QTimer(self); self.timer.timeout.connect(self.tick)

        self.load_default_model()
        self.mode_list.setCurrentRow(0)

    # ---------------- model
    def set_model(self, m: L3Model, origin: str):
        self.model = m
        n_b = len(m.groups)
        latch = getattr(m.cfg, "latch_clear", 0)
        self.model_lbl.setText(f"<b>Model:</b> {origin}<br>{METHODS[m.method]} · {len(m.signals)} sinyal · {n_b} kart"
                               + (f" · alarm kilidi {latch * m.cfg.step_s / 60:.0f} dk" if latch else ""))
        self.monitor.reset(m)

    def load_default_model(self):
        for name in DEFAULT_MODELS:
            p = RESULTS / name
            if p.exists():
                try:
                    self.set_model(L3Model.load(p), "hazır model (deneydeki en iyi ayar)")
                    return
                except Exception:   # noqa: BLE001
                    pass
        self.model_lbl.setText("<b>Model yok.</b> 'Kendi verimle eğit' ile bir model kur.")

    def open_model(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Model aç", str(RESULTS), "Model (*.pkl)")
        if p:
            try:
                self.set_model(L3Model.load(p), Path(p).name)
            except Exception as exc:   # noqa: BLE001
                QtWidgets.QMessageBox.warning(self, "Model açılamadı", str(exc))

    def save_model(self):
        if not self.model:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Modeli kaydet", "l3_model.pkl", "Model (*.pkl)")
        if p:
            self.model.save(p)
            self.statusBar().showMessage(f"Kaydedildi: {p}", 5000)

    def export_dbc(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "DBC dışa aktar", "bap09_l3.dbc", "CAN DBC (*.dbc)")
        if p:
            Path(p).write_text(to_dbc("all"), encoding="utf-8")
            self.statusBar().showMessage(f"DBC kaydedildi: {p}", 5000)

    # ---------------- mod
    def mode_changed(self, i):
        self.stack.setCurrentIndex(i)
        self.mode_desc.setText(self.MODES[i][1])
        self.go.setText(["Simülasyonu başlat", "Bağlan ve izle", "Göndermeye başla", "Eğit"][i])
        self.p_uart.save_btn.setEnabled(bool(self.last_rows))

    def busy(self, on: bool):
        self.go.setEnabled(not on)
        self.stop.setEnabled(on)
        self.mode_list.setEnabled(not on)
        self.stack.setEnabled(not on)

    # ---------------- başlat / durdur
    def start(self):
        i = self.mode_list.currentRow()
        if i == 3:
            return self.train()
        if self.model is None:
            QtWidgets.QMessageBox.information(self, "Model yok", "Önce 'Kendi verimle eğit' ile bir model kur ya da model aç.")
            return
        try:
            if i == 0:
                scen = self.p_sim.scen.currentData()
                df = simulate(scen, self.p_sim.seed.value(), 900, 300 if scen != "normal" else None, 300)
                self.source = SimSource(df, self.p_sim.speed.currentData())
            elif i == 1:
                port = self.p_uart.port.currentText().strip()
                if not port:
                    raise RuntimeError("Port seçilmedi. Kartı tak ve ↻ ile listeyi yenile.")
                self.source = UartSource(port, self.p_uart.baud.currentData(), self.model.all_signals)
            else:
                port = self.p_tx.port.currentText().strip()
                if not port:
                    raise RuntimeError("Port seçilmedi.")
                scen = self.p_tx.scen.currentData()
                df = simulate(scen, 0, 900, 300 if scen != "normal" else None, 300)
                cols = self.model.all_signals if self.p_tx.what.currentData() == "model" else list(UART_TO_SIG.values())
                self.source = TxSource(port, self.p_tx.baud.currentData(), df, self.p_tx.hz.currentData(), cols)
        except Exception as exc:   # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Başlatılamadı", str(exc))
            return
        self.online = OnlineL3(self.model)
        self.seen: set[str] = set()
        self.monitor.reset(self.model)
        if getattr(self.source, "onset", None) is not None:
            self.monitor.add_onset(self.source.onset / 60)      # simülasyonda zaman 0'dan başlar
        self.busy(True)
        self.timer.start(150)

    def halt(self):
        self.timer.stop()
        if self.source is not None:
            if isinstance(self.source, UartSource) and self.source.rows:
                self.last_rows = self.source.rows
            try:
                self.source.close()
            except Exception:   # noqa: BLE001
                pass
        self.source = None
        self.busy(False)
        self.p_uart.save_btn.setEnabled(bool(self.last_rows))
        if self.last_rows and self.mode_list.currentRow() == 1:
            self.progress.setText(f"Kayıt hazır: {len(self.last_rows):,} satır. 'Son kaydı CSV olarak kaydet' ile sakla.")

    def tick(self):
        on = self.online

        def sink(t, vals):
            if self.monitor.t_origin is None:
                self.monitor.t_origin = t
            self.seen.update(vals)
            on.push(t, vals)
        try:
            finished, text = self.source.poll(sink)
        except Exception as exc:   # noqa: BLE001
            self.halt()
            QtWidgets.QMessageBox.warning(self, "Bağlantı hatası", str(exc))
            return
        missing = [s for s in self.model.signals if s not in self.seen]
        warn = ""
        if isinstance(self.source, UartSource) and self.source.n_ok > 20 and missing:
            warn = (f"\n⚠ Model {len(self.model.signals)} etkin sinyal bekliyor, gelen veride {len(missing)} tanesi yok "
                    f"(ör. {', '.join(missing[:3])}). Sonuçlar anlamsız olur: kaydı al → 'Kendi verimle eğit'.")
        self.progress.setText(text + warn)
        self.monitor.update_from(on, text, (len(on.buf), on.cfg.win))
        if finished:
            self.halt()
            self.progress.setText(text + " · bitti")

    def save_recording(self):
        if not self.last_rows:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Kaydı kaydet", f"uart_kayit_{time.strftime('%Y%m%d_%H%M')}.csv", "CSV (*.csv)")
        if p:
            pd.DataFrame(self.last_rows).ffill().fillna(0).to_csv(p, index=False)
            self.statusBar().showMessage(f"Kaydedildi: {p}", 5000)

    # ---------------- eğitim
    def train(self):
        tp = self.p_train
        chosen = tp.chosen()
        if not chosen:
            QtWidgets.QMessageBox.information(self, "Sinyal yok", "En az bir sinyal işaretle.")
            return
        src = tp.src.currentData()
        files = [tp.files.item(i).text() for i in range(tp.files.count())]
        if src == "csv" and not files:
            QtWidgets.QMessageBox.information(self, "Dosya yok", "Normal sürüş kaydı (CSV) ekle.")
            return
        method, latch_min, hz = tp.method.currentData(), tp.latch.value(), tp.hz.value()

        def job(report):
            sigs = list(chosen)
            temps = tuple(s for s in sigs if (s in SIGNALS and SIGNALS[s][0].unit == "degC") or "sicak" in s.lower() or "temp" in s.lower())
            cfg = L3Config(cm_signals=temps if len(temps) >= 3 else (), env_margin=0.25,
                           latch_clear=int(latch_min * 60 / 10))
            if src == "sim":
                train, calib = [], []
                for i in range(12):
                    report(f"Normal sürüş simüle ediliyor… {i + 1}/15 saat"); train.append(simulate("normal", 1000 + i, 3600))
                for i in range(3):
                    report(f"Normal sürüş simüle ediliyor… {13 + i}/15 saat"); calib.append(simulate("normal", 1100 + i, 3600))
            else:
                report("Dosyalar okunuyor…")
                dfs = [read_table(f, hz) for f in files]
                if len(dfs) == 1:
                    d = dfs[0]; cut = int(len(d) * .8)
                    train, calib = [d.iloc[:cut]], [d.iloc[cut:]]
                else:
                    n_cal = 1 if len(dfs) < 6 else min(len(dfs) - 3, max(2, round(len(dfs) * 0.2)))
                    train, calib = dfs[:-n_cal], dfs[-n_cal:]
            miss = [s for s in sigs if not all(s in d for d in train + calib)]
            if miss:
                raise RuntimeError("Dosyalarda olmayan sinyaller: " + ", ".join(miss[:10]))
            report("Pencereler ve öznitelikler çıkarılıyor…")
            Ftr = np.concatenate([session_features(d, sigs, cfg)[0] for d in train])
            Fca = np.concatenate([session_features(d, sigs, cfg)[0] for d in calib])
            need = cfg.win / cfg.fs
            if len(Ftr) < 10 or len(Fca) < 5:
                raise RuntimeError(f"Veri çok kısa: {len(Ftr)} eğitim, {len(Fca)} ölçekleme penceresi. "
                                   f"Her pencere {need:.0f} s; en az ~5 dk eğitim + ~2 dk ölçekleme verisi gerekir.")
            report(f"{len(Ftr)} eğitim penceresiyle Isolation Forest eğitiliyor…")
            return L3Model(method, sigs, chosen, cfg).fit(Ftr, Fca)

        self.busy(True)
        self.stop.setEnabled(False)
        self.worker = Worker(job)
        self.worker.progress.connect(tp.status.setText)
        self.worker.done.connect(self._trained)
        self.worker.failed.connect(self._train_failed)
        self.worker.start()

    def _trained(self, m: L3Model):
        self.busy(False)
        self.set_model(m, "yeni eğitildi (kaydetmeyi unutma)")
        dropped = f" Sabit olduğu için atılan: {', '.join(m.dropped)}." if m.dropped else ""
        self.p_train.status.setText(f"✔ Model hazır ({m.train_time_s:.1f} s).{dropped} "
                                    "Şimdi soldan bir iş seçip başlatabilirsin.")

    def _train_failed(self, msg: str):
        self.busy(False)
        self.p_train.status.setText("")
        QtWidgets.QMessageBox.warning(self, "Eğitim başarısız", msg.strip().splitlines()[-1])

    def closeEvent(self, e):
        self.halt()
        super().closeEvent(e)


STYLE = """
QWidget { font-size: 13px; }
QLabel#title { font-size: 20px; font-weight: 600; color: #1f4e79; }
QLabel#hint { color: #556; font-size: 12px; }
QLabel#cap { color: #667; font-size: 12px; }
QLabel#val { font-size: 22px; font-weight: 600; color: #1d2733; }
QLabel#cause { font-size: 14px; padding: 6px 2px; }
QLabel#lamp { color: white; font-size: 22px; font-weight: 700; border-radius: 10px; }
QListWidget#modes { font-size: 15px; border: 1px solid #ccd3db; border-radius: 8px; }
QListWidget#modes::item { height: 44px; padding-left: 8px; }
QListWidget#modes::item:selected { background: #1f4e79; color: white; border-radius: 6px; }
QPushButton#primary { background: #1f4e79; color: white; font-weight: 600; border-radius: 6px; }
QPushButton#primary:disabled { background: #9aa8b6; }
QGroupBox { font-weight: 600; }
"""


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    w = Main()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
