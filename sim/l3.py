"""L3 ariza tespiti hatti (basvurudaki 12 adim).

  pencereleme (60 s / 10 s, 10 Hz -> 600 ornek)
  -> oznitelik (sinyal basina 6: ort, std, min, maks, degisim hizi, otokor.)
  -> model: 'single' (tek IF) | 'board' (kart bazli IF) | 'board_env' (kart bazli IF + zarf)
  -> olcekleme: s' = 0.35 (s - medyan_egitim) / (p99_dogrulama - medyan_egitim), [0,1]
  -> zarf: r = tasma / (maks - min); r > 0 ise s_zarf = 0.35 + 0.30 r / 0.25
  -> s_k = max(s'_IF, s_zarf); s = max_k s_k; k* = argmax
  -> dogrulama: art arda 3 pencere s >= 0.65 -> alarm (esik altinda sayac sifirlanir)
  -> yerellestirme: k* kartinin sinyalleri zarf tasmasi / z-sapma ile siralanir.

Girdi: 't_ms' sutunu ve sinyal sutunlari olan tablo (herhangi bir hizda);
10 Hz izgaraya son-deger-tutma ile yeniden orneklenir.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import pickle
import time

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest

FEATS = ("ort", "std", "min", "maks", "degisim", "otokor")
ENV_FEATS = ("ort", "std", "degisim")
METHODS = {
    "single": "Tek IF",
    "board": "Kart bazlı IF",
    "board_env": "Kart bazlı IF + zarf",
    "env_only": "Yalnız zarf",
}


@dataclass
class L3Config:
    fs: float = 10.0
    window_s: float = 60.0
    step_s: float = 10.0
    ac_lag_s: float = 1.0
    n_estimators: int = 200
    max_samples: int = 256
    t_watch: float = 0.35
    t_alarm: float = 0.65
    confirm: int = 3
    env_full: float = 0.25        # zarf bu oranda asilinca skor t_alarm'a ulasir
    # Ortak mod (ortam) kompanzasyonu: bu sinyallerden her anda kendi medyanlari
    # cikarilir. Sicakliklar icin: ortam degisimi hepsini birlikte kaydirir, tek
    # kartin isinmasi medyani neredeyse degistirmez. Bos = basvurudaki hali.
    cm_signals: tuple = ()
    # Zarf payi: [min - p*w, maks + p*w]. 0 = basvurudaki hali (egitimde gorulen kesin aralik).
    env_margin: float = 0.0
    # Alarm kilidi: 0 = basvurudaki hali (s esik altina inince sayac sifirlanir, alarm duser).
    # N > 0: alarm caldiktan sonra skor art arda N pencere izleme esiginin (0.35) altinda
    # kalmadikca alarm acik kalir (10 s adimda 180 = 30 dk). Yavas arizalar kendiliginden duzelmez.
    latch_clear: int = 0
    # Uyarilma kapisi: ((kart, sinyal, oznitelik, egitim_yuzdeligi), ...). Kartin sayaci yalniz
    # sinyal[oznitelik] >= egitimdeki o yuzdelik oldugunda guncellenir; aksi pencerede sayac
    # ne artar ne sifirlanir (kart "uyarilmamis", bilgi yok). Bos = basvurudaki hali.
    # Doluysa sayac kart basinadir (alarm: herhangi bir kartin sayaci = confirm).
    gates: tuple = ()

    @property
    def win(self) -> int:
        return int(round(self.window_s * self.fs))

    @property
    def step(self) -> int:
        return int(round(self.step_s * self.fs))


# ------------------------------------------------------------------ pencere
def to_grid(df: pd.DataFrame, signals: list[str], fs: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """t_ms'e gore fs Hz izgaraya son-deger-tutma ile ornekle."""
    t = df["t_ms"].to_numpy(float) / 1000.0
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / fs)
    idx = np.clip(np.searchsorted(t, grid + 1e-9, side="right") - 1, 0, len(t) - 1)
    return grid, df[signals].to_numpy(float)[idx]


def common_mode(x: np.ndarray, signals: list[str], cfg: L3Config) -> np.ndarray:
    idx = [i for i, s in enumerate(signals) if s in cfg.cm_signals]
    if len(idx) >= 3:
        x = x.copy()
        x[:, idx] -= np.median(x[:, idx], axis=1, keepdims=True)
    return x


def features(x: np.ndarray, cfg: L3Config) -> np.ndarray:
    """x: (T, S) -> (n_pencere, S, 6)."""
    if len(x) < cfg.win:
        return np.empty((0, x.shape[1], len(FEATS)))
    w = sliding_window_view(x, cfg.win, axis=0)[:: cfg.step]       # (n, S, win)
    return window_features(w, cfg)


def window_features(w: np.ndarray, cfg: L3Config) -> np.ndarray:
    mean = w.mean(-1)
    std = w.std(-1)
    rate = np.abs(np.diff(w, axis=-1)).mean(-1) * cfg.fs
    lag = int(round(cfg.ac_lag_s * cfg.fs))
    c = w - mean[..., None]
    a, b = c[..., :-lag], c[..., lag:]
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        ac = np.where(den > 1e-12, (a * b).sum(-1) / den, 1.0)
    return np.stack([mean, std, w.min(-1), w.max(-1), rate, ac], -1)


def session_features(df: pd.DataFrame, signals: list[str], cfg: L3Config):
    """Bir oturumun pencere oznitelikleri ve pencere bitis zamanlari [s]."""
    grid, x = to_grid(df, signals, cfg.fs)
    F = features(common_mode(x, signals, cfg), cfg)
    t_end = grid[0] + (np.arange(len(F)) * cfg.step + cfg.win) / cfg.fs
    return F, t_end


# ------------------------------------------------------------------ model
class L3Model:
    def __init__(self, method: str, signals: list[str], boards: dict[str, str],
                 cfg: L3Config | None = None, seed: int = 0):
        assert method in METHODS
        self.method, self.cfg, self.seed = method, cfg or L3Config(), seed
        self.all_signals = list(signals)
        self.boards_of = dict(boards)          # sinyal -> kart

    # -- egitim
    def fit(self, F_train: np.ndarray, F_calib: np.ndarray):
        """F_*: (n, S, 6), self.all_signals sirasinda."""
        t0 = time.perf_counter()
        # egitimde sabit kalan sinyaller atilir (bilgi tasimaz, zarf genisligi 0 olur)
        rng_ = np.ptp(F_train[:, :, 0], axis=0) + F_train[:, :, 1].max(0)
        self.keep = np.flatnonzero(rng_ > 0)
        self.signals = [self.all_signals[i] for i in self.keep]
        self.dropped = [s for s in self.all_signals if s not in self.signals]
        Ft, Fc = F_train[:, self.keep], F_calib[:, self.keep]
        self.mu = Ft.mean(0)
        self.sd = Ft.std(0) + 1e-9
        lo, hi = Ft.min(0), Ft.max(0)
        pad = self.cfg.env_margin * (hi - lo)
        self.env_lo, self.env_hi = lo - pad, hi + pad
        self.env_w = np.maximum(hi - lo, 1e-9)          # tasma orani hep ham genislige gore
        if self.method == "single":
            self.groups = {"Tümü": np.arange(len(self.signals))}
        else:
            order = []
            for s in self.signals:
                if self.boards_of[s] not in order:
                    order.append(self.boards_of[s])
            self.groups = {b: np.array([i for i, s in enumerate(self.signals) if self.boards_of[s] == b])
                           for b in order}
        self.models, self.calib = {}, {}
        if self.method != "env_only":
            for k, (g, idx) in enumerate(self.groups.items()):
                m = IsolationForest(n_estimators=self.cfg.n_estimators, max_samples=min(self.cfg.max_samples, len(Ft)),
                                    random_state=self.seed + k)
                Xt = Ft[:, idx].reshape(len(Ft), -1)
                m.fit(Xt)
                raw_t = -m.score_samples(Xt)
                raw_c = -m.score_samples(Fc[:, idx].reshape(len(Fc), -1))
                self.models[g] = m
                self.calib[g] = (float(np.median(raw_t)), float(np.percentile(raw_c, 99)))
        self.gate_thr = {}
        for board, sig, feat, q in self.cfg.gates:
            if sig in self.all_signals and board in self.groups:
                j, fi = self.all_signals.index(sig), FEATS.index(feat)
                self.gate_thr[board] = (j, fi, float(np.quantile(F_train[:, j, fi], q)))
        self.train_time_s = time.perf_counter() - t0
        return self

    # -- skor
    def _scale(self, raw, g):
        med, p99 = self.calib[g]
        return np.clip(self.cfg.t_watch * (raw - med) / max(p99 - med, 1e-12), 0, 1)

    def overflow(self, F: np.ndarray) -> np.ndarray:
        """Zarf tasmasi r, (n, S, 6). Zarf oznitelikleri disinda 0."""
        w = getattr(self, "env_w", np.maximum(self.env_hi - self.env_lo, 1e-9))
        r = np.maximum(np.maximum(self.env_lo - F, F - self.env_hi), 0) / w
        mask = np.array([f in ENV_FEATS for f in FEATS])
        return r * mask

    def score(self, F_all: np.ndarray) -> dict:
        """F_all: (n, S_all, 6). Donus: s (n,), S_k (n, K), kstar (n,), s_if, s_env."""
        F = F_all[:, self.keep]
        n = len(F)
        names = list(self.groups)
        s_if = np.zeros((n, len(names)))
        s_env = np.zeros((n, len(names)))
        r = self.overflow(F) if self.method in ("board_env", "env_only") else None
        for k, g in enumerate(names):
            idx = self.groups[g]
            if self.method != "env_only":
                s_if[:, k] = self._scale(-self.models[g].score_samples(F[:, idx].reshape(n, -1)), g)
            if r is not None:
                rk = r[:, idx].reshape(n, -1).max(1)
                s_env[:, k] = np.where(rk > 0, np.clip(self.cfg.t_watch + (self.cfg.t_alarm - self.cfg.t_watch)
                                                       * rk / self.cfg.env_full, 0, 1), 0)
        S = np.maximum(s_if, s_env)
        if self.method == "single":
            # tek modelde kart bilgisi yok: en buyuk |z| sapmasi olan sinyalin karti
            z = np.abs((F - self.mu) / self.sd).max(-1)
            kstar_names = [self.boards_of[self.signals[i]] for i in z.argmax(1)] if n else []
        else:
            kstar_names = [names[i] for i in S.argmax(1)] if n else []
        gate = np.ones((n, len(names)), bool)
        for board, (j, fi, thr) in getattr(self, "gate_thr", {}).items():
            gate[:, names.index(board)] = F_all[:, j, fi] >= thr
        return dict(s=S.max(1) if n else np.zeros(0), S=S, boards=names, kstar=kstar_names,
                    s_if=s_if, s_env=s_env, gate=gate)

    # -- dogrulama (sayac)
    def confirm(self, s: np.ndarray) -> tuple[np.ndarray, list[int]]:
        """Sayac ve alarm olaylari (alarmin acildigi pencere indeksleri)."""
        cnt, _, events = self.alarm_state(s)
        return cnt, events

    def alarm_from(self, sc: dict):
        """score() ciktisindan (sayac, alarm acik mi, olaylar); kapi tanimliysa kart basina sayac."""
        use_gate = bool(getattr(self, "gate_thr", {}))
        return self.alarm_state(sc["s"], sc["S"] if use_gate else None, sc["gate"] if use_gate else None)

    def alarm_state(self, s: np.ndarray, S: np.ndarray | None = None, gate: np.ndarray | None = None):
        """(sayac, alarm acik mi, alarm olaylari). Kilit icin cfg.latch_clear."""
        cnt = np.zeros(len(s), int)
        active = np.zeros(len(s), bool)
        events = []
        st = AlarmState(self.cfg)
        for i, v in enumerate(s):
            fired = st.step(float(v), None if S is None else S[i], None if gate is None else gate[i])
            cnt[i], active[i] = st.counter, st.active
            if fired:
                events.append(i)
        return cnt, active, events

    # -- yerellestirme
    def localize(self, F_win: np.ndarray, board: str, top: int = 5) -> list[dict]:
        """Tek pencere (S_all, 6) icin k* kartindaki sinyal siralamasi."""
        F = F_win[self.keep]
        r = self.overflow(F[None])[0]
        z = (F - self.mu) / self.sd
        idx = [i for i, s in enumerate(self.signals) if board in ("Tümü", self.boards_of[s])]
        rows = []
        for i in idx:
            j = int(np.argmax(r[i])) if r[i].max() > 0 else int(np.argmax(np.abs(z[i])))
            rows.append(dict(sinyal=self.signals[i], kart=self.boards_of[self.signals[i]],
                             oznitelik=FEATS[j], tasma_yuzde=float(100 * r[i].max()),
                             z=float(z[i, j]), yon="↑" if z[i, j] > 0 else "↓"))
        rows.sort(key=lambda d: (d["tasma_yuzde"], abs(d["z"])), reverse=True)
        return rows[:top]

    def save(self, path):
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path) -> "L3Model":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class AlarmState:
    """Dogrulama sayaci + (istege bagli) alarm kilidi; toplu ve canli kullanimda ortak."""

    def __init__(self, cfg: L3Config):
        self.cfg = cfg
        self.counter = 0
        self.active = False
        self.quiet = 0
        self.board_cnt = None

    def step(self, s: float, S_row=None, gate_row=None) -> bool:
        """Bir pencere skoru isle. Alarm bu pencerede acildiysa True."""
        c = self.cfg
        if S_row is None:
            self.counter = self.counter + 1 if s >= c.t_alarm else 0
        else:
            if self.board_cnt is None:
                self.board_cnt = np.zeros(len(S_row), int)
            hit = np.asarray(S_row) >= c.t_alarm
            g = np.asarray(gate_row, bool)
            self.board_cnt = np.where(g, np.where(hit, self.board_cnt + 1, 0), self.board_cnt)
            self.counter = int(self.board_cnt.max())
        if self.active:
            if c.latch_clear <= 0:
                self.active = self.counter >= c.confirm
            else:
                self.quiet = self.quiet + 1 if s < c.t_watch else 0
                if self.quiet >= c.latch_clear:
                    self.active, self.quiet = False, 0
            return False
        if self.counter == c.confirm or (c.latch_clear > 0 and self.counter >= c.confirm):
            self.active, self.quiet = True, 0
            return True
        return False


# ------------------------------------------------------------------ olasi neden
CAUSES = [
    ("n3_motor_akim", "↑", "Direksiyon akımı artışı → sıkışma / sürtünme"),
    ("n3_konum_aci", None, "Direksiyon konum yanıtı değişti → eyleyici yavaşladı"),
    ("n2_fren_konum", "↑", "Fren konumu komutsuz yükseliyor → konum sensörü kayması"),
    ("n2_gaz_konum", "↑", "Pedal boştayken gaz konumunda sıçrama → aralıklı sensör/kablo hatası"),
    ("rail_5v", "↓", "5 V besleme rayında düşme → regülatör / bağlantı"),
    ("role_sicaklik", "↑", "Röle sürücüsü ısınıyor → kontak direnci artışı"),
    ("bms_hucre_fark", "↑", "Hücreler arası gerilim farkı artıyor → hücre dengesizliği"),
    ("m_sicaklik", "↑", "Motor sıcaklığı yüksek → aşırı yük / soğutma"),
]


def likely_cause(ranked: list[dict]) -> str:
    for row in ranked[:3]:
        for key, yon, text in CAUSES:
            if key in row["sinyal"] and (yon is None or yon == row["yon"]):
                return text
    if ranked:
        r = ranked[0]
        return f"{r['sinyal']} ({r['oznitelik']}) eğitim aralığının {'üstünde' if r['yon'] == '↑' else 'altında'}"
    return "-"


# ------------------------------------------------------------------ canli akis
class OnlineL3:
    """UART / CAN canli akisi icin: ornekleri 10 Hz tampona alir, her adimda skorlar."""

    def __init__(self, model: L3Model, wait_all: bool = True):
        self.m = model
        self.cfg = model.cfg
        self.wait_all = wait_all
        self.buf: deque = deque(maxlen=self.cfg.win)
        self.last = {s: 0.0 for s in model.all_signals}
        self.seen: set[str] = set()
        self.required: set[str] = set(model.signals) | {s for s in model.cfg.cm_signals if s in model.all_signals}
        self.t0: float | None = None
        self.grid_k = 0
        self.alarm = AlarmState(self.cfg)
        self._latched_info: tuple[str, list[dict], str] | None = None
        self.history: list[dict] = []

    def _step_grid(self) -> dict | None:
        self.buf.append([self.last[s] for s in self.m.all_signals])
        self.grid_k += 1
        if self.grid_k >= self.cfg.win and (self.grid_k - self.cfg.win) % self.cfg.step == 0:
            return self._evaluate(self.t0 + self.grid_k / self.cfg.fs)
        return None

    def push(self, t_s: float, values: dict[str, float]) -> dict | None:
        """Yeni ornek ekle. Bir pencere tamamlanip skorlandiysa sonucu dondurur."""
        out = None
        if self.t0 is not None:
            # Yeni ornek gelmeden onceki izgara noktalarini ONCEKI degerle doldur (gercek ZOH)
            while self.t0 + self.grid_k / self.cfg.fs < t_s - 1e-9:
                res = self._step_grid()
                if res is not None:
                    out = res
        for k, v in values.items():
            if k in self.last:
                self.last[k] = v
                self.seen.add(k)
        if self.t0 is None:
            if self.wait_all and not self.required.issubset(self.seen):
                return None
            self.t0 = t_s
        while self.t0 + self.grid_k / self.cfg.fs <= t_s + 1e-9:
            res = self._step_grid()
            if res is not None:
                out = res
        return out

    def _evaluate(self, t_end):
        w = common_mode(np.asarray(self.buf), self.m.all_signals, self.cfg).T[None]   # (1, S, win)
        F = window_features(w, self.cfg)
        sc = self.m.score(F)
        s = float(sc["s"][0])
        gated = bool(getattr(self.m, "gate_thr", {}))
        alarm = self.alarm.step(s, sc["S"][0] if gated else None, sc["gate"][0] if gated else None)
        k = sc["kstar"][0]
        rank = self.m.localize(F[0], k) if s >= self.cfg.t_watch else []
        cause = likely_cause(rank) if rank else ""
        if alarm or (self.alarm.active and self.alarm.counter >= self.cfg.confirm):
            if not rank:
                rank = self.m.localize(F[0], k)
                cause = likely_cause(rank)
            self._latched_info = (k, rank, cause)
        elif self.alarm.active and self._latched_info is not None:
            k, rank, cause = self._latched_info
        elif not self.alarm.active:
            self._latched_info = None
        rec = dict(t=t_end, s=s, kstar=k, counter=self.alarm.counter, alarm=alarm, active=self.alarm.active,
                   S=dict(zip(sc["boards"], sc["S"][0].round(3).tolist())),
                   ranked=rank, cause=cause)
        self.history.append(rec)
        return rec
