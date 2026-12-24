"""BAP09 L3 teknik figürleri (T1–T7).

Kaynak: claude.ai sohbetindeki gorseller.py. Bu sürümde değişenler:
  - Çıktı: sim/figures/ ; font Arial (macOS), yoksa Liberation Sans / DejaVu Sans.
  - T4: eğitim 12 sa, ölçekleme 3 oturum (deneydeki en iyi bütçe).
  - T5: kart grupları ve sinyal sayıları kaydedilen en iyi modelden (37 sinyal).
  - T6: 250 kbit/s, 20/10 Hz, zarf payı ve ortam kompanzasyonu, gerçek bütçe.
  - T7: temsili skorlar yerine gerçek bir F1 simülasyon koşusu + en iyi model.
T1–T4 yöntemi anlatan şematik figürlerdir (rastgele 2B/1B veri).
T7 SENTETİK veridir; gerçek araç verisi değildir.

    .venv/bin/python sim/figures/gorseller.py
"""

from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from generate import simulate  # noqa: E402
from l3 import L3Model, likely_cause, session_features  # noqa: E402

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10.5,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": 220})
BLUE, GREY, RED, AMB, GRN, PUR = "#1f4e79", "#8a8a8a", "#b22222", "#c68a00", "#2e7d32", "#5e4b8b"
OUT = str(HERE) + "/"
MODEL_CANDIDATES = [
    HERE.parent / "results" / "model_tumu_ortam_komp_25_pay_12_sa_egitim_3_sa_olcekleme.pkl",
    HERE.parent / "results" / "model_tumu_ortam_komp_25_pay_12_sa_egitim_3_sa_olcekleme_30_dk_alarm_kilidi.pkl",
]
MODEL = next((p for p in MODEL_CANDIDATES if p.exists()), MODEL_CANDIDATES[0])
rng = np.random.default_rng(7)


def c(n):
    return 2 * (np.log(n - 1) + 0.5772156649) - 2 * (n - 1) / n


def bands(ax):
    ax.axhspan(0, .35, color="#e8f0e3", zorder=0); ax.axhspan(.35, .65, color="#f9f0d6", zorder=0)
    ax.axhspan(.65, 1, color="#f6dcdc", zorder=0)
    ax.axhline(.35, ls="--", c=AMB, lw=1); ax.axhline(.65, ls="--", c=RED, lw=1)


# ---------- T1: yalıtma ilkesi ----------
X = rng.normal(0, 1, (256, 2)) @ np.array([[1, .35], [0, .8]])
xo, xi = np.array([3.4, 2.9]), X[np.argmin(np.linalg.norm(X - X.mean(0), axis=1))]
Xa = np.vstack([X, xo])


def isolate(pt, data, r, rec=False):
    lo, hi = data.min(0) - .3, data.max(0) + .3
    d, h, lines = data, 0, []
    while len(d) > 1 and h < 40:
        f = r.integers(2); a, b = d[:, f].min(), d[:, f].max()
        if a == b: break
        s = r.uniform(a, b)
        if rec: lines.append((f, s, lo.copy(), hi.copy()))
        if pt[f] < s: d = d[d[:, f] < s]; hi[f] = s
        else: d = d[d[:, f] >= s]; lo[f] = s
        h += 1
    return h + (c(len(d)) if len(d) > 1 else 0), lines, (lo, hi)


def pick(pt, want):
    for sd in range(2000):
        h, L, box = isolate(pt, Xa, np.random.default_rng(sd), True)
        if want(h): return h, L, box


fig, ax = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.25]})
for k, (pt, want, col, ttl) in enumerate([(xo, lambda h: h == 4, RED, "(a) Ayrık nokta $x_o$"),
                                          (xi, lambda h: 11 <= h <= 13, BLUE, "(b) Normal nokta $x_i$")]):
    h, L, box = pick(pt, want)
    ax[k].scatter(X[:, 0], X[:, 1], s=7, c=GREY, alpha=.6)
    for f, s, lo, hi in L:
        if f == 0: ax[k].plot([s, s], [lo[1], hi[1]], c=col, lw=1)
        else: ax[k].plot([lo[0], hi[0]], [s, s], c=col, lw=1)
    lo, hi = box
    ax[k].add_patch(Rectangle(lo, *(hi - lo), fc=col, alpha=.12))
    ax[k].scatter(*pt, s=70, c=col, edgecolor="k", zorder=5)
    ax[k].set_title(f"{ttl}: {int(round(h))} bölmede yalıtıldı", loc="left")
    ax[k].set_xlabel("öznitelik 1 (ör. direksiyon akımı ort.)"); ax[k].set_ylabel("öznitelik 2 (ör. konum hatası std.)")
    ax[k].set_xlim(-3.5, 4.3); ax[k].set_ylim(-3, 3.8)
T = 400; ho = [isolate(xo, Xa, np.random.default_rng(1000 + t))[0] for t in range(T)]
hi_ = [isolate(xi, Xa, np.random.default_rng(5000 + t))[0] for t in range(T)]
t = np.arange(1, T + 1)
ax[2].plot(t, np.cumsum(ho) / t, c=RED, lw=2, label=f"$x_o$ → E[h] ≈ {np.mean(ho):.1f}")
ax[2].plot(t, np.cumsum(hi_) / t, c=BLUE, lw=2, label=f"$x_i$ → E[h] ≈ {np.mean(hi_):.1f}")
ax[2].axhline(c(256), c="k", ls=":", lw=1); ax[2].text(T * .55, c(256) + .3, f"c(256) = {c(256):.2f}")
ax[2].set_xscale("log"); ax[2].set_xlabel("ağaç sayısı t"); ax[2].set_ylabel("ortalama yol uzunluğu E[h(x)]")
ax[2].set_title("(c) Ağaç sayısı arttıkça E[h] yakınsar", loc="left"); ax[2].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT + "T1_yalitma_ilkesi.png"); plt.close()
Eho, Ehi = np.mean(ho), np.mean(hi_)

# ---------- T2: skor fonksiyonu ----------
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
cn = c(256); E = np.linspace(0, 2.2 * cn, 400); s = 2 ** (-E / cn)
ax[0].plot(E, s, c="k", lw=2)
for v, col, lab in [(Eho, RED, "$x_o$"), (Ehi, BLUE, "$x_i$")]:
    sv = 2 ** (-v / cn); ax[0].plot([v, v], [0, sv], c=col, ls="--", lw=1); ax[0].plot([0, v], [sv, sv], c=col, ls="--", lw=1)
    ax[0].scatter(v, sv, c=col, s=60, zorder=5, edgecolor="k"); ax[0].text(v + .4, sv + .03, f"{lab}: s = {sv:.2f}", color=col)
ax[0].axvline(cn, c=GREY, lw=.8); ax[0].text(cn + .3, .93, "E[h] = c(n) → s = 0,5")
ax[0].set_xlabel("E[h(x)]  (n = 256 örnekli ağaçlar)"); ax[0].set_ylabel("ham skor  s(x) = 2^(−E[h(x)]/c(n))")
ax[0].set_ylim(0, 1.02); ax[0].set_xlim(0, E[-1])
ax[0].set_title("(a) Yol uzunluğundan ham skora", loc="left")
n = np.logspace(np.log10(2.5), 4, 200); ax[1].plot(n, c(n), c=PUR, lw=2)
ax[1].scatter(256, cn, c=PUR, zorder=5); ax[1].text(300, cn - 1.3, f"n=256 → {cn:.2f}")
ax[1].set_xscale("log"); ax[1].set_xlabel("alt örnek boyutu n"); ax[1].set_ylabel("c(n)")
ax[1].set_title("(b) Normalizasyon terimi c(n) = 2H(n−1) − 2(n−1)/n", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "T2_skor_fonksiyonu.png"); plt.close()


# ---------- ortak: kalibrasyon yardımcıları ----------
def calib(train, val, model):
    raw_tr, raw_va = -model.score_samples(train), -model.score_samples(val)
    med, p99 = np.median(raw_tr), np.percentile(raw_va, 99)
    return med, p99, raw_tr, raw_va


def scale(raw, med, p99): return np.clip(.35 * (raw - med) / (p99 - med), 0, 1)
def env_score(r): return np.where(r > 0, np.clip(.35 + .30 * r / .25, 0, 1), 0)


# ---------- T3: neden zarf ----------
tr = rng.normal(55, 4, (4000, 1)); va = rng.normal(55, 4, (1000, 1))
m = IsolationForest(n_estimators=200, max_samples=256, random_state=0).fit(tr)
med, p99, *_ = calib(tr, va, m)
x = np.linspace(30, 95, 600)[:, None]
sif = scale(-m.score_samples(x), med, p99)
lo, hi = tr.min(), tr.max(); w = hi - lo
r = np.maximum(np.maximum(lo - x[:, 0], x[:, 0] - hi), 0) / w
comb = np.maximum(sif, env_score(r))
fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 2.2]})
ax[0].hist(tr[:, 0], bins=60, color=GREY, alpha=.8); ax[0].axvspan(lo, hi, color=GRN, alpha=.08)
ax[0].set_ylabel("pencere sayısı"); ax[0].set_title("(a) Eğitim verisi: kart sıcaklığı ortalaması (normal sürüş, temsili)", loc="left")
ax[0].text(hi + .5, ax[0].get_ylim()[1] * .6, "öğrenilen zarf\n[min, maks]", color=GRN)
bands(ax[1]); ax[1].set_ylim(0, 1.02)
ax[1].plot(x, sif, c=GREY, lw=2, label="yalnız Isolation Forest (ölçeklenmiş)")
ax[1].plot(x, comb, c=BLUE, lw=2.2, label="IF + öğrenilmiş zarf: max(s_IF, s_zarf)")
for v in (lo, hi): ax[1].axvline(v, c=GRN, lw=1)
ax[1].axvline(hi + .25 * w, c=RED, lw=.8, ls=":"); ax[1].text(hi + .25 * w + .5, .05, "zarf %25 aşıldı → 0,65", color=RED)
ax[1].annotate("IF skoru doyuma ulaşır:\naralığın dışı, uçtaki normal noktalardan\ndaha 'anomali' görünmez",
               xy=(88, sif[-60]), xytext=(70, .82), arrowprops=dict(arrowstyle="->"), fontsize=9.5)
ax[1].set_xlabel("öznitelik değeri (°C)"); ax[1].set_ylabel("anomali skoru")
ax[1].set_title("(b) Aralık dışına taşan tek sinyalli yavaş arızada skorun davranışı", loc="left"); ax[1].legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(OUT + "T3_neden_zarf.png"); plt.close()

# ---------- T4: ölçekleme ----------
d = 24; A = rng.normal(0, 1, (d, d)) * .3 + np.eye(d)
tr = rng.normal(0, 1, (14400, d)) @ A; va = rng.normal(0, 1, (3600, d)) @ A
m = IsolationForest(n_estimators=200, max_samples=256, random_state=1).fit(tr)
med, p99, raw_tr, raw_va = calib(tr, va, m)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
ax[0].hist(raw_tr, bins=80, color=GREY, alpha=.7, density=True, label="eğitim (12 saat)")
ax[0].hist(raw_va, bins=80, color=BLUE, alpha=.45, density=True, label="ayrı ölçekleme (3 oturum)")
ax[0].axvline(med, c="k", lw=1.5); ax[0].text(med, ax[0].get_ylim()[1] * .92, " medyan", ha="left")
ax[0].axvline(p99, c=AMB, lw=1.5); ax[0].text(p99, ax[0].get_ylim()[1] * .75, " %99'luk dilim", color=AMB)
ax[0].set_xlabel("ham skor s(x)"); ax[0].set_ylabel("yoğunluk"); ax[0].legend(frameon=False, loc="upper right", fontsize=9)
ax[0].set_title("(a) Normal veride ham skor dağılımı (temsili)", loc="left")
rr = np.linspace(med - .03, med + 3.2 * (p99 - med), 300); bands(ax[1])
ax[1].plot(rr, scale(rr, med, p99), c=BLUE, lw=2.2)
ax[1].scatter([med, p99], [0, .35], c=["k", AMB], zorder=5, s=50)
ax[1].text(med + .002, .04, "medyan → 0"); ax[1].text(p99 + .002, .30, "p99 → 0,35", color=AMB)
ax[1].set_ylim(0, 1.02); ax[1].set_xlabel("ham skor s(x)"); ax[1].set_ylabel("ölçeklenmiş skor")
ax[1].set_title("(b) s' = 0,35·(s − medyan)/(p99 − medyan), [0,1]'e kırpılır", loc="left", fontsize=10)
rp = np.linspace(.0005, .6, 300); bands(ax[2]); ax[2].plot(rp * 100, env_score(rp), c=PUR, lw=2.2); ax[2].text(1, .05, "zarf içinde: s_zarf = 0", fontsize=9)
ax[2].scatter([0, 25], [.35, .65], c=PUR, zorder=5); ax[2].text(26, .6, "%25 taşma → 0,65")
ax[2].set_ylim(0, 1.02); ax[2].set_xlabel("zarf taşması  r = taşma / (maks − min)  [%]"); ax[2].set_ylabel("zarf skoru s_zarf")
ax[2].set_title("(c) Zarf terimi (zarf ±%25 paylı): s_kart = max(s'_IF, s_zarf)", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "T4_olcekleme.png"); plt.close()

# ---------- gerçek model: kart grupları ----------
M = L3Model.load(MODEL)
SHORT = {"Motor sür.": "Motor sür.", "BMS": "BMS"}
groups = [(g, len(idx)) for g, idx in M.groups.items()]
order = ["N1 Ön ayd.", "N2 Pedal", "N3 Direksiyon", "N4 Ön panel", "N5 Arka ayd.", "N6 Ana kart", "Motor sür.", "BMS"]
groups.sort(key=lambda g: order.index(g[0]) if g[0] in order else 99)
NSIG = sum(n for _, n in groups)

# ---------- T5: öznitelik çıkarımı ----------
feats = ["ort.", "std", "min", "maks", "değişim hızı", "otokor. (1 s)"]
fig = plt.figure(figsize=(14, 5.6)); gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1])
a0 = fig.add_subplot(gs[0])
df_n = simulate("normal", 3, 200)
tt = df_n.t_ms.to_numpy()[::2] / 1000; sig = df_n.n3_motor_akim.to_numpy()[::2]
a0.plot(tt, sig, c=BLUE, lw=.8)
top = sig.max() * 1.15
for k, st in enumerate(range(0, 121, 10)):
    y = top + .05 * sig.max() * k; a0.plot([st, st + 60], [y, y], c=PUR if k else RED, lw=2.2 if k == 0 else 1.2, alpha=1 if k == 0 else .6)
a0.axvspan(0, 60, color=RED, alpha=.06)
yt = top + .05 * sig.max() * 13.5
a0.text(1, yt, "pencere 1 (60 s)", color=RED); a0.text(62, yt, "her 10 s'de bir yeni pencere → 13 pencere / 3 dk", color=PUR)
a0.set_ylim(0, yt * 1.08); a0.set_xlim(0, 182); a0.set_xlabel("zaman (s)"); a0.set_ylabel("N3 direksiyon motor akımı (A)")
a0.set_title("(a) Kayan pencere: 60 s uzunluk, 10 s adım (10 Hz → 600 örnek/pencere) — sentetik", loc="left")
a1 = fig.add_subplot(gs[1]); Mx = rng.normal(0, 1, (NSIG, 6))
im = a1.imshow(Mx, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
a1.set_xticks(range(6)); a1.set_xticklabels(feats, rotation=35, ha="right", fontsize=9)
yk = 0; ticks = []
for name, nsig in groups:
    a1.axhline(yk - .5, c="k", lw=1.2); ticks.append((yk + nsig / 2 - .5, f"{name} ({nsig})")); yk += nsig
a1.set_yticks([t_[0] for t_ in ticks]); a1.set_yticklabels([t_[1] for t_ in ticks], fontsize=9)
a1.set_title(f"(b) Bir pencerenin öznitelik matrisi\n{NSIG} sinyal × 6 öznitelik = {NSIG * 6} boyut; kart bazlı bölünür",
             loc="left", fontsize=10)
fig.colorbar(im, ax=a1, fraction=.04, label="normalize değer (temsili)")
fig.tight_layout(); fig.savefig(OUT + "T5_oznitelik_cikarimi.png"); plt.close()

# ---------- T6: güncellenmiş L3 mimarisi ----------
fig, ax = plt.subplots(figsize=(15, 7.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 7.2); ax.axis("off")


def box(x, y, w, h, txt, fc, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, weight="bold" if bold else None)


def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333"))


LB, LP, LG = "#dce8f4", "#e9e3f2", "#e6f0e1"
box(.2, 3.1, 1.6, 1, "CAN çerçeveleri\n250 kbit/s\n+ UART (rpm)", LB, 9)
box(2.2, 3.1, 1.7, 1, f"DBC ile çözme\n{NSIG} sinyal · 20/10 Hz\nms zaman damgası", LB, 9)
box(4.3, 3.1, 1.8, 1, "Ön işleme\n10 Hz'e örnekleme\nsıcaklık: ortam komp.\npencere 60 s / 10 s", LB, 8.5)
arr(1.8, 3.6, 2.2, 3.6); arr(3.9, 3.6, 4.3, 3.6)
ys = np.linspace(6.35, .35, len(groups))
for (name, nsig), y in zip(groups, ys):
    arr(6.1, 3.6, 6.5, y + .3)
    box(6.5, y, 1.5, .6, f"{name}\n{nsig}×6 = {nsig * 6}", LB, 8.5)
    box(8.3, y, 1.75, .6, "IF$_k$ → s'$_{IF}$\nzarf$_k$ → s$_{zarf}$", LP, 8.5)
    arr(8.0, y + .3, 8.3, y + .3); arr(10.05, y + .3, 10.5, 3.6)
ax.text(9.17, 7.0, f"{len(groups)} bağımsız model (kart bazlı)", ha="center", fontsize=9.5, color=PUR, weight="bold")
box(10.5, 3.1, 1.3, 1, "s = max$_k$ s$_k$\nk* = argmax", LP, 9.5)
box(10.4, 1.2, 1.5, 1.2, "Doğrulama\ns ≥ 0,65 ise sayaç+1\naksi hâlde sıfırla\nsayaç = 3 → alarm", LP, 8.5)
arr(11.15, 3.1, 11.15, 2.4)
box(12.3, 1.2, 2.5, 1.2, "Yerelleştirme\nkart = k*\nsinyal sıralaması: zarf\ntaşması / z-sapma", LP, 8.5)
arr(11.9, 1.8, 12.3, 1.8)
box(12.3, 3.2, 2.5, 1.0, "N4 ön panel uyarısı\nN6 'azaltılmış mod' isteği\nCSV olay kaydı", LG, 9)
arr(13.55, 2.4, 13.55, 3.2)
box(12.3, 5.0, 2.5, 1.2, "Eğitim (yerel, < 1 s)\n12 sa normal sürüş\n+ 3 oturum ölçekleme\nmedyan, p99, zarf saklanır", "#f3f3f3", 8.5)
ax.annotate("", (10.05, 5.6), (12.3, 5.6), arrowprops=dict(arrowstyle="-|>", ls="--", color=GREY))
ax.text(11.2, 5.75, f"parametreler ({len(groups)} modelin tümüne)", ha="center", fontsize=8.5, color=GREY)
ax.text(.2, .1, "IF: 200 ağaç, ağaç başına 256 alt örnek  ·  s_kart = max(s'_IF, s_zarf), zarf ±%25 paylı  ·  "
               "eşikler: 0,35 izleme / 0,65 belirgin sapma", fontsize=8.5, color="#444")
fig.savefig(OUT + "T6_L3_mimari_kart_bazli.png", bbox_inches="tight"); plt.close()

# ---------- T7: doğrulama ve yerelleştirme (gerçek F1 koşusu) ----------
ONSET = 300.0
for seed in range(10):
    df = simulate("F1", seed, 900, ONSET, 300)
    F, t_end = session_features(df, M.all_signals, M.cfg)
    sc = M.score(F); cnt, ev = M.confirm(sc["s"])
    post = [i for i in ev if t_end[i] >= ONSET]
    if post and sc["kstar"][post[0]] == "N3 Direksiyon":
        break
alarm = post[0]
tm = t_end / 60
fig = plt.figure(figsize=(15, 6.4)); gs = fig.add_gridspec(2, 3, height_ratios=[2.2, 1], width_ratios=[2.2, 1, 1])
a = fig.add_subplot(gs[0, 0]); bands(a)
for k, name in enumerate(sc["boards"]):
    hl = name == "N3 Direksiyon"
    a.plot(tm, sc["S"][:, k], lw=2.2 if hl else .9, c=BLUE if hl else GREY, label="N3 Direksiyon" if hl else None)
a.plot([], [], c=GREY, lw=.9, label=f"diğer {len(sc['boards']) - 1} model")
a.axvspan(ONSET / 60, (ONSET + 300) / 60, color=GREY, alpha=.10, zorder=0.5, lw=0)
a.axvline(ONSET / 60, c="#555", lw=1, ls="--"); a.text(ONSET / 60 + .1, .97, "arıza başlar\n(5 dk rampa)", fontsize=9, va="top")
a.axvline(tm[alarm], c=RED, lw=1.5)
a.text(tm[alarm] + .1, .80, f"alarm\n(+{t_end[alarm] - ONSET:.0f} s)", color=RED, fontsize=9, va="top")
a.set_ylim(0, 1.02); a.set_xlim(tm[0], tm[-1]); a.set_ylabel("kart skoru s_k"); a.legend(frameon=False, loc="upper left")
a.set_title(f"(a) Kart skorları (her nokta bir pencere, 10 s adım) — F1 senaryosu, tohum {seed} (sentetik)", loc="left")
b = fig.add_subplot(gs[1, 0], sharex=a); b.step(tm, cnt, where="post", c=PUR, lw=1.8)
b.axhline(3, c=RED, ls="--", lw=1); b.set_ylim(-.3, max(3.6, cnt.max() + .6)); b.set_ylabel("sayaç"); b.set_xlabel("zaman (dk)")
c1 = fig.add_subplot(gs[:, 1]); names = sc["boards"]; vals = sc["S"][alarm]
c1.barh(names[::-1], vals[::-1], color=[BLUE if n == "N3 Direksiyon" else GREY for n in names[::-1]])
c1.axvline(.65, c=RED, ls="--", lw=1); c1.axvline(.35, c=AMB, ls="--", lw=1); c1.set_xlim(0, 1)
c1.set_xlabel("s_k (alarm anı)"); c1.set_title("(b) Arızalı kart: k* = argmax", loc="left")
c2 = fig.add_subplot(gs[:, 2])
rank = M.localize(F[alarm], "N3 Direksiyon", top=5)
lab = [f"{r['sinyal']}\n{r['oznitelik']} {r['yon']}" for r in rank]
tv = [r["tasma_yuzde"] for r in rank]
c2.barh(lab[::-1], tv[::-1], color=[BLUE if v >= 25 else GREY for v in tv[::-1]])
c2.axvline(25, c=RED, ls="--", lw=1); c2.text(25.5, -.45, "%25 → 0,65", color=RED, fontsize=9)
for yy, r_ in enumerate(rank[::-1]):
    c2.text(r_["tasma_yuzde"] + .8, yy, f"z = {r_['z']:+.1f}", va="center", fontsize=8.5, color="#444")
c2.set_xlim(0, max(40, max(tv) * 1.35))
c2.set_xlabel("zarf taşması (%)"); c2.tick_params(axis="y", labelsize=8.5)
c2.set_title("(c) N3 içi sinyal sıralaması\n" + likely_cause(rank).replace(" → ", "\n→ "), loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "T7_dogrulama_yerellestirme.png"); plt.close()
print("ok", round(Eho, 2), round(Ehi, 2), "T7 tohum", seed, "gecikme", t_end[alarm] - ONSET, "s")
