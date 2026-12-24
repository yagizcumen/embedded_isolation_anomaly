"""Tablo 2 deneyinin tekrari (SENTETIK veri; gercek arac verisi degildir).

Veri butcesi (basvuruyla ayni):
  egitim 4 x 1 saat normal (bir varyantta 12), olcekleme 1 saat ayri normal (bir varyantta 3), yanlis alarm testi 20 x 1 saat normal.
Ariza: F1-F6 x 10 tohum, her kosu 15 dk; ariza 300. s'de baslar, 600. s'de tam siddete ulasir.
Yontemler: tek IF, kart bazli IF, kart bazli IF + zarf. Sinyal setleri: mevcut, tumu (mevcut + onerilen).

  python sim/experiment.py            -> sim/results/ altina tablo ve ayrintilar
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate import FAULT_BOARD, simulate  # noqa: E402
from l3 import METHODS, L3Config, L3Model, likely_cause, session_features  # noqa: E402
from signals import SIGNALS, board_of, signal_names  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
ONSET, RAMP, FAULT_DUR = 300.0, 300.0, 900.0
TRAIN_SEEDS = range(1000, 1012)   # varyant kac saatini kullanacagini secer
CALIB_SEEDS = range(1100, 1103)   # varyant kac saatini kullanacagini secer
FA_SEEDS = range(1200, 1220)
FAULT_SEEDS = range(10)


def build_features(variants):
    """Her oturumu uret, tum varyantlarin pencere ozniteliklerini cikar, ham tabloyu birak.
    (Ham tablolarin hepsini bellekte tutmak ~1.2 GB ediyordu.)"""
    t0 = time.perf_counter()
    plan = ([("train", ("normal", s, 3600)) for s in TRAIN_SEEDS]
            + [("calib", ("normal", s, 3600)) for s in CALIB_SEEDS]
            + [("fa", ("normal", s, 3600)) for s in FA_SEEDS]
            + [("fault", (sc, s, FAULT_DUR)) for sc in FAULT_BOARD for s in FAULT_SEEDS])
    out = {lab: {"train": [], "calib": [], "fa": [], "fault": {}} for _, lab, _, _, _ in variants}
    for part, (sc, seed, dur) in plan:
        df = simulate(sc, seed, dur, ONSET if sc != "normal" else None, RAMP)
        for which, lab, cfg, hours, chours in variants:
            if part == "train" and len(out[lab]["train"]) >= hours:
                continue
            if part == "calib" and len(out[lab]["calib"]) >= chours:
                continue
            F = session_features(df, signal_names(which), cfg)
            if part == "fault":
                out[lab]["fault"][(sc, seed)] = F
            elif part == "fa":
                out[lab]["fa"].append(F)
            else:
                out[lab][part].append(F[0])
        del df
    print(f"simulasyon + oznitelik: {time.perf_counter() - t0:.1f} s")
    return out


def run(feats, which: str, cfg: L3Config, label: str):
    sigs = signal_names(which)
    boards = {s: board_of(s) for s in sigs}
    Ftr = np.concatenate(feats["train"])
    Fca = np.concatenate(feats["calib"])
    Ffa = feats["fa"]
    Ffl = feats["fault"]
    rows, details = [], []
    for method in METHODS:
        m = L3Model(method, sigs, boards, cfg, seed=0).fit(Ftr, Fca)
        # yanlis alarm (20 saat)
        fa_events, n_win, n_watch, fa_active = 0, 0, 0, 0
        t_inf = time.perf_counter()
        for F, _ in Ffa:
            sc = m.score(F)
            _, act, ev = m.alarm_from(sc)
            fa_events += len(ev)
            fa_active += int(act.sum())
            n_win += len(F)
            n_watch += int(((sc["s"] >= cfg.t_watch) & (sc["s"] < cfg.t_alarm)).sum())
        inf_ms = (time.perf_counter() - t_inf) / n_win * 1000
        # tek pencere gecikmesi (canli kullanim)
        t1 = time.perf_counter()
        for i in range(50):
            m.score(Ffa[0][0][i:i + 1])
        single_ms = (time.perf_counter() - t1) / 50 * 1000
        # ariza kosulari
        det = correct = pre = 0
        lat, full_on = [], []
        for (sc_name, seed), (F, t_end) in Ffl.items():
            sc = m.score(F)
            _, act, ev = m.alarm_from(sc)
            full = t_end >= ONSET + RAMP + cfg.window_s
            full_on.append(act[full].mean() if full.any() else np.nan)
            pre_ev = [i for i in ev if t_end[i] < ONSET]
            pre += len(pre_ev)
            post = [i for i in ev if t_end[i] >= ONSET]
            rec = dict(signals=label, method=method, scenario=sc_name, seed=seed,
                       detected=bool(post), pre_alarm=bool(pre_ev))
            if post:
                i = post[0]
                det += 1
                k = sc["kstar"][i]
                ok = k == FAULT_BOARD[sc_name]
                correct += ok
                lat.append(t_end[i] - ONSET)
                rank = m.localize(F[i], k if method != "single" else "Tümü", top=3)
                rec.update(latency_s=float(t_end[i] - ONSET), kstar=k, correct=bool(ok),
                           top_signals=", ".join(f"{r['sinyal']}.{r['oznitelik']}{r['yon']}" for r in rank),
                           cause=likely_cause(rank))
            details.append(rec)
        lat = np.array(lat) if lat else np.array([np.nan])
        rows.append({
            "Sinyal seti": label, "Yöntem": METHODS[method],
            "Sinyal": len(m.signals), "Öznitelik": len(m.signals) * 6,
            "Tespit": f"{det}/60", "Doğru kart": f"{correct}/60" if method != "single" else f"({correct}/60)",
            "Yanlış alarm (20 sa)": fa_events, "Arıza koşusunda erken alarm": int(pre),
            "İzleme bölgesi %": round(100 * n_watch / n_win, 1),
            "Tam şiddette alarm açık %": round(100 * float(np.nanmean(full_on)), 1),
            "Normal veride alarm açık %": round(100 * fa_active / n_win, 2),
            "Gecikme ort/min/maks [s]": "-" if np.isnan(lat).all() else
                f"{np.nanmean(lat):.0f} / {np.nanmin(lat):.0f} / {np.nanmax(lat):.0f}",
            "Eğitim [s]": round(m.train_time_s, 2),
            "Çıkarım/pencere toplu [ms]": round(inf_ms, 3),
            "Çıkarım tek pencere [ms]": round(single_ms, 2),
            "_dropped": m.dropped,
        })
        if method == "board_env":
            m.save(OUT / ("model_" + re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") + ".pkl"))
    return rows, details


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def main():
    OUT.mkdir(exist_ok=True)
    temps = tuple(s for s in signal_names("all") if SIGNALS[s][0].unit == "degC")
    # (sinyal seti, etiket, ayar, egitim saati, olcekleme saati)
    variants = [("existing", "mevcut", L3Config(), 4, 1),
                ("all", "tumu (basvurudaki hali)", L3Config(), 4, 1),
                ("all", "tumu + ortam komp.", L3Config(cm_signals=temps), 4, 1),
                ("all", "tumu + ortam komp. + %25 zarf payi", L3Config(cm_signals=temps, env_margin=0.25), 4, 1),
                ("all", "tumu + ortam komp. + %25 pay + 12 sa egitim", L3Config(cm_signals=temps, env_margin=0.25), 12, 1),
                ("all", "tumu + ortam komp. + %25 pay + 12 sa egitim + 3 sa olcekleme",
                 L3Config(cm_signals=temps, env_margin=0.25), 12, 3),
                ("all", "tumu + ortam komp. + %25 pay + 12 sa egitim + 3 sa olcekleme + 30 dk alarm kilidi",
                 L3Config(cm_signals=temps, env_margin=0.25, latch_clear=180), 12, 3)]
    feats = build_features(variants)
    rows, details = [], []
    for which, label, cfg, _, _ in variants:
        r, d = run(feats[label], which, cfg, label)
        rows += r
        details += d
    tab = pd.DataFrame(rows)
    dropped = {r["Sinyal seti"]: r["_dropped"] for r in rows}
    tab = tab.drop(columns="_dropped")
    det = pd.DataFrame(details)
    tab.to_csv(OUT / "tablo2.csv", index=False)
    (OUT / "tablo2.md").write_text(tab.to_markdown(index=False) if _has_tabulate() else tab.to_string(index=False))
    det.to_csv(OUT / "ayrinti.csv", index=False)
    per = (det.groupby(["signals", "method", "scenario"])
              .agg(tespit=("detected", "sum"), dogru=("correct", lambda x: int(np.nansum(x.astype(float)))),
                   gecikme=("latency_s", "mean")).reset_index())
    per.to_csv(OUT / "senaryo_bazli.csv", index=False)
    (OUT / "meta.json").write_text(json.dumps({"dropped_constant_signals": dropped}, ensure_ascii=False, indent=1))
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(tab.to_string(index=False))
    print()
    print(per.pivot_table(index=["signals", "method"], columns="scenario", values="tespit").to_string())
    print("\nEgitimde sabit oldugu icin atilan sinyaller:", json.dumps(dropped, ensure_ascii=False))


if __name__ == "__main__":
    main()
