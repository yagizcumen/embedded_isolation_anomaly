"""L3 hatti, AlarmState ve OnlineL3 birim testleri."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from l3 import (  # noqa: E402
    METHODS,
    AlarmState,
    L3Config,
    L3Model,
    OnlineL3,
    common_mode,
    session_features,
)


def _synth_df(n_s: float = 300.0, fs: float = 20.0, seed: int = 0, shift_temp: float = 0.0,
              fault_start_s: float | None = None, fault_end_s: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(round(n_s * fs))
    t_s = np.arange(n) / fs
    t_ms = np.round(t_s * 1000).astype(np.int64)
    base_temp = 25.0 + shift_temp
    n1_rail = 5.0 + rng.normal(0, 0.01, n)
    n3_akim = 1.0 + 0.2 * np.sin(2 * np.pi * t_s / 15.0) + rng.normal(0, 0.02, n)
    t1 = base_temp + 5.0 + rng.normal(0, 0.1, n)
    t2 = base_temp + 6.0 + rng.normal(0, 0.1, n)
    t3 = base_temp + 7.0 + rng.normal(0, 0.1, n)
    const_sig = np.zeros(n)
    if fault_start_s is not None:
        mask = t_s >= fault_start_s
        if fault_end_s is not None:
            mask &= t_s < fault_end_s
        n3_akim = n3_akim + np.where(mask, 3.0, 0.0)
    return pd.DataFrame({
        "t_ms": t_ms,
        "n1_rail_5v": n1_rail,
        "n3_motor_akim": n3_akim,
        "n1_sicaklik": t1,
        "n2_sicaklik": t2,
        "n5_role_sicaklik": t3,
        "const_zero": const_sig,
    })


SIGS = ["n1_rail_5v", "n3_motor_akim", "n1_sicaklik", "n2_sicaklik", "n5_role_sicaklik", "const_zero"]
BOARDS = {
    "n1_rail_5v": "N1",
    "n3_motor_akim": "N3",
    "n1_sicaklik": "N1",
    "n2_sicaklik": "N2",
    "n5_role_sicaklik": "N5",
    "const_zero": "N1",
}


def test_common_mode_cancels_ambient_shift():
    cfg = L3Config(cm_signals=("n1_sicaklik", "n2_sicaklik", "n5_role_sicaklik"))
    x0 = np.array([[5.0, 1.0, 30.0, 31.0, 32.0, 0.0]])
    x1 = np.array([[5.0, 1.0, 45.0, 46.0, 47.0, 0.0]])  # +15 C ortam kaymasi
    c0 = common_mode(x0, SIGS, cfg)
    c1 = common_mode(x1, SIGS, cfg)
    assert np.allclose(c0, c1)
    # Tek kart isinmasi korunmali
    x_hot = np.array([[5.0, 1.0, 30.0, 31.0, 52.0, 0.0]])
    c_hot = common_mode(x_hot, SIGS, cfg)
    assert c_hot[0, 4] > c0[0, 4] + 15.0


def test_all_methods_fit_score_and_localize():
    cfg = L3Config(window_s=20.0, step_s=5.0, n_estimators=50, env_margin=0.25,
                   cm_signals=("n1_sicaklik", "n2_sicaklik", "n5_role_sicaklik"))
    Ftr, _ = session_features(_synth_df(400, seed=1), SIGS, cfg)
    Fca, _ = session_features(_synth_df(150, seed=2), SIGS, cfg)
    Ffl, _ = session_features(_synth_df(120, seed=3, fault_start_s=40.0), SIGS, cfg)
    for method in METHODS:
        m = L3Model(method, SIGS, BOARDS, cfg, seed=0).fit(Ftr, Fca)
        assert "const_zero" in m.dropped
        assert "const_zero" not in m.signals
        sc = m.score(Ffl)
        assert sc["s"].shape == (len(Ffl),)
        if method in ("board_env", "env_only"):
            assert sc["s"][-1] >= cfg.t_alarm
            assert sc["kstar"][-1] == "N3"
            rank = m.localize(Ffl[-1], "N3", top=3)
            assert rank[0]["sinyal"] == "n3_motor_akim"
            assert rank[0]["tasma_yuzde"] > 0


def test_alarm_state_confirm_latch_and_gates():
    # Kilit testi: 3 pencerede acilir, 4 sessiz (<0.35) pencerede kapanir
    cfg = L3Config(confirm=3, latch_clear=4, t_watch=0.35, t_alarm=0.65)
    st = AlarmState(cfg)
    seq = [0.7, 0.7, 0.7, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1, 0.1]
    fired, active = [], []
    for v in seq:
        fired.append(st.step(v))
        active.append(st.active)
    assert fired == [False, False, True, False, False, False, False, False, False, False]
    # index 5'te 0.4 quiet sayacini sifirlar; index 6,7,8,9 (4 pencere) sonra kapanir
    assert active == [False, False, True, True, True, True, True, True, True, False]

    # Kapi testi: kapi kapaliyken sayac korunur
    st_g = AlarmState(L3Config(confirm=3, latch_clear=0))
    S_rows = np.array([[0.8, 0.1], [0.8, 0.1], [0.1, 0.1], [0.8, 0.1]])
    g_rows = np.array([[True, True], [True, True], [False, True], [True, True]])
    out = [st_g.step(float(S_rows[i].max()), S_rows[i], g_rows[i]) for i in range(len(S_rows))]
    assert out == [False, False, False, True]


def test_online_l3_exact_parity_regular_and_gapped():
    cfg = L3Config(window_s=20.0, step_s=5.0, n_estimators=50, env_margin=0.25,
                   cm_signals=("n1_sicaklik", "n2_sicaklik", "n5_role_sicaklik"))
    Ftr, _ = session_features(_synth_df(400, seed=10), SIGS, cfg)
    Fca, _ = session_features(_synth_df(150, seed=11), SIGS, cfg)
    m = L3Model("board_env", SIGS, BOARDS, cfg, seed=0).fit(Ftr, Fca)

    # 1) Duzenli 20 Hz + 2) Veri bosluklu (gapped) akis
    df = _synth_df(90, seed=12, fault_start_s=35.0)
    keep_mask = ~((df["t_ms"] >= 20_000) & (df["t_ms"] <= 22_000))
    df_gap = df.loc[keep_mask].reset_index(drop=True)

    for test_df in (df, df_gap):
        F_batch, t_batch = session_features(test_df, SIGS, cfg)
        sc_batch = m.score(F_batch)
        cnt_b, act_b, ev_b = m.alarm_from(sc_batch)

        on = OnlineL3(m)
        for r in test_df.itertuples(index=False):
            d = r._asdict()
            t_s = d.pop("t_ms") / 1000.0
            on.push(t_s, d)

        assert len(on.history) == len(F_batch)
        t_on = np.array([h["t"] for h in on.history])
        s_on = np.array([h["s"] for h in on.history])
        cnt_on = np.array([h["counter"] for h in on.history])
        act_on = np.array([h["active"] for h in on.history])
        ev_on = [i for i, h in enumerate(on.history) if h["alarm"]]

        assert np.allclose(t_on, t_batch, atol=1e-9)
        assert np.allclose(s_on, sc_batch["s"], atol=1e-12)
        assert np.array_equal(cnt_on, cnt_b)
        assert np.array_equal(act_on, act_b)
        assert ev_on == ev_b


def test_online_l3_async_cold_start_no_zero_poison():
    cfg = L3Config(window_s=10.0, step_s=5.0, env_margin=0.25,
                   cm_signals=("n1_sicaklik", "n2_sicaklik", "n5_role_sicaklik"))
    Ftr, _ = session_features(_synth_df(200, seed=20), SIGS, cfg)
    Fca, _ = session_features(_synth_df(100, seed=21), SIGS, cfg)
    m = L3Model("env_only", SIGS, BOARDS, cfg, seed=0).fit(Ftr, Fca)

    on = OnlineL3(m)
    # Asenkron CAN cerceveleri gibi sinyalleri teker teker gonder
    on.push(0.00, {"n1_rail_5v": 5.0})
    on.push(0.02, {"n3_motor_akim": 1.0})
    on.push(0.04, {"n1_sicaklik": 30.0})
    on.push(0.06, {"n2_sicaklik": 31.0})
    assert len(on.buf) == 0   # henuz n5_role_sicaklik gelmedi, tampona 0.0 girmemeli
    on.push(0.08, {"n5_role_sicaklik": 32.0})
    assert len(on.buf) == 1
    row = on.buf[0]
    assert row[SIGS.index("n1_rail_5v")] == 5.0
    assert row[SIGS.index("n5_role_sicaklik")] == 32.0


def test_online_l3_latched_retains_board_and_cause():
    cfg = L3Config(window_s=10.0, step_s=5.0, confirm=2, latch_clear=4, env_margin=0.25,
                   cm_signals=("n1_sicaklik", "n2_sicaklik", "n5_role_sicaklik"))
    Ftr, _ = session_features(_synth_df(200, seed=30), SIGS, cfg)
    Fca, _ = session_features(_synth_df(100, seed=31), SIGS, cfg)
    m = L3Model("env_only", SIGS, BOARDS, cfg, seed=0).fit(Ftr, Fca)

    # Ariza 15-40 s arasi sursun, sonra tamamen normale donsun
    df = _synth_df(120, seed=32, fault_start_s=15.0, fault_end_s=40.0)
    on = OnlineL3(m)
    for r in df.itertuples(index=False):
        d = r._asdict()
        t_s = d.pop("t_ms") / 1000.0
        on.push(t_s, d)

    # Kilitli ama skorun < t_watch oldugu en az bir pencere olmali
    latched_quiet = [h for h in on.history if h["active"] and h["s"] < cfg.t_watch]
    assert latched_quiet, "Kilitli sessiz pencere bulunamadi"
    for h in latched_quiet:
        assert h["kstar"] == "N3"
        assert h["cause"] != ""
        assert len(h["ranked"]) > 0
    # Yeterince uzun normal surusten sonra kilit acilmali
    assert not on.history[-1]["active"]
