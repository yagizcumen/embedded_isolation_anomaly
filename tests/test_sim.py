"""Sentetik uretec ve CAN kodlama testleri."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))
from generate import read_candump, simulate, write_candump  # noqa: E402
from signals import MESSAGES, SIGNALS, decode, encode, to_dbc  # noqa: E402


def test_encode_decode_roundtrip():
    m = next(x for x in MESSAGES if x.can_id == 0x303)
    vals = {"n3_komut_aci": -12.34, "n3_konum_aci": 5.67, "n3_motor_akim": 1.234, "n3_motor_sicaklik": 41.5}
    out = decode(m, encode(m, vals))
    for k, v in vals.items():
        assert abs(out[k] - v) <= SIGNALS[k][0].scale / 2 + 1e-9


def test_0x21A_layout_matches_firmware():
    # packets.h: bayt0 bit0-1 car_mode, bit3 brake; bayt3 bit0-3 vel; bayt5 estop
    m = next(x for x in MESSAGES if x.can_id == 0x21A)
    vals = {s.name: 0 for s in m.signals} | {"car_mode": 2, "brake": 1, "steering_value": 200, "vel": 3, "estop": 1}
    data = encode(m, vals)
    assert data == bytes([0b00001010, 200, 0, 3, 0, 1])


def test_fault_onset_and_candump(tmp_path):
    df = simulate("F3", seed=1, duration_s=120, onset_s=30, ramp_s=60, warmup_s=60)
    rail = df.set_index("t_ms")["n1_rail_5v"]
    assert abs(rail.loc[:29_000].mean() - 5.0) < 0.05
    assert rail.loc[100_000:].mean() < 4.6                  # tam siddet: -0.55 V
    log = tmp_path / "x.log"
    n = write_candump(df, log)
    assert n > 0
    long = read_candump(log)
    got = long[long.sinyal == "n1_rail_5v"].deger.to_numpy()
    assert np.allclose(np.sort(got), np.sort(df.n1_rail_5v.to_numpy()[::2]))


def test_to_dbc_contains_messages_and_signals():
    dbc_all = to_dbc("all")
    assert "BO_ 538 ARKA_AKS_DURUM: 6" in dbc_all   # 0x21A
    assert "BO_ 771 N3_DURUM: 8" in dbc_all         # 0x303
    assert "SG_ n3_komut_aci : 0|16@1-" in dbc_all  # signed Intel
    assert "SG_ n1_rail_5v : 0|16@1+" in dbc_all    # unsigned Intel
    assert 'BA_ "GenMsgCycleTime" BO_ 538 50;' in dbc_all
    assert "rpm_uart" not in dbc_all                # UART CAN disi

    dbc_ex = to_dbc("existing")
    assert "ARKA_AKS_DURUM" in dbc_ex
    assert "N3_DURUM" not in dbc_ex


def test_therm_no_future_leakage():
    df_norm = simulate("normal", seed=7, duration_s=300, warmup_s=60)
    df_f4 = simulate("F4", seed=7, duration_s=300, onset_s=120, ramp_s=60, warmup_s=60)
    pre = df_norm["t_ms"] < 120_000
    assert np.allclose(df_norm.loc[pre, "n5_role_sicaklik"], df_f4.loc[pre, "n5_role_sicaklik"])
    assert df_f4.loc[~pre, "n5_role_sicaklik"].max() > df_norm.loc[~pre, "n5_role_sicaklik"].max() + 5.0
