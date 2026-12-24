"""Sentetik arac verisi ureteci (SENTETIK: gercek arac verisi degildir).

Fizik 20 Hz'de (firmware kontrol dongusuyle ayni, 50 ms) adim adim kosar:
  - Rota: hiz hedefi (seyir / durus bolumleri, ivme sinirli) + direksiyon hedefi
    (yanal ivme sinirli virajlar) + hafif egim.
  - Hiz denetimi: firmware'deki PID (Kp=0.15, Ki=0.5125, Kd=0.25, +-255, clamping
    anti-windup, olcum 1 Hz 4. derece Butterworth ile suzulur). Cikis ESC'ye
    delta_pwm olarak gider (u = delta/500). Mod 2'de geri itis yok (negatif cikis 0).
  - Motor: DC motor, I = (u*Vbus - Ke*w)/R, 0..I_max; F = Kt*I*G/r*eta.
  - Fren eyleyicisi (N2) ve direksiyon (N3) birinci derece gecikmeli.
  - Batarya: 13S Li-ion, OCV(SOC) - R*I; hucre farki akimla artar.
  - Sicakliklar: guc kaybiyla beslenen birinci derece isil modeller.
  - Besleme raylari, LED akimlari, Jetson yukleri, olcum gurultusu.

Arizalar (onset_s'de baslar, ramp_s sonunda tam siddete ulasir, sonra sabit):
  F1 Direksiyonda surtunme artisi (N3)   F2 Fren konum sensoru kaymasi (N2)
  F3 5 V rayinda dusme (N1)             F4 Role surucusunde isinma (N5)
  F5 Gaz pedalinda aralikli hata (N2)    F6 Hucre dengesizligi (BMS)

Cikti: 20 Hz'lik genis tablo (her sinyal son alinan degerini tutar, 10 Hz'lik
mesajlar iki satir boyunca ayni kalir). Degerler CAN olceklerine gore
nicemlenmistir; candump yazicisi ayni tablodan cerceve uretir.

Kullanim:
  python sim/generate.py --scenario F1 --seed 3 --duration 900 \
      --csv out/f1_s3.csv --candump out/f1_s3.log
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, lfilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from signals import MESSAGES, SIGNALS, encode, quantize  # noqa: E402

DT = 0.05
FS = 1 / DT
SCENARIOS = ("normal", "F1", "F2", "F3", "F4", "F5", "F6")
FAULT_BOARD = {"F1": "N3 Direksiyon", "F2": "N2 Pedal", "F3": "N1 Ön ayd.",
               "F4": "N5 Arka ayd.", "F5": "N2 Pedal", "F6": "BMS"}

# --- arac (config.h) ---
D_WHEEL, L_AXLE = 0.56, 2.63
STEER_R, STEER_L = 0.586, -0.642          # rad, sag pozitif
# --- varsayilan fizik parametreleri (VARSAYIM) ---
M, CRR, CDA, RHO, G0 = 350.0, 0.015, 0.8, 1.2, 9.81
GEAR, ETA, KE, R_M, I_MAX = 8.0, 0.9, 0.08, 0.05, 150.0
F_BRAKE_PER_PCT = 12.0
N_CELL, R_PACK, CAP_AH = 13, 0.08, 60.0


# ---------------------------------------------------------------- yardimcilar
def _rate_limit(x, rate, dt=DT):
    y = np.empty_like(x)
    y[0] = x[0]
    step = rate * dt
    for i in range(1, len(x)):
        y[i] = y[i - 1] + np.clip(x[i] - y[i - 1], -step, step)
    return y


def _first_order(u, tau, y0, dt=DT):
    a = math.exp(-dt / tau)
    y, _ = lfilter([1 - a], [1, -a], u, zi=[a * y0])
    return y


def _rw(rng, n, sigma, tau, mean=0.0):
    """Ornstein-Uhlenbeck sureci (yavas rastgele dalgalanma)."""
    a = math.exp(-DT / tau)
    e = rng.normal(0, sigma * math.sqrt(1 - a * a), n)
    y, _ = lfilter([1], [1, -a], e, zi=[a * rng.normal(0, sigma)])
    return mean + y


def _route(rng, n):
    """Hiz hedefi [m/s] ve direksiyon hedefi [rad]."""
    v = np.zeros(n)
    i = int(rng.uniform(2, 8) * FS)           # baslangicta kisa durus
    while i < n:
        if rng.random() < 0.18:
            dur, val = rng.uniform(5, 20), 0.0
        else:
            dur, val = rng.uniform(20, 90), rng.uniform(2.5, 7.0)
        j = min(n, i + int(dur * FS))
        v[i:j] = val
        i = j
    v = _rate_limit(v, 1.0)                   # konfor ivmesi
    d = np.zeros(n)
    i = 0
    while i < n:
        dur = rng.uniform(4, 20)
        val = 0.0 if rng.random() < 0.5 else rng.uniform(-0.45, 0.45)
        j = min(n, i + int(dur * FS))
        d[i:j] = val
        i = j
    lim = np.arctan(L_AXLE * 2.5 / np.maximum(v, 0.5) ** 2)   # yanal ivme 2.5 m/s2
    d = np.clip(d, np.maximum(-lim, STEER_L), np.minimum(lim, STEER_R))
    d = _rate_limit(d, 0.3)
    return v, d


def _severity(n, onset_s, ramp_s):
    t = np.arange(n) * DT
    return np.clip((t - onset_s) / ramp_s, 0, 1) if onset_s is not None else np.zeros(n)


def _steer_byte(delta):
    """rad -> 8 bit (127 orta, 0 tam sag, 255 tam sol); vehicle.c eslemesiyle ayni yon."""
    return np.where(delta >= 0, 127 - delta / STEER_R * 127, 127 + delta / STEER_L * 128)


# ---------------------------------------------------------------- simulasyon
def simulate(scenario: str = "normal", seed: int = 0, duration_s: float = 3600.0,
             onset_s: float | None = None, ramp_s: float = 300.0,
             warmup_s: float = 1200.0) -> pd.DataFrame:
    """warmup_s: ciktidan once kosulup atilan normal surus (isil durumlar oturmus olsun;
    arac kontak acildiktan sonra L3'un isinma suresi gibi dusunulebilir)."""
    if scenario not in SCENARIOS:
        raise ValueError(f"senaryo {SCENARIOS} icinden olmali")
    if scenario != "normal" and onset_s is None:
        onset_s = 300.0
    if scenario == "normal":
        onset_s = None
    rng = np.random.default_rng(seed)
    n_out = int(round(duration_s * FS))
    nw = int(round(warmup_s * FS)) // 2 * 2
    n = n_out + nw
    sev = _severity(n, None if onset_s is None else onset_s + nw * DT, ramp_s)
    f = {k: (sev if scenario == k else np.zeros(n)) for k in SCENARIOS[1:]}

    # oturum kosullari
    t_amb = rng.uniform(18, 32) + _rw(rng, n, 0.6, 1800)
    soc0 = rng.uniform(0.55, 0.98)
    v_t, d_t = _route(rng, n)
    grade = _rw(rng, n, 0.015, 40)

    # ---- adim adim dongu: hiz, PID, fren, direksiyon, batarya gerilimi
    b, a = butter(4, 1.0, fs=FS)              # libfilter OD4 karsiligi
    zi = np.zeros(4)
    v = 0.0
    integ, prev_meas, out_prev = 0.0, 0.0, 0.0
    brake_pos, delta = 0.0, d_t[0]
    soc = soc0
    tau_s = 0.25 + 0.30 * f["F1"]

    V = np.empty(n); RPM_RAW = np.empty(n); RPM_F = np.empty(n); U = np.empty(n)
    IM = np.empty(n); BCMD = np.empty(n); BPOS = np.empty(n); DELTA = np.empty(n)
    DDOT = np.empty(n); VB = np.empty(n); SOC = np.empty(n)
    enc_q = 1.0 / (600 * 2.8 * 4) * 60.0 / DT  # bir enkoder sayiminin rpm karsiligi
    for k in range(n):
        # olcum: enkoder (sayim nicemlemesi) + 4. derece LPF
        rpm_raw = round(v / (math.pi * D_WHEEL) * 60.0 / enc_q) * enc_q
        y = b[0] * rpm_raw + zi[0]
        zi[0] = b[1] * rpm_raw - a[1] * y + zi[1]
        zi[1] = b[2] * rpm_raw - a[2] * y + zi[2]
        zi[2] = b[3] * rpm_raw - a[3] * y + zi[3]
        zi[3] = b[4] * rpm_raw - a[4] * y
        rpm_f = y
        # Jetson: hedef rpm, fren istegi
        target = v_t[k] / (math.pi * D_WHEEL) * 60.0
        if target == 0.0:
            out, integ = 0.0, 0.0             # firmware: hedef 0 -> reset
        else:
            err = target - rpm_f
            p = 0.15 * err
            dterm = -0.25 * (rpm_f - prev_meas) / DT
            cand = integ + 0.5125 * err * DT
            out = p + cand + dterm
            if -255 < out < 255 or (out >= 255 and err < 0) or (out <= -255 and err > 0):
                integ = cand                  # clamping anti-windup
            out = min(max(p + integ + dterm, -255.0), 255.0)
            if out < 0:
                out = 0.0                     # ileri hedefte geri itis yok
        prev_meas = rpm_f
        u = out / 500.0
        bcmd = 0.0
        if v > v_t[k] + 0.3:
            bcmd = min(100.0, 40.0 * (v - v_t[k]))
        elif v_t[k] == 0.0 and v < 0.3:
            bcmd = 30.0
        brake_pos += (bcmd - brake_pos) * DT / 0.3
        # batarya gerilimi (bir onceki akimla)
        ocv = N_CELL * (3.30 + 0.85 * soc + 0.05 * math.tanh((soc - 0.1) * 10))
        vbus = ocv - R_PACK * (IM[k - 1] * U[k - 1] if k else 0.0)
        w = v / (D_WHEEL / 2) * GEAR
        im = min(max((u * vbus - KE * w) / R_M, 0.0), I_MAX)
        f_drive = KE * im * GEAR / (D_WHEEL / 2) * ETA
        f_res = CRR * M * G0 * (1 if v > 0.01 else 0) + 0.5 * RHO * CDA * v * v + M * G0 * grade[k]
        f_br = F_BRAKE_PER_PCT * brake_pos if v > 0.01 else 0.0
        v = max(0.0, v + (f_drive - f_res - f_br) / M * DT)
        # direksiyon: birinci derece, hiz siniri 0.6 rad/s
        ddot = min(max((d_t[k] - delta) / tau_s[k], -0.6), 0.6)
        delta += ddot * DT
        soc -= (im * u + 6.0) * DT / 3600.0 / CAP_AH
        V[k], RPM_RAW[k], RPM_F[k], U[k], IM[k] = v, rpm_raw, rpm_f, u, im
        BCMD[k], BPOS[k], DELTA[k], DDOT[k], VB[k], SOC[k] = bcmd, brake_pos, delta, ddot, vbus, soc

    nz = lambda s: rng.normal(0, s, n)        # noqa: E731
    # ---- direksiyon akimi (N3); F1: surtunme ve zaman sabiti artar
    fric = 0.6 + 2.0 * f["F1"]
    i_steer = (0.35 + (0.9 + 0.8 * np.exp(-V / 1.5)) * np.abs(DELTA) / 0.6
               + fric * np.tanh(np.abs(DDOT) / 0.05) + 2.5 * np.abs(DDOT))
    # ---- fren eyleyicisi akimi (N2)
    i_brake = 0.3 + 0.04 * BPOS + 0.02 * np.abs(np.gradient(BPOS, DT))
    # ---- LED / role (N1, N5): gunduz farlari hep acik; fren lambasi rolesi
    brake_on = (BCMD > 0).astype(float)
    i_led1 = 1.2 * (1 - 0.3 * f["F3"])
    i_led5 = 0.2 + 0.8 * brake_on
    # ---- 12 V yardimci yuk ve batarya
    i_aux12 = 5.0 + i_steer + i_brake + i_led1 + i_led5
    i_pack = IM * U / 0.95 + i_aux12 * 12.0 / 0.9 / VB
    v_pack = VB - R_PACK * (i_pack - IM * U)
    # ---- isil modeller (dT, baslangic: yalniz isinma donemi ortalama gucunde denge — gelecekten sizma yok)
    def therm(p, rth, tau):
        p_init = p[:nw] if nw > 0 else p[: max(1, min(len(p), int(60 * FS)))]
        return _first_order(rth * p, tau, rth * float(np.mean(p_init)))
    t_motor = t_amb + therm(IM ** 2 * R_M + 8.0 * V, 0.3, 1200)
    t_steer = t_amb + therm(i_steer ** 2 * 1.5, 4.0, 600)
    t_pack = t_amb + therm(i_pack ** 2 * R_PACK, 0.3, 2400)
    t_n1 = t_amb + 6 + therm(np.full(n, 5.0 * i_led1), 1.5, 300)
    t_n2 = t_amb + 7 + therm(i_brake * 3.0, 2.0, 300)
    t_n4 = t_amb + 9 + 0.0 * V
    t_relay = t_amb + 4 + therm(3.0 * brake_on + 35.0 * f["F4"], 1.0, 300)
    t_n6 = t_amb + 10 + therm(0.05 * i_aux12, 3.0, 300)
    # ---- raylar
    r12 = 12.05 - 0.004 * i_aux12
    r5 = lambda off, load: 5.0 + off - 0.01 * load   # noqa: E731
    # ---- cell farki (BMS); F6
    cell = 12.0 + 0.12 * np.abs(i_pack) + f["F6"] * (120.0 + 1.5 * np.abs(i_pack))
    v_pack = v_pack - 0.12 * f["F6"]
    # ---- Jetson / panel yukleri
    cpu = np.clip(np.round(_rw(rng, n, 1.5, 60, 8.0)), 0, 15)
    gpu = np.clip(np.round(_rw(rng, n, 2.0, 60, 9.0)), 0, 15)
    n4_cpu = np.clip(_rw(rng, n, 4.0, 30, 30.0), 5, 95)
    loop_ms = 0.82 + np.abs(nz(0.03)) + (rng.random(n) < 0.002) * rng.uniform(0.2, 1.5, n)
    # ---- F5: gaz pedali konumunda aralikli sicrama (mod 2'de pedal bos)
    gaz = np.abs(nz(0.15))
    if f["F5"].any():
        hit = rng.random(n) < 0.04 * f["F5"]
        burst = np.zeros(n, bool)
        for i in np.flatnonzero(hit):
            burst[i:i + rng.integers(1, 5)] = True
        gaz = np.where(burst, rng.uniform(15, 100, n), gaz)
    # ---- F2: fren konum sensorunde kayma (gercek konum degismez)
    fren_konum = BPOS + 12.0 * f["F2"]

    steer_cmd_byte = np.clip(np.round(_steer_byte(d_t)), 0, 255)
    pot = np.clip(np.round(_steer_byte(DELTA) + nz(0.6)), 0, 255)
    vel_field = np.minimum((np.abs(RPM_F) * math.pi * D_WHEEL / 60.0).astype(int) // 2, 15)
    gear = np.ones(n)
    first_move = np.argmax(RPM_F > 10.0) if (RPM_F > 10.0).any() else n
    gear[:first_move] = 0

    sig = {
        # mevcut 0x21A
        "car_mode": np.full(n, 2.0), "gear": gear, "brake": brake_on, "headlight": np.ones(n),
        "left_signal": np.zeros(n), "right_signal": np.zeros(n), "underglow": np.zeros(n),
        "steering_value": steer_cmd_byte, "battery": np.zeros(n), "amp": np.zeros(n),
        "volt": np.zeros(n), "vel": vel_field.astype(float), "temp": np.zeros(n),
        "cpu": cpu, "gpu": gpu, "estop": np.zeros(n),
        # mevcut 0x7DF + UART
        "k_car_mode": np.full(n, 2.0), "steering_pot": pot, "rpm_uart": RPM_F,
        # onerilen
        "n1_rail_5v": r5(0.012, i_led1) - 0.55 * f["F3"] + nz(0.006),
        "n1_led_akim": i_led1 + nz(0.01), "n1_sicaklik": t_n1 + nz(0.2),
        "n2_gaz_konum": gaz, "n2_fren_komut": BCMD,
        "n2_fren_konum": fren_konum + nz(0.3), "n2_fren_akim": i_brake + nz(0.02),
        "n2_sicaklik": t_n2 + nz(0.2),
        "n3_komut_aci": np.degrees(d_t), "n3_konum_aci": np.degrees(DELTA) + nz(0.1),
        "n3_motor_akim": i_steer + nz(0.03), "n3_motor_sicaklik": t_steer + nz(0.2),
        "n4_rail_5v": r5(-0.008, 0.3) + nz(0.006), "n4_sicaklik": t_n4 + 0.05 * n4_cpu + nz(0.2),
        "n4_cpu_yuk": n4_cpu,
        "n5_rail_5v": r5(0.004, i_led5) + nz(0.006), "n5_led_akim": i_led5 + nz(0.01),
        "n5_role_sicaklik": t_relay + nz(0.2),
        "n6_rail_12v": r12 + nz(0.02), "n6_rail_5v": r5(-0.015, 0.4) + nz(0.006),
        "n6_sicaklik": t_n6 + nz(0.2), "n6_dongu_suresi": loop_ms,
        "m_teker_rpm": RPM_RAW, "m_akim": IM + nz(0.3), "m_gerilim": v_pack - 0.3 + nz(0.05),
        "m_sicaklik": t_motor + nz(0.2),
        "bms_gerilim": v_pack + nz(0.03), "bms_akim": i_pack + nz(0.2),
        "bms_hucre_fark": cell + nz(2.0), "bms_sicaklik": t_pack + nz(0.2),
    }
    # periyot (10 Hz mesajlar 2 satir tutulur) + CAN nicemleme
    out = {"t_ms": np.round(np.arange(n_out) * DT * 1000).astype(np.int64)}
    for name, x in sig.items():
        s, m = SIGNALS[name]
        x = quantize(name, np.broadcast_to(x, (n,))[nw:])
        hold = m.period_ms // 50
        if hold > 1:
            x = np.repeat(x[::hold], hold)[:n_out]
        out[name] = x
    df = pd.DataFrame(out)
    df.attrs.update(scenario=scenario, seed=seed, onset_s=onset_s, ramp_s=ramp_s,
                    fault_board=FAULT_BOARD.get(scenario))
    return df


# ---------------------------------------------------------------- candump
def write_candump(df: pd.DataFrame, path: str | Path, seed: int = 0, iface: str = "can0") -> int:
    """candump -ta benzeri: (zaman) arayuz  ID  [DLC]  bayt bayt. CAN disi mesajlar yazilmaz."""
    rng = np.random.default_rng(seed + 10_000)
    rows = []
    t = df["t_ms"].to_numpy()
    for m in MESSAGES:
        if m.can_id is None:
            continue
        step = m.period_ms // 50
        phase = rng.uniform(0, 0.004)
        names = [s.name for s in m.signals]
        vals = df[names].to_numpy()
        for i in range(0, len(df), step):
            ts = t[i] / 1000.0 + phase + rng.normal(0, 0.0003)
            data = encode(m, dict(zip(names, vals[i])))
            rows.append((ts, f"({ts:012.6f}) {iface}  {m.can_id:03X}   [{m.dlc}]  "
                             + " ".join(f"{x:02X}" for x in data)))
    rows.sort(key=lambda r: r[0])
    Path(path).write_text("\n".join(r[1] for r in rows) + "\n")
    return len(rows)


def read_candump(path: str | Path) -> pd.DataFrame:
    """candump logunu cozup uzun tabloya cevir (zaman_s, mesaj, sinyal, deger)."""
    by_id = {m.can_id: m for m in MESSAGES if m.can_id is not None}
    recs = []
    from signals import decode  # noqa: PLC0415
    for line in Path(path).read_text().splitlines():
        p = line.split()
        ts, cid, dlc = float(p[0].strip("()")), int(p[2], 16), int(p[3].strip("[]"))
        m = by_id[cid]
        for k, val in decode(m, bytes(int(x, 16) for x in p[4:4 + dlc])).items():
            recs.append((ts, m.name, k, val))
    return pd.DataFrame(recs, columns=["t_s", "mesaj", "sinyal", "deger"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="normal", choices=SCENARIOS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=900.0, help="saniye")
    ap.add_argument("--onset", type=float, default=300.0, help="ariza baslangici [s]")
    ap.add_argument("--ramp", type=float, default=300.0, help="tam siddete ulasma suresi [s]")
    ap.add_argument("--csv", help="cozulmus sinyal CSV'si")
    ap.add_argument("--candump", help="ham CAN cerceve logu")
    a = ap.parse_args(argv)
    df = simulate(a.scenario, a.seed, a.duration, a.onset, a.ramp)
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.csv, index=False)
    if a.candump:
        Path(a.candump).parent.mkdir(parents=True, exist_ok=True)
        nfr = write_candump(df, a.candump, a.seed)
        print(f"{nfr} cerceve yazildi")
    print(f"{a.scenario} seed={a.seed}: {len(df)} satir (20 Hz), {df.shape[1] - 1} sinyal")


if __name__ == "__main__":
    main()
