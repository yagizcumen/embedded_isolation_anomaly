"""CAN sinyal tanimlari (DBC karsiligi).

Iki katman var:

1. MEVCUT: katot_arka_aks_idf firmware'inden birebir cikarilan mesajlar.
   - 0x21A ARKA_AKS_DURUM: arka aks karti -> hat, 6 bayt, 50 ms (control.c).
     Bit yerlesimi packets.h + vehicle.c::veh_build_status_frame ile ayni.
   - 0x7DF KONTROL: baska bir kart -> arka aks, en az 2 bayt (vehicle.c::veh_apply_can).
     Gondereni ve periyodu bu kodda yok: VARSAYIM N3, 50 ms.
   - rpm_uart: CAN degil; arka aks kartinin Jetson'a UART ile 20 Hz yolladigi
     {"rpm":..} alani (host_proto.c). L3 arac bilgisayarinda calistigi icin
     bu sinyale de erisebilir; "mevcut" sete dahil edildi.

2. ONERILEN: basvurudaki ~30 sinyallik L3 icin eksik olan olcumler.
   Kart basina sinyal sayisi basvurudaki gorsellerle ayni (toplam 30).
   Hepsi 8 baytlik standart cerceve, 100 ms (10 Hz). Kimlikler ve olcekler
   bu calisma icin secildi; gercek kartlarda henuz yok.

Bit numaralari Intel (little-endian) sirasidir: bit 0 = bayt 0'in en dusuk biti.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

BITRATE = 250_000  # MCP2515, CNF1=0x80/CNF2=0xE5/CNF3=0x83, 8 MHz kristal


@dataclass(frozen=True)
class Signal:
    name: str
    start: int          # Intel bit konumu
    length: int
    scale: float = 1.0
    offset: float = 0.0
    signed: bool = False
    unit: str = ""
    kind: str = "analog"   # analog | flag | enum
    note: str = ""

    @property
    def raw_min(self) -> int:
        return -(1 << (self.length - 1)) if self.signed else 0

    @property
    def raw_max(self) -> int:
        return (1 << (self.length - 1)) - 1 if self.signed else (1 << self.length) - 1

    @property
    def phys_min(self) -> float:
        return self.raw_min * self.scale + self.offset

    @property
    def phys_max(self) -> float:
        return self.raw_max * self.scale + self.offset


@dataclass(frozen=True)
class Message:
    can_id: Optional[int]     # None = CAN disi (UART)
    name: str
    sender: str               # L3 kart grubu
    period_ms: int
    dlc: int
    signals: tuple
    existing: bool
    note: str = ""


def _seq(*specs):
    """Sinyalleri bit 0'dan baslayarak art arda yerlestir."""
    out, pos = [], 0
    for s in specs:
        name, length, *rest = s
        kw = rest[0] if rest else {}
        out.append(Signal(name=name, start=pos, length=length, **kw))
        pos += length
    assert pos <= 64, (specs[0][0], pos)
    return tuple(out)


TEMP = dict(scale=0.5, offset=-40.0, unit="degC")
V5 = dict(scale=0.001, unit="V")

MESSAGES: tuple[Message, ...] = (
    # ---------------------------------------------------------------- MEVCUT
    Message(0x21A, "ARKA_AKS_DURUM", "Motor sür.", 50, 6, (
        Signal("car_mode", 0, 2, kind="enum", note="0 kumanda, 1 pedal, 2 PID"),
        Signal("gear", 2, 1, kind="flag"),
        Signal("brake", 3, 1, kind="flag"),
        Signal("headlight", 4, 1, kind="flag"),
        Signal("left_signal", 5, 1, kind="flag", note="mod 2'de hic set edilmez"),
        Signal("right_signal", 6, 1, kind="flag", note="mod 2'de hic set edilmez"),
        Signal("underglow", 7, 1, kind="flag"),
        Signal("steering_value", 8, 8, kind="analog", note="direksiyon KOMUTU, 127 orta, 0 tam sag, 255 tam sol"),
        Signal("battery", 16, 2, kind="enum", note="hic doldurulmuyor (hep 0)"),
        Signal("amp", 18, 3, kind="enum", note="hic doldurulmuyor (hep 0)"),
        Signal("volt", 21, 3, kind="enum", note="hic doldurulmuyor (hep 0)"),
        Signal("vel", 24, 4, kind="analog", note="(int)|v[m/s]| / 2, 15'te doyar"),
        Signal("temp", 28, 4, kind="enum", note="hic doldurulmuyor (hep 0)"),
        Signal("cpu", 32, 4, kind="analog", note="Jetson'dan 'C' (0-15)"),
        Signal("gpu", 36, 4, kind="analog", note="Jetson'dan 'G' (0-15)"),
        Signal("estop", 40, 8, kind="flag"),
    ), existing=True, note="vehicle.c::veh_build_status_frame"),
    Message(0x7DF, "KONTROL", "N3 Direksiyon", 50, 2, (
        Signal("k_car_mode", 0, 2, kind="enum", note="bayt 0 = package1 yerlesimi"),
        Signal("steering_pot", 8, 8, kind="analog", note="direksiyon potansiyometresi (olcum)"),
    ), existing=True, note="gonderen ve periyot VARSAYIM (kodda yok)"),
    Message(None, "UART_TELEMETRI", "Motor sür.", 50, 0, (
        Signal("rpm_uart", 0, 32, scale=0.0001, signed=True, unit="rpm", note="1 Hz 4. derece LPF'li teker rpm"),
    ), existing=True, note="CAN disi: UART0 500000 baud JSON"),
    # -------------------------------------------------------------- ONERILEN
    Message(0x301, "N1_DURUM", "N1 Ön ayd.", 100, 8, _seq(
        ("n1_rail_5v", 16, V5), ("n1_led_akim", 16, dict(scale=0.001, unit="A")), ("n1_sicaklik", 8, TEMP),
    ), existing=False),
    Message(0x302, "N2_DURUM", "N2 Pedal", 100, 8, _seq(
        ("n2_gaz_konum", 16, dict(scale=0.1, unit="%")), ("n2_fren_komut", 8, dict(scale=0.5, unit="%")),
        ("n2_fren_konum", 16, dict(scale=0.1, unit="%")), ("n2_fren_akim", 16, dict(scale=0.001, unit="A")),
        ("n2_sicaklik", 8, TEMP),
    ), existing=False),
    Message(0x303, "N3_DURUM", "N3 Direksiyon", 100, 8, _seq(
        ("n3_komut_aci", 16, dict(scale=0.01, signed=True, unit="deg")),
        ("n3_konum_aci", 16, dict(scale=0.01, signed=True, unit="deg")),
        ("n3_motor_akim", 16, dict(scale=0.001, unit="A")), ("n3_motor_sicaklik", 8, TEMP),
    ), existing=False),
    Message(0x304, "N4_DURUM", "N4 Ön panel", 100, 8, _seq(
        ("n4_rail_5v", 16, V5), ("n4_sicaklik", 8, TEMP), ("n4_cpu_yuk", 8, dict(scale=0.5, unit="%")),
    ), existing=False),
    Message(0x305, "N5_DURUM", "N5 Arka ayd.", 100, 8, _seq(
        ("n5_rail_5v", 16, V5), ("n5_led_akim", 16, dict(scale=0.001, unit="A")), ("n5_role_sicaklik", 8, TEMP),
    ), existing=False),
    Message(0x306, "N6_DURUM", "N6 Ana kart", 100, 8, _seq(
        ("n6_rail_12v", 16, V5), ("n6_rail_5v", 16, V5), ("n6_sicaklik", 8, TEMP),
        ("n6_dongu_suresi", 16, dict(scale=0.01, unit="ms")),
    ), existing=False),
    Message(0x310, "MOTOR_DURUM", "Motor sür.", 100, 8, _seq(
        ("m_teker_rpm", 16, dict(scale=0.1, signed=True, unit="rpm")),
        ("m_akim", 16, dict(scale=0.1, signed=True, unit="A")),
        ("m_gerilim", 16, dict(scale=0.01, unit="V")),
        ("m_sicaklik", 8, dict(scale=1.0, offset=-40.0, unit="degC")),   # 0.5 C olcek 87.5 C'de doyuyordu
    ), existing=False),
    Message(0x320, "BMS_DURUM", "BMS", 100, 8, _seq(
        ("bms_gerilim", 16, dict(scale=0.01, unit="V")), ("bms_akim", 16, dict(scale=0.1, signed=True, unit="A")),
        ("bms_hucre_fark", 16, dict(scale=1.0, unit="mV")), ("bms_sicaklik", 8, TEMP),
    ), existing=False),
)

BOARDS = ("N1 Ön ayd.", "N2 Pedal", "N3 Direksiyon", "N4 Ön panel", "N5 Arka ayd.",
          "N6 Ana kart", "Motor sür.", "BMS")

SIGNALS: dict[str, tuple[Signal, Message]] = {s.name: (s, m) for m in MESSAGES for s in m.signals}


def signal_names(which: str = "all") -> list[str]:
    """which: 'existing' | 'proposed' | 'all'"""
    out = []
    for m in MESSAGES:
        if which == "all" or (which == "existing") == m.existing:
            out += [s.name for s in m.signals]
    return out


def board_of(name: str) -> str:
    return SIGNALS[name][1].sender


def quantize(name: str, x: np.ndarray) -> np.ndarray:
    """Fiziksel deger -> ham tamsayi -> fiziksel (CAN gidis-donusuyle ayni)."""
    s, _ = SIGNALS[name]
    raw = np.clip(np.round((np.asarray(x, float) - s.offset) / s.scale), s.raw_min, s.raw_max)
    return raw * s.scale + s.offset


def encode(msg: Message, values: dict[str, float]) -> bytes:
    word = 0
    for s in msg.signals:
        raw = int(np.clip(round((values[s.name] - s.offset) / s.scale), s.raw_min, s.raw_max))
        word |= (raw & ((1 << s.length) - 1)) << s.start
    return word.to_bytes(8, "little")[: msg.dlc]


def decode(msg: Message, data: bytes) -> dict[str, float]:
    word = int.from_bytes(bytes(data).ljust(8, b"\0"), "little")
    out = {}
    for s in msg.signals:
        raw = (word >> s.start) & ((1 << s.length) - 1)
        if s.signed and raw >= 1 << (s.length - 1):
            raw -= 1 << s.length
        out[s.name] = raw * s.scale + s.offset
    return out


def bus_load(bits_per_frame_overhead: int = 47, stuffing: float = 1.2) -> float:
    """Yaklasik hat yuku (0-1). 47 bit: standart cercevenin veri disi alanlari."""
    bps = 0.0
    for m in MESSAGES:
        if m.can_id is None:
            continue
        bps += (bits_per_frame_overhead + 8 * m.dlc) * stuffing * 1000.0 / m.period_ms
    return bps / BITRATE


_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _dbc_node(sender: str) -> str:
    txt = sender.translate(_TR)
    return "".join(ch if ch.isalnum() else "_" for ch in txt).strip("_")


def to_dbc(which: str = "all") -> str:
    """CAN mesaj tanimlarini standart Vector DBC metni olarak uret (UART disarida kalir)."""
    msgs = [m for m in MESSAGES if m.can_id is not None and (which == "all" or (which == "existing") == m.existing)]
    nodes = list(dict.fromkeys(_dbc_node(m.sender) for m in msgs))
    lines = [
        'VERSION ""',
        "",
        "NS_ :",
        "\tBA_DEF_",
        "\tBA_",
        "\tBA_DEF_DEF_",
        "\tCM_",
        "",
        "BS_:",
        "",
        "BU_: " + " ".join(nodes),
        "",
    ]
    comments, cycles = [], []
    for m in msgs:
        node = _dbc_node(m.sender)
        lines.append(f"BO_ {m.can_id} {m.name}: {m.dlc} {node}")
        for s in m.signals:
            sign = "-" if s.signed else "+"
            lines.append(
                f' SG_ {s.name} : {s.start}|{s.length}@1{sign} ({s.scale:g},{s.offset:g}) '
                f'[{s.phys_min:g}|{s.phys_max:g}] "{s.unit}" Vector__XXX'
            )
            if s.note:
                comments.append(f'CM_ SG_ {m.can_id} {s.name} "{s.note.replace(chr(34), chr(39))}";')
        lines.append("")
        if m.note:
            comments.append(f'CM_ BO_ {m.can_id} "{m.note.replace(chr(34), chr(39))}";')
        cycles.append(f'BA_ "GenMsgCycleTime" BO_ {m.can_id} {m.period_ms};')
    lines += comments
    if comments:
        lines.append("")
    lines += [
        'BA_DEF_ BO_ "GenMsgCycleTime" INT 0 65535;',
        'BA_DEF_DEF_ "GenMsgCycleTime" 0;',
        *cycles,
        "",
    ]
    return "\n".join(lines)
