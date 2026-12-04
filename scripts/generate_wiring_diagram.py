r"""
Generate a clean, color-coded SVG wiring & schematic architecture diagram
for the NeuroScreen Smartwatch Carrier PCB, including all resistors,
capacitors, diodes, MOSFET/NPN driver, switches, and pin numbers.
Output: C:\Users\Sakth\NeuroScreen\docs\neuroscreen_wiring_architecture.svg
"""

from __future__ import annotations

from pathlib import Path

OUT_SVG = Path(r"C:\Users\Sakth\NeuroScreen\docs\neuroscreen_wiring_architecture.svg")


def rect(x, y, w, h, fill="#FFFFFF", stroke="#1E293B", sw=2, rx=10, dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>'


def text(x, y, s, size=13, weight="normal", fill="#0F172A", anchor="start", family="Segoe UI, Arial, sans-serif"):
    s_esc = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s_esc}</text>'


def line(x1, y1, x2, y2, stroke="#1E293B", sw=2.2, dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}/>'


def polyline(pts, stroke="#1E293B", sw=2.2):
    p = " ".join(f"{x},{y}" for x, y in pts)
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"/>'


def dot(x, y, fill="#1E293B", r=4):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}"/>'


def pill(x, y, w, h, label, bg="#E2E8F0", fg="#0F172A", stroke="#64748B"):
    return (
        rect(x, y, w, h, fill=bg, stroke=stroke, sw=1.4, rx=5)
        + text(x + w / 2, y + h / 2 + 4, label, size=11, weight="bold", fill=fg, anchor="middle")
    )


def main() -> None:
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1600, 1080
    el = []

    # Background
    el.append(f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>')

    # Header
    el.append(rect(20, 16, 1560, 68, fill="#0F2744", stroke="#0F2744", rx=10))
    el.append(text(42, 46, "NeuroScreen Smartwatch — Complete Wiring & Passive Component Architecture", size=22, weight="bold", fill="#FFFFFF"))
    el.append(text(42, 68, "Power Supply (USB-C 5V -> LiPo 3.7V -> 3.3V) | Passives (R, C, D, Q1) | I2C (0x68, 0x57) | UART GPS | Haptic & SOS", size=12.5, fill="#CBD5E1"))

    # Legend (top right)
    leg_items = [
        ("VBUS 5V", "#DC2626"), ("VBAT / SW", "#EA580C"), ("3V3 Rail", "#2563EB"),
        ("I2C Bus", "#16A34A"), ("UART GPS", "#9333EA"), ("GPIO / Ctrl", "#0D9488"), ("GND", "#334155")
    ]
    lx = 920
    for name, col in leg_items:
        el.append(line(lx, 50, lx + 20, 50, stroke=col, sw=3.5))
        el.append(text(lx + 26, 54, name, size=11, weight="bold", fill="#E2E8F0"))
        lx += 92

    # ================= POWER SECTION (TOP ROW) =================
    el.append(rect(24, 102, 1552, 290, fill="#FFFFFF", stroke="#CBD5E1", sw=1.5, rx=10))
    el.append(text(42, 126, "A. POWER SUPPLY, CHARGING, PROTECTION & 3.3V REGULATION", size=14, weight="bold", fill="#0F2744"))

    # J1 USB-C
    el.append(rect(44, 150, 185, 195, fill="#FEF2F2", stroke="#DC2626", sw=2))
    el.append(text(136, 173, "J1: USB-C (16P)", size=13, weight="bold", fill="#991B1B", anchor="middle"))
    el.append(text(58, 198, "VBUS (5.0V)", size=11.5, weight="bold", fill="#DC2626"))
    el.append(text(58, 232, "CC1", size=11, fill="#334155"))
    el.append(text(58, 260, "CC2", size=11, fill="#334155"))
    el.append(text(58, 315, "GND / SHIELD", size=11, fill="#334155"))
    # R_CC1 & R_CC2
    el.append(line(95, 228, 125, 228, stroke="#334155", sw=2))
    el.append(pill(125, 217, 92, 22, "R_CC1 5.1k", bg="#FEF3C7", stroke="#D97706"))
    el.append(line(95, 256, 125, 256, stroke="#334155", sw=2))
    el.append(pill(125, 245, 92, 22, "R_CC2 5.1k", bg="#FEF3C7", stroke="#D97706"))
    el.append(line(217, 228, 222, 228, stroke="#334155", sw=2))
    el.append(line(217, 256, 222, 256, stroke="#334155", sw=2))
    el.append(polyline([(222, 228), (222, 312), (165, 312)], stroke="#334155", sw=2))
    el.append(text(185, 330, "to GND", size=10, fill="#475569"))

    # VBUS -> C_VBUS -> TP4056
    el.append(line(229, 194, 340, 194, stroke="#DC2626", sw=3.2))
    el.append(dot(275, 194, "#DC2626"))
    el.append(line(275, 194, 275, 228, stroke="#DC2626", sw=2))
    el.append(pill(235, 228, 88, 34, "C_VBUS\n10uF+100nF", bg="#DBEAFE", stroke="#2563EB"))
    el.append(text(279, 255, "10uF + 100nF", size=9.5, fill="#1E40AF", anchor="middle"))
    el.append(line(275, 262, 275, 290, stroke="#334155", sw=2))
    el.append(text(275, 304, "GND", size=10.5, weight="bold", fill="#334155", anchor="middle"))

    # TP4056 + DW01A
    el.append(rect(340, 150, 265, 215, fill="#FFF7ED", stroke="#EA580C", sw=2))
    el.append(text(472, 173, "TP4056 + DW01A + FS8205A", size=12.5, weight="bold", fill="#9A3412", anchor="middle"))
    el.append(text(472, 190, "LiPo Charger & Protection (4.20V CV)", size=10.5, fill="#C2410C", anchor="middle"))
    el.append(text(352, 214, "IN+ (5V)", size=11, weight="bold", fill="#DC2626"))
    el.append(text(552, 214, "BAT+", size=11, weight="bold", fill="#EA580C"))
    # R_PROG
    el.append(pill(354, 232, 115, 24, "R_PROG 3.0k (400mA)", bg="#FEF3C7", stroke="#D97706"))
    el.append(text(411, 269, "PROG -> GND", size=9.5, fill="#475569", anchor="middle"))
    # LEDs + R11/R12
    el.append(pill(354, 282, 118, 22, "R11 1k -> CHRG_RED", bg="#FEE2E2", stroke="#DC2626"))
    el.append(pill(354, 310, 118, 22, "R12 1k -> STDBY_GRN", bg="#DCFCE7", stroke="#16A34A"))
    # C_BAT
    el.append(pill(486, 232, 106, 26, "C_BAT 10uF -> GND", bg="#DBEAFE", stroke="#2563EB"))
    el.append(text(539, 280, "DW01A Cutoffs:", size=10, weight="bold", fill="#7C2D12", anchor="middle"))
    el.append(text(539, 295, "OV: 4.30V | UV: 2.40V", size=9.5, fill="#7C2D12", anchor="middle"))
    el.append(text(539, 310, "OC: ~2.5A | B- -> GND", size=9.5, fill="#7C2D12", anchor="middle"))

    # J2 LiPo 400mAh
    el.append(line(605, 210, 680, 210, stroke="#EA580C", sw=3.2))
    el.append(dot(642, 210, "#EA580C"))
    el.append(line(642, 210, 642, 265, stroke="#EA580C", sw=2.5))
    el.append(rect(612, 265, 115, 78, fill="#FFFBEB", stroke="#D97706", sw=2))
    el.append(text(669, 287, "J2: LiPo Cell", size=12, weight="bold", fill="#92400E", anchor="middle"))
    el.append(text(669, 305, "3.7V 400mAh", size=11, fill="#B45309", anchor="middle"))
    el.append(text(669, 323, "(3.0 - 4.2V)", size=10, fill="#78350F", anchor="middle"))

    # SW1 Slide Switch
    el.append(pill(680, 192, 125, 36, "SW1: PCM12SMTR", bg="#FFEDD5", stroke="#EA580C"))
    el.append(text(742, 242, "Main Power ON/OFF", size=9.5, fill="#9A3412", anchor="middle"))

    # VBAT_ADC Divider (R3 / R4)
    el.append(dot(662, 210, "#EA580C"))
    el.append(line(662, 210, 662, 154, stroke="#EA580C", sw=2))
    el.append(line(662, 154, 750, 154, stroke="#EA580C", sw=2))
    el.append(pill(750, 142, 84, 24, "R3 100k (1%)", bg="#FEF3C7", stroke="#D97706"))
    el.append(line(834, 154, 865, 154, stroke="#0D9488", sw=2))
    el.append(dot(850, 154, "#0D9488"))
    el.append(line(850, 154, 850, 174, stroke="#0D9488", sw=2))
    el.append(pill(810, 174, 84, 22, "R4 100k -> GND", bg="#FEF3C7", stroke="#D97706"))
    el.append(text(920, 158, "VBAT_ADC (<=2.1V) -> GPIO 1", size=10.5, weight="bold", fill="#0F766E"))

    # D1 Schottky -> LDO / ESP32 VIN -> 3V3 Rail
    el.append(line(805, 210, 865, 210, stroke="#EA580C", sw=3.2))
    el.append(pill(865, 192, 120, 36, "D1: BAT54 (SS14)", bg="#FEE2E2", stroke="#DC2626"))
    el.append(text(925, 242, "VBAT_SW (Vf ~0.3V)", size=9.5, fill="#991B1B", anchor="middle"))
    el.append(line(985, 210, 1045, 210, stroke="#EA580C", sw=3.2))

    # 3.3V LDO Box
    el.append(rect(1045, 165, 235, 115, fill="#EFF6FF", stroke="#2563EB", sw=2))
    el.append(text(1162, 188, "3.3V LDO Regulator", size=13, weight="bold", fill="#1E40AF", anchor="middle"))
    el.append(text(1162, 206, "(ESP32 Onboard or AP2112K-3.3)", size=10.5, fill="#1D4ED8", anchor="middle"))
    el.append(text(1162, 223, "Dropout <250mV | >=600mA", size=10.5, weight="bold", fill="#1E3A8A", anchor="middle"))
    el.append(pill(1062, 238, 200, 28, "C_3V3_BULK: 22uF + 100nF -> GND", bg="#DBEAFE", stroke="#2563EB"))

    # 3V3 Main Bus Output
    el.append(line(1280, 210, 1495, 210, stroke="#2563EB", sw=4))
    el.append(text(1388, 198, "3V3 MAIN RAIL (3.30V)", size=12, weight="bold", fill="#1D4ED8", anchor="middle"))
    el.append(text(1388, 230, "Peak: 560mA (Wi-Fi + Motor)", size=10.5, fill="#1E40AF", anchor="middle"))
    el.append(text(1388, 246, "Cont: ~130mA (IMU+PPG+GPS)", size=10.5, fill="#1E40AF", anchor="middle"))
    el.append(line(1495, 210, 1495, 430, stroke="#2563EB", sw=3.5))

    # ================= MAIN SYSTEM SECTION (BOTTOM HALF) =================
    # Central ESP32-S3 SuperMini
    el.append(rect(545, 425, 360, 340, fill="#F0F9FF", stroke="#0284C7", sw=2.5, rx=12))
    el.append(rect(635, 434, 180, 32, fill="#FEE2E2", stroke="#DC2626", sw=1.5, dash="5,3", rx=4))
    el.append(text(725, 454, "PCB ANTENNA KEEPOUT", size=10.5, weight="bold", fill="#991B1B", anchor="middle"))
    el.append(text(725, 488, "U5: ESP32-S3 SuperMini", size=16, weight="bold", fill="#0369A1", anchor="middle"))
    el.append(text(725, 507, "3.3V Logic | 40-95mA (500mA Wi-Fi Burst)", size=10.5, fill="#0C4A6E", anchor="middle"))

    # Left pins of U5
    el.append(text(560, 545, "GPIO 8  (I2C_SDA)", size=11.5, weight="bold", fill="#15803D"))
    el.append(text(560, 578, "GPIO 9  (I2C_SCL)", size=11.5, weight="bold", fill="#15803D"))
    el.append(text(560, 622, "3V3 / VIN", size=11.5, weight="bold", fill="#1D4ED8"))
    el.append(text(560, 668, "GPIO 4  (BTN_SOS)", size=11.5, weight="bold", fill="#0F766E"))
    el.append(text(560, 712, "GPIO 1  (VBAT_ADC)", size=11.5, weight="bold", fill="#0F766E"))

    # Right pins of U5
    el.append(text(890, 545, "(GPS_RX) GPIO 17", size=11.5, weight="bold", fill="#7E22CE", anchor="end"))
    el.append(text(890, 578, "(GPS_TX) GPIO 18", size=11.5, weight="bold", fill="#7E22CE", anchor="end"))
    el.append(text(890, 635, "(HAPTIC_DRV) GPIO 5", size=11.5, weight="bold", fill="#0F766E", anchor="end"))
    el.append(text(890, 685, "3V3 & GND", size=11.5, weight="bold", fill="#1D4ED8", anchor="end"))

    # Decoupling cap on U5
    el.append(pill(650, 725, 150, 26, "C_DEC1: 100nF (3V3-GND)", bg="#DBEAFE", stroke="#2563EB"))

    # -------- BOTTOM CENTER: J3 ROUND SPI TFT DISPLAY (GC9A01 / ST7789) --------
    el.append(rect(505, 795, 440, 145, fill="#EFF6FF", stroke="#0284C7", sw=2))
    el.append(text(725, 818, "J3 (8-Pin): Round SPI TFT Display (GC9A01 / ST7789)", size=12.5, weight="bold", fill="#0369A1", anchor="middle"))
    el.append(text(725, 836, "VCC: 3.3V (~25-40mA Backlight) | Mounted Above PCB in Watch Bezel", size=10, fill="#0C4A6E", anchor="middle"))
    el.append(pill(522, 848, 195, 24, "SCL(12) | SDA(11) | RES(14)", bg="#E0F2FE", stroke="#0284C7"))
    el.append(pill(732, 848, 195, 24, "DC(13) | CS(10) | BLK(GPIO 6)", bg="#E0F2FE", stroke="#0284C7"))
    el.append(pill(522, 882, 210, 24, "C_TFT: 100nF + 4.7uF (3V3-GND)", bg="#DBEAFE", stroke="#2563EB"))
    el.append(pill(748, 882, 179, 24, "Pin1: GND | Pin2: 3V3 (0.5mm)", bg="#E2E8F0", stroke="#64748B"))
    el.append(text(725, 926, "SPI Bus (0.25mm traces from U5 GPIO 10, 11, 12, 13, 14 + GPIO 6 BLK)", size=9.8, weight="bold", fill="#0369A1", anchor="middle"))
    el.append(line(725, 765, 725, 795, stroke="#0284C7", sw=3))

    # -------- LEFT SIDE: I2C SENSORS + PULL-UPS + SW2 --------
    # I2C Pull-ups R1, R2
    el.append(line(545, 541, 355, 541, stroke="#16A34A", sw=2.6))
    el.append(line(545, 574, 355, 574, stroke="#16A34A", sw=2.6))
    el.append(dot(455, 541, "#16A34A"))
    el.append(dot(425, 574, "#16A34A"))
    el.append(line(455, 541, 455, 478, stroke="#16A34A", sw=2))
    el.append(line(425, 574, 425, 444, stroke="#16A34A", sw=2))
    el.append(pill(375, 456, 110, 22, "R1 4.7k -> 3V3", bg="#FEF3C7", stroke="#D97706"))
    el.append(pill(375, 422, 110, 22, "R2 4.7k -> 3V3", bg="#FEF3C7", stroke="#D97706"))

    # MPU6050 Box
    el.append(rect(40, 430, 315, 145, fill="#F0FDF4", stroke="#16A34A", sw=2))
    el.append(text(197, 453, "U7: MPU6050 (6-Axis IMU, 0x68)", size=12.5, weight="bold", fill="#166534", anchor="middle"))
    el.append(text(197, 471, "VCC: 3.3V | 3.8mA | AD0=GND | Center Rigid Mount", size=10, fill="#15803D", anchor="middle"))
    el.append(pill(55, 486, 130, 24, "C_DEC2: 100nF (VCC)", bg="#DBEAFE", stroke="#2563EB"))
    el.append(pill(195, 486, 145, 24, "2.2nF REGOUT (QFN only)", bg="#DBEAFE", stroke="#2563EB"))
    el.append(text(342, 545, "SDA", size=11, weight="bold", fill="#15803D", anchor="end"))
    el.append(text(342, 566, "SCL", size=11, weight="bold", fill="#15803D", anchor="end"))
    el.append(line(355, 562, 375, 562, stroke="#16A34A", sw=2.4))
    el.append(line(375, 562, 375, 574, stroke="#16A34A", sw=2.4))

    # MAX30102 Box
    el.append(rect(40, 600, 315, 145, fill="#F0FDF4", stroke="#16A34A", sw=2))
    el.append(text(197, 623, "U2/U3: MAX30102 (PPG HR/SpO2, 0x57)", size=12.5, weight="bold", fill="#166534", anchor="middle"))
    el.append(text(197, 641, "VIN: 3.3V | 1mA avg / 20-50mA LED | Bottom B.Cu", size=10, fill="#15803D", anchor="middle"))
    el.append(pill(55, 656, 135, 24, "C_DEC3: 100nF + 4.7uF", bg="#DBEAFE", stroke="#2563EB"))
    el.append(text(268, 672, "Skin Window Clear", size=10, weight="bold", fill="#166534", anchor="middle"))
    el.append(text(342, 704, "SDA", size=11, weight="bold", fill="#15803D", anchor="end"))
    el.append(text(342, 725, "SCL", size=11, weight="bold", fill="#15803D", anchor="end"))
    el.append(polyline([(355, 700), (392, 700), (392, 541)], stroke="#16A34A", sw=2.4))
    el.append(dot(392, 541, "#16A34A"))
    el.append(polyline([(355, 721), (408, 721), (408, 574)], stroke="#16A34A", sw=2.4))
    el.append(dot(408, 574, "#16A34A"))

    # SW2 Button + R9
    el.append(rect(40, 775, 315, 105, fill="#F0FDFA", stroke="#0D9488", sw=2))
    el.append(text(197, 798, "SW2: TL3342F160QG (User / SOS Button)", size=12, weight="bold", fill="#115E59", anchor="middle"))
    el.append(text(197, 816, "Short Press = Guided Test | 3s Hold = SOS", size=10, fill="#0F766E", anchor="middle"))
    el.append(pill(58, 832, 132, 24, "R9 10k Pull-up (3V3)", bg="#FEF3C7", stroke="#D97706"))
    el.append(pill(205, 832, 132, 24, "Pin2 -> GND (Active Low)", bg="#E2E8F0", stroke="#64748B"))
    el.append(polyline([(355, 825), (475, 825), (475, 664), (545, 664)], stroke="#0D9488", sw=2.4))

    # -------- RIGHT SIDE: GPS + HAPTIC MOTOR --------
    # ATGM336H GPS
    el.append(rect(1015, 430, 345, 165, fill="#FAF5FF", stroke="#9333EA", sw=2))
    el.append(text(1187, 454, "U4/U8: ATGM336H-5N31 (GPS/BeiDou)", size=12.5, weight="bold", fill="#6B21A8", anchor="middle"))
    el.append(text(1187, 472, "VCC: 3.3V (2.7-3.6V) | 25-35mA | 9600 Baud UART", size=10, fill="#7E22CE", anchor="middle"))
    el.append(pill(1035, 488, 145, 24, "C_DEC4: 100nF + 10uF", bg="#DBEAFE", stroke="#2563EB"))
    el.append(text(1030, 545, "TXD", size=11, weight="bold", fill="#7E22CE"))
    el.append(text(1030, 578, "RXD", size=11, weight="bold", fill="#7E22CE"))
    el.append(line(905, 541, 1015, 541, stroke="#9333EA", sw=2.6))
    el.append(line(905, 574, 1015, 574, stroke="#9333EA", sw=2.6))
    # J4 GPS Antenna
    el.append(line(1360, 515, 1425, 515, stroke="#9333EA", sw=3))
    el.append(text(1392, 505, "50 Ohm RF", size=9.5, weight="bold", fill="#6B21A8", anchor="middle"))
    el.append(rect(1425, 470, 130, 90, fill="#F3E8FF", stroke="#9333EA", sw=2))
    el.append(text(1490, 503, "J4: U.FL / IPEX", size=11.5, weight="bold", fill="#6B21A8", anchor="middle"))
    el.append(text(1490, 521, "GPS_ANT", size=11, fill="#7E22CE", anchor="middle"))
    el.append(text(1490, 539, "Shield -> GND", size=9.5, fill="#475569", anchor="middle"))

    # Haptic Motor Driver Circuit (GPIO 5 -> R5 -> Q1 -> M1 + D2 Flyback)
    el.append(rect(1015, 620, 540, 260, fill="#F0FDFA", stroke="#0D9488", sw=2))
    el.append(text(1285, 644, "Haptic Feedback Driver (M1 Coin Vibration Motor)", size=13, weight="bold", fill="#115E59", anchor="middle"))
    el.append(line(905, 631, 965, 631, stroke="#0D9488", sw=2.6))
    el.append(polyline([(965, 631), (965, 700), (1035, 700)], stroke="#0D9488", sw=2.6))
    el.append(pill(1035, 686, 95, 28, "R5: 1.0 kOhm", bg="#FEF3C7", stroke="#D97706"))
    el.append(line(1130, 700, 1175, 700, stroke="#0D9488", sw=2.4))

    # Q1 Transistor
    el.append(rect(1175, 668, 145, 92, fill="#FFFFFF", stroke="#0F766E", sw=2))
    el.append(text(1247, 690, "Q1: S8050 / 2N2222", size=11, weight="bold", fill="#115E59", anchor="middle"))
    el.append(text(1247, 707, "(or AO3400A NMOS)", size=9.5, fill="#0F766E", anchor="middle"))
    el.append(text(1247, 725, "B<-R5 | C->M1-", size=9.5, fill="#334155", anchor="middle"))
    el.append(text(1247, 742, "Emitter -> GND", size=9.5, weight="bold", fill="#334155", anchor="middle"))

    # M1 Motor + D2 Flyback
    el.append(line(1320, 712, 1385, 712, stroke="#0D9488", sw=2.6))
    el.append(rect(1385, 668, 150, 88, fill="#ECFEFF", stroke="#0E7490", sw=2))
    el.append(text(1460, 694, "M1: Coin Motor", size=12, weight="bold", fill="#155E75", anchor="middle"))
    el.append(text(1460, 713, "3.3V | 70-85 mA", size=10.5, fill="#0E7490", anchor="middle"))
    el.append(text(1460, 732, "M+ -> 3V3 | M- -> Q1", size=9.5, fill="#334155", anchor="middle"))

    el.append(pill(1175, 785, 360, 32, "D2: 1N4148 / BAT54 Flyback Diode (Cathode->3V3, Anode->Q1 Collector)", bg="#FEE2E2", stroke="#DC2626"))
    el.append(text(1285, 848, "PCB Trace Widths: Power (VBUS, VBAT, 3V3, M1) = 0.50 mm (20 mil) | Signals (I2C, UART, GPIO) = 0.25 mm (10 mil)", size=10.5, weight="bold", fill="#0F2744", anchor="middle"))

    # Footer note
    el.append(rect(24, 965, 1552, 92, fill="#F1F5F9", stroke="#94A3B8", sw=1.2, rx=8))
    el.append(text(42, 990, "PCB Layout & Fabrication Notes (38 x 40 mm, 2-Layer FR-4):", size=12, weight="bold", fill="#0F2744"))
    el.append(text(42, 1012, "1. Connect 3V3 Rail (Blue) + 100nF C_DEC to ESP32-S3, MPU6050, MAX30102, ATGM336H, TFT J3, and M1+.  2. Flood solid GND pour on B.Cu with 6-10 stitching vias.", size=11, fill="#334155"))
    el.append(text(42, 1034, "3. Orient SW1 actuator outward on left board edge.  4. Keep ESP32-S3 antenna & MAX30102 bottom optical window clear.  5. Run KiCad/EasyEDA DRC = 0 errors.", size=11, fill="#334155"))

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n' + "\n".join(el) + "\n</svg>"
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Saved SVG diagram: {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
