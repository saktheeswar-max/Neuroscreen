r"""
Generate NeuroScreen_Component_Datasheets.pdf in docs/
using ReportLab: project-specific mini-datasheets for every active IC,
sensor, display, power/protection IC, switch, motor, and connector in NeuroScreen.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT_PDF = Path(r"C:\Users\Sakth\NeuroScreen\docs\NeuroScreen_Component_Datasheets.pdf")

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0E7490")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#D97706")


def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.5,
            textColor=NAVY, spaceAfter=4, alignment=0
        ),
        "sub": ParagraphStyle(
            "Sub", parent=base["Normal"], fontName="Helvetica", fontSize=9.2,
            textColor=colors.HexColor("#475569"), spaceAfter=10
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=12.2,
            textColor=NAVY, spaceBefore=8, spaceAfter=4
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.2,
            textColor=TEAL, spaceBefore=6, spaceAfter=3
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica", fontSize=8.6,
            leading=11.8, textColor=colors.HexColor("#1E293B"), spaceAfter=4
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.6,
            leading=9.9, textColor=colors.HexColor("#0F172A")
        ),
        "cell_b": ParagraphStyle(
            "CellB", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.6,
            leading=9.9, textColor=colors.HexColor("#0F172A")
        ),
        "hdr": ParagraphStyle(
            "Hdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.6,
            leading=9.9, textColor=colors.white
        ),
    }


def make_table(headers: list[str], rows: list[list[str]], widths_mm: list[float], st: dict) -> Table:
    data = [[Paragraph(h, st["hdr"]) for h in headers]]
    for r in rows:
        data.append([
            Paragraph(str(c), st["cell_b"] if i == 0 else st["cell"])
            for i, c in enumerate(r)
        ])
    t = Table(data, colWidths=[w * mm for w in widths_mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    return t


def note_box(text: str, st: dict) -> Table:
    t = Table([[Paragraph(text, st["cell"])]], colWidths=[180 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, WARN_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(15 * mm, 10 * mm, "NeuroScreen Watch S3 — Project-Specific Component Datasheet Compendium")
    canvas.drawRightString(195 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def main() -> None:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    st = build_styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title="NeuroScreen Component Datasheets",
    )

    story = []
    story.append(Paragraph("NeuroScreen Watch S3 — Component Datasheet Compendium", st["title"]))
    story.append(Paragraph(
        "Project-specific electrical ratings, pin configurations, I2C/UART/SPI specs, decoupling requirements, "
        "and PCB footprint notes for every component used in NeuroScreen.",
        st["sub"],
    ))

    # 1. ESP32-S3 SuperMini
    story.append(Paragraph("1. U5: ESP32-S3 SuperMini (Main MCU, Wi-Fi + BLE 5.0)", st["h1"]))
    story.append(make_table(
        ["Parameter", "Specification", "NeuroScreen Usage &amp; Pin Mapping"],
        [
            ["Core / Wireless", "Dual-core Xtensa LX7 @ 240 MHz; 802.11 b/g/n Wi-Fi + BLE 5.0", "Runs 100 Hz IMU+PPG acquisition, Edge EMA filter, Wi-Fi HTTP POST & BLE GATT."],
            ["Supply Voltage", "VDD: 3.0 - 3.6 V (3.3 V nom) | VIN/5V: 4.5 - 5.5 V", "Powered via VBAT_SW (D1) into VIN/LDO or 3V3 rail; max GPIO voltage = 3.6 V."],
            ["Current Draw", "40 - 95 mA active CPU | 350 - 500 mA Wi-Fi TX burst | ~15 uA deep sleep", "Requires 22 uF + 100 nF bulk capacitors right at 3V3-GND to prevent brownout."],
            ["GPIO Drive / ADC", "Max 40 mA/pin (20 mA safe) | 12-bit ADC (0 - 3.1 V @ 11dB atten.)", "GPIO 1 reads VBAT_ADC (max 2.1 V via R3/R4 100k divider). Never drive M1 directly."],
            ["Pin Assignment", "I2C: GPIO 8(SDA), 9(SCL) | UART: 17(RX), 18(TX) | SPI: 12(SCK), 11(MOSI), 10(CS), 13(DC), 14(RST)", "GPIO 4: SW2 button (active LOW) | GPIO 5: Q1 haptic | GPIO 6: TFT BLK."],
            ["PCB Keepout", "2.4 GHz onboard ceramic/PCB antenna at top end", "Zero copper pour or signal traces on ALL layers (F.Cu & B.Cu) under antenna."],
        ], [34, 62, 84], st
    ))

    # 2. MPU6050
    story.append(Paragraph("2. U7: MPU6050 (6-Axis Accelerometer + Gyroscope, QFN-24 / GY-521)", st["h1"]))
    story.append(make_table(
        ["Parameter", "Specification", "NeuroScreen Usage &amp; Wiring"],
        [
            ["Supply Voltage", "VDD: 2.375 - 3.46 V (3.3 V nom) | Abs Max: 6.0 V", "Connects to 3V3 rail + 100 nF ceramic cap (<2 mm from VDD pin)."],
            ["Current Draw", "3.8 mA (Accel + Gyro active) | 5 uA sleep", "Continuously sampled at 100 Hz (10 ms) for tremor, dyskinesia, steps & falls."],
            ["Interface / Addr", "I2C up to 400 kHz | Address: 0x68 (AD0 = GND) or 0x69 (AD0 = 3V3)", "AD0 tied to GND -> 0x68. Shares GPIO 8/9 with 4.7k pull-ups (R1, R2)."],
            ["Firmware Ranges", "Accel: +/-2/4/8/16 g | Gyro: +/-250/500/1000/2000 deg/s", "Configured to +/-4 g, +/-500 deg/s, 44 Hz DLPF in neuroscreen_wristband.ino."],
            ["Bare QFN-24 Caps", "Pin 10 (CPOUT): 100 nF to GND | Pin 20 (REGOUT): 2.2 nF to GND", "Required if soldering bare QFN-24 IC (already populated on GY-521 breakout)."],
            ["PCB Placement", "4 x 4 x 0.9 mm QFN-24", "Solder flat & rigid at board center (never on loose wires) to avoid resonance."],
        ], [34, 62, 84], st
    ))

    # 3. MAX30102
    story.append(Paragraph("3. U2/U3: MAX30102 (Optical PPG Heart Rate &amp; SpO2 Sensor)", st["h1"]))
    story.append(make_table(
        ["Parameter", "Specification", "NeuroScreen Usage &amp; Wiring"],
        [
            ["Supply Voltage", "IC VDD: 1.7 - 2.0 V (1.8 V) | VLED+: 3.1 - 5.25 V (Module VIN: 3.3 V)", "Onboard 1.8 V LDO on module takes 3V3. Add 100 nF + 4.7 uF decoupling on VIN."],
            ["Current Draw", "0.6 - 1.2 mA avg | 20 - 50 mA pulsed Red (660 nm) + IR (880 nm) LEDs", "LED current pulses need local 4.7 uF reservoir cap to keep 3V3 clean."],
            ["Interface / Addr", "I2C up to 400 kHz | Fixed Address: 0x57", "Connected to GPIO 8 (SDA) & GPIO 9 (SCL); sampled for HR, HRV & SpO2."],
            ["PCB Placement", "5.6 x 3.3 x 1.55 mm 14-pin OESIP optical package", "Mount on Bottom Layer (B.Cu) facing wrist skin; no taller parts may protrude lower."],
        ], [34, 62, 84], st
    ))

    # 4. ATGM336H-5N31 GPS + J4
    story.append(PageBreak())
    story.append(Paragraph("4. U4/U8: ATGM336H-5N31 (GPS / BeiDou Module) + J4 (U.FL Antenna)", st["h1"]))
    story.append(make_table(
        ["Parameter", "Specification", "NeuroScreen Usage &amp; Wiring"],
        [
            ["Supply Voltage", "VCC: 2.7 - 3.6 V (3.3 V nom) | V_BAT backup: 1.5 - 3.6 V", "Powered from 3V3 with 100 nF + 10 uF decoupling."],
            ["Current Draw", "~25 mA continuous tracking | ~35 mA cold acquisition", "Cold start TTFF ~32 s; warm start ~1 s."],
            ["Interface", "UART 9600 bps (default NMEA-0183), 3.3 V CMOS", "Module TXD -> ESP32 GPIO 17 (RX); Module RXD -> ESP32 GPIO 18 (TX)."],
            ["RF Sensitivity", "-162 dBm tracking / -148 dBm cold start | 1575.42 MHz", "Route RF_IN to J4 (U.FL) via shortest 50-ohm trace; keep clear of Wi-Fi antenna."],
            ["Package", "9.7 x 10.1 x 2.4 mm SMD module", "Use external passive/active ceramic patch antenna plugged into J4."],
        ], [34, 62, 84], st
    ))

    # 5. GC9A01 Round TFT
    story.append(Paragraph("5. J3: GC9A01 1.28&quot; Round IPS SPI TFT Display (240 x 240)", st["h1"]))
    story.append(make_table(
        ["Parameter", "Specification", "NeuroScreen Pinout (8-Pin J3)"],
        [
            ["Supply &amp; Logic", "VCC: 3.3 V (2.8 - 3.3 V) | SPI Logic: 3.3 V | Backlight: ~25 - 40 mA", "Add 100 nF + 4.7 uF cap near J3 Pin 2 (VCC)."],
            ["Interface", "4-Wire SPI up to 40-60 MHz (Driver IC: GC9A01)", "1:GND | 2:3V3 | 3:SCK(GPIO12) | 4:MOSI(GPIO11) | 5:RST(GPIO14) | 6:DC(GPIO13) | 7:CS(GPIO10) | 8:BLK(GPIO6)."],
            ["Mounting", "Module mounts above PCB inside top watch bezel", "Connects to PCB via low-profile 8-pin 1.0 mm JST-SH cable or flex header."],
        ], [34, 62, 84], st
    ))

    # 6. Power & Protection ICs
    story.append(Paragraph("6. Power Management: TP4056 + DW01A + FS8205A + AP2112K-3.3", st["h1"]))
    story.append(make_table(
        ["IC / Package", "Key Electrical Ratings", "NeuroScreen Configuration"],
        [
            ["TP4056 (ESOP-8)\nLiPo Charger", "VIN: 4.0 - 8.0 V (5.0 V USB-C) | V_FLOAT: 4.20 V +/-1% | Max 1000 mA", "I_CHG = 1200 / R_PROG. Use R_PROG = 3.0 kOhm -> 400 mA (1C for 400 mAh LiPo). R11/R12 (1k) drive Red/Green LEDs."],
            ["DW01A (SOT-23-6)\nBattery Protection", "Overcharge: 4.30 +/-0.05 V | Overdischarge: 2.40 +/-0.10 V | Quiescent: 3 uA", "Drives dual N-MOSFET FS8205A (TSSOP-8, Rds(on) ~28 mOhm) to cut B- on fault or >2.5 A short."],
            ["AP2112K-3.3 (SOT-23-5)\n3.3 V LDO", "VIN: 2.5 - 6.0 V | VOUT: 3.3 V +/-1.5% | IOUT: 600 mA | Dropout: 250 mV", "Critical low dropout lets watch run down to 3.4 V LiPo. Stable with 1-22 uF ceramic caps."],
        ], [38, 64, 78], st
    ))

    # 7. Switches, Motor, Semiconductors & Connectors
    story.append(Paragraph("7. Switches, Haptic Motor, Semiconductors &amp; Connectors", st["h1"]))
    story.append(make_table(
        ["Part / Ref", "Package &amp; Key Ratings", "NeuroScreen Role &amp; Notes"],
        [
            ["SW1: PCM12SMTR", "SMD SPDT Slide Switch | 300 mA @ 6 V DC | 10,000 cycles", "Main power cut (VBAT -> VBAT_SW). Orient actuator facing OUTWARD at left edge."],
            ["SW2: TL3342F160QG", "SMD Tactile Push Button | 50 mA @ 12 V DC | 160 gf", "User/SOS button (GPIO 4 to GND, R9 10k pull-up). <1s screen, 1-3s test, >=3s SOS."],
            ["M1: 1027/1030 Motor", "10 x 2.7 mm Coin ERM | 3.0 - 3.3 V | 70 - 85 mA (110 mA stall)", "M+ to 3V3, M- to Q1 Collector/Drain. Driven by GPIO 5 PWM/digital."],
            ["Q1: S8050 / AO3400A", "SOT-23 | S8050: 40 V, 500 mA NPN | AO3400A: 30 V, 5.7 A NMOS", "Low-side motor switch. R5 = 1.0 kOhm series resistor on Base/Gate from GPIO 5."],
            ["D1: BAT54 / SS14\nD2: 1N4148WS", "SOT-23 / SMA Schottky (Vf ~0.3 V, 1 A) | SOD-323 Fast Diode (100 V, 150 mA)", "D1 isolates battery from 5 V USB; D2 is MANDATORY flyback across M1 (Cathode->3V3)."],
            ["J1: USB_C_16P", "16-Pin SMD Type-C | 5 V VBUS, 3 A max", "MUST connect two 5.1 kOhm (1%) resistors: CC1->GND and CC2->GND for 5 V power."],
            ["MAX30205 (Optional)", "TDFN-8 | 2.7 - 3.3 V | +/-0.1 deg C (37-39 C) | 0.6 mA | I2C 0x48", "Optional Rev-2 clinical skin temperature sensor on GPIO 8/9 I2C bus."],
        ], [36, 62, 82], st
    ))

    story.append(Spacer(1, 5))
    story.append(note_box(
        "<b>DESIGN SAFETY REMINDER:</b> Verify <b>R_CC1 = 5.1 kOhm</b> and <b>R_CC2 = 5.1 kOhm</b> on USB-C J1, "
        "<b>D2 (1N4148)</b> flyback across M1, <b>SW1</b> facing outward, and <b>0.50 mm</b> power traces before exporting Gerbers.",
        st,
    ))

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Generated: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
