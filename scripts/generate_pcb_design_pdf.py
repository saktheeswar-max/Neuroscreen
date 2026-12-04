"""
Generate NeuroScreen_PCB_Electrical_Design_Reference.pdf in docs/
using ReportLab: complete component working voltages, current budgets,
power supply tree, resistors, capacitors, semiconductors, and PCB layout rules.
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

OUT_PDF = Path(r"C:\Users\Sakth\NeuroScreen\docs\NeuroScreen_PCB_Electrical_Design_Reference.pdf")

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0E7490")
LIGHT_BG = colors.HexColor("#F1F5F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_BORDER = colors.HexColor("#D97706")


def build_styles():
    base = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "DocTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=18,
        textColor=NAVY, spaceAfter=4, alignment=0
    )
    s_sub = ParagraphStyle(
        "DocSub", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
        textColor=colors.HexColor("#475569"), spaceAfter=10
    )
    s_h1 = ParagraphStyle(
        "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=12.5,
        textColor=NAVY, spaceBefore=10, spaceAfter=5
    )
    s_h2 = ParagraphStyle(
        "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
        textColor=TEAL, spaceBefore=7, spaceAfter=3
    )
    s_body = ParagraphStyle(
        "Body", parent=base["Normal"], fontName="Helvetica", fontSize=8.8,
        leading=12, textColor=colors.HexColor("#1E293B"), spaceAfter=4
    )
    s_cell = ParagraphStyle(
        "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.6,
        leading=9.8, textColor=colors.HexColor("#0F172A")
    )
    s_cell_b = ParagraphStyle(
        "CellB", parent=s_cell, fontName="Helvetica-Bold"
    )
    s_hdr = ParagraphStyle(
        "Hdr", parent=s_cell, fontName="Helvetica-Bold", textColor=colors.white
    )
    return {
        "title": s_title, "sub": s_sub, "h1": s_h1, "h2": s_h2,
        "body": s_body, "cell": s_cell, "cell_b": s_cell_b, "hdr": s_hdr
    }


def make_table(headers: list[str], rows: list[list[str]], col_widths_mm: list[float], st: dict) -> Table:
    data = [[Paragraph(h, st["hdr"]) for h in headers]]
    for r in rows:
        data.append([
            Paragraph(str(c), st["cell_b"] if i == 0 else st["cell"])
            for i, c in enumerate(r)
        ])
    t = Table(data, colWidths=[w * mm for w in col_widths_mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def callout(text: str, st: dict) -> Table:
    t = Table([[Paragraph(text, st["cell"])]], colWidths=[180 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, WARN_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(15 * mm, 10 * mm, "NeuroScreen Wearable — PCB & Electrical Design Reference (Rev 1.0)")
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
        title="NeuroScreen PCB & Electrical Design Reference",
    )

    story = []
    story.append(Paragraph("NeuroScreen Smartwatch — PCB & Electrical Design Reference", st["title"]))
    story.append(Paragraph(
        "Complete point-to-point hardware specification for KiCad / EasyEDA schematic capture, component selection, "
        "power supply budgeting, passive values, and 2-layer PCB routing (38 x 40 mm Carrier Board).",
        st["sub"],
    ))

    # SECTION 1: Power Supply & Current Budget
    story.append(Paragraph("1. Power Supply Architecture & Current Budget", st["h1"]))
    story.append(Paragraph(
        "<b>Power Tree:</b> USB-C VBUS (5.0 V) &rarr; TP4056 LiPo Charger (4.20 V CV / 400 mA CC) &rarr; "
        "DW01A + FS8205A Battery Protection &rarr; 3.7 V 400 mAh LiPo &rarr; SW1 (PCM12SMTR Slide Switch) &rarr; "
        "D1 Schottky (BAT54) &rarr; 3.3 V LDO Regulator (on ESP32-S3 SuperMini or dedicated ME6211C33/AP2112K-3.3, &ge;600 mA) &rarr; "
        "<b>3V3 Main Rail</b> feeding ESP32-S3, MPU6050, MAX30102, ATGM336H GPS, and M1 Haptic Motor.",
        st["body"],
    ))

    pwr_rows = [
        ["VBUS_5V", "4.75 - 5.25 V (5.0 V nom)", "500 mA max (USB-C)", "USB-C J1 (5.1k CC1/CC2) &rarr; TP4056 IN+ &rarr; USB-C charging input only"],
        ["VBAT / VBAT_SW", "3.00 - 4.20 V (3.7 V nom)", "600 mA peak burst", "400 mAh LiPo &rarr; SW1 &rarr; D1 &rarr; VIN (5V/LDO input) + R3/R4 ADC divider"],
        ["3V3 (Main Rail)", "3.20 - 3.36 V (3.30 V nom)", "600 mA rated LDO", "Feeds ESP32-S3 (350-500 mA Wi-Fi peak), GPS (35 mA), IMU (4 mA), PPG (20 mA), Motor (85 mA)"],
        ["GND", "0.00 V Reference", "Solid B.Cu Pour", "Common return for all ICs, battery negative (B-), USB-C shield, Q1 emitter"],
    ]
    story.append(make_table(
        ["Power Rail", "Working Voltage", "Max Current", "Source & Load Path"],
        pwr_rows, [32, 38, 34, 76], st
    ))
    story.append(Spacer(1, 5))

    cur_rows = [
        ["ESP32-S3 SuperMini (U5)", "3.3 V (or 5 V VIN)", "40 - 95 mA (CPU) / 350 - 500 mA (Wi-Fi TX burst)", "Keep 10-22 uF bulk cap right on 3V3 pin"],
        ["MAX30102 PPG Sensor", "3.3 V VIN (1.8 V core)", "0.6 - 1.2 mA avg / 20 - 50 mA IR+Red LED pulse", "I2C 0x57; bottom-side wrist window"],
        ["MPU6050 6-Axis IMU", "3.3 V (2.375 - 3.46 V)", "3.8 mA active (accel + gyro @ 100 Hz)", "I2C 0x68; rigid center PCB mount"],
        ["ATGM336H-5N31 GPS", "3.3 V (2.7 - 3.6 V)", "25 - 35 mA acquisition / 18 mA tracking", "UART 9600 baud (GPIO17/18) + J4 U.FL"],
        ["ERM Coin Vibration Motor (M1)", "3.0 - 3.3 V", "70 - 85 mA active / ~110 mA start-up", "Driven via Q1 NPN/MOSFET + D2 flyback"],
        ["TP4056 + LEDs (Charging)", "5.0 V VBUS", "400 mA charge (R_PROG = 3.0 kOhm) + 6 mA LEDs", "1C safe charge rate for 400 mAh LiPo"],
        ["TOTAL SYSTEM PEAK", "3.3 V / VBAT", "~130 mA continuous | ~560 mA Wi-Fi+Motor peak", "~3 - 4 hrs continuous (~10+ hrs duty-cycled)"],
    ]
    story.append(make_table(
        ["Subsystem / IC", "Supply Voltage", "Current Draw (Typ / Peak)", "Design Note"],
        cur_rows, [45, 33, 54, 48], st
    ))
    story.append(Spacer(1, 5))
    story.append(callout(
        "<b>CRITICAL LDO RULE:</b> If using a separate 3.3 V regulator from VBAT (3.0-4.2 V), do <b>NOT</b> use an AMS1117-3.3 "
        "(its 1.1 V dropout fails below 4.4 V!). Use a low-dropout (&lt;250 mV), &ge;600 mA LDO such as <b>AP2112K-3.3</b>, "
        "<b>XC6220B331</b>, or <b>ME6211C33</b> (or rely on the ESP32-S3 SuperMini onboard LDO only if rated &ge;500 mA).",
        st,
    ))

    # SECTION 2: Active ICs & Modules
    story.append(PageBreak())
    story.append(Paragraph("2. Active ICs, Sensors & Modules — Electrical & Pinout Spec", st["h1"]))
    ic_rows = [
        ["U5: ESP32-S3 SuperMini", "3.3 V logic / 5 V VIN", "GPIO 8 (SDA), GPIO 9 (SCL), GPIO 17 (GPS_RX), GPIO 18 (GPS_TX), GPIO 4 (BTN), GPIO 5 (HAPTIC), GPIO 1 (VBAT_ADC)", "Keep top PCB antenna overhang 100% clear of copper/GND pour on all layers."],
        ["U2/U3: MAX30102 (PPG)", "VIN: 3.3 V (IC VDD 1.8 V, VLED+ 3.3-5 V)", "SDA, SCL (0x57), INT (opt), GND", "Place on B.Cu facing wrist skin. No taller components (headers/USB shield) may protrude below lens."],
        ["U7: MPU6050 (IMU)", "VCC: 3.3 V (2.375-3.46 V)", "SDA, SCL (0x68, AD0=GND), INT (opt)", "Mount flat & rigid at board center. If bare QFN-24: 2.2 nF on REGOUT (pin 20), 100 nF on CPOUT (pin 10)."],
        ["U4/U8: ATGM336H-5N31 (GPS)", "VCC: 3.3 V (2.7-3.6 V)", "TXD -> GPIO17, RXD -> GPIO18, PPS, RF_IN -> J4", "Route RF_IN to J4 (U.FL) as short 50-ohm trace; isolate from Wi-Fi antenna & I2C clock lines."],
        ["TP4056 + DW01A + FS8205A", "IN+: 5.0 V VBUS; BAT: 3.0-4.2 V", "PROG (3.0k -> GND), CHRG (LED1), STDBY (LED2)", "DW01A protects LiPo: overcharge 4.30 V, overdischarge 2.40 V, overcurrent ~2.5 A cutoff."],
        ["Q1: S8050 / 2N2222 / AO3400A", "Vce/Vds >= 20 V, Ic >= 500 mA", "Base/Gate <- R5 (1k) <- GPIO 5; Emitter/Source -> GND; Collector/Drain -> M1-", "Low-side switch for M1 vibration motor. Never drive motor directly from ESP32 GPIO (max 40 mA)."],
    ]
    story.append(make_table(
        ["Ref / Component", "Operating Voltage", "Key Pin Connections", "PCB Layout & Electrical Notes"],
        ic_rows, [38, 34, 52, 56], st
    ))

    # SECTION 3: Resistors
    story.append(Paragraph("3. Complete Resistor Specification (0603 SMD, 1/10 W)", st["h1"]))
    res_rows = [
        ["R1, R2", "4.7 kOhm (1%)", "I2C_SDA / I2C_SCL -> 3V3", "Mandatory I2C bus pull-ups for 100-400 kHz MPU6050 + MAX30102 communication."],
        ["R3, R4", "100 kOhm (1%)", "VBAT -> VBAT_ADC (GPIO1) -> GND", "1:1 precision divider scales 4.20 V LiPo down to 2.10 V (safe for 3.3 V ESP32-S3 ADC)."],
        ["R5", "1.0 kOhm (5%)", "GPIO 5 -> Q1 Base (or 100 Ohm + 10k PD if MOSFET)", "Limits ESP32 GPIO base current to ~2.6 mA while saturating Q1 for 85 mA motor load."],
        ["R_CC1, R_CC2", "5.1 kOhm (1%)", "USB-C J1 CC1 -> GND, CC2 -> GND", "CRITICAL: Without two separate 5.1k resistors on CC1 & CC2, USB-C PD chargers supply 0 V!"],
        ["R_PROG", "3.0 kOhm (1%) [or 2.4 kOhm]", "TP4056 PROG (pin 2) -> GND", "Sets LiPo charge current: I_chg = 1200 / R_PROG = 400 mA (1C for 400 mAh cell; 2.4k = 500 mA)."],
        ["R11, R12", "1.0 kOhm (5%)", "LED1 (CHRG_RED) & LED2 (STDBY_GRN)", "Limits status LED current from 5 V VBUS to ~3 mA (safe, visible, low heat)."],
        ["R9", "10 kOhm (5%)", "SW2 (GPIO 4) / EN pull-up to 3V3", "Prevents floating reset/button input during boot or EMI bursts."],
    ]
    story.append(make_table(
        ["Designator", "Value & Tolerance", "Net / Connection", "Engineering Purpose"],
        res_rows, [24, 34, 50, 72], st
    ))

    # SECTION 4: Capacitors & Diodes
    story.append(Paragraph("4. Capacitors, Diodes, Connectors & Actuators", st["h1"]))
    cap_rows = [
        ["C_VBUS1, C_VBUS2", "10 uF (10V X5R) + 100 nF (16V X7R)", "VBUS_5V -> GND (near J1 & TP4056)", "Filters USB-C hot-plug transients and stabilizes TP4056 input."],
        ["C_BAT", "10 uF (10V X5R, 0603/0805)", "VBAT -> GND (near TP4056 BAT+)", "Stabilizes charger loop when battery is disconnected or under pulse load."],
        ["C_3V3_BULK", "22 uF (or 2x 10 uF) 10V X5R, 0805", "3V3 -> GND (near ESP32 U5)", "Supplies 350-500 mA Wi-Fi TX & MAX30102 LED current spikes without brownout reset."],
        ["C_DEC (x4)", "100 nF / 0.1 uF (16V X7R, 0603)", "VCC -> GND at each IC (U5, U7, U2, U4)", "High-frequency noise bypass; place &lt; 2 mm from each IC supply pin."],
        ["C_MPU (bare IC)", "100 nF (CPOUT) + 2.2 nF (REGOUT)", "MPU6050 pins 10 & 20 -> GND", "Required only if soldering bare MPU6050 QFN-24 (already on breakout modules)."],
        ["D1", "BAT54 / SS14 Schottky (1A, 30V)", "VBAT_SW (Anode) -> VIN (Cathode)", "Low-drop (~0.3 V) reverse-current isolation between battery and USB 5 V."],
        ["D2", "1N4148 / BAT54 Flyback Diode", "Cathode -> 3V3, Anode -> Q1 Collector", "MANDATORY across M1 motor terminals to clamp inductive voltage spikes."],
        ["SW1 / SW2", "PCM12SMTR (Slide) / TL3342F160QG", "VBAT->VBAT_SW / GPIO4->GND", "Orient SW1 actuator facing OUTWARD at left board edge for case access."],
        ["J1 / J2 / J4 / M1", "USB_C_16P / LiPo Pads / U.FL / Coin Motor", "5V USB / 3.7V 400mAh / GPS_ANT / 3V3", "Use 4x M2 GND mounting holes at (+/-16.8, +/-17.8) mm; keep screw heads clear of pads."],
    ]
    story.append(make_table(
        ["Designator", "Value / Part Number", "Net / Placement", "Engineering Purpose"],
        cap_rows, [28, 46, 46, 60], st
    ))

    # SECTION 5: PCB Routing & Pre-Gerber Checklist
    story.append(Paragraph("5. PCB Layout & Pre-Gerber Verification Checklist (KiCad / EasyEDA)", st["h1"]))
    pcb_rows = [
        ["Trace Widths", "Power (VBUS, VBAT, VBAT_SW, 3V3, M1): 0.50 mm (20 mil) | Signals (I2C, UART, GPIO): 0.25 mm (10 mil)"],
        ["Ground Plane", "Solid GND copper pour on B.Cu (and F.Cu outside RF keepouts), stitched with 6-10 GND vias."],
        ["RF Keepouts", "Zero copper/traces on ALL layers under ESP32-S3 top PCB antenna; short 50-ohm trace to J4 GPS U.FL."],
        ["Silkscreen & DRC", "Move all ref designators off solder pads; verify SW1 faces outward; run DRC = 0 errors & 0 unrouted nets."],
        ["Fabrication Spec", "2-Layer FR-4, 1.0 or 1.6 mm thickness, 1 oz copper, ENIG (or Lead-Free HASL), 38.0 x 40.0 mm outline."],
    ]
    story.append(make_table(
        ["Rule Area", "Required Specification"],
        pcb_rows, [38, 142], st
    ))

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Generated: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
