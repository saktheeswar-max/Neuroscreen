r"""
Generate NeuroScreen_Updated_Hardware_BOM.pdf in docs/
using ReportLab: complete updated hardware shopping list with exact component
names, quantities, purposes, and estimated INR prices.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT_PDF = Path(r"C:\Users\Sakth\NeuroScreen\docs\NeuroScreen_Updated_Hardware_BOM.pdf")

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0E7490")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
NOTE_BG = colors.HexColor("#ECFEFF")
NOTE_BORDER = colors.HexColor("#0891B2")


def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.5,
            textColor=NAVY, spaceAfter=4, alignment=0
        ),
        "sub": ParagraphStyle(
            "Sub", parent=base["Normal"], fontName="Helvetica", fontSize=9.3,
            textColor=colors.HexColor("#475569"), spaceAfter=10
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=11.8,
            textColor=NAVY, spaceBefore=8, spaceAfter=4
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.8,
            leading=10.2, textColor=colors.HexColor("#0F172A")
        ),
        "cell_b": ParagraphStyle(
            "CellB", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8,
            leading=10.2, textColor=colors.HexColor("#0F172A")
        ),
        "hdr": ParagraphStyle(
            "Hdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.8,
            leading=10.2, textColor=colors.white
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
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def callout(text: str, st: dict) -> Table:
    t = Table([[Paragraph(text, st["cell"])]], colWidths=[180 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NOTE_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, NOTE_BORDER),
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
    canvas.drawString(15 * mm, 10 * mm, "NeuroScreen Watch S3 — Updated Hardware BOM & Shopping List")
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
        title="NeuroScreen Updated Hardware BOM",
    )

    story = []
    story.append(Paragraph("NeuroScreen Watch S3 — Updated Hardware BOM &amp; Price List", st["title"]))
    story.append(Paragraph(
        "Complete shopping list for 1 working smartwatch prototype + 5 custom 2-layer PCBs (38 x 40 mm) "
        "with Round SPI TFT, BLE + Wi-Fi, GPS, Haptic Motor, and SMD passives. Prices are estimated INR (Robu.in / Evelta / JLCPCB / LCSC).",
        st["sub"],
    ))

    story.append(Paragraph("1. Core Microcontrollers, Sensors &amp; Display", st["h1"]))
    sec1 = [
        ["ESP32-S3 SuperMini (Wi-Fi + BLE 5.0)", "1", "Main MCU (3.3 V logic, Wi-Fi upload + BLE GATT)", "Rs. 350 - 480"],
        ["GC9A01 1.28\" Round IPS SPI TFT (240x240, 3.3V, 8-pin)", "1", "Circular color watch display (connects to J3)", "Rs. 320 - 480"],
        ["MPU6050 (GY-521 breakout or QFN-24 IC)", "1", "6-axis Accel + Gyro (100 Hz tremor/fall/steps, I2C 0x68)", "Rs. 90 - 150"],
        ["MAX30102 (Low-profile PPG module or IC)", "1", "Heart Rate & SpO2 optical sensor (B.Cu, I2C 0x57)", "Rs. 150 - 250"],
        ["ATGM336H-5N31 GPS/BeiDou Module", "1", "Outdoor GPS coordinates & geofencing (9600 UART)", "Rs. 350 - 480"],
        ["U.FL / IPEX GPS Ceramic Patch Antenna (1575.42 MHz)", "1", "External GPS antenna plugged into J4", "Rs. 120 - 220"],
        ["MAX30205 or TMP117 (3.3 V I2C) [Optional]", "1", "Real skin/fever temperature sensor (I2C 0x48)", "Rs. 180 - 350"],
    ]
    story.append(make_table(["Component (Exact Name)", "Qty", "Purpose", "Est. Price (INR)"], sec1, [64, 12, 74, 30], st))

    story.append(Paragraph("2. Power Supply, Battery &amp; Charging", st["h1"]))
    sec2 = [
        ["3.7 V 400 mAh LiPo Battery (602030 / 502535 slim)", "1", "Main rechargeable watch cell (J2)", "Rs. 180 - 280"],
        ["TP4056 + DW01A + FS8205A (Charger & Protection)", "1", "4.20 V LiPo charging (400 mA) + UV/OV/OC protection", "Rs. 40 - 80"],
        ["USB-C 16-Pin SMD Receptacle (TYPE-C-31-M-12)", "1", "Charging & USB-C serial flashing port (J1)", "Rs. 15 - 30"],
        ["AP2112K-3.3TRG1 or ME6211C33 (SOT-23-5, >=600mA)", "1", "Low-dropout (<250 mV) 3.3 V LDO (if separate from U5)", "Rs. 15 - 30"],
    ]
    story.append(make_table(["Component (Exact Name)", "Qty", "Purpose", "Est. Price (INR)"], sec2, [64, 12, 74, 30], st))

    story.append(Paragraph("3. Switches, Motor, Semiconductors &amp; SMD Passives (0603)", st["h1"]))
    sec3 = [
        ["PCM12SMTR (SMD SPDT Slide Switch)", "1", "Main power ON/OFF (SW1, slider facing outward)", "Rs. 20 - 40"],
        ["TL3342F160QG (SMD Tactile Push Button)", "1", "Screen / Guided screening / 3s SOS button (SW2)", "Rs. 15 - 30"],
        ["1027 / 1030 Coin Vibration Motor (3 V ERM, ~75 mA)", "1", "Haptic alerts for Meds, Fall & SOS (M1)", "Rs. 35 - 60"],
        ["S8050 / 2N2222 NPN or AO3400A N-MOSFET (SOT-23)", "1", "Low-side driver switch for M1 motor (Q1)", "Rs. 5 - 15"],
        ["BAT54 / SS14 Schottky + 1N4148WS Flyback Diode", "1 ea", "Power isolation (D1) + motor spike clamp (D2)", "Rs. 10 - 20"],
        ["0603 Resistors: 5.1k (x2), 4.7k (x2), 100k (x2), 3.0k (x1), 1.0k (x3), 10k (x1)", "11", "USB-C CC1/2, I2C pull-ups, VBAT ADC divider, PROG, LEDs", "Rs. 30 - 60"],
        ["0603/0805 Capacitors: 100nF (x5), 4.7uF (x2), 10uF (x2), 22uF (x1), 2.2nF (x1)", "11", "IC decoupling (<2 mm from VCC) & Wi-Fi TX burst buffer", "Rs. 40 - 80"],
        ["0603 Red & Green LEDs + U.FL Jack (J4) + 8-Pin JST-SH Cable (J3)", "1 set", "Charge/Standby LEDs + GPS RF & TFT display connectors", "Rs. 50 - 90"],
    ]
    story.append(make_table(["Component (Exact Name)", "Qty", "Purpose", "Est. Price (INR)"], sec3, [64, 12, 74, 30], st))

    story.append(Paragraph("4. PCB Fabrication, Watch Enclosure &amp; Peripherals", st["h1"]))
    sec4 = [
        ["Custom 2-Layer FR-4 PCB (38.0 x 40.0 mm)", "5 pcs", "JLCPCB / LionCircuits / Robu PCB (1.0-1.6 mm, 1 oz)", "Rs. 450 - 900"],
        ["3D-Printed Watch Enclosure (SLA Resin / PETG)", "1", "From neuroscreen_watch_patent_v3.scad / Fusion 360", "Rs. 200 - 450"],
        ["20 mm Quick-Release Silicone Watch Strap + Bars", "1", "Standard 20 mm wrist strap", "Rs. 150 - 300"],
        ["M2 x 4 mm Stainless Screws (x4) + Kapton Tape + USB-C Data Cable", "1 set", "PCB mounting, LiPo insulation & firmware flashing", "Rs. 180 - 300"],
    ]
    story.append(make_table(["Item", "Qty", "Notes", "Est. Price (INR)"], sec4, [64, 12, 74, 30], st))

    story.append(Spacer(1, 6))
    story.append(callout(
        "<b>Estimated Total Prototype Cost (1 complete working watch + 5 bare PCBs): Rs. 2,800 - Rs. 4,600 (~$35 - $55 USD).</b><br/>"
        "<i>Note:</i> No separate Bluetooth or Wi-Fi IC is needed—the ESP32-S3 SuperMini includes both Wi-Fi and BLE 5.0 onboard. "
        "Prices are approximate retail estimates; verify live stock and shipping on Robu.in, Evelta, or LCSC.",
        st,
    ))

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Generated: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
