r"""
Generate NeuroScreen_Master_Project_Bundle.pdf in docs/
combining the complete project summary, ML benchmarks, software & mobile app,
BLE firmware, PCB electrical reference, hardware BOM, conference Q&A, and Claude handoff.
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

OUT_PDF = Path(r"C:\Users\Sakth\NeuroScreen\docs\NeuroScreen_Master_Project_Bundle.pdf")

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0E7490")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
BOX_BG = colors.HexColor("#ECFEFF")
BOX_BORDER = colors.HexColor("#0891B2")
QA_BG = colors.HexColor("#F1F5F9")


def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=18,
            textColor=NAVY, spaceAfter=4, alignment=0
        ),
        "sub": ParagraphStyle(
            "Sub", parent=base["Normal"], fontName="Helvetica", fontSize=9.3,
            textColor=colors.HexColor("#475569"), spaceAfter=10
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=12.5,
            textColor=NAVY, spaceBefore=9, spaceAfter=4
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
            textColor=TEAL, spaceBefore=6, spaceAfter=3
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica", fontSize=8.7,
            leading=12, textColor=colors.HexColor("#1E293B"), spaceAfter=4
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


def callout(text: str, st: dict) -> Table:
    t = Table([[Paragraph(text, st["cell"])]], colWidths=[180 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BOX_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, BOX_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def qa_box(q: str, a: str, st: dict) -> Table:
    t = Table([[Paragraph(f"<b>Q: {q}</b><br/><b>A:</b> {a}", st["cell"])]], colWidths=[180 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), QA_BG),
        ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return t


def add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(15 * mm, 10 * mm, "NeuroScreen Master Project Bundle — Software, ML, Firmware, PCB, BOM & Conference Guide")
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
        title="NeuroScreen Master Project Bundle",
    )

    story = []
    story.append(Paragraph("NeuroScreen — Master Project Bundle (Complete Reference)", st["title"]))
    story.append(Paragraph(
        "All-in-one documentation: System Overview, AI/ML Benchmarks (v1-v4 + CNN-LSTM), Backend & Mobile Watch App, "
        "ESP32-S3 BLE Firmware, 38x40mm PCB Electrical Design, Hardware BOM, Conference Prep Q&A, and Claude Handoff.",
        st["sub"],
    ))

    # 1. OVERVIEW & RUN COMMANDS
    story.append(Paragraph("1. Project Overview, Environment &amp; Run Commands", st["h1"]))
    story.append(callout(
        "<b>Repo:</b> https://github.com/saktheeswar-max/Neuroscreen.git | <b>Local:</b> C:\\Users\\Sakth\\NeuroScreen<br/>"
        "<b>Backend (8000):</b> cd backend && ..\\venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000<br/>"
        "<b>Frontend (5500):</b> cd dashboard && ..\\venv\\Scripts\\python.exe -m http.server 5500 --bind 127.0.0.1<br/>"
        "<b>URLs:</b> Web Portal: http://127.0.0.1:5500/ | NeuroWatch S3 Mobile App: http://127.0.0.1:5500/mobile.html<br/>"
        "<b>Demo Logins (P002):</b> Doctor: demo-doctor@neuroscreen.local / DemoTest@2026! | Patient: demo-patient-p002@neuroscreen.local / DemoTest@2026!<br/>"
        "<b>Tests:</b> pytest tests/test_sqi_xai_geofence.py -q (5 passed). <i>Research prototype only — not a clinically validated diagnostic device.</i>",
        st,
    ))

    # 2. ML BENCHMARKS
    story.append(Paragraph("2. AI / ML Models &amp; 5-Fold Patient-Level PADS Progression", st["h1"]))
    ml_rows = [
        ["v1 XGBoost (96 freq)", "64.80%", "0.5961", "61.56%", "67.09%", "72.10%"],
        ["v2 HistGB (151 rich)", "68.01%", "0.6245", "63.68%", "69.62%", "77.54%"],
        ["v3 MiniRocket+LogReg+HistGB", "68.02%", "0.6268", "65.14%", "77.22%", "76.09%"],
        ["v4 ResMLP+HistGB+XGB (Active)", "69.08%", "0.6276", "63.93%", "73.42%", "80.80%"],
    ]
    story.append(make_table(
        ["3-Class Model Version", "Accuracy", "Macro-F1", "Balanced Acc", "Healthy Rec", "PD Rec"],
        ml_rows, [62, 22, 22, 26, 24, 24], st
    ))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Additional AI Pipelines:</b> (1) <b>6-Class Experimental XGBoost + XAI</b> (final_pads_xgboost_v1) + Dyskinesia/Tremor FFT Indicator; "
        "(2) <b>Autonomic Stress &amp; Sleep Screening</b> (stress_sleep_service.py — Paper Table I Hybrid CNN-LSTM over 150x7 windows: "
        "Relaxation / Physical / Cognitive / Emotional Stress + 0-100 Sleep Score); (3) <b>6-Condition Smartwatch Screening</b> (AFib, Sleep Apnea, "
        "Fever, RBD, HRV Stress, Fall Risk); (4) <b>SQI Gating &amp; Personal Baseline Locking</b>.",
        st["body"],
    ))

    # 3. SOFTWARE, MOBILE APP & FIRMWARE
    story.append(Paragraph("3. Software Platform, Mobile Watch App &amp; ESP32-S3 Firmware", st["h1"]))
    sw_rows = [
        ["FastAPI Backend (backend/)", "JWT RBAC (doctor/patient), X-Device-API-Key batch ingestion, SQI/baseline, GPS geofencing, SOS & medication alerts. Note: /auth, /prediction/xgboost, /inference have NO /api prefix; /api/patients and /api/sensor-data DO."],
        ["Web Portal (index.html, app.js)", "Clinician & Personal Patient Portal: live vitals, Tremor Spectrum, v4 3-class, 6-class + XAI, 6-condition screening, CNN-LSTM Stress & Sleep card, GPS geofencing."],
        ["NeuroWatch S3 App (mobile.*)", "5-tab installable PWA (Home, Sleep, GPS, Watch, Profile): Web Bluetooth (BLE) pairing, HR sparkline, 18s Tremor countdown, editable Medication Reminders, GPS Safe-Zone, Watch Controls (Buzz, Faces, Brightness, Fall/SOS)."],
        ["Firmware (neuroscreen_wristband.ino)", "100 Hz MPU6050 + MAX30102 + ATGM336H GPS + M1 haptic + Edge EMA filter (alpha=0.35) + 4-slot offline ring buffer + BLE GATT ('NeuroScreen Watch S3': BUZZ, FACE:0/1/2, GUIDED, MED_LOG, REM_CLEAR, REM_ADD, REM_NOW) + NTP alarms."],
    ]
    story.append(make_table(["Layer / Files", "Capabilities &amp; Notes"], sw_rows, [52, 128], st))

    # 4. PCB & ELECTRICAL DESIGN
    story.append(PageBreak())
    story.append(Paragraph("4. PCB &amp; Electrical Design Reference (38 x 40 mm, 2-Layer FR-4)", st["h1"]))
    story.append(Paragraph(
        "<b>Power Tree:</b> USB-C VBUS (5.0 V) &rarr; TP4056 (4.20 V CV / 400 mA CC) &rarr; DW01A + FS8205A Protection &rarr; "
        "3.7 V 400 mAh LiPo &rarr; SW1 (PCM12SMTR) &rarr; D1 Schottky (BAT54) &rarr; 3.3 V LDO (&lt;250 mV dropout, &ge;600 mA, e.g. AP2112K-3.3 — do NOT use AMS1117!) &rarr; <b>3V3 Rail</b> (~130 mA cont / ~560 mA Wi-Fi+Motor peak).",
        st["body"],
    ))
    pcb_rows = [
        ["U5: ESP32-S3 SuperMini", "3.3V / 5V VIN", "GPIO 8(SDA), 9(SCL), 17/18(GPS), 4(BTN), 5(HAPTIC), 1(ADC), 10-14 & 6(TFT). Keep antenna clear on ALL layers."],
        ["U7: MPU6050 &amp; U2: MAX30102", "3.3 V (I2C)", "MPU6050 (0x68) rigid center F.Cu; MAX30102 (0x57) flush B.Cu wrist window (no taller parts below lens)."],
        ["U4: ATGM336H + J4 U.FL", "3.3 V (UART)", "9600 baud UART (GPIO 17/18); short 50-ohm RF trace to J4 U.FL antenna jack."],
        ["J3: 8-Pin Round SPI TFT", "3.3 V (SPI)", "GC9A01 1.28\": 1:GND, 2:3V3(+100nF+4.7uF), 3:SCK(12), 4:MOSI(11), 5:RST(14), 6:DC(13), 7:CS(10), 8:BLK(GPIO6)."],
        ["Resistors (0603 SMD)", "1/10 W", "R_CC1/2: 5.1k (USB-C), R1/R2: 4.7k (I2C), R3/R4: 100k (VBAT_ADC), R_PROG: 3.0k (400mA), R5: 1.0k (Q1), R11/12: 1.0k (LEDs), R9: 10k."],
        ["Caps, Diodes &amp; Q1", "10-16 V", "22uF+100nF (3V3 bulk), 10uF+100nF (VBUS), 10uF (BAT), 100nF per IC; D1: BAT54, D2: 1N4148 flyback across M1, Q1: S8050/AO3400A."],
        ["Routing &amp; DRC Rules", "2-Layer", "Power: 0.50 mm (20 mil); Signals: 0.25 mm (10 mil); solid B.Cu GND pour + stitching vias; SW1 slider outward; 0 DRC errors."],
    ]
    story.append(make_table(["Block / Component", "Rating", "Pinout &amp; PCB Layout Rule"], pcb_rows, [42, 28, 110], st))

    # 5. UPDATED BOM
    story.append(Paragraph("5. Updated Hardware BOM &amp; Cost Estimate (~Rs. 2,800 - 4,600)", st["h1"]))
    bom_rows = [
        ["ESP32-S3 SuperMini (Wi-Fi + BLE 5.0)", "1", "Rs. 350 - 480", "GC9A01 1.28\" Round SPI TFT (8-pin)", "1", "Rs. 320 - 480"],
        ["MPU6050 IMU + MAX30102 PPG", "1 ea", "Rs. 240 - 400", "ATGM336H GPS + U.FL Patch Antenna", "1 ea", "Rs. 470 - 700"],
        ["3.7 V 400 mAh LiPo + TP4056/DW01A", "1 set", "Rs. 220 - 360", "USB-C 16P + AP2112K-3.3 + SW1/SW2/M1", "1 set", "Rs. 100 - 200"],
        ["0603 R/C/LEDs/Diodes/Q1 + J3/J4", "1 set", "Rs. 130 - 230", "5x 38x40mm PCBs + 3D Case + Strap + Misc", "1 set", "Rs. 980 - 1,950"],
    ]
    story.append(make_table(
        ["Item Group A", "Qty", "Est. INR", "Item Group B", "Qty", "Est. INR"],
        bom_rows, [54, 12, 24, 54, 12, 24], st
    ))

    # 6. CONFERENCE PREP Q&A
    story.append(PageBreak())
    story.append(Paragraph("6. Conference Paper Summary &amp; Top Reviewer Q&amp;A", st["h1"]))
    story.append(callout(
        "<b>Paper Results (UT Dallas Non-EEG PhysioNet Dataset [15]):</b> 20 subjects, 17,540 windows (150x7, 5s 50% overlap, 80:20 split), "
        "4 classes (Relaxation, Physical, Cognitive, Emotional Stress). <b>Proposed CNN-LSTM: 97.46% Acc, 97.12% Prec, 96.84% Rec, 96.98% F1, "
        "97.71% Spec, 98.03% AUC</b> (vs. Transformer 96.15%, CNN 94.27%, LSTM 93.61%, RF 91.85%, SVM 89.32%).",
        st,
    ))
    story.append(Spacer(1, 5))
    qas = [
        ("Dataset uses healthy subjects under stress, not Parkinson's/epilepsy patients?",
         "We note this transparently in Section IV: autonomic stress dysregulation is an early precursor, and this validates the multi-sensor CNN-LSTM pipeline before clinical disease cohorts (EEG epilepsy & Parkinson's motor data)."),
        ("50%-overlapping windows in 80:20 split — could subject leakage inflate 97.46%?",
         "Segment-level splitting measures within-cohort accuracy; strict Leave-One-Subject-Out (LOSO) CV on larger clinical cohorts is planned next."),
        ("Where does 150 x 7 come from?",
         "7 channels = acc_x, acc_y, acc_z, skin temp, EDA, SpO2, HR, resampled to 30 Hz over 5 seconds (150 time steps)."),
        ("Edge vs. Cloud & Wi-Fi dropouts?",
         "ESP32 handles acquisition, EMA noise filtering, normalization, and a 4-slot offline ring buffer; cloud runs full inference. TFLite Micro edge quantization is planned next."),
        ("Why did CNN-LSTM beat Transformer (96.15%)?",
         "Conv1D + LSTM provides stronger local inductive bias on moderate-sized physiological datasets (17,540 windows), whereas Transformers need much larger datasets."),
    ]
    for q, a in qas:
        story.append(qa_box(q, a, st))
        story.append(Spacer(1, 3.5))

    # 7. NEXT STEPS & HANDOFF
    story.append(Paragraph("7. Immediate Next Steps (Other Desktop / Hardware Bring-Up)", st["h1"]))
    story.append(callout(
        "<b>1. Sync Git:</b> Run <i>git push origin main</i> on source PC, then <i>git clone / git pull</i> on new desktop.<br/>"
        "<b>2. Finish PCB:</b> Complete KiCad routing (8-pin J3 TFT, 5.1k CC1/CC2, outward SW1, 0 DRC errors) &amp; order boards.<br/>"
        "<b>3. Bring-Up:</b> Swap SSD1306 to GC9A01 in neuroscreen_wristband.ino, flash ESP32-S3, test local real-time Wi-Fi + BLE + Mobile App, then deploy to cloud.",
        st,
    ))

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Generated: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
