r"""
Generate NeuroScreen_Conference_Preparation_Guide.pdf in docs/
using ReportLab: plain-English paper breakdown, glossary, slide-by-slide
speaking script, and 12 Q&A word-for-word answers for conference presentation.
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

OUT_PDF = Path(r"C:\Users\Sakth\NeuroScreen\docs\NeuroScreen_Conference_Preparation_Guide.pdf")

NAVY = colors.HexColor("#0F2744")
TEAL = colors.HexColor("#0E7490")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
TIP_BG = colors.HexColor("#ECFEFF")
TIP_BORDER = colors.HexColor("#0891B2")
QA_BG = colors.HexColor("#F1F5F9")


def build_styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17.5,
            textColor=NAVY, spaceAfter=4, alignment=0
        ),
        "sub": ParagraphStyle(
            "Sub", parent=base["Normal"], fontName="Helvetica", fontSize=9.5,
            textColor=colors.HexColor("#475569"), spaceAfter=10
        ),
        "h1": ParagraphStyle(
            "H1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=12.5,
            textColor=NAVY, spaceBefore=10, spaceAfter=5
        ),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
            textColor=TEAL, spaceBefore=7, spaceAfter=3
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontName="Helvetica", fontSize=9.0,
            leading=12.8, textColor=colors.HexColor("#1E293B"), spaceAfter=5
        ),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontName="Helvetica", fontSize=8.0,
            leading=10.5, textColor=colors.HexColor("#0F172A")
        ),
        "cell_b": ParagraphStyle(
            "CellB", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0,
            leading=10.5, textColor=colors.HexColor("#0F172A")
        ),
        "hdr": ParagraphStyle(
            "Hdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0,
            leading=10.5, textColor=colors.white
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
        ("BACKGROUND", (0, 0), (-1, -1), TIP_BG),
        ("BOX", (0, 0), (-1, -1), 0.8, TIP_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def qa_box(q: str, a: str, st: dict) -> Table:
    content = Paragraph(f"<b>Q: {q}</b><br/><br/><b>Say this:</b> {a}", st["cell"])
    t = Table([[content]], colWidths=[180 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), QA_BG),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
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
    canvas.drawString(15 * mm, 10 * mm, "NeuroScreen Conference Presentation & Q&A Preparation Guide")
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
        title="NeuroScreen Conference Preparation Guide",
    )

    story = []
    story.append(Paragraph("NeuroScreen — Conference Presentation & Q&A Preparation Guide", st["title"]))
    story.append(Paragraph(
        "Beginner-friendly study guide based directly on your paper: plain-English concepts, key numbers to memorize, "
        "10-slide speaking script, and word-for-word answers to tough reviewer questions.",
        st["sub"],
    ))

    # 1. 60-Second Summary
    story.append(Paragraph("1. Understand Your Paper in 60 Seconds (Plain English)", st["h1"]))
    story.append(callout(
        "<b>The Core Idea:</b> Checking for neurological problems (like Parkinson's, epilepsy, stroke, sleep disorders) "
        "usually requires expensive hospital visits. <b>NeuroScreen</b> is a low-cost wearable IoT + AI framework that "
        "continuously collects body signals using an <b>ESP32 microcontroller</b>, cleans and slices them into 5-second windows, "
        "runs a <b>Hybrid CNN-LSTM deep learning model</b> to classify neurological/stress risk, and sends results + automatic "
        "emergency alerts to a <b>cloud dashboard</b> for doctors. On the public UT Dallas PhysioNet dataset (17,540 segments), "
        "it achieved <b>97.46% accuracy</b> and <b>98.03% AUC</b>, beating SVM, Random Forest, CNN-only, LSTM-only, and Transformer.",
        st,
    ))

    # 2. Key Terms & Numbers Cheat Sheet
    story.append(Paragraph("2. Key Concepts & Numbers You Must Know", st["h1"]))
    terms = [
        ["4-Layer Architecture", "1) Physiological Sensing (6 sensors) -> 2) Edge Processing (ESP32: filter, normalize, buffer, Wi-Fi) -> 3) AI Screening (CNN-LSTM + Softmax) -> 4) Cloud Healthcare (DB, dashboard, alerts)."],
        ["6 Hardware Modalities vs. Dataset", "Hardware design has 6 sensors: EEG, Heart Rate, SpO2, Body Temp, Motion, Sleep. Because no public dataset has all 6 with disease labels, the paper validates on the UT Dallas Non-EEG Dataset [15] (20 healthy subjects, 3-axis accel + temp + EDA + SpO2 + HR)."],
        ["Input Shape (150 x 7)", "7 channels = acc_x, acc_y, acc_z, skin temp, EDA, SpO2, HR. Each 5-second window (50% overlap) has 150 time steps (30 Hz). Total = 17,540 windows (14,032 train / 3,508 test, 80:20 split)."],
        ["Why Hybrid CNN-LSTM?", "Conv1D layers (64 & 128 filters) extract local spatial/waveform patterns; LSTM layers (128 & 64 units) learn how those patterns change over time; Dropout (0.3 & 0.2) prevents overfitting; Softmax outputs 4 class probabilities."],
        ["4 Output Classes", "Relaxation (1,920 test), Physical Stress (476 test), Cognitive Stress (540 test), Emotional Stress (572 test). Most errors occur between Cognitive & Emotional stress because both raise heart rate & EDA."],
        ["Your Winning Metrics", "Accuracy: 97.46% | Precision: 97.12% | Recall: 96.84% | F1-score: 96.98% | Specificity: 97.71% | AUC: 98.03%. Stabilized around epoch 60 (Adam lr=0.001, batch=32)."],
        ["Baseline Comparison (Table II)", "SVM: 89.32% | Random Forest: 91.85% | LSTM-only: 93.61% | CNN-only: 94.27% | Transformer (4-head): 96.15% | Proposed CNN-LSTM: 97.46%."],
    ]
    story.append(make_table(["Topic", "Simple Explanation & Exact Numbers"], terms, [46, 134], st))

    # 3. 10-Slide Speaking Script
    story.append(PageBreak())
    story.append(Paragraph("3. Slide-by-Slide Speaking Script (~10 Minute Presentation)", st["h1"]))
    slides = [
        ["1. Title", "\"Good morning everyone. Today I am presenting NeuroScreen, an IoT-based framework for real-time neurological screening and remote healthcare monitoring.\""],
        ["2. Problem & Motivation", "\"Neurological conditions like Parkinson's and epilepsy need continuous tracking, but hospital visits are expensive and infrequent. Most existing IoT systems track only one condition or use one sensor. NeuroScreen combines multi-sensor monitoring, hybrid deep learning, and cloud alerts.\""],
        ["3. System Architecture (Fig. 1 & 2)", "\"Our framework has four layers: wearable sensing, an ESP32 edge controller for filtering, normalization, and Wi-Fi transmission, a hybrid CNN-LSTM screening model, and a cloud dashboard that triggers automatic alerts.\""],
        ["4. Preprocessing & Equations", "\"Because sensors have different scales and noise, the ESP32 filters noise, applies min-max normalization, and segments data into overlapping 5-second windows, extracting mean, standard deviation, energy, and RMS.\""],
        ["5. CNN-LSTM Model (Table I)", "\"The 150-by-7 window enters two Conv1D layers to capture local spatial features, followed by two LSTM layers to model temporal dependencies, and a Softmax layer for 4-class risk prediction.\""],
        ["6. Dataset & Setup", "\"We evaluated on the public UT Dallas Non-EEG PhysioNet dataset with 20 subjects across four states: Relaxation, Physical, Cognitive, and Emotional Stress, using 14,032 training and 3,508 test segments.\""],
        ["7. Training Curves", "\"As shown in the accuracy and loss curves, training and validation stabilize smoothly around epoch 60 above 97%, showing no overfitting.\""],
        ["8. Confusion Matrix (Fig. 5)", "\"NeuroScreen achieves 97.46% accuracy and 98.03% AUC. Minor confusion happens mainly between Cognitive and Emotional stress, which share similar heart-rate and EDA responses.\""],
        ["9. Baseline Comparison (Table II)", "\"Compared to SVM (89.32%), Random Forest (91.85%), standalone CNN or LSTM, and a Transformer (96.15%), our CNN-LSTM performs best because CNN+LSTM works well on moderate-sized physiological datasets.\""],
        ["10. Conclusion & Future Work", "\"To conclude, NeuroScreen offers a low-cost multi-sensor screening pipeline. Next, we will validate on clinical EEG/Parkinson's cohorts, run subject-independent testing, and compress the model for on-device ESP32 inference.\""],
    ]
    story.append(make_table(["Slide", "What to Say (Keep It Natural)"], slides, [42, 138], st))

    # 4. Top 12 Q&A
    story.append(PageBreak())
    story.append(Paragraph("4. Top 12 Questions Reviewers Will Ask & Exact Answers", st["h1"]))

    qas = [
        ("1. Your title mentions Parkinson's & epilepsy, but your dataset only has healthy subjects doing stress tasks. Isn't that a mismatch?",
         "That is a fair point, and we explicitly note it in Section IV. No public dataset combines all six modalities with clinical disease labels. Autonomic and stress-response dysregulation are early precursors of neurological risk, so this study validates the multi-sensor CNN-LSTM pipeline first. Clinical disease datasets (EEG epilepsy and Parkinson's motor cohorts) are our next validation step."),
        ("2. You used 50% overlapping windows and an 80:20 segment split. Could data leakage inflate 97.46% accuracy?",
         "Yes, segment-level splitting means windows from the same 20 subjects appear in both train and test, which measures within-cohort accuracy rather than unseen-subject generalization. We plan to run strict Leave-One-Subject-Out (LOSO) cross-validation on larger cohorts next."),
        ("3. Why weren't EEG and sleep sensors tested in the experiments?",
         "The UT Dallas dataset provides 5 non-EEG channels (3-axis accelerometer, temperature, EDA, SpO2, HR), where EDA serves as an arousal/sleep proxy. Validating the full 6-modality hardware on clinical EEG and sleep-stage datasets is part of our future work."),
        ("4. How did you get the input shape 150 x 7?",
         "The 7 channels are acc_x, acc_y, acc_z, skin temperature, EDA, SpO2, and heart rate. Each 5-second window resampled to 30 Hz gives 150 time steps, forming a 150 x 7 input tensor."),
        ("5. Why did CNN-LSTM (97.46%) beat the Transformer (96.15%)?",
         "Transformers lack strong local inductive bias and usually need very large datasets to excel. Conv1D + LSTM captures local waveform motifs and short-term temporal transitions more efficiently on 17,540 segments."),
        ("6. Does the CNN-LSTM run on the ESP32 itself or on the cloud?",
         "Currently, the ESP32 handles acquisition, filtering, normalization, and buffering, while the CNN-LSTM runs on the cloud server. Quantizing the model with TensorFlow Lite Micro for direct on-device ESP32 inference is our next engineering step."),
        ("7. What happens if Wi-Fi disconnects during an emergency?",
         "The ESP32 uses local data buffering so readings aren't lost during brief drops and retries transmission once reconnected. Moving lightweight inference onto the edge device will further allow offline local alerts."),
        ("8. Why is there confusion between Cognitive Stress and Emotional Stress in Fig. 5?",
         "Both cognitive load and emotional stress activate the sympathetic nervous system, raising heart rate and electrodermal activity (EDA) in very similar ways—making that minor overlap physiologically expected."),
        ("9. Why not use accuracy alone? Why report Specificity and AUC?",
         "The dataset has class imbalance (Relaxation has 9,600 samples vs. ~2,400-2,860 for stress classes). Reporting Precision (97.12%), Recall (96.84%), F1 (96.98%), Specificity (97.71%), and AUC (98.03%) proves the model isn't biased toward the majority class."),
        ("10. How do you handle sensor synchronization when sensors have different sampling rates?",
         "In the preprocessing layer, all sensor streams are timestamp-aligned, resampled to a common window rate, and normalized using min-max scaling (Eq. 5) so high-amplitude signals don't dominate."),
        ("11. How do you secure patient health data in the cloud?",
         "Data is transmitted over encrypted HTTPS/TLS links with device authentication keys, and only authorized clinicians can access patient dashboards and alerts."),
        ("12. What if a reviewer asks something you don't know?",
         "Stay calm and say: \"Thank you, that's a very insightful suggestion. In this initial framework study we focused on validating the multi-sensor CNN-LSTM pipeline, and we will definitely explore that in our upcoming clinical validation phase.\" Never guess or invent numbers!"),
    ]
    for q, a in qas:
        story.append(qa_box(q, a, st))
        story.append(Spacer(1, 4))

    # 5. Checklist
    story.append(Paragraph("5. Conference Day Quick Checklist", st["h1"]))
    story.append(callout(
        "<b>1.</b> Keep slides visual (Fig. 1, Fig. 2, Accuracy/Loss curves, Confusion Matrix Fig. 5, Bar chart) — never read paragraphs.<br/>"
        "<b>2.</b> Practice a 10-minute run-through with a timer so you leave 3-5 minutes for Q&A.<br/>"
        "<b>3.</b> Bring a 30-60s recorded demo video of your hardware/dashboard on your laptop (never depend on conference Wi-Fi).<br/>"
        "<b>4.</b> Memorize 5 numbers: <b>20 subjects</b>, <b>17,540 windows (150 x 7)</b>, <b>97.46% Accuracy</b>, <b>98.03% AUC</b>, <b>96.15% Transformer baseline</b>.",
        st,
    ))

    doc.build(story, onFirstPage=add_footer, onLaterPages=add_footer)
    print(f"Generated: {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
