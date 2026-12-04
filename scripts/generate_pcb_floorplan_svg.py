r"""
Generate a physical PCB-making floorplan & routing reference SVG for the
NeuroScreen 38 x 40 mm 2-layer carrier PCB (F.Cu Top, B.Cu Bottom,
keepouts, trace widths, and pin-to-pin netlist).
Output: C:\Users\Sakth\NeuroScreen\docs\neuroscreen_pcb_floorplan_wiring.svg
"""

from __future__ import annotations

from pathlib import Path

OUT_SVG = Path(r"C:\Users\Sakth\NeuroScreen\docs\neuroscreen_pcb_floorplan_wiring.svg")


def rect(x, y, w, h, fill="#FFFFFF", stroke="#1E293B", sw=2, rx=8, dash="", op=1.0):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    op_s = f' fill-opacity="{op}"' if op < 1.0 else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{op_s} stroke="{stroke}" stroke-width="{sw}"{da}/>'


def circle(cx, cy, r, fill="#FFFFFF", stroke="#1E293B", sw=2):
    return f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def text(x, y, s, size=12, weight="normal", fill="#0F172A", anchor="start", family="Segoe UI, Arial, sans-serif"):
    s_esc = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s_esc}</text>'


def line(x1, y1, x2, y2, stroke="#1E293B", sw=2.5, dash=""):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{sw}" stroke-linecap="round"{da}/>'


def polyline(pts, stroke="#1E293B", sw=2.5, dash=""):
    p = " ".join(f"{x},{y}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{p}" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{da}/>'


def main() -> None:
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1600, 1080
    el = [f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>']

    # Header
    el.append(rect(20, 16, 1560, 68, fill="#0F2744", stroke="#0F2744", rx=10))
    el.append(text(42, 46, "NeuroScreen 38 x 40 mm 2-Layer PCB — Physical Placement & Routing Reference", size=21, weight="bold", fill="#FFFFFF"))
    el.append(text(42, 68, "KiCad / EasyEDA Floorplan | Top (F.Cu) + Bottom (B.Cu) + Antenna/Optical Keepouts + 0.50mm Power / 0.25mm Signal Rules", size=12.5, fill="#CBD5E1"))

    # ================= LEFT: SCALED PCB FLOORPLAN (38x40 mm @ 19 px/mm -> 722 x 760 px) =================
    bx, by, bw, bh = 70, 145, 722, 760
    # Dimension markers
    el.append(line(bx, by - 22, bx + bw, by - 22, stroke="#475569", sw=1.5))
    el.append(text(bx + bw / 2, by - 28, "38.0 mm (Board Width, Corner R = 4.0 mm)", size=12, weight="bold", fill="#334155", anchor="middle"))
    el.append(line(bx - 22, by, bx - 22, by + bh, stroke="#475569", sw=1.5))
    el.append(text(bx - 30, by + bh / 2, "40.0 mm", size=12, weight="bold", fill="#334155", anchor="middle"))

    # Board Substrate (Dark PCB green-slate with B.Cu GND pour hint)
    el.append(rect(bx, by, bw, bh, fill="#0B2E26", stroke="#F59E0B", sw=3, rx=76))
    el.append(rect(bx + 12, by + 12, bw - 24, bh - 24, fill="#0F3D32", stroke="#10B981", sw=1, dash="6,4", rx=64, op=0.6))

    # 4x M2 Mounting Holes at (+/-16.8, +/-17.8) mm -> inset ~2.2mm from edges (~42px)
    holes = [(bx + 54, by + 54), (bx + bw - 54, by + 54), (bx + 54, by + bh - 54), (bx + bw - 54, by + bh - 54)]
    for hx, hy in holes:
        el.append(circle(hx, hy, 28, fill="#D97706", stroke="#FDE68A", sw=2))
        el.append(circle(hx, hy, 14, fill="#F8FAFC", stroke="#92400E", sw=1.5))
        el.append(text(hx, hy + 42, "M2 GND", size=10, weight="bold", fill="#FDE68A", anchor="middle"))

    # U5: ESP32-S3 SuperMini (Top Center)
    ux, uy, uw, uh = bx + 220, by + 22, 282, 330
    el.append(rect(ux, uy, uw, uh, fill="#1E293B", stroke="#38BDF8", sw=2.5, rx=8))
    # Antenna Keepout at very top
    el.append(rect(ux + 16, uy + 8, uw - 32, 54, fill="#7F1D1D", stroke="#EF4444", sw=2, dash="6,3", rx=4))
    el.append(text(ux + uw / 2, uy + 33, "ANTENNA KEEPOUT (NO COPPER)", size=11, weight="bold", fill="#FCA5A5", anchor="middle"))
    el.append(text(ux + uw / 2, uy + 50, "Keep F.Cu & B.Cu clear on ALL layers", size=9.5, fill="#FECACA", anchor="middle"))
    el.append(text(ux + uw / 2, uy + 95, "U5: ESP32-S3 SuperMini", size=14, weight="bold", fill="#E0F2FE", anchor="middle"))
    el.append(text(ux + uw / 2, uy + 114, "(Top F.Cu - Flush / Low-Profile)", size=10.5, fill="#7DD3FC", anchor="middle"))
    el.append(text(ux + 16, uy + 148, "3V3 / VIN", size=10.5, weight="bold", fill="#60A5FA"))
    el.append(text(ux + 16, uy + 178, "GPIO 8 (SDA)", size=10.5, weight="bold", fill="#4ADE80"))
    el.append(text(ux + 16, uy + 204, "GPIO 9 (SCL)", size=10.5, weight="bold", fill="#4ADE80"))
    el.append(text(ux + 16, uy + 236, "GPIO 1 (ADC)", size=10.5, weight="bold", fill="#2DD4BF"))
    el.append(text(ux + 16, uy + 266, "GPIO 4 (BTN)", size=10.5, weight="bold", fill="#2DD4BF"))
    el.append(text(ux + uw - 16, uy + 148, "GND", size=10.5, weight="bold", fill="#CBD5E1", anchor="end"))
    el.append(text(ux + uw - 16, uy + 178, "GPIO 17 (RX)", size=10.5, weight="bold", fill="#C084FC", anchor="end"))
    el.append(text(ux + uw - 16, uy + 204, "GPIO 18 (TX)", size=10.5, weight="bold", fill="#C084FC", anchor="end"))
    el.append(text(ux + uw - 16, uy + 236, "GPIO 5 (HAPTIC)", size=10.5, weight="bold", fill="#2DD4BF", anchor="end"))
    el.append(rect(ux + 62, uy + 286, 158, 28, fill="#1E3A8A", stroke="#60A5FA", sw=1.5, rx=4))
    el.append(text(ux + uw / 2, uy + 304, "C_3V3: 22uF + 100nF", size=10, weight="bold", fill="#DBEAFE", anchor="middle"))

    # SW1 (Left Edge, Facing OUTWARD)
    el.append(rect(bx + 12, by + 130, 110, 125, fill="#431407", stroke="#FB923C", sw=2, rx=6))
    el.append(rect(bx - 10, by + 170, 26, 44, fill="#F97316", stroke="#FED7AA", sw=1.5, rx=3))
    el.append(text(bx + 68, by + 164, "SW1", size=12, weight="bold", fill="#FED7AA", anchor="middle"))
    el.append(text(bx + 68, by + 182, "PCM12SMTR", size=10, fill="#FDBA74", anchor="middle"))
    el.append(text(bx + 68, by + 200, "Slider faces", size=9.5, fill="#FFEDD5", anchor="middle"))
    el.append(text(bx + 68, by + 214, "OUTWARD!", size=10, weight="bold", fill="#FEF08A", anchor="middle"))
    el.append(text(bx + 68, by + 240, "VBAT -> VBAT_SW", size=9, fill="#FDBA74", anchor="middle"))

    # J2 LiPo Pads + Charger Zone (Mid/Lower Left)
    el.append(rect(bx + 26, by + 290, 165, 110, fill="#451A03", stroke="#F59E0B", sw=2, rx=6))
    el.append(text(bx + 108, by + 314, "J2: LiPo 400mAh", size=11.5, weight="bold", fill="#FEF3C7", anchor="middle"))
    el.append(text(bx + 108, by + 332, "B+ (VBAT) | B- (GND)", size=9.5, fill="#FDE68A", anchor="middle"))
    el.append(text(bx + 108, by + 354, "R3/R4: 100k Divider", size=9.5, fill="#5EEAD4", anchor="middle"))
    el.append(text(bx + 108, by + 372, "D1: BAT54 -> VIN", size=9.5, fill="#FCA5A5", anchor="middle"))

    el.append(rect(bx + 26, by + 425, 175, 210, fill="#3B0764", stroke="#F97316", sw=2, rx=6))
    el.append(text(bx + 113, by + 450, "Charger & Prot.", size=12, weight="bold", fill="#FFEDD5", anchor="middle"))
    el.append(text(bx + 113, by + 470, "TP4056 + DW01A", size=11, weight="bold", fill="#FDBA74", anchor="middle"))
    el.append(text(bx + 113, by + 492, "C_VBUS: 10uF+100nF", size=9.5, fill="#93C5FD", anchor="middle"))
    el.append(text(bx + 113, by + 512, "R_PROG: 3.0k (400mA)", size=9.5, fill="#FDE68A", anchor="middle"))
    el.append(text(bx + 113, by + 532, "C_BAT: 10uF -> GND", size=9.5, fill="#93C5FD", anchor="middle"))
    el.append(text(bx + 113, by + 556, "R11 1k -> CHRG_RED", size=9.5, fill="#FCA5A5", anchor="middle"))
    el.append(text(bx + 113, by + 576, "R12 1k -> STDBY_GRN", size=9.5, fill="#86EFAC", anchor="middle"))
    el.append(text(bx + 113, by + 602, "Trace: 0.50mm (20mil)", size=9.5, weight="bold", fill="#FDE047", anchor="middle"))

    # Center: MPU6050 (Top F.Cu) + MAX30102 (Bottom B.Cu)
    el.append(rect(bx + 235, by + 382, 245, 120, fill="#064E3B", stroke="#22C55E", sw=2.5, rx=8))
    el.append(text(bx + 357, by + 408, "U7: MPU6050 (TOP F.Cu)", size=12.5, weight="bold", fill="#BBF7D0", anchor="middle"))
    el.append(text(bx + 357, by + 428, "Rigid Center Mount | I2C 0x68", size=10, fill="#86EFAC", anchor="middle"))
    el.append(text(bx + 357, by + 448, "R1, R2: 4.7k I2C Pull-ups (3V3)", size=10, fill="#FDE68A", anchor="middle"))
    el.append(text(bx + 357, by + 468, "C_DEC2: 100nF (<2mm from VCC)", size=10, fill="#93C5FD", anchor="middle"))

    el.append(rect(bx + 235, by + 522, 245, 120, fill="#083344", stroke="#06B6D4", sw=2.5, dash="7,4", rx=8))
    el.append(text(bx + 357, by + 548, "U2/U3: MAX30102 (BOTTOM B.Cu)", size=12, weight="bold", fill="#A5F3FC", anchor="middle"))
    el.append(text(bx + 357, by + 568, "Wrist-Facing Optical Window (0x57)", size=10, fill="#67E8F9", anchor="middle"))
    el.append(text(bx + 357, by + 588, "C_DEC3: 100nF + 4.7uF on VIN", size=10, fill="#93C5FD", anchor="middle"))
    el.append(text(bx + 357, by + 608, "No taller parts on B.Cu!", size=10, weight="bold", fill="#FDE047", anchor="middle"))

    # Right Edge: SW2 + GPS + J4 + Haptic
    el.append(rect(bx + 545, by + 135, 152, 105, fill="#134E4A", stroke="#2DD4BF", sw=2, rx=6))
    el.append(text(bx + 621, by + 162, "SW2: Button", size=12, weight="bold", fill="#CCFBF1", anchor="middle"))
    el.append(text(bx + 621, by + 180, "TL3342F160QG", size=10, fill="#99F6E4", anchor="middle"))
    el.append(text(bx + 621, by + 200, "GPIO 4 + R9 10k", size=10, fill="#FDE68A", anchor="middle"))
    el.append(text(bx + 621, by + 218, "Pin 2 -> GND", size=9.5, fill="#CBD5E1", anchor="middle"))

    el.append(rect(bx + 520, by + 270, 178, 175, fill="#3B0764", stroke="#C084FC", sw=2, rx=6))
    el.append(text(bx + 609, by + 296, "U4: ATGM336H", size=12.5, weight="bold", fill="#F3E8FF", anchor="middle"))
    el.append(text(bx + 609, by + 314, "GPS/BeiDou 3.3V", size=10, fill="#E9D5FF", anchor="middle"))
    el.append(text(bx + 609, by + 334, "UART: GPIO 17/18", size=10, fill="#D8B4FE", anchor="middle"))
    el.append(text(bx + 609, by + 354, "C_DEC4: 100nF+10uF", size=9.5, fill="#93C5FD", anchor="middle"))
    el.append(rect(bx + 545, by + 372, 128, 56, fill="#581C87", stroke="#E9D5FF", sw=1.5, rx=4))
    el.append(text(bx + 609, by + 395, "J4: U.FL GPS_ANT", size=10.5, weight="bold", fill="#FAF5FF", anchor="middle"))
    el.append(text(bx + 609, by + 414, "Short 50-Ohm RF", size=9.5, fill="#E9D5FF", anchor="middle"))

    el.append(rect(bx + 515, by + 475, 182, 165, fill="#164E63", stroke="#22D3EE", sw=2, rx=6))
    el.append(text(bx + 606, by + 502, "Haptic Driver", size=12, weight="bold", fill="#CFFAFE", anchor="middle"))
    el.append(text(bx + 606, by + 522, "GPIO5 -> R5 (1k)", size=10, fill="#FDE68A", anchor="middle"))
    el.append(text(bx + 606, by + 542, "Q1: S8050 / AO3400", size=10, fill="#A5F3FC", anchor="middle"))
    el.append(text(bx + 606, by + 562, "D2: 1N4148 Flyback", size=10, weight="bold", fill="#FCA5A5", anchor="middle"))
    el.append(text(bx + 606, by + 586, "M1: Coin Motor", size=11, weight="bold", fill="#FFFFFF", anchor="middle"))
    el.append(text(bx + 606, by + 606, "(3V3 & Q1 Drain)", size=9.5, fill="#BAE6FD", anchor="middle"))

    # Bottom Center: J1 USB-C_16P
    el.append(rect(bx + 245, by + 662, 232, 108, fill="#450A0A", stroke="#EF4444", sw=2.5, rx=6))
    el.append(text(bx + 361, by + 690, "J1: USB_C_16P (Edge)", size=13, weight="bold", fill="#FEE2E2", anchor="middle"))
    el.append(text(bx + 361, by + 712, "VBUS (5V) -> 0.50mm to TP4056", size=10, fill="#FCA5A5", anchor="middle"))
    el.append(text(bx + 361, by + 732, "R_CC1 (5.1k) & R_CC2 (5.1k) -> GND", size=10.5, weight="bold", fill="#FDE047", anchor="middle"))
    el.append(text(bx + 361, by + 752, "4x Shield Pins -> GND Pour", size=9.5, fill="#CBD5E1", anchor="middle"))

    # Routing trace hints on board
    el.append(polyline([(bx + 245, by + 712), (bx + 113, by + 712), (bx + 113, by + 635)], stroke="#EF4444", sw=4))
    el.append(polyline([(bx + 122, by + 192), (bx + 220, by + 192)], stroke="#FB923C", sw=4))
    el.append(polyline([(bx + 502, by + 318), (bx + 520, by + 318)], stroke="#C084FC", sw=2.5))
    el.append(polyline([(bx + 502, by + 350), (bx + 530, by + 350), (bx + 530, by + 475)], stroke="#2DD4BF", sw=2.5))
    el.append(polyline([(bx + 220, by + 320), (bx + 205, by + 320), (bx + 205, by + 440), (bx + 235, by + 440)], stroke="#4ADE80", sw=2.5))

    # ================= RIGHT PANEL: PIN-TO-PIN PCB ROUTING TABLE =================
    rx, ry, rw, rh = 825, 125, 750, 920
    el.append(rect(rx, ry, rw, rh, fill="#FFFFFF", stroke="#CBD5E1", sw=1.8, rx=10))
    el.append(text(rx + 22, ry + 32, "PCB Routing Rules & Point-to-Point Netlist", size=16, weight="bold", fill="#0F2744"))

    # Trace width legend boxes
    el.append(rect(rx + 22, ry + 48, 345, 76, fill="#FEF2F2", stroke="#DC2626", sw=1.5, rx=6))
    el.append(text(rx + 36, ry + 70, "POWER TRACES: 0.50 mm (20 mil)", size=12, weight="bold", fill="#991B1B"))
    el.append(text(rx + 36, ry + 90, "VBUS_5V, VBAT, VBAT_SW, 3V3, M1+ / M1-", size=10.5, fill="#7F1D1D"))
    el.append(text(rx + 36, ry + 108, "Via size: 0.6 mm pad / 0.3 mm drill", size=10, fill="#7F1D1D"))

    el.append(rect(rx + 382, ry + 48, 346, 76, fill="#F0FDF4", stroke="#16A34A", sw=1.5, rx=6))
    el.append(text(rx + 396, ry + 70, "SIGNAL TRACES: 0.25 mm (10 mil)", size=12, weight="bold", fill="#166534"))
    el.append(text(rx + 396, ry + 90, "I2C_SDA/SCL, GPS_RX/TX, BTN_SOS, ADC", size=10.5, fill="#14532D"))
    el.append(text(rx + 396, ry + 108, "RF (ATGM336H -> J4): Short 50-Ohm trace", size=10, fill="#14532D"))

    # Netlist rows
    nets = [
        ("VBUS_5V", "J1 USB-C -> C_VBUS (10uF+100nF) -> TP4056 IN+", "#DC2626"),
        ("CC1 / CC2", "J1 CC1 -> R_CC1 (5.1k) -> GND | J1 CC2 -> R_CC2 (5.1k) -> GND", "#D97706"),
        ("VBAT", "J2 LiPo+ / TP4056 BAT+ -> C_BAT (10uF) -> SW1 COM & R3 (100k)", "#EA580C"),
        ("VBAT_SW", "SW1 NO -> D1 (BAT54) -> U5 VIN (or 3.3V LDO IN)", "#EA580C"),
        ("VBAT_ADC", "R3 (100k to VBAT) + R4 (100k to GND) midpoint -> U5 GPIO 1", "#0D9488"),
        ("3V3", "U5 3V3 + C_3V3 (22uF+100nF) -> MPU6050, MAX30102, GPS, R1/R2, M1+", "#2563EB"),
        ("I2C_SDA", "U5 GPIO 8 -> R1 (4.7k to 3V3) -> MPU6050 SDA (0x68) & MAX30102 (0x57)", "#16A34A"),
        ("I2C_SCL", "U5 GPIO 9 -> R2 (4.7k to 3V3) -> MPU6050 SCL & MAX30102 SCL", "#16A34A"),
        ("GPS_UART", "ATGM336H TXD -> U5 GPIO 17 | ATGM336H RXD -> U5 GPIO 18 (9600)", "#9333EA"),
        ("GPS_RF", "ATGM336H RF_IN -> J4 U.FL (keep away from ESP32 antenna & I2C)", "#9333EA"),
        ("TFT_SPI", "J3 (8-Pin Round TFT): GND, 3V3+100nF/4.7uF, SCK(12), MOSI(11), RST(14), DC(13), CS(10), BLK(6)", "#0284C7"),
        ("BTN_SOS", "U5 GPIO 4 -> R9 (10k to 3V3) & SW2 Pin 1 | SW2 Pin 2 -> GND", "#0D9488"),
        ("HAPTIC", "U5 GPIO 5 -> R5 (1k) -> Q1 Base | Q1 Coll -> M1- & D2 Anode | D2 Cath -> 3V3", "#0D9488"),
        ("GND", "Solid B.Cu copper pour + 6-10 stitching vias + 4x M2 corner holes", "#334155"),
    ]
    ny = ry + 148
    for nname, ndesc, ncol in nets:
        el.append(rect(rx + 22, ny, 706, 40, fill="#F8FAFC", stroke="#E2E8F0", sw=1, rx=5))
        el.append(rect(rx + 28, ny + 7, 102, 26, fill=ncol, stroke=ncol, sw=1, rx=4))
        el.append(text(rx + 79, ny + 24, nname, size=10.5, weight="bold", fill="#FFFFFF", anchor="middle"))
        el.append(text(rx + 142, ny + 24, ndesc, size=10.8, fill="#1E293B"))
        ny += 45

    # Pre-Gerber Checks Box
    el.append(rect(rx + 22, ny + 12, 706, 98, fill="#FEF3C7", stroke="#D97706", sw=1.5, rx=6))
    el.append(text(rx + 36, ny + 34, "Pre-Gerber KiCad / EasyEDA Verification Checklist:", size=12, weight="bold", fill="#92400E"))
    el.append(text(rx + 36, ny + 54, "1. DRC = 0 unrouted airwires & 0 clearance errors.  2. SW1 actuator faces outward at left board edge.", size=10.5, fill="#78350F"))
    el.append(text(rx + 36, ny + 72, "3. MAX30102 on B.Cu is flush (no taller pins/headers below it).  4. All silkscreen text moved off pads.", size=10.5, fill="#78350F"))
    el.append(text(rx + 36, ny + 90, "5. R_CC1 & R_CC2 (5.1k) present on USB-C J1.  6. 100nF C_DEC placed <2mm from every IC VCC pin.", size=10.5, fill="#78350F"))

    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n' + "\n".join(el) + "\n</svg>"
    OUT_SVG.write_text(svg, encoding="utf-8")
    print(f"Saved PCB floorplan SVG: {OUT_SVG} ({OUT_SVG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
