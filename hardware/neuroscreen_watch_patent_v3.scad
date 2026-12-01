// ============================================================================
// NeuroScreen "NeuroShield" v3 — Unique Patent-Ready Smartwatch Design
// ============================================================================
// Distinctive Industrial Design Features:
//   1. Chamfered Octagonal-Shield Watch Body (non-generic silhouette)
//   2. Asymmetric Right-Side Ergonomic Thumb-Guard & Recessed SOS/Screening Crown
//   3. Contoured Dual-Zone Anti-Ambient-Light Optical PPG Ring on Underside
//   4. Recessed Angled 22mm Quick-Release Strap Lugs
//
// Fits all internal components (42 x 44 x 16.2 mm usable cavity):
//   ESP32-S3/C3 Mini + MPU6050 + MAX30102 + ATGM336H GPS + LiPo 400mAh + TP4056 + Display
//
// Set PART_TO_RENDER: "assembly" | "bottom" | "top"
// ============================================================================

PART_TO_RENDER = "assembly";

case_w = 46.0;
case_l = 48.0;
case_h_bottom = 14.5;
case_h_top = 5.2;
wall = 2.0;
floor_t = 1.6;

strap_w = 22.4;
lug_len = 8.0;
lug_w = 3.6;
pin_d = 1.8;

display_round = true;
display_d = 32.5;
display_w = 26.5;
display_h = 26.5;

ppg_w = 13.5;
ppg_l = 13.5;

usbc_w = 9.8;
usbc_h = 4.2;
switch_w = 7.2;
switch_h = 3.4;
btn_d = 3.8;

screw_inset = 4.5;
screw_hole_d = 1.8;
screw_clear_d = 2.3;

$fn = 64;

// Distinctive chamfered octagonal-shield 2D footprint
module shield_profile(w, l, bevel) {
    hw = w / 2;
    hl = l / 2;
    polygon(points=[
        [-hw + bevel, -hl],
        [ hw - bevel, -hl],
        [ hw, -hl + bevel],
        [ hw,  hl - bevel],
        [ hw - bevel * 1.35,  hl],
        [-hw + bevel * 1.35,  hl],
        [-hw,  hl - bevel],
        [-hw, -hl + bevel]
    ]);
}

module shield_extrude(w, l, h, bevel) {
    linear_extrude(height = h)
        offset(r = 2.2)
            offset(delta = -2.2)
                shield_profile(w, l, bevel);
}

module sculpted_bottom(w, l, h, bevel) {
    hull() {
        shield_extrude(w - 3.6, l - 3.6, 0.4, bevel);
        translate([0, 0, 2.8])
            shield_extrude(w, l, 0.4, bevel);
        translate([0, 0, h - 0.2])
            shield_extrude(w, l, 0.2, bevel);
    }
}

module sculpted_top(w, l, h, bevel) {
    hull() {
        shield_extrude(w, l, 0.4, bevel);
        translate([0, 0, h - 2.2])
            shield_extrude(w, l, 0.4, bevel);
        translate([0, 0, h - 0.2])
            shield_extrude(w - 4.0, l - 4.0, 0.2, bevel);
    }
}

module lug_pair(y_sign) {
    y_base = y_sign * (case_l / 2 - 1.5);
    y_tip = y_sign * (case_l / 2 + lug_len / 2);
    for (x_sign = [-1, 1]) {
        x_pos = x_sign * (strap_w / 2 + lug_w / 2);
        difference() {
            translate([x_pos, y_tip, case_h_bottom / 2 - 1.2])
                rotate([y_sign * -8, 0, 0])
                    cube([lug_w, lug_len + 2.5, case_h_bottom - 3.2], center = true);
            translate([x_pos, y_base + y_sign * (lug_len - 2.0), 4.6])
                rotate([0, 90, 0])
                    cylinder(h = lug_w + 1.5, d = pin_d, center = true);
        }
    }
}

module bottom_shell() {
    difference() {
        union() {
            sculpted_bottom(case_w, case_l, case_h_bottom, 9.0);
            lug_pair(1);
            lug_pair(-1);

            // Asymmetric ergonomic thumb-guard pod on +X side
            hull() {
                translate([case_w / 2 - 0.5, 6.0, 7.2])
                    cube([2.0, 14.0, 7.5], center = true);
                translate([case_w / 2 + 2.2, 6.0, 7.2])
                    cube([1.6, 9.5, 6.0], center = true);
            }

            // Anti-ambient-light optical PPG isolation dome ring on underside
            translate([0, 0, -0.9])
                cylinder(h = 1.0, d1 = 19.0, d2 = 22.0);
        }

        // Main internal cavity
        translate([0, 0, floor_t])
            shield_extrude(case_w - 2 * wall, case_l - 2 * wall, case_h_bottom + 1.0, 7.2);

        // Bottom MAX30102 optical window
        translate([0, 0, -1.2])
            cube([ppg_w, ppg_l, floor_t + 2.4], center = true);

        // USB-C port (+X lower side)
        translate([case_w / 2 - wall / 2, -8.5, 6.4])
            cube([wall + 3.5, usbc_w, usbc_h], center = true);

        // Power slide switch (-X side)
        translate([-case_w / 2 + wall / 2, -6.5, 6.4])
            cube([wall + 3.5, switch_w, switch_h], center = true);

        // Recessed SOS / Guided button inside thumb-guard (+X)
        translate([case_w / 2 + 1.0, 6.0, 7.2])
            rotate([0, 90, 0])
                cylinder(h = wall + 7.0, d = btn_d, center = true);
    }

    // M2 corner bosses
    for (sx = [-1, 1], sy = [-1, 1]) {
        bx = sx * (case_w / 2 - screw_inset - (sy > 0 ? 1.5 : 0));
        by = sy * (case_l / 2 - screw_inset - 1.5);
        difference() {
            translate([bx, by, floor_t])
                cylinder(h = case_h_bottom - floor_t - 0.3, d = 4.6);
            translate([bx, by, floor_t + 2.0])
                cylinder(h = case_h_bottom, d = screw_hole_d);
        }
    }

    // Internal LiPo retaining rails
    for (sx = [-1, 1]) {
        translate([sx * 14.5, 0, floor_t + 2.5])
            cube([1.4, 24.0, 5.0], center = true);
    }
}

module top_lid() {
    difference() {
        union() {
            sculpted_top(case_w, case_l, case_h_top, 9.0);
            translate([0, 0, -1.4])
                difference() {
                    shield_extrude(case_w - 2 * wall - 0.6, case_l - 2 * wall - 0.6, 1.4, 7.2);
                    translate([0, 0, -0.5])
                        shield_extrude(case_w - 2 * wall - 3.2, case_l - 2 * wall - 3.2, 2.4, 6.0);
                }
        }

        if (display_round) {
            translate([0, 0, -2.0])
                cylinder(h = case_h_top + 4.0, d = display_d);
            translate([0, 0, case_h_top - 1.2])
                cylinder(h = 1.5, d1 = display_d, d2 = display_d + 2.6);
        } else {
            translate([0, 0, case_h_top / 2])
                cube([display_w, display_h, case_h_top + 4.0], center = true);
        }

        for (sx = [-1, 1], sy = [-1, 1]) {
            bx = sx * (case_w / 2 - screw_inset - (sy > 0 ? 1.5 : 0));
            by = sy * (case_l / 2 - screw_inset - 1.5);
            translate([bx, by, -2.0])
                cylinder(h = case_h_top + 4.0, d = screw_clear_d);
            translate([bx, by, case_h_top - 1.4])
                cylinder(h = 1.7, d = 4.2);
        }
    }
}

if (PART_TO_RENDER == "bottom") {
    bottom_shell();
} else if (PART_TO_RENDER == "top") {
    rotate([180, 0, 0]) top_lid();
} else {
    bottom_shell();
    translate([0, 0, case_h_bottom + 2.5])
        color("SlateGray", 0.92) top_lid();
}
