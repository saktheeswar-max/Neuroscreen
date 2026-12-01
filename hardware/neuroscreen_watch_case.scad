// ============================================================================
// NeuroScreen Smart Wearable Band v2 — Ergonomic Smartwatch Case
// ============================================================================
// Units: millimeters (mm)
// Outer size: 46 x 48 x 19.5 mm (ergonomic chamfered smartwatch profile)
// Usable internal cavity: 42 x 44 x 16.2 mm — fits:
//   - ESP32-S3/C3 SuperMini + MPU6050 + MAX30102
//   - 3.7V 400mAh LiPo + TP4056 USB-C charger
//   - Compact UART GPS (ATGM336H / mini u-blox)
//   - 1.28" Round GC9A01 TFT (or 0.96"/1.3" OLED/ST7789)
//
// Set PART_TO_RENDER below before exporting STL (F6 -> File -> Export as STL):
//   "assembly" -> Preview top + bottom together
//   "bottom"   -> Main smartwatch body with lugs, PPG ring, USB-C, switch
//   "top"      -> Chamfered top bezel lid with display window
// ============================================================================

PART_TO_RENDER = "assembly"; // "assembly" | "bottom" | "top"

// Outer case dimensions
case_w = 46.0;
case_l = 48.0;
case_h_bottom = 14.5;
case_h_top = 5.0;
corner_r = 8.5;
wall = 2.0;
floor_t = 1.6;

// Strap lugs (22 mm standard quick-release watch band)
strap_w = 22.4;
lug_len = 7.5;
lug_w = 3.5;
pin_d = 1.8;

// Display cutout on top lid
display_round = true;
display_d = 32.5;       // 1.28" Round GC9A01 active glass
display_w = 26.5;       // Square IPS / OLED width (if display_round = false)
display_h = 26.5;

// Bottom MAX30102 optical PPG window + raised skin-contact ring
ppg_w = 13.5;
ppg_l = 13.5;

// Side cutouts
usbc_w = 9.8;
usbc_h = 4.2;
switch_w = 7.2;
switch_h = 3.4;
btn_d = 3.8;

// M2 corner screw bosses
screw_inset = 4.2;
screw_hole_d = 1.8;
screw_clear_d = 2.3;

$fn = 64;

module rounded_box(w, l, h, r) {
    linear_extrude(height = h)
        offset(r = r)
            offset(delta = -r)
                square([w, l], center = true);
}

module chamfered_top_plate(w, l, h, r, chamfer) {
    hull() {
        rounded_box(w, l, 0.4, r);
        translate([0, 0, h - chamfer])
            rounded_box(w, l, 0.4, r);
        translate([0, 0, h - 0.2])
            rounded_box(w - 2 * chamfer, l - 2 * chamfer, 0.2, max(2.0, r - chamfer));
    }
}

module tapered_bottom_shell(w, l, h, r, taper) {
    hull() {
        rounded_box(w - 2 * taper, l - 2 * taper, 0.4, max(2.5, r - taper));
        translate([0, 0, 2.4])
            rounded_box(w, l, 0.4, r);
        translate([0, 0, h - 0.2])
            rounded_box(w, l, 0.2, r);
    }
}

module lug_pair(y_sign) {
    y_base = y_sign * (case_l / 2 - 1.5);
    y_tip = y_sign * (case_l / 2 + lug_len / 2);
    for (x_sign = [-1, 1]) {
        x_pos = x_sign * (strap_w / 2 + lug_w / 2);
        difference() {
            translate([x_pos, y_tip, case_h_bottom / 2 - 1.2])
                rotate([y_sign * -6, 0, 0])
                    cube([lug_w, lug_len + 2.5, case_h_bottom - 3.0], center = true);
            translate([x_pos, y_base + y_sign * (lug_len - 2.0), 4.6])
                rotate([0, 90, 0])
                    cylinder(h = lug_w + 1.5, d = pin_d, center = true);
        }
    }
}

module bottom_shell() {
    difference() {
        union() {
            tapered_bottom_shell(case_w, case_l, case_h_bottom, corner_r, 1.8);
            lug_pair(1);
            lug_pair(-1);

            // Subtle raised skin-contact bezel around MAX30102 optical window
            translate([0, 0, -0.6])
                rounded_box(ppg_w + 4.0, ppg_l + 4.0, 0.8, 2.0);

            // Side crown guard around SOS/Guided button (+X)
            translate([case_w / 2 + 0.6, 8.0, 7.2])
                cube([2.0, 9.0, 6.5], center = true);
        }

        // Main internal cavity
        translate([0, 0, floor_t])
            rounded_box(case_w - 2 * wall, case_l - 2 * wall, case_h_bottom + 1.0, max(2.5, corner_r - wall));

        // Bottom MAX30102 optical PPG window
        translate([0, 0, -1.0])
            cube([ppg_w, ppg_l, floor_t + 2.0], center = true);

        // USB-C charging & programming port (right side +X)
        translate([case_w / 2 - wall / 2, -6.5, 6.4])
            cube([wall + 3.0, usbc_w, usbc_h], center = true);

        // Slide power switch cutout (left side -X)
        translate([-case_w / 2 + wall / 2, -6.5, 6.4])
            cube([wall + 3.0, switch_w, switch_h], center = true);

        // Tactile screening / SOS button hole (+X inside crown guard)
        translate([case_w / 2, 8.0, 7.2])
            rotate([0, 90, 0])
                cylinder(h = wall + 5.0, d = btn_d, center = true);
    }

    // M2 corner screw bosses + mid-height PCB support ribs
    for (sx = [-1, 1], sy = [-1, 1]) {
        bx = sx * (case_w / 2 - screw_inset);
        by = sy * (case_l / 2 - screw_inset);
        difference() {
            translate([bx, by, floor_t])
                cylinder(h = case_h_bottom - floor_t - 0.3, d = 4.8);
            translate([bx, by, floor_t + 2.0])
                cylinder(h = case_h_bottom, d = screw_hole_d);
        }
    }

    // Internal LiPo retaining rails (keeps 30x25mm battery centered over floor)
    for (sx = [-1, 1]) {
        translate([sx * 14.5, 0, floor_t + 2.5])
            cube([1.4, 24.0, 5.0], center = true);
    }
}

module top_lid() {
    difference() {
        union() {
            chamfered_top_plate(case_w, case_l, case_h_top, corner_r, 1.8);
            // Alignment lip inside bottom shell
            translate([0, 0, -1.4])
                difference() {
                    rounded_box(case_w - 2 * wall - 0.6, case_l - 2 * wall - 0.6, 1.4, max(2.0, corner_r - wall));
                    translate([0, 0, -0.5])
                        rounded_box(case_w - 2 * wall - 3.2, case_l - 2 * wall - 3.2, 2.4, 2.0);
                }
        }

        // Display cutout
        if (display_round) {
            translate([0, 0, -2.0])
                cylinder(h = case_h_top + 4.0, d = display_d);
            // Subtle bezel chamfer around round screen
            translate([0, 0, case_h_top - 1.1])
                cylinder(h = 1.4, d1 = display_d, d2 = display_d + 2.2);
        } else {
            translate([0, 0, case_h_top / 2])
                cube([display_w, display_h, case_h_top + 4.0], center = true);
        }

        // Corner M2 clearance + countersink holes
        for (sx = [-1, 1], sy = [-1, 1]) {
            bx = sx * (case_w / 2 - screw_inset);
            by = sy * (case_l / 2 - screw_inset);
            translate([bx, by, -2.0])
                cylinder(h = case_h_top + 4.0, d = screw_clear_d);
            translate([bx, by, case_h_top - 1.3])
                cylinder(h = 1.6, d = 4.2);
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
        color("SlateGray", 0.9) top_lid();
}
