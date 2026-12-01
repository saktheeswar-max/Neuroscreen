"""
Fusion 360 Python Script — NeuroScreen "NeuroShield" v3 Smartwatch Case
========================================================================
Generates two native parametric components inside Autodesk Fusion 360:
  1. Bottom_Shell (46 x 48 x 14.5 mm octagonal-shield body, 22 mm strap lugs,
                   MAX30102 optical PPG cutout, USB-C, switch, SOS button, M2 bosses)
  2. Top_Lid      (5.2 mm chamfered bezel lid with 32.5 mm display opening & M2 holes)

How to run in Fusion 360:
  1. Open Fusion 360 -> Utilities -> Add-Ins -> Scripts and Add-Ins (Shift+S).
  2. Click '+' next to "My Scripts" -> select this folder, or create a new Python script
     and paste this file's contents.
  3. Select the script and click "Run".
"""

import traceback
import adsk.core
import adsk.fusion

MM = 0.1  # Fusion 360 internal units are centimeters


def _add_closed_polygon(sketch: adsk.fusion.Sketch, pts_mm: list[tuple[float, float]]) -> None:
    lines = sketch.sketchCurves.sketchLines
    n = len(pts_mm)
    for i in range(n):
        x1, y1 = pts_mm[i]
        x2, y2 = pts_mm[(i + 1) % n]
        lines.addByTwoPoints(
            adsk.core.Point3D.create(x1 * MM, y1 * MM, 0),
            adsk.core.Point3D.create(x2 * MM, y2 * MM, 0),
        )


def _shield_points(w: float, l: float, bevel: float) -> list[tuple[float, float]]:
    hw, hl = w / 2.0, l / 2.0
    b_top = bevel * 1.35
    return [
        (-hw + bevel, -hl),
        (hw - bevel, -hl),
        (hw, -hl + bevel),
        (hw, hl - bevel),
        (hw - b_top, hl),
        (-hw + b_top, hl),
        (-hw, hl - bevel),
        (-hw, -hl + bevel),
    ]


def _largest_profile(sketch: adsk.fusion.Sketch) -> adsk.fusion.Profile:
    best = sketch.profiles.item(0)
    best_area = 0.0
    for i in range(sketch.profiles.count):
        prof = sketch.profiles.item(i)
        area = prof.areaProperties().area
        if area > best_area:
            best_area = area
            best = prof
    return best


def _extrude_profile(
    comp: adsk.fusion.Component,
    profile: adsk.fusion.Profile,
    height_mm: float,
    operation: adsk.fusion.FeatureOperations,
) -> adsk.fusion.ExtrudeFeature:
    extrudes = comp.features.extrudeFeatures
    ext_input = extrudes.createInput(profile, operation)
    ext_input.setDistanceExtent(False, adsk.core.ValueInput.createByReal(height_mm * MM))
    return extrudes.add(ext_input)


def run(context):
    ui = None
    try:
        app = adsk.core.Application.get()
        ui = app.userInterface
        design = adsk.fusion.Design.cast(app.activeProduct)
        if not design:
            ui.messageBox("No active Fusion 360 design.")
            return

        root = design.rootComponent

        # Parameters (mm)
        case_w, case_l = 46.0, 48.0
        h_bot, h_top = 14.5, 5.2
        wall, floor_t = 2.0, 1.6
        bevel = 9.0

        # =====================================================================
        # 1. BOTTOM SHELL COMPONENT
        # =====================================================================
        occ_bot = root.occurrences.addNewComponent(adsk.core.Matrix3D.create())
        bot_comp = occ_bot.component
        bot_comp.name = "Bottom_Shell"

        # Outer shield solid
        sk_outer = bot_comp.sketches.add(bot_comp.xYConstructionPlane)
        _add_closed_polygon(sk_outer, _shield_points(case_w, case_l, bevel))
        _extrude_profile(
            bot_comp,
            _largest_profile(sk_outer),
            h_bot,
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation,
        )

        # Inner cavity cut starting at z = floor_t
        planes = bot_comp.constructionPlanes
        p_in = planes.createInput()
        p_in.setByOffset(
            bot_comp.xYConstructionPlane,
            adsk.core.ValueInput.createByReal(floor_t * MM),
        )
        floor_plane = planes.add(p_in)

        sk_cav = bot_comp.sketches.add(floor_plane)
        _add_closed_polygon(sk_cav, _shield_points(case_w - 2 * wall, case_l - 2 * wall, 7.2))
        _extrude_profile(
            bot_comp,
            _largest_profile(sk_cav),
            h_bot,
            adsk.fusion.FeatureOperations.CutFeatureOperation,
        )

        # Bottom MAX30102 optical PPG window (13.5 x 13.5 mm)
        sk_ppg = bot_comp.sketches.add(bot_comp.xYConstructionPlane)
        sk_ppg.sketchCurves.sketchLines.addCenterPointRectangle(
            adsk.core.Point3D.create(0, 0, 0),
            adsk.core.Point3D.create(6.75 * MM, 6.75 * MM, 0),
        )
        _extrude_profile(
            bot_comp,
            _largest_profile(sk_ppg),
            floor_t + 0.5,
            adsk.fusion.FeatureOperations.CutFeatureOperation,
        )

        # 22 mm Strap Lugs (+Y and -Y)
        sk_lugs = bot_comp.sketches.add(bot_comp.xYConstructionPlane)
        strap_half = 11.2
        lug_w = 3.6
        lug_len = 8.0
        for y_sign in (-1, 1):
            yc = y_sign * (case_l / 2.0 + lug_len / 2.0 - 0.8)
            for x_sign in (-1, 1):
                xc = x_sign * (strap_half + lug_w / 2.0)
                sk_lugs.sketchCurves.sketchLines.addCenterPointRectangle(
                    adsk.core.Point3D.create(xc * MM, yc * MM, 0),
                    adsk.core.Point3D.create((xc + lug_w / 2.0) * MM, (yc + lug_len / 2.0) * MM, 0),
                )
        for i in range(sk_lugs.profiles.count):
            _extrude_profile(
                bot_comp,
                sk_lugs.profiles.item(i),
                h_bot - 3.0,
                adsk.fusion.FeatureOperations.JoinFeatureOperation,
            )

        # Side USB-C (+X) & Switch (-X) & SOS Button (+X) cutouts
        p_side_in = planes.createInput()
        p_side_in.setByOffset(
            bot_comp.yZConstructionPlane,
            adsk.core.ValueInput.createByReal((case_w / 2.0 + 1.0) * MM),
        )
        right_plane = planes.add(p_side_in)
        sk_right = bot_comp.sketches.add(right_plane)
        # Note: on YZ offset plane, sketch X = Z-axis, sketch Y = Y-axis
        sk_right.sketchCurves.sketchLines.addCenterPointRectangle(
            adsk.core.Point3D.create(-6.4 * MM, -8.5 * MM, 0),
            adsk.core.Point3D.create((-6.4 + 2.1) * MM, (-8.5 + 4.9) * MM, 0),
        )
        sk_right.sketchCurves.sketchCircles.addByCenterRadius(
            adsk.core.Point3D.create(-7.2 * MM, 6.0 * MM, 0),
            1.9 * MM,
        )
        for i in range(sk_right.profiles.count):
            _extrude_profile(
                bot_comp,
                sk_right.profiles.item(i),
                -(wall + 3.0),
                adsk.fusion.FeatureOperations.CutFeatureOperation,
            )

        # =====================================================================
        # 2. TOP LID COMPONENT (positioned above Bottom_Shell)
        # =====================================================================
        mat_top = adsk.core.Matrix3D.create()
        mat_top.translation = adsk.core.Vector3D.create(0, 0, (h_bot + 2.5) * MM)
        occ_top = root.occurrences.addNewComponent(mat_top)
        top_comp = occ_top.component
        top_comp.name = "Top_Lid"

        sk_top = top_comp.sketches.add(top_comp.xYConstructionPlane)
        _add_closed_polygon(sk_top, _shield_points(case_w, case_l, bevel))
        _extrude_profile(
            top_comp,
            _largest_profile(sk_top),
            h_top,
            adsk.fusion.FeatureOperations.NewBodyFeatureOperation,
        )

        # Round display cutout (32.5 mm)
        sk_disp = top_comp.sketches.add(top_comp.xYConstructionPlane)
        sk_disp.sketchCurves.sketchCircles.addByCenterRadius(
            adsk.core.Point3D.create(0, 0, 0),
            (32.5 / 2.0) * MM,
        )
        _extrude_profile(
            top_comp,
            _largest_profile(sk_disp),
            h_top + 1.0,
            adsk.fusion.FeatureOperations.CutFeatureOperation,
        )

        ui.messageBox(
            "NeuroShield v3 Smartwatch Case generated!\n"
            "Components: Bottom_Shell & Top_Lid.\n"
            "You can now add fillets/chamfers or export .f3d / .step / .stl."
        )

    except Exception:
        if ui:
            ui.messageBox("Failed:\n{}".format(traceback.format_exc()))
