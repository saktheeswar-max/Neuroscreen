# NeuroShield v3 Watch Design in Autodesk Fusion 360

Because `.f3d` is a proprietary binary archive, [neuroshield_watch_fusion360.py](neuroshield_watch_fusion360.py) uses **Fusion 360's native Python API** (`adsk.core` / `adsk.fusion`) to generate editable solid B-Rep sketches and extrusions directly inside Fusion 360.

## How to Generate in Fusion 360 (3 Steps)
1. Open **Autodesk Fusion 360**.
2. Go to **Utilities → Add-Ins → Scripts and Add-Ins** (or press `Shift + S`).
3. Under **My Scripts**, click **+** → select `C:\Users\Sakth\NeuroScreen\hardware\fusion360` (or create a new Python script and paste [neuroshield_watch_fusion360.py](neuroshield_watch_fusion360.py)), then click **Run**.

Fusion 360 will automatically create two editable components (`Bottom_Shell` and `Top_Lid`) that you can fillet, render, save as `.f3d`, or export as `.step` / `.stl`.
