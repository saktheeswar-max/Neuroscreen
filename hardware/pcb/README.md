# NeuroScreen Smartwatch Carrier PCB (2-Layer, 38 × 40 mm)

Custom 2-layer carrier PCB designed to drop directly onto the M2 corner standoffs inside [neuroscreen_watch_case.scad](../neuroscreen_watch_case.scad) (v2).

> **Fabrication Target:** 2-layer FR-4, 1.0 mm or 1.6 mm thickness, ENIG/HASL lead-free, 1 oz copper (compatible with **JLCPCB**, **LionCircuits**, **PCBWay**, or **Robu PCB**).

---

## 1. Mechanical Board Outline & Mounting Holes
- **Board Size:** `38.0 × 40.0 mm` (corner radius `4.0 mm`)
- **M2 Mounting Holes (4 corners):** Drill `2.2 mm`, Pad `4.2 mm` at:
  - `(-16.8, -17.8)`, `(+16.8, -17.8)`, `(-16.8, +17.8)`, `(+16.8, +17.8)` mm from board center *(aligns with `case_w/2 - screw_inset` in `neuroscreen_watch_case.scad`)*.
- **Center Cutout / Keepout:** Keep bottom copper clear under the center `14 × 14 mm` zone if routing flex wires down to the bottom MAX30102 optical window.

---

## 2. Complete Schematic Netlist (Pin-to-Pin)

| Net Name | Source Pin | Destination Pins | Notes / Passives |
| :--- | :--- | :--- | :--- |
| `VBUS_5V` | TP4056 `IN+` (USB-C) | — | USB-C charging input |
| `VBAT` | LiPo `+` / TP4056 `BAT+` | Slide Switch COM; Voltage Divider `R3` (100 kΩ) | — |
| `VBAT_SW` | Slide Switch NO | ESP32 `5V`/`VIN` (via Schottky diode `D1` BAT54) | Power ON/OFF |
| `3V3` | ESP32 `3V3` | MPU6050 `VCC`, MAX30102 `VIN`, Display `VCC`, GPS `VCC`, `R1`/`R2` pull-ups | Add `10 µF` + `0.1 µF` decoupling |
| `GND` | Common Ground Plane | All module `GND`, Button, Emitter of `Q1`, `R4` (100 kΩ) | Solid bottom ground pour |
| `I2C_SDA` | ESP32 `GPIO 8` | MPU6050 `SDA`, MAX30102 `SDA`, *(OLED `SDA`)* | `4.7 kΩ` (`R1`) to `3V3` |
| `I2C_SCL` | ESP32 `GPIO 9` | MPU6050 `SCL`, MAX30102 `SCL`, *(OLED `SCL`)* | `4.7 kΩ` (`R2`) to `3V3` |
| `GPS_RX` | ESP32 `GPIO 17` | GPS Module `TX` | 9600 baud UART |
| `GPS_TX` | ESP32 `GPIO 18` | GPS Module `RX` | 9600 baud UART |
| `BTN_SOS` | ESP32 `GPIO 4` | Tactile Side Button pin 1 (pin 2 → `GND`) | Internal pull-up enabled |
| `HAPTIC_DRV` | ESP32 `GPIO 5` | `1 kΩ` (`R5`) → Base of `S8050`/`2N2222` (`Q1`) | Emitter → `GND`; Collector → Motor `-` + `1N4148` (`D2`) cathode; Motor `+` & `D2` anode? *(Flyback `D2` across motor: cathode to `3V3`, anode to Collector)* |
| `VBAT_ADC` | ESP32 `GPIO 1` (ADC) | Midpoint of `R3` (100 kΩ to `VBAT`) & `R4` (100 kΩ to `GND`) | Reads `0.5 × VBAT` safely (`<= 2.1 V`) |
| `SPI_SCK` *(if TFT)* | ESP32 `GPIO 12` | GC9A01/ST7789 `SCL` | Optional color watch TFT |
| `SPI_MOSI` *(if TFT)* | ESP32 `GPIO 11` | GC9A01/ST7789 `SDA` | Optional color watch TFT |
| `TFT_CS` / `DC` / `RST` | ESP32 `GPIO 10 / 13 / 14` | GC9A01/ST7789 `CS / DC / RST` | Optional color watch TFT |

---

## 3. PCB Design & Routing Rules (EasyEDA / KiCad)
1. **Trace Widths:**
   - Power nets (`VBAT`, `VBAT_SW`, `3V3`, `VBUS_5V`): **`0.50 mm` (20 mil)**
   - Signal nets (`I2C_SDA`, `I2C_SCL`, `GPS_RX/TX`, `SPI_*`): **`0.25 mm` (10 mil)**
2. **Ground Plane:** Flood **Bottom Layer (B.Cu)** with `GND` polygon pour, stitched with 4–6 GND vias.
3. **IMU Placement:** Solder **MPU6050** flat & rigid near the center of the PCB (never on flying wires) to prevent mechanical resonance.
4. **Haptic Flyback Protection:** Always include `D2 (1N4148)` across the coin vibration motor terminals (cathode to `3V3`, anode to transistor collector) to protect the ESP32 from inductive voltage spikes.

---

## 4. How to Order in 10 Minutes (EasyEDA → JLCPCB)
1. Open **[easyeda.com](https://easyeda.com)** (free browser-based PCB editor).
2. Create a new schematic using the exact netlist table above.
3. Set board outline to `38 × 40 mm` (rounded `4 mm` corners) and place the 4× `M2` holes at `(±16.8, ±17.8) mm`.
4. Run **Auto-Router** (or route `0.5 mm` power + `0.25 mm` signals) + **Copper Area (`GND`)**.
5. Run **DRC** (Design Rule Check) → **Generate Gerber** → upload ZIP directly to **JLCPCB / LionCircuits / Robu PCB** (~₹400–₹800 for 5 boards!).
