# MecAgent prompt — "Sound Pointer" wristband (SolidWorks)

Build a 3D-printable smart wristband (rigid plastic, worn like a bracelet) as a SolidWorks **assembly** made of these parts:
1. `Case` (FDM, PETG or PLA)
2. `Lid` (FDM, PLA — must be PLA or PETG, not TPU, so the touch sensor works through it)
3. `Arm_Right` (FDM, PETG)
4. `Arm_Left` (FDM, PETG) + clasp parts of your design
5. Reference parts (simple boxes/cylinders, for fit and interference checks only): `REF_Nano_ESP32`, `REF_OLED`, `REF_Vibration`, `REF_Touch`, `REF_Pin` ×2

Units: **millimetres**. Model every part in the **same global coordinate system** so they mate in place (you may also add coincident mates).

## Global coordinate system
- Origin = inner floor corner of the electronics cavity.
- **X** = across the wrist, the direction the bracelet arms go (cavity width 48 mm).
- **Y** = along the forearm (cavity length 52 mm). The USB-C port faces **+Y**.
- **Z** = up, away from the skin. **Z = 0 is the top face of the case floor** (inside); the skin side of the case is at Z = −2.0.
- Lid top surface is at Z = +18.0. Total height of case + lid = 20.0 mm.

## Electronics that must fit (reference parts)
Model them as simple solids at these **target positions** (you may move them by a few mm if your fixing design needs it, but keep the OLED under the window, the touch sensor under the touch area, and the USB-C at the opening):

| Ref part | Size (X × Y × Z) | Position (min corner) | Notes |
|---|---|---|---|
| REF_Nano_ESP32 PCB | 18.0 × 45.0 × 1.6 | (0.6, 6.5, 9.0) | Arduino Nano ESP32, no header pins (wires soldered directly) |
| REF_Nano USB-C | 9.0 × 7.5 × 3.3 | (5.1, 46.0, 10.6) | sticks out 1.0 mm past the PCB end at +Y |
| REF_Nano components | 16.0 × 40.0 × 1.2 | (1.6, 8.0, 10.6) | component height on top of the PCB |
| REF_OLED PCB | 27.6 × 27.0 × 1.2 | (18.8, 1.6, 14.6) | Joy-IT SBC-OLED01 0.96" I²C, glass facing up (+Z) |
| REF_OLED glass | 19.3 × 26.7 × 1.4 | (22.2, 1.8, 15.8) | long side along Y |
| REF_Vibration PCB | 20.0 × 20.0 × 1.6 | (21.8, 2.3, 0.0) | Seeed Grove Vibration Motor 108020121, on the floor |
| REF_Vibration coin motor | Ø10.0 × 3.0 cylinder | centre (31.8, 12.3), Z 1.6→4.6 | on top of its PCB |
| REF_Touch PCB | 20.0 × 20.0 × 1.6 | (24.3, 29.6, 15.6) | Seeed Grove Touch Sensor 101020746 (TTP223). Sensing pad side faces +Z (against the lid) |
| REF_Pin ×2 | Ø1.75 × 28.6 cylinder along Y | axes at (X 53.4, Z 0.6) and (X −5.4, Z 0.6), Y 11.7 → 40.3 | 1.75 mm filament used as the hinge pins for the bracelet arms |

Grove modules: cut the Grove cable and solder wires directly; the Grove sockets are **not** used inside the case (no space).

---

## Part 1 — Case

### 1.1 Main shell
1. Sketch on the XY plane at Z = −2.0: rectangle from (−2.4, −2.4) to (50.4, 54.4) → outer size **52.8 × 56.8 mm**, all 4 corners **R5.0**.
2. Extrude up **18.0 mm** (Z −2.0 → 16.0).
3. Pocket the cavity: sketch at Z = 16.0, rectangle (0, 0) to (48.0, 52.0), corners **R2.6**, **except** the corner at (0, 52) which is **square** (needed for the Nano board corner). Cut down **16.0 mm** to Z = 0.
   → Walls 2.4 mm, floor 2.0 mm.

### 1.2 Lid rabbet (step at the top of the inner wall)
- Sketch at Z = 16.0: rectangle (−1.0, −1.0) to (49.0, 53.0), corners R3.6.
- Cut down **1.5 mm** (Z 16.0 → 14.5). This leaves a 1.4 mm thick outer rim for the lid lip to sit inside.

### 1.3 Component mounting (designed by you)
Do **not** use any fixing features from me. Design the mounting of the four electronic parts yourself, following the section **"Component fixing — your design task"** below.

### 1.4 USB-C opening (+Y wall)
- Cut through the +Y wall (Y 51.5 → 55.5): X **3.05 → 15.55** (12.5 mm wide), Z **8.45 → 16.0** (open to the top; the lid closes it).
- Fillet the vertical edges of the opening R0.8 on the outside.

### 1.5 Pry notch (to open the lid)
- On the −Y outer wall top edge, centred at X = 24.0: cut 8.0 mm wide (X 20.0 → 28.0), 1.2 mm deep (Z 14.8 → 16.0), through the wall in Y (−2.4 → 0).

### 1.6 Watch lugs (4 ears, bracelet arms hinge on the ±X sides)
Each ear is a plate 3.4 mm thick (in Y), extruded outward from the side wall, with a rounded end:
- **+X ears**: sketch on a plane parallel to XZ. Profile = rectangle from X 50.4 → 53.4, Z −2.0 → 3.2, plus a full **R2.6** round end centred at (X 53.4, Z 0.6). Extrude in Y:
  - Ear A: Y 11.6 → 15.0
  - Ear B: Y 37.0 → 40.4
  - → **22.0 mm gap** between the ears for the 22 mm wide arm hinge tubes.
- **−X ears**: mirror about the plane X = 24.0 (centres at X −5.4).
- **Pin holes**: Ø**1.70** mm (press fit for 1.75 mm filament) through both ears of each side, along Y, axes at (X 53.4, Z 0.6) and (X −5.4, Z 0.6).
- Chamfer 0.3 at the outer hole edges.

### 1.7 Finishing
- Fillet **R1.5** on the outer bottom edges of the shell (skin side), **not** on the ears.
- Small chamfer 0.3 on the cavity top edge.

---

## Part 2 — Lid

### 2.1 Plate and lip
1. Sketch at Z = 16.0: same outline as the case, (−2.4, −2.4) to (50.4, 54.4), R5.0. Extrude up **2.0 mm** (Z 16.0 → 18.0).
2. Lip (goes down into the case rabbet): sketch at Z = 16.0: rectangle (−0.85, −0.85) to (48.85, 52.85), R3.45 (= rabbet minus **0.15 mm** clearance per side). Extrude **down 1.35 mm** (Z 16.0 → 14.65).
3. Hollow the lip: cut the inside of the lip, rectangle (0.4, 0.4) to (47.6, 51.6), R2.2, from Z 14.65 to 16.0 → lip wall 1.25 mm.
4. **Lip notch for the USB-C** opening: remove the lip where it crosses X 3.05 → 15.55 on the +Y side.

### 2.2 OLED window
- **Viewing window** through the lid: X 25.35 → 38.35, Y 3.15 → 27.15 (13.0 × 24.0), through all, with a **0.7 mm × 45°** chamfer on the top edge. The OLED's active area must be centred under it.
- How the OLED glass and PCB are located and held: your design (see the design task below).

### 2.3 Touch area
- The touch sensor sits under the area X 24.0 → 44.6, Y 29.3 → 49.9.
- **Plastic between the sensor pad and the finger: 0.8 mm (never more than 1.0 mm)**, otherwise the capacitive sensor will not detect the finger.
- How the sensor is held: your design (see below).

### 2.4 Top-side markings (engraved 0.4 mm deep)
- **Tap ring** over the touch sensor: annulus centred at (34.3, 39.6), outer R7.0, inner R6.2. Plus a dot R1.0 at the centre.
- **Text "EARS"**: font Arial Bold, height 4.0 mm, centred at (34.3, 51.5), engraved 0.4 mm.

### 2.5 Finishing
- Fillet **R1.2** on the top outer edge of the lid.

---

## Component fixing — your design task
Design how each electronic part is located and held. Choose the methods yourself (e.g. clips, snap fits, slots, posts, ribs, pockets, screws, a separate frame/carrier part — whatever is best), then explain your choice for each part in a short table.

Requirements for every part:
- Fully constrained: it must not move or rattle in any direction when the wrist moves or the motor vibrates.
- Printable on an FDM printer **without supports**, with 0.2 mm clearance where parts slide in; no feature thinner than 0.8 mm; snap features must be able to flex in PLA/PETG without breaking (check the strain).
- Assembly in under 5 minutes and **removable** for repair (glue only as a last resort; if you use it, say where).
- No fixing feature may block the wires: leave a route for 4–5 thin wires from each module to the Nano (solder pads on the module edges), and a channel/gap for them.
- Must survive the lid being closed: nothing may be crushed; the lid must close flush.

Part-specific requirements:
| Part | Requirement |
|---|---|
| **Vibration motor** (Grove 108020121, 20 × 20 board, Ø10 × 3 coin motor) | Must be rigidly coupled to the **case floor** (skin side) so the vibration reaches the wrist — no foam, no soft mount. Floor under it may be thinned to ~1.2 mm. |
| **Touch sensor** (Grove 101020746, TTP223, 20 × 20 board) | Pad side pressed **flat and gap-free** against the inside of the lid at the touch area (any air gap weakens detection). Keep plastic over the pad 0.8 mm. |
| **OLED** (Joy-IT SBC-OLED01, 0.96″, PCB ≈ 27.6 × 27.0, glass ≈ 19.3 × 26.7 × 1.4) | Glass flush and centred under the window, held without pressing on the glass edge (the glass cracks easily); only the PCB may be clamped. |
| **Arduino Nano ESP32** (45 × 18 PCB, USB-C at +Y end) | USB-C connector aligned with the case opening so a cable plugs in fully; the board must not move when the cable is plugged/unplugged (resist ~20 N push). Components on its top side must not be touched. |

---

## Part 3 — Bracelet (rigid plastic, wraps around the wrist)
The band is printed in **rigid plastic (PETG preferred, PLA possible)**, so it cannot be a flat strap that bends. Model it **pre-curved around the wrist**, as a closed loop when worn, with a way to open it.

### 3.1 Concept
- Two curved **arms**: `Arm_Right` hinges on the +X lug pin, `Arm_Left` hinges on the −X lug pin.
- Together with the case, the arms form a **closed oval ring** around the wrist.
- To put it on, the arms swing open about the pins (≥ 35° each); they close under the wrist with a **clasp** at the bottom centre.

### 3.2 Wrist shape (the inner surface of the ring)
- Wrist cross-section = **ellipse** in the XZ plane, centre at (X 24.0, Z −25.0), half-width **a = 31.0 mm** (X), half-height **b = 23.0 mm** (Z) → inner circumference ≈ **170 mm** (size M, includes ~3 mm comfort clearance).
- The top of the ellipse (Z = −2.0) touches the case bottom; the case bottom is the top of the ring.
- Make the size **parametric** with a global variable `wrist_circumference`: S = 155 mm (a 28.3, b 21.0), **M = 170 mm (a 31.0, b 23.0, default)**, L = 185 mm (a 33.7, b 25.0). Scale a and b together and keep the ellipse top tangent to the case bottom.

### 3.3 Arms
- Cross-section: **22.0 mm wide (Y 15.0 → 37.0) × 3.0 mm thick**, all edges filleted **R1.0** (comfort).
- **Hinge end**: a tube on the lug pin axis — OD **4.5**, ID **1.95** (rotates freely on the 1.75 mm pin), length **21.4 mm** (Y 15.3 → 36.7, 0.3 mm clearance to each lug ear).
- **Path**: from the hinge tube, the arm goes outward/down and then **follows the ellipse** (inner face of the arm on the ellipse) down to the bottom of the wrist. The arm must clear the case wall and lug ears by ≥ 0.5 mm in every position from closed to 35° open.
- The two arms meet at the bottom centre (X 24.0, Z ≈ −48.0) where the clasp is.
- Optional: 3–4 oval **ventilation slots** (12 × 4 mm) along each arm, at least 4 mm from every edge.

### 3.4 Clasp (your design)
Design the closure at the bottom centre yourself. Requirements:
- Printable in PETG/PLA **without supports**, no metal parts (the only metal-free pins allowed are 1.75 mm filament).
- **Adjustable** in at least 3 positions, **±6 mm** circumference, so one print fits slightly different wrists.
- Holds a **30 N** pull without opening; opens with one hand.
- Nothing sharp or protruding on the inside (skin side); clasp parts stay flush within 1 mm of the arm surface.
- Any flexing feature (snap, latch) must stay within the allowed strain of PETG (≈ 2–3 %) — show the calculation.

### 3.5 Checks for the bracelet
- Section view at Y = 26.0 showing the closed ring, the ellipse and the case.
- Motion study (or two configurations): closed, and both arms opened 35° — the open gap at the bottom must be **≥ 50 mm** so a hand can slide in.
- No interference between arms, case and clasp in either position.

## Checks to run (please report the results)
1. **Interference detection** on the whole assembly (including REF parts): zero interferences, except intended press/clamp contacts of your fixing design (≤ 0.25 mm).
2. Measure: overall case size (expected 64.0 × 56.8 × 18.0 mm incl. lugs), case + lid height 20.0 mm.
3. Mass of each part in PETG.
4. Lid wall thickness over the touch sensor = **0.8 mm**.
5. Inner circumference of the closed ring for sizes S / M / L (target 155 / 170 / 185 mm), and the adjustment range of the clasp.

## Printing notes (put in the part descriptions)
- Case: print floor down, no supports (the USB-C slot is open to the top). 0.2 mm layers, 4 walls.
- Lid: print **top face down** for a smooth surface over the OLED and touch area; no supports.
- Arms: PETG, print lying on their side (the 22 mm width vertical) so the curve is in the XY print plane and layers run along the arm (strong); 100 % infill in the hinge tubes.
- Pins: two pieces of 1.75 mm filament, 28.6 mm long, pressed into the Ø1.70 lug holes.

## Measure before final export (real parts may differ)
- Nano ESP32 PCB thickness and component height.
- OLED PCB and glass size.
- Grove board size (assumed 20 × 20 mm) and which side of the touch board has the pad.
