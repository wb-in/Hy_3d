# Default Multi-View Turnaround Template (4×2 Format)

**© 2026 Tamal Mitra (`tamalmitra1@gmail.com`) — All Rights Reserved.**

This is the **official default asset reference format** for `wb-in/Hy_3d`. Every user and AI agent creating new characters, creatures, props, buildings, or weapons for `input/` should follow this exact layout so **`run_hunyuan3d_cpu.py`** automatically extracts crisp, distortion-free 4-angle views for **Hunyuan3D-2mv-Turbo**.

![Default 4x2 Multi-View Dragon Template](templates/default_multiview_4x2_template.png)

---

## Exact 4×2 Grid Layout (16:9 Canvas)

| Column | Top Row *(Fed into Hunyuan3D-2mv-Turbo)* | Bottom Row *(Extra Human / Sculpt Reference)* |
|---|---|---|
| **1 (0–25%)** | **FRONT VIEW** — 0° straight-on face | **TOP VIEW (DORSAL)** — straight down |
| **2 (25–50%)** | **LEFT PROFILE** — 90° view, subject faces **LEFT** | **BOTTOM VIEW (VENTRAL)** — straight up |
| **3 (50–75%)** | **RIGHT PROFILE** — 270° view, subject faces **RIGHT** | **3/4 PERSPECTIVE** — hero angled reference |
| **4 (75–100%)** | **BACK VIEW** — 180° straight rear view | **DETAIL CALLOUTS** — close-ups of key parts |

---

## Rules for Maximum 3D Quality

1. **Same object, identical height across the top row:** Top, middle, and bottom of all 4 top-row views must line up horizontally.
2. **Zero perspective on the top row:** Flat orthographic projection, 0° camera tilt.
3. **Clear gap below bottom tips/feet and above captions:** Leave generous empty space between claws/weapon tips and small uppercase labels (`FRONT VIEW`, etc.) so the smart gap-stripper removes labels cleanly without clipping geometry.
4. **Clean cool-grey studio background (`#EDF0F4`):** Flat even lighting, no harsh ground shadows, no glow effects, no sparkles, no watermarks.
5. **Clear silhouette gaps:** Spread wings, separate limbs/arms (A-pose), keep straps, blades, and horns clearly readable.
6. **File naming:** Save as `input/<number>_<name>_4x2.png` (for example `input/255_wpn_war_mace_4x2.png`). Uploading to `input/` starts the **4 VM × 6 slot** workflow automatically.

---

## Copy-Paste Prompt Template

> Professional MMORPG 3D game asset 4x2 orthographic turnaround reference sheet in the exact layout of a 2-row by 4-column studio model sheet on a clean light cool-grey studio background (#EDF0F4) with subtle faint thin dashed horizontal alignment guide lines across the top row and very faint clean panel divider crosshairs. Subject: **[DESCRIBE OBJECT, MATERIALS, ASYMMETRY & DETAILS HERE]**. TOP ROW (4 identical-height orthographic views, upright straight vertically, crisp breathing room below every bottom tip and above every label): Column 1 labeled 'FRONT VIEW', Column 2 labeled 'LEFT PROFILE' (subject faces LEFT), Column 3 labeled 'RIGHT PROFILE' (subject faces RIGHT), Column 4 labeled 'BACK VIEW' (exact mirrored rear view). BOTTOM ROW: Column 1 labeled 'TOP VIEW', Column 2 labeled 'BOTTOM VIEW', Column 3 labeled '3/4 PERSPECTIVE', Column 4 labeled 'DETAIL CALLOUTS' (close-ups of key materials and joints). Richly detailed stylized hand-painted fantasy game art: clean painterly brushwork, distinct materials, zero glow effects, zero sparkles, zero watermarks, zero perspective distortion on top row, generous gap between bottom tips and small neat uppercase dark-grey caption text.
