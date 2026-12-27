# Input Image Guide (Quick vs. Detailed)

![Weak and better inputs with their results](input_guide.png)

Choose the input type that matches whether you want **fast turnaround** or **maximum back/side accuracy**:

| Input Type | Demo / Naming | CPU Time (Estimate / Measured) | Geometry Accuracy | Recommended Settings |
|---|---|---|---|---|
| **Quick — Single 3/4 Image** | ![Dragon 3/4 Demo](dragon_single_demo.png) e.g. `dragon.png` | **~3–5 min** *(lower RAM & 4× fewer vision tokens)* | Good front/silhouette; model **guesses** hidden far wing/back | `crop_sheet_views=false`, `steps=5`, `octree=256` |
| **Balanced — 2-View Strip** | Side-by-side `FRONT | BACK`, e.g. `hero_fb.png` | **~4–6 min** | True front + back shape; sides inferred | `crop_sheet_views=true`, `steps=5`, `octree=256` |
| **Detailed — 4×2 Turnaround Sheet** | ![Turnaround 4x2 Demo](turnaround_demo.png) e.g. `mech_mv_sheet.png` | **~4–11 min** *(measured: 4m–10.5m depending on runner CPU load)* | **Best** — fuses real `FRONT`, `LEFT`, `RIGHT`, `BACK` views | `crop_sheet_views=true`, `steps=5` (fast) or `8–12` (extra detail), `octree=256–320` |

> **Real measured output:** `scout_mech_mv_sheet_hunyuan.glb` (4×2 sheet, `steps=5`, `octree=256`, `bfloat16`) produced **186,640 vertices / 373,284 faces (6.41 MB)** untextured geometry.

---

## Quick Mode (Single Image) — Best Practices
Use a clean **3/4 perspective view** like [`dragon_single_demo.png`](dragon_single_demo.png):
- Shows head, body, legs, tail, and both wings/limbs in a single frame.
- Plain light/white studio background with generous margin (no inner border box if possible).
- Run with `crop_sheet_views=false` and `remove_bg=true`.
- Expect hidden details (back spikes, far wing) to be inferred by the model, and thin membranes/claws to thicken slightly at `octree=256`.

## Detailed Mode (4×2 Turnaround Sheet) — Best Practices
- Top row left-to-right: **`FRONT | LEFT | RIGHT | BACK`** (bottom row can hold `TOP | BOTTOM | 3/4 | Detail` and is ignored by the splitter).
- Use a pure white background (`#FFFFFF`) with wide empty gutters and **no thin grid divider lines**.
- **Leave generous empty white space below the feet/base** in the top row — the splitter automatically trims the bottom **14%** of each top-row panel to remove caption text.
- Name the file with `_mv` or `_sheet` (e.g. `knight_mv_sheet.png`) for reliable auto-detection.

## Avoid
- Text overlapping the subject, multiple unrelated objects, cropped limbs/wings, heavy floor shadows.
- Flat front-only views for deep creatures/props when using a single image.
- `num_inference_steps` above `12` with Turbo (diminishing returns and much slower on CPU).

## Run
1. Upload the image to `input/`.
2. Run **Actions → Local CPU 3D (Hunyuan3D-2mv-Turbo)** with `remove_bg=true` (and `crop_sheet_views=false` for single images, `true` for 2-view strips or 4×2 sheets).
3. Finished untextured geometry saves to `download/<NAME>_hunyuan.glb`.
