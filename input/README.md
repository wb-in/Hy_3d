# Input Images

Upload `.png`, `.jpg`, `.jpeg`, or `.webp` files here on `main`, then run **`Local CPU 3D (Hunyuan3D-2mv-Turbo)`**.

- **Single image** (e.g. `goblin_king.png`): clean white background, centered object facing camera.
- **2-view strip** (e.g. `hero_fb.png`): side-by-side `FRONT | BACK` subjects cleanly separated — both views are split and fed into Hunyuan3D-2mv-Turbo.
- **4×2 turnaround sheet (Best Quality!)** (e.g. `dragon_mv_sheet.png`): landscape orthographic grid (`FRONT | LEFT | RIGHT | BACK` on top row, `TOP | BOTTOM` on bottom row). All four top-row orthographic views are fed directly into Hunyuan3D-2mv-Turbo for true multi-view shape generation. See [`../README.md`](../README.md).
