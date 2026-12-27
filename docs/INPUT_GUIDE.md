# Input image guide

![Weak and better inputs with their results](input_guide.png)

## Use
- **Multi-view (best):** A clean 4×2 turnaround sheet (`FRONT | LEFT | RIGHT | BACK` on the top row) or a 2-view `FRONT | BACK` strip. `crop_sheet_views` splits and passes all views straight into **Hunyuan3D-2mv-Turbo**.
- **Single image:** A 3/4 view showing front, side and depth (head, legs, tail).
- Whole body visible, plain light background, generous margin, 1024 px or more of real detail.

## Avoid
- Text overlapping the subject, several unrelated subjects, cropped parts, strong shadows.
- Flat front-only views when supplying a single image for deep creatures or props.

## Run
1. Put the image in `input/`.
2. Run **Actions → Local CPU 3D (Hunyuan3D-2mv-Turbo)** with `remove_bg` on (and `crop_sheet_views` on for turnaround sheets, off for single images).
3. Generated geometry meshes save to `download/NAME_hunyuan.glb`.
