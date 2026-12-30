# Agent Guidelines — Hy_3d

**Copyright (c) 2026 Tamal Mitra (`tamalmitra1@gmail.com`) — All Rights Reserved.**  
**Proprietary — NOT open source.** Do not re-license, strip attribution, or redistribute.

## Safe Rules for AI Agents Working in This Repo
1. **Hunyuan3D-2mv-Turbo (`local-cpu-hunyuan3d.yml`):** Both TripoSR (legacy) and SF3D have been permanently removed. Use `local-cpu-hunyuan3d.yml` (CPU) or `generate-3d.yml` (ZeroGPU).
2. **Never commit secrets or API tokens** to any file in this repo.
3. **Respect push cooldown:** Wait **20–30 seconds** between consecutive pushes to `main`.
4. **Never delete `download/` or `input/` files manually** unless verified archived in `wb-in/Open_Asset` and older than 24 hours.
5. **DEFAULT source image standard (`input/<name>.png`):** Always use the official **4×2 Multi-View Dragon Template** (`docs/templates/default_multiview_4x2_template.png` & `docs/DEFAULT_MULTIVIEW_TEMPLATE.md`) — 2 rows × 4 columns on clean light cool-grey `#EDF0F4` studio background, top row `FRONT VIEW | LEFT PROFILE | RIGHT PROFILE | BACK VIEW` (exact equal height, 0° tilt, clear gap above labels), bottom row `TOP VIEW | BOTTOM VIEW | 3/4 PERSPECTIVE | DETAIL CALLOUTS`. Uploading new images to `input/` auto-triggers `local-cpu-hunyuan3d.yml` (4 VMs × 6 slots = 24/wave, balanced defaults `steps=8`, `octree=320`, single-sheet `crop_sheet_views=true`, author `Tamal Mitra`).
6. **Recommended Hunyuan3D-2mv-Turbo workflow (`local-cpu-hunyuan3d.yml`):**
   - Defaults: `num_inference_steps="8"`, `octree_resolution="320"`, `num_chunks="8000"`, `guidance_scale="5.0"`, `dtype="bfloat16"`, `enable_flashvdm=true`, `crop_sheet_views=true`.
   - Do not cache duplicate `.ckpt` files alongside `.safetensors` — that exceeds GitHub Actions' 10 GB repo cache limit.
   - Keep the CPU `torch.backends.cuda.sdp_kernel` and `MCSurfaceExtractor.run` float32 cast patches inside `run_hunyuan3d_cpu.py`.
7. **Automatic Post-Processing:**
   - After `Local CPU 3D (Hunyuan3D-2mv-Turbo)` succeeds, `vault-sync.yml` runs automatically when `VAULT_TOKEN` is configured.

## Generation Limit (mandatory)
- At most **6 new models per run**. `guard.py` blocks larger runs before Hunyuan3D-2mv-Turbo loads.
- Do not raise, bypass or remove the limit unless the repo owner asks.
- If blocked, tell the owner the message. Do not delete files to get past it.
- Start runs by hand. No loops, parallel runs or extra accounts.
