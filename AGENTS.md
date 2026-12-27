# Agent Guidelines — Hy_3d

**Copyright (c) 2026 Tamal Mitra (`tamalmitra1@gmail.com`) — All Rights Reserved.**  
**Proprietary — NOT open source.** Do not re-license, strip attribution, or redistribute.

## Safe Rules for AI Agents Working in This Repo
1. **Hunyuan3D-2mv-Turbo (`local-cpu-hunyuan3d.yml`):** Both TripoSR (legacy) and SF3D have been permanently removed. Use `local-cpu-hunyuan3d.yml` (CPU) or `generate-3d.yml` (ZeroGPU).
2. **Never commit secrets or API tokens** to any file in this repo.
3. **Respect push cooldown:** Wait **20–30 seconds** between consecutive pushes to `main`.
4. **Never delete `download/` or `input/` files manually** unless verified archived in `wb-in/Open_Asset` and older than 24 hours.
5. **Source image standard (`input/<name>.png`):** Single isolated subject centered on pure flat `#FFFFFF` background, OR a clean 4×2 orthographic turnaround sheet (`FRONT | LEFT | RIGHT | BACK` on top row). See `docs/INPUT_GUIDE.md`.
6. **Recommended Hunyuan3D-2mv-Turbo workflow (`local-cpu-hunyuan3d.yml`):**
   - Defaults: `num_inference_steps="5"`, `octree_resolution="256"`, `num_chunks="8000"`, `guidance_scale="5.0"`, `dtype="bfloat16"`, `enable_flashvdm=true`.
   - Do not cache duplicate `.ckpt` files alongside `.safetensors` — that exceeds GitHub Actions' 10 GB repo cache limit.
   - Keep the CPU `torch.backends.cuda.sdp_kernel` and `MCSurfaceExtractor.run` float32 cast patches inside `run_hunyuan3d_cpu.py`.
7. **Automatic Post-Processing:**
   - After `Local CPU 3D (Hunyuan3D-2mv-Turbo)` succeeds, `vault-sync.yml` runs automatically when `VAULT_TOKEN` is configured.

## Generation Limit (mandatory)
- At most **6 new models per run**. `guard.py` blocks larger runs before Hunyuan3D-2mv-Turbo loads.
- Do not raise, bypass or remove the limit unless the repo owner asks.
- If blocked, tell the owner the message. Do not delete files to get past it.
- Start runs by hand. No loops, parallel runs or extra accounts.
