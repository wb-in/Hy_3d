# Hy_3d — Hunyuan3D-2mv-Turbo 3D Asset Factory

Upload an image (or 4×2 turnaround sheet) to **`input/`** and run **`Local CPU 3D (Hunyuan3D-2mv-Turbo)`**.

> **SF3D** and its data/workflow/dependencies have been permanently removed and replaced by **`tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv-turbo`)** with full local Actions caching.

When generation finishes, **`Vault Sync & 24h Cleanup`** runs automatically (when `VAULT_TOKEN` is configured) and archives finished assets into `wb-in/Open_Asset/hy3d_assets/<name>/`.

---

## Official Default Multi-View Template (4×2 Dragon Format)

Every new asset uploaded to **`input/`** should follow our default **4×2 multi-view turnaround sheet** (`docs/DEFAULT_MULTIVIEW_TEMPLATE.md`):

![Default 4x2 Multi-View Template](docs/templates/default_multiview_4x2_template.png)

- **Auto-start enabled:** Uploading `.png`, `.jpg`, `.jpeg`, or `.webp` images into **`input/`** automatically triggers **`Local CPU 3D (Hunyuan3D-2mv-Turbo)`** (4 parallel VMs × 6 slots = 24 models/wave, split evenly across VMs; default `steps=8`, `octree=320`, `crop_sheet_views=true`).
- **Owner attribution:** Automated commits and generated `.glb` `asset.copyright` metadata are credited exclusively to **Tamal Mitra (`tamalmitra1@gmail.com`)**.

## Quick vs. Detailed Input Reference

| Mode | Example | Approx. CPU Time | Quality Tradeoff | Settings |
|---|---|---|---|---|
| **Quick (Single 3/4 Image)** | [`docs/dragon_single_demo.png`](docs/dragon_single_demo.png) | **~3–5 min** | Fast & lighter on RAM; guesses hidden back/far side | `crop_sheet_views=false`, `steps=5`, `octree=256` |
| **Balanced (2-View Strip)** | Side-by-side `FRONT \| BACK` | **~4–6 min** | True front + back; sides inferred | `crop_sheet_views=true`, `steps=5`, `octree=256` |
| **Detailed (4×2 Turnaround)** | [`docs/turnaround_demo.png`](docs/turnaround_demo.png) | **~4–11 min** *(varies with runner load)* | Highest multi-view accuracy (no guessing) | `crop_sheet_views=true`, `steps=5–12`, `octree=256–320` |

> **First verified asset in `download/`:** `scout_mech_mv_sheet_hunyuan.glb` (**186,640 verts / 373,284 faces, 6.41 MB**).
> See [`docs/INPUT_GUIDE.md`](docs/INPUT_GUIDE.md) for spacing rules (leave white margin below feet — top-row splitter trims the bottom 14%!).

### Example: Quick Single 3/4 Reference
![Dragon 3/4 Reference Demo](docs/dragon_single_demo.png)

## Multi-View Support (True 4-View Shape Fusion)

You can upload:
- **Single image** (e.g. `goblin_king.png`) — fed as `front`.
- **2-view strip** (e.g. `hero_fb.png`) — side-by-side `front` + `back` auto-split.
- **4×2 turnaround sheet** (e.g. `dragon_mv_sheet.png`) — top row **`FRONT`**, **`LEFT`**, **`RIGHT`**, **`BACK`** is automatically split (caption labels trimmed) and passed directly into **Hunyuan3D-2mv-Turbo** (`MVImageProcessorV2`).

> **Note:** `hunyuan3d-dit-v2-mv-turbo` is a **shape generator** (high-detail untextured geometry `.glb`). For textured PBR models via Hugging Face ZeroGPU, use the **`HF Heavy 3D (ZeroGPU)`** workflow (`backend=hunyuan21`).

### Example: Good 4×2 Turnaround Sheet
![Good Turnaround Sheet Demo](docs/turnaround_demo.png)

```text
+---------------+---------------+---------------+---------------+
|  FRONT VIEW   | LEFT PROFILE  | RIGHT PROFILE |   BACK VIEW   |
+---------------+---------------+---------------+---------------+
|   TOP VIEW    |  BOTTOM VIEW  | 3/4 (ignored) | Callouts (ign)|
+---------------+---------------+---------------+---------------+
```

---

## Full Data Cache Layout

Running **`Actions → Local CPU 3D (Hunyuan3D-2mv-Turbo) → Run workflow`** with **`cache_only: true`** downloads, verifies (SHA-256 + `safetensors` header check), and caches:

| Cache Path | Contents | Approx. Size |
|---|---|---|
| `.hunyuan3d_src/` | `Tencent-Hunyuan/Hunyuan3D-2` source code | ~50 MB |
| `.hunyuan3d_venv/` | Python 3.11 CPU virtualenv (`torch==2.5.1`, `hy3dgen`, `diffusers`, `transformers`, `rembg`, `pymeshlab`, `trimesh`, `scikit-image`) | ~1.5 GB |
| `.cache/hy3dgen/tencent/Hunyuan3D-2mv/` | `config.json`, `LICENSE`, `NOTICE`, `README.md`, `hunyuan3d-dit-v2-mv-turbo/config.yaml`, `hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors` | ~4.93 GB |
| `.cache/hy3dgen/tencent/Hunyuan3D-2/` | `hunyuan3d-vae-v2-0-turbo/config.yaml`, `hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors` (FlashVDM) | ~0.41 GB |
| `.cache/u2net/` | `u2net.onnx` (`rembg` background removal) | ~176 MB |

Duplicate `.ckpt` weights (~4.93 GB) are intentionally omitted because `use_safetensors=True` reads only `.safetensors`, keeping the full cache safely under GitHub Actions' **10 GB** repository cache limit.

---

## Quick Setup (Optional Secrets)

`tencent/Hunyuan3D-2mv` and `tencent/Hunyuan3D-2` are **public and ungated**, so no license gate or token is required to download weights. You may optionally add under **Settings → Secrets and variables → Actions**:
- **`HF_TOKEN`**: Hugging Face Read token (optional, avoids rate limits).
- **`VAULT_TOKEN`**: Fine-grained GitHub token scoped to `wb-in/Open_Asset` (`Contents: Read and write`).

> **Copyright:** Pipeline engineering & assets archived in `wb-in/Open_Asset` are **© 2026 Tamal Mitra — All Rights Reserved**.

## Generation limit
Each run can build up to **6 new models**. A larger run stops with a `BLOCKED` message via `guard.py`.

## Best input images
See [docs/INPUT_GUIDE.md](docs/INPUT_GUIDE.md) before adding an image.

## Frozen Pipeline Design (Verified Working + Backup & Auto-Resume)

The `Local CPU 3D (Hunyuan3D-2mv-Turbo)` pipeline is **frozen** with these verified production protections:
- **Anti-OOM Swap:** Strips unused runner SDKs and mounts up to **20 GB swapfile** before loading (~13.77 GB peak RSS).
- **Clean CPU Cache (`5.39 GB / 10 GB`):** Pinned `torch==2.5.1+cpu` + `torchvision==0.20.1+cpu` (`528.6 MB` venv cache — zero CUDA bloat).
- **Stable & Fast Inference:** Isolated `rembg` subprocess (prevents ONNX Runtime/OpenMP stalls), automatic native-BF16 detection (falls back to `float32` DINOv2 with cast hook on older CPUs), and fast pure-`trimesh` cleanup when `max_faces=0`.
- **Zero-Loss Backup on Failure/Cancel:** Every finished `.glb` is written **atomically** (`.tmp` → binary glTF 2.0 header check → `os.replace`), committed to `download/` even if a later model fails/times out/cancels (`if: always()`), and backed up as a **14-day artifact** alongside `resume_state.json`.
- **Safe Auto-Resume:** Corrupt/partial `.glb` files are repaired automatically on the next run. When `auto_resume=true` (default), if a batch fails/times out **after saving at least 1 new valid `.glb`**, the workflow automatically queues the next run (up to 3 attempts) to finish only the remaining models — zero wasted time and no infinite retry loops.
