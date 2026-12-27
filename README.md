# Hy_3d — Hunyuan3D-2mv-Turbo 3D Asset Factory

Upload an image (or 4×2 turnaround sheet) to **`input/`** and run **`Local CPU 3D (Hunyuan3D-2mv-Turbo)`**.

> **SF3D** and its data/workflow/dependencies have been permanently removed and replaced by **`tencent/Hunyuan3D-2mv` (`hunyuan3d-dit-v2-mv-turbo`)** with full local Actions caching.

When generation finishes, **`Vault Sync & 24h Cleanup`** runs automatically (when `VAULT_TOKEN` is configured) and archives finished assets into `wb-in/Open_Asset/assets/<name>/`.

---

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
