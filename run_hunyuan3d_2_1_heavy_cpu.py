"""Experimental CPU runner for Tencent Hunyuan3D-2.1 (3.3B heavy shape-only model).

Runs shape-only generation (no CUDA paint stage) on a single reference image
(or the extracted FRONT panel of a 4x2 turnaround sheet) inside GitHub Actions.

Outputs:
  download/<stem>_hy21_heavy.glb  (never overwrites existing *_hunyuan.glb files)

License note: tencent/Hunyuan3D-2.1 is governed by the Tencent Hunyuan Community License.
"""

from __future__ import annotations

import faulthandler
import gc
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from run_hunyuan3d_cpu import (
    apply_cpu_compatibility_patches,
    cpu_has_native_bf16,
    export_glb_atomic,
    parse_bool,
    parse_int,
    rss_gb,
    split_turnaround_sheet_views,
)

REPO_ID = "tencent/Hunyuan3D-2.1"
DIT_SUBFOLDER = "hunyuan3d-dit-v2-1"
VAE_SUBFOLDER = "hunyuan3d-vae-v2-1"
REQUIRED_FILES = [
    f"{DIT_SUBFOLDER}/config.yaml",
    f"{DIT_SUBFOLDER}/model.fp16.ckpt",
]


def download_weights(cache_dir: Path, token: str | None) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[hy21] Downloading/verifying {REPO_ID} shape weights (~6.86 GB)...", flush=True)
    t0 = time.time()
    local_root = cache_dir / "Hunyuan3D-2.1"
    for rel in REQUIRED_FILES:
        dst = local_root / rel
        if dst.is_file() and dst.stat().st_size > 0:
            sz_mb = dst.stat().st_size / (1024 * 1024)
            print(f"  [cache-hit] {rel} ({sz_mb:.1f} MB)", flush=True)
            continue
        print(f"  [fetch] {rel}...", flush=True)
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=rel,
            local_dir=str(local_root),
            token=token or None,
        )
        sz_mb = Path(path).stat().st_size / (1024 * 1024)
        print(f"  [ok] {rel} ({sz_mb:.1f} MB)", flush=True)
    print(f"[hy21] Weights ready in {time.time() - t0:.1f}s.", flush=True)
    return local_root


def prepare_front_rgba(img_path: Path, out_rgba_path: Path, crop_sheet: bool, remove_bg: bool) -> Image.Image:
    raw = Image.open(img_path).convert("RGB")
    selected = raw
    if crop_sheet:
        views = split_turnaround_sheet_views(raw, image_name=img_path.name)
        if views and "front" in views:
            print(f"[hy21] Extracted FRONT panel from 4x2 sheet '{img_path.name}' ({views['front'].size}).", flush=True)
            selected = views["front"]
        else:
            print(f"[hy21] Using full image '{img_path.name}' ({raw.size}) — not detected as 4x2 sheet.", flush=True)
    tmp_in = out_rgba_path.parent / ".hy21_front_rgb.png"
    out_rgba_path.parent.mkdir(parents=True, exist_ok=True)
    selected.save(tmp_in, format="PNG")

    if remove_bg:
        # Run rembg in a short-lived subprocess so onnxruntime RAM is fully returned to the OS
        # before loading the 6.86 GB DiT checkpoint.
        print(f"[hy21] Removing background in isolated subprocess (RSS before: {rss_gb():.2f} GB)...", flush=True)
        code = (
            "import sys; from PIL import Image; from rembg import remove; "
            "im = Image.open(sys.argv[1]).convert('RGBA'); "
            "out = remove(im); "
            "out.save(sys.argv[2], format='PNG')"
        )
        subprocess.run([sys.executable, "-c", code, str(tmp_in), str(out_rgba_path)], check=True)
        try:
            tmp_in.unlink(missing_ok=True)
        except OSError:
            pass
    else:
        selected.convert("RGBA").save(out_rgba_path, format="PNG")

    rgba = Image.open(out_rgba_path).convert("RGBA")
    print(f"[hy21] Prepared RGBA input {rgba.size} (RSS: {rss_gb():.2f} GB).", flush=True)
    return rgba


def main() -> int:
    input_image_raw = os.environ.get("INPUT_IMAGE", "input/290_env_forest_goddess_statue_4x2.png").strip()
    output_dir = Path(os.environ.get("OUTPUT_DIR", "download").strip() or "download")
    hy21_src = Path(os.environ.get("HY21_SRC", ".hy3d21_src").strip() or ".hy3d21_src")
    cache_dir = Path(os.environ.get("HY21_CACHE", ".cache/hy3d21_models").strip() or ".cache/hy3d21_models")
    steps = parse_int(os.environ.get("NUM_INFERENCE_STEPS"), 15, min_val=4, max_val=60)
    octree_resolution = parse_int(os.environ.get("OCTREE_RESOLUTION"), 320, min_val=128, max_val=512)
    num_chunks = parse_int(os.environ.get("NUM_CHUNKS"), 8000, min_val=1000, max_val=64000)
    seed = parse_int(os.environ.get("SEED"), 42, min_val=0)
    guidance_scale = float(os.environ.get("GUIDANCE_SCALE", "5.0").strip() or "5.0")
    dtype_name = os.environ.get("DTYPE", "bfloat16").strip().lower()
    crop_sheet = parse_bool(os.environ.get("CROP_SHEET_VIEWS"), default=True)
    remove_bg = parse_bool(os.environ.get("REMOVE_BG"), default=True)
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    img_path = Path(input_image_raw)
    if not img_path.is_file():
        print(f"ERROR: Input image not found: {img_path}", file=sys.stderr, flush=True)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{img_path.stem}_hy21_heavy.glb"
    print("=== Hunyuan3D-2.1 Heavy (3.3B) Experimental CPU Runner ===", flush=True)
    print(
        f"Image={img_path} -> {out_path} | steps={steps}, octree={octree_resolution}, "
        f"chunks={num_chunks}, guidance={guidance_scale}, dtype={dtype_name}, seed={seed}",
        flush=True,
    )

    # Ensure hy3dshape package is importable
    hy3dshape_root = hy21_src / "hy3dshape"
    if not hy3dshape_root.is_dir():
        print(f"ERROR: Missing hy3dshape source directory at {hy3dshape_root}", file=sys.stderr, flush=True)
        return 1
    sys.path.insert(0, str(hy3dshape_root.resolve()))

    # 1. Prepare single-view RGBA front image BEFORE loading PyTorch / 6.86 GB weights
    rgba_path = Path("/tmp/hy21_prepared_front.png")
    rgba_img = prepare_front_rgba(img_path, rgba_path, crop_sheet=crop_sheet, remove_bg=remove_bg)
    gc.collect()

    # 2. Download/verify local model weights
    local_root = download_weights(cache_dir, token=hf_token)

    # 3. Load PyTorch + Hunyuan3D-2.1 shape pipeline on CPU
    import torch
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported DTYPE '{dtype_name}'.")
    dtype = dtype_map[dtype_name]

    cpu_threads = max(1, os.cpu_count() or 2)
    torch.set_num_threads(cpu_threads)
    apply_cpu_compatibility_patches(torch)

    has_bf16 = cpu_has_native_bf16()
    print(f"[hy21] CPU native BF16 support: {has_bf16} | threads={cpu_threads}", flush=True)
    cfg_path = local_root / DIT_SUBFOLDER / "config.yaml"
    ckpt_path = local_root / DIT_SUBFOLDER / "model.fp16.ckpt"
    print(f"[hy21] Loading {DIT_SUBFOLDER} (6.86 GB combined DiT+VAE+conditioner ckpt) on CPU ({dtype})...", flush=True)
    t_load = time.time()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
        ckpt_path=str(ckpt_path),
        config_path=str(cfg_path),
        use_safetensors=False,
        device="cpu",
        dtype=dtype,
    )
    if dtype == torch.bfloat16 and not has_bf16:
        print("[hy21] Promoting conditioner to float32 on non-BF16 CPU with cast hook.", flush=True)
        pipeline.conditioner.to(device="cpu", dtype=torch.float32)

        def _cast_cond_out(_module, _inputs, out):
            if isinstance(out, dict):
                return {k: (v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
            if torch.is_tensor(out) and out.is_floating_point():
                return out.to(dtype)
            return out

        pipeline.conditioner.register_forward_hook(_cast_cond_out)

    gc.collect()
    print(f"[hy21] Pipeline ready in {time.time() - t_load:.1f}s (peak RSS: {rss_gb():.2f} GB)", flush=True)

    # 4. Run generation with periodic stack dump guard if a step stalls
    generator = torch.Generator(device="cpu").manual_seed(seed)
    t_gen = time.time()
    faulthandler.dump_traceback_later(600, repeat=True)
    try:
        mesh = pipeline(
            image=rgba_img,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            octree_resolution=octree_resolution,
            num_chunks=num_chunks,
            generator=generator,
            mc_algo="mc",
            output_type="trimesh",
        )[0]
    finally:
        faulthandler.cancel_dump_traceback_later()

    if mesh is None or len(mesh.faces) == 0:
        raise RuntimeError("Hunyuan3D-2.1 returned an empty 3D mesh.")

    export_glb_atomic(mesh, out_path)
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[hy21] SUCCESS! Saved {out_path} ({sz_mb:.2f} MB) | "
        f"verts={len(mesh.vertices):,} faces={len(mesh.faces):,} | "
        f"gen_time={time.time() - t_gen:.1f}s | peak_RSS={rss_gb():.2f} GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
