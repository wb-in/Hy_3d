"""Run Tencent Hunyuan3D-2mv-Turbo locally on CPU inside GitHub Actions.

Model files cached inside $HY3DGEN_MODELS (default ~/.cache/hy3dgen):
  - tencent/Hunyuan3D-2mv:
      * config.json, LICENSE, NOTICE, README.md
      * hunyuan3d-dit-v2-mv-turbo/config.yaml
      * hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors  (~4.93 GB)
  - tencent/Hunyuan3D-2:
      * hunyuan3d-vae-v2-0-turbo/config.yaml
      * hunyuan3d-vae-v2-0-turbo/model.fp16.safetensors   (~0.41 GB, used by FlashVDM)
  - $U2NET_HOME (default ~/.cache/u2net):
      * u2net.onnx                                        (~176 MB, rembg background removal)

Duplicate .ckpt files (~4.93 GB) are intentionally skipped because
use_safetensors=True loads only the .safetensors weights and GitHub Actions
caps repository caches at 10 GB total.
"""

from __future__ import annotations

import contextlib
import hashlib
import gc
import json
import os
import subprocess
import tempfile
import resource
import struct
import faulthandler
import sys
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

MV_REPO_ID = "tencent/Hunyuan3D-2mv"
MV_SUBFOLDER = "hunyuan3d-dit-v2-mv-turbo"
MV_REQUIRED_FILES = [
    "config.json",
    "LICENSE",
    "NOTICE",
    "README.md",
    f"{MV_SUBFOLDER}/config.yaml",
    f"{MV_SUBFOLDER}/model.fp16.safetensors",
]

VAE_REPO_ID = "tencent/Hunyuan3D-2"
VAE_SUBFOLDER = "hunyuan3d-vae-v2-0-turbo"
VAE_REQUIRED_FILES = [
    f"{VAE_SUBFOLDER}/config.yaml",
    f"{VAE_SUBFOLDER}/model.fp16.safetensors",
]


def parse_bool(raw: str | bool | None, default: bool = True) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    val = raw.strip().lower()
    if val in {"1", "true", "yes", "y", "on"}:
        return True
    if val in {"0", "false", "no", "n", "off"}:
        return False
    return default


def parse_int(raw: str | None, default: int, min_val: int | None = None, max_val: int | None = None) -> int:
    try:
        val = int(str(raw).strip()) if raw not in (None, "") else default
    except ValueError:
        val = default
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def parse_float(raw: str | None, default: float, min_val: float | None = None, max_val: float | None = None) -> float:
    try:
        val = float(str(raw).strip()) if raw not in (None, "") else default
    except ValueError:
        val = default
    if min_val is not None:
        val = max(min_val, val)
    if max_val is not None:
        val = min(max_val, val)
    return val


def rss_gb() -> float:
    try:
        # On Linux ru_maxrss is in kilobytes
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    except Exception:
        return 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_full_cache(models_root: Path, u2net_home: Path, hf_token: str | None, verify_sha256: bool = True) -> dict:
    """Download and verify all runtime data for Hunyuan3D-2mv-Turbo into local cache dirs."""
    from huggingface_hub import HfApi, hf_hub_download

    models_root.mkdir(parents=True, exist_ok=True)
    u2net_home.mkdir(parents=True, exist_ok=True)

    api = HfApi(token=hf_token or None)
    manifest: dict = {
        "model": "Hunyuan3D-2mv-Turbo",
        "updatedAt": datetime.now(tz=timezone.utc).isoformat(),
        "modelsRoot": str(models_root),
        "u2netHome": str(u2net_home),
        "repos": {},
        "files": [],
    }

    download_plan = [
        (MV_REPO_ID, MV_REQUIRED_FILES),
        (VAE_REPO_ID, VAE_REQUIRED_FILES),
    ]

    for repo_id, rel_files in download_plan:
        local_repo_dir = models_root / repo_id
        local_repo_dir.mkdir(parents=True, exist_ok=True)

        revision = "main"
        try:
            info = api.model_info(repo_id=repo_id)
            if info.sha:
                revision = info.sha
        except Exception as exc:
            print(f"[cache] Note: could not fetch repo revision for {repo_id}: {exc}")
        manifest["repos"][repo_id] = revision

        for rel in rel_files:
            dest = local_repo_dir / rel
            if dest.is_file() and dest.stat().st_size > 0:
                print(f"[cache] HIT  {repo_id}/{rel} ({dest.stat().st_size / (1024**2):.2f} MB)")
            else:
                print(f"[cache] GET  {repo_id}/{rel} ...")
                t0 = time.time()
                hf_hub_download(
                    repo_id=repo_id,
                    filename=rel,
                    local_dir=str(local_repo_dir),
                    token=hf_token or None,
                )
                elapsed = time.time() - t0
                if not dest.is_file() or dest.stat().st_size == 0:
                    raise RuntimeError(f"Downloaded file missing or empty: {dest}")
                print(f"[cache] DONE {repo_id}/{rel} ({dest.stat().st_size / (1024**2):.2f} MB in {elapsed:.1f}s)")

            entry = {
                "repo": repo_id,
                "path": rel,
                "sizeBytes": dest.stat().st_size,
            }
            if verify_sha256:
                if rel.endswith(".safetensors"):
                    # Verify safetensors header parses cleanly before hashing
                    from safetensors import safe_open
                    with safe_open(str(dest), framework="pt", device="cpu") as sf:
                        entry["tensorCount"] = len(sf.keys())
                entry["sha256"] = sha256_file(dest)
            manifest["files"].append(entry)

    # Warm rembg u2net weights into $U2NET_HOME
    os.environ["U2NET_HOME"] = str(u2net_home)
    u2net_onnx = u2net_home / "u2net.onnx"
    if not u2net_onnx.is_file() or u2net_onnx.stat().st_size == 0:
        print(f"[cache] Downloading rembg u2net weights into {u2net_home} ...", flush=True)
        subprocess.run(
            [sys.executable, "-u", "-c", f"import os; os.environ['U2NET_HOME']={str(u2net_home)!r}; from rembg import new_session; new_session('u2net')"],
            check=True,
        )
    else:
        print(f"[cache] HIT  rembg/u2net/u2net.onnx ({u2net_onnx.stat().st_size / (1024**2):.2f} MB)", flush=True)
    for f in sorted(u2net_home.glob("*")):
        if f.is_file():
            entry = {
                "repo": "rembg/u2net",
                "path": f.name,
                "sizeBytes": f.stat().st_size,
            }
            if verify_sha256:
                entry["sha256"] = sha256_file(f)
            manifest["files"].append(entry)

    total_bytes = sum(item["sizeBytes"] for item in manifest["files"])
    manifest["totalBytes"] = total_bytes
    manifest["totalGB"] = round(total_bytes / (1024**3), 3)

    manifest_path = models_root / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[cache] Full Hunyuan3D-2mv-Turbo cache verified: {len(manifest['files'])} files, "
        f"{manifest['totalGB']:.2f} GB total. Manifest written to {manifest_path}"
    )
    return manifest


def apply_cpu_compatibility_patches(torch_module) -> None:
    """Patch CUDA-only SDPA context managers and bfloat16->numpy marching cubes conversion on CPU."""
    if not torch_module.cuda.is_available():
        def _cpu_sdp_kernel(*_args, **_kwargs):
            return contextlib.nullcontext()
        torch_module.backends.cuda.sdp_kernel = _cpu_sdp_kernel
        print("[cpu-patch] Wrapped torch.backends.cuda.sdp_kernel -> nullcontext for CPU SDPA.")

    # skimage.measure.marching_cubes requires numpy-compatible dtype (bfloat16 fails .numpy()).
    from hy3dgen.shapegen.models.autoencoders import surface_extractors
    from skimage import measure

    def _safe_mc_run(self, grid_logit, *, mc_level, bounds, octree_resolution, **kwargs):
        vol = grid_logit.detach().to(device="cpu", dtype=torch_module.float32).numpy()
        vertices, faces, _normals, _ = measure.marching_cubes(vol, mc_level, method="lewiner")
        grid_size, bbox_min, bbox_size = self._compute_box_stat(bounds, octree_resolution)
        vertices = vertices / grid_size * bbox_size + bbox_min
        return vertices, faces

    surface_extractors.MCSurfaceExtractor.run = _safe_mc_run
    print("[cpu-patch] Patched MCSurfaceExtractor.run to cast bfloat16/float16 logits to float32 before marching_cubes.")


def split_turnaround_sheet_views(img: Image.Image, image_name: str = "") -> dict[str, Image.Image] | None:
    """Detect a 4x2 orthographic turnaround sheet (FRONT | LEFT | RIGHT | BACK on top row)
    and return a dict mapping view names to cropped PIL images for Hunyuan3D-2mv-Turbo.
    """
    w, h = img.size
    if w < int(h * 1.45) or w < 700 or h < 400:
        return None

    arr = np.array(img.convert("RGB"))
    border = np.concatenate(
        [arr[:8, :].reshape(-1, 3), arr[-8:, :].reshape(-1, 3), arr[:, :8].reshape(-1, 3), arr[:, -8:].reshape(-1, 3)],
        axis=0,
    )
    bg = np.median(border, axis=0)
    is_light_studio = float(bg.mean()) >= 180 and float(np.ptp(bg)) <= 40
    name_hint = any(k in image_name.lower() for k in ("sheet", "turnaround", "multiview", "ortho", "_mv"))
    if not is_light_studio and not name_hint:
        return None

    diff = np.abs(arr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    sat = np.ptp(arr.astype(np.int16), axis=2)
    fg = ~((diff < 20) | ((sat < 14) & (arr.mean(axis=2) > 195)))

    # Fast path: full-height 1x4 horizontal turnaround strip (FRONT | LEFT | RIGHT | BACK)
    # Gives 2x vertical resolution per view compared to a 4x2 sheet and never slices off feet/steps.
    if w >= int(h * 2.4):
        full_col = fg.mean(axis=0)
        x_splits_1x4 = []
        for frac in (0.25, 0.50, 0.75):
            lo = int(w * (frac - 0.06))
            hi = int(w * (frac + 0.06))
            x_splits_1x4.append(lo + int(np.argmin(full_col[lo:hi])))
        if all(full_col[xs] <= 0.03 for xs in x_splits_1x4):
            xs_1x4 = [0, x_splits_1x4[0], x_splits_1x4[1], x_splits_1x4[2], w]
            view_names = ["front", "left", "right", "back"]
            views_1x4: dict[str, Image.Image] = {}
            bg_rgb = tuple(int(round(c)) for c in bg[:3])
            for idx, view_tag in enumerate(view_names):
                x0, x1 = xs_1x4[idx], xs_1x4[idx + 1]
                panel = img.crop((x0, 0, x1, h))
                p_fg = fg[:, x0:x1]
                ys, xs_fg = np.where(p_fg)
                if len(ys) < 100:
                    continue
                px0, px1 = int(xs_fg.min()), int(xs_fg.max()) + 1
                py0, py1 = int(ys.min()), int(ys.max()) + 1
                pad = max(12, int(max(px1 - px0, py1 - py0) * 0.08))
                side = max(px1 - px0, py1 - py0) + 2 * pad
                canvas_mode = "RGBA" if img.mode == "RGBA" else "RGB"
                fill_color = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 255) if canvas_mode == "RGBA" else bg_rgb
                sq = Image.new(canvas_mode, (side, side), fill_color)
                crop_fg = panel.crop((px0, py0, px1, py1))
                sq.paste(crop_fg, ((side - (px1 - px0)) // 2, (side - (py1 - py0)) // 2))
                if side >= 64:
                    views_1x4[view_tag] = sq
            if len(views_1x4) >= 3 and "front" in views_1x4:
                print(
                    f"  [Turnaround 1x4] Detected full-height sheet '{image_name}' ({w}x{h}) -> "
                    f"feeding square-padded {list(views_1x4.keys())} into Hunyuan3D-2mv-Turbo!"
                )
                return views_1x4

    # Ignore faint studio divider/alignment grid lines when detecting panel gaps & captions
    dark_fg = (arr.mean(axis=2) < float(bg.mean()) - 30.0)
    row_dark = dark_fg.mean(axis=1)

    # Search full realistic band [42%..68%] so both squat creatures (~49%) AND tall weapons (~63%) split cleanly.
    # Pick the widest contiguous horizontal blank gap (row_dark < 0.008) separating top row from bottom row.
    y_lo, y_hi = int(h * 0.42), int(h * 0.68)
    best_gap = None  # (width, start_y, end_y)
    cur_start = None
    for yy in range(y_lo, y_hi):
        if row_dark[yy] < 0.008:
            if cur_start is None:
                cur_start = yy
        else:
            if cur_start is not None:
                gw = yy - cur_start
                if best_gap is None or gw > best_gap[0]:
                    best_gap = (gw, cur_start, yy)
                cur_start = None
    if cur_start is not None:
        gw = y_hi - cur_start
        if best_gap is None or gw > best_gap[0]:
            best_gap = (gw, cur_start, y_hi)

    if best_gap is not None and best_gap[0] >= 6:
        y_split = (best_gap[1] + best_gap[2]) // 2
    else:
        y_split = y_lo + int(np.argmin(row_dark[y_lo:y_hi]))

    top_col = dark_fg[:y_split, :].mean(axis=0)
    # Find the 3 column dividers between the 4 top-row panels (near 25%, 50%, 75%)
    x_splits = []
    for frac in (0.25, 0.50, 0.75):
        lo = int(w * (frac - 0.05))
        hi = int(w * (frac + 0.05))
        x_splits.append(lo + int(np.argmin(top_col[lo:hi])))

    if not name_hint and (row_dark[y_split] > 0.08 or any(top_col[xs] > 0.08 for xs in x_splits)):
        return None

    xs = [0, x_splits[0], x_splits[1], x_splits[2], w]
    view_names = ["front", "left", "right", "back"]
    views: dict[str, Image.Image] = {}

    bg_rgb = tuple(int(round(c)) for c in bg[:3])
    canvas_mode = "RGBA" if img.mode == "RGBA" else "RGB"
    fill_color = (bg_rgb[0], bg_rgb[1], bg_rgb[2], 255) if canvas_mode == "RGBA" else bg_rgb

    # Smart blank-gap caption stripper across the full top row (and per-panel safety):
    # Locate the short caption band right above y_split, then cut inside the clean blank gap ABOVE it.
    # This preserves 100% of claws/feet/weapon tips while removing 100% of 'FRONT VIEW' labels.
    scan_lo = int(y_split * 0.74)
    cut_y_global = y_split
    yy = y_split - 1
    # Walk upward past any 1-4px faint crosshair line until we hit the real caption band (>= 5px tall)
    while yy >= scan_lo:
        while yy >= scan_lo and row_dark[yy] <= 0.006:
            yy -= 1
        if yy < scan_lo:
            break
        band_end = yy
        while yy >= scan_lo and row_dark[yy] > 0.005:
            yy -= 1
        band_start = yy
        band_h = band_end - band_start
        if band_h <= 4:
            # Faint thin crosshair/divider tick — skip and keep scanning upward
            continue
        if band_h <= max(20, int(y_split * 0.11)):
            # Verify there is a blank gap directly ABOVE this caption band before committing the cut
            gap_top = band_start
            while gap_top > scan_lo and row_dark[gap_top - 1] <= 0.005:
                gap_top -= 1
            if (band_start - gap_top) >= 4:
                cut_y_global = (gap_top + band_start) // 2
        break

    for idx, view_tag in enumerate(view_names):
        x0, x1 = xs[idx], xs[idx + 1]
        pw = x1 - x0
        px = max(4, int(pw * 0.03))
        py_top = max(4, int(y_split * 0.02))
        cut_y = cut_y_global
        panel = img.crop((x0 + px, py_top, x1 - px, cut_y))
        if panel.size[0] < 64 or panel.size[1] < 64:
            continue
        p_fg = dark_fg[py_top:cut_y, x0 + px : x1 - px]
        ys_p, xs_p = np.where(p_fg)
        if len(ys_p) >= 64:
            fx0, fx1 = int(xs_p.min()), int(xs_p.max()) + 1
            fy0, fy1 = int(ys_p.min()), int(ys_p.max()) + 1
            pad = max(12, int(max(fx1 - fx0, fy1 - fy0) * 0.08))
            side = max(fx1 - fx0, fy1 - fy0) + 2 * pad
            sq = Image.new(canvas_mode, (side, side), fill_color)
            sq.paste(panel.crop((fx0, fy0, fx1, fy1)), ((side - (fx1 - fx0)) // 2, (side - (fy1 - fy0)) // 2))
            views[view_tag] = sq
        else:
            views[view_tag] = panel

    if "front" not in views:
        return None

    print(
        f"  [Turnaround 4x2] Detected sheet '{image_name}' ({w}x{h}) -> "
        f"feeding {list(views.keys())} into Hunyuan3D-2mv-Turbo!"
    )
    return views


def split_two_view_strip(rgba: Image.Image, image_name: str = "") -> dict[str, Image.Image] | None:
    """If a wide image holds two separated subjects side-by-side (e.g. Front + Back), split them."""
    arr = np.array(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    if w < int(h * 1.25):
        return None

    alpha_mask = arr[:, :, 3] > 128
    col_sum = alpha_mask.sum(axis=0)
    active = col_sum >= max(4, int(h * 0.02))
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for x in range(w):
        if active[x] and not in_run:
            start = x
            in_run = True
        elif not active[x] and in_run:
            runs.append((start, x))
            in_run = False
    if in_run:
        runs.append((start, w))

    merge_gap = max(2, int(w * 0.012))
    merged: list[tuple[int, int]] = []
    for r0, r1 in runs:
        if merged and (r0 - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], r1)
        else:
            merged.append((r0, r1))

    scored = [(r0, r1, r1 - r0, int(alpha_mask[:, r0:r1].sum())) for r0, r1 in merged]
    if not scored:
        return None
    max_px = max(s[3] for s in scored)
    significant = [s for s in scored if s[2] >= max(16, int(w * 0.12)) and s[3] >= int(max_px * 0.25)]
    if len(significant) != 2:
        return None

    pad = max(6, int(w * 0.01))
    left_box = (max(0, significant[0][0] - pad), 0, min(w, significant[0][1] + pad), h)
    right_box = (max(0, significant[1][0] - pad), 0, min(w, significant[1][1] + pad), h)
    print(f"  [2-View Strip] Detected front + back in '{image_name}' -> splitting both views.")
    return {
        "front": rgba.crop(left_box),
        "back": rgba.crop(right_box),
    }


def remove_bg_rgba(img: Image.Image, rembg_session, view_label: str) -> Image.Image:
    from rembg import remove

    rgba = remove(img.convert("RGBA"), session=rembg_session)
    if not isinstance(rgba, Image.Image):
        rgba = Image.fromarray(np.asarray(rgba)).convert("RGBA")
    else:
        rgba = rgba.convert("RGBA")
    alpha = np.array(rgba)[..., 3]
    if not np.any(alpha > 16):
        raise RuntimeError(
            f"Background removal produced an empty mask for view '{view_label}'. "
            "Try running with remove_bg=false or a clearer image."
        )
    return rgba


def prepare_views(
    image_path: Path,
    remove_bg: bool,
    crop_sheet_views: bool,
    rembg_session,
) -> dict[str, Image.Image]:
    with Image.open(image_path) as opened:
        img = opened.copy().convert("RGBA")

    if crop_sheet_views:
        sheet_views = split_turnaround_sheet_views(img, image_path.name)
        if sheet_views is not None:
            if remove_bg:
                return {
                    tag: remove_bg_rgba(view_img, rembg_session, f"{image_path.name}:{tag}")
                    for tag, view_img in sheet_views.items()
                }
            return sheet_views

    if remove_bg:
        rgba = remove_bg_rgba(img, rembg_session, image_path.name)
    else:
        rgba = img

    if crop_sheet_views:
        pair = split_two_view_strip(rgba, image_path.name)
        if pair is not None:
            return pair

    return {"front": rgba}


def _compute_signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _remove_small_components(mesh, min_face_ratio: float = 0.005):
    import trimesh

    faces = np.asarray(mesh.faces)
    if len(faces) == 0:
        return mesh
    adj = mesh.face_adjacency
    if len(adj) == 0:
        return mesh
    graph: list[list[int]] = [[] for _ in range(len(faces))]
    for a, b in adj:
        graph[int(a)].append(int(b))
        graph[int(b)].append(int(a))

    visited = np.zeros(len(faces), dtype=bool)
    components: list[list[int]] = []
    for i in range(len(faces)):
        if visited[i]:
            continue
        q = deque([i])
        visited[i] = True
        comp = [i]
        while q:
            cur = q.popleft()
            for nb in graph[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
                    comp.append(nb)
        components.append(comp)

    if len(components) <= 1:
        return mesh
    max_len = max(len(c) for c in components)
    keep_thresh = max(1, int(max_len * min_face_ratio))
    keep_faces = [f for c in components if len(c) >= keep_thresh for f in c]
    if not keep_faces or len(keep_faces) == len(faces):
        return mesh
    cleaned = mesh.submesh([keep_faces], append=True)
    if isinstance(cleaned, trimesh.Trimesh):
        print(f"  [refine] Removed {len(faces) - len(cleaned.faces)} floater faces across {len(components) - 1} tiny island(s).")
        return cleaned
    return mesh


def _trimesh_cleanup(mesh):
    """Fast pure-trimesh 4.x compatible cleanup (no PyMeshLab/Qt/OpenGL dependency)."""
    if hasattr(mesh, "remove_degenerate_faces"):
        mesh.remove_degenerate_faces()
    else:
        mesh.update_faces(mesh.nondegenerate_faces())
    if hasattr(mesh, "remove_duplicate_faces"):
        mesh.remove_duplicate_faces()
    else:
        mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    return _remove_small_components(mesh)


def refine_geometry(mesh, max_faces: int = 0):
    """Clean degenerate faces, tiny floaters, orientation, and optionally reduce triangle count."""
    import trimesh

    if max_faces > 0:
        try:
            from hy3dgen.shapegen import FaceReducer, DegenerateFaceRemover, FloaterRemover
            mesh = FloaterRemover()(mesh)
            mesh = DegenerateFaceRemover()(mesh)
        except Exception as exc:
            print(f"  [refine] hy3dgen postprocessor fallback ({exc}); using trimesh cleanup.", flush=True)
            mesh = _trimesh_cleanup(mesh)
    else:
        print("  [refine] Running fast pure-trimesh cleanup...", flush=True)
        mesh = _trimesh_cleanup(mesh)

    if max_faces > 0 and len(mesh.faces) > max_faces:
        from hy3dgen.shapegen import FaceReducer
        print(f"  [refine] Decimating mesh from {len(mesh.faces)} -> {max_faces} faces...", flush=True)
        mesh = FaceReducer()(mesh, max_facenum=max_faces)

    if not isinstance(mesh, trimesh.Trimesh):
        if isinstance(mesh, trimesh.Scene) and mesh.geometry:
            mesh = trimesh.util.concatenate(list(mesh.geometry.values()))
        else:
            raise RuntimeError("Mesh refinement produced an invalid geometry object.")

    mesh.remove_unreferenced_vertices()
    if mesh.is_watertight and _compute_signed_volume(np.asarray(mesh.vertices), np.asarray(mesh.faces)) < 0:
        mesh.invert()
        print("  [refine] Flipped inverted watertight normals outward.")
    mesh.fix_normals()
    return mesh


MV_VIEW_SUFFIXES = ("__front", "__left", "__right", "__back")


def parse_mv_view(stem: str) -> tuple[str, str] | None:
    """Return (base_stem, view_tag) for '<base>__front|left|right|back', else None."""
    low = stem.lower()
    for suf in MV_VIEW_SUFFIXES:
        if low.endswith(suf) and len(stem) > len(suf):
            return stem[:-len(suf)], suf[2:]
    return None


def collect_input_jobs(input_dir: Path) -> list[tuple[str, dict[str, Path] | None, Path]]:
    """Return sorted list of (output_stem, mv_view_paths_or_None, primary_path)."""
    if not input_dir.exists():
        return []
    singles: list[tuple[str, dict[str, Path] | None, Path]] = []
    mv_groups: dict[str, dict[str, Path]] = {}
    for p in sorted(input_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        parsed = parse_mv_view(p.stem)
        if parsed is not None:
            base, view_tag = parsed
            mv_groups.setdefault(base, {})[view_tag] = p
        else:
            singles.append((p.stem, None, p))
    for base, views in sorted(mv_groups.items()):
        primary = views.get("front") or views[sorted(views.keys())[0]]
        singles.append((base, views, primary))
    return sorted(singles, key=lambda item: item[0].lower())


def collect_images(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        return []
    return sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )



def cpu_has_native_bf16() -> bool:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").lower()
        return ("avx512_bf16" in cpuinfo) or ("amx_bf16" in cpuinfo)
    except Exception:
        return False


def pre_remove_bg_isolated(views: dict[str, Image.Image], u2net_home: Path, label: str) -> dict[str, Image.Image]:
    """Run rembg in a short-lived subprocess so ONNX Runtime threads & RAM are 100% released before PyTorch runs."""
    with tempfile.TemporaryDirectory(prefix="hy3d_rembg_") as tmp:
        tmp_dir = Path(tmp)
        in_paths = {}
        out_paths = {}
        for tag, view_img in views.items():
            p_in = tmp_dir / f"{tag}_in.png"
            p_out = tmp_dir / f"{tag}_out.png"
            view_img.convert("RGBA").save(p_in)
            in_paths[tag] = str(p_in)
            out_paths[tag] = str(p_out)
        pairs_json = json.dumps(list(zip(in_paths.keys(), in_paths.values(), out_paths.values())))
        script = "\n".join([
            "import json, os, numpy as np",
            "from PIL import Image",
            "from rembg import new_session, remove",
            f"os.environ['U2NET_HOME'] = {str(u2net_home)!r}",
            "sess = new_session('u2net')",
            f"pairs = json.loads({pairs_json!r})",
            "for tag, pin, pout in pairs:",
            "    im = Image.open(pin).convert('RGBA')",
            "    out = remove(im, session=sess).convert('RGBA')",
            "    if not np.any(np.array(out)[..., 3] > 16):",
            "        raise RuntimeError(f'Empty mask for {tag}')",
            "    out.save(pout)",
        ])
        print(f"  [rembg] Removing background in isolated subprocess for {label} ({list(views.keys())})...", flush=True)
        subprocess.run([sys.executable, "-u", "-c", script], check=True)
        result = {}
        for tag, p_out in out_paths.items():
            with Image.open(p_out) as im:
                result[tag] = im.copy().convert("RGBA")
        return result



def is_valid_glb(path: Path) -> bool:
    """Verify binary glTF 2.0 header and exact declared file length."""
    try:
        if not path.is_file():
            return False
        actual_len = path.stat().st_size
        if actual_len < 20:
            return False
        with path.open("rb") as f:
            hdr = f.read(12)
        if len(hdr) != 12:
            return False
        magic, version, declared_len = struct.unpack("<4sII", hdr)
        return magic == b"glTF" and version == 2 and declared_len == actual_len
    except Exception:
        return False


def _embed_glb_copyright(glb_path: Path) -> None:
    """Embed Tamal Mitra copyright/generator metadata directly into GLB chunk 0 JSON."""
    raw = glb_path.read_bytes()
    if len(raw) < 20:
        return
    magic, version, declared_len = struct.unpack("<4sII", raw[:12])
    if magic != b"glTF" or version != 2 or declared_len != len(raw):
        return
    chunk0_len, chunk0_type = struct.unpack("<I4s", raw[12:20])
    if chunk0_type != b"JSON" or 20 + chunk0_len > len(raw):
        return
    doc = json.loads(raw[20 : 20 + chunk0_len].decode("utf-8"))
    asset = doc.setdefault("asset", {})
    asset.setdefault("version", "2.0")
    asset["copyright"] = "Copyright (c) 2026 Tamal Mitra (tamalmitra1@gmail.com) - All Rights Reserved"
    asset["generator"] = "Hy_3d by Tamal Mitra"
    new_json = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    if pad:
        new_json += b" " * pad
    rest = raw[20 + chunk0_len :]
    total_len = 12 + 8 + len(new_json) + len(rest)
    out = struct.pack("<4sII", b"glTF", 2, total_len) + struct.pack("<I4s", len(new_json), b"JSON") + new_json + rest
    glb_path.write_bytes(out)


def export_glb_atomic(mesh, out_path: Path) -> None:
    """Write GLB to a hidden temp file, embed owner metadata, validate glTF 2.0, then swap atomically."""
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    try:
        mesh.export(str(tmp_path), file_type="glb")
        _embed_glb_copyright(tmp_path)
        if not is_valid_glb(tmp_path):
            raise RuntimeError(f"Exported GLB failed binary glTF 2.0 integrity check: {tmp_path}")
        os.replace(str(tmp_path), str(out_path))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def write_resume_state(state_path: Path, state: dict) -> None:
    """Atomically persist per-model progress so failed/cancelled runs can safely resume."""
    state["updatedAt"] = datetime.now(tz=timezone.utc).isoformat()
    state["madeProgress"] = len(state.get("completed", [])) > 0
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.parent / f".{state_path.name}.tmp"
    tmp_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    os.replace(str(tmp_path), str(state_path))


def main() -> int:
    input_dir = Path(os.environ.get("INPUT_DIR", "input"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", "download"))
    models_root = Path(os.environ.get("HY3DGEN_MODELS", str(Path.home() / ".cache" / "hy3dgen")))
    u2net_home = Path(os.environ.get("U2NET_HOME", str(Path.home() / ".cache" / "u2net")))
    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None

    os.environ["HY3DGEN_MODELS"] = str(models_root)
    os.environ["U2NET_HOME"] = str(u2net_home)

    steps = parse_int(os.environ.get("NUM_INFERENCE_STEPS"), 5, 1, 50)
    octree_resolution = parse_int(os.environ.get("OCTREE_RESOLUTION"), 256, 128, 512)
    num_chunks = parse_int(os.environ.get("NUM_CHUNKS"), 8000, 1000, 64000)
    guidance_scale = parse_float(os.environ.get("GUIDANCE_SCALE"), 5.0, 0.0, 20.0)
    seed = parse_int(os.environ.get("SEED"), 42, 0, 2**31 - 1)
    max_faces = parse_int(os.environ.get("MAX_FACES"), 0, 0, 500000)
    enable_flashvdm = parse_bool(os.environ.get("ENABLE_FLASHVDM"), True)
    dtype_name = (os.environ.get("DTYPE") or "bfloat16").strip().lower()
    remove_bg = parse_bool(os.environ.get("REMOVE_BG"), True)
    crop_sheet_views = parse_bool(os.environ.get("CROP_SHEET_VIEWS"), True)
    force_rebuild = parse_bool(os.environ.get("FORCE_REBUILD"), False)
    cache_only = parse_bool(os.environ.get("CACHE_ONLY"), False)

    print("=== Hunyuan3D-2mv-Turbo CPU Runner ===")
    print(f"  HY3DGEN_MODELS       : {models_root}")
    print(f"  U2NET_HOME           : {u2net_home}")
    print(f"  CACHE_ONLY           : {cache_only}")
    print(f"  DTYPE                : {dtype_name}")
    print(f"  NUM_INFERENCE_STEPS  : {steps}")
    print(f"  OCTREE_RESOLUTION    : {octree_resolution}")
    print(f"  NUM_CHUNKS           : {num_chunks}")
    print(f"  GUIDANCE_SCALE       : {guidance_scale}")
    print(f"  SEED                 : {seed}")
    print(f"  ENABLE_FLASHVDM      : {enable_flashvdm}")
    print(f"  MAX_FACES            : {max_faces}")
    print(f"  REMOVE_BG            : {remove_bg}")
    print(f"  CROP_SHEET_VIEWS     : {crop_sheet_views}")
    print(f"  FORCE_REBUILD        : {force_rebuild}")

    # Always ensure full runtime model cache is complete and verified first
    ensure_full_cache(models_root, u2net_home, hf_token, verify_sha256=cache_only)

    if cache_only:
        print("[cache-only] All Hunyuan3D-2mv-Turbo data cached & verified. Exiting cleanly.")
        return 0

    jobs = collect_input_jobs(input_dir)
    if not jobs:
        print(f"No supported images found in {input_dir}/.")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_tmp in output_dir.glob("*.glb.tmp"):
        try:
            stale_tmp.unlink()
        except OSError:
            pass
    for stale_hidden_tmp in output_dir.glob(".*.glb.tmp"):
        try:
            stale_hidden_tmp.unlink()
        except OSError:
            pass

    resume_state_path = models_root / "resume_state.json"
    skipped_names: list[str] = []
    pending: list[tuple[Path, Path, dict[str, Path] | None]] = []
    for out_stem, mv_views, img_path in jobs:
        out_path = output_dir / f"{out_stem}_hunyuan.glb"
        if out_path.exists() and not force_rebuild:
            if is_valid_glb(out_path):
                print(f"[skip] {out_path} already exists and is valid GLB (set force_rebuild=true to regenerate).", flush=True)
                skipped_names.append(out_path.name)
                continue
            print(f"[repair] Removing corrupt/incomplete GLB before regenerating: {out_path}", flush=True)
            out_path.unlink(missing_ok=True)
        pending.append((img_path, out_path, mv_views))

    resume_state: dict = {
        "completed": [],
        "skipped": skipped_names,
        "failed": [],
        "pending": [p[0].name for p in pending],
        "madeProgress": False,
    }
    write_resume_state(resume_state_path, resume_state)

    if not pending:
        print("All input images already have corresponding *_hunyuan.glb outputs.")
        return 0

    # Step 1: Prepare & remove backgrounds BEFORE importing PyTorch (avoids ONNX Runtime / OpenMP thread deadlocks & saves RAM)
    prepared_views_map: dict[Path, dict[str, Image.Image]] = {}
    for img_path, out_path, mv_views in pending:
        if mv_views is not None:
            raw_views: dict[str, Image.Image] = {}
            for view_tag in ("front", "left", "right", "back"):
                vp = mv_views.get(view_tag)
                if vp is not None:
                    with Image.open(vp) as opened:
                        raw_views[view_tag] = opened.copy().convert("RGBA")
            print(
                f"  [Separate MV Files] Loaded full-resolution views {list(raw_views.keys())} "
                f"({[f'{k}:{v.size[0]}x{v.size[1]}' for k, v in raw_views.items()]}) for {out_path.name}",
                flush=True,
            )
        else:
            raw_views = prepare_views(img_path, remove_bg=False, crop_sheet_views=crop_sheet_views, rembg_session=None)
        if remove_bg:
            prepared_views_map[img_path] = pre_remove_bg_isolated(raw_views, u2net_home, out_path.name)
        else:
            prepared_views_map[img_path] = raw_views

    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    dtype_map = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported DTYPE '{dtype_name}'. Use bfloat16, float16, or float32.")
    dtype = dtype_map[dtype_name]

    cpu_threads = max(1, os.cpu_count() or 2)
    torch.set_num_threads(cpu_threads)
    apply_cpu_compatibility_patches(torch)

    print(f"[init] Loading Hunyuan3D-2mv-Turbo on CPU (dtype={dtype}, threads={cpu_threads})...")
    t_load = time.time()
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        MV_REPO_ID,
        subfolder=MV_SUBFOLDER,
        variant="fp16",
        use_safetensors=True,
        device="cpu",
        dtype=dtype,
    )
    if enable_flashvdm:
        print("[init] Enabling FlashVDM with cached hunyuan3d-vae-v2-0-turbo...")
        pipeline.enable_flashvdm(enabled=True, mc_algo="mc", replace_vae=True)
        pipeline.vae.to(device="cpu", dtype=dtype)
    has_bf16 = cpu_has_native_bf16()
    print(f"[init] CPU native BF16 support: {has_bf16}", flush=True)
    if dtype == torch.bfloat16 and not has_bf16:
        print("[init] No native BF16 on this CPU -> promoting DINOv2 conditioner to float32 with output cast hook to avoid dtype mismatch.", flush=True)
        pipeline.conditioner.to(device="cpu", dtype=torch.float32)

        def _cast_cond_out(_module, _inputs, out):
            if isinstance(out, dict):
                return {k: (v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}
            if torch.is_tensor(out) and out.is_floating_point():
                return out.to(dtype)
            return out

        pipeline.conditioner.register_forward_hook(_cast_cond_out)
    gc.collect()
    print(f"[init] Pipeline ready in {time.time() - t_load:.1f}s (peak RSS: {rss_gb():.2f} GB)", flush=True)

    failures = 0
    for idx, (img_path, out_path, _mv_views) in enumerate(pending, start=1):
        print(f"\n[{idx}/{len(pending)}] Generating {out_path.name} from {img_path.name}...", flush=True)
        t0 = time.time()
        try:
            views = prepared_views_map[img_path]
            print(f"  Views passed to pipeline: {list(views.keys())}")
            generator = torch.Generator(device="cpu").manual_seed(seed)
            faulthandler.dump_traceback_later(600, repeat=True)
            try:
                mesh = pipeline(
                image=views,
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
                raise RuntimeError("Pipeline returned an empty 3D mesh.")
            mesh = refine_geometry(mesh, max_faces=max_faces)
            export_glb_atomic(mesh, out_path)
            size_mb = out_path.stat().st_size / (1024 * 1024)
            resume_state["completed"].append({
                "input": img_path.name,
                "output": out_path.name,
                "verts": int(len(mesh.vertices)),
                "faces": int(len(mesh.faces)),
                "sizeBytes": int(out_path.stat().st_size),
                "seconds": round(time.time() - t0, 1),
            })
            if img_path.name in resume_state["pending"]:
                resume_state["pending"].remove(img_path.name)
            write_resume_state(resume_state_path, resume_state)
            print(
                f"  SUCCESS: {out_path.name} ({len(mesh.vertices)} verts, {len(mesh.faces)} faces, "
                f"{size_mb:.2f} MB) in {time.time() - t0:.1f}s (peak RSS: {rss_gb():.2f} GB)",
                flush=True,
            )
        except Exception as exc:
            failures += 1
            resume_state["failed"].append({"input": img_path.name, "error": str(exc)[:300]})
            write_resume_state(resume_state_path, resume_state)
            print(f"::error title=Hunyuan3D-2mv-Turbo failed on {img_path.name}::{exc}", flush=True)
            traceback.print_exc()

    if failures:
        print(f"\nCompleted with {failures} failure(s) out of {len(pending)} model(s).")
        return 1
    print(f"\nAll {len(pending)} Hunyuan3D-2mv-Turbo model(s) generated successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
