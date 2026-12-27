"""Hy_3d (Hunyuan3D-2mv-Turbo) -> Open_Asset/hy3d_assets/ sync, preview renderer & safe 24h cleanup.

Each archived asset folder inside wb-in/Open_Asset/hy3d_assets/<name>/ contains:
  - source.<ext>         Original input PNG/JPG/WEBP from Hy_3d/input/
  - preview.jpg          Auto-rendered 4-angle contact sheet (Front / Hero 3/4 / Right / Back)
  - <name>_hunyuan.glb   Hunyuan3D-2mv-Turbo 3D geometry model
  - metadata.json        Engine, polygon counts, file sizes, timestamp, and credit

Also rebuilds Open_Asset/hy3d_assets/CATALOG.json and Open_Asset/hy3d_assets/README.md.
Leaves Open_Asset/assets/ (legacy SF3D) completely untouched.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

SOURCE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ENGINE_SUFFIXES = ("_hunyuan", "_sf3d", "_triposg")
VAULT_SUBDIR = "hy3d_assets"


def asset_base_name(stem: str) -> str:
    base = stem
    for suf in ENGINE_SUFFIXES:
        if base.lower().endswith(suf):
            return base[: -len(suf)]
    return base


def git_commit_epoch(repo_dir: Path, rel_path: str) -> float | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "log", "-1", "--format=%ct", "--", rel_path],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return float(out) if out else None
    except Exception:
        return None


def rebuild_catalog_and_readme(vault_dir: Path) -> int:
    hy_dir = vault_dir / VAULT_SUBDIR
    hy_dir.mkdir(parents=True, exist_ok=True)
    catalog = []
    lines = [
        "# Hunyuan3D-2mv-Turbo Assets (`hy3d_assets/`)",
        "",
        "Archived automatically from **`wb-in/Hy_3d`**. Each folder contains:",
        "- `source.<ext>` — Original input PNG/image or 4×2 turnaround sheet",
        "- `preview.jpg` — Auto-rendered 4-angle preview (Front / Hero 3/4 / Right / Back)",
        "- `<name>_hunyuan.glb` — Hunyuan3D-2mv-Turbo 3D geometry model",
        "- `metadata.json` — Engine, polygon counts, file sizes, timestamp, and credit",
        "",
        "Machine-readable summary: [`CATALOG.json`](./CATALOG.json)",
        "",
        "| Asset | Source | Preview | Model | Tris | Size |",
        "|---|---|---|---|---:|---:|",
    ]
    for folder in sorted(p for p in hy_dir.iterdir() if p.is_dir()):
        meta_path = folder / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        catalog.append(meta)
        name = meta.get("name", folder.name)
        src_file = meta.get("sourceFile")
        src_cell = f"[`{src_file}`]({folder.name}/{src_file})" if src_file else "—"
        preview = f"![{name}]({folder.name}/{meta['previewFile']})" if meta.get("previewFile") else "—"
        primary_model = meta.get("primaryModel")
        model_link = f"[`{primary_model}`]({folder.name}/{primary_model})" if primary_model else "—"
        pstats = meta.get("previewStats") or {}
        tris = f"{pstats['triangles']:,}" if pstats.get("triangles") else "—"
        size_mb = f"{pstats['bytes'] / (1024 * 1024):.2f} MB" if pstats.get("bytes") else "—"
        lines.append(f"| `{name}` | {src_cell} | {preview} | {model_link} | {tris} | {size_mb} |")

    payload = {
        "owner": "Tamal Mitra",
        "contact": "tamalmitra1@gmail.com",
        "sourceRepo": "wb-in/Hy_3d",
        "engine": "Hunyuan3D-2mv-Turbo",
        "license": "Proprietary — All Rights Reserved",
        "updatedAtUtc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "totalAssets": len(catalog),
        "assets": catalog,
    }
    (hy_dir / "CATALOG.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (hy_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(catalog)


def backup_hy3d_from_factory(
    factory_dir: Path,
    vault_dir: Path,
    render_missing: bool = True,
) -> dict[str, dict]:
    scripts_dir = vault_dir / "scripts"
    if scripts_dir.is_dir() and str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from render_preview import render_contact_sheet

    inp_dir = factory_dir / "input"
    dl_dir = factory_dir / "download"
    hy_dir = vault_dir / VAULT_SUBDIR
    hy_dir.mkdir(parents=True, exist_ok=True)

    sources: dict[str, Path] = {}
    if inp_dir.exists():
        for p in sorted(inp_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SOURCE_EXTS:
                sources[p.stem.lower()] = p

    glbs_by_base: dict[str, list[Path]] = {}
    if dl_dir.exists():
        for p in sorted(dl_dir.glob("*.glb")):
            base = asset_base_name(p.stem).lower()
            glbs_by_base.setdefault(base, []).append(p)

    all_bases = sorted(glbs_by_base.keys())
    archived: dict[str, dict] = {}
    for base in all_bases:
        glbs = glbs_by_base[base]
        src = sources.get(base)
        folder = hy_dir / base
        folder.mkdir(parents=True, exist_ok=True)

        meta_file = folder / "metadata.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        models_meta = meta.get("models", {})
        saved_src = meta.get("sourceFile")

        if src is not None:
            dest_src = folder / f"source{src.suffix.lower()}"
            if not dest_src.exists() or dest_src.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dest_src)
                print(f"  [source] {base}/{dest_src.name} ({dest_src.stat().st_size // 1024} KB)", flush=True)
            saved_src = dest_src.name

        primary_glb = None
        needs_preview = False
        for g in glbs:
            dest_g = folder / g.name
            if not dest_g.exists() or dest_g.stat().st_size != g.stat().st_size:
                shutil.copy2(g, dest_g)
                needs_preview = True
                print(f"  [model]  {base}/{dest_g.name} ({dest_g.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
            models_meta[g.name] = {
                "filename": g.name,
                "engine": "Hunyuan3D-2mv-Turbo",
                "textured": False,
                "sizeBytes": dest_g.stat().st_size,
            }
            if primary_glb is None or "hunyuan" in g.stem.lower():
                primary_glb = dest_g

        preview_file = folder / "preview.jpg"
        preview_stats = meta.get("previewStats")
        if render_missing and primary_glb is not None and (needs_preview or not preview_file.exists()):
            print(f"  [preview] Rendering 4-angle preview for {base}/{primary_glb.name}...", flush=True)
            try:
                preview_stats = render_contact_sheet(primary_glb, preview_file, title=base)
                if primary_glb.name in models_meta:
                    models_meta[primary_glb.name].update({
                        "vertices": preview_stats["vertices"],
                        "triangles": preview_stats["triangles"],
                    })
                print(
                    f"  [preview] Saved {base}/preview.jpg "
                    f"({preview_stats['vertices']:,} verts / {preview_stats['triangles']:,} tris)",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [preview] WARNING: Failed to render preview for {base}: {exc}", flush=True)

        meta = {
            "id": base,
            "name": base,
            "owner": "Tamal Mitra",
            "copyright": "Copyright (c) 2026 Tamal Mitra — All Rights Reserved",
            "sourceRepo": "wb-in/Hy_3d",
            "vaultFolder": f"{VAULT_SUBDIR}/{base}",
            "engine": "Hunyuan3D-2mv-Turbo",
            "textured": False,
            "sourceFile": saved_src,
            "previewFile": "preview.jpg" if preview_file.exists() else None,
            "primaryModel": primary_glb.name if primary_glb is not None else None,
            "previewStats": preview_stats,
            "models": models_meta,
            "lastSyncedUtc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        archived[base] = meta

    total = rebuild_catalog_and_readme(vault_dir)
    print(f"hy3d_assets synced: {len(archived)} active folder(s), catalog total = {total}", flush=True)
    return archived


def _is_verified_in_hy3d_vault(vault_dir: Path, base: str, rel_file: Path, kind: str) -> bool:
    folder = vault_dir / VAULT_SUBDIR / base
    if not folder.is_dir():
        return False
    if kind == "glb":
        copy = folder / rel_file.name
        return copy.exists() and copy.stat().st_size == rel_file.stat().st_size
    copy = folder / f"source{rel_file.suffix.lower()}"
    return copy.exists() and copy.stat().st_size == rel_file.stat().st_size


def cleanup_factory_older_than(
    factory_dir: Path,
    vault_dir: Path,
    min_age_hours: float = 24.0,
) -> list[str]:
    """Delete ONLY files >= min_age_hours old AND byte-size verified in Open_Asset/hy3d_assets/."""
    now = time.time()
    cutoff = min_age_hours * 3600.0
    removed: list[str] = []
    dl_dir = factory_dir / "download"
    inp_dir = factory_dir / "input"
    if dl_dir.exists():
        for g in sorted(dl_dir.glob("*.glb")):
            base = asset_base_name(g.stem).lower()
            ts = git_commit_epoch(factory_dir, f"download/{g.name}")
            if ts is None:
                print(f"  [keep] download/{g.name} (unable to verify commit age)")
                continue
            age_s = now - ts
            if age_s < cutoff:
                print(f"  [keep] download/{g.name} (age {age_s / 3600:.1f}h < {min_age_hours:.0f}h)")
                continue
            if not _is_verified_in_hy3d_vault(vault_dir, base, g, "glb"):
                print(f"  [SAFEGUARD] download/{g.name} NOT verified in {VAULT_SUBDIR}/ — refusing to delete!")
                continue
            g.unlink()
            removed.append(f"download/{g.name}")
            print(f"  [cleared] download/{g.name} (verified in Open_Asset/{VAULT_SUBDIR}/{base}/)")
    remaining_bases = {asset_base_name(p.stem).lower() for p in dl_dir.glob("*.glb")} if dl_dir.exists() else set()
    if inp_dir.exists():
        for s in sorted(inp_dir.iterdir()):
            if not s.is_file() or s.suffix.lower() not in SOURCE_EXTS:
                continue
            base = s.stem.lower()
            if base in remaining_bases:
                print(f"  [keep] input/{s.name} (still has active GLB in download/)")
                continue
            ts = git_commit_epoch(factory_dir, f"input/{s.name}")
            if ts is None:
                print(f"  [keep] input/{s.name} (unable to verify commit age)")
                continue
            age_s = now - ts
            if age_s < cutoff:
                print(f"  [keep] input/{s.name} (age {age_s / 3600:.1f}h < {min_age_hours:.0f}h)")
                continue
            if not _is_verified_in_hy3d_vault(vault_dir, base, s, "source"):
                print(f"  [SAFEGUARD] input/{s.name} NOT verified in {VAULT_SUBDIR}/ — refusing to delete!")
                continue
            s.unlink()
            removed.append(f"input/{s.name}")
            print(f"  [cleared] input/{s.name} (verified in Open_Asset/{VAULT_SUBDIR}/{base}/)")
    return removed


def sync_factory_models_json(factory_dir: Path, repo_slug: str = "wb-in/Hy_3d") -> None:
    dl = factory_dir / "download"
    inp = factory_dir / "input"
    dl.mkdir(parents=True, exist_ok=True)
    thumbs = (
        {p.stem.lower(): p.name for p in inp.iterdir() if p.is_file() and p.suffix.lower() in SOURCE_EXTS}
        if inp.exists()
        else {}
    )
    models = []
    for p in sorted(dl.glob("*.glb")):
        lower = p.stem.lower()
        engine = "Hunyuan3D" if "hunyuan" in lower else ("TripoSG" if "triposg" in lower else "TripoSR")
        base = asset_base_name(p.stem)
        thumb = thumbs.get(base.lower())
        models.append({
            "id": p.name,
            "filename": p.name,
            "name": base,
            "engine": engine,
            "sizeBytes": p.stat().st_size,
            "updatedAt": None,
            "modelUrl": f"download/{p.name}",
            "fallbackUrl": f"https://raw.githubusercontent.com/{repo_slug}/main/download/{p.name}",
            "downloadUrl": f"https://raw.githubusercontent.com/{repo_slug}/main/download/{p.name}",
            "thumbUrl": f"input/{thumb}" if thumb else None,
            "thumbFallbackUrl": f"https://raw.githubusercontent.com/{repo_slug}/main/input/{thumb}" if thumb else None,
            "githubUrl": f"https://github.com/{repo_slug}/blob/main/download/{p.name}",
        })
    (dl / "models.json").write_text(
        json.dumps({"repoUrl": f"https://github.com/{repo_slug}", "models": models}, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factory-dir", type=Path, required=True)
    ap.add_argument("--vault-dir", type=Path, required=True)
    ap.add_argument("--cleanup", action="store_true")
    ap.add_argument("--min-age-hours", type=float, default=24.0)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    backup_hy3d_from_factory(args.factory_dir, args.vault_dir, render_missing=not args.no_render)
    if args.cleanup:
        removed = cleanup_factory_older_than(args.factory_dir, args.vault_dir, args.min_age_hours)
        if removed:
            sync_factory_models_json(args.factory_dir, repo_slug="wb-in/Hy_3d")
            print(f"Safely cleared {len(removed)} verified file(s) from wb-in/Hy_3d.")
        else:
            print("No files eligible for safe 24h cleanup right now.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
