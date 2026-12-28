"""Hy_3d (Hunyuan3D-2mv-Turbo) -> Open_Asset/hy3d_assets/ incremental sync, parallel preview renderer & safe 24h cleanup.

Each archived asset folder inside wb-in/Open_Asset/hy3d_assets/<name>/ contains:
  - source.<ext>         Original input PNG/JPG/WEBP from Hy_3d/input/
  - preview.jpg          Auto-rendered 4-angle contact sheet (Front / Hero 3/4 / Right / Back)
  - <name>_hunyuan.glb   Hunyuan3D-2mv-Turbo 3D geometry model
  - metadata.json        Engine, polygon counts, file sizes, timestamp, and credit

Incremental optimizations:
  - --only-bases-file PATH  Process only new/changed assets (skips already-synced folders).
  - --vault-tree-json PATH  Verify Open_Asset byte sizes via Git Trees API JSON without downloading old GLB blobs.
  - --workers N             Multi-core preview rendering (0 = all CPU cores).
  - --shard-index/--shard-count/--previews-out-dir/--previews-cache-dir  Multi-VM preview sharding.

Also rebuilds Open_Asset/hy3d_assets/CATALOG.json and Open_Asset/hy3d_assets/README.md.
Leaves Open_Asset/assets/ (legacy SF3D) completely untouched.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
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


def _resolve_workers(workers: int) -> int:
    if workers and workers > 0:
        return workers
    return max(1, os.cpu_count() or 1)


def _load_only_bases(only_bases_file: Path | None) -> set[str] | None:
    if only_bases_file is None or not only_bases_file.exists():
        return None
    return {
        line.strip().lower()
        for line in only_bases_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _load_vault_tree_sizes(vault_tree_json: Path | None) -> dict[str, int] | None:
    if vault_tree_json is None or not vault_tree_json.exists():
        return None
    try:
        data = json.loads(vault_tree_json.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): int(v) for k, v in data.items()}
    except Exception as exc:
        print(f"WARNING: Could not read vault tree sizes JSON ({exc}); falling back to local files.", flush=True)
    return None


def _render_preview_worker(task: tuple[str, str, str, str, str, int]) -> tuple[str, str, int, dict | None, str | None]:
    """Top-level picklable worker that renders one preview.jpg on its own CPU core."""
    base, glb_path_s, out_preview_s, vault_scripts_s, glb_name, glb_size = task
    if vault_scripts_s and vault_scripts_s not in sys.path:
        sys.path.insert(0, vault_scripts_s)
    try:
        from render_preview import render_contact_sheet

        out_preview = Path(out_preview_s)
        out_preview.parent.mkdir(parents=True, exist_ok=True)
        stats = render_contact_sheet(Path(glb_path_s), out_preview, title=base)
        return (base, glb_name, glb_size, stats, None)
    except Exception as exc:
        return (base, glb_name, glb_size, None, str(exc))


def _load_cached_preview(cache_dir: Path | None, base: str, glb_name: str, glb_size: int) -> tuple[Path, dict | None] | None:
    if cache_dir is None:
        return None
    c_folder = cache_dir / base
    c_jpg = c_folder / "preview.jpg"
    c_meta = c_folder / "preview_stats.json"
    if not c_jpg.exists() or not c_meta.exists():
        return None
    try:
        data = json.loads(c_meta.read_text(encoding="utf-8"))
        if data.get("glb") == glb_name and int(data.get("sizeBytes", -1)) == glb_size:
            return (c_jpg, data.get("previewStats"))
    except Exception:
        return None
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


def _run_parallel_renders(
    tasks: list[tuple[str, str, str, str, str, int]],
    workers: int,
) -> dict[str, tuple[str, int, dict | None, str | None]]:
    results: dict[str, tuple[str, int, dict | None, str | None]] = {}
    if not tasks:
        return results
    n_workers = min(_resolve_workers(workers), len(tasks))
    t0 = time.monotonic()
    print(f"Rendering {len(tasks)} preview(s) in parallel across {n_workers} CPU worker(s)...", flush=True)
    if n_workers == 1:
        for t in tasks:
            base, glb_name, glb_size, stats, err = _render_preview_worker(t)
            results[base] = (glb_name, glb_size, stats, err)
            if err:
                print(f"  [preview] WARNING: Failed for {base}: {err}", flush=True)
            else:
                print(
                    f"  [preview] Saved {base}/preview.jpg ({stats['vertices']:,} verts / {stats['triangles']:,} tris)",
                    flush=True,
                )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_render_preview_worker, t) for t in tasks]
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                base, glb_name, glb_size, stats, err = fut.result()
                results[base] = (glb_name, glb_size, stats, err)
                if err:
                    print(f"  [{done_i}/{len(tasks)}] WARNING: Failed for {base}: {err}", flush=True)
                else:
                    print(
                        f"  [{done_i}/{len(tasks)}] Saved {base}/preview.jpg "
                        f"({stats['vertices']:,} verts / {stats['triangles']:,} tris)",
                        flush=True,
                    )
    print(f"Finished {len(tasks)} preview(s) in {time.monotonic() - t0:.1f}s.", flush=True)
    return results


def render_previews_shard(
    factory_dir: Path,
    vault_dir: Path,
    previews_out_dir: Path,
    shard_index: int = 0,
    shard_count: int = 1,
    workers: int = 0,
    only_bases: set[str] | None = None,
) -> int:
    """Render only missing/changed preview.jpg files for one shard into previews_out_dir."""
    scripts_dir = vault_dir / "scripts"
    scripts_s = str(scripts_dir) if scripts_dir.is_dir() else ""
    dl_dir = factory_dir / "download"
    hy_dir = vault_dir / VAULT_SUBDIR
    previews_out_dir.mkdir(parents=True, exist_ok=True)

    glbs_by_base: dict[str, list[Path]] = {}
    if dl_dir.exists():
        for p in sorted(dl_dir.glob("*.glb")):
            base = asset_base_name(p.stem).lower()
            if only_bases is not None and base not in only_bases:
                continue
            glbs_by_base.setdefault(base, []).append(p)

    all_bases = sorted(only_bases) if only_bases is not None else sorted(glbs_by_base.keys())
    shard_bases = [b for i, b in enumerate(all_bases) if (i % shard_count) == shard_index and b in glbs_by_base]
    tasks: list[tuple[str, str, str, str, str, int]] = []

    for base in shard_bases:
        glbs = glbs_by_base[base]
        primary_glb = None
        for g in glbs:
            if primary_glb is None or "hunyuan" in g.stem.lower():
                primary_glb = g
        if primary_glb is None:
            continue
        meta_file = hy_dir / base / "metadata.json"
        meta_ok = False
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                m_entry = (meta.get("models") or {}).get(primary_glb.name) or {}
                if meta.get("previewFile") and int(m_entry.get("sizeBytes", -1)) == primary_glb.stat().st_size:
                    meta_ok = True
            except Exception:
                meta_ok = False
        if meta_ok:
            continue
        out_jpg = previews_out_dir / base / "preview.jpg"
        tasks.append((base, str(primary_glb), str(out_jpg), scripts_s, primary_glb.name, primary_glb.stat().st_size))

    print(
        f"Shard {shard_index}/{shard_count}: {len(shard_bases)} asset(s) assigned, {len(tasks)} need preview render.",
        flush=True,
    )
    results = _run_parallel_renders(tasks, workers=workers)
    saved = 0
    for base, (glb_name, glb_size, stats, err) in results.items():
        if err is not None or stats is None:
            continue
        meta_out = previews_out_dir / base / "preview_stats.json"
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        meta_out.write_text(
            json.dumps({"glb": glb_name, "sizeBytes": glb_size, "previewStats": stats}, indent=2) + "\n",
            encoding="utf-8",
        )
        saved += 1
    print(f"Shard {shard_index}/{shard_count}: wrote {saved} preview(s) to {previews_out_dir}.", flush=True)
    return saved


def backup_hy3d_from_factory(
    factory_dir: Path,
    vault_dir: Path,
    render_missing: bool = True,
    workers: int = 0,
    previews_cache_dir: Path | None = None,
    only_bases: set[str] | None = None,
) -> dict[str, dict]:
    if only_bases is not None and not only_bases:
        print("Incremental check: 0 new/changed asset(s) to archive — skipping vault writes.", flush=True)
        return {}

    scripts_dir = vault_dir / "scripts"
    scripts_s = str(scripts_dir) if scripts_dir.is_dir() else ""

    inp_dir = factory_dir / "input"
    dl_dir = factory_dir / "download"
    hy_dir = vault_dir / VAULT_SUBDIR
    hy_dir.mkdir(parents=True, exist_ok=True)

    sources: dict[str, Path] = {}
    if inp_dir.exists():
        for p in sorted(inp_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SOURCE_EXTS:
                stem_l = p.stem.lower()
                is_mv_front = stem_l.endswith("__front")
                if stem_l.endswith(("__left", "__right", "__back")):
                    continue
                base = stem_l[:-len("__front")] if is_mv_front else stem_l
                if only_bases is not None and base not in only_bases:
                    continue
                sources[base] = p

    glbs_by_base: dict[str, list[Path]] = {}
    if dl_dir.exists():
        for p in sorted(dl_dir.glob("*.glb")):
            base = asset_base_name(p.stem).lower()
            if only_bases is not None and base not in only_bases:
                continue
            glbs_by_base.setdefault(base, []).append(p)

    all_bases = sorted(glbs_by_base.keys())
    pending_records: dict[str, dict] = {}
    render_tasks: list[tuple[str, str, str, str, str, int]] = []
    cache_hits = 0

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
            cached = _load_cached_preview(previews_cache_dir, base, primary_glb.name, primary_glb.stat().st_size)
            if cached is not None:
                c_jpg, c_stats = cached
                shutil.copy2(c_jpg, preview_file)
                preview_stats = c_stats
                if c_stats and primary_glb.name in models_meta:
                    models_meta[primary_glb.name].update({
                        "vertices": c_stats.get("vertices"),
                        "triangles": c_stats.get("triangles"),
                    })
                cache_hits += 1
            else:
                render_tasks.append(
                    (base, str(primary_glb), str(preview_file), scripts_s, primary_glb.name, primary_glb.stat().st_size)
                )

        pending_records[base] = {
            "folder": folder,
            "meta_file": meta_file,
            "models_meta": models_meta,
            "saved_src": saved_src,
            "primary_glb": primary_glb,
            "preview_file": preview_file,
            "preview_stats": preview_stats,
        }

    if cache_hits:
        print(f"Reused {cache_hits} pre-rendered preview(s) from parallel shard artifacts.", flush=True)

    render_results = _run_parallel_renders(render_tasks, workers=workers)

    archived: dict[str, dict] = {}
    for base, rec in pending_records.items():
        primary_glb = rec["primary_glb"]
        models_meta = rec["models_meta"]
        preview_stats = rec["preview_stats"]
        preview_file = rec["preview_file"]

        if base in render_results:
            glb_name, _, stats, err = render_results[base]
            if err is None and stats is not None:
                preview_stats = stats
                if glb_name in models_meta:
                    models_meta[glb_name].update({
                        "vertices": stats["vertices"],
                        "triangles": stats["triangles"],
                    })

        meta = {
            "id": base,
            "name": base,
            "owner": "Tamal Mitra",
            "copyright": "Copyright (c) 2026 Tamal Mitra — All Rights Reserved",
            "sourceRepo": "wb-in/Hy_3d",
            "vaultFolder": f"{VAULT_SUBDIR}/{base}",
            "engine": "Hunyuan3D-2mv-Turbo",
            "textured": False,
            "sourceFile": rec["saved_src"],
            "previewFile": "preview.jpg" if preview_file.exists() else None,
            "primaryModel": primary_glb.name if primary_glb is not None else None,
            "previewStats": preview_stats,
            "models": models_meta,
            "lastSyncedUtc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        rec["meta_file"].write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        archived[base] = meta

    if archived:
        total = rebuild_catalog_and_readme(vault_dir)
        print(f"hy3d_assets synced: {len(archived)} updated folder(s), catalog total = {total}", flush=True)
    else:
        print("hy3d_assets already up to date (0 changed folders).", flush=True)
    return archived


def _is_verified_in_hy3d_vault(
    vault_dir: Path,
    base: str,
    rel_file: Path,
    kind: str,
    vault_tree_sizes: dict[str, int] | None = None,
) -> bool:
    target_name = rel_file.name if kind == "glb" else f"source{rel_file.suffix.lower()}"
    rel_key = f"{VAULT_SUBDIR}/{base}/{target_name}"
    if vault_tree_sizes is not None and rel_key in vault_tree_sizes:
        return vault_tree_sizes[rel_key] == rel_file.stat().st_size
    copy = vault_dir / rel_key
    return copy.exists() and copy.stat().st_size == rel_file.stat().st_size


def cleanup_factory_older_than(
    factory_dir: Path,
    vault_dir: Path,
    min_age_hours: float = 24.0,
    vault_tree_sizes: dict[str, int] | None = None,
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
            if not _is_verified_in_hy3d_vault(vault_dir, base, g, "glb", vault_tree_sizes):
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
            stem_l = s.stem.lower()
            base = stem_l
            for suf in ("__front", "__left", "__right", "__back"):
                if stem_l.endswith(suf) and len(stem_l) > len(suf):
                    base = stem_l[:-len(suf)]
                    break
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
            if not _is_verified_in_hy3d_vault(vault_dir, base, s, "source", vault_tree_sizes):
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
    ap.add_argument("--workers", type=int, default=0, help="CPU worker processes (0 = all cores)")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--previews-out-dir", type=Path, default=None)
    ap.add_argument("--previews-cache-dir", type=Path, default=None)
    ap.add_argument("--only-bases-file", type=Path, default=None)
    ap.add_argument("--vault-tree-json", type=Path, default=None)
    args = ap.parse_args()

    only_bases = _load_only_bases(args.only_bases_file)
    vault_tree_sizes = _load_vault_tree_sizes(args.vault_tree_json)

    if args.previews_out_dir is not None:
        if args.shard_count < 1 or not (0 <= args.shard_index < args.shard_count):
            raise SystemExit(f"Invalid shard arguments: {args.shard_index}/{args.shard_count}")
        render_previews_shard(
            args.factory_dir,
            args.vault_dir,
            args.previews_out_dir,
            shard_index=args.shard_index,
            shard_count=args.shard_count,
            workers=args.workers,
            only_bases=only_bases,
        )
        return 0

    backup_hy3d_from_factory(
        args.factory_dir,
        args.vault_dir,
        render_missing=not args.no_render,
        workers=args.workers,
        previews_cache_dir=args.previews_cache_dir,
        only_bases=only_bases,
    )
    if args.cleanup:
        removed = cleanup_factory_older_than(
            args.factory_dir,
            args.vault_dir,
            args.min_age_hours,
            vault_tree_sizes=vault_tree_sizes,
        )
        if removed:
            sync_factory_models_json(args.factory_dir, repo_slug="wb-in/Hy_3d")
            print(f"Safely cleared {len(removed)} verified file(s) from wb-in/Hy_3d.")
        else:
            print("No files eligible for safe 24h cleanup right now.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
