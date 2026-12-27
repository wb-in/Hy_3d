"""Block Hunyuan3D-2mv-Turbo runs that would build more than MAX_PER_RUN models."""
import os
import sys
from pathlib import Path

MAX_PER_RUN = 6
EXTS = {".png", ".jpg", ".jpeg", ".webp"}
force = os.environ.get("FORCE_REBUILD", "false").lower() == "true"

input_dir = Path("input")
pending = [
    p.name for p in sorted(input_dir.iterdir())
    if p.is_file()
    and p.suffix.lower() in EXTS
    and (force or not Path("download", f"{p.stem}_hunyuan.glb").exists())
] if input_dir.exists() else []

if len(pending) > MAX_PER_RUN:
    msg = (
        f"BLOCKED: {len(pending)} models queued, the limit is {MAX_PER_RUN} per run. "
        "Move extra images out of input/ (back them up first) or turn force_rebuild off."
    )
    print(f"::error title=Generation limit::{msg}")
    print("Queued: " + ", ".join(pending))
    sys.exit(1)

print(f"Guard OK: {len(pending)} of {MAX_PER_RUN} allowed.")
